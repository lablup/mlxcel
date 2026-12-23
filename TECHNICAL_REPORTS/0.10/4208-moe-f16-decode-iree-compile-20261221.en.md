# Technical Report: PR #4208 - Demote the MoE hidden once so f16 decode graphs compile on IREE

**Date**: 2026-12-21
**Status**: Complete (closes #4189, part of epic #4202)
**Languages**: Rust (OpenXLA StableHLO emitter, emitter tests)
**Risk Level**: Low (f32 graphs are byte-identical; f16 MoE graphs change only where a convert moves ahead of a reshape or broadcast, which is exact)

## Executive Summary

On IREE CUDA, every softmax-routed MoE decode graph that the OpenXLA emitter produces at the GPU default precision (F16) failed to compile with "failed to legalize unresolved source materialization". This hit Mixtral, Qwen1.5-MoE, Qwen3-MoE and OLMoE. The MoE block fed the same f32 hidden to several dots, and `Builder::dot_general` converted it to f16 separately for each one, including once after the hidden had been reshaped to `[1, H]` and broadcast into the expert batch. IREE could not legalize that pattern. The PR extracts the per-operand demotion into `Builder::dot_operand` and has `moe::moe_block` demote the hidden once, before the router, the expert dispatch and the shared expert read it. The f16 single-token MoE decode now compiles, and three real 4-bit MoE checkpoints generate coherent text on GB10 through the XLA backend. The f16 decode path had never compiled, because earlier MoE validation always ran at f32.

## 1. Problem

The single-token decode MoE block reshapes the post-attention hidden `[H] -> [1, H]`. The block then contracts it several times:

- the router dot (`linear_seq(hn, router)`),
- the routed experts, after a `[1, H] -> [E, 1, H]` broadcast (masked-dense) or `[1, top_k, H]` (packed bank),
- the shared expert and its `expert_gate` dot, where present.

Under `Precision::F16`, `dot_general` demoted each f32 operand to f16 just before the contraction, so one f32 value got several independent `stablehlo.convert` ops, one of them on the broadcast. IREE folds the convert of the broadcast and drops the unit dim, which leaves an `unrealized_conversion_cast` chain `tensor<1xHxf32> -> tensor<1xHxf16> -> tensor<Hxf16>` that no conversion callback resolves. Ragged decode and prefill have no unit dim in that position and compiled.

The issue suggested making the router dot f32. A reduced graph showed that this is not enough: with an f32 router but the shared-expert dot still converting the reshaped hidden, compilation fails the same way. The cause is the duplicated convert of one value, not the router precision.

## 2. Bisect

The issue named three suspects: the IREE 3.14 bump (#3718), the packed expert bank (#3588) and grouped routing (#3411). None of them introduced the failure.

- The IREE 3.12.0rc20260721 compiler, the pin before #3718, rejects the reduced graph and the main-emitted Mixtral (dequantized bank) and Qwen1.5-MoE decode graphs with the same error.
- The failing ops are emitted unchanged at `aec5eb1a6^` (#3411), `abd81b0f7^` (#3588), `0d6e2a3c3^` and `12059e78e` (#559). A dequantized Mixtral (no packed bank, softmax routing) also fails, which excludes #3588 and #3411.

It dates to the MoE primitive (`12059e78e`, #559) combined with the f16 GPU default (`df9001a9a`, #557). MoE validation always ran at f32: the goldens are f32 byte checks, local-task defaults to f32, and Jamba and Nemotron-H pin their recurrent hosts to f32. No test ever compiled the f16 decode graph.

## 3. Change Summary

| File | Change |
|---|---|
| `src/lib/mlxcel-xla/src/emitter/builder.rs` | New `Builder::dot_operand(x)`: converts `x` to the precision's dot type when the graph demotes matmuls and `x` is f32, otherwise returns `x` with no op emitted. `dot_general` now demotes both operands through it, replacing its inline match. |
| `src/lib/mlxcel-xla/src/emitter/moe.rs` | `moe_block` rebinds `hn = b.dot_operand(hn)` once at the top. The router, both expert dispatch paths (`selected_experts`, `chunked_experts`), the shared expert and `expert_gate` all read the narrow value. |
| `src/lib/mlxcel-xla/src/emitter/moe_compile_tests.rs` | New test `moe_f16_graphs_compile`: emits the F16 decode, ragged decode and prefill graphs for four tiny MoE fixtures and compiles them with `iree-compile` on llvm-cpu, and on CUDA when the host and compiler support it. |
| `src/lib/mlxcel-xla/src/emitter/mod.rs` | Registers the test module. |

## 4. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Where to fix | Once in the shared `moe_block`, not per family | Every softmax MoE family goes through this block. A per-family fix would leave the next family broken. |
| How to fix | Demote the hidden once, up front | Converting once and then reshaping or broadcasting the f16 value gives a graph IREE legalizes. A convert commutes exactly with reshape and broadcast, so the numerics do not change. |
| Router precision | Left as on main (f16 inputs, f32 accumulate) | An f32 router alone does not fix the failure. `dot_general` already demoted the router's inputs, so feeding it the pre-demoted value is the same computation. An f32 router would be a separate numerics change. |
| No f32 copy kept | `hn` is rebound, not shadowed alongside an f32 copy | Every use of the hidden in the block is a dot operand or a broadcast feeding one. Routing reads only the f32 logits, which come out of `dot_general` as f32. |
| Single rule | `dot_general` itself calls `dot_operand` | The demotion rule lives in one place. A caller that pre-demotes and `dot_general`'s own demotion cannot drift apart, and an already-narrow operand passes through untouched. |
| Test location | In the emitter, gated on `MLXCEL_XLA_IREE_COMPILE` | It needs only the compiler, not the IREE runtime, so it runs without the `iree` feature, and the llvm-cpu target reproduces the failure without a GPU. |
| Decode compile flags | Bare target flags for decode | Matches what `iree::decode_compile_flags` gives a softmax MoE (no aggressive fusion, #3349), so the test compiles what production compiles. |

Ruled out: an f32 router dot (insufficient, shown above), patching the emitted MLIR text, and lowering MoE decode to f32 (it would give up the f16 matmul throughput on every MoE model).

## 5. Verification

- `moe_f16_graphs_compile` on llvm-cpu and CUDA with iree-compile 3.14: with the fix reverted, all eight single-token decode graphs fail with the legalization error, while ragged and prefill compile. With the fix, all 24 graphs compile.
- `cargo test -p mlxcel-xla --lib emitter::` passed 379 tests (including the packed, Jamba and Nemotron-H goldens). `validation::` passed with the registered goldens byte-exact, including qwen2, qwen3 and olmoe MoE. No existing expectation changed.
- `cargo clippy -p mlxcel-xla --lib --tests -- -D warnings` is clean.
- Real checkpoints on GB10, IREE 3.14 CUDA, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`: qwen3-30b-a3b-4bit through `generate` and through `serve` (continuous batching, ragged decode at capacities 256 and 4096, `/v1/chat/completions` HTTP 200 with the same text), qwen1.5-moe-a2.7b-chat-4bit (shared-expert path) and mixtral-8x7b-instruct-v0.1-4bit all produced coherent answers.

## 6. Known Limits

- **Per-expert checkpoint layout.** The mlx-community Mixtral and Qwen1.5-MoE checkpoints store per-expert tensors (`block_sparse_moe.experts.N.w1`, `mlp.experts.N.gate_proj`), but the XLA loader reads only the stacked `switch_mlp` layout. With the compile fixed, they stop at load with "dense checkpoint is missing 96 (72) graph weight(s)". The compile failure had masked this. The Mixtral and Qwen1.5-MoE runs above used a copy restacked the way mlx-lm's sanitize does. It is tracked as a scope addition to #4191 (shared tensor layout resolver) and is not fixed here.
- **OLMoE NVFP4.** olmoe-1b-7b-0924-nvfp4-gs was not an acceptance target: its `mode: nvfp4` is misread as affine by the XLA loader, which another issue in epic #4202 owns. Its tiny fixture compiles in the new test.
- **Test gating.** The compile test skips silently without `MLXCEL_XLA_IREE_COMPILE`, so it protects only CI jobs and hosts that provide a compiler. The goldens alone still cannot catch an f16 legalization regression.
- **Scope of the pattern.** The fix covers the MoE block. Any other emitter site that feeds one f32 value through a unit-dim reshape and broadcast into several dots could hit the same IREE behavior. No such site is known to fail today.
