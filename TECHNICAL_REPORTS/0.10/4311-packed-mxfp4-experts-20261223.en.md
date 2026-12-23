# Technical Report: PR #4311 - Keep mxfp4 expert banks packed on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4249, part of epic #4242)
**Languages**: Rust and C (mlxcel-xla), Markdown (OpenXLA docs)
**Risk Level**: Medium (changes the default load path of every mxfp4 MoE checkpoint off Metal)

## Executive Summary

The OpenXLA backend dequantized an mxfp4 MoE expert bank to f32 at load, so gpt-oss ran all 32 experts for every decoded token. The bank now stays packed on the device, and decode gathers and decodes only the four routed experts.

On GB10, gpt-oss-20b mxfp4 fell from 77.4 to 14.9 GiB of peak device memory, and indicative decode speed rose from 1.21 to 3.40 tok/s. gpt-oss-120b mxfp4, whose f32 bank would take about 458 GB, now loads and answers coherently at a 62.8 GiB peak.

## 1. Problem Statement

### 1.1 Background

An f32 bank forces the masked-dense dispatch, which computes every expert. An affine bank already avoided this by staying packed (#3585).

### 1.2 Root cause

The packed bank knew only the affine formula, which needs scales and biases. MXFP4 stores E2M1 nibbles and uint8 E8M0 scales and has no biases, so the loader fell back to f32.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| The in-graph decode differs from the host decode | High (wrong output) | Low: a test compares all 16 nibbles under all 256 scale bytes bit for bit |
| Rounding differs between top-k and masked-dense dispatch | Low (near-tied tokens can flip) | Observed once, see section 5 |

## 2. Technical Review

### 2.1 Compatibility

- `MLXCEL_XLA_QUANT_EXPERTS=dequant` restores the old behavior. Metal still dequantizes.
- nvfp4 banks, and banks whose tensors do not all use the top-level format, still dequantize at load under the existing memory guard.
- Affine graphs are unchanged: the registered goldens still match byte for byte.

### 2.2 Security

A hostile checkpoint was traced through the new path by reading. The C shim reads one byte per uint8 element, and the loader checks the tensor's dtype before the upload. The review found one new panic, a division by a zero `hidden_size`, which was removed.

## 3. Technical Decisions

### 3.1 Decode with table lookups

The nibble and the scale each index a constant table built from the shared scalar decoders. Select chains and bit manipulation were measured on 20b decode at 3.31 and 3.34 tok/s, against 3.40 for the tables. The differences are within noise, so the simplest form was kept.

### 3.2 Emit each table once per graph

A 120b prefill graph decodes thousands of expert chunks. Emitting the tables at each one accounted for about 7.5 MB of a 22.2 MB graph.

### 3.3 Put the format in the operand

`PackedParts` carries the format, and `PackedProj::dequant` is the only place that reads it. Routing, gathering and chunking are shared by both formats.

## 4. Implementation Details

All source paths are under `src/lib/mlxcel-xla/`.

| File | Change |
|---|---|
| `src/emitter/builder.rs` | `dequant_mxfp4` and its shared tables; lane unpacking factored out of `dequant_affine` |
| `src/emitter/moe_packed.rs`, `src/emitter/model.rs` | `PackedParts` / `PackedFormat`; two args per mxfp4 projection |
| `src/emitter/quant_plan.rs`, `src/emitter/config.rs` | Which modes a bank packs, and whether it has biases |
| `src/emitter/quant_scale.rs`, `src/iree.rs`, `csrc/xla_iree.c` | uint8 scale type, upload code 4 |
| `src/weights.rs` | One helper lists the raw parts of a packed projection |
| `src/iree_packed_experts.rs`, `src/iree_quant_load.rs` | Loader decision and its messages |

## 5. Verification

**Real checkpoints:** GB10, `MLXCEL_XLA_DEVICE=cuda`, greedy, up to 48 tokens. The host was shared, so tok/s is indicative only.

| Checkpoint | Bank | Peak device memory | tok/s |
|---|---|---|---|
| `gpt-oss-20b-mxfp4` | dequantized (before) | 77.4 GiB | 1.21 |
| `gpt-oss-20b-mxfp4` | packed | 14.9 GiB | 3.40 |
| `gpt-oss-120b-mxfp4-q4` | packed | 62.8 GiB | 2.31 |

- "The capital of France is": the 20b chat output is the same text with both banks. As a raw prompt, all 48 token ids are equal.
- "Write a Rust function that reverses a string.", raw: the first 36 of 48 token ids are equal. At the next token both runs hold the same three candidates within 0.015 logits, so this is settled as a near-tie.
- In that second run the top-5 logits differ by at most 0.006 for 28 tokens, then by 0.35 at one token, then by less again. A flip between nearly tied experts in the router would look like this. Routing was not measured, so the cause is not proven.
- The 120b has no dequantized run to compare with, because that bank does not fit in memory.

**Tests:** shape tests show that decode gathers 4 rows per token, and a numeric test compares the mxfp4 experts with a host reference. The `iree`-feature library tests pass on GB10 with `MLXCEL_REQUIRE_IREE=1`. Metal and HIP were not run.

**Changed expectation:** `an_unfittable_mxfp4_bank_is_refused_by_name` is now `an_unfittable_nvfp4_bank_is_refused_by_name`, because an mxfp4 bank no longer becomes f32.

## 6. Learning Points

- Text equality hides small numeric drift. Comparing token ids together with top-5 logits showed where two correct dispatches differ, and by how much.
- A constant emitted by a per-chunk helper is repeated for every chunk of the graph.

## 7. Follow-up Actions and Caveats

- Final throughput measurement belongs to #4255.
- The compile test covers softmax routing. An mxfp4 export of a sigmoid-routed family was not compiled or run.
- The jump in logits described in section 5 was not traced to its source.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 25 (without this report) |
| Lines added | +791 |
| Lines deleted | -203 |

| Hash | Type | Message |
|---|---|---|
| `f6701e4ff` | perf | keep mxfp4 expert banks packed on device |
| `449cfb7af` | fix | follow the packed spec rename in the audio loader |
| `0fecdb289`, `4fae0deba` | merge | origin/main |
