# Technical Report: PR #4631 - MIR logits without an f32 copy of the head

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4629)
**Languages**: Rust, C++/Metal, documentation
**Risk Level**: Medium (changes how every MIR pass is scored on Apple GPUs, and the tiling of a Metal kernel that other models call)

## Executive Summary

On Apple GPUs MIR now scores its logits in f32 straight from the half-precision head, for passes of up to 16 rows, and no longer holds an f32 copy of the weight. On an M3 Ultra self-speculation at block 8 is about 10% faster and `ar` about 4%, memory after load is 22.15 instead of 23.31 GB, and teacher-forced traces pick the same token at all 2,304 positions.

## 1. Problem Statement

MIR scores in f32. To do that with `matmul`, the 151936 x 4096 head was widened to f32 at load, so it took 2.49e9 bytes and every pass read all of it. A product with a few rows reads far more weight than input, so its time follows the bytes of the weight: for one row the f32 `matmul` took 3.80 ms, and the existing `row_invariant` kernel, reading the f16 weight and accumulating in f32, took 1.97 ms. A self-speculation round makes two such passes (draft and verify).

## 2. Technical Decisions

### Columns per SIMD group

The kernel loads its input rows once per group of output columns. With one column per group, 8 rows cost twice as much as 4. Sharing the load between four columns removes that step. ms per product, f32 input, f16 151936 x 4096 weight, chained, median of 15:

| Rows | f32 `matmul` | Kernel, 1 column | Kernel, 4 columns |
|---:|---:|---:|---:|
| 1 | 3.80 | 1.97 | 1.96 |
| 4 | 5.25 | 1.84 | 1.86 |
| 8 | 7.59 | 4.06 | 1.91 |

With 8 rows, 2 columns took 2.52 ms and 8 columns 2.08 ms. The shipped rule is `NO = 4` when the input is f32 and has 4 to 8 rows, and 1 otherwise. `NO` does not change the order of any output's sum.

### Why half-precision rows keep one column

The first version tiled every dtype. Other models pass half-precision rows from their verify blocks, and there four columns were at best as fast. us per product, f16 input and f16 weight, chained, best of 9:

| N x K | Rows | 1 column | 4 columns |
|---|---:|---:|---:|
| 1024 x 4096 | 4 | 34.5 | 39.2 |
| 1024 x 4096 | 6 | 35.9 | 63.9 |
| 1024 x 4096 | 8 | 36.7 | 67.0 |

An 8-row verify forward of Inkling 2 Mini took 58.7 ms with the tile and 56.1 ms without it (mean of four medians each, alternating).

### When the f32 copy is made

`score_f32` runs the kernel in runs of 8 rows. Above 16 rows one `matmul` with a widened weight is faster (one evaluation per product, median of 15):

| Rows | f32 `matmul` | Kernel, 4 columns |
|---:|---:|---:|
| 16 | 4.41 ms | 3.94 ms |
| 24 | 4.39 ms | 5.85 ms |
| 32 | 4.38 ms | 7.60 ms |

A block of 32 also decoded 4% slower when scored without the copy. So a pass of more than 16 rows (block 32, more than 16 `ar` requests in one batch, wide traces) makes the copy the first time it needs it, evaluates it there and keeps it. It adds 2.3 GB as mlxcel reports memory (GiB). Where the kernel cannot run at all (CUDA, ROCm, CPU, or K not a multiple of 4), the weight is widened in place at load, as before, so it is never held twice.

### LoRA and bias

The first version sent a head with an active runtime LoRA to the layer's own forward. The weight is no longer f32 there, so `matmul` widened all of it in every pass: 13.4 ms for 8 rows, against 7.9 ms before this change and 2.2 ms through the kernel, plus 2.3 GB of temporary memory. `Linear::add_terms` now adds the LoRA terms and the bias to the base product, however that product was formed.

### A copy that fails

MLX marks an array as evaluated once its kernel is queued. After a GPU command failure the f32 copy therefore counted as ready with nothing written in it, and every later wide pass would have scored from that buffer until the model was unloaded. `eval_all_or_defer` now returns whether its arrays hold their values. A failed copy is dropped, its pass is scored without it (a batch may go on with its other rows), the failure still reaches the next `try_eval`, and the next wide pass tries again. The GPU failure mode comes from reading MLX and was not reproduced; the test forces an allocation failure instead.

## 3. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcelverse/kernels/row_invariant_matvec.cpp` | Four columns per SIMD group for 4 to 8 f32 rows |
| `src/lib/mlxcel-core/src/row_invariant.rs` | `score_f32` (runs of 8 rows) and `try_in_row_chunks` |
| `src/lib/mlxcel-core/src/layers.rs` | `Linear::add_terms`, split out of `Linear::forward` |
| `src/lib/mlxcel-core/src/deferred_eval.rs` | `eval_all_or_defer` returns success |
| `src/models/deepseek_v4_canvas.rs`, `src/models/deepseek_v4.rs` | `MirHead::score` and `product`, the lazy f32 copy, `widen_unless_scored_as_is`, tests |
| `src/lib/mlxcel-core/src/row_invariant_tests.rs` | Every row count from 2 to 16, f32 rows with half-precision weights, last tiles of 1 to 4 columns, `score_f32` |
| `CHANGELOG.md`, `docs/block-diffusion.md` | User-facing line, remeasured speed table, cost of the f32 copy |

## 4. Measurements

M3 Ultra, MIR-11B bf16 loaded as f16, greedy, 128 tokens.

### Tokens per second, `main` / this PR

One run per cell (`scripts/bench_mir_modes.py`); the `main` column comes from an earlier session.

| Prompt | `ar` | self-speculation, block 8 | block 16 | block 32 |
|---|---:|---:|---:|---:|
| Code | 23.5 / 23.9 | 42.6 / 47.1 | 39.3 / 39.6 | 40.2 / 38.9 |
| English | 22.3 / 24.6 | 29.7 / 33.6 | 24.3 / 24.5 | 22.6 / 22.4 |
| Korean | 23.4 / 24.5 | 26.8 / 29.5 | 21.8 / 22.6 | 20.6 / 20.9 |

- In alternating runs on another English prompt, `ar` went from 23.7 to 24.7 tok/s and block 8 from 24.6 to 27.4.
- Block 32 on a shorter code prompt, three alternating pairs, averaged 33.7 on `main` and 33.2 with this PR.
- A later run of the final review build against `main` on the code prompt: `ar` 23.0 to 24.0, block 8 41.9 to 47.1, block 16 39.2 to 39.8, block 32 37.7 to 37.8, with equal token ids.

Self-speculation returned the token ids of `ar` in every cell, and block 8 stays the fastest length.

### Memory

| | `main` | This PR |
|---|---:|---:|
| After load | 23.31 GB | 22.15 GB |
| Peak footprint, code prompt, `ar` and blocks 8 and 16 | 26.4 GiB | 24.1 GiB |
| Peak footprint, code prompt, block 32 | 26.4 GiB | 26.3 GiB |

## 5. Verification

Teacher-forced logit traces (`examples/logit_trace`) against `main` at `cb23301a7`, on the build of `73608f845`. The later commits change neither the f32 tile nor the arithmetic of a head without LoRA.

| Width | Positions | Top-1 disagreement | Decided positions (gap at least 2.0) |
|---:|---:|---:|---:|
| 1 | 256 | 0 | 0 / 88 |
| 8 | 512 | 0 | 0 / 197 |
| 16 | 512 | 0 | 0 / 198 |
| 32 | 1,024 | 0 | 0 / 429 |

- The largest logit difference is 0.0001.
- A server with `--parallel 20` gave 20 concurrent `ar` requests the same answers as one at a time; the footprint went from 23 to 26 GB once and stayed there.
- Wrong tile offsets, a wrong sum order in a tile and an ignored row limit each fail a test; the failed-copy test fails with the old behavior.
- On `7f6054ff9`: 849 library tests of the kernel, the models that use it, LoRA and `mlxcel-core` passed (13 ignored), plus the 6 guard-coverage tests, workspace clippy and fmt. After that commit only a doc comment changed in the code.
- After that commit this branch changed only a doc comment in the code. With `main` merged at `ffe064815` (#4632, which changes the DeepSeek-V4 loader), the library tests filtered to `deepseek_v4`, `models::mir` and `row_invariant` passed (317, 6 ignored), as did workspace clippy, and `mir-11b-preview-mlx-4bit`, whose quantized head does not use the new path, returned the same 64 token ids in `ar` and `linear_speculative`.

## 6. What Was Tried and Left Out

- The same kernel for the query projections: no gain, or slightly slower.
- Tiling half-precision rows (section 2).
- Scoring a block of 32 without the copy: 4% slower.
- Removing one section at a time shows where the 99 ms of a block-8 round goes: about 43 ms in the feed-forward layers, 37 ms in attention and 12 ms in the hyper-connections, most of it reading weights. These were not changed here.

## 7. Limits and Open Points

- CUDA and ROCm were not run. They widen the head at load, as before.
- Apple chips other than the M3 Ultra were not measured.
- A real LoRA adapter was not run on MIR; the adapter path is covered by tests with a synthetic head.
- A quantized head takes the layer's own forward, as before. DeepSeek-V4 itself does not score through this path.
- The full `make verify` was not run.
- Older and unchanged: a head weight or bias of the wrong shape, or a failed evaluation of the widened head at load, ends the process instead of the load. When a batch step fails on the GPU and its rows are sampled one by one, only the first row gets the error.

## 8. Learning Points

- A product with few rows is bounded by reading the weight, so widening a weight to accumulate in f32 costs speed as well as memory. A kernel can read the narrow weight and accumulate wide.
- A tiling that helps one input dtype can slow another; measure every dtype that reaches the kernel.
- An array that MLX counts as evaluated may hold nothing after a GPU failure, so anything cached past a request has to check the evaluation result.
