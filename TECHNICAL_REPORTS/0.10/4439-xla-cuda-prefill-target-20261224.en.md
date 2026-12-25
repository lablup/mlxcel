# Technical Report: PR #4439 - Compile the CUDA prefill for the GPU that runs it

**Date**: 2026-12-24
**Status**: Complete, report recorded before merge (closes #4365)
**Languages**: Rust, C, documentation
**Risk Level**: Medium (changes the compiled prefill of every OpenXLA model on CUDA; other devices and all decode graphs keep their flags)

## Executive Summary

The OpenXLA backend needed 21 to 86 s to prefill a 512-token prompt on large 4-bit checkpoints on a GB10. `iree-compile` was never told which GPU it compiles for, and its default is `sm_60`, a GPU without tensor cores. The loader now asks the IREE CUDA device for its compute capability and compiles the prefill for it. Gemma 4 31B goes from 21.1 s to 2.1 s and GLM-4.5-Air from 69 s to 18 s.

## 1. Problem Statement

The issue listed five candidate causes. They were tested one at a time before any code changed, on Gemma 4 31B (dense), GLM-4.5-Air (MoE) and, for the f32 test, Gemma 4 E4B. `nsys` showed that matmuls are 99% of the GPU time of the 31B prefill and 81% on GLM. The compiled PTX held no `mma.sync` instruction at all.

## 2. Measurements

512-token prompt, capacity 640 unless noted, server engine, medians. The first two rows are from an idle box, the other three from a host shared with other builds.

| Checkpoint | Before | After |
|---|---|---|
| gemma-4-31b-it-4bit | 21.05 s | 2.06 s |
| glm-4.5-air-4bit | 69.0 and 69.5 s | 18.20 s |
| llama-4-scout-17b-16e-instruct-4bit | 85.01 s | 14.91 s |
| gemma-4-e4b-it-4bit (capacity 1024) | 4.87 s | 0.60 s |
| gemma-4-e2b-it-4bit (capacity 1024) | 2.30 s | 0.30 s |

All runs, with ranges, `mlxcel generate`, decode and the MLX baseline: `docs/benchmark_results/xla-cuda-prefill-gb10-2026-12-24.md`.

GPU time of one prefill:

| Checkpoint | Group | Before | After |
|---|---|---|---|
| gemma-4-31b-it-4bit | Matmuls | 20.37 s | 1.53 s |
| glm-4.5-air-4bit | Expert matmuls | 50.50 s | 4.31 s |
| glm-4.5-air-4bit | Expert dequantization and transposes | 12.17 s | 11.97 s |

Memory does not change: the 31B run peaks at 84 GiB before and 82 GiB after, of which the dequantized weights are 64.2 GB.

## 3. Technical Decisions

| Option | Assessment |
|---|---|
| A constant `sm_80` | Rejected: as fast on a GB10, but IREE's `sm_80` description assumes 163 KB of shared memory where the GB10 has less, and it fails on an older GPU |
| Ask `mlxcel-core` for the capability | Rejected: it knows the device only in a build with the `cuda` feature, which an OpenXLA CUDA build does not need |
| `--iree-opt-level=O2` or aggressive fusion | Rejected: `O2` alone was slower (27 s) and within the spread on top of the target; aggressive fusion changed nothing |
| The new target for decode too | Left out: decode ran at the same speed with either target at batch 4 |
| **Adopted: the device's own target, prefill only** | The newest target IREE knows that is not newer than the GPU |

## 4. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcel-xla/csrc/xla_iree.c` | `xla_cuda_compute_capability` queries the IREE CUDA device |
| `src/lib/mlxcel-xla/src/iree_cuda_target.rs` | Maps the capability to a target IREE 3.14 knows and adds the flag |
| `src/lib/mlxcel-xla/src/iree.rs` | `member_compile_flags` separates the prefill flags from the decode flags; every prefill member of a bundle uses them |

An unlisted GPU takes the newest older target (`sm_89` for Hopper's `sm_90`). An unreadable capability gives one warning and the old flags. A bundle that embeds a `compute_80` kernel stays on `sm_80`.

## 5. Verification

- With no capability the compiled prefill holds no `mma.sync`, with the GB10's it does (`the_cuda_prefill_uses_tensor_cores`). Two more tests cover the flags and the target choice.
- 48 greedy tokens are identical on E2B, E4B, Scout and GLM-4.5-Air, and on 31B with a chat-format prompt. On 31B with a raw run-on prompt they differ from token 23 on, and not as a near-tie. The old output is the outlier there: the old engine picks the new token when decode starts later, and the old server engine ranks it first. Why the old run drifted was not found.
- 461 distinct cached prefill graphs of many families compile with `sm_121`.
- `mlxcel-xla` unit tests on the merged tree: 576 `emitter::` and 62 `iree` tests pass; 37 ignored tests were not run.

## 6. Caveats and Follow-ups

- On GLM-4.5-Air 12 s of the remaining 17.5 s dequantize expert weights, and all 128 experts run for each position (#3591).
- Vision and audio encoders are compiled apart from the bundle and still use the default target.
- The largest transient buffer of the 31B prefill is a 2.6 GiB f16 copy of the output head, made on every prefill.
- Other NVIDIA GPUs, Metal and ROCm were not run.
