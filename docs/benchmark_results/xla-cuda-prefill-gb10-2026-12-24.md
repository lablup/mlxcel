# OpenXLA prefill compiled for the running GPU, GB10 CUDA (2026-12-24)

Issue #4365. The OpenXLA CUDA prefill was compiled for `sm_60`, IREE's default target, which has no tensor cores. It is now compiled for the compute capability of the GPU that runs it. This page has the attribution, the timings before and after with an MLX baseline, the memory use and what stays slow.

## Host

NVIDIA GB10 (sm_121), IREE 3.14.0, release build with `--features cuda,xla-iree`, main at `dca5b95bf` and the same tree with this change. "Before" is the changed binary with the added flag removed from its `iree-compile` calls, so both arms run the same code. Prompts are 512 token ids (513 or 514 with BOS in `mlxcel generate`), greedy, default precision. Every GPU command ran under `gpu-lock`. Metal and ROCm were not run.

## Before and after

On the idle box, before these runs, the server engine gave:

| Checkpoint, capacity 640 | Before | After | Faster by |
|---|---|---|---|
| gemma-4-31b-it-4bit | 21.05 s (20.90 to 25.68, five prefills) | 2.06 s (1.90 to 2.82, five prefills) | 10x |
| glm-4.5-air-4bit | 69.0 and 69.5 s | 18.20 s (18.02 to 18.36, four prefills) | 3.8x |
| gemma-4-e4b-it-4bit | 2.98 and 2.96 s | 0.46 and 0.43 s | 6.7x |

The before and after runs below cover all five checkpoints. The host was shared by then: other sessions were compiling, with a 1-minute load of 5 to 36. Before and after runs alternate, each in a new process. Cells are medians with the range in brackets, in seconds, from three runs each (six for the 31B server engine).

| Checkpoint, capacity | Server engine before | After | `mlxcel generate` before | After | MLX |
|---|---|---|---|---|---|
| gemma-4-31b-it-4bit, 640 | 23.12 (21.98 to 26.52) | 3.40 (2.71 to 5.61) | 13.89 (12.33 to 14.54) | 2.61 (1.85 to 6.64) | 1.78 (1.21 to 2.74) |
| glm-4.5-air-4bit, 640 | 71.00 (70.49 to 71.57) | 19.57 (18.27 to 20.21) | 68.36 (68.18 to 70.05) | 18.76 (18.45 to 18.79) | 20.86 (9.36 to 25.09) |
| llama-4-scout-17b-16e-instruct-4bit, 640 | 85.01 (84.71 to 85.11) | 14.91 (14.85 to 15.62) | 85.48 (83.66 to 85.49) | 15.33 (14.89 to 16.54) | 8.21 (3.60 to 38.52) |
| gemma-4-e4b-it-4bit, 1024 | 4.87 (4.72 to 4.99) | 0.60 (0.54 to 0.64) | 2.86 (2.84 to 2.97) | 0.42 (0.41 to 0.45) | 0.99 (0.66 to 10.12) |
| gemma-4-e2b-it-4bit, 1024 | 2.30 (2.29 to 2.32) | 0.30 (0.27 to 0.30) | 1.63 (1.60 to 1.63) | 0.22 (0.21 to 0.23) | 0.86 (0.62 to 7.59) |

The MLX column pools three to seven runs, also on the shared host. MLX maps the weights lazily, so its prefill can include reading them from disk, which explains the wide ranges; the fastest run is the better guide (1.2 s, 9.4 s, 3.6 s, 0.66 s and 0.62 s from top to bottom). By that measure 31B is now within about 1.5 to 2 times of MLX, GLM is 2 times slower and Scout 4 times slower, while E4B and E2B are faster than MLX.

`mlxcel-server` itself, on the branch merged with main, answered a 514-token `/v1/completions` request for one token on gemma-4-e4b-it-4bit (capacity 1024) in 4.71 s before (four requests, 4.70 to 4.71) and 0.54 s after (0.54 to 0.55). The 16-token replies are identical.

### Decode

| Checkpoint | Server engine before (steps/s, 4 rows) | After | `mlxcel generate` before (tok/s) | After |
|---|---|---|---|---|
| gemma-4-31b-it-4bit | 0.50 (0.36 to 0.57) | 0.40 (0.34 to 0.51) | 1.65 (1.58 to 1.67) | 1.66 (1.36 to 1.68) |
| glm-4.5-air-4bit | 0.25 (0.25 to 0.25) | 0.24 (0.23 to 0.25) | 0.84 (0.80 to 0.88) | 0.87 (0.87 to 0.88) |
| llama-4-scout-17b-16e-instruct-4bit | 0.24 (0.23 to 0.24) | 0.21 (0.19 to 0.25) | 0.39 (0.39 to 0.40) | 0.40 (0.39 to 0.40) |
| gemma-4-e4b-it-4bit | 1.85 (1.62 to 2.81) | 2.56 (2.25 to 2.80) | 5.28 (5.10 to 5.32) | 5.27 (4.89 to 5.30) |
| gemma-4-e2b-it-4bit | 6.31 (5.93 to 6.78) | 6.41 (5.82 to 6.54) | 10.72 (10.49 to 10.80) | 10.69 (10.44 to 11.09) |

The decode graphs and flags do not change. The ranges overlap except for the GLM server engine, where they miss each other by under 0.01 steps/s; on the idle box it ran at 0.24 to 0.26 before and 0.26 to 0.27 after.

## One factor at a time

| Checkpoint | Change | Prefill |
|---|---|---|
| gemma-4-31b-it-4bit | none (before) | 20.9 to 21.3 s (first run after a cold load: 25.7 s) |
| | `--iree-cuda-target=sm_121` | 1.90 to 2.07 s (first run: 2.82 s) |
| | `--iree-cuda-target=sm_80` | 1.88 and 2.05 s |
| | `--iree-opt-level=O2` | 27.2 and 27.1 s |
| | `sm_121` and `O2` | 1.99 and 1.79 s |
| | aggressive fusion | 20.9 and 20.8 s |
| | capacity 1024 | 33.4 s |
| | capacity 1024, `sm_121` | 3.43 s |
| glm-4.5-air-4bit | none (before) | 69.0 and 69.5 s |
| | `sm_121` | 18.0 to 18.4 s |
| | `sm_121`, `MLXCEL_XLA_MOE_PREFILL_CHUNK=24` | 18.8 and 18.6 s |
| gemma-4-e4b-it-4bit | none (before) | 2.98 and 2.96 s |
| | `sm_121` | 0.46 and 0.43 s |
| | `MLXCEL_XLA_PRECISION=f32` | 5.92 and 5.88 s |

The box was otherwise idle for these runs.

## GPU time by dispatch group (`nsys`, one prefill)

| Checkpoint | Group | Before | `sm_121` |
|---|---|---|---|
| gemma-4-31b-it-4bit | MLP matmuls | 14.26 s | 1.12 s |
| | Attention projections | 5.96 s | 0.36 s |
| | All dispatches | 20.52 s | 1.67 s |
| glm-4.5-air-4bit | Expert matmuls | 50.50 s | 4.31 s |
| | Expert dequantization and transposes | 12.17 s | 11.97 s |
| | All dispatches | 68.69 s | 17.49 s |

## Causes considered

| # | Hypothesis | Verdict |
|---|---|---|
| 1 | Every MoE expert runs for every position | Confirmed as a MoE multiplier, not the common cause. All 128 GLM experts are dequantized and run where 8 are selected per position. After the target change this work is 16.3 s of 17.5 s. |
| 2 | Padding to the capacity | Confirmed, secondary. 640 to 1024 costs 1.6 times before and about 1.7 times with `sm_121`, close to proportional. |
| 3 | Slow contraction code on CUDA | Confirmed, dominant. Matmuls are 99% of the GPU time on 31B and 81% on GLM. Aggressive fusion changes nothing, and `O2` alone is slower. |
| 4 | Unfused expert dequantization | Confirmed, second on MoE. 12 s on GLM either way: 18% of the GPU time before, 68% with `sm_121`. A chunk of 24 experts does not help. |
| 5 | f32 work | Rejected. The matmuls already take f16 inputs, and forcing f32 on E4B doubles the time. All softmaxes on 31B take 20 ms. It was not run on 31B, whose f32 weights do not fit. |

## Memory

Used system memory (unified, `MemTotal - MemAvailable`) in GiB:

| Checkpoint, capacity | Before load | After load | Prefill peak before | Prefill peak, `sm_121` |
|---|---|---|---|---|
| gemma-4-31b-it-4bit, 640 | 9.0 / 11.1 | 70.4 / 73.7 | 83.8 | 82.0 |
| gemma-4-31b-it-4bit, 1024 | 11.3 / 11.0 | 70.4 / 72.6 | 81.0 | 78.9 |
| glm-4.5-air-4bit, 640 | 8.3 / 9.6 | 76.8 / 77.6 | 83.5 | 83.5 |
| gemma-4-e4b-it-4bit, 640 | 9.0 / 10.1 | 22.1 / 21.2 | 24.3 | 23.4 |

Pairs are before / `sm_121`. The peak covers the whole run, including the first decode steps, and other processes move the baseline by 1 to 3 GiB, so the target change has no visible effect on memory.

- **Resident weights dominate.** The dense 31B weights are uploaded dequantized: 64.2 GB for an 18 GB 4-bit checkpoint. GLM keeps its experts packed and uploads 71.9 GB.
- **The largest prefill transient is the output head, not the attention scores.** The compiler reserves 2.7 GiB of transient memory for the 31B prefill, of which 2.6 GiB is an f16 transposed copy of the f32 embedding table (262144 x 5376), made on every prefill. On GLM the same copy of the output head is 1.2 GiB out of a 1.2 GiB reservation; the expert slices (132 MiB each in f32) reuse the same space.
- **Attention scores are f32** (the softmax and the matmul result), with an f16 copy for the value matmul. On 31B one layer takes 50 MiB at capacity 640 and 128 MiB at 1024. By the same shapes it would be 2 GiB at 4096, which was not run.
- **The returned KV is f32:** 1.2 GiB at capacity 640 and 1.9 GiB at 1024 on 31B.

## Compile time and artifacts

| Checkpoint | Prefill compile before | After | Artifact before | After |
|---|---|---|---|---|
| gemma-4-31b-it-4bit | 11.4 s | 11.4 s | 5.22 MB | 4.72 MB |
| gemma-4-e4b-it-4bit | 13.0 s | 15.0 s | 8.51 MB | 7.72 MB |
| gemma-4-e2b-it-4bit | 10.9 s | 12.9 s | 8.04 MB | 7.29 MB |
| llama-4-scout-17b-16e-instruct-4bit | 71.3 s | 77.1 s | 3.04 MB | 2.68 MB |
| glm-4.5-air-4bit | 133.7 s | 164.2 s | 4.19 MB | 3.69 MB |

One compile each of the `mlxcel generate` prefill at capacity 640, some of them while other jobs ran on the host, so read the times as rough. In an earlier pair the GLM server prefill took 116.0 s and 128.6 s. Decode artifacts keep the same size.

As a compile check, 461 distinct prefill graphs cached by earlier runs of many families were compiled with `sm_121`, and all 461 compiled. 6 more that embed native PTX were skipped, since the change does not reach them.

## Greedy output

48 greedy tokens with `xla_traj_dump` before and `xla_oracle_check` after, capacity 640, single-sequence engine:

| Checkpoint | Prompt | Result |
|---|---|---|
| gemma-4-e2b-it-4bit | raw, 514 tokens | exact |
| gemma-4-e4b-it-4bit | raw, 514 tokens | exact |
| llama-4-scout-17b-16e-instruct-4bit | raw, 512 tokens | exact |
| glm-4.5-air-4bit | raw, 512 tokens | exact |
| gemma-4-31b-it-4bit | chat format, 526 tokens | exact |
| gemma-4-31b-it-4bit | raw, 514 tokens | differs from token 23 on, not a near-tie |

The raw prompt is a run-on text without a chat template, and on 31B the reply is mostly repeated slashes, with MLX as well. At token 23 the old engine picks token 1852 where the new one picks 18753. The old token is the outlier: it appeared only when the old engine decoded all 23 steps in one run (4 of 4 runs). The old engine picks 18753 when decode starts at token 12, 20, 22 or 23, and the old server engine ranks 18753 first and 1852 more than 12 logits lower. The new build picks 18753 in both engines from all five starting points. Why the old single-sequence run drifted there was not found.

## What stays slow

On GLM-4.5-Air 12 s of the remaining 17.5 s dequantize the expert weights, and all 128 experts run although each position selects 8. See #3591.
