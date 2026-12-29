# Technical Report: PR #4617 - MIR decode speed

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4616)
**Languages**: Rust, C++ (Metal), Python, documentation
**Risk Level**: Medium (fused kernels replace code that DeepSeek-V4 and GLM5-Next also run)

## Executive Summary

MIR-11B decodes faster on Apple GPUs with the same tokens. The hyper-connections run as two Metal kernels, a layer with a single routed expert multiplies its weights directly, the draft of self-speculation goes into verification without a CPU wait, and `linear_speculative` drafts 8 tokens by default on Metal instead of 16. Through the server, `ar` is about 1.7 times as fast as `main` and self-speculation 1.8 to 2.6 times.

## 1. Problem Statement

On an M3 Ultra, `main` decoded 14.1 tok/s in `ar` and 18.9 tok/s in `linear_speculative` (code prompt, 128 tokens, command line). Four causes were found:

- Each hyper-connection built its gate, 20 Sinkhorn rounds and collapse from dozens of graph ops, 72 times per token.
- A layer with exactly one routed expert still gathered and routed.
- Self-speculation read the draft on the CPU before it built the verification, and released unused buffers every round.
- A block of 16 cost about 135 ms per round against about 111 ms for a block of 8, for about the same number of accepted tokens.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| **Adopted: two fused Metal kernels for collapse and expand** | The graph ops stay for other backends and for widths other than 4 |
| Port the kernels to CUDA and HIP at the same time | Deferred: nothing was measured there |
| **Adopted: multiply a single expert directly** | Applies on every backend, and only when the expert weight is normalised to 1 |
| Take that weight as 1 without computing it | Kept: it differs from 1 only for a `sqrtsoftplus` gate logit below -57, and MIR's weights bound every logit to 29 in magnitude |
| **Adopted: block 8 for `linear_speculative` on Apple GPUs** | The verification decides every token, so the length changes speed only. It was the fastest of 8, 16 and 32 on code, English and Korean |
| Block 8 everywhere | Rejected: block diffusion, CUDA and ROCm keep 16 |
| Fold draft and verification into one forward pass | Not done: the estimated gain on this hardware is small and was not measured |

## 3. Implementation

| File | Change |
|---|---|
| `src/lib/mlxcelverse/kernels/hyper_connection.{cpp,h}` | Collapse and expand kernels, the former adapted from mlx-vlm (see `NOTICE`) |
| `src/models/deepseek_v4_hyper.rs` | Chooses kernel or graph ops; limits `hc_sinkhorn_iters` to 10,000 for every family that uses it |
| `src/models/deepseek_v4_moe.rs` | Direct path for one routed expert |
| `src/models/mir/generate.rs`, `mir/mod.rs` | Draft stays on the GPU, shared cache-clear cadence, default block length per mode and device |
| `src/commands/generate_mir.rs`, `src/server/diffusion_worker_mir.rs` | Use that default in the command line and the server |
| `scripts/bench_mir_modes.py` | Times `ar`, self-speculation and block diffusion at each block length on any backend |

## 4. Measurements

All on a Mac Studio (M3 Ultra, 512 GB), `lablup/MIR-11B-preview` bf16 loaded as f16, greedy.

### Server, `main` against this PR

One request at a time through `/v1/chat/completions`, thinking off, at most 192 new tokens, one warm-up request, two passes in opposite order. Values are tokens divided by total request time, so they include reading the prompt; each is the mean of the two passes. `main` was a release build; the PR was a `test-fast` build (same optimisation level, no LTO) taken before the review fixes. Block 16 applied to `main` and block 8 to the PR.

| Prompt | `ar` `main` | `ar` PR | `linear_speculative` `main` | `linear_speculative` PR | PR block diffusion |
|---|---:|---:|---:|---:|---:|
| Code 1 | 12.8 | 22.1 | 26.3 | 48.9 | 24.6 |
| Code 2 | 12.8 | 22.1 | 22.8 | 46.5 | 23.5 |
| English 1 | 12.9 | 22.2 | 8.8 | 22.9 | 25.5 |
| English 2 | 12.9 | 22.3 | 11.0 | 28.5 | 14.5 |
| Korean 1 | 12.8 | 22.2 | 12.0 | 28.4 | 15.2 |
| Korean 2 | 12.9 | 22.3 | 11.2 | 27.2 | 14.6 |
| 3,417-token document | 7.6 | 12.9 | 10.8 | 19.3 | 9.6 |

- The answers of `ar` and `linear_speculative` were identical between the two builds, and `linear_speculative` wrote the text of `ar` on all seven prompts.
- For the long prompt, the time to the first token went from 9.9 to 5.8 s in `ar` and from 9.8 to 5.7 s in `linear_speculative`.
- Block diffusion was measured on the PR only, in one pass. It writes its own answer, so its speed is not comparable with the other columns without reading the text. Its time to the first token was about 1.1 s on the short prompts and 6.9 s on the document.

### Command line, per block length

The table in `docs/block-diffusion.md` (128 tokens, one run per cell): at block 8, `linear_speculative` reaches 42.6 tok/s on code, 29.7 on English and 26.8 on Korean, against 23.5, 22.3 and 23.4 for `ar`. Token ids equal those of `ar` in every cell. Block diffusion settled about one token per pass and was slower than `ar` on all three prompts.

### Other

- One forward pass of GLM-5.3-Flash 4-bit went from about 230 to 188 ms.
- Peak memory did not grow: 28.3 GB against 28.4 GB for a 2,000-token answer, and 56.9 GB against 57.7 GB with a 7,145-token prompt.

## 5. Verification

- Teacher-forced logits against `main`: MIR at widths 1, 8 and 256 and GLM-5.3-Flash at 1 and 8 show no top-1 disagreement at a decided position. The one disagreement, at MIR width 1, is a tie.
- DeepSeek-V4-Flash loads and generates; fused kernels against graph ops in one build show no disagreement at 1,627 decided positions of 3,472.
- Review found and fixed, each with a test where the defect could be reproduced: NaN from the collapse kernel when `hc_eps` is 0, an unbounded `hc_sinkhorn_iters` as a Metal loop bound, possible 32-bit overflow of the launch size, a kernel that did not compile for a hidden size of 4, and draft previews that stayed on screen for a median of 0.07 ms (57 ms after the fix).

## 6. Limits and Open Points

- Not measured: CUDA, ROCm, and Apple GPUs other than the M3 Ultra. `scripts/bench_mir_modes.py` measures another device.
- DeepSeek-V4-Flash was not compared with a `main` binary.
- The speedup of self-speculation depends on how much of the draft is accepted, so it varies with the text.

## 7. Learning Points

- Reading an array on the CPU also waits for work queued behind it on the same stream unless that work is scheduled after the read, which is how draft previews disappeared before anyone saw them.
- A checkpoint field that becomes a GPU loop bound needs a limit, because one launch cannot be cancelled.
