# Technical Report: PR #4630 - Window bands for MIR and DeepSeek-V4 prefill

**Date**: 2026-12-29
**Status**: Complete, report recorded before merge (closes #4628)
**Languages**: Rust, documentation
**Risk Level**: Medium (changes the attention path of every MIR and DeepSeek-V4 prompt chunk longer than 192 tokens)

## Executive Summary

MIR-11B and DeepSeek-V4 read long prompts faster and with less memory. A prompt chunk longer than 192 tokens is attended in bands of 128 queries, and each band scores only the local keys its sliding window can see. On an M3 Ultra a 3,643-token MIR-11B prompt went from 6,348 to 4,613 ms and its peak memory from 30.6 to 27.5 GB. A 3,762-token DeepSeek-V4-Flash 4-bit prompt went from 16.2 to 13.9 s.

## 1. Problem Statement

MIR-11B has a sliding window of 256 tokens (DeepSeek-V4-Flash: 128), but a chunk of L tokens scored every query against up to 255 + L local keys and masked all but 256 of them. At the default chunk of 2,048 tokens most of that work was thrown away, and reading a 3,643-token prompt took 6.29 s against 4.91 to 4.99 s with a chunk of 512.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| **Adopted: split the queries of a chunk into bands, each with its own run of local keys** | Applies to the dense path and the `index_topk` path on every backend; the dropped keys were masked, so results agree up to rounding |
| Shrink the default prefill chunk | Rejected: a chunk of 512 stops at about 4.9 s and makes the projections slower |
| **Adopted: bands of 128** | One run each on an early prototype, 3,643 tokens: 64 rows 4.48 s, 128 rows 4.50 s, 256 rows 4.62 s, 512 rows 4.90 s. 64 rows gained nothing useful |
| **Adopted: keep chunks up to 192 rows in one pass** | Splitting 129 to 192-token chunks made MIR-11B 1 to 7% slower than `main` |
| Build each band mask directly instead of slicing the whole-chunk mask | Not done: 4,614 against 4,613 ms |

## 3. Implementation

| File | Change |
|---|---|
| `src/models/deepseek_v4_attention.rs` | `window_bands` gives each band its queries and first key; `attend` splits a masked forward longer than `MAX_UNSPLIT_ROWS` (192) into bands of `BAND_ROWS` (128) and slices the query, keys, mask, `topk` and pool mask of each |
| `src/models/deepseek_v41_attention.rs` | `attend_window` uses the same `window_bands` (it already worked in window-sized chunks) |
| `src/models/deepseek_v4_tests.rs` | Band ranges, banded against single-pass attention, and a long chunk through the whole model, including windows of 1 and `i32::MAX` |
| `CHANGELOG.md`, `docs/block-diffusion.md` | User-facing line and time to the first token |

The pooled rows, the attention sinks and the masks are unchanged. A forward without a mask is not split, so single-token decode, block diffusion passes and self-speculation passes are as before.

## 4. Measurements

All on a Mac Studio (M3 Ultra, 512 GB), MIR-11B bf16 loaded as f16, `main` at `cb23301a7`.

### Prompt reading

| Prompt | `main` | This PR |
|---|---:|---:|
| MIR-11B, 644 tokens | 856 ms | 791 ms |
| MIR-11B, 1,483 tokens | 2,227 ms | 1,758 ms |
| MIR-11B, 3,643 tokens | 6,348 ms | 4,613 ms |
| MIR-11B peak memory, 3,643 tokens | 30.6 GB | 27.5 GB |
| MIR-11B server, about 3,620 tokens | 6,350 ms | 4,614 ms |
| DeepSeek-V4-Flash 4-bit, 3,762 tokens | 16.2 s | 13.9 s |
| DeepSeek-V4-Flash peak memory, 3,762 tokens | 157.2 GB | 153.9 GB |
| DeepSeek-V4-Flash server, about 3,640 tokens | 14.4 s | 12.2 s |

MIR `generate` rows are medians of 4 runs, the V4-Flash server row of 3, and the V4-Flash `generate` row is the mean of 2.

### Short prompts in the server, after the 192-row threshold

| Prompt tokens | 130 | 160 | 192 | 224 | 256 |
|---|---:|---:|---:|---:|---:|
| `main` | 243 ms | 260 ms | 278 ms | 348 ms | 416 ms |
| This PR | 244 ms | 258 ms | 278 ms | 316 ms | 371 ms |

### Without chunking

With `MLXCEL_PREFILL_CHUNK=0`, one run each, a 9,571-token MIR-11B prompt took 44.8 s and 193.3 GB of peak memory on `main`, and 14.0 s and 44.5 GB with this PR.

## 5. Verification

Teacher-forced logit traces against `main` (`examples/logit_trace`), top-1 disagreement at decided positions (gap at least 2.0):

| Trace | MIR-11B | DeepSeek-V4-Flash 4-bit |
|---|---:|---:|
| 5,145 consecutive tokens in chunks of 1,029, which reaches the `index_topk` path | 0 / 2,169 | 0 / 2,699 |
| One 2,048-token chunk | 0 / 1,582 | 0 / 1,924 |
| 512-token chunks (0 to 1,536 tokens before each) | 0 / 788 | 0 / 960 |

- At one MIR position every logit moved by the same 6.1; the probabilities did not (target loss 0.3578 and 0.3579).
- The 64-token greedy answers to the 3,643-token prompt equal those of `main` in `ar` and `linear_speculative`.
- The band test fails when a band's first key is one too late, and when a band gets the wrong rows of `topk`, the pool mask or the mask.
- Security review: no CRITICAL, HIGH or MEDIUM finding. The one LOW gap, untested window limits, was fixed. In the server a short request and prompts of 2,998 and 4,052 tokens returned the same text together as alone.
- On the final tree the DeepSeek-V4, V4.1, MIR and GLM5-Next library tests (340 passed, 4 ignored), the MLX guard coverage test (6 passed), workspace clippy, fmt and 17 static CI checks pass.
- The two ignored real-checkpoint MIR tests passed during the implementation review. The full `make verify` was not run.

## 6. Limits and Open Points

- MIR-11B prompts of about 370 to 381 tokens are slower: 560 ms against 516 ms on `main`. MLX submits one more command buffer there; `main` takes the same step from 384 tokens, and larger `MLX_MAX_OPS_PER_BUFFER` and `MLX_MAX_MB_PER_BUFFER` remove it.
- Apple M5 and newer were not measured. MLX has a fused kernel for 512-wide heads on some chips that needs at least 1,024 query rows, which bands of 128 never reach, so a slowdown there cannot be ruled out.
- CUDA and ROCm were not run.
- DeepSeek-V4.1 was not run on a real checkpoint.
- Older and unchanged: to select `index_topk`, MIR scores every pooled row as f32 `[1, 64, chunk, context / 4]`. By that shape one such array takes 8.6 GB for a 2,048-token chunk at 64K tokens of context. This was calculated, not measured.

## 7. Learning Points

- A mask hides keys from the softmax but not from the work: with a sliding window, the keys of a chunk should be cut to the window before scoring.
- Splitting a forward adds launches, so it needs a lower bound on chunk length, found by measuring short prompts.
