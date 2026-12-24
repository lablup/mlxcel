# PR #4384 - Stop cancelled MTP prefills and honor seeds with filters

**Date**: 2026-12-24
**Status**: Complete (closes #4377)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes the prefill interface of every MTP target, and the prefill layout of the Qwen 3.5 family)

## Executive Summary

A client that left while an MTP request was prefilling a long prompt kept the model worker busy to the end of the prompt. A sampled MTP request with a `seed` and a filter such as `top_k` gave a different text on every run. Both are fixed. On an M3 Ultra the next request now waits as long as it does without a drafter: 1.15 s instead of 7.2 s on Gemma 4 12B, 3.6 s instead of 11.7 s on Qwen 3.8 27B.

## 1. Problem

- **Cancel**: the burst owns the model worker, and the MTP prefill had no way to learn that its client had left.
- **Seed**: five requests with the same seed and filters gave two to five different texts, on the server and offline.

## 2. Root Cause

- `MtpTarget::prefill_and_seed` took no cancellation flag, so neither the tick slice nor the burst could stop it.
- A request with a filter draws its first token from MLX's shared key sequence. The classic and DFlash paths restart that sequence from the seed; the MTP path did not.

## 3. Changes

- **Cancel**: `prefill_and_seed`, `prefill_and_seed_batched` and `begin_session` take the flags and return `None` when stopped. Linear-verify Gemma 4, Mellum, Nemotron-H, the Qwen 3.5 family and Qwen4-exp check before every piece. The other Gemma 4 targets, Inkling and GLM-4.7-Flash check once before their single forward.
- **End of the request**: a new `BurstOutcome::Cancelled` sends `Request cancelled: client disconnected`, keeps the drafter, releases the sequence once and stores nothing in the prompt cache. DFlash prefill cancels use it too.
- **Seed**: `begin_session` restarts the sequence right before the prefill, only for samplers that read it. Rows of a batched Gemma 4 window each get the first token of their own single run.
- **Qwen 3.5 prefill**: it now uses the classic pieces and projects only the last row. The state after a 5,300-token prompt equals classic's in all 144 tensors; one forward differed in 127. Peak prefill memory fell from 3,594 MB to 1,791 MB.

## 4. Verification

Release builds on an Apple M3 Ultra (Metal). Seconds until a short request is answered after a client left 1 s into a long prompt:

| Target | Prompt | Before | After | Without a drafter |
|---|---|---|---|---|
| Gemma 4 12B 4-bit | 7,001 tokens | 7.19-7.20 | 1.15 | 1.11-1.12 |
| Qwen 3.8 27B 4-bit | 5,300 tokens | 11.70-11.72 | 3.62-3.63 | 3.67-3.68 |
| Qwen3.8-Flash-Next 4-bit | 6,400 tokens | 4.96-5.00 | 0.94 | 0.90-0.91 |

The same seed with filters gives one text on all three, on the server and offline. Each new test fails when its part of the fix is removed.

Not run: CUDA, ROCm, the full test suite, and real checkpoints of Mellum, Nemotron-H, Inkling, GLM-4.7-Flash, Gemma 4 31B and 26B A4B, and Qwen4-35B-A3B.

## 5. Limits and follow-ups

- **Changed text**: on prompts longer than one piece, Qwen 3.8 27B text differs from before and now equals the text without a drafter.
- **First token against a server without a drafter**: the MTP exactness gate can turn `qmv_wide` off, which changes the logits. With `MLXCEL_QMV_WIDE=0` on both sides, 40 of 40 seeds agree on all three targets. With the default kernel it is 15 of 40 on Gemma 4 12B and 32 of 40 on the two Qwen targets.
- **Single-forward targets** cannot be stopped once the forward has started.
- A seeded request with filters restarts the shared sequence even if its client then leaves during the prefill.
