# PR #4361 - Stop every pieced DFlash prefill when the client disconnects

**Date**: 2026-12-24
**Status**: Complete (closes #4354)
**Languages**: Rust, Markdown
**Risk Level**: Low to medium (touches the prefill of nine DFlash targets; an uncancelled prefill runs the same pieces, evaluations and captures)

## Executive Summary

When a client left while a DFlash burst was prefilling a long prompt, only Muse Glimmer stopped. Qwen3, Llama, Raon-1 mini, Qwen4 and Inkling 2 now stop before their next prefill piece too. On Inkling 2 mini, with a 9,005-token prompt in 256-token pieces, the next request waited about 11 s before the change and 0.4 s after it.

## 1. Problem

The burst owns the model worker. A prompt that nobody waits for any more kept it busy until the whole prompt was processed, and queued requests waited.

## 2. Root Cause

`DFlashTargetModel::prefill_burst` received the cancellation flag, but five implementations ignored it, and the four loops behind them had no parameter for it.

## 3. Changes

- **Pieced prefills**: the four loops read the flag before every piece, a one-piece prompt included, and return `None` once it is set. The caller already turned `None` into the cancellation error and put the drafter back.
- **One-forward prefills**: Qwen 3.5, LFM2, Laguna and DeepSeek-V4.1 read the flag once, before their only forward.
- **Raon-1 mini**: the capture window of its caches is restored on the cancelled path as well.
- **Offline drivers**: they pass a flag that is never set.
- **Test hooks**: the recorder of prefill forwards moved from Muse Glimmer to `models::prefill_test_support`.

## 4. Verification

Measured on an Apple M3 Ultra (Metal) with release builds. A streaming request is closed after 1 s and a short request follows; seconds until the short request is answered, three runs each:

| Target | Prompt | Alone | Before | After |
|---|---|---|---|---|
| Inkling 2 mini, `--prefill-chunk-size 256 --no-cache-prompt` | 9,005 tokens | 0.26 | 10.65, 12.57, 10.81 | 0.42, 0.39, 0.38 |
| Raon-1 mini 4-bit with DFlash2, `--checkpoint-min-step 512` | 7,805 tokens | 0.06 | 4.02, 3.88, 3.82 | 0.12, 0.11, 0.10 |

Uncancelled greedy text is the same before and after on both. One test per loop, a Qwen3 and Llama test through the burst, and a one-forward test fail with the checks removed. Not run: CUDA, Linux, real checkpoints of Qwen3, Llama and Qwen4 (no drafter on the test machine), the full test suite.

## 5. Limits and follow-ups

- **Raon-1 mini** opts out of chunked prefill. Its prompt is cut only at prompt-cache snapshot points, so with `--no-cache-prompt` the wait stays at 3.3 s. `--checkpoint-min-step` adds points, at most 16 and the ones nearest the end of the prompt.
- **MTP** prefills take no cancellation flag (`MtpTarget::prefill_and_seed`) and run to their end.
- The equal-length batched prefill is one forward and still runs when every row is already cancelled.
