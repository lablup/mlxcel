# PR #4458 - Correct speculative cache keys, counters and final events

**Date**: 2026-12-25
**Status**: Complete (closes #4453)
**Languages**: Rust, Markdown
**Risk Level**: Medium (what a speculative burst stores in the prompt cache, and when a window answers its rows)

## Executive Summary

Four defects of speculative serving are fixed. A burst whose token the thinking budget had replaced stored a prompt-cache entry under tokens its state did not hold. A failed MTP slice counted 0 generated tokens. The `spec_decode_*` counters of the MTP slice were too high. A request that stopped early in a batched window got its final event only when the longest request ended: in a Qwen 3.5 window of four, that event now comes at 2.7 s instead of 20.2 s.

## 1. Changes

| Item | Problem | Change |
|---|---|---|
| Prompt cache | The budget replaces a token for the client, but the round loop goes on from the model's own token. The end-of-reply entry ignored the difference. | `BurstStreamState::replaced_at` records the first replaced position, and no stored key reaches it. |
| Failed slice | `fail_inflight_slice_job` recorded 0 tokens. | It records the tokens the client already got. |
| Draft counters | The slice recorded `block_size` drafts per step, including probe rounds and classic steps. | `MtpStepOutput` carries the session's own counts per step. |
| Late final event | Rows of an equal-length DFlash or batched MTP window were answered when the window ended. | `BurstWindow` answers a row in the round that ends it. Its cache slot stays until the window ends, because the batched forward keeps the row. |
| ADR 0007 | The "Seed scope" row was out of date. | It states when the server restarts the global sequence. |

## 2. Design decisions

- **Shorten the entry where the state can be cut.** The issue proposed storing nothing after a replaced token. That was built first, and on a 3.3k-token Gemma 4 chat it raised the turn 2 prompt time from 176 ms to 3534 ms, because Gemma 4 stores no entry during its prefill. Detached KV is cut to the matched length when a request adopts it, so it can be stored under the tokens before the replaced one.
- **Snapshot families store nothing at the end of such a burst.** A snapshot carries the whole state and cannot be shortened in general. Entries the prefill stored remain.
- **A failed window keeps the answers it already gave,** but nothing of it enters the prompt cache.

## 3. Results

Apple M3 Ultra, Metal, greedy, release builds of the parent commit and the branch.

`qwen3.5-4b-4bit` with DFlash, equal-length window of four. Texts and token counts are identical.

| Request | Final event before | Final event after |
|---|---|---|
| stops after 67 tokens | 20.22 s | 2.74 s |
| stops after 155 tokens | 20.22 s | 5.52 s |
| runs to 600 tokens | 20.22 s | 18.37 s |
| runs to 600 tokens (longest) | 20.22 s | 19.80 s |

`gemma-4-12b-it-4bit` with its assistant:

| Measure | Before | After |
|---|---|---|
| turn 2 prompt time, budget 24 | 176 ms | 176 ms |
| drafted / accepted for one 512-token reply | 776 / 317 | 582 / 318 |
| 512-token reply, default slice | 71 to 80 tok/s | 77 to 80 tok/s |

The counters now equal the response's own `draft_n` and `draft_n_accepted`. The 512-token reply is identical.

## 4. Behavior to know about

- A reply the budget cut is reusable only up to the first replaced token.
- Resuming from generated state can still move a greedy reply at a near tie. With budget 24 the second reply differs from a cold run at token 54, where the cold run has an exact tie. A plain request over the same 64-token prefix picks the same other token, so the cause is not a wrong key.

## 5. Review findings fixed

- The cost of storing nothing on Gemma 4 (section 2).
- A window row that ended on a stop token the budget had replaced was still answered late.

## 6. Verification

Seven new tests fail without their fix. The merge commit lists the tests of the merged tree. Not run: CUDA, ROCm, the whole workspace suite, and the batched MTP window on a real checkpoint.

## 7. Open follow-ups

- The run-to-completion MTP burst and both batched windows add nothing to `spec_decode_*`, as the compat manifest documents.
- DFlash counts classic steps as drafts.
- A Gemma 4 burst cut by a stop string in the middle of a round stores nothing, although a shortened entry would be valid.
- An error in the opt-in batched MTP loop drops the drafter, so the next request reloads it.
