# PR #4424 - Stop finished speculative rows early

**Date**: 2026-12-25
**Status**: Complete (closes #4403)
**Languages**: Rust, Markdown
**Risk Level**: Medium (every run-to-completion DFlash and MTP round loop gains a callback; one cache rule for ended rows can move near ties)

## Executive Summary

A run-to-completion speculative burst applied stop strings, generation bounds and loop detection only after its last round, so a finished request held the model worker until `max_tokens`. Each round loop now hands a row's new tokens to an observer, and the server's existing finish step answers whether the row ends there. On an M3 Ultra a Glimmer 30B request that stops at token 322 of 2000 went from 38.1 s to 4.5 s, with identical text. The PR also skips work for DFlash windows whose clients all left, and stops seeded greedy requests from resetting the random numbers of other requests.

## 1. Changes

| Item | Problem | Change |
|---|---|---|
| Early stop | EOS and the token budget were the only ends a round loop knew. | `RoundObserver` (`src/lib/mlxcel-core/src/speculative/round_observer.rs`) receives each row's committed tokens after every round. `ControlFlow::Break` ends the row as an EOS token does. Runs of classic steps call it per step. |
| Cancelled window | An equal-length DFlash window ran its prefill even when every client had left. | The cancel flags are read right before and right after the prefill forward. The window ends as cancelled, not as a fallback to classic decode, which would prefill again. |
| Reseeding | A seeded request restarted the global key sequence even when its sampler never reads it, so unseeded rows beside it repeated their draws. | `seed_key_sequence_if_read` restarts it only for a request that draws from it. |

The observer covers B = 1 DFlash, both DFlash windows, the batched MTP window, the B = 1 MTP burst with `MLXCEL_MTP_TICK_SLICE=0`, and the classic-step runs of the default MTP tick slice.

## 2. Design decisions

- **One finish step.** The observer calls `stream_burst_tokens`, the step the tick slice already used. The runs no longer return tokens to the server, so no token can pass through the step twice.
- **Ended rows follow the live rows.** An ended row stays in an equal-length window. With per-row accepts it could go on accepting and lengthen the cache the live rows attend over. `follow_live_rows` now sets its accept count to match the live row that is furthest along.
- **Tokens stream per round.** This follows from the design. The first token arrives when the prefill ends, so `prompt_ms` needs no separate stamp.

## 3. Results

Apple M3 Ultra, Metal, greedy, release builds of `9ddf88dfe` and `cba3e2843`. The returned texts are identical in every row.

| Server | Request | Before | After |
|---|---|---|---|
| Qwen 3.5 4B + DFlash | stop at token 155 of 2000 | 13.9 s | 2.5 s |
| same | 512 tokens, no stop | 70.2 tok/s | 70.3 tok/s |
| Muse Glimmer 30B + DFlash2 | stop at token 322 of 2000 | 38.1 s | 4.5 s |
| same | 512 tokens, no stop | 64.8 tok/s | 64.7 tok/s |
| Glimmer + assistant, window of 4 | two rows stop at 260 and 274, two run to 400 | 38.6 s, 39.0 s | 16.7 s, 16.6 s |
| Gemma 4 12B MTP, tick slice off | stop at token 148 of 2000 | 18.1 s | 1.9 s |
| same | 512 tokens, no stop | 77.0 tok/s | 77.1 tok/s |

The Qwen 3.5 runs set `MLXCEL_MTP_ALLOW_INEXACT=1` on both builds, because the exactness check does not pass at block size 16 on this host.

## 4. Behavior to know about

- A burst that fails midway sends the tokens it already produced before the error. A row that had already ended keeps its answer.
- `t_max_predict_ms` now takes effect on these bursts.
- `draft_n` and `draft_n_accepted` are lower for a request that stops early.
- `follow_live_rows` can move near ties. In a Qwen 3.5 window of four rows with a 1500-token budget, two rows changed text after about 3800 characters, where the top two tokens were 0.125 logits apart.

## 5. Review findings fixed

- MTP could run up to 15 forwards past a stop inside a run of classic steps, in the default tick slice too.
- A finished Glimmer row could lose its answer if the drafter then failed to bind.
- A row cancelled during a window's prefill was still sent a token.
- Ended rows could lengthen the shared cache of an equal-length DFlash window (section 2).
- Each MTP slice copied the sampling configuration, including its token-bias map.

## 6. Verification

The tests for each listed path fail when its fix is switched off. The final test counts are in the PR body and its merge commit. Not run: CUDA, ROCm, the whole workspace suite, and, on a real checkpoint, the batched MTP window and the MTP classic-step fallback (Inkling).

## 7. Open follow-ups

- In equal-length DFlash and batched MTP windows, the final event of a stopped row still waits for the window to end.
- When a thinking budget forces `</think>` in a B = 1 MTP burst, a prompt-cache entry may be stored under a token the model state does not hold. Found by reading, not reproduced, older than this PR.
- An error in the opt-in batched MTP loop drops the drafter, so the next request reloads it from disk.
