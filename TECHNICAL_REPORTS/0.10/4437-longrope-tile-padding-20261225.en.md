# PR #4437 - Keep tile padding out of the LongRoPE table choice

**Date**: 2026-12-25
**Status**: Complete (closes #4436)
**Languages**: Rust, Markdown
**Risk Level**: Low (one extra thread-local around the prefill forward; the table choice changes only for padded pieces)

## Executive Summary

On M5, a prefill piece is right-padded to a multiple of 32 tokens. The Phi-3 and PhiMoE LongRoPE table choice counted those pads as part of the sequence, so a prompt just below the threshold could be prefilled with the long table and decoded with the short one. The engine now reports the pads of the running piece and the choice takes them off. The defect surfaced as 8 of the 9 lib tests that failed in the macOS nightly of `ee81d6350`. The ninth was a test expectation problem.

## 1. Cause

`SuRope::table_for` compares `max(announced span, offset + seq_len)` with `original_max_position_embeddings`. On a padded piece `seq_len` is the padded length. The pads are trimmed right after the forward, so the decode that follows sees the real length and picks the other table.

The tiny test model has a threshold of 3, so a two-token prompt padded to 32 always crossed it. A float64 recomputation of that model gave the failing tokens for "prefill long, decode short" and the expected tokens for the correct tables, which ruled out a Metal kernel problem.

Shipped checkpoints have a threshold of 4096, a multiple of 32, so a prefill from position 0 cannot be padded past it. A piece that starts at an unaligned position can, after a prompt-cache hit or a chat history split. The prompt has to end at most 31 tokens below 4096.

## 2. Change

| Item | Change |
|---|---|
| `prefill_span::announce_padding` | A scoped, thread-local count of the running forward's trailing pads, next to the span announcement. |
| `Engine::prefill`, `Engine::score` | Report `PrefillStep::trim_excess` for the duration of the forward. Every padded text or embedding piece of the CLI and the server passes through `Engine::prefill`. |
| `SuRope::table_for` | Subtracts the reported pads from `seq_len`. |
| Mellum snapshot test | Pins tile alignment off. |

## 3. Design decisions

- **Subtract the pads instead of trusting the announced span.** `table_for` keeps the larger of the two lengths so that a driver that announces too short a span cannot make a long sequence look short. Using the announcement alone would have dropped that protection.
- **Report from the engine, not from each caller.** The engine already receives the pad count for the trim, so no caller can forget it.
- **Padded cohorts are unchanged.** A batched prefill compares every row's table with the one of its padded length and falls back to row-by-row prefill when they differ.

## 4. The Mellum test

The test compares stored snapshots byte for byte between classic serving, which pads, and an MTP burst, which does not. With padding on, keys and values differed by at most 1e-6 and a rotating window started elsewhere in its ring. Replies were equal, and later turns that resumed from those snapshots agreed to 1e-6.

## 5. Verification

`MLXCEL_FORCE_PADDED_PREFILL=1` turns the padding on for any backend and reproduced exactly the nightly's 9 failures on gfx1151. Two regression tests cover the choice without that variable: one on the 4096 geometry, one through the scheduler with alignment forced on. Test counts and the macOS run are in the PR body. The effect on a real checkpoint was not reproduced, and CUDA was not run.

## 6. Learning points

- A test that passes on every host except M5 should first be run with `MLXCEL_FORCE_PADDED_PREFILL=1`.
- A length that selects behavior for a whole sequence must be the sequence's real length. The shape of the input is not that length once padding exists.
