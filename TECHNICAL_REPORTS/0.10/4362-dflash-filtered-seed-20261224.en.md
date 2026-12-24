# PR #4362 - Honor the seed of filtered requests in offline DFlash and equal-length windows

**Date**: 2026-12-24
**Status**: Complete (closes #4356)
**Languages**: Rust, Markdown
**Risk Level**: Low (changes only seeded requests with a truncation filter, and how often a greedy request with a seed restarts the random sequence)

## Executive Summary

With a drafter, `mlxcel generate --seed` printed a different text on each run when `top_k`, `top_p` or `min_p` was active, which is common because checkpoints supply these values. It now repeats, and prints classic decode's text at any draft block size. In the server's equal-length window, such a request now takes the first token it would take alone.

## 1. Problem

A `seed` is meant to make a sampled request repeatable. Two DFlash paths did not do that for a request with a truncation filter: the offline command, and the first token of a server window of equal-length prompts (Qwen 3.5).

## 2. Root Cause

A seeded sampler without a filter draws noise keyed by the seed and the token's position, and both paths handled that. A sampler with a filter reads MLX's global key sequence, which must be started from the seed. Neither path did so. The window also drew all rows in one call, so a row's token depended on its place in the window.

## 3. Changes

- **Offline**: `drive_round_loop` starts the sequence from the seed before the first token. The loop takes one draw per emitted token, so the result equals classic decode's.
- **Window, first token**: the new `sample_seed_rows_alone` draws each filtered seeded row on its own, after restarting the sequence from the seed.
- **Equal-length loop, sampled verify**: filtered draws are keyed by seed and position, and each row keeps one penalty state for the whole run. No shipped drafter reaches this path today.
- **Greedy with a seed**: the predicate `draws_from_key_sequence` keeps a greedy request from restarting the shared sequence in the window loops.

## 4. Verification

Apple M3 Ultra, Metal, `--temp 1.0 --seed 7`:

| Run | Before | After |
|---|---|---|
| Raon-1 mini + DFlash2, `--top-k 40`, 3 runs and block sizes 2, 3, 4 | a different text each time | one text, equal to classic decode |
| Muse Glimmer 1.0 + DFlash2, `--top-k 40`, 2 runs and block size 4 | 3 texts | one text |
| Qwen 3.5 4B window of 4 rows, repeated | 3 of 4 rows changed | no row changed, in reversed order either |

Unfiltered seeded and greedy text is unchanged on Raon-1 mini. Glimmer's text equals classic decode under `MLXCEL_GLIMMER_ROW_INVARIANT=always`; the default classic decode uses another kernel, as documented. The Qwen window needed `MLXCEL_MTP_ALLOW_INEXACT=1`, because this pairing does not pass the exactness probe on this machine. Each new test fails when its part of the fix is undone. Not run: CUDA, Linux, the full test suite.

## 5. Limits and follow-ups

- In a window, the tokens after the first are not the text of the same request alone. On Qwen 3.5 they are the target's argmax and do not depend on the seed.
- Filtered seeded MTP requests on the server appear to miss the same seeding at their first token (read from the code, not run).
- A greedy request with a seed still restarts the shared sequence at its first token in three server paths. Its own text is not affected.
