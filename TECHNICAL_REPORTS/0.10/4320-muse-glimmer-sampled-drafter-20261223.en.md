# PR #4320 - Request sampling on every Muse Glimmer drafter token

**Date**: 2026-12-23
**Status**: Complete (closes #4306)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes the text of sampled and penalized requests served with the Glimmer assistant drafter; greedy text is unchanged)

## Executive Summary

With the Muse Glimmer assistant drafter, a request's temperature, filters, penalties and seed applied to its first token only. Everything after it was the target's greedy continuation. Every token is now drawn with the request's sampler, for a single request and in windows of concurrent requests. At temperature 0.7 with top-k 40 the drafter server still beats classic decode: 1.10x to 1.31x at B = 1 and 2.13x to 2.22x at B = 4. Greedy text and speed did not change.

## 1. Problem

A client that asked for temperature 0.7 got one sampled token followed by greedy text. Penalties never saw the generated history, and a seed had no effect after the first token.

## 2. Root Cause

- The assistant drafter drew its proposals from the request's sampler. The verify step then had no sound way to sample, so it kept a draft only when it equalled the target's argmax and emitted that argmax otherwise.
- Window rows carried neither their token history nor their prompt length, which penalties and keyed seeds need.
- No DFlash burst seeded the global key sequence before its first draw.

## 3. Changes

- **Draft**: the assistant proposes the argmax of each slot whatever the sampler is. The verify rows are drawn with the request's sampler, and a draft is kept while it equals the draw. Each emitted token is therefore an ordinary draw, which keeps plain sampling's distribution.
- **Windows** (`round_loop_rows.rs`, `dflash_rows.rs`): each row has its own history, prompt length and position, in drafted rounds and in classic steps.
- **Seeding**: `seed_rng_if_needed` runs before the first draw, at B = 1 and per window row.
- **Greedy requests**: a request whose only edit is a token bias, which every Glimmer request has, stays on the block argmax.
- **Review fix**: penalty state was rebuilt from the whole history on every draw. The B = 1 loop and each window row now keep a `SamplerState`. With `repeat_last_n: -1` and a 120k-token history, one draw went from 2.64 ms to 0.43 ms in a micro-benchmark. The default 64-token window is not affected.

## 4. Measurements (M3 Ultra, Glimmer 1.0 4-bit, aggregate tok/s)

| Workload | B | Classic | Drafter | Ratio |
|---|---|---|---|---|
| Equal length, temperature 0.7, top-k 40 | 1 / 4 | 34.79 / 45.18 | 38.12 / 100.11 | 1.10x / 2.22x |
| Mixed length, temperature 0.7, top-k 40 | 1 / 4 | 35.54 / 45.54 | 46.67 / 97.15 | 1.31x / 2.13x |
| Mixed length, same with penalties | 1 / 4 | 35.36 / 43.91 | 43.00 / 91.63 | 1.22x / 2.09x |
| Mixed length, greedy with penalties | 1 / 4 | 36.08 / 45.91 | 48.70 / 98.64 | 1.35x / 2.15x |

These were taken before the review fix, which does not touch the default penalty window. The full record is `docs/benchmark_results/muse-glimmer-sampled-drafter-m3ultra-2026-12-23.md`.

## 5. Verification

Greedy text is byte-identical before and after (48 of 48), with median speed within 0.5%. Seeded and penalized text equals the classic server under `MLXCEL_GLIMMER_ROW_INVARIANT=always` in all 68 comparisons where equality is documented. Unit tests check the joint distribution at B = 1 and per window row, argmax proposals, per-row penalty history, seeded text, and rows that leave a window at different times; they fail when the behaviour they guard is reverted. On the tree merged with main: fmt, workspace clippy (metal), the coverage contracts, the DFlash, Muse Glimmer and speculative burst tests, and the env-doc, used-by and binary-asset checks. Not run: CUDA, Linux, Glimmer 1.5 and DFlash2 on real checkpoints, the full test suite.

## 6. Limits and follow-ups

- In a window, a seeded request with a truncation filter draws from its seed and position. Its text repeats and does not depend on its neighbours, but it is not the text the same request gets alone.
- A seeded B = 1 request whose drafts are almost never accepted can run below default classic decode (0.90x on one prompt), because its classic steps keep the row-invariant kernel.
- The equal-length batched loop used by other DFlash families does not seed the key sequence, and it still rebuilds penalty state per draw.
