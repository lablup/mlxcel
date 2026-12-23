# PR #4322 - Chunked prefill for Muse Glimmer drafter bursts

**Date**: 2026-12-23
**Status**: Complete (closes #4308)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes how every Glimmer burst, window row and offline DFlash2 run builds its caches; other model families only gain unused arguments)

## Executive Summary

A Muse Glimmer burst with a drafter forwarded its whole prompt at once, computed logits for every prompt row and kept every captured row. Peak memory grew with the prompt: 42.44 GB for 32768 tokens on Glimmer 1.0 4-bit. The prompt now runs in the pieces classic decode uses, with logits for the last row only and captured rows bounded to the drafter's window. The same prompt peaks at 22.23 GB, and prefill is 3 to 5% faster. A request cancelled during its prefill now stops before the next piece.

## 1. Problem

With a drafter attached, `--prefill-chunk-size` had no effect on Glimmer. Long prompts used far more memory than classic decode, and the caches came from a different partition than classic's, which could change the text.

## 2. Root Cause

- Glimmer did not override `prefill_burst`, so the chunk size and history boundaries it received were dropped. Windows called the forward directly.
- The forward projected every prompt row to the vocabulary, although only the last row is read.
- The assistant drafter could not be told that it was given only the newest context rows.

## 3. Changes

- **Prefill** (`muse_glimmer_prefill.rs`): the ranges of `PrefillPlan` run one after another, with the caches evaluated after each. B = 1 bursts, each window row, the offline DFlash2 driver and the exactness probes all use it.
- **Ring order**: the pieces run on plain sliding rings and the speculative buffer is armed after the last one. A ring armed earlier runs a one-row piece past the window in another key order than classic decode.
- **Context**: captured rows are bounded to the drafter's window, and `MuseAssistantDrafter` implements `skip_context`, so the rows it gets keep their absolute positions.
- **Logits**: a forward that is not a verify block projects its last row only.
- **Review fixes**: the prefill reads the request's cancel flag before each piece. New tests cover the scheduler's wiring of snapshot splits and a cancel during prefill, at B = 1 and in a window.

## 4. Measurements (M3 Ultra, Glimmer 1.0 4-bit, assistant drafter)

| Prompt tokens | Peak memory before (GB) | After (GB) |
|---|---|---|
| 2048 | 22.55 | 21.91 |
| 8192 | 26.29 | 21.91 |
| 16384 | 31.67 | 22.02 |
| 32768 | 42.44 | 22.23 |

Median prefill of 8 runs went from 1226 to 1165 ms at 512 tokens and from 4854 to 4622 ms at 2048. The startup warm did not change (73 s).

The tree that contains #4320, #4321 and this PR was measured once more, in aggregate tok/s with `--no-cache-prompt`:

| Workload | B | Classic | Drafter | Ratio |
|---|---|---|---|---|
| Equal length, greedy | 1 / 4 | 35.99 / 46.67 | 52.62 / 108.57 | 1.46x / 2.33x |
| Mixed length, greedy | 1 / 4 | 34.95 / 45.64 | 52.57 / 106.90 | 1.50x / 2.34x |
| Equal length, temperature 0.7, top-k 40 | 1 / 4 | 34.81 / 45.50 | 40.05 / 99.99 | 1.15x / 2.20x |
| Mixed length, temperature 0.7, top-k 40 | 1 / 4 | 34.56 / 44.73 | 47.77 / 98.76 | 1.38x / 2.21x |

These are means of 2 to 4 rounds, and single rounds at B = 1 vary widely (35.5 to 47.1 tok/s at temperature 0.7, equal length).

## 5. Verification

Unit tests compare the forwards with the plan, the caches and logits with classic decode byte for byte over 10 partitions, and the drafter's context with an unchunked prefill. On the real model, 14 greedy requests of 1556 to 9001 prompt tokens printed the same text on the drafter server whether they were sent one at a time or concurrently, and that text equals the `MLXCEL_GLIMMER_ROW_INVARIANT=always` classic server's text for requests sent one at a time. A client that left during a prefill of a long prompt freed the server at the next piece. On the tree merged with main: fmt, workspace clippy (metal), the coverage contracts, the batch server, Muse Glimmer and core DFlash tests, and the env-doc, used-by and binary-asset checks. Not run: CUDA, Linux, the assistant drafter on Glimmer 1.5, the full test suite.

## 6. Limits and follow-ups

- The classic server itself can print another text for a long prompt when requests run concurrently: 3 of 8 concurrent requests differed from their own one-at-a-time text, in two runs alike, and the build from before #4320 does the same. Compare a drafter server with classic requests sent one at a time.
- A cancel waits for the piece that is running. A short request sent right after a long prompt was cancelled took 4.6 s.
- The piece loops of the other DFlash targets do not check for a cancel yet.
