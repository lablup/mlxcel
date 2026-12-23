# PR #4289 - Muse Glimmer drafter back-off and mixed-length windows

**Date**: 2026-12-23
**Status**: Complete (closes #4260, last sub-issue of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (new batched round loop with per-row caches for Glimmer; the stacked-cache window of #4132 is removed; other model families keep their paths)

## Executive Summary

After #4235 a Muse Glimmer server with its assistant drafter still lost to classic decode when drafts were rejected (0.96x at B = 1, temperature 0.7) and gained almost nothing on concurrent prompts of different lengths (1.03x at B = 4). The drafter had no way to stop drafting, and a batched window formed only for prompts of equal length. Glimmer now uses the acceptance-driven width policy at B = 1 and in windows, and windows accept rows of different prompt lengths and budgets because each row keeps its own caches. On the final code, mixed-length prompts run at 1.41x, 1.79x and 2.26x classic at B = 1, 2 and 4. The startup warm drops from 187 s to 73 s.

## 1. Problem

Three cases stayed slow after #4235: a B = 1 burst drafted every round however few drafts were accepted, requests with different prompt lengths ran one after another, and the batched loop verified at a fixed width.

## 2. Root Cause

- The width policy is enabled only for a target that declares every verify width exact. Glimmer is exact only at the widths its gate measures, so it never declared this and ran without any back-off. An earlier note on #4260 described a slow classic fallback; that fallback did not exist, and the issue carries the correction.
- The window stacked all rows in one cache, which requires equal lengths.

## 3. Changes

- **B = 1**: `ExpectedThroughputWidth` runs over the gate-measured widths plus a classic step. Greedy and seeded streams keep the row-invariant kernel in classic steps, since a switch decided by timing must not change the text. Unseeded sampled streams use `qmv`.
- **Windows** (`round_loop_rows.rs`, `dflash_rows.rs`, `RowSpeculativeTarget`): rows keep their own caches and drafter context, share one draft and one verify forward per round, commit per-row accepts, and answer when they end. The policy picks each round's width per live row count. A window's classic step reads each weight once for all rows and has its own gate.
- **Bounds**: a prompt longer than both 4096 tokens and the first request's prompt waits for the next burst, each row keeps only the 2048 context rows the drafter can see, and a cancelled row is not prefilled.
- **Warm**: probe rows are prefilled once and rewound between widths and window sizes.
- **Review fix**: a B = 1 DFlash2 burst applied `logit_bias` twice in a drafted round (since #4171); both step kinds now apply it once.

## 4. Measurements (M3 Ultra, Glimmer 1.0 4-bit, aggregate tok/s)

| Workload | B | Classic | Drafter | Ratio |
|---|---|---|---|---|
| Equal length, greedy | 1 / 2 / 4 | 35.90 / 42.18 / 46.56 | 46.87 / 72.54 / 107.86 | 1.31x / 1.72x / 2.32x |
| Mixed length, greedy | 1 / 2 / 4 | 36.01 / 42.81 / 46.66 | 50.91 / 76.55 / 105.65 | 1.41x / 1.79x / 2.26x |
| Equal length, temperature 0.7 | 1 / 4 | 34.79 / 45.60 | 36.78 / 104.73 | 1.06x / 2.30x |
| Mixed length, temperature 0.7 | 1 / 4 | 35.29 / 46.31 | 40.67 / 103.79 | 1.15x / 2.24x |

At B = 4 most of the gain is the shared classic step, not drafting. Separate caches make one drafted window forward 18 to 28% slower than the stacked one, which per-row accepts and the shared step more than repay. The temperature rows compare speed only, because the assistant drafter follows an argmax rule after the first token. The full record is `docs/benchmark_results/muse-glimmer-drafter-backoff-m3ultra-2026-12-23.md`.

## 5. Verification

Greedy drafter text equals classic decode under `MLXCEL_GLIMMER_ROW_INVARIANT=always` with a cold prefill (24 of 24 on the final code). A classic server that continues from a cached prompt prefix can print different text, so the comparison needs `--no-cache-prompt`. Window rows print their own B = 1 text (14 of 14). The batched survey on the real checkpoint is byte-identical at 2 and 4 rows, widths 2 to 4. On the merged tree: fmt, workspace clippy (metal), the coverage contracts, `muse_glimmer`, `server::batch::dflash`, `speculative_burst`, scheduler routing, core `dflash` tests, and the env-doc, used-by and binary-asset checks. Not run: CUDA, Linux, `mlxcel tune` end to end, Glimmer 1.5 and DFlash2 on real checkpoints, the full test suite.

## 6. Limits and follow-ups

- A greedy or seeded B = 1 burst that almost never drafts runs at 0.86x default classic (1.03x of `always` classic). No measured prompt reaches it.
- A request that arrives after a window has formed still waits for it.
- The assistant drafter ignores temperature and penalties after the first token, as before this PR. Tracked separately.
