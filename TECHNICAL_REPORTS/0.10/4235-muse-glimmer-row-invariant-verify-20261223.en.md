# Technical Report: PR #4235 - Cheap exact verify rows for the Muse Glimmer drafter

**Date**: 2026-12-23
**Status**: Complete (closes #4185, part of epic #4136)
**Languages**: Rust, C++ (Metal overlay), Metal, Markdown
**Risk Level**: Medium (new row-invariant quantized product on Glimmer 1.0's speculative forwards; drafter greedy text now equals an armed target's classic decode rather than a drafter-less server's; new tuning knob)

## Executive Summary

After #4172 made Glimmer's verify exact on Metal, each extra verify row cost about 7 ms of a 28 ms step and the drafter ran slower than classic decode at B = 1 and B = 4. The cost was the quantized products, not attention: MLX's one-row `qmv` reads every weight once per row. The speculative forwards of Glimmer 1.0 now run a row-invariant product built on `qmv_mma`'s 8-row MMA tiles, which reads each weight once for up to 16 rows and gives every row the bits of its one-row product. With equal-length prompts the server now decodes at 1.20x, 1.42x and 1.44x classic at B = 1, 2 and 4, and the startup warm drops from 318 s to 187 s. `MLXCEL_GLIMMER_ROW_INVARIANT` chooses which text the drafter matches; it is documented as a manual section and registered as an autotune knob.

## 1. Problem

With `qmv_wide` off for exactness, verify cost grew linearly in rows (1x8 82.2 ms, 4x8 292.1 ms against 27.9 ms classic), so drafting lost at B = 1 (0.93x) and B = 4 (0.83x).

## 2. Root Cause

A per-component profile showed attention and the ring reorder are a small share; the products dominate (lm_head 1.29 / 2.32 / 4.38 ms at 1 / 2 / 4 rows). `qmv` uses one threadgroup pass per row, and the multi-row kernels that amortize the weight read (`qmv_wide`, `qmm`) round differently from it.

## 3. Changes

- `RowInvariantQmv` (`mlxcelverse/kernels/row_invariant_qmv.*`, overlay `mlxcel_row_invariant_qmv`, Rust `mlxcel_core::row_invariant`): `qmv_mma` chosen from the weight alone, falling back to a new `qmv_wide` `nv_1` instantiation, chunked at 16 rows. Byte-equal to the one-row product for 1 to 33 rows.
- Glimmer 1.0 arms it when a drafter asks for the exactness gate: verify blocks, a burst's one-row steps and the probe chains. Probe chains are computed once and shared across widths and window sizes. Glimmer 1.5's group-256 FP32-scale weights keep the #4172 route.
- `MLXCEL_GLIMMER_ROW_INVARIANT`: default (speculative forwards only), `always` (classic decode too), `0` (the #4172 route). A new section in `docs/speculative-acceptance.md` gives the values, costs and choice; the tuning catalog registers it (Metal scope, `muse_glimmer` only, numerics-changing) so `mlxcel tune --serving --include-numeric` with a drafter attached can choose it.
- Review fixes: a test that read recycled buffers clears the cache, the CLI releases probe chains, rank-0 and empty-axis inputs are refused, row counts are overflow-checked.

## 4. Measurements (M3 Ultra, Glimmer 1.0 4-bit)

| | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic | 34.71 | 41.04 | 46.35 |
| Drafter before | 31.36 | 30.69 | 27.34 |
| Drafter after | 41.52 | 58.26 | 66.82 |

CLI DFlash2: width 4 50.6 to 53.0 tok/s, width 8 59.0 to 72.2, against 37.6 classic. `always` costs classic decode 12 to 14% at B = 1 and 24% at B = 4.

## 5. Verification

Exactness surveys byte-identical at widths 2 to 16 on 1.0 and with Q4 KV on 1.5; batched survey identical at 2 and 4 rows. The drafter's greedy text equals `always` classic in 4/4 CLI runs and 15/15 server rows. On the merged tree: fmt, workspace clippy (metal), test-guard and batched-decode coverage, `muse_glimmer`, `row_invariant`, autotune and `tune_serving` tests, and the env-doc, used-by and binary-asset checks.

## 6. Follow-ups

- #4260: sampled B = 1 (0.96x) and mixed-length B = 4 (1.03x) gain little. The B = 1 classic fallback runs the slower one-row row-invariant path, the batched window forms only for equal lengths, and the batched loop has no acceptance-aware width policy.
- Glimmer 1.5 stays on the slow route (FP32 scales, group 256).
