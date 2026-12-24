# Technical Report: PR #4183 - Exact Muse Glimmer speculative verify on Metal

**Date**: 2026-12-21
**Status**: Complete (closes #4172, part of epic #4136)
**Languages**: Rust, Markdown
**Risk Level**: Medium (changes the verify attention path for Glimmer, moves Gemma 4's row-wise verify attention into a shared module, adds a startup exactness warm, and makes Glimmer drafters engage by default on M3 Ultra)

## Executive Summary

Glimmer draft-and-verify output on Metal now equals the decode chain bit for bit, without `MLXCEL_MTP_ALLOW_INEXACT`. The block-versus-chain exactness probe passes at widths 2 to 16 on Glimmer 1.0 and on 1.5 with Q4 KV, past the 2048-token sliding window, for the v1 assistant, the batched window and DFlash2. Because the gate now passes on M3 Ultra, the drafters engage by default. That default is slower than classic decode at B = 1 (0.93x) and B = 4 (0.83x) and adds a 318 s startup warm at `--parallel 4`; the user chose to merge with these costs, and #4185 tracks the speed work.

## 1. Problem

Before this PR the probe declined on M3 Ultra at widths 3 and 4 and past the window, so #4171's batched window and #4178's DFlash2 only ran with `MLXCEL_MTP_ALLOW_INEXACT=1`.

## 2. Root Causes

- **GQA-16 fused attention.** With `qmv_wide` off, layer 0 K and V were byte-equal between the verify block and the decode chain, but the layer output differed with fused attention and matched with row-wise attention. Glimmer's GQA factor 16 times the verify rows moves the block off `sdpa_vector`.
- **Ring cursor anchored before the prefill.** Sliding caches are armed before the prompt prefill, so the cursor assumed the prompt had been decoded one row at a time. An oversized prefill leaves the real ring with its next write at slot 0.
- **Blocks over 8 rows leave `qmv`.** `get_qmv_batch_limit` is 12 for Glimmer's products on M3 Ultra, so a 16-row block (4 rows at width 4) ran through `qmm` and differed from the one-row chain.

## 3. Changes

- `attend_verify_rows` and its helpers moved from Gemma 4 into `src/models/speculative_verify_attention.rs`; Gemma 4 re-exports them unchanged.
- `forward_speculative` takes a `verify` flag; `fetch_and_attend` runs row-wise attention for 1 to 32 rows on verify blocks and on one-row steps over armed sliding caches. `MuseLayerCache::speculative_ring_cursor` and `RotatingKVCache::reanchor_speculative_ring_after_prefill` fix the cursor.
- Verify projections run in chunks of at most 8 rows (`src/models/muse_glimmer_verify_products.rs`). 1.5's Q4 global layers keep #4175's in-place Q4 attention.
- The server warms the B = 1 gate and the batched gate for every window size from 2 to `max_batch_size` at startup (`src/server/batch/dflash_batched_width.rs`). Request-time code reads cached verdicts only (`cached_exactness_verdict`), and an unmeasured size declines to classic decode.
- One evaluation per greedy draft round; a non-finite draft stops drafting for the rest of the window instead of failing it (`DrafterError::NonFiniteDraft`); the window runs at the widest width whose narrower widths all pass, and the B = 1 loop runs classic steps when the budget narrows it to an unprobed width.

## 4. Measurements (M3 Ultra)

| Server, 1.0 with v1 assistant, aggregate tok/s | B = 1 | B = 2 | B = 4 |
|---|---|---|---|
| Classic decode | 36.43 | 42.75 | 46.93 |
| Drafter, default | 33.84 | 45.64 | 38.89 |

CLI, 256 tokens: 1.0 classic 37.4, DFlash2 width 4 46.5 to 47.2, width 8 (default) 34.2 to 40.8; 1.5 classic 24.5, width 4 34.6 to 36.3, width 8 27.7 to 30.4. Text equals classic in every run. The cost comes from running `qmv` with `qmv_wide` off, about 6 to 8 ms per extra verify row; exact verify is within 4% of the old fused verify at 1x2 to 2x4 (rows x width) and 37 to 52% slower at 4x4 and 1x16. A multi-row `qmv_fast` kernel was bit-exact but not faster and was reverted.

## 5. Verification

New tests include a synthetic GQA-16 width-4 verify past the window (fails on the old verify), ring re-anchor, cached verdicts never probing, width selection from seeded verdicts, one materialization per draft round, and the non-finite and unprobed-width fallbacks. Selectors passed: muse_glimmer 187, speculative_exactness 28, dflash 55, speculative_burst 77, scheduler_muse_glimmer 7, scheduler_dflash 4, gemma4_mtp 46, gemma4::verify_attention 6, dflash_batched_width 4; mlxcel-core drafter::dflash 179 and cache:: 758; fmt, both clippy gates, `check_used_by.py`, `check_env_var_docs.py`, `mlx_test_guard_coverage` and batched-decode coverage. Review: the reviewer fixed one high finding (classic-step fallback inexact after the ring wrapped); the security check found nothing high or critical. Not run: CUDA, Linux, the full suite.

## 6. Follow-ups

- #4185: make exact verify faster than classic at B = 1, 2, 4 or decline where slower, and cut the startup warm.
- DFlash2 default width stays 8, although width 4 is faster under exactness.
- Row-wise ring steps copy the full window; after a non-finite draft the window keeps verifying at full width; a Muse assistant with configured depth below 4 silently falls back to classic steps.
