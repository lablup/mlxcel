# Technical Report: PR #4152 - Give PLaMo 3 parity a measured CUDA floor

**Date**: 2026-12-20
**Status**: Complete (closes #3901)
**Languages**: Rust (integration test)
**Risk Level**: Low (test-only; Metal and CPU thresholds and the reference ids are unchanged)

## Executive Summary

`plamo3_yarn_off_greedy_matches_mlx_lm` failed on CUDA because mlxcel's greedy English decode left the mlx-lm reference at step 15 (15 of 64 against a floor of 38). Measurements on GB10 against mlx-lm 0.32.2 running on the same GPU classify the divergence as a bf16 near-tie, not a model defect. The test now uses a CUDA-only English floor of 15 and, on CUDA only, adds a reference-fed incremental decode check that covers the steps the lower floor no longer checks.

## 1. Problem

The issue required deciding near-tie versus defect with numbers before touching a threshold, and rejected lowering the floor for every backend.

## 2. Evidence (GB10 sm_121, `mlx[cuda13]` 0.32.5)

- mlx-lm reproduces the reference ids exactly on this box (ja 64/64, en 64/64), so the reference is not a different-GPU artifact.
- mlxcel greedy: ja 64/64, en 15/64. Teacher-forced against mlx-lm: ja 63/64, en 63/64. Fed the reference ids incrementally: ja 64/64, en 63/64.
- At en step 15 the top logits form a four-way tie within three bf16 steps (one step is 0.0625 here). mlx-lm incremental: 1087 at 14.625, 7140 and 15605 at 14.5, 3453 at 14.4375. mlxcel incremental: 3453 at 14.625, 1087 at 14.5625.
- Over all 64 steps, mlxcel differs from mlx-lm by as much as mlx-lm's incremental decode differs from its own teacher-forced prefill (mean max-abs logit difference 0.27 against 0.28, KL about 1e-3).
- `MLXCEL_SDPA_DETERMINISTIC=1` gives identical counts; `MLX_ENABLE_TF32=0` gives bit-identical logits.

## 3. Technical Decisions

- `EN_MIN_MATCH_CUDA = 15`, selected with `cfg!(feature = "cuda")`, with the evidence in its doc comment. ja stays 59 on every backend: its step 53 is an exact tie that the reference id wins only through argmax's lowest-index rule.
- The CUDA-only reference-fed check requires agreement at all but one step, so a defect after step 15 still fails the test.
- The issue's literal near-tie rule (mlxcel picks the reference's second choice) is not met: mlxcel's pick is mlx-lm's fourth, three steps below its top. The defect rule (a clear gap of several steps) is not met either. The verdict rests on the noise-floor comparison above.

## 4. Verification

- The parity test fails before the change and passes after, in the default and deterministic-SDPA arms, under gpu-lock with `--test-threads=1`.
- `cargo fmt --check` and `cargo clippy --profile test-fast --features cuda --test plamo3_mlx_lm_parity -- -D warnings` pass.

## 5. Known Limits

- Metal was not run; its branch of the test is unchanged at 59/38.
- Teacher-forced agreement has no margin left on CUDA for either language (63/64 against `len - 1`).
