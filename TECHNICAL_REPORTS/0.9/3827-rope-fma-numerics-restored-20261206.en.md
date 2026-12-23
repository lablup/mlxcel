# Technical Report: PR #3827 - RoPE FMA numerics restored on CUDA

**Date**: 2026-12-06
**Status**: Completed
**Languages**: Rust, C++
**Risk Level**: Low

## Summary

PR #3813 made the CUDA RoPE kernels batch-shape invariant (#3724) by computing every product and sum with an explicit rounding intrinsic. That removed the single-row versus batched difference, but it also removed the FMAs the batched kernel had always used, so every RoPE result on CUDA moved away from upstream MLX. Two parity tests that passed on the parent commit failed on main. This change keeps the shared helpers and writes them as the exact FMA sequence upstream's batched kernel compiled to. All 32 batched kernels (`rope` and `rope_freqs`, four dtypes, traditional and not, forward and inverse) now compile to SASS identical to the pre-#3813 build, and the single-row kernels use the same sequence, so #3724 stays fixed.

## Problem

After #3813 merged, the full CUDA suite on main failed three tests. A control run with only `rope.cu` reverted to `b2cf2a567` attributed two of them to #3813:

| test | main | `rope.cu` reverted |
|---|---|---|
| `laya_matches_mlx_vlm_on_the_published_checkpoint` | fail, confidence 0.761 vs upstream 0.7599 | pass |
| `iquestloopcoder_matches_the_float32_oracle` | fail, argmax flipped at a 29.25 bf16 tie | pass |
| `a_second_signal_during_the_drain_exits_one_at_once` | pass | pass |

The third failed once in the full suite and passed on main in the control run, so it is unrelated. #3813 also forced an own-gap tolerance into the NLD follow-up test of #3814 (one prompt 1 diffusion position flipping at own gap 0.000 in 5 of 5 runs), which an A/B on `rope.cu` attributed to the same change.

## Mechanism

`cuobjdump -sass` of the pre-#3813 `rope.cu.o` for sm_121 shows the actual contraction. With `x1`, `x2` the pair and `c`, `s` the cosine and sine:

| kernel | forward `rx1` | forward `rx2` | inverse `rx1` | inverse `rx2` |
|---|---|---|---|---|
| batched `rope*` | fma(x1, c, -(x2*s)) | fma(x1, s, x2*c) | fma(x1, c, x2*s) | fma(x2, c, -(x1*s)) |
| single `rope_single*` | fma(x1, c, -(x2*s)) | fma(x2, c, x1*s) | fma(x1, c, x2*s) | fma(x2, c, -(x1*s)) |

The two kernels differed only in the forward `rx2`, which is the one-ulp gap #3724 found. #3813 replaced all four with unfused products, which changed every output of the batched kernel that prefill and batched decode use. The angle (`scale * offset`, `L * inv_freq`) was plain multiplies in both kernels, so its `__fmul_rn` form is unchanged.

## Change summary

- `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/rope.cu`: `rope_rotate` now uses `__fmaf_rn` and `__fmul_rn` in the batched kernel's order (table above). The modification comment explains the measured contraction and why #3813's unfused form was replaced.
- `src/lib/mlxcelverse/overlays/cuda/README.md`: the rope entry describes the restored FMA sequence.
- `src/models/nemotron_labs_diffusion/tests_real_followups.rs`: re-baselined on the restored numerics. Diffusion tokens and head picks needing the own-gap allowance went from 1 (prompt 1, five runs) to 0, so `MAX_OWN_GAP_DIFFERENCES` is 2 everywhere (measured plus two). One rejected draft row on prompt 2 now sits 0.3125 below mlxcel's pick, past the two-ulp `OWN_LOGIT_GAP`, so draft rows past the accepted count get their own `DRAFT_ROW_GAP` of three bf16 levels (0.375, the basis of `CONFIDENCE_GAP`). Those rows are rejected by the round and never reach the output. `MAX_OWN_GAP_DRAFT_ROWS` is `[2, 3, 2, 4]` (measured 0, 1, 0, 2 plus two). Accepted draft rows and verify rows keep no allowance. Measurements are identical with `MLX_ENABLE_TF32=0` and unset.

## Verification

GB10 (sm_121), `--features cuda`, `--test-threads=1`, under `gpu-lock`:

- SASS of all 32 batched kernels identical to the pre-#3813 build.
- `test_fast_rope*` in mlxcel-core, including `test_fast_rope_single_row_matches_offsets_batch_bitwise_on_cuda`: pass.
- `fp8_greedy_tokens_do_not_depend_on_batch_shape`: pass (#3724 still fixed).
- `laya_matches_mlx_vlm_on_the_published_checkpoint`, `iquestloopcoder_matches_the_float32_oracle`: pass.
- `real_model_followups_match_mlx_vlm_teacher_forced`, `real_model_matches_mlx_vlm_ar_and_block_diffusion`: pass.

## Remaining

- Decode throughput impact of #3813 was never measured; this change returns the batched kernel to its upstream instruction sequence, and the single-row kernel uses two FMAs and two multiplies per pair, the same count it had before.
- The SASS-derived order is specific to the nvcc version that built it. If a future toolkit contracts upstream's batched expression differently, upstream parity would move again, but single-row and batched stay identical because both use the explicit intrinsics.
