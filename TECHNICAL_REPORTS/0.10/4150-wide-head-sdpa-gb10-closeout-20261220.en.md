# Technical Report: PR #4150 - Record the wide-head SDPA f32 fallback and close #3824 on GB10

**Date**: 2026-12-20
**Status**: Complete (closes #3824; sm_90 and sm_120 follow up in #4151)
**Languages**: Markdown
**Risk Level**: Low (documentation only; no dispatch, kernel or test change)

## Executive Summary

#3824 asked that CUDA prefill attention above head dim 128 stop rounding scores to bf16 outside sm_100. PR #3890 (merged 2026-12-13, "Part of #3824") already delivered that on main: a GB10 (sm_121) cuDNN gate for bf16 multi-row prefill at head dims 256 and 512, an f32 unfused fallback for f16/bf16 multi-row attention above head dim 128 on every CUDA device, the env var row, and the unconditional precision test. This PR adds the missing overlay record and the GB10 evidence the issue asked for, and moves the unmeasured devices to #4151.

## 1. What changed

`src/lib/mlxcelverse/overlays/cuda/README.md` described `fast.cpp` as a norm-precision patch only. It now also names the wide-head SDPA f32 fallback, so a pin bump that rebases the overlay keeps it.

## 2. Evidence (GB10, driver 580.178.04, cuDNN 9.27, `MLX_ENABLE_TF32=0`)

- `wide_head_dim_prefill_attention_matches_the_f32_reference_at_unit_scale` passes with cuDNN on, with `MLXCEL_CUDNN_SDPA_WIDE_HEAD_DIM=0`, and with `MLXCEL_SDPA_DETERMINISTIC=1`: largest bf16 RMS 9.73e-4 against the 2.5e-3 bound.
- Teacher-forced trace against width-one decode (512 positions, decided = reference gap of at least 1):

| Model | Arm | Decided diff | Perplexity |
|---|---|---|---|
| gemma-4-e4b-it-4bit | cuDNN (default) | 0/362 | +0.18% |
| gemma-4-e4b-it-4bit | f32 fallback | 0/362 | +0.48% |
| gemma-4-12b-it-4bit | cuDNN (default) | 0/356 | +0.11% |
| gemma-4-12b-it-4bit | f32 fallback | 1/356 | +1.86% |

- With `MLXCEL_SDPA_DETERMINISTIC=1` each wide graph has a stream-K-off engine, which is the one the default already picks; two deterministic traces were byte-identical.
- At 8192 prompt tokens only the first 2048-token chunk reaches cuDNN; later chunks (`q_len < k_len`) take the f32 fallback.

## 3. Known Limits

- sm_90 and sm_120 were not measured and run the f32 fallback, which is measurably worse than cuDNN on Gemma 4 12B on GB10 (#4151).
- Prefill throughput of cuDNN against the fallback was not measured; the PR body carries the interleaved bench script with a null arm.
