# Technical Report: PR #4112 - Refuse MLA quantized planes that MLX cannot run

**Date**: 2026-12-18
**Status**: Complete (closes #4110; no real MLA checkpoint was loaded)
**Languages**: Rust, Markdown
**Risk Level**: Low (load-time checks only; every plane now refused aborted at the first forward pass before)

## Executive Summary

The MLA multi-linear loader (`embed_q` and `unembed_out` in DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite and LongCat Flash NGram) accepted three kinds of plane that MLX refuses inside `quantized_matmul`. That refusal crosses the cxx bridge as an abort at the first forward pass. All three are now load errors that name the tensor. None of them is an out-of-bounds read; that case was closed by PR #4108.

## 1. Problem

Found in the review of PR #4108:

- **Packed dtype.** A packed `.weight` that is not `uint32` loaded.
- **Width.** A plane whose weight width and scales width disagree with the chosen group size and bits loaded.
- **Bias-free scales** (found during this PR's security check). A bias-free plane whose scales are not `uint8`, or whose shapes match no block-float layout, was stored with the declared pair and a block-float mode. MLX then throws "Scale type must be uint8" or finds no kernel.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Dtype check | The same `uint32` guard PR #4108 added to the embedding loader |
| Width check | One helper, `check_packed_width_against_scales`, with MLX's own formula (`w * 32 / bits == s * group_size`), now shared with `validate_quantized_packing`. That function's error text is unchanged for its existing callers |
| Bias-free planes | Refused unless the scales are `uint8` and the shapes name mxfp4 (32/4), nvfp4 (16/4) or mxfp8 (32/8). MLX has block-float kernels only for those three, and all three were already recognised from the shapes, so no runnable checkpoint is refused |
| Affine planes | Unchanged. The per-path width solve (#2356) already requires an exact match, so 3, 5 and 6-bit planes pass |

Three tests asserted that a bias-free plane with float scales loads, which is the defect itself. They now use real block-float shapes, or expect the error.

## 3. Verification

**Orchestrator, on the branch merged with main `443ed9354`:** fmt, clippy with `-D warnings` on both crates (lib, tests, bins), five CI scripts and the `mlx_test_guard_coverage` contract test (6) pass. Core `layers`, `one_bit`, `quantiz` and `packing`: 257 pass (2 ignored). Main crate selectors deepseek_v3, deepseek_v32, glm4_moe_lite, longcat_flash_ngram, xing4_0, kimi, glm5_next, embed, bailing, gpt_neox and lille: 1,231 pass (selectors overlap).

**Failing first** (implementing agents): with the dtype and width guards switched off, their new tests fail. The float16-scales case was not run against the old code; the old loader stored exactly that layout.

**Reviewer and security checker:** nothing at CRITICAL or HIGH. The reviewer merged the duplicate width check into the shared helper. The security checker raised the bias-free scales case, which this PR then fixed.

Not run: CUDA, Linux, the workspace-wide suite, a real MLA checkpoint.

## 4. Known Limits

- `src/models/kimi_linear.rs` has its own private `MultiLinear::from_weights`, also used by Kimi K3 and GLM-5 Next. It has none of these checks, nor the leading-axes check from PR #4108. A checkpoint that ships `embed_q` and `unembed_out` already quantized reaches it, and a short scales row axis there is a GPU out-of-bounds read. Not fixed here; it needs its own security issue.
- `UnifiedLinear::from_weights` and `QuantizedEmbedding::from_weights` still accept a bias-free plane with float scales, and abort at the first forward.
- MLX computes the width in C++ `int`, so for a packed axis above 2^26 words the i64 check can accept a pair that overflows MLX's arithmetic. MLX's activation-width check still aborts on such a plane.
