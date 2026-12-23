# Technical Report: PR #3575 - Validate scales and biases rows in QuantizedEmbedding loading

**Date**: 2026-11-30
**Status**: PR open (closes #3568; the embedding half of #3457). Verified on GB10 CUDA; Metal was not run
**Languages**: Rust, C++, Python
**Risk Level**: Low

## Executive Summary

`QuantizedEmbedding::from_weights_with_mode` accepted a `scales` or `biases` plane with fewer rows than `weight`, so a malformed safetensors file loaded and the C++ `quantized_embedding` take (and the tied head) then read past the plane's buffer. The loader now calls `check_scales_leading_axes` before layout reconciliation, as `UnifiedLinear::from_weights_with_mode` has since #3457. A short plane is refused at load with an error naming `{prefix}.scales` (or `{prefix}.biases`) and both shapes. Four new tests fail when the call is reverted.

## 1. Problem Statement

### 1.1 The out-of-bounds read

Safetensors files are untrusted input. In `mlx_cxx_bridge.cpp`, `quantized_embedding` runs `take(scales, ids, 0)` and `take(biases, ids, 0)` with token ids bounded only by the weight's row count. The tied head (`as_linear`) indexes `scales` by output row in qmv. If `scales` or `biases` has fewer rows than `weight`, both paths read past the buffer. The loader only called `reconcile_quantization_layout_logged`, which reads the last axis alone.

### 1.2 Why only some families were covered

`UnifiedLinear` already had the check (#3457). PR #3542 patched the embedding case only for Lille (`check_packing` in `lille_130m_shapes.rs`). Other families were covered only if they called `validate_embedding_table` (BailingMoe, Gpt2, GptBigCode, GptNeoX, Mamba, Mamba2, Florence2). Every other `UnifiedEmbedding::from_weights` caller was unprotected.

## 2. Change Summary

| File | Change |
|---|---|
| `src/lib/mlxcel-core/src/layers.rs` | `QuantizedEmbedding::from_weights_with_mode` computes `b_shape` and calls `check_scales_leading_axes(prefix, &w_shape, &s_shape, b_shape.as_deref())?` before `reconcile_quantization_layout_logged`. The "Used by" list on `check_scales_leading_axes` now names the embedding loader. |
| `src/lib/mlxcel-core/src/layers_scales_axes_tests.rs` | Four new tests (see section 4). |
| `src/models/lille_130m_shapes.rs` | Doc comment on `check_packing` no longer says the embedding loader skips the row check. The check stays because it also bounds the column count. |

3 files, +84 -6.

## 3. Technical Decisions

### 3.1 Fix in the shared loader, not per family

The check sits in `QuantizedEmbedding::from_weights_with_mode`. `QuantizedEmbedding::from_weights` and `UnifiedEmbedding::from_weights` both delegate to it, the hand-built `new` was removed in #976, and the struct has a private field (`runtime_loras`), so code outside `layers.rs` cannot build one with a struct literal. A grep over `src/` (models, vision, drafter, distributed) found no other constructor. One call therefore covers every family, including those that never called `validate_embedding_table`.

### 3.2 Check only the leading axes

`check_scales_leading_axes` compares the row axes and requires `biases`, when present, to match `scales`. It does not look at the column count, so it does not depend on bits, group size or mode, and block-float tables without `biases` (mxfp4, nvfp4) pass through the same call. MLX quantization keeps `scales` and `biases` on the weight's row axis, and a tied head reuses the same tensors. Tensor-parallel sharding slices `weight`, `scales` and `biases` with the same spec.

### 3.3 Placement before reconciliation

Reconciliation reads only the last axis, so the row check runs first and a malformed table fails before any layout is derived from it.

### 3.4 Lille's check stays

`check_packing` also validates the column count, which the shared check does not, so it is kept and only its comment was corrected.

## 4. Tests

Added to `layers_scales_axes_tests.rs`:

- `quantized_embedding_refuses_scales_with_fewer_rows_than_the_weight` and `unified_embedding_refuses_scales_with_fewer_rows_than_the_weight`: short `scales` through both entry points; the error names `p.scales`, `[32, 1]` and `[64, 8]`.
- `quantized_embedding_refuses_short_biases_under_matching_scales`: short `biases` with matching `scales`, on both entry points.
- `block_float_embedding_checks_scales_rows_without_biases`: an mxfp4 table (no `biases`) with short `scales`.

Each has a positive control (`affine_plane(64)` and a matching mxfp4 table still load). With the `check_scales_leading_axes` call removed, all four fail; with it restored they pass.

## 5. Results

spark-102, GB10, `--features cuda`, under gpu-lock.

| Item | Result |
|---|---|
| `layers::scales_axes_tests` | 6 passed |
| Filters `embedding` / `quantiz` / `layers::` | 23 / 96 / 124 passed |
| Root crate `lille_130m`, `gpt2`, `gpt_neox`, `mamba`, `bailing_moe`, `florence`, `embedding_table`, `quantized_embedding`, `embed` | pass (19, 33, 36, 52, 88, 188, 7, 2, 420) |
| `--bin mlxcel` | 363 passed |
| `gpt_bigcode` | 28 pass one at a time; the filtered batch run aborted once in `cudaStreamEndCapture`, the known CUDA graph-capture flake on this host, not a load-time check |
| `cargo clippy --features cuda -p mlxcel-core -p mlxcel --lib --tests -- -D warnings` | passes |
| `check_used_by.py`, `check_cross_repo_refs.py`, `check_env_var_docs.py`, `check_technical_reports_layout.py`, `cargo fmt --all -- --check` | pass |

Real checkpoints, release build, `mlxcel generate --temp 0`:

| Checkpoint | Layout | Result |
|---|---|---|
| `llama-3.2-1b-instruct-4bit` | affine 4-bit, tied embedding | "The capital of France is Paris." |
| `olmoe-1b-7b-0924-nvfp4-gs` | nvfp4 embedding, `scales` `[50304, 128]`, no `biases` | coherent completion |
| `minicpm-v-4.6-mxfp4` | mxfp4 | loads and generates |

## 6. Limits

- **Metal was not run.** Metal-only steps were not run on this CUDA host.
- **`QuantizedWeight::new` is out of scope.** It is infallible and its callers build planes by hand; a follow-up is for an audit that finds an unchecked caller.

## 7. Learning Points

- When a loader invariant is added to one constructor (`UnifiedLinear`, #3457), grep for sibling constructors of the same kind; the embedding loader was missed for that reason, and a per-family patch (Lille, #3542) left the rest exposed.
- Putting the check in the one constructor all paths reach (and a private field that blocks struct literals) is what makes a single call sufficient.
- Revert the fix and confirm the new tests fail; this ties each test to the change.

## Related

- Issue #3568: this PR closes it.
- #3457: added `check_scales_leading_axes` to `UnifiedLinear`.
- #3542: Lille-only patch of the embedding case.
- #976: removed the hand-built `QuantizedEmbedding::new`.

| Hash | Type | Message |
|---|---|---|
| `93148e39` | fix | validate scales and biases rows in QuantizedEmbedding loading |
