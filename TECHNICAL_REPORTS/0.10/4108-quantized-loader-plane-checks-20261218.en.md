# Technical Report: PR #4108 - Check plane shapes and packed dtype in two quantized loaders

**Date**: 2026-12-18
**Status**: Complete (closes #4107; no malformed real checkpoint was loaded)
**Languages**: Rust
**Risk Level**: Low (load-time checks only; a checkpoint the new checks refuse could not run before)

## Executive Summary

Two quantized loaders accepted tensors that the GPU kernels cannot use safely. The MLA multi-linear loader did not compare the leading axes of `.scales` and `.biases` with `.weight`, so a malformed checkpoint loaded and the kernel could read past the scales buffer. The quantized embedding loader accepted a packed table that is not `uint32`, and MLX then aborted the process at the first lookup. Both are now load errors that name the tensor.

## 1. Problem

Both gaps were found while reviewing PR #4068 and are older than it.

- **`QuantizedMultiLinear::from_weights`** (DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite and LongCat Flash NGram, for `embed_q` and `unembed_out`). `quantized_matmul` indexes scales and biases by head and output row. The loader inferred the bit width and layout from the last axis only, so a short leading axis passed. The out-of-bounds read follows from the code; it was not reproduced.
- **`QuantizedEmbedding::from_weights_with_mode`** (also reached through `QuantizedEmbedding::from_weights` and `UnifiedEmbedding::from_weights`). MLX's `validate_quantized_input` throws for a packed weight that is not `uint32`. The throw happens at the first lookup or tied-head matmul and crosses the cxx bridge as an abort.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Shape check | Reuse `check_scales_leading_axes`, the check the embedding loader and `validate_quantized_packing` already use, and run it before the width solve |
| Dtype check | Only in the embedding loader. `validate_quantized_packing` still skips it, because many of its fixtures build f32 packed weights |
| Fixtures | Five fixtures that reached the embedding loader with f32 packed tables now build `uint32` (two in `layers.rs`, Mamba, Mamba2, GPT-2 position table) |
| Error text | Names the tensor and the dtype, through a new `dtype::name` helper |

No converter in the tree writes another packed dtype, and MLX's dequantize and the 1-bit embedding kernel already refuse one, so no checkpoint that ran before is refused now.

## 3. Verification

**Orchestrator, on the branch at main `fac62af06`:** fmt, clippy with `-D warnings` on both crates (lib, tests, bins), five CI scripts and the `mlx_test_guard_coverage` contract test (6) pass. Core `layers` and `dtype::tests`: 149 pass (1 ignored). Main crate selectors deepseek_v3, deepseek_v32, glm4_moe_lite, longcat_flash_ngram, gpt2, mamba, embed and bailing: 1,002 pass (10 ignored; the deepseek selectors overlap).

**Reviewer and security checker:** nothing at CRITICAL, HIGH or MEDIUM. Every path that builds a `QuantizedEmbedding` goes through the new check. The checks run at load only.

**Failing first:** not run against the old code. By reading it, the old loaders accept every input the new tests reject.

Not run: CUDA, Linux, the workspace-wide suite, a real DeepSeek or GLM4 MoE Lite checkpoint.

## 4. Known Limits

- `QuantizedMultiLinear::from_weights` still accepts a packed weight that is not `uint32`. MLX refuses it inside `quantized_matmul` before any kernel runs, so it is an abort at the first MLA forward pass, not an out-of-bounds read. Fixing it means converting about ten more f32 fixtures.
- A bias-free MLA plane whose shapes match no block-float layout is stored with the declared pair without checking the weight's width. MLX's dimension check catches a mismatch, again as an abort.
- `ffi_tests::nvfp4_vector_and_multi_row_paths_sum_rows_identically` fails on Metal, on this branch and on main `fac62af06` alike. It was added by the CUDA PR #3650 and does not touch these loaders.
