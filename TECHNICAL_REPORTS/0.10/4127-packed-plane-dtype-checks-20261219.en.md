# Technical Report: PR #4127 - Refuse packed planes MLX cannot run, at load, in every quantized loader

**Date**: 2026-12-19
**Status**: Complete (closes #4119; 26 real checkpoint loads, none refused)
**Languages**: Rust, Markdown
**Risk Level**: Medium (every quantized linear, embedding and MoE expert in every model now passes these checks; a wrong check would refuse a real checkpoint)

## Executive Summary

MLX refuses a packed quantized plane whose weight is not `uint32`, and a block-float plane (no `.biases`) whose scales are not `uint8`. It does so inside `quantized_matmul`, `gather_qmm` or `dequantize`, where the throw crosses the cxx bridge as a process abort at the first forward pass. PRs #4108, #4112 and #4116 added these checks to the MLA and embedding loaders. This PR adds them to the shared linear loader, the fused QKV path, every MoE expert loader, the DeepSeek V4.1 engram table and the load-time `kv_b_proj` dequantize sites, all through two shared helpers.

## 1. Problem

Filed as #4119 from the security review of PR #4116. `UnifiedLinear::from_weights` never checked the packed dtype, and fell back to the declared quantization pair when a bias-free plane had float scales (`infer_plane_block_float_layout` returns `None` for non-`uint8` scales). The concrete path in the issue was a float-packed `kv_b_proj` on DeepSeek V2. None of these cases is an out-of-bounds read: MLX checks before any kernel runs. Each is a malformed checkpoint taking the process down instead of failing to load.

## 2. Technical Decisions

| Topic | Decision |
|---|---|
| Helpers | `check_packed_weight_dtype` and `check_block_float_scales_dtype` in `layers_plane_dtype.rs`, public, replacing the MLA-specific helper and an inline copy in the embedding loader |
| Where | `UnifiedLinear`, `QuantizedEmbedding`, `FusedQKVLinear` (builds its plane without `UnifiedLinear`), `QuantizedMultiLinear`, `mla/absorb`, `SwitchLinear::from_stacked_parts` and the 14 family-local expert loaders that call `gather_qmm` themselves (DeepSeek v1 to v3.2, ERNIE 4.5 text and VL, EXAONE MoE, GLM-4 MoE, GLM-4 MoE Lite, gpt-oss, Hunyuan MoE, Llama 4, Qwen3-Next, Step 3.5), the V4.1 engram table, and seven sanitize-time `kv_b_proj` dequantize sites |
| Order | After the existing leading-axes, bias-pairing and 1-bit checks, so their more specific errors still win |
| Not refused | Affine planes with float16, bfloat16 or float32 scales and biases. Only bias-free planes need `uint8` scales |

## 3. Verification

**Real checkpoints:** the reviewer loaded 15 before the expert-plane extension (affine 4 and 8-bit, 2-bit, mxfp4, nvfp4 MLX and ModelOpt repacked at load, mxfp8, mixed per-path OptiQ, quantized embedding, three quantized VLMs, a ColBERT embedder). After the extension the orchestrator loaded and generated from 11 MoE checkpoints with the final branch: OLMoE, DeepSeek V2 Lite, Moonlight, GigaChat3 8-bit, GLM-4.7 Flash, Kimi-VL A3B, Kimi Linear 48B, LongCat Flash Lite, Xing4.0 OptiQ, DeepSeek V4.1 Flash 2-bit (engram table) and DeepSeek V3.2. None was refused.

**Runtime producers:** every in-tree path that packs a plane at load or run time goes through MLX `quantize`, or writes `uint32` / `uint8` by hand (NVFP4 transcode, laguna block scales, solar_open GPTQ repack).

**Tests:** new refusal and acceptance tests for each loader family; float-packed fixtures across the repo converted to real `uint32` planes. A diagnostic run with the checks forced to panic showed no existing test passed only because of them. Main crate `models::`, `loading::`, `distributed::`, `audio::`: 6,733 passed; core `mla::`, plane dtype and block-float tests pass; fmt, clippy on both crates and `mlx_test_guard_coverage` pass.

Not run: CUDA, Linux, the workspace-wide suite.

## 4. Known Limits

- This PR checks dtypes only. Shape and config-dimension checks for MLA planes are #4116; other families rely on their own shape checks.
- `downloader::tests::fetch_into_hub_cache_rejects_unverified_answers` hung once during development (unrelated to this PR) and was excluded from later runs.
