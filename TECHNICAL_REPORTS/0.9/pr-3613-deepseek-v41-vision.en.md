# Technical Report: PR #3613 - Add DeepSeek-V4.1 vision (deepseek_v41 VLM)

**Date**: 2026-12-01
**Status**: PR open (closes #2389). Unit and static verification passed; no real-checkpoint image validation (the pack is ~239 GB and is not in the local store).
**Languages**: Rust, Python
**Risk Level**: Low

## Executive Summary

This PR turns the DeepSeek-V4.1 text decoder merged in #3603 into an image-capable model. It adds a ViT tower with 2D half-split RoPE, a space-to-depth Aligner, learned image span markers, an image-aware MoE router (`gate.bias_vl`), engram dead-token masking, and a resize/patchify processor, then routes `deepseek_v41` to the new `DeepSeekV41VLM` only when the checkpoint actually ships `vision.*` tensors. The merge review also bounded the image plan and added weight-shape validation, two issues that were reachable through a malformed checkpoint rather than through image bytes.

## 1. Problem Statement

### 1.1 What was missing

The text decoder can answer prompts but has no way to accept an image. DeepSeek-V4.1 image input is not a bolt-on: the image is represented as a run of learned span tokens in the prompt, each image slot is filled by an Aligner row, the MoE router uses a separate selection bias at image positions, and engram must treat image positions as dead tokens so n-gram look-back does not cross them. mlxcel had no V4 or V4.1 vision tower at all, because the V4 port left VLM wrapping out of scope.

### 1.2 Why the text decoder could not simply be reused

The merged text path decides text-versus-VLM nowhere, drops vision keys in sanitize, and has no image mask. All three had to change without regressing the text decoder, which mattered because #3603 had just merged and its tests must keep passing.

## 2. Change Summary

| Area | Change |
|---|---|
| `src/vision/encoders/deepseek_v41.rs` | ViT (patch Linear over `3*patch^2`, 32 pre-norm blocks, bidirectional attention with `wqkv` bias, 2D half-split RoPE, SwiGLU) and the space-to-depth Aligner (channel-major, zero-padded trailing blocks). |
| `src/vision/processors/deepseek_v41.rs` | Resize plan, aspect clamp, min-pixel upscale, 1024-token shrink, gray pad, normalize, row-major patchify. |
| `src/vision/deepseek_v41_vl.rs` | Builds each image's span rows (`image_start`, rows with `image_newline`, `image_end`) and merges them through the shared `masked_scatter` contract. |
| `src/loading/vlm_deepseek_v41.rs`, `src/loading/vlm.rs`, `src/loading/mod.rs` | VLM loader, keep-vision sanitize call, encoder/aligner/marker build, registered with its peers. |
| `src/models/deepseek_v41.rs`, `_block.rs`, `_moe.rs` | Optional image mask from `input_ids == image_token_id`, input-embeddings prefill path, `bias_vl` router selection, engram dead-token mask, image token suppressed from sampling. |
| `src/models/deepseek_v41_sanitize.rs` | Keep-vision mode that keeps `vision.*`, `aligner.*`, `image_*` and renames `.gate.bias_vl`; the text arm is unchanged. |
| `src/multimodal/deepseek_v41_prompt.rs`, `vlm_runtime.rs` | Per-image span expansion and preparation, named error for images on a text-only checkpoint. |
| `src/models/detection.rs`, `mod.rs`, `registry.rs`, `model_metadata.rs`, `loaded_model*.rs` | `DeepSeekV41VLM`, text-or-VLM detection gated on `vision_config` plus shipped `vision.*`, runtime capability and `VlmRuntimeRef` wiring. |
| `docs/supported-models.md` | VLM capabilities, memory requirement, and not-validated caveats for the V4.1 row. |

35 files, +2584 / -46 lines.

## 3. Technical Decisions

### 3.1 Detection requires both a vision config and shipped vision weights

A `deepseek_v41` config can carry `vision_config` while the converted pack holds only text weights. Routing on the config alone would build a VLM that fails at load. The detection arm therefore uses `detect_text_or_vlm_by_weights` with a `vision.` prefix probe: both a vision config and a `vision.*` tensor route to `DeepSeekV41VLM`, and anything else stays on the text decoder. `deepseek_v41_text` never routes to the VLM. This mirrors `muse_glimmer`, which already splits on weights rather than on the model type alone.

### 3.2 Keep-vision mode instead of a second sanitizer

The #3603 sanitizer drops `vision.`, `aligner.`, `image_` and `.gate.bias_vl` for text loading. Duplicating it would create two implementations of key renaming, fp8/fp4 repacking and expert stacking that could drift. The PR adds a mode flag: the text arm is byte-identical to the merged behavior, and the keep-vision arm flips only the drop predicate plus the `bias_vl` rename. The sanitize tests assert both arms, so a future change to one cannot silently change the other.

### 3.3 The image mask is selection-only and inert without images

At image positions the router selects experts with `bias_vl` instead of `bias`, but the gate weights stay unbiased. The mask is derived from `input_ids == image_token_id` only when the VLM path sets that id, so the text-only route passes `None` and every where-select is a no-op. The image token id is also added to the suppressed set so decode never samples it. Engram receives the inverse mask and treats image positions as dead tokens, which closes the gate and breaks n-gram look-back.

### 3.4 A dedicated span expander, because spans vary per image

The shared expansion helper in `vlm_prompt.rs` assumes one token count per image. DeepSeek's span length depends on each image's resized grid, so preparation expands one placeholder to its own per-image span and rejects a placeholder/image count mismatch by name. The scatter still uses the shared `masked_scatter` contract, which keeps the merge behavior in one place.

### 3.5 The image plan was bounded before merge

The first implementation computed the span `n_llm_h * (n_llm_w + 1) + 2` in i32 and accepted any `vision_max_image_tokens`. A malformed config could wrap the span, pass the budget check, and drive `pad_to` into a multi-gigabyte allocation. The merge fix computes the span in i64 with saturation, clamps planned edges, bounds patch size, downsample ratio, max image tokens and min pixels, and returns an empty canvas for a zero-edge plan. At the same time the ViT and Aligner now validate every weight shape at load, because a shape mismatch reaching the infallible matmul would abort across the MLX FFI instead of returning a Rust error. Raw image bytes were already bounded by the shared decoder limits, so these paths were reachable through a checkpoint, not through an image.

## 4. Verification

`cargo test --lib deepseek_v41` passes 89 tests, with `models::deepseek_v41` (66), `models::detection` (109), `models::registry` (22) and `multimodal::vlm_runtime` (64) also green. The processor tests cover four or more aspect ratios including a shrink above 1024 tokens and an upscale below the minimum pixel budget; the encoder tests check Aligner channel-major order and zero padding and 2D RoPE against hand-computed cos/sin; the MoE tests check `bias_vl` only at image positions; the engram test checks that hash ids after an image span equal those of a fresh sequence starting at the span end; the merge tests check span row order and scatter order. The reviewer re-ran the upstream `plan_image_grid` and a pure-Python Aligner and RoPE reimplementation and matched the Rust vectors. `cargo clippy --lib --tests -- -D warnings`, `cargo fmt --check`, `check_used_by.py` and `check_cross_repo_refs.py` pass.

## 5. What Remains Unverified

The roughly 239 GB `mlx-community/DeepSeek-V4.1-Flash-MLX-2bit` pack is absent, so real-checkpoint image generation, greedy parity against `mlx_vlm.generate --temp 0` with an image, and a `mlxcel-server` chat completion with an `image_url` part were not run. The model needs an M-series host with at least 256 GB of unified memory, or the offloaded engram path plus a reduced-expert pack. Other residual risks: the text-only image rejection for this family is covered at the detection and message level but not driven end to end, because the family has no tiny weight fixture; pixel-level padding parity is unverified because the repo uses CatmullRom as its PIL bicubic stand-in; and whether every published pack ships `gate.bias_vl` per layer and keeps vision tensors at bf16 is unknown without the pack. Native packed vision weights with `.scale` sidecars are refused by name rather than dequantized.

## 6. Learning Points

Wrapping a just-merged decoder is a good moment to add a mode to an existing sanitizer rather than fork it, because the text path is the regression surface. Detection should depend on what the pack actually contains, not only on what its config declares. And an image plan is arithmetic on untrusted dimensions even when the image decoder is bounded, so width, height, patch size and token budget all need the same overflow discipline as the span itself.
