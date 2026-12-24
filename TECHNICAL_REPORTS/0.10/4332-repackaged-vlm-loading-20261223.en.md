# Technical Report: PR #4332 - Load repackaged VLM conversions on OpenXLA

**Date**: 2026-12-23
**Status**: Complete, report recorded before merge (closes #4309)
**Languages**: Rust (OpenXLA crate)
**Risk Level**: Medium (every OpenXLA checkpoint now takes its shard list from one function)

## Executive Summary

Repackaged mlx-community VLM conversions that MLX loads were refused on OpenXLA before any weight was read. The config probes and the loaders now find shards, tensor names and packed vision weights by the same rules. `molmo2-4b` and the 8B and 32B Qwen3-VL 4-bit conversions load and answer correctly.

## 1. Problem Statement

| Checkpoint | Cause of the refusal |
|---|---|
| `molmo2-4b` | `model.safetensors.index.json` is the source repository's and names shards that are not there |
| `qwen3-vl-8b-4bit`, `qwen3-vl-32b-4bit` | The same stale index, and the config reader took a quantized `config.json` to mean a quantized vision tower |

The weight loader already fell back to the directory for a stale index. The config probes, which run first, did not.

## 2. Technical Decisions

| Option | Assessment |
|---|---|
| Add the fallback to each probe | Rejected: this duplication is how the readers came to disagree |
| **Chosen: one reader of `weight_map`** | `shard_path::checkpoint_shard_files` serves the probes, the loader and the Phi-4 audio loader |
| Read the vision tower's packing from `config.json` | Rejected: a conversion may leave the tower in floating point under a quantized config |
| **Chosen: the safetensors header decides per tensor** | A packed tensor resolves through the existing `QuantPlan::for_tensor`, so per-module overrides apply |

An index entry that is not a plain file name is hostile rather than stale, so it is refused and never scanned past.

## 3. Implementation Details

| File | Change |
|---|---|
| `shard_path.rs` | `checkpoint_shard_files` and `required_shard_files` |
| `emitter/quant_plan.rs` | `HeaderProbe` resolves names as the loader does; `vision_tensor_packing` decides how a vision tensor is stored |
| `emitter/moe_families.rs`, `emitter/mla_config.rs` | The ERNIE, GraniteMoE and MLA probes ask through `HeaderProbe` |
| `qwen2_vl_runtime.rs`, `qwen3_vl_runtime.rs` | Both loaders use `vision_tensor_packing` |
| `phi4_audio.rs`, `iree.rs` | Use the shared shard list; the private copies are gone |

The files are in `src/lib/mlxcel-xla/src/`.

## 4. Verification

GB10, OpenXLA CUDA.

- `molmo2-4b`, `qwen3-vl-4b-4bit`, `qwen3-vl-8b-4bit`, `qwen3-vl-32b-4bit` and `qwen2-vl-2b-4bit` answer a text question and read a red square with the text "CODE 5739". All five ran before the last merge of main; `qwen3-vl-8b-4bit` was repeated after it.
- Phi-4 multimodal transcribed a spoken question through the new shard lookup.
- The header sweep over 354 local directories checks 171, skips 183 and refuses none. Five directories with a stale index used to be skipped and are now checked.
- `mlxcel-xla` lib tests: 948 passed with `iree`, 882 without. Clippy, fmt and the env-var docs check are clean.
- The new stale-index, missing-index, prefixed-name and vision-width tests fail on the previous code.

One expectation changed type, not value: `quantization` is compared with `QuantConfig::affine(4, 64)` instead of `(4, 64)`. Artifact fingerprints are unchanged for checkpoints that already loaded.

## 5. Caveats and Follow-ups

- **Qwen3-VL 8B misreads the full-size test images on its own, not because of the MLX backend.** With `qwen3-vl-8b-4bit`, MLX answered wrongly on five of five generated test images, while OpenXLA read both images it was given. The original weights in HF transformers fail on the same five full-size images, and MLX reads the text when the image is 352x352, the size OpenXLA reduces these images to. The 30B-A3B behaves the same way: with its original weights, HF starts with the same wrong token as MLX on a failing 800x800 image, while MLX transcribes ordinary text pages correctly (#4334, closed as model behavior).
- A Qwen vision tower that mixes two bit widths or group sizes is still refused, now naming the tensor.
- An audio tensor stored in two Phi-4 shards is refused, where the index used to pick one.
- `llava-1.5-7b-4bit` answers correctly, but its vision tower runs on the host because its center-crop preprocessing is outside the IREE path.
