# Technical Report: PR #4213 - Parse Gemma3n QMV on IREE 3.14 and fit large Qwen-VL images

**Date**: 2026-12-21
**Status**: Complete, report recorded before merge (closes #4192, part of epic #4202)
**Languages**: Rust (OpenXLA emitters, multimodal host preprocessors, shared Qwen2-VL processor)
**Risk Level**: Low to medium (the MLIR text change is mechanical and compile-tested; the capacity cap changes what the OpenXLA Qwen-VL path does with large images, and leaves the MLX path untouched)

## Executive Summary

Issue #4192 grouped three multimodal defects found in the GB10 OpenXLA sweep. Two are fixed here, and the third turned out to be model behaviour, not a defect.

1. **Gemma3n native QMV did not parse on IREE 3.14.** The emitter wrote the inherent `objects` attribute of `hal.executable.source` and the `workgroup_size` attribute of every `hal.executable.export` in the legacy `attributes {...}` dictionary. IREE 3.14 accepts those only in the `<{...}>` properties form, so gemma-3n-e2b-it-4bit failed at prefill compile. Both custom-dispatch emitters (Gemma3n QMV and the opt-in native 4-bit GEMV) now write the properties form, and new tests compile the emitted text with the pinned `iree-compile`.
2. **Qwen-VL refused ordinary images.** A 448px image produced 1024 patches on Qwen2-VL and 784 on Qwen3-VL, above the largest compiled vision buckets (256 and 512), and was refused. The OpenXLA host preprocessors now cap the resize area at the largest bucket, so one oversized image is downscaled to fit and the resize is logged.
3. **Qwen2-VL misreads a solid orange image.** This is model behaviour shared with the Hugging Face reference model. MLX, XLA, a checkpoint with the original BF16 vision tower, and the official `Qwen/Qwen2-VL-2B-Instruct` in transformers all give the same wrong answer. No encoder stage diverges, so the PR makes no Qwen2-VL encoder change, and the acceptance item is closed as not a defect.

## 1. Problem

### 1.1 Gemma3n QMV text form

The Gemma3n native kernels enter the graph as an external `hal.executable.source` whose PTX is embedded as a dense byte vector. The text came from a `format!` template in `emitter/gemma3n_qmv.rs`:

```
hal.executable.source private @custom_qmv attributes { objects = ... } { ... }
hal.executable.export ... { ... } attributes { workgroup_size = [...] }
```

IREE 3.14 enables strict properties in the assembly format for these ops, and the dictionary form fails with "custom op 'hal.executable.source' inherent attribute 'objects' cannot be parsed from attr-dict when strict properties in assembly format is enabled". bf16 Gemma3n e4b does not use QMV and ran, which is why only the 4-bit checkpoint broke. `native_qmv.rs` (the opt-in `MLXCEL_XLA_QUANT=native` GEMV) builds its blocks from the same pattern and had the same latent break.

The emitters produce this text directly, so no Rust type or golden notices when IREE changes the dialect syntax. A test that runs the compiler on the emitted text is the only check that catches it.

### 1.2 Qwen-VL vision capacity

The OpenXLA Qwen2-VL / Qwen2.5-VL tower is compiled for packed patch buckets `[16, 64, 256]`, the Qwen3-VL tower for `[16, 64, 256, 512]`. Each bucket costs a compile, and a grid above the largest one is refused rather than compiled on demand. The shared `Qwen2VLProcessor` resizes with the reference default `max_pixels`, which is far above those buckets, so any image much larger than 224px was refused with "exceeding qualified capacity".

### 1.3 Qwen2-VL orange image (no code defect)

The issue reported that qwen2-vl-2b-instruct-4bit describes the 224px solid orange fixture (`tests/fixtures/test_image.png`) as "a white cat with black spots", while Qwen2.5-VL and Qwen3-VL call it orange, and suspected the Qwen2-only branch of the XLA vision path. The investigation found the same answer on every path:

| Path | "Describe this image in one sentence." | "What color is this image?" |
|---|---|---|
| mlxcel MLX, qwen2-vl-2b-instruct-4bit | a white cat with black spots | blue |
| mlxcel XLA on IREE CUDA (f16 and f32) | a white cat with black spots | (not run) |
| mlxcel MLX, hybrid checkpoint with the original HF BF16 vision tower | a white cat with black spots | blue |
| HF `Qwen/Qwen2-VL-2B-Instruct`, transformers 4.49, fp32, CPU | a person standing in front of a wall, holding a cell phone | blue |

The reference model at full precision also fails to name the colour, and gives the same colour answer as mlxcel. The 4-bit vision weights dequantize to the HF BF16 weights within one quantization step (checked on layers 0, 15 and 31, every projection). The hybrid run removes quantization as a cause. On images with real content XLA and MLX agree: the shapes image gives "a red square, a blue circle, and a green triangle" on both, and a photo of two men gives "two men ... wearing a suit" on both. With no diverging stage, there is no first stage to fix, and a stage-parity test that "fails on main" cannot exist. The PR body and the #4192 issue comment record this; the issue's acceptance item is marked not met because the reference model also fails it.

## 2. Change Summary

| Area | Files | Change |
|---|---|---|
| Gemma3n QMV text | `src/lib/mlxcel-xla/src/emitter/gemma3n_qmv.rs` | Source and all six exports (`gemma3n_qmv`, `gemma3n_tanh`, `gemma3n_altup_coeff`, `gemma3n_altup_predict`, `gemma3n_geglu_bf16`, the SDPA vector export) use `<{...}>`. Template split into `format_executable_source(bytes)` so the text can be rendered without PTX. `GEMMA3N_QMV_ABI_VERSION` 6 -> 7. |
| Native GEMV text | `src/lib/mlxcel-xla/src/native_qmv.rs` | `export_block` and `executable_source_object` use the properties form. No version bump (see Technical Decisions). |
| Compile check | `src/lib/mlxcel-xla/src/iree_compile_check.rs` (new, test-only) | `compile_for_cuda(tag, mlir)` resolves the compiler through `iree::iree_compile_bin()` (runtime `MLXCEL_XLA_IREE_COMPILE`, else the build-time value), compiles to a vmfb in a `TempDir` for `sm_80`, and returns `None` when no compiler is configured. |
| Capacity constants | `src/lib/mlxcel-xla/src/vision_capacity.rs` (new), `lib.rs`, `emitter/qwen2_vl.rs`, `emitter/qwen3_vl.rs` | The bucket arrays move to an always-compiled module; the emitters re-export them. New public `QWEN2_VL_MAX_IMAGE_PATCHES` (256) and `QWEN3_VL_MAX_IMAGE_PATCHES` (512). |
| Processor ceiling | `src/vision/processors/qwen2_vl.rs` | New `capacity_max_pixels: Option<usize>` field, `with_capacity_max_pixels`, and `capacity_resize` (reports `uncapped -> capped` when the ceiling changed the result). Bounds are clamped after checkpoint bounds and after the `--image-min-tokens` / `--image-max-tokens` override. With a ceiling set, the long-side trim for thin images applies at any aspect ratio. |
| Host preprocessors | `src/multimodal/xla_vision_capacity.rs` (new), `host_preprocessor.rs`, `mod.rs` | `cap_processor` sets the ceiling to `max_patches * patch_size^2`; `Qwen2VlIreeHostPreprocessor` and `Qwen3VlIreeHostPreprocessor` cap at construction and log once per request (`tracing::info!`) when any image was downscaled. |
| Context floor | `src/multimodal/host_preprocessor.rs` | Under `xla-backend` the Qwen2-VL image context floor is derived with the capped area, 64 tokens instead of 16384. |
| Docs | `docs/environment-variables.md`, `xla_image_prefill.rs` module doc | `MLXCEL_XLA_CONTEXT_CAPACITY` describes downscaling of a single image and refusal of an over-capacity multi-image request. |

## 3. Technical Decisions

| Topic | Decision | Reason |
|---|---|---|
| Text form | Write `<{...}>` properties for inherent attributes | It is the form IREE 3.14 parses; the issue confirmed it by round-tripping a sample through the pinned `iree-opt`. |
| Gemma3n artifact version | Bump `GEMMA3N_QMV_ABI_VERSION` to 7 | The Gemma3n artifact identity is keyed on that version, so cached artifacts built from the old text rebuild instead of being reused. |
| Native GEMV version | No bump | Its source text is part of the graph hash that keys the vmfb cache, so changing the text already invalidates old artifacts. |
| Regression test | Compile the emitted text with the real compiler, plus an ungated text-shape test | A string check alone would pin today's syntax without proving IREE accepts it. The compile test proves it but skips without a pinned compiler, so the ungated test (dummy bytes through `format_executable_source`) keeps a guard on builds without CUDA PTX. |
| Capacity policy | Downscale one image to the largest bucket | The issue ruled out adding buckets (each costs a compile). Downscaling serves the request at the resolution the compiled graph supports; refusing an ordinary photo is worse for users. |
| Where the cap lives | An optional ceiling on the shared processor, set only by the OpenXLA preprocessors | The MLX path has no fixed capacity and keeps the reference resize unchanged. `None` is the default in both constructors, so no MLX caller can pick it up by accident. |
| Order of clamps | After checkpoint bounds and after the token-budget override | The override replaces the declared bounds; clamping before it would let `--image-max-tokens` exceed the graph. Clamping `min_pixels` too stops a large `--image-min-tokens` from forcing an upscale past the cap. |
| Thin images | Trim the long side at any aspect ratio when a ceiling is set | The reference trims only past 200:1 and otherwise lets the short side snap up to one factor above the cap. A ceiling is a hard limit, so the trim must always apply. Very thin images lose detail along the long edge instead of being refused. |
| Constants placement | A module in `mlxcel-xla` that compiles without the IREE runtime | The main crate reads the capacity for its context-floor guard in builds where the `iree` feature is off, so the constants cannot live behind it. |
| Multi-image requests | Keep the existing refusal | Splitting a capacity budget across images is a separate policy decision; the issue scoped this PR to single oversized images. |

Ruled out: adding larger vision buckets, falling back to the MLX encoder for oversized images (the OpenXLA path fails closed by design), and any Qwen2-VL encoder change for the orange image (no divergence to fix).

## 4. Verification

- New tests: `gemma3n_qmv::tests::emitted_executable_source_compiles_with_pinned_iree` and `native_qmv::tests::cuda_module_parts_compile_with_pinned_iree` compile with the pinned CUDA `iree-compile` and fail with main's text form (the strict-properties parse error). `executable_source_text_uses_the_properties_form` and `executable_blocks_use_the_properties_form` check the text without a compiler. `capacity_cap_holds_against_a_larger_override` and `xla_vision_capacity::tests::*` check that 448px, large odd-aspect and thin images fit 256 patches (Qwen2-VL, patch 14) and 512 (Qwen3-VL, patch 16), and that only changed images are named in the log line.
- Changed expectations, all following the behaviour the issue changes: the Qwen2-VL floor tests expect 64 under `xla-backend` and keep 16384 without it; the identity tests expect `abi-v7`.
- GB10, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`: gemma-3n-e2b-it-4bit answers "The capital of France is Paris." through `generate` and `serve`. The 448px shapes image runs on qwen2-vl-2b-instruct-4bit (logged `448x448 -> 224x224`), qwen2.5-vl-3b-instruct-4bit and qwen3-vl-2b-instruct-4bit, and each names the red square, blue circle and green triangle.
- The compile tests need `cargo test -p mlxcel-xla --features iree --release --lib`; the `test-fast` iree lib build does not link (see the crate README).

## 5. Known Limits

- **Compile tests skip without a compiler.** They protect only hosts and CI jobs that configure `MLXCEL_XLA_IREE_COMPILE`. Elsewhere only the text-shape tests run, and those pin the syntax, not IREE's acceptance of it.
- **Downscaling loses detail.** A 448px image is seen at 224px on Qwen2-VL. Text-heavy or fine-detail images will read worse on the OpenXLA path than on MLX until larger buckets exist.
- **Multi-image requests** whose packed total exceeds the bucket are still refused with "exceeding qualified capacity".
- **Floor and cap gates differ.** The context floor uses the cap whenever `xla-backend` is built, while the cap itself is applied by the IREE host preprocessors (`xla-iree`). They agree for every build that runs the IREE vision path.
- **Qwen2-VL on flat colour.** Qwen2-VL-2B misreads uniform images on every path, including the reference model. Tests and demos should use images with content when checking this family.
