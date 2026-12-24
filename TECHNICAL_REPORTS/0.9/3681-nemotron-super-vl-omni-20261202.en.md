# Technical Report: PR #3681 - Nemotron 3.5 Super VL (nemotron_h_omni)

**Date**: 2026-12-02
**Status**: Open, pre-merge. Nemotron 3.5 Super VL and Nemotron 3 Nano Omni were both run on real 4-bit checkpoints and the changed versus reverted numerics were traced. The NVFP4 pack, a `mlx_vlm.generate` cross-check, and the `OpenXLA feature compile` job are not verified (see section 8).
**Languages**: Rust (plus model-support documentation)
**Risk Level**: Medium. The change is additive for Super VL, but the float32 resize and float32 position-embedding resample also move Nano Omni numerics, and the parity claim is measured against the previous Rust arm rather than against `mlx_vlm`.

---

## Executive Summary

Nemotron 3.5 Super VL is a 120B-A12B hybrid VLM whose decoder is the Nemotron-H stack mlxcel already runs and whose vision side is the same C-RADIOv2.5-H tower and `mlp1` projector as Nemotron 3 Nano Omni. This PR teaches the existing Omni path to load it by routing the `nemotron_h_omni` model type, sanitizing the new weight names, attaching an optional vision final LayerNorm, and accepting a `null` `sound_config`. It also fixes three shared image-path numerics differences from the Python reference: the resize now runs as float32 antialiased bicubic on unrounded pixels, the RADIO position table resamples in float32, and multi-image features with different token counts concatenate on the row axis. Both families were traced with the change and with it reverted, and the change moves only positions the reference itself left undecided.

---

## 1. Problem Statement

### 1.1 Background

Nemotron 3.5 Super VL is published with `model_type: nemotron_h_omni` and architecture `NemotronH_Omni_Reasoning_V3`. Its text decoder is the same interleaved Mamba / attention / LatentMoE schedule as the Nemotron-H checkpoints mlxcel supports (88 layers, 512 experts, top-22, `moe_latent_size` 1024), and its vision path is the C-RADIOv2.5-H tower plus the `mlp1` projector that Nemotron 3 Nano Omni uses. The two models therefore share almost all of the runtime, which makes a separate model family unnecessary, but the Super VL config and checkpoint differ from Nano Omni in several places that the existing loader and image path did not handle.

The image path also had three numerics differences from the `mlx_vlm` reference that had gone unnoticed because Nano Omni still produced plausible descriptions. The reference resizes the float32 `[0, 255]` pixels with an antialiased bicubic kernel before normalization; mlxcel resized the u8 image with the `image` crate's CatmullRom path, which rounds and clips. The reference casts the learned RADIO position table to float32 before resampling; mlxcel resampled it in its stored activation dtype. And the multi-image path concatenated per-image `[1, n_i, H]` features on axis 0, which is a shape error as soon as two images yield different token counts.

### 1.2 Existing Issues

- **Not routed**: `nemotron_h_omni` was absent from detection and from the architecture registry, so `mlxcel arch --json` did not list it and a Super VL checkpoint would not reach the Omni VLM loader.
- **Loader rejected the config**: the Super VL `config.json` keeps `sound_config` as an explicit `null`. A bare `get("sound_config")` tried to deserialize `null` into `NemotronOmniAudioConfig` and failed, instead of treating audio as absent.
- **Weight layout**: the Super VL checkpoint stores the optional final LayerNorm under `vision_projector.vision_final_layernorm.*` and ships training-only `summary_idxs` tensors that the reference drops. Neither rename nor drop existed.
- **Optional final LayerNorm**: Super VL applies a LayerNorm to the RADIO features before the pixel-shuffle reshape. Nano Omni has no such tensors. The shared wrapper had no place to attach it.
- **Resize numerics**: u8 CatmullRom rounded and clipped before normalization, while the reference resizes float32 `[0, 255]` pixels with `antialias=True`.
- **Position-embedding numerics**: a bf16 or f16 `pos_embed` table was resampled in that dtype, rounding the interpolation weights before the activation dtype cast.
- **Mixed image sizes**: the per-image features were concatenated before flattening, so `n_1 != n_2` failed instead of stacking.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Super VL does not load or silently loads a different model | High | High without this change |
| Shared resize and pos-embed changes alter Nano Omni outputs beyond rounding | High | Low; traced, zero decided-position disagreements |
| The float path costs preprocessing time per image | Low | Low; preprocessing runs once per request |
| The optional LayerNorm is silently skipped when the config enables it | High | Low; missing weight is now a load error naming the tensor |
| Reference parity is unproven because `mlx_vlm` was not run | Medium | Certain, recorded as a deferral |

---

## 2. Technical Review

### 2.1 Security

The change adds no new network or filesystem input surface. Every new value (the final-LayerNorm flag, `layer_norm_eps`, the image size) comes from checkpoint metadata or the existing processor path. The one new failure mode is deliberate: when the config enables the final LayerNorm and the checkpoint lacks `vision_final_layernorm.weight`, the loader refuses to load and names the missing tensor, rather than running a structurally different model.

**Checklist:**

- [x] Input validation: config values are typed through serde with explicit defaults; a missing required tensor is a load error.
- [x] Authentication/Authorization: not applicable.
- [x] Data encryption: not applicable.
- [x] Logging: no new logging of user data; load errors name weight keys only.

**Issues Found:**

| Issue | Severity | Status |
|-------|----------|--------|
| None identified | - | - |

### 2.2 Performance

The checkpoint is large but runs on the target host. The added float resize performs one separable matrix contraction per image on the host/MLX and evaluates the result once, which is negligible next to a 69 GB load and a 256-token decode. The PR reports the following implementation-run numbers on a 128 GB M1 Ultra; they were not independently re-measured while writing this report.

| Area | Before | After | Notes |
|------|--------|-------|-------|
| Super VL load | not loadable | 19.9-24.5 s | 69.4 GB pack, 63.43 GB resident |
| Super VL text decode | not loadable | 24.17 tok/s | 42 tokens, greedy |
| Super VL image decode | not loadable | 32.29 tok/s | 256 tokens, 256 image tokens |
| Nano Omni load | 3.8 s | 3.8 s | 16.64 GB resident, unchanged |
| Nano Omni image decode | not re-measured for the old arm | 77.74 tok/s | 256 tokens |

The throughput figures are single runs on one host, not a benchmark sweep. They establish that the model runs and roughly where it sits; they are not a regression baseline.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none to a public API. The shared image path changes numeric output for Nano Omni, which is a behavior change but not an interface change.
- **New Dependencies**: none. The float resize reuses `src/vision/encoders/resample_matrix.rs`, already used by DeepSeek-OCR and LFM2-VL.
- **Compatibility**: Nano Omni checkpoints continue to load with `vision_final_layernorm = None`, and a checkpoint whose config lacks the key falls back to `num_nextn_predict_layers > 0`, which leaves Nano Omni off and enables the layer for an MTP-bearing Super VL checkpoint.
- **Checkpoint coverage**: the 4-bit `Duckets` pack was run. The 80.2 GB `nativ-community` NVFP4 pack shares the loader layout but was not downloaded or run.

### 2.4 Code Quality

- **Test Coverage**: seven new tests, listed in Appendix A. They cover routing, weight sanitization, the config default matrix, the fatal missing weight, mixed-token-count concatenation, the float resize contract, and the f32 position-embedding resample.
- **Code Complexity**: the shared wrapper gains one `Option<LayerNorm>` and one builder method; the loader gains three small helpers and a sanitizer rename.
- **Technical Debt**: decreased. Two long-standing numerics divergences in the shared Omni image path are closed rather than duplicated behind a flag. The PR notes two local clippy warnings under a newer toolchain, both in untouched files and byte-identical to `origin/main`, so they are toolchain drift, not this diff.

---

## 3. Technical Decisions

### 3.1 Reuse the Nano Omni path with an optional LayerNorm

**Context:**
Super VL and Nano Omni share the decoder family, the RADIO tower, the projector, the image processor, and the sequence-state surface. They differ in the config key, a weight rename, an optional LayerNorm, and the decoder size.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| New `NemotronHOmniVlModel` and loader | No shared-path risk | Duplicates the wrapper, processor, and sequence-state plumbing; two copies drift |
| **Chosen: extend `NemotronHNanoOmniVlModel` with `Option<LayerNorm>`** | One code path, one set of tests, additive for Nano | Shared image-path changes move Nano numerics |
| Detect and branch inside every method | Explicit per-family behavior | Branch sprawl; the families differ by one optional layer and a config key |

**Rationale:**
The only structural difference in the forward path is one optional LayerNorm, so an `Option` field keeps the runtime single-path. The shared numerics fixes are corrections toward the reference, not Super-only behavior, so applying them to both families is the desired outcome; the trace was run on both to prove it.

**Trade-offs:**
Nano Omni output changes slightly. The alternative, gating the fixes to Super VL, would preserve old Nano numbers at the cost of keeping a known divergence from the reference. The trace shows the change moves only undecided positions.

### 3.2 Float32 antialiased bicubic instead of the u8 CatmullRom path

**Context:**
The reference processor resizes the image as float32 in `[0, 255]` with `resize_bicubic_nhwc(..., antialias=True)` before normalization. The previous Rust path used `DynamicImage::resize_exact(..., FilterType::CatmullRom)` on a `u8` image.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Keep u8 CatmullRom for Nano, add float for Super | No Nano change | Two resize paths; known divergence remains |
| Hand-write a NEW float bicubic | Full control | Duplicates the existing separable kernel |
| **Chosen: reuse `interp_matrix` + `separable_resample` with `Cubic, antialias=true`** | Matches reference arithmetic, one shared kernel | Host contraction plus one eval per image |

**Rationale:**
`interp_matrix` already implements PyTorch's antialiased cubic formulation with ATen's `a = -0.5`, which is the arithmetic the reference's resize uses. Reusing it keeps the implementation honest and testable against an independent host contraction. The new test also asserts the result differs from the old u8 path, so the two cannot silently converge by rounding.

**Trade-offs:**
The resize allocates a float grid and evaluates it. Image preprocessing is per request and small relative to the forward pass, so this is acceptable.

### 3.3 Resample the position table in float32, then cast back

**Context:**
The reference casts `pos_embed` to float32 before the interpolation and back to the activation dtype after. Resampling a bf16 table directly rounds the interpolation weights.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Keep stored-dtype resample | No extra cast | Rounds weights; diverges from reference |
| **Chosen: cast to f32, resample, cast back to stored dtype** | Matches reference; test proves the two dtypes agree after round-trip | Two casts per call |

**Rationale:**
The cost is two small casts on a table that is already in memory. The test stores the same values as bf16 and as f32, resamples both to a different grid, and requires the bf16 result to equal the f32 result cast down, bit for bit.

### 3.4 Explicit config flag wins, otherwise infer from MTP layers

**Context:**
The reference's `Model.__init__` treats an explicit top-level `vision_final_layernorm` as authoritative. When the key is absent, it defaults to `text_config.num_nextn_predict_layers > 0`, because a checkpoint that ships an MTP head also ships the LayerNorm weights.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Require the explicit key | Simple | Would mis-handle a checkpoint that omits it |
| Enable whenever the tensors exist | No config logic | Diverges from the reference; hides a config/tensor mismatch |
| **Chosen: explicit key first, then the MTP-layer default, `llm_config` accepted** | Matches reference, handles both config shapes | Three-branch helper to test |

**Rationale:**
The flag decides whether the layer is *expected*; the loader then requires `vision_final_layernorm.weight` and treats its absence as a load error. That separates "the config says yes" from "the checkpoint is inconsistent", which is the failure the reference would also hit.

### 3.5 Flatten per-image features before concatenating

**Context:**
The previous code concatenated `[1, n_i, H]` tensors on axis 0. With images of different token counts, that is a shape error. The reference concatenates per-image token rows.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Pad to the max token count, then concatenate | Keeps a 3D tensor throughout | Padding rows would need masking in the scatter |
| **Chosen: flatten each image to `[n_i, H]`, concatenate on axis 0, reshape to `[1, sum(n_i), H]`** | Correct for mixed sizes; no masking | Two reshapes |

**Rationale:**
The scatter consumes a flat token sequence, so the batch axis carries no information until the end. Flattening first makes the concatenation a plain row stack and restores the batch axis once.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
config.json (model_type: nemotron_h_omni)
        |
        v
detection / registry  ->  NemotronHNanoOmniVLM
        |
        v
load_nemotron_h_nano_omni_vlm
  parse text_config / vision_config / processor_config
  drop null sound_config
  sanitize_vision_weights: drop summary_idxs, rename final LayerNorm, rename mlp1
  build text model (existing Nemotron-H path)
  build RADIO tower + mlp1 projector
  if final LayerNorm enabled: require vision_final_layernorm.weight, attach
        |
        v
NemotronHNanoOmniVlModel
  vision tower -> [optional LayerNorm] -> pixel shuffle -> projector
  per-image [1, n_i, H] -> [n_i, H] -> concatenate rows -> [1, sum(n_i), H]
        |
        v
merge into text embeddings -> Nemotron-H decoder
```

### 4.2 Key Code Changes

**File: `src/vision/nemotron_h_nano_omni_vl.rs`**

Before, the first image initialised the accumulator and every later image concatenated the full `[1, n_i, H]` tensor on axis 0. After, each image is flattened first and the batch axis is restored once at the end.

```rust
let shape = mlxcel_core::array_shape(&features);
let flat = mlxcel_core::reshape(&features, &[shape[1], shape[2]]);
acc = Some(match acc {
    None => flat,
    Some(previous) => mlxcel_core::concatenate(&previous, &flat, 0),
});
// ...
Some(mlxcel_core::reshape(&acc, &[1, shape[0], shape[1]]))
```

**Reason for change:** mixed token counts previously produced a shape error; now they stack on the row axis.

**File: `src/vision/processors/nemotron_h_nano_omni.rs`**

The u8 branch (`DynamicImage::resize_exact(..., FilterType::CatmullRom)`) is replaced by `resize_float_bicubic`, which builds `interp_matrix(..., ResampleKernel::Cubic, true)` per axis, applies `separable_resample`, evaluates once, and reads the float bytes back. A same-size request returns the source unchanged, mirroring the reference's size check.

**Reason for change:** the reference resizes unrounded float32 pixels with an antialiased kernel before normalization; the u8 path rounded and clipped first.

**File: `src/vision/encoders/nemotron_h_nano_omni.rs`**

```rust
let pos_dtype = mlxcel_core::array_dtype(&self.pos_embed);
let pos_embed_f32 = mlxcel_core::astype(&self.pos_embed, mlxcel_core::dtype::FLOAT32);
// ... resample ...
mlxcel_core::astype(&broadcast, pos_dtype)
```

**Reason for change:** the reference resamples in float32 and casts back to the activation dtype.

**File: `src/loading/vlm_nemotron_h_nano_omni.rs`**

`sanitize_vision_weights` drops `vision_model.summary_idxs` and `vision_model.radio_model.summary_idxs`, renames `vision_projector.vision_final_layernorm.*` to `vision_final_layernorm.*`, and keeps the existing `mlp1.{0,1,3}.*` to `mlp1.layers.{0,1,3}.*` rewrite. `vision_final_layernorm_enabled` implements the explicit-flag-then-MTP default, accepting either `text_config` or `llm_config`. `load_vision_final_layernorm` requires the weight and treats the bias as optional, matching `LayerNorm`'s `None` bias.

**Reason for change:** the Super VL checkpoint uses the new layout, and a config/tensor mismatch should fail loudly.

### 4.3 Data Model Changes

None. No cache, schema, or serialized format changes.

---

## 5. Learning Points

### 5.1 Antialiased bicubic on float pixels versus u8 filtering

**Concept:**
Resizing before normalization should happen on the same numeric domain as the reference. A `u8` resize quantizes intermediate values and clamps bicubic overshoot, while a float antialiased resize preserves the ringing and the sub-integer positions. When the two are followed by normalization, the difference is small per pixel but systematic.

**Application in this PR:**
The processor now converts RGB8 to float32 `[0, 255]`, builds separable antialiased cubic matrices with `interp_matrix(..., antialias=true)`, and contracts them with `separable_resample`. The test compares against an independent host contraction and also asserts the result differs from the old `CatmullRom` path, so a future refactor cannot quietly restore the u8 rounding.

**Common Use Cases:**
- Any vision preprocessor ported from a Python reference that resizes with `antialias=True` before normalization.
- Position-embedding resampling where the source grid differs from the runtime grid.

### 5.2 Optional layers driven by config plus tensor presence

**Concept:**
A checkpoint can describe an optional module in its config and still be inconsistent. Deciding expectation from the config, requiring the tensors when expected, and failing with the tensor name when they are absent catches config/weight mismatches at load.

**Application in this PR:**
`vision_final_layernorm_enabled` returns the config's answer. The loader then calls `load_vision_final_layernorm`, whose error names `vision_final_layernorm.weight`. A missing tensor cannot silently produce a model that skips the layer.

**Common Use Cases:**
- Optional final norms, output heads, or adapters whose presence is version-dependent.
- Checkpoints that ship a key with `null` instead of omitting it.

### 5.3 Concatenating variable-length image features

**Concept:**
Multimodal features are per-image `[1, n_i, H]`. Concatenating on the batch axis only works when every image has the same token count. Flattening to `[n_i, H]` first turns the operation into a row stack and postpones the batch-axis restore to the end.

**Application in this PR:**
`extract_image_features` flattens each image, concatenates on axis 0, and reshapes to `[1, sum(n_i), H]`. The test uses 256-token and 512-token images and checks the combined row count.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| `nemotron_h_omni` | Top-level `model_type` for Nemotron 3.5 Super VL | New detection and registry key |
| `NemotronH_Omni_Reasoning_V3` | The checkpoint's architecture string | Motivates routing, not a separate family |
| C-RADIOv2.5-H | The vision backbone shared with Nano Omni | Explains why the tower is reused unchanged |
| `interp_matrix` | Host-built separable interpolation matrices | Reused for the antialiased resize |
| `vision_final_layernorm` | Optional LayerNorm on RADIO features | The one structural forward difference |
| MTP | Multi-token prediction; `num_nextn_predict_layers` | Default source for the LayerNorm flag |

### Related Technologies/Frameworks

- **MLX**: the array runtime under `mlxcel-core`. Official docs: https://ml-explore.github.io/mlx/
- **mlx-vlm**: the Python reference for the Omni VLM path. Model directory: https://github.com/Neywa-Labs/mlx-vlm/tree/main/mlx_vlm/models/nemotron_h_nano_omni
- **PyTorch ATen upsample kernels**: the source of the antialiased cubic formulation. https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cpu/UpSampleKernel.cpp

### Related PRs/Issues

- Issue #3258: the Super VL support request this PR closes.
- Issue #3260: the bundled MTP head, explicitly out of scope for this PR.
- Issue #3201: the native ModelOpt mixed-precision pack, explicitly out of scope.
- PR/issue #1979: the earlier work that gave the Omni wrapper per-sequence state, which Super VL inherits.
- PR #3490: the earlier vision resize and frame-sampling parity work, related context for the float resize path.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 11 |
| Lines added | +559 |
| Lines deleted | -47 |
| Tests added | 7 |
| Checkpoint validated | `Duckets/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-MLX-4bit` (69.4 GB) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Model support | 3 | Detection, registry alias, loader routing and sanitization |
| Vision numerics | 2 | Float antialiased resize, f32 position-embed resample |
| VLM wrapper | 1 | Optional final LayerNorm, mixed-size concatenation |
| Tests | 4 | Seven tests across detection, loader, processor, tower, wrapper |
| Documentation | 1 | `docs/supported-models.md` row with the 69 GB footprint |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `120f390be` | feat | `feat(vlm): add Nemotron 3.5 Super VL (nemotron_h_omni) support` |

The branch also inherits `6eae5aaac` and earlier from `main`; this is the single commit under review.

---

## 8. Follow-up Actions

### Required

- [ ] Run the `nativ-community/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` pack (80.2 GB). It shares the loader layout and was not downloaded or run.
- [ ] Cross-check at least the first greedy tokens and a teacher-forced trace against `mlx_vlm.generate`. `mlx_vlm` is not installed and a second 69 GB load on the same 128 GB host was not feasible, so the issue's "matches mlx_vlm" and "improves or holds" sub-criteria remain unmeasured. The both-arms trace below is the substitute evidence.
- [ ] Confirm the `OpenXLA feature compile` CI job. It was pending on a self-hosted runner when the branch was handed back; `main`'s own run fails that job with a pre-existing infrastructure error unrelated to this diff.

### Monitoring Required

- Nano Omni image output after the resize and pos-embed changes. The trace shows no decided-position disagreement, but the change is active for that family on every image request.
- Preprocessing time per image request on the float resize path, especially at large patch grids.

### Future Improvements

- The bundled MTP head (#3260) and the native ModelOpt mixed-precision pack (#3201) remain out of scope.
- Native video input is not implemented for the Omni path.
- Long contexts on Super VL will exceed a 128 GB host; the 69 GB footprint leaves limited KV headroom.

---

## Appendix

### A. Test Results

Unit tests run with `cargo test --profile test-fast --features metal,accelerate --lib <filter> -- --test-threads=1`: 50 passed in the Nemotron filter and 1 in the detection filter.

| Test | What it locks down |
|------|--------------------|
| `nemotron_h_omni_routes_to_the_omni_vlm` | `nemotron_h_omni` reaches `NemotronHNanoOmniVLM`, including the `llm_config` shape |
| `vision_projector_final_layernorm_is_renamed_and_summary_idxs_dropped` | Sanitizer rename, drops, `mlp1` rewrite, unrelated keys pass through |
| `final_layernorm_defaults_on_when_mtp_layers_declared` | Explicit flag wins; MTP default; `llm_config` fallback; empty config off |
| `missing_final_layernorm_weight_names_the_tensor` | Missing weight is a load error naming `vision_final_layernorm.weight` |
| `two_images_with_different_token_counts_concatenate` | 256 + 512 token images produce 768 rows |
| `resize_is_float_antialiased_bicubic` | Matches an independent host contraction and differs from the u8 CatmullRom result |
| `pos_embed_resample_runs_in_f32` | bf16 and f32 tables resample to bit-identical bf16 output |

Static checks run after the final commit all exited 0: `check_env_var_docs.py` (434 names, 282 documented, 152 allowlisted), `check_cross_repo_refs.py`, `check_kernel_dtype_keys.py`, `check_crate_versions.py`, `check_technical_report_layout.py`, and `cargo fmt --check`. The `cargo-clippy` CI job passes on the PR.

### B. Performance Benchmarks and Numerics

Checkpoint runs, 128 GB M1 Ultra, from the implementation run:

| Checkpoint | Load | Resident | Text | Image |
|------------|------|----------|------|-------|
| Super VL 4-bit, 69.4 GB | 19.9-24.5 s | 63.43 GB | 42 tok, 24.17 tok/s | 256 tok, 32.29 tok/s |
| Nano Omni 4-bit | 3.8 s | 16.64 GB | - | 256 tok, 77.74 tok/s |

Server check: `POST /v1/chat/completions` with an `image_url` data URI returned HTTP 200, `prompt_tokens: 277` (256 image tokens), 128 completion tokens, with the answer in `reasoning_content` because the token budget was spent on the reasoning channel. `mlxcel arch --json` lists `nemotron_h_omni`.

Teacher-forced image trace (`examples/logit_trace`, `MLXCEL_TRACE_IMAGE=tests/fixtures/test_image_shapes.png`, 61 positions, `--decided 2`). The reverted arm restores the u8 CatmullRom resize and the stored-dtype pos-embed resample, nothing else.

| Family | Top-1 | Decided disagreements | Max gap at a disagreement | Perplexity (reverted -> changed) |
|--------|-------|-----------------------|---------------------------|----------------------------------|
| Super VL 4-bit | 2 / 61 | 0 / 18 | 0.500 | 18.4097 -> 18.1235 (-1.554%) |
| Nano Omni 4-bit | 2 / 61 | 0 / 17 | 0.250 | 28.1970 -> 28.0835 (-0.403%) |

Both arms move only positions the reverted reference left undecided (gap < 0.5), which is the rounding class rather than a behavior change. The input reaches the changed branches: the 448x448 fixture is upsampled to a 512x512 / 32x32 grid and the stored RADIO grid is 128x128, so both the new resize and the f32 pos-embed resample run.

**Evidence provenance:** the checkpoint runs, server check, and traces are reported by the PR's implementation run. They were not independently re-executed while this report was written; the report's independent work is reading the diff, the tests, and the surrounding code.

### C. References

- PR #3681: https://github.com/lablup/mlxcel/pull/3681
- Issue #3258: https://github.com/lablup/mlxcel/issues/3258
- Upstream image processor: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/image_processing_nemotron_h_nano_omni.py
- Upstream vision tower: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/vision.py
- Upstream model: https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/nemotron_h_nano_omni/nemotron_h_nano_omni.py
- Shared resample kernel: `src/vision/encoders/resample_matrix.rs`
- Benchmark methodology: `docs/benchmarks.md` (Judging a change that moves the numbers)
