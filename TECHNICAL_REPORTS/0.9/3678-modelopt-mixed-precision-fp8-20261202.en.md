# Technical Report: PR #3678 - feat: load ModelOpt MIXED_PRECISION FP8 layers as mxfp8

**Date**: 2026-12-02
**Status**: In review (open PR; closes #3201)
**Languages**: Rust, Markdown
**Risk Level**: Medium

---

## Executive Summary

NVIDIA's ModelOpt `MIXED_PRECISION` exports store some linears as NVFP4 and the rest as per-tensor FP8, and mlxcel previously rejected the FP8 entries before it reached the first attention projection. This PR classifies the FP8 layers, reconstructs each one on device through the shared E4M3 decoder, and requantizes it to MLX-native `mxfp8`; NVFP4 layers keep the existing triplet repack unchanged. It also makes `UnifiedLinear::from_weights` infer a bias-free plane's block-float layout from its packed-width to scale-group ratio, so the single `group_size` / `bits` pair a mixed export declares no longer forces one algorithm onto planes that use another.

The change is correct on the FP8 half and was checked against an independent numpy OCP E4M3 decode. It does not by itself make the default end-to-end run coherent on the validation checkpoint: the pre-existing default NVFP4 transcode route returns `inf` from MLX's Metal `nvfp4` `quantized_matmul` on that checkpoint's own planes. The working run needed the dense-native NVFP4 repack flags, and the overflow needs a separate fix.

---

## 1. Problem Statement

### 1.1 Background

ModelOpt `MIXED_PRECISION` writes the per-layer format in `quantized_layers` rather than in `config_groups`. An NVFP4 entry stores the `{weight, weight_scale, weight_scale_2}` triplet that the existing repack already handles. An FP8 entry stores E4M3 codes at full `[out, in]` shape, one f32 scalar `weight_scale` for the whole tensor, one `input_scale`, and no `weight_scale_2`. Most of NVIDIA's own `*NVFP4*` Hub releases use this mixed layout, including `nvidia/Qwen3.6-35B-A3B-NVFP4` (130 FP8 and 161 NVFP4 entries) and the `PhaniPendela/Qwen3.5-4B-W4A16-NVFP4` checkpoint used for validation (104 FP8 and 97 NVFP4 linears).

### 1.2 Existing Issues

- **Detector rejected FP8**: `is_modelopt_nvfp4` accepted only `NVFP4` / `W4A16_NVFP4` (and, since #3437, `MXFP8`). Any `{"quant_algo": "FP8"}` entry made the mixed declaration unloadable.
- **No per-tensor FP8 route**: the vendor FP8 route expects 128x128 block scales, and the compressed-tensors route refused `strategy: "tensor"` on purpose. The true weight is `e4m3(byte) * weight_scale`, and no route applied that scalar.
- **One declared pair for the whole export**: ModelOpt exports often declare a single `group_size` / `bits` pair, or none. After the FP8 half becomes `mxfp8` (group 32, 8 bits) while NVFP4 planes stay group 16, 4 bits, trusting the declared pair reads one plane with the other plane's algorithm. That is the "Unsupported packed weight" failure seen on the first attention projection.
- **The declaration was dropped in one path**: the `hf_quant_config.json` rewrite in `sanitize.rs` synthesized a plain NVFP4 declaration and discarded `quantized_layers`, so a mixed checkpoint read as plain NVFP4 and the per-layer pre-pass never ran.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| FP8 bytes reach the forward pass undecoded, producing fluent but wrong output | High | Low after this PR; layout match and scalar checks fail by name |
| A mixed export's plane is read with the wrong block-float algorithm | High | Low; the shape-ratio inference is the same rule `SwitchLinear` already applies |
| Peak load memory grows with reconstruction | Medium | Low; one tensor at a time, with the raw bytes and scale dropped before quantization |
| The default NVFP4 route remains unusable on the validation checkpoint | High | Certain until the separate overflow fix lands |
| A backend without native `mxfp8` aborts in the first forward pass | Medium | Low; the capability table is consulted before conversion |

---

## 2. Technical Review

### 2.1 Security

The change parses checkpoint tensors and a JSON declaration. It adds no network, authentication or command surface. The reconstruction helpers refuse a scale whose shape does not match its declared layout instead of broadcasting it: a `tensor` scale must have exactly one element, and a channel or block scale keeps its existing shape checks. This is a correctness guard, since silently broadcasting a mispaired scale would produce wrong logits without an error. Logging records layer entry counts, converted tensor counts and elapsed milliseconds, never weight values.

### 2.2 Performance

The FP8 half stays at 8 bits per weight. Decoding it to bf16, the rejected option (a), would double that half's weight memory. Reconstruction runs one tensor at a time: `requantize_fp8_layers` removes the raw E4M3 tensor and its scale from the weight map, reconstructs to f32, drops the originals, then quantizes and evaluates the packed plane and its scale before moving on, so the peak holds the reconstruction and the packed result rather than all four representations. The conversion target is MLX `mxfp8`, which the existing FP8 routes already ship and which the forward pass runs natively. No throughput measurement is included in the PR; the load-time `tracing::info` line reports only entry and tensor counts plus elapsed time.

### 2.3 Compatibility and Dependencies

- **Breaking changes**: none to the CLI or server API.
- **New dependencies**: none.
- **Behavior change**: compressed-tensors `strategy: "tensor"` is now accepted instead of refused, and `UnifiedLinear::from_weights` now prefers the shape ratio over the caller's declared pair for bias-free planes with uint8 scales. Affine planes (floating-point scales) are unaffected because the ratio helper returns `None` for them.
- **Backend gate**: every FP8 route now calls `require_native_mxfp8`, which reads `GpuBackendKind::quant_mode_support(QuantMode::Mxfp8)`. Metal, CUDA, ROCm and the CPU-only path all report `Native` today, so the guard changes no current result; it makes a future `ConvertTo` or `Unsupported` backend fail by name at load rather than in the first forward pass.

### 2.4 Code Quality

The per-tensor reconstruction and the `mxfp8` requantization were extracted into shared helpers (`reconstruct_tensor_fp8_tensor`, `quantize_reconstructed_fp8_to_mxfp8`) rather than copied into the ModelOpt route, so the compressed-tensors and ModelOpt paths keep one definition of the target layout, the no-biases guard and the per-tensor `eval`. Test files grew alongside the code: five new test functions, a new per-tensor fixture arm, and updated expectations where `FP8` moved from the rejected set to the accepted set.

---

## 3. Technical Decisions

### 3.1 Requantize FP8 to mxfp8, not bf16 and not NVFP4

**Context:**
The FP8 half needs a representation MLX can execute. The issue offered (a) decode to the checkpoint's float dtype and (b) requantize to `mxfp8`.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| (a) Decode to bf16 | Exact, simplest | Doubles the FP8 half's weight memory; the tree already rejected this for compressed-tensors FP8 |
| Requantize to NVFP4 | One 4-bit format for maximum Blackwell throughput | Drops the attention projections from a 3-bit to a 1-bit mantissa and undoes NVIDIA's own format choice |
| **Chosen: (b) requantize to mxfp8** | Keeps an 8-bit tensor-core format and the e4m3 mantissa; e8m0 block scaling is a power-of-two rescale; reuses an existing route and its measured error bound; does not double memory | A per-tensor scale does not map exactly onto `mxfp8`'s per-block E8M0 exponents; bounded, measured loss |

**Rationale:**
`mxfp8` is already the target of both FP8 routes in the tree, so the new path shares their decoder, error bound and forward behavior. NVFP4 was ruled out because it would discard the mantissa NVIDIA chose for attention. bf16 was ruled out on memory: it defeats the point of shipping the checkpoint at 8 bits.

**Trade-offs:**
The reconstruction is not lossless. The block maximum is mapped onto the top E4M3 step, so each value moves by at most half an E4M3 step within its 32-element group. Section 7 measures that loss against an independent reference.

### 3.2 Find FP8 tensors by layout, not by config path

**Context:**
The declaration names layer paths, but a config path does not always name a tensor. A MoE export lists one `experts` entry for a whole expert group (256 experts in `nvidia/Qwen3.6-35B-A3B-NVFP4`), and a VLM loader renames keys between the file and the weight map.

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Walk `plan.fp8` paths and look up each tensor | Simple | Misses per-expert expansions and renamed VLM keys; a listed path with no tensor is ambiguous |
| **Chosen: scan the weight map for the FP8 layout** | Covers per-expert entries and renamed keys; disjoint from MXFP8 and NVFP4 by construction | The declaration only says the format is present, so the layout predicate is the real contract |

**Rationale:**
An FP8 tensor in this declaration is exactly a `uint8` weight with a scalar `weight_scale` that is not itself `uint8`, and no `weight_scale_2`. NVFP4 triplets carry `weight_scale_2`; MXFP8 layers carry a 2-D E8M0 byte plane. The existing FP8 routes already rely on the same `weight_scale_2` invariant to stay disjoint. A matching tensor that cannot be decoded fails the load rather than reaching the model as raw bytes.

**Trade-offs:**
The layout predicate must stay in sync with the formats. The tests pin it with a constructed FP8 plane and with the MXFP8 and NVFP4 shapes beside it.

### 3.3 Infer a plane's block-float layout from packed-width to scale-group ratio

**Context:**
MLX packs `bits * in / 32` words per row and stores `in / group_size` scales, so `words / groups = bits * group_size / 32`. The three runnable bias-free modes have distinct ratios: 2 for NVFP4 (4-bit, group 16), 4 for MXFP4 (4-bit, group 32), and 8 for MXFP8 (8-bit, group 32).

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Thread a per-layer mode through every family loader | Explicit | Every family's config reader must learn the mixed-precision map; a VLM and MoE path each need their own plumbing |
| **Chosen: infer from the plane's shapes in `UnifiedLinear::from_weights`** | One shared rule; covers every family that builds a `UnifiedLinear`; mirrors what `SwitchLinear` already does for expert planes | The shapes must be trusted over the declaration, which is only safe because the ratio uniquely identifies the mode |

**Rationale:**
This is the same rule `SwitchLinear` applies to expert planes, lifted to dense projections. It keeps each layer on its own algorithm without a family-by-family change, which is what the FP8 half needs once it is `mxfp8` while its neighbours are NVFP4.

**Trade-offs:**
For a bias-free plane whose declared pair disagreed with its shapes, the shapes now win. That is intentional and matches how MLX stores the plane; a ratio that matches no runnable mode (or floating-point affine scales) falls back to the existing declared-pair inference.

---

## 4. Implementation Details

### 4.1 Architecture Changes

```
Before
  hf_quant_config.json -> modelopt_quantization_config (drops quantized_layers)
      -> is_modelopt_nvfp4 (rejects FP8) -> NVFP4 triplet repack only

After
  hf_quant_config.json -> modelopt_quantization_config (carries quantized_layers)
      -> is_modelopt_nvfp4 -> mixed_precision_layers
              |-> NVFP4 entries: existing triplet repack (sanitize.rs, unchanged)
              |-> MXFP8 entries: byte view to mxfp8 (raon1_mini opt-in, unchanged)
              `-> FP8 entries: layout scan -> E4M3 decode * scalar scale
                                -> quantize to mxfp8 (one tensor per eval)
  UnifiedLinear::from_weights -> infer_plane_block_float_layout (words/groups)
                                -> from_weights_with_mode(nvfp4 | mxfp4 | mxfp8)
```

### 4.2 Key Code Changes

**File: `src/models/modelopt_mixed_precision.rs`**

`mixed_precision_layers` replaces `mixed_precision_mxfp8_layers` as the full classifier and returns `MixedPrecisionLayers { nvfp4, mxfp8, fp8 }`. It accepts `NVFP4` / `W4A16_NVFP4` at group 16, `MXFP8` at group 32, and `FP8` at group 1 (or no declared group), requires at least one NVFP4 layer, and still errors by name on anything else, for example `W4A8_NVFP4_FP8`. `repack_mixed_precision_mxfp8_layers` becomes `repack_mixed_precision_layers`, which performs the existing byte-preserving MXFP8 rewrite and then calls the new `requantize_fp8_layers`. The FP8 pass sorts its prefixes for deterministic failure reporting, checks `require_native_mxfp8`, and for each tensor calls `reconstruct_tensor_fp8_tensor` then `quantize_reconstructed_fp8_to_mxfp8`, removes `weight_scale` and `input_scale`, and inserts `.scales`.

**File: `src/models/fp8_ct.rs`**

Adds `Fp8CtScaleLayout::Tensor`, accepts `strategy: "tensor"` in `ct_weights_layout`, and adds `reconstruct_tensor_fp8_tensor`, which decodes the E4M3 bytes and multiplies by a scale that must have exactly one element. The previous inline quantize, no-biases check and `eval` block is extracted to `quantize_reconstructed_fp8_to_mxfp8`, now shared with the ModelOpt route.

**File: `src/models/fp8_block.rs`**

Adds `require_native_mxfp8(what)`, which maps `QuantModeSupport::Native` to `Ok`, `ConvertTo(target)` to a named error explaining that no conversion is implemented for FP8 checkpoints, and `Unsupported` to a named error. The vendor block route and the compressed-tensors route call it before converting.

**File: `src/lib/mlxcel-core/src/layers.rs`**

Adds `infer_plane_block_float_layout`, which returns `("nvfp4", 16, 4)` for ratio 2, `("mxfp4", 32, 4)` for 4, and `("mxfp8", 32, 8)` for 8, and `None` for floating-point scales, a degenerate shape, or a ratio no runnable mode has. `UnifiedLinear::from_weights` consults it first for a bias-free plane, so the caller's declared pair no longer decides the algorithm when the shapes identify it.

**File: `src/models/sanitize.rs`**

`modelopt_quantization_config` now copies `quantized_layers` from `hf_quant_config.json` into the synthesized declaration. Without it, the mixed-precision detector saw a plain NVFP4 export and skipped both the per-layer MXFP8 rewrite and the new FP8 pass.

### 4.3 Data Model Changes

None. The change operates on the in-memory `WeightMap` at load: an FP8 tensor's `{p}.weight` (uint8 E4M3) and `{p}.weight_scale` (f32 scalar) plus `{p}.input_scale` are replaced by `{p}.weight` (packed uint32) and `{p}.scales` (uint8 E8M0).

---

## 5. Learning Points

### 5.1 Block-float layout arithmetic

**Concept:**
MLX stores a bias-free quantized plane as packed words plus a byte scale plane. For a row of `in` inputs, it writes `bits * in / 32` 32-bit words and `in / group_size` scales. Dividing the two observed widths gives `bits * group_size / 32`.

**Application in this PR:**
The ratio is 2 for NVFP4, 4 for MXFP4 and 8 for MXFP8, and those are the only bias-free modes MLX runs, so the ratio identifies the plane without a config lookup. The test builds a width-256 plane three ways and checks all three ratios plus two `None` cases.

### 5.2 Three FP8 spellings, one target

**Concept:**
The same E4M3 bytes appear under three sidecar layouts: vendor `fp8` block scales, compressed-tensors `float-quantized` channel, block or tensor scales, and ModelOpt per-tensor scales. MLX has no float8 dtype, so all three arrive as `uint8` plus a scale that the forward pass cannot apply.

**Application in this PR:**
All three reconstruct through the device E4M3 lookup table and converge on `mxfp8`. The new code reuses the existing decoder and quantizer instead of adding a fourth path.

### 5.3 Capability tables over build features

**Concept:**
`GpuBackendKind::quant_mode_support` is the single place that answers whether a backend can run a quantization mode. A loader that keys the decision on a build feature drifts from what the backend actually supports.

**Application in this PR:**
Every FP8 route now asks the table for `mxfp8`. The check is currently a no-op on all shipping backends, but it turns a future unsupported backend into a load-time error naming the backend instead of a forward-pass abort.

---

## 6. Further Learning

### Key Terms

| Keyword | Description | Relevance |
|---------|-------------|-----------|
| NVFP4 | 4-bit float weights (E2M1) with E4M3 block scales at group 16 and a per-tensor f32 scale | The other half of every mixed-precision export; left on the existing repack |
| MXFP8 | OCP microscaling format: E4M3 values with E8M0 power-of-two block scales at group 32 | The conversion target for every FP8 route |
| E4M3 | 8-bit float with 4 exponent and 3 mantissa bits | The code format of FP8 weights and of NVFP4's block scales |
| E8M0 | 8-bit exponent-only scale | MXFP8's block multiplier; a power-of-two rescale |
| `weight_scale_2` | ModelOpt's per-tensor f32 scale beside an NVFP4 triplet | The key that keeps NVFP4, MXFP8 and FP8 layouts disjoint |
| Packed-width ratio | `bits * group_size / 32`, observable as `words / groups` | Identifies a bias-free plane's algorithm from its shapes |

### Related Technologies and Frameworks

- **MLX**: the array and quantization runtime, including `quantize`, `quantized_matmul` and the custom Metal/CUDA kernels. https://github.com/ml-explore/mlx
- **mlx-lm / mlx-vlm**: the reference loaders for weight naming and quantization conventions. https://github.com/ml-explore/mlx-lm and https://github.com/Neywa-Labs/mlx-vlm
- **NVIDIA Model Optimizer** (formerly TensorRT Model Optimizer): the producer of `hf_quant_config.json` and the `MIXED_PRECISION` declarations. https://github.com/NVIDIA/Model-Optimizer
- **OCP Microscaling Formats (MX) v1.0**: the specification behind MXFP4, MXFP8 and NVFP4. https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf

### Related PRs and Issues

- [lablup/mlxcel#3201](https://github.com/lablup/mlxcel/issues/3201): the request and the maintainer decision to implement option (b). This PR closes it.
- [lablup/mlxcel#3437](https://github.com/lablup/mlxcel/issues/3437): prior ModelOpt mixed-precision work that added the byte-preserving MXFP8 rewrite for `raon1_mini`.
- [lablup/mlxcel#1806](https://github.com/lablup/mlxcel/issues/1806): the backend quantization capability table that `require_native_mxfp8` consults.
- [lablup/mlxcel#2351](https://github.com/lablup/mlxcel/issues/2351): the ModelOpt NVFP4 triplet repack in `sanitize.rs`.
- [lablup/mlxcel#3195](https://github.com/lablup/mlxcel/issues/3195) and [lablup/mlxcel#3196](https://github.com/lablup/mlxcel/pull/3196): per-expert NVFP4 tensor-scale stacking, already merged and reused here.
- [lablup/mlxcel#2842](https://github.com/lablup/mlxcel/pull/2842): the compressed-tensors FP8 route whose decoder and `mxfp8` target this PR shares.
- [lablup/mlxcel#1807](https://github.com/lablup/mlxcel/issues/1807) and [lablup/mlxcel#1808](https://github.com/lablup/mlxcel/issues/1808): the ROCm `mxfp4` / `mxfp8` kernel evidence recorded in the capability table.

---

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 10 |
| Lines added | +619 |
| Lines deleted | -94 |
| Tests added | 5 test functions, plus a new fixture arm and updated expectations |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 5 | FP8 classification, layout-driven reconstruction, shared `mxfp8` quantizer, tensor-scale compressed-tensors route, per-plane layout inference |
| Correctness | 2 | `weight_scale_2` disjointness kept as the route discriminator; scalar-shape refusal instead of broadcasting |
| Backend policy | 1 | `require_native_mxfp8` on every FP8 route through the capability table |
| Tests | 4 files | New FP8 and layout tests; detector expectations moved from rejection to acceptance |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `dfc6c895f` | feat | `feat(quant): load ModelOpt MIXED_PRECISION FP8 layers as mxfp8` |

---

## 8. Follow-up Actions

### Required

- [ ] **Fix the default Metal NVFP4 overflow, as its own change.** The default ModelOpt NVFP4 transcode route returns `inf` from MLX's Metal `nvfp4` `quantized_matmul` on `PhaniPendela/Qwen3.5-4B-W4A16-NVFP4` at activation magnitudes of `|x| <= 20`, about a quarter of outputs. It reproduces with the FP8 half bypassed in a local debug build, so this PR did not introduce it and does not resolve it. The cause is the ModelOpt parameterization: block scales up to 448 combined with a per-tensor scale around 1e-4, multiplied in f16 before the per-tensor scale is applied. The candidate fixes are to fold `weight_scale_2` into the block scales at load, or to accumulate in float32. Until then, the validation run needs `MLXCEL_NVFP4_DENSE_REPACK=1 MLXCEL_NVFP4_NATIVE_REPACK=1`.
- [ ] Validate a second family (for example `nvidia/Qwen3.6-35B-A3B-NVFP4`, MoE) once the NVFP4 overflow fix makes the default route usable.

### Monitoring Required

- After release, watch load failures that name `mxfp8` or `Unsupported packed weight` on ModelOpt checkpoints. A family whose config reader never builds a `UnifiedLinear` for the FP8 layer would surface here.
- The per-tensor conversion logs `entries`, `tensors` and `elapsed_ms`; a much larger `entries` than `tensors` count means the layout scan and the declaration disagree.

### Future Improvements

- Fold the capability table decision into a shared pre-pass so the three FP8 routes cannot drift.
- Consider whether other mixed-precision algorithms (`W4A8_NVFP4_FP8`, AWQ variants) can reuse the same requantization helpers if their layouts are ever supported.

---

## Appendix

### A. Test Results

| Check | Result | Verification |
|-------|--------|--------------|
| Targeted unit tests for the changed modules | 71 passed, plus 11 `mxfp` runtime tests | Reported by the implementation run; not restated in the PR body |
| Core `layers::` module | 125 passed, 1 ignored | Reported by the implementation run; the saved `core-gate-3201.log` ends mid-run, so its final summary could not be re-read |
| Independent numpy OCP E4M3 reference | 7 tensors, 78,643,200 elements; worst error 0.901528 of the half-E4M3-step bound; overall relative RMS 2.5209%; worst tensor 3.3041%; PASS | Re-verified for this report by re-running `/tmp/val3201/compare.py` against the 4.9 GB checkpoint on Apple M1 Ultra; the element count matches the saved `mxfp8` output tensors exactly (314,572,800 bytes of f32) |
| End-to-end `mlxcel generate` | Coherent with `MLXCEL_NVFP4_DENSE_REPACK=1 MLXCEL_NVFP4_NATIVE_REPACK=1`; the default NVFP4 route degenerates to token 0 | Asserted in the PR body; not re-run for this report because it needs a GPU and the 4.9 GB checkpoint |

The independent reference decodes the original E4M3 bytes with an OCP-conformant table and compares them to the `mxfp8` planes the Rust loader produced, so the only shared definition between reference and implementation is the E4M3 code table. The comparison targets the layer-0 linear-attention projections and the layer-3 full-attention projections (7 tensors: `in_proj_qkv`, `in_proj_z`, `out_proj`, `q_proj`, `k_proj`, `v_proj`, `o_proj`).

### B. Performance Benchmarks

No throughput or latency measurement is included. The change touches load-time conversion only, and the forward pass uses the same `mxfp8` and NVFP4 kernels as before. The PR reports load-time behavior, not decode speed.

### C. References

- Pull request: https://github.com/lablup/mlxcel/pull/3678
- Issue: https://github.com/lablup/mlxcel/issues/3201
- Validation checkpoint: https://huggingface.co/PhaniPendela/Qwen3.5-4B-W4A16-NVFP4
- MLX quantization implementation: https://github.com/ml-explore/mlx/blob/main/python/mlx/nn/layers/quantized.py
- MLX-LM: https://github.com/ml-explore/mlx-lm
- MLX-VLM: https://github.com/Neywa-Labs/mlx-vlm
- NVIDIA Model Optimizer: https://github.com/NVIDIA/Model-Optimizer
