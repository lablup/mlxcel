# Technical Report: PR #3601 - Add Prism Hadamard Qwen3.5 (prism_hadamard_qwen35) support

**Date**: 2026-12-01
**Status**: PR open (draft), not yet merged. Validated against a real 2B checkpoint; the 27B pack and a real text-only pack remain unvalidated.
**Languages**: Rust
**Risk Level**: Medium

## Executive Summary

Prism's Ternary Bonsai 2 packs (`model_type: prism_hadamard_qwen35`) are architecturally stock Qwen3.5, but their 2-bit affine weights carry a signed, blockwise, normalized Walsh-Hadamard rotation folded into each packed projection's input axis. mlxcel had no way to represent that rotation, so the packs could not load. This PR adds a rotation and manifest module in `mlxcel_core`, two new `UnifiedLinear` / `UnifiedEmbedding` variants that apply the rotation around the packed matmul, loader and detection wiring for both the text-only (schema 1) and vision-language (schema 2) pack layouts, and a test suite. The change is deliberately inert for every existing model: a teacher-forced logit trace on a stock Qwen3.5 checkpoint disagrees at 0 of 1024 positions against the pre-change binary, while a real 2B pack generates coherent text and answers an image prompt and matches released `mlx-vlm` on a greedy raw-prompt completion.

## 1. Problem Statement

### 1.1 Background

Prism publishes Ternary Bonsai 2 checkpoints in a rotated 2-bit format. The tensors are ordinary MLX 2-bit affine weights at group size 128, but each packed projection's input axis was multiplied by a signed blockwise Hadamard matrix before quantization. At inference the same rotation must be applied to the activations before the quantized matmul, and the input embedding table, whose rows live in the rotated basis, must be rotated back after a lookup. Upstream `mlx-lm` (ml-explore/mlx-lm#1941) and `mlx-vlm` (Blaizzy/mlx-vlm#2293) both implement this; issue #2378 covers the text and VLM layouts together.

### 1.2 Existing Issues

- **No detection arm**: `qwen3_5` dispatches text versus VLM by weight probing (`src/models/detection.rs:871`), and there was no `prism_hadamard_qwen35` arm.
- **No rotated layer type**: `UnifiedLinear` had only `Quantized` and `Regular`. About 21 sites in the workspace destructure `UnifiedLinear::Quantized` directly (fused QKV, MLA absorb, MoE stacking, compiled MLPs, vision diagnostics), so adding a variant is a cross-cutting change.
- **Silent-garbage hazard**: a rotated plane read as plain affine loads without error and produces wrong output. Upstream's own test reports logit error rising from 0.17% to 133% when the signs are ignored, so every mismatch must be a named load error, never a fallback.
- **Rotation must exist once**: the f32 cast and sign placement (signs before the forward transform, after the inverse) have to match upstream exactly or the numerics diverge.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| A rotated plane loaded as plain affine without error | High (silent wrong output) | High without explicit checks |
| A new `UnifiedLinear` variant breaks an exhaustive match or a fused fast path | High (compile failure or unrotated fast path) | Medium |
| Registration of a new variant perturbs existing models | High (regression in unrelated families) | Low, but must be proven |
| Tensor/pipeline parallelism shards signs incorrectly | High (wrong basis per rank) | Medium if left unhandled |

## 2. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 28 |
| Lines added | +1685 |
| Lines deleted | -37 |
| Tests added | 12 new tests in `prism_hadamard_tests.rs` |

### Changes by Area

| Area | Files | Summary |
|------|-------|---------|
| Core rotation and manifest | `src/lib/mlxcel-core/src/hadamard.rs` (new), `lib.rs` | Manifest parse/validation, `prism_hadamard_rotate`, thread-local staging scope, sign and width validation |
| Core layers | `layers.rs`, `mla/absorb.rs` | `UnifiedLinear::HadamardQuantized` and `UnifiedEmbedding::HadamardQuantized`, rotation in `forward`, `dequantized_weight`, fused-consumer opt-outs |
| Loading and detection | `qwen3_5.rs`, `loading/vlm_qwen.rs`, `loading/special.rs`, `detection.rs`, `models/mod.rs` | Tied-output normalization, staged construction, adapter and VLM paths, schema-based routing |
| Parallelism guards | `distributed/tensor_parallel/llama_runtime.rs`, `qwen3_5.rs` (stage model) | Named rejections where signs cannot be sharded |
| Exhaustive match updates | `decision/clef.rs`, `vision/encoders/qwen3_vl.rs`, `vision/encoders/qwen2_5_vl.rs`, `vision/dense/sam3/linear.rs`, `models/{ernie4_5_moe,lfm2_embedding_head,lille_130m_shapes,nemotron_h,talkie_shapes}.rs`, drafter files | Keep matches exhaustive; fast paths that would ignore the rotation take their fallback or refuse |
| Tests and docs | `prism_hadamard_tests.rs` (new), `docs/supported-models.md` | Rotation round trip, rotated linear vs dense, block-0, manifest and sign violations, tied head, detection, scope, sidecars |

## 3. Technical Decisions

### 3.1 A third `UnifiedLinear` / `UnifiedEmbedding` variant, not a Qwen3.5-local enum

The rotation has to reach every packed projection in `qwen3_5.rs` and the tied embedding. A Qwen3.5-local linear enum would change dozens of field types in a 4200-line file for one family, and would diverge from the shared layer type every loader and fast path already consumes. Adding `HadamardQuantized { weight, block, signs }` keeps the change at the layer boundary: the loader claims paths from the manifest and builds the variant, and no projection call site in `qwen3_5.rs` changes.

The cost is that every exhaustive `UnifiedLinear` / `UnifiedEmbedding` match in the workspace must gain an arm. The PR updates all of them. Fused consumers that destructure `Quantized` to hand a packed triple to `quantized_matmul` (fused QKV, MLA absorption, MoE stacking, compiled MLPs, decision heads) return `None` from `quantized_weight()` / `as_quantized_weight()` / the fused-QKV probe, so they fall back to the generic `forward` that does apply the rotation. Returning `Some` there would skip the rotation and silently decode in the wrong basis.

### 3.2 A thread-local staged scope instead of threading the manifest through call sites

The loader has a manifest but the layer constructors are deep inside model construction and are shared with every other family. `hadamard::stage(&manifest)` pushes an RAII scope; `UnifiedLinear::from_weights` and `UnifiedEmbedding::from_weights` call `claim(prefix, kind)` against the innermost scope only. `HadamardScope::finish()` fails the load naming every manifest path that no packed layer claimed, and `Drop` pops the scope silently when construction returned early, so a failed load cannot leak stale claims into the next one. This keeps the model file unchanged and makes an unclaimed path (a manifest naming a module that is not a linear or embedding) a load error rather than a silently unrotated layer.

### 3.3 Rotation implemented once on `ops::wht_scaled`, with upstream sign placement

`prism_hadamard_rotate(x, block, signs, inverse)` casts to f32, multiplies by `signs` before the transform when forward and after it when inverse, reshapes to `[-1, block]`, runs `wht_scaled` with `scale = 1/sqrt(block)`, reshapes back, and casts to the input dtype. `block == 0` returns a copy. The sign placement mirrors upstream exactly: forward computes `H diag(signs) x`, inverse computes `H^{-1} y` then multiplies by `signs`, which is consistent because the normalized Hadamard matrix is symmetric and orthogonal. This is the same transform read the other way for the tied head, so the head and the embedding inverse agree.

### 3.4 Claimed-but-not-packed and wrong-kind are named errors, never plain-affine fallbacks

Both constructors claim the manifest record before the `scales` presence check decides the branch. If the manifest names a path that is not packed, the constructor errors instead of building a dense layer from rotated rows. A claimed packed linear with a `bias`, a `global_scale` sidecar, or runtime LoRA terms is rejected, because the rotated `forward` never applies the first two and the rotation does not commute with the third in the way the lookup applies them. `block > 0` requires an f32 sign vector of exactly the input width containing only -1 or +1; a NaN fails the squared-equals-one check. Width must be a multiple of the 128 element quantization group and, when the block is non-zero, divisible by the block. `rotation_signs()` centralizes the `block > 0 implies signs is Some` invariant: a hand-built variant that violates it panics with a clear message instead of silently skipping the rotation.

### 3.5 Tied head semantics

The pack sets `tied_output: true`, and all three loaders force `tie_word_embeddings: true` in the parsed text config (or inherit a top-level value when the text config lacks the key). The embedding lookup dequantizes the selected rows, casts to float16, and applies the inverse rotation; `UnifiedEmbedding::as_linear`, used for the tied head, rotates its input forward before the packed matmul. `dequantized_weight()` returns the effective dense matrix, which for the linear is `W H diag(signs)` (the inverse rotation applied to the rows), matching what the forward path computes.

### 3.6 Schema split for detection, and an explicit fallback

`manifest_from_config` only triggers on `model_type == prism_hadamard_qwen35`; a bare `schema_version` is deliberately not a trigger, so a future non-Prism Qwen3.5 config carrying the key cannot fail its load. `schema_version` defaults to 2 when absent (matching upstream mlx-lm), and must be 1 or 2. Detection routes schema 1 to the text model (`ModelType::Qwen35`), schema 2 to the VLM (`ModelType::Qwen35VLM`), and a missing schema to the stock vision-weight probe. Validation also requires `tensor_namespace` `mlx-lm-text` for schema 1 and `mlx-vlm-qwen3_5` for schema 2, `gdn_activation_layout: grouped`, and (schema 2) `base_model_type: qwen3_5`; present-but-wrong-typed values of the layout and base fields are named errors rather than defaults.

### 3.7 Explicit rejection where the rotation cannot be honored

Tensor parallelism and pipeline-parallel stages reject Prism packs with named errors. The sign vectors are not sharded, and a pipeline stage claims only a subset of the manifest, so a per-rank or per-stage rotation would decode in the wrong basis. Making this an error keeps a distributed load from silently producing wrong output. Adapter loads through `loading/special.rs` now parse the manifest and build through `from_weights_with_hadamard`, closing a path that previously read the unrotated planes.

## 4. Implementation Details

### 4.1 Core module (`src/lib/mlxcel-core/src/hadamard.rs`)

- `manifest_from_config(config) -> Result<Option<HadamardManifest>, String>` validates the pack contract and returns `Ok(None)` for non-Prism configs.
- `stage(&manifest)` / `HadamardScope::finish()` / `claim(prefix, kind)` implement the RAII scope.
- `load_signs(weights, prefix, block, in_features)` validates dtype, shape, and the -1/+1 constraint.
- `prism_hadamard_rotate(x, block, signs, inverse)` is the single rotation implementation.

### 4.2 Rotated layers (`src/lib/mlxcel-core/src/layers.rs`)

The linear's `forward` rotates the input forward, then calls `ffi::quantized_linear_forward` with a null bias pointer and the packed plane, deliberately skipping the global-scale, dense-bias, and prefill dense-GEMM paths. The embedding variant stores the `QuantizedEmbedding` plus `block` and optional `signs`. `check_input_width`, `is_quantized`, `weight`, `clone_shared`, and metadata helpers read the packed plane like `Quantized`; `set_lora_named` and `select_lora(Some(..))` reject the variant; `has_active_runtime_lora` is `false` because load already refused LoRA terms.

### 4.3 Loaders and detection

`Qwen35Model::load_impl` and the VLM loader `load_qwen3_5_vlm_with_variant` parse the top-level manifest before the text config so the forced tied output is reflected in the parsed config, stage the scope around exactly the construction, and fail if any manifest path goes unclaimed. The Qwen3.5 pipeline stage model and the tensor-parallel Qwen3.5 runtime reject Prism packs.

### 4.4 Exhaustive match updates

`mla/absorb.rs` returns an error for a rotated `kv_b_proj` (the absorption identity does not carry the rotation), `vision/encoders/qwen3_vl.rs` errors in the IREE host-dequant control, `vision/encoders/qwen2_5_vl.rs` takes no global scale and no bias (its matmul already used `dequantized_weight()`), and `decision/clef.rs` refuses a rotated `lm_head` rather than gathering rows in the rotated basis. The remaining model and vision files gain arms only to keep their matches exhaustive.

## 5. Validation

### 5.1 What was run

All of the following is reported in the PR body.

| Check | Result |
|-------|--------|
| `cargo check --lib --tests` (workspace and `mlxcel-core`) | pass |
| `cargo test --lib models::prism_hadamard` | 12 passed |
| `cargo test --lib models::qwen3_5` | 58 passed, 22 ignored (pre-existing ignores) |
| `cargo clippy --lib --tests -- -D warnings` | pass |
| `cargo fmt --check` | pass |
| Real checkpoint load `mlx-community/Ternary-Bonsai-2-2B-2bit` (1.1 GB, schema 2, 151 manifest records) | loads in 0.17 s at 0.50 GB resident |
| `mlxcel generate --temp 0 --show-reasoning` on the 2B pack | coherent reasoning at 243 tok/s |
| Same model with `--image`, Qwen3.5 VLM path | correctly describes the orange-red square |
| Greedy parity vs released `mlx-vlm` (mlx 0.32.5), raw prompt, 64 tokens | identical, trailing CLI newline aside |
| Inertness: teacher-forced logit trace (4 chunks x 256 positions) on `models/qwen3.5-4b-4bit` vs pre-change `main` | 0 of 1024 disagreements, 0.0000 logit delta, identical perplexity |
| Signs-ignored negative control | replacing all 151 sign vectors with ones makes the greedy prompt incoherent |
| `mlxcel-server` text and `image_url` via `/v1/chat/completions` | both returned correct content |

The unit tests cover the rotation round trip (identity on inverse and norm preservation), the rotated linear against a dense matmul built from the same packed plane, the `block == 0` path, the tied head (lookup and projection), each manifest and sign violation, schema-1/schema-2/schemaless detection, unclaimed paths through the scope, `dequantized_weight` equaling the inverse rotation, and rejection of a bias, a global scale, and runtime LoRA.

### 5.2 What remains unvalidated

- The 27B pack (`prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`); hardware was not available.
- A real schema-1 (text-only) pack; none is published, so schema 1 is covered by synthetic manifest tests and detection only.
- The `xla-diagnostics` and `xla-diagnostics-cpu` feature builds, which cannot build in this environment; the two new arms are verified by inspection only.
- The inertness trace used the local `models/qwen3.5-4b-4bit` checkpoint rather than the issue's named `mlx-community/Qwen3.5-2B-MLX-8bit`, which is not in the store.
- Chat-templated parity: mlxcel renders the pack template with thinking enabled while `mlx_vlm.prompt_utils.apply_chat_template` did not, so that comparison differs by prompt construction rather than arithmetic. The raw-prompt comparison is the controlled one.

## 6. Learning Points

### 6.1 Rotation-in-the-input-axis quantization

Ternary-style quantization can improve weight quality by rotating activations and weights into a basis that spreads outliers, then quantizing in that basis. The pack folds the rotation into the projection's input axis, so the stored weight is `W H diag(signs)` and inference must compute `(W H diag(signs)) x` by rotating `x` first, not by dequantizing and multiplying normally. The same transform appears twice in the codebase in opposite directions: forward on activations before a packed matmul, inverse on an embedding row because the table itself lives in the rotated basis.

### 6.2 Why the signs are load-bearing

The Walsh-Hadamard transform alone is not enough; the per-module sign vector randomizes each block so quantization error is spread rather than concentrated. The PR's negative control (replacing all 151 sign vectors with ones) turning a coherent completion incoherent is the concrete evidence. This is why ignoring a missing or malformed sign vector is a correctness bug, not a cosmetic one, and why the load rejects a `block > 0` module without a valid f32 `[-1, +1]` vector.

### 6.3 Staged, claimable construction state

A thread-local RAII scope lets a loader pass configuration into shared constructors without changing their signatures or the model file. The `finish()` vs `Drop` split is the important part: `finish()` asserts every staged record was claimed, while `Drop` silently discards the scope on an early return from a failed construction. That distinction keeps a failed load from poisoning the next one and turns "a manifest path that no layer claimed" into a named error.

## 7. Follow-up Actions

### Required

- [ ] Merge after review; the PR is currently a draft.
- [ ] Validate a real schema-1 text-only pack when one is published.
- [ ] Validate the 27B pack on hardware that can hold it.
- [ ] Build the `xla-diagnostics` feature in an environment that supports it and exercise the two new arms.

### Future Improvements

- Extend the parity check to a chat-templated call once prompt construction is aligned with upstream.
- If tensor or pipeline parallelism is needed for these packs, shard the sign vectors and a per-stage manifest so the parallel paths can honor the rotation instead of rejecting it.

## Appendix: Related References

- Issue #2378: add Prism Hadamard Qwen3.5 support.
- Upstream `mlx-lm` `prism_hadamard_qwen35.py` (ml-explore/mlx-lm#1941).
- Upstream `mlx-vlm/models/prism_hadamard_qwen35` (Blaizzy/mlx-vlm#2293).
- `src/lib/mlxcel-core/src/hadamard.rs`, `src/lib/mlxcel-core/src/layers.rs`, `src/models/qwen3_5.rs`, `src/models/detection.rs`, `src/models/prism_hadamard_tests.rs`.
