# Technical Report: PR #4236 - Per-layer attention table and Gemma 4 dense decoders on OpenXLA

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4199 stage 1, part of epic #4202; stages 2 and 3 split to #4233 and #4234)
**Languages**: Rust (shared spec crate, OpenXLA emitter, config reader and weight list, mlxcel-core re-exports, MLX Gemma 4 model), MLIR goldens
**Risk Level**: Medium (the shared attention core now reads every layer's shape through one row; uniform families keep byte-identical goldens, and Gemma 4 becomes servable on OpenXLA with 4-bit weights dequantized at load)

## Executive Summary

The shared OpenXLA attention core assumed one head size, one KV-head count and one RoPE table for every layer, so Gemma 4 (256-wide sliding heads and 512-wide full heads with their own KV-head count) was refused. This PR adds a per-layer attention row, `LayerAttn` in `src/lib/mlxcel-xla/src/emitter/layer_attn.rs`, that the core reads for every layer, and puts the dense Gemma 4 decoders (31B `gemma4`, 12B `gemma4_unified`) on `MLXCEL_BACKEND=xla` for generate and serve. A uniform family stores no table and gets its row from the global config fields, so every existing golden is byte-identical.

The Gemma 4 layer rules moved into `mlxcel_model_spec::gemma4_layout`, which the MLX Gemma 4 model now reads too, so both backends resolve the same layer table from one `config.json`. On GB10, gemma-4-12b-it-4bit produces the same 53 token ids as the MLX backend; gemma-4-31b-it-4bit matches for the first 38 ids and then differs on token 39. The 26B MoE layout (#4233) and the E2B/E4B KV-sharing layouts (#4234) are refused at load with an error naming their issue.

## 1. Problem Statement

### 1.1 Background

Epic #4202 widens OpenXLA family coverage to what the MLX backend serves. Gemma 4 marks each layer `sliding_attention` or `full_attention` in `layer_types`, and the two kinds differ in more than the window:

| Field | Sliding layers | Full layers |
|---|---|---|
| Head size | `head_dim` (256 on 12B and 31B) | `global_head_dim` (512) |
| KV heads | `num_key_value_heads` | `num_global_key_value_heads` |
| Value | `v_proj` | the key projection when `attention_k_eq_v` (no `v_proj` tensor) |
| RoPE | plain, at the sliding `rope_theta` | proportional partial RoPE at the full `rope_theta` |

The block also normalizes each value head with a weightless RMSNorm, multiplies each layer output by a learned `[1]` scalar, uses a unit attention scale (query and key are RMS-normalized per head), and soft-caps the final logits.

### 1.2 Existing Issues

- **One shape for all layers**: `Config` carried a single `head_dim`, `n_kv` and `rotary_width()`, and the projection, RoPE, cache update, score and context code in `emitter/model.rs` read them directly.
- **No proportional RoPE**: `rope_type: "proportional"` was refused by `rope_config.rs`.
- **Layer rules in one backend only**: the MLX model (`src/models/gemma4.rs`) computed head size, KV heads, K=V, window, KV-share source and MLP width inline, so an OpenXLA reader would have been a second copy.
- **Serve died on the 12B checkpoint**: the serve worker asked every checkpoint for a Gemma 3n audio tower, and the 12B config's `gemma4_unified_audio` tower made the probe fail.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Uniform families change graphs when the core starts reading rows | High | Low (every existing golden byte-identical, `registered_fixtures_are_byte_exact` and `emit_all_reproduces_registered_goldens` pass) |
| OpenXLA and MLX disagree on a Gemma 4 layer's shape | High | Low (one spec module read by both; review diffed the MLX resolution against main) |
| A descriptor field is set that no graph implements (KV sharing) | High | Low after review (refused at parse) |
| Malformed config wraps the cache width | Medium | Low after review (head size capped, products overflow-checked) |

## 2. Technical Review

### 2.1 Security

The config is untrusted input. Two review rounds (implementation, then security and performance at head `3bf8be403`) found no CRITICAL or HIGH issue; the worst a malicious config reaches is a panic or abort while loading, since every shape becomes a static MLIR type that the runtime sizes buffers from. Three MEDIUM findings were fixed on the branch:

| Finding | Severity | Status |
|---|---|---|
| `kv_source` validated but never read by a graph, so a row naming a donor would still project its own K/V | MEDIUM | Fixed (`3bf8be403`): `validate_layer_attn` refuses any row with a source, citing #4234 |
| `n_kv * head_dim` unchecked; with `global_head_dim = 2^62` the full-layer width wrapped to 0 in release builds and `cache_dim()` silently became the sliding width | MEDIUM | Fixed (`42b71e0fc`): head size capped at `MAX_LAYER_HEAD_DIM = 16384`, and `n_q * head_dim` and `n_kv * head_dim` use `checked_mul`; the error names the layer |
| `proportional` accepted for every family; a Llama config with a partial factor would apply the factor twice instead of being refused | MEDIUM | Fixed (`42b71e0fc`): accepted only when `model_type` is `gemma4_text` or `gemma4_unified_text` |

The remaining LOW items are listed in section 8.

### 2.2 Performance

No throughput was measured. Two costs are known and accepted for stage 1:

- **Packed quant is off for Gemma 4.** `Config` excludes a stored table from the fused q/k/v packed dispatch because K=V layers have no value projection, so `MLXCEL_XLA_QUANT=packed` and `native` fall back to dequantizing the 4-bit weights at load. Resident weight memory is therefore the dequantized size, not the packed size.
- **Cache rows are padded to the widest layer.** 31B: sliding rows are 16 x 256 = 4096 wide and the 10 full layers of 60 use 4 x 512 = 2048 of them. 12B: rows are 2048 wide and its 12 full layers of 48 use 512. That leaves about 8% of the 31B cache and about 19% of the 12B cache unused.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none. `mlxcel_core::gemma4_per_layer` keeps its path through a re-export (`pub use mlxcel_model_spec::{gemma4_layout, gemma4_per_layer}`); the module itself moved to the spec crate.
- **MLX behavior**: unchanged for valid configs. `src/models/gemma4.rs` now calls `Gemma4Geometry` for head size, KV heads, K=V, window, KV-share source, donor flag and MLP width, and `rope_proportional.rs` takes its pair count from `gemma4_layout::proportional_rope_pairs`. One edge differs on malformed configs (section 8).
- **Stop tokens**: no row added. The instruct checkpoints declare `eos_token_id: [1, 106, 50]`, and 106 is `<turn|>`.
- **Documentation**: the mlxcel-xla README gains a "Per-layer attention table and Gemma 4" section, and `docs/supported-models.md` lists Gemma 4 dense on OpenXLA.
- **New dependencies**: none.

### 2.4 Code Quality

- `layer_attn.rs` (267 lines) holds the row, the uniform-row synthesis, the cache-row arithmetic, per-table RoPE width and head size, and `validate_layer_attn`, which `Config::from_json_str` calls on every parse.
- `gemma4_config.rs` (140 lines) only maps `Gemma4LayerFacts` to `LayerAttn` and sets the block extras; it holds no layer rule of its own.
- `last_axis_rms` was extracted from the shared q/k norm and reused for the weightless value norm.
- Tests: 7 in `emitter::layer_attn::tests`, 7 in `emitter::gemma4_config::tests`, 6 in the spec crate's `gemma4_layout_tests`, decode and prefill goldens through `dense_fixture!(GEMMA4, "gemma4", true)`, `gemma4_wrappers_have_no_gemma3n_audio_tower`, and `rope_tests::proportional_rope_is_gemma4_only`. Each fails on main; no existing expectation changed.

## 3. Technical Decisions

### 3.1 A general per-layer row, synthesized for uniform families

**Context:** Gemma 4 is the first family whose layers differ in head size and KV-head count, but gpt-oss's alternating schedule and the later E2B/E4B sharing need the same kind of description.

| Option | Pros | Cons |
|--------|------|------|
| Gemma 4 branches inside `model.rs` | Small diff | Every later heterogeneous family adds branches to the shared core |
| Every family stores a table | One code path | Every golden changes; large review surface for no behavior change |
| **Chosen: `Config::layer_attn(li)` returns the stored row, or builds one from the globals** | Core reads one shape source; uniform graphs stay byte-identical | Two ways to produce a row, so they must agree (the uniform-row tests pin this) |

**Rationale:** the byte-identical goldens are the proof that the refactor of the core did not move any existing family, which a stored table everywhere could not offer.

### 3.2 One padded KV cache, the MLA contract

**Context:** layers now have different `n_kv * head_dim` widths.

| Option | Pros | Cons |
|--------|------|------|
| One cache tensor per distinct layer shape | No padding | Changes the runtime's cache contract (allocation, paging, serve batching) |
| **Chosen: one `[layers, cap, 1, max(n_kv * head_dim)]` tensor; each layer uses its own prefix** | Runtime unchanged; MLA already uses `cache_heads = 1` with a packed row | Padding (section 2.2) |

`Config::cache_heads()` returns 1 and `cache_dim()` returns the widest width whenever a table is stored, and `kv_row_dims(li)` gives each layer its `(1, n_kv * head_dim)` slice.

### 3.3 Layer facts in the spec crate

**Context:** OpenXLA needs exactly the rules the MLX model already applied.

**Chosen:** move them into `mlxcel_model_spec::gemma4_layout` (`Gemma4Geometry`, `Gemma4LayerFacts`, `Gemma4TextGeometry`, `proportional_rope_pairs`, `default_rope_dims`) and have both backends call it, following the `falcon_h1_layout` precedent. A second copy in the emitter would drift the first time a config field is added.

### 3.4 Proportional RoPE as a whole-head table with zero-frequency tail

Gemma 4 full layers normalize the frequency exponent by the whole head (`theta^-(2i / head_dim)`) and rotate only the leading `floor(partial_rotary_factor * head_dim / 2)` pairs. `RopeScaling::Proportional` builds a table spanning the whole head and gives the remaining pairs frequency 0, so `cos = 1`, `sin = 0` and those dims pass through. Rotating a partial width with exponents normalized by that partial width would give different frequencies. The scheme is gated to the Gemma 4 text decoders because on other families `rotary_width()` may already include the partial factor.

### 3.5 Split by the issue's size rule

Stage 1 alone is about 2000 lines without goldens, so the 26B-A4B MoE block went to #4233 and E2B/E4B KV sharing with per-layer input embeddings (and the Gemma 3n extraction) to #4234. Both stay refused by name at load: `enable_moe_block = true` cites #4233, and `num_kv_shared_layers > 0` or `hidden_size_per_layer_input > 0` cites #4234. The `kv_source` field stays in `LayerAttn` so #4234 fills it rather than reshaping the row, but the validator refuses it until a graph reads it.

## 4. Implementation Details

```
config.json (gemma4 / gemma4_unified wrapper)
  -> text_config (gemma4_text / gemma4_unified_text)
  -> dense family row "Gemma 4" (emitter/dense_family.rs, facts spec::GEMMA4)
       -> reader gemma4_config::gemma4
            -> mlxcel_model_spec::gemma4_layout::Gemma4TextGeometry  <- also read by src/models/gemma4.rs
            -> Vec<LayerAttn> + value_norm, layer_scalar, embed scale, GeGLU, softcap, unit scale
  -> Config::validate_layer_attn
  -> emitter/model.rs reads c.layer_attn(li) for projection, RoPE, cache slice, scores, context
```

- **Projection**: a K=V row takes no `wv`; `project_qk_shared_value` reshapes the key projection and clones it as the value. `weights.rs` skips `v_proj` for those layers and appends `layer_scalar` after the biases.
- **RoPE**: `rope_table_width(id)` and `rope_table_head_dim(id)` give each of the two tables (`Global`, `Local`) its own width; the validator requires all layers on one table to share head size and rotary width.
- **Value norm and layer scalar**: `last_axis_rms` on the value before caching; the layer output (residual included) is multiplied by the broadcast scalar.
- **Graph kinds**: single decode, ragged decode and prefill carry the table. The superseded uniform batched decode graph refuses a stored table; serve decodes through the ragged graph.
- **Serve fix**: `Gemma3nXlaAudioConfig::from_json_str` returns `None` for a `gemma4` or `gemma4_unified` root, so the 12B wrapper's own audio tower no longer reaches the Gemma 3n probe.
- **Golden**: `assets/gemma4/config.json` is a 4-layer toy (sliding, full, sliding, full) with K=V, proportional RoPE at factor 0.25 on full layers, and decode/prefill MLIR goldens.

## 5. Verification

GB10, `MLXCEL_XLA_DEVICE=cuda`, `--max-tokens 64 --temp 0`, as reported in the PR body:

| Checkpoint | Result |
|---|---|
| gemma-4-12b-it-4bit | Coherent; stops at end of turn after 53 tokens; 53 of 53 token ids equal the MLX backend. Serve answers two chat requests with `finish_reason: stop` and the same text. Same 53 ids again after merging main (#4231, #4232). |
| gemma-4-31b-it-4bit | Coherent; stops after 39 tokens. The first 38 ids equal MLX. Token 39 is "." on XLA and "," on MLX, after which MLX continues for 10 more tokens. Serve answers two chat requests with `finish_reason: stop`. |
| gemma-4-31b-it-nvfp4 | Refused in 1.5 s (1.2 s after the main merge) by the quantization gate: `quant_method "modelopt" is not supported on the OpenXLA backend`. |

The 31B divergence was not investigated. Both outputs end a sentence at that point, which suggests a near tie between "." and ","; no logit comparison was made, so this is unconfirmed.

`scripts/xla/validate_arch.sh` passed both execution gates on 12B and 31B, but it is weaker evidence than it looks on this host: no HF oracle venv exists, so the oracle was the script's own XLA f32 CPU fallback (and for 31B the `cuda` device, since an f32 CPU copy needs about 124 GB, making gate 1 a repeat-run check). The gate prompt was also tokenized without the BOS token this tokenizer file omits, so its continuation is not meaningful text, only a cross-device and batched-versus-single equality check. The independent reference for correctness is the MLX token id comparison above.

Unit and lint runs reported: `cargo test -p mlxcel-xla --lib` over `emitter::`, `validation::`, `weights::` and `gemma4` (521), `cargo test -p mlxcel-model-spec` (92), root-crate `gemma4` on CUDA (323), mlxcel-core `rope_proportional` / `gemma4` (42); clippy `-D warnings` on the four crates (mlxcel-xla also with `--release --features iree`); `cargo fmt --check` clean.

## 6. Learning Points

- **Synthesize the default row instead of branching on "has table".** Making the uniform case a generated row of the same type lets the core lose its global-field reads, and byte-identical goldens confirm the refactor without a separate equivalence test.
- **A descriptor must not advertise what no graph does.** `kv_source` passed validation while nothing read it; refusing it at parse turns a silent wrong-numerics risk into a named error.
- **Bound products from untrusted configs, not only the factors.** Release and test-fast profiles wrap integer overflow silently; `checked_mul` plus a cap keeps a crafted head size from shrinking the cache width.
- **A token match is the stronger oracle when the script's oracle falls back to itself.** Without an HF venv and with no BOS, `validate_arch.sh` measured self-consistency; the MLX comparison measured correctness.

## 7. Change Summary

| Area | Files | Change |
|---|---|---|
| Per-layer table | `mlxcel-xla/src/emitter/layer_attn.rs`, `layer_attn_tests.rs` | `LayerAttn`, `AttnKind`, `RopeTableId`, uniform synthesis, cache-row arithmetic, `validate_layer_attn` |
| Shared core | `emitter/model.rs`, `rope.rs`, `config.rs` | Reads rows for projection, RoPE, cache, scores, context; `RopeScaling::Proportional`; `layer_attn_table`, `value_norm`, `layer_scalar` fields; packed path excluded for a table |
| Gemma 4 reader | `emitter/gemma4_config.rs`, `gemma4_config_tests.rs`, `dense_family.rs`, `rope_config.rs` | Dense family row, wrapper detection, refusals citing #4233 and #4234, proportional gated to Gemma 4 |
| Spec crate | `mlxcel-model-spec/src/gemma4_layout.rs` (+tests), `gemma4_per_layer.rs` (moved), `dense_family.rs`, `lib.rs` | Layer facts and `per_layer_config` rule shared by both backends; `GEMMA4` facts |
| MLX | `src/models/gemma4.rs`, `mlxcel-core/src/lib.rs`, `rope_proportional.rs` | Reads `Gemma4Geometry`; re-exports the spec modules; shared pair count |
| Weights and serve | `mlxcel-xla/src/weights.rs`, `gemma3n_audio_config.rs`, `validation.rs` | No `v_proj` on K=V layers, `layer_scalar`; Gemma 4 wrappers report no Gemma 3n tower; golden fixture |
| Goldens and docs | `assets/gemma4/*`, `mlxcel-xla/README.md`, `docs/supported-models.md` | Toy config and decode/prefill MLIR; README section |

32 files, +3440 / -173 (most of the additions are the two MLIR goldens and tests).

## 8. Follow-up Actions

- **#4233**: Gemma 4 26B-A4B MoE block (dense MLP and routed GeGLU expert bank per layer).
- **#4234**: E2B/E4B KV sharing and per-layer input embeddings, with the Gemma 3n extraction; it should wire `kv_source` and drop its refusal.
- **Packed quant for a stored table** (MEDIUM, no issue yet): K=V layers on the packed projection path, so 4-bit Gemma 4 stays packed. Worth filing before the epic's performance pass.
- **31B token 39**: compare XLA and MLX logits at that step to confirm or rule out a near tie.
- LOW items left open by review:
  - Under Gemma 4, a flat `text_config.rope_theta` / `rope_scaling` wins over `rope_parameters.full_attention` on XLA (the #4195 lift rule), while MLX reads only `rope_parameters`; a config carrying both and disagreeing decodes differently. Released checkpoints carry only `rope_parameters`.
  - `num_attention_heads = 0` passes `validate_layer_attn` (0 is a multiple of any KV-head count); weight shapes still fail the load, as for uniform families.
  - A sliding-layer `partial_rotary_factor` of 0 gives a rotary width of 0 and is accepted.
  - `Gemma4Geometry::first_kv_shared_layer_idx` counts from `layer_types.len()` where MLX used `num_hidden_layers`. Valid configs agree (the XLA reader checks it), but MLX `TextConfig` does not enforce it; an out-of-range layer is now an error rather than an index panic.
  - `AttnLayout::sink_logits` still reads the global `n_kv` / `group()`; harmless for Gemma 4 (no sinks), but a table family with sinks needs the per-layer row.
  - Cache rows padded to the widest layer (section 2.2).
