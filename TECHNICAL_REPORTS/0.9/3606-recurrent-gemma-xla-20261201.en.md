# Technical Report: PR #3606 - Add RecurrentGemma RG-LRU and sliding attention to the XLA backend

**Date**: 2026-12-01
**Status**: Open PR (closes #3356, a unit of epic #564). Pre-merge report, two commits on the branch, no merge commit yet
**Languages**: Rust, StableHLO
**Risk Level**: Medium (new architecture on the OpenXLA path, plus a threading refactor that touches every existing SSM family; no change to the MLX backends)

## Executive Summary

This PR makes RecurrentGemma (Griffin) load, generate, and serve on the OpenXLA/IREE backend. The config reader maps HF's `block_types` schedule onto the existing per-layer mixer contract, a new RG-LRU mixer reuses the #3348 diagonal scan with `N = 1`, attention layers use local sliding-window attention over a KV cache compacted to attention layers only, and every block ends in the shared gated GELU MLP sized at `intermediate_size // 2`.

The PR also generalizes the recurrent-state threading from "an `SsmConfig` with hard-coded slice shapes" to "whatever `Config::state_tensors()` declares", so RG-LRU and the Mamba families share one code path. The four committed goldens for the other hybrid fixtures are unchanged, and the new architecture joins the byte-exact structural gate with a synthetic tiny fixture.

## 1. Problem Statement

### 1.1 Background

Epic #564 extends the OpenXLA/IREE emitter (`src/lib/mlxcel-xla`) from attention-only and dense hybrid models to SSM, hybrid, and recurrent architectures. RecurrentGemma is the first family in that group whose recurrence is not a Mamba selective scan: it interleaves a gated linear recurrence (RG-LRU) with local sliding-window attention, and its state is a diagonal f32 recurrence plus a depthwise-conv tail.

Before this PR `Config::from_json_str` rejected `model_type = "recurrent_gemma"`, so the backend could not load the checkpoint at all. The MLX implementation in `src/models/recurrent_gemma.rs` was the reference for the semantics.

### 1.2 Existing Issues

- **No config reader**: `recurrent_gemma` was not dispatched from `from_json_str`, and no code mapped `block_types` to `Config::layer_mixers`.
- **No mixer**: the recurrent path matches on `SsmMixerW`, which had only Mamba2, Mamba1, and PLaMo 2 variants.
- **Threading assumed one family**: `RecurrentLayers` sliced state tensors with shapes taken from `SsmConfig` (`n_heads`, `head_dim`, `state_size`, `conv_dim`). A second recurrent family with a different state ABI could not reuse it without a second threading path.
- **No shape contract with the checkpoint**: the recurrent checkpoint validator only understood SSM dims, so a RecurrentGemma load would not fail early on a tensor-name or shape mismatch.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| The threading refactor changes emitted graphs for existing Mamba families | High | Low (goldens are byte-compared; all four existing recurrent fixtures still gate) |
| HF semantic details are wrong (embedding scale, position-0 reset, partial RoPE) | High (silent logit drift, not a crash) | Medium until the real-checkpoint gates are reproduced |
| The sliding window is applied to the compacted KV row index instead of the original layer index | High | Low (code evaluates `is_sliding_layer` on the original index, and the schedule is covered by tests) |
| Real-checkpoint numeric validation is claimed but not reproducible from the repository | Medium | Present (see Section 6) |

## 2. Change Summary

21 files, +4807 / -94. Roughly two thirds of the additions are committed StableHLO goldens.

| Area | Files | Change |
|------|-------|--------|
| Config reader and dispatch | `emitter/recurrent_gemma_config.rs` (new), `emitter/config.rs`, `emitter/recurrent_config.rs`, `emitter/mod.rs` | Parse `recurrent_gemma`, build `MixerKind::RgLru` / `Attention` schedule, derive `head_dim`, rotary width, sliding window, embedding normalizer |
| RG-LRU mixer | `emitter/ssm_rglru.rs` (new), `emitter/ssm.rs`, `emitter/model.rs`, `emitter/model_recurrent.rs` | New `SsmMixerW::RgLru`, prefill/decode mixers, generic state slicing driven by `state_tensors()` |
| Loader and checkpoint checks | `weights.rs`, `weight_names.rs`, `emitter/recurrent_checkpoint.rs`, `emitter/recurrent_gemma_checkpoint.rs` (new) | HF weight names, `push_rglru_layer_specs`, per-tensor shape cross-check |
| Fixtures and gates | `assets/recurrent_gemma/config.json` + 4 `.mlir` goldens (new), `validation.rs` | Synthetic tiny fixture, structural gate registration |
| Tests | `emitter/recurrent_gemma_tests.rs` (new) | 10 tests, 1 ignored (real checkpoint) |
| Docs and CI | `src/lib/mlxcel-xla/README.md`, `scripts/ci/check_env_var_docs.py` | Architecture note, env-var allowlist for the two test-only variables |

Commits:

| Hash | Type | Message |
|------|------|---------|
| `9dfcbc914` | feat | `feat(xla): add RecurrentGemma RG-LRU and sliding attention (#3356)` |
| `fff294324` | fix | `fix(ci): allowlist the RecurrentGemma XLA test env vars` |

## 3. Technical Decisions

### 3.1 Reuse the #3348 diagonal scan with `N = 1` instead of writing an RG-LRU kernel

**Context**: RG-LRU is `h_t = exp(log_a_t) * h_{t-1} + sqrt(1 - exp(2 log_a_t)) * (i_t * x_t)`, where `log_a_t = -8 * r_t * softplus(recurrent_param)`. The state is diagonal: one f32 value per `lru_width` channel.

**Alternatives Considered**:

| Option | Pros | Cons |
|--------|------|------|
| New unrolled scan for RecurrentGemma | Tailored to the equation | Duplicates scan code, new lowering risk, no shared tests |
| `stablehlo.while` loop | General | Not the established lowering contract; the structural gate bans `stablehlo.while` |
| **Chosen: `diag_scan_prefill` / `diag_scan_step` with `N = 1`** | Already lowers and is chunked; f32 preserved on the f16 path; same code that Mamba1 gates | Requires expressing the reset and padding through `log_a` predicates |

**Rationale**: The scan computes exactly `h' = exp(log_a) * h + bx`, so RG-LRU reduces to choosing `bx = i_t * conv(x_t) * sqrt(1 - exp(2 log_a))`. The prefill form chunks the prompt, which keeps operand sizes bounded the same way the SSM path does.

**Trade-offs**: HF's branch at position 0 and the padded rows are not control flow in the graph. Both are folded into the decay value, described in 5.2. That keeps one uniform expression but makes the correctness of the boundary rows depend on two constants (`log_a = -1e4` for the reset, `log_a = 0` for padding), which future readers must be told about.

### 3.2 Generalize recurrent threading through `Config::state_tensors()`

**Context**: `RecurrentLayers::split` and `split_rows` sliced `h_all` and `conv_all` with shapes read from `SsmConfig` and a `match ssm.kind` for Mamba1 versus Mamba2/PLaMo 2.

**Alternatives Considered**:

| Option | Pros | Cons |
|--------|------|------|
| Add an `if c.rglru.is_some()` branch beside the `ssm` match | Smallest diff | Three copies of slicing logic, and the next recurrent family repeats the problem |
| **Chosen: derive lead dims from `Config::state_tensors()`** | One threading path for every recurrent family; state ABI stays the single declaration | Touches code shared by already-shipped families, so their goldens become the regression test |

**Rationale**: `state_tensors()` already is the authoritative ABI: it declares name, dims, and element type for every recurrent state and is used for graph signatures and the runtime. Slicing by `spec.dims[1..]` keeps the weights and the threading derived from one declaration. The existing Mamba fixtures still pass the byte-exact gate.

**Trade-offs**: The refactor slightly widens the blast radius of a new-family PR. The `state_tensors()` call is now on the hot path of graph construction, computed instead of read from a field; this is a build-time cost only.

### 3.3 Encode HF's derived dims in the config reader, not the emitter

**Context**: RecurrentGemma's HF config and module disagree with the field names in several places.

**Decision**: The reader, not the emitter, applies each derivation:

- `head_dim = hidden_size / num_attention_heads`, overriding any stored value.
- `inter = intermediate_size / 2`, matching `RecurrentGemmaMlp`.
- `rotary_dim = int(head_dim * partial_rotary_factor)`, validated as positive, even, and at most `head_dim`.
- The embedding normalizer is `sqrt(hidden_size)` rounded to bf16 (`bf16_round`, round-half-to-even), because HF keeps the `normalizer` buffer in bfloat16 and converts at use.
- `embeddings_scale_by_sqrt_dim` is type-checked but never branched on: HF's forward always applies the scale even when the released checkpoint carries the flag.
- `tie_word_embeddings` defaults to `true`; the released checkpoint ships no `lm_head.weight`.

**Trade-offs**: These derivations pin the reader to transformers 5.x behavior. If HF starts honoring `embeddings_scale_by_sqrt_dim`, the reader silently keeps the old semantics. The choice is documented in the code comment so the next port has a starting point.

### 3.4 Sliding window on the original layer index, KV compacted to attention layers

**Context**: The hybrid contract sizes the KV cache as `[B, L_attn, S, nkv, d]`, one row per attention layer. RecurrentGemma marks every attention layer local, while recurrent layers have no KV at all.

**Decision**: `Config::is_sliding_layer(li)` for `rglru` configs returns true only when the layer's mixer has attention, evaluated on the original layer index. `attn_layer_index(li)` maps that layer to its compacted KV row. The tiny fixture checks both: layers 1 and 3 are attention and local, layers 0 and 2 are recurrent and carry no KV row.

**Trade-offs**: Any future RecurrentGemma variant with a mix of local and global attention layers needs a schedule-aware rule here. Today the checkpoint has one window for all attention layers, so the simple predicate is exact.

## 4. Implementation Details

### 4.1 Data flow

```
config.json
  └─ recurrent_gemma_from_json          (recurrent_gemma_config.rs)
       ├─ mixer_schedule(block_types)   -> Vec<MixerKind>  [RgLru, Attention, ...]
       ├─ RgLruConfig { lru_width, n_heads, conv_kernel, chunk_size }
       └─ Config { embed_scale, norm_one_plus, mlp_geglu, rope Plain,
                   rotary_dim, sliding_window, WeightScheme::RecurrentGemma }

emit_transformer_layer (model.rs)
  ├─ Attention layer  -> existing attention path, local mask from is_sliding_layer
  └─ RgLru layer      -> emit_recurrent_mixer (model_recurrent.rs)
                          └─ rglru_mixer_prefill / rglru_mixer_step (ssm_rglru.rs)
                               ├─ linear_x/linear_y + bias, gelu_pytorch_tanh
                               ├─ depthwise causal conv (ssm.rs helpers)
                               ├─ per-head sigmoid gates via one batched f32 dot_general
                               └─ diag_scan_prefill / diag_scan_step (N = 1)

state ABI (Config::state_tensors)
  rglru_h    [L_rec, lru_width, 1]           f32
  rglru_conv [L_rec, conv1d_width - 1, lru_width]  f32
```

### 4.2 Key code changes

**`emitter/recurrent_gemma_config.rs` (new, 452 lines)**: `mixer_schedule` accepts both `block_types` and the checkpoint's `_block_types`, rejecting names other than `recurrent` and `attention`. Every numeric field is validated: positive dims, `lru_width` divisible by heads, `num_key_value_heads` dividing heads, a finite positive `rms_norm_eps` and `logits_soft_cap`, a partial-rotary factor in `[0, 1]`, and a positive window. Quantization is refused for this family.

**`emitter/ssm_rglru.rs` (new, 278 lines)**: `rglru_mixer_prefill` concatenates the carried conv tail with `linear_x(x)`, runs the depthwise causal conv, applies the two gates, builds `log_a` and `bx`, overrides `log_a` on padding and row 0, and calls `diag_scan_prefill`. `rglru_mixer_step` does the same for one batched row with `diag_scan_step`. `gate_and_project` multiplies the scan output by the GELU branch before `linear_out`.

**`emitter/model_recurrent.rs`**: `lead_dims`, `slice_row`, and `slice_row_rows` replace the family-specific slicing. `take_rglru_mixer_weights` reads 13 tensors per recurrent layer in the exact order the loader declares them. `emit_recurrent_mixer` gains an `SsmMixerW::RgLru` arm in all three layouts (padded prefill, single decode row, ragged batch).

**`weights.rs` / `weight_names.rs`**: `WeightScheme::RecurrentGemma` names `temporal_pre_norm`, `channel_pre_norm`, `mlp_block.*`, and `temporal_block.*`. `push_rglru_layer_specs` appends the mixer tensors after the generic norms and MLP. The o_proj and MLP bias paths special-case `mlp_block`/`temporal_block` without changing the other families.

**`emitter/recurrent_gemma_checkpoint.rs` (new)**: walks every layer and checks every tensor shape the graph will read, including the attention block when the layer is attention and the RG-LRU block otherwise. The depthwise conv accepts both torch `[C, 1, K]` and MLX-converted `[C, K, 1]`.

**`validation.rs`**: registers `RECURRENT_GEMMA` with the tiny fixture and four graph flavors (sample decode, sample prefill, logits prefill, ragged logits at `b_max = 4`). The goldens total 3173 lines.

### 4.3 Weight-order contract

The emitter's argument order, `weight_names`, and `weight_specs_q` are asserted equal by `rglru_weight_args_are_lock_step_with_the_checkpoint_names` and `weight_spec_whole_projection_kinds_are_consistent`. This is the same lock-step convention the other hybrids use, and it is what makes a missing or reordered tensor a load-time failure instead of a silent misread.

## 5. Validation and Results

### 5.1 Committed gates

- 14 new test functions across `recurrent_gemma_config.rs` and `recurrent_gemma_tests.rs`, one of them `#[ignore]`d for the real checkpoint.
- Structural gate: the tiny fixture must emit the expected state tensors, compacted KV, weight-argument order, local window constant, and no `scatter`, `stablehlo.while`, or `stablehlo.custom_call`.
- The f32 pin is asserted at every precision setting: `rglru_h` and `rglru_conv` stay `f32` in the ragged graph for f32, f16, and bf16.
- Legacy goldens: no other architecture's `.mlir` file changed in this PR, and the existing fixtures still gate byte-for-byte.
- CI allowlist: `MLXCEL_FREEZE_RECURRENT_GEMMA` and `MLXCEL_RECURRENTGEMMA_MODEL` are test-only and added to `check_env_var_docs.py`, matching the Falcon-H1, PLaMo 2, Jamba, and Nemotron-H entries.

### 5.2 HF semantics folded into the scan

| Case | Value set in the graph | Effect |
|------|------------------------|--------|
| Position 0 | `log_a = -1e4` | `exp(log_a) = 0` (state reset), `sqrt(1 - exp(2 log_a)) = 1` (unit input) |
| Padded prefill row | `log_a = 0` | decay 1 (state untouched), multiplier 0 (zero input term) |
| Real row | `log_a = -8 * r * softplus(param)` | normal recurrence |

Both overrides are row predicates broadcast over the channel axis and applied with `select` before the scan, so the decay value drives both the state carry and the input multiplier.

### 5.3 PR-reported results, not reproducible from the repository

The PR body reports `cargo test -p mlxcel-xla --lib recurrent_gemma` and `emitter::` at 360 passed, and `scripts/xla/validate_arch.sh --model models/hf/recurrentgemma-2b --device hip --batch 4 --requests 8 --maxcap 24 --skip-structural` on gfx1151, with token-exact single-sequence output (40 tokens against the HF fp32 oracle) and reference-exact ragged serving (8 requests over 4 slots). Those runs produced no committed artifact, and the gated checkpoint is licence-gated, so a later reviewer cannot re-derive them from the diff.

## 6. Limits

- **No end-to-end CLI or server gate committed**: the standalone `*_cli_server_check.py` HTTP/SSE run and a separate synthetic-CLI oracle were not run. The PR argues the hip real-checkpoint gates cover the same engine more strongly, which is reasonable but is an argument rather than a check this repository can replay.
- **Structural pre-gate skipped on the validation host**: it was skipped on halo because it had passed locally. The committed goldens are the substitute.
- **No quantization**: a quantized `recurrent_gemma` config is refused at parse time, and `supports_packed_quant` excludes `rglru`, so a 4-bit checkpoint does not load. This is a deliberate v1 scope cut, not a silent fallback.
- **HF version coupling**: the embedding-scale behavior and the `head_dim` override follow transformers 5.x. A checkpoint generated by another exporter with different derived fields will be accepted if the tensor shapes happen to match but would train against different semantics.
- **No performance measurement**: the PR does not report prefill or decode throughput for the XLA path, so the cost of the f32 pin and the per-head gate contraction is unknown.
- **Prompt cache**: the recurrence cannot be rebuilt from a token-prefix hash, so this family must not attach the prompt cache or APC. The guard lands in #3341; this PR only inherits `has_recurrent_state`.

## 7. Learning Points

### 7.1 RG-LRU as a diagonal linear recurrence

**Concept**: RG-LRU keeps one scalar state per channel and updates it with a data-dependent decay and a normalized input. The decay is bounded because `log_a` is negative, and the `sqrt(1 - exp(2 log_a))` factor keeps the state variance from exploding when the decay is close to one.

**Application in this PR**: the recurrence is expressed as `log_a` and `bx` and handed to the same chunked scan as Mamba1. That makes the boundary conditions (reset, padding) part of the input instead of part of the loop.

### 7.2 Boundary conditions as data, not control flow

**Concept**: On an accelerator graph, per-position branches are expensive and often unliftable. Setting a decay constant is cheaper than an `if` inside a scan.

**Application in this PR**: `log_a = -1e4` underflows `exp(log_a)` and `exp(2 log_a)` to zero in f32, which gives both the unit multiplier and the zero decay HF's position-0 branch provides. `log_a = 0` gives unit decay and a zero multiplier, which leaves the state untouched on padded rows. One `select` per predicate handles both.

**Example**:

```rust
let neutral = splat(b, 0.0, &[t, d]);
log_a = b.select(&pad, &neutral, &log_a);
let reset = splat(b, RESET_LOG_A, &[t, d]);
log_a = b.select(&first, &reset, &log_a);
```

### 7.3 One state declaration, many consumers

**Concept**: A state ABI declared once and consumed by the loader, the graph signature, the threading code, and the runtime keeps those four in agreement.

**Application in this PR**: `Config::state_tensors()` is the declaration; `lead_dims` and the two slice helpers turn it into per-layer views. Adding a family becomes a new `state_tensors()` arm plus a mixer, not a new threading path.

## 8. Related Work

| Item | Relationship |
|------|--------------|
| #564 | Epic: SSM, hybrid, and recurrent architectures on the OpenXLA backend |
| #3356 | The issue this PR closes; carries the equations, state ABI, and acceptance criteria |
| #3348 | Diagonal scan (`diag_scan_prefill` / `diag_scan_step`) reused here with `N = 1` |
| #3344 | Hybrid contract (`layer_mixers`, `layer_has_ffn`, compacted KV, threaded state) |
| #3340 | f32 precision pin for recurrent state |
| #3341 | Prompt-cache guard for recurrent configs |
| #3357, #3358 | Units this PR unblocks |
| #3338, #3347, #3349 | Mamba2, PLaMo 2, and Jamba ports that established the recurrent threading |

## Appendix: Terms

| Term | Meaning |
|------|---------|
| RG-LRU | Recurrent Gated Linear Recurrent Unit, RecurrentGemma's token mixer |
| Griffin | The model family paper behind RecurrentGemma |
| `block_types` | HF's per-layer cycle of `recurrent` and `attention` blocks |
| compacted KV | KV cache with one row per attention layer, not per model layer |
| diagonal scan | Prefix scan over a diagonal recurrence, `N = 1` here |
| `TemporalBlock` | HF module holding either the RG-LRU mixer or the local attention block |
