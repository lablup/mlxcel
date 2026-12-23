# Technical Report: PR #4240 - Gemma 4 E2B/E4B KV sharing and per-layer input embeddings on OpenXLA

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4234, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA emitter, config reader, weight list, IREE runtime, MLX Gemma 4 model), C (IREE shim), MLIR goldens
**Risk Level**: Medium (the shared attention core, the cache axis and the shim's bundle contract gain new branches; every existing golden is byte-identical, and the Gemma 3n graphs were frozen before their code moved)

## Executive Summary

The OpenXLA emitter refused the Gemma 4 E2B and E4B text decoders. Their last layers read an earlier layer's K/V instead of projecting their own, every layer gates a per-layer input embedding (PLE) into its output, and E2B doubles the MLP of the shared layers. This PR emits all three on the shared dense attention core, so `gemma-4-e2b-it-4bit` and `gemma-4-e4b-it-4bit` run on `MLXCEL_BACKEND=xla` in generate and serve.

The KV donor rule and the PLE op order already existed inside the Gemma 3n emitter. They were extracted into shared helpers rather than copied, after the Gemma 3n tiny goldens were frozen from the unmodified emitter, and those goldens are unchanged at the head. On GB10 with CUDA, both checkpoints produce the MLX backend's greedy text. No throughput was measured.

## 1. Problem Statement

### 1.1 Background

Gemma 4 E2B (35 layers) and E4B (42 layers) are the small Gemma 4 text decoders. #4236 added the per-layer attention table that Gemma 4 needs for its mixed sliding and full layers, but the reader in `gemma4_config.rs` still refused any config with `num_kv_shared_layers > 0` or `hidden_size_per_layer_input > 0`, and both released checkpoints have both.

### 1.2 Existing Issues

| Feature | E2B | E4B | Emitter state before |
|---|---|---|---|
| KV sharing (`num_kv_shared_layers`) | 20 of 35 layers | 18 of 42 layers | Refused |
| Per-layer input embeddings (`hidden_size_per_layer_input`, `vocab_size_per_layer_input`) | 256, 262144 rows | 256, 262144 rows | Refused |
| `use_double_wide_mlp` | true (shared layers use 2 x 6144) | false | No per-layer MLP width |

A KV-shared layer has no `k_proj`, `v_proj` or `k_norm`. It reads the cached K/V of the last unshared layer of its own attention kind (sliding or full). Gemma 3n uses the same rule and the same PLE head and gate, and the Gemma 3n emitter had its own copy of both, written in BF16 arithmetic.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|---|---|---|
| A second copy of the donor rule or PLE op order drifts from the first | High (silent wrong output on one family) | Medium |
| Moving the Gemma 3n code changes its BF16 rounding boundaries | High | Medium without frozen goldens |
| A shared layer reads a slab whose keys were rotated or masked differently | High | Low, but only a validator stops it |
| A malformed config sizes an absurd PLE table or overflows the MLP width | Medium (load-time crash or huge allocation) | Low |

## 2. Technical Review

### 2.1 Security

The config is untrusted input. The review found no CRITICAL or HIGH issue. Three checks were tightened during review, each with a unit test and no golden change:

| Finding | Severity | Status |
|---|---|---|
| `Gemma4Geometry::mlp_intermediate_size` doubled `intermediate_size` with a plain multiply, so a huge value overflowed | LOW | Fixed: `checked_mul`, a named per-layer error, and `src/models/gemma4.rs` now propagates it (it used to discard the value with `let _ =`) |
| `validate_layer_attn` accepted a donor that matched only in head shape | LOW | Fixed: the donor must also match in `AttnKind` and RoPE table, so a shared layer cannot read keys rotated with another table |
| `emit_prefill_embeddings_deepstack_diagnostics_with` did not refuse a PLE config | LOW | Fixed: it calls `reject_per_layer_input` like the other embeddings entries |

The reader also refuses by field name `num_kv_shared_layers >= num_hidden_layers`, a shared layer with no unshared layer of its kind, and `hidden_size_per_layer_input > 0` without `vocab_size_per_layer_input`. `validate_layer_extras` bounds `n_layers * width` at `MAX_PER_LAYER_INPUT_WIDTH = 1 << 20` (E4B uses 42 x 256 = 10752), requires the PLE vocab to fit an i32 because the graphs gather with i32 token ids, and requires `layer_mlp_widths` to have one non-zero entry per layer. An out-of-range token id reads row 0 of the PLE table instead of indexing past it.

### 2.2 Performance

Not measured. The epic measures once at the end. Two choices have a known but unmeasured cost:

- A decode with per-layer inputs compiles without `--iree-dispatch-creation-enable-aggressive-fusion` (section 3.4).
- `embed_tokens_per_layer` is an f32 table: 262144 x 35 x 256 x 4 bytes = about 9.4 GB for E2B, 262144 x 42 x 256 x 4 bytes = about 11.3 GB for E4B.

On the other side, a KV-shared layer computes only its query, and the cache allocates 15 slabs for E2B (35 layers) and 24 for E4B (42 layers) instead of one per layer.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none. A table without `kv_source` keeps one slab per layer, so every existing golden is byte-identical. No file under `assets/` changed other than the two new fixture directories.
- **Gemma 3n**: its four goldens (`prefill`, `prefill_embeddings_ple`, `decode`, `decode_ragged_logits_b4`) were committed first from the unmodified emitter and are unchanged at the head (`git diff 674f29e01 HEAD -- assets/gemma3n-tiny` is empty).
- **MLX backend**: `src/models/gemma4.rs` reads `gemma4_layout.rs`, which this PR changes. Greedy output of E2B and E4B on two prompts is byte-identical between the 2b2fd3f90 binary and this branch.
- **New dependencies**: none.

### 2.4 Code Quality

- The donor rule and the PLE op order each have one implementation that both families read (section 3.1 and 3.2).
- New fixture `assets/gemma4-e2b-tiny/` with prefill and decode goldens, registered in `REGISTERED` and `DENSE_FAMILY_FIXTURES`.
- Technical debt: the f32 PLE table and the 4-bit projections dequantized at load (unchanged from #4236).

## 3. Technical Decisions

### 3.1 Freeze the Gemma 3n goldens, then extract

**Context:** Gemma 3n already implemented the donor rule and the PLE head and gate inside its own emitter, in BF16 with its own projection and norm kernels. Gemma 4 needs the same logic in the dense core's precision.

| Option | Pros | Cons |
|---|---|---|
| Copy the Gemma 3n logic into the dense core | No risk to Gemma 3n | Two copies of a rule that must agree |
| Rewrite both on a new helper without a baseline | One copy | A rounding change in Gemma 3n would go unnoticed |
| **Chosen: freeze Gemma 3n goldens first, then extract** | One copy, and the move is proven byte-exact | A large golden commit (13,213 lines of MLIR) |

**Rationale:** commit `674f29e01` emits Gemma 3n's `tiny()` config from the unmodified emitter for token prefill, prepared-embeddings prefill, single decode and ragged decode, with a byte-for-byte test. The extraction in `64bbfca25` then had to keep all four identical, and it did.

### 3.2 Two shared helpers

- `mlxcel_model_spec::kv_sharing` holds the donor rule: `first_kv_shared_layer(n_layers, num_kv_shared_layers)` and `kv_donor(first_shared, same_kind)`, which returns the last layer below `first_shared` of the same kind. `Gemma4Geometry::kv_shared_source` (read by both the MLX model and the XLA table) and the Gemma 3n cache map both call it.
- `emitter/ple.rs` holds the op order of the input head (`input_head`) and the per-layer gate (`layer_gate`). The arithmetic carrier is the `PleOps` trait: `scalar`, `round`, `inv_sqrt2`, `linear`, `projection_norm`, `gelu_mul`, `gate_norm`. Gemma 3n passes its BF16 ops in (`Gemma3nPleOps` in `gemma3n_emit_ops.rs`, where `round` pins every activation to BF16). The dense core passes `DenseOps` (`model_ple.rs`), where `round` is the identity and the projections follow the layout.

**Trade-off:** the trait spreads one computation over two files, but the op order, which is what must agree with the reference, is written once.

### 3.3 KV-shared attention reads the donor's slab and writes nothing

A `LayerAttn` row with `kv_source` goes through `emitter/model_kv_share.rs` in prefill, single decode and ragged decode. The layer projects, norms and rotates only its query, reads the donor's slab (which already holds normed, rotated keys and normed values), applies its own mask, and writes nothing. A sliding shared layer therefore keeps its own window over the donor's slab.

The donor's index is lower. In a decode graph the donor writes the current token's K/V before the shared layer reads the slab in the same step, so the current token is visible to it. In prefill the donor's whole block is already in the cache tensor.

The cache axis counts only layers that own K/V. `Config::attn_layer_count` gives the slab count and `Config::attn_layer_index` maps a shared layer to its donor's slab: 15 slabs for E2B's 35 layers, 24 for E4B's 42. Since a shared layer declares no `k_proj`, `v_proj` or `k_norm`, the weight list omits them for it; an unshared layer missing them still fails by tensor name.

After the merge with #4239, the shared query path normalizes through `layer_qk_norm(li)`, so #4239's `weightless` and `rope_layers_only` rules apply to it as they do to an owning layer. The same merge keeps one slab per owning layer whatever row shape `table_flattens_cache` picks.

### 3.4 PLE decodes compile with the IREE defaults

**Context:** the tiny fixture compiled either way, but the real E2B decode failed on CUDA with `'func.func' op failed to distribute` (IREE 3.14.0) on the `[1536]` reduction. The scaled input embedding feeds both the first layer's RMSNorm and the PLE projection, and aggressive fusion pulls that multi-use producer into the RMSNorm reduction dispatch as a second, unreduced result, which the `VectorDistribute` pipeline cannot distribute.

**Decision:** `decode_compile_flags` skips `AGGRESSIVE_FUSION_FLAG` when `per_layer_input` is set, the same treatment the Gemma 3n decode got in #3363. `decode_flags_tests::gemma4_e2b_cuda_decode_compiles` compiles the checkpoint's own single-row and ragged decode with the production flags.

**Trade-off:** the decode loses whatever aggressive fusion would have gained. That cost is not measured.

### 3.5 Embeddings-entry kind 2 in the C shim

**Context:** `csrc/xla_iree.c` required an embeddings prefill module for every bundle without recurrent state. A PLE graph needs token ids to build its per-layer inputs, and an embeddings entry does not receive them, so the emitter refuses that entry for PLE configs.

**Decision:** `prefill_embeddings_kind` gains value 2 (0 ordinary, 1 Gemma 3n's `prefill_embeddings_ple.main`). A kind-2 bundle must not carry an embeddings module, and `xla_llama_prefill_embeddings` on a bundle without one fails by name. `RuntimeConfig::prefill_embeddings_kind` in `iree.rs` picks 2 for a dense config with `per_layer_input`.

### 3.6 Per-layer MLP width stored only when it differs

`Config::layer_mlp_widths` comes from `Gemma4LayerFacts::mlp_intermediate` and is stored only when some layer differs from `intermediate_size`. `Config::layer_inter(li)` falls back to the global `inter`, so uniform families are unchanged.

## 4. Implementation Details

```
[token ids] -> embed (scaled) ----------------------------+
      |                                                    |
      +-> ple::input_head (embed_tokens_per_layer,         |
      |    per_layer_model_projection, projection norm)    |
      |        -> ple [rows, layers, width]                |
      v                                                    v
 layer li: attention (own K/V, or model_kv_share reading donor slab)
           -> FFN residual -> + ple::layer_gate(ple[li]) -> * layer scalar
```

| File | Change |
|---|---|
| `mlxcel-model-spec/src/kv_sharing.rs` | Donor rule, shared by Gemma 4 and Gemma 3n |
| `mlxcel-model-spec/src/gemma4_layout.rs` | `kv_shared_source` reads the rule; checked `mlp_intermediate_size` |
| `mlxcel-xla/src/emitter/ple.rs` | PLE op order behind `PleOps` |
| `emitter/model_ple.rs` | Dense-core `PleOps`, PLE weight declarations |
| `emitter/model_kv_share.rs` | Query-only attention of a shared layer |
| `emitter/layer_attn.rs` | `kv_source`, donor validation, `validate_layer_extras`, `reject_per_layer_input`, `layer_inter` |
| `emitter/model.rs` | Slab mapping, shared-layer dispatch, PLE head in token prefill and both decodes, gate after the FFN residual and before the layer scalar |
| `emitter/gemma4_config.rs` | Refusal replaced by the config read |
| `emitter/gemma3n*.rs` | Read the shared rule and op order through `Gemma3nPleOps` |
| `weights.rs` | Shared layers omit `k_proj`, `v_proj`, `k_norm`; PLE tensors declared |
| `iree.rs`, `csrc/xla_iree.c` | Default fusion for PLE decodes; embeddings-entry kind 2 |
| `src/models/gemma4.rs` | Propagates the checked MLP width |

## 5. Verification

All on GB10 with `MLXCEL_XLA_DEVICE=cuda`, `--max-tokens 64 --temp 0`, as recorded in the PR body.

**Unit and golden tests** on the tree merged with main `4eba87223` (`--profile test-fast`): `mlxcel-xla` filtered to `emitter::gemma4`, `emitter::gemma3n`, `emitter::layer_attn`, `emitter::moe`, `emitter::llama4`, `validation` and `weights`: 175 passed, 12 ignored, including `emit_all_reproduces_registered_goldens`. `mlxcel-model-spec`: 107 + 3 passed. With the IREE environment, `decode_flags_tests` 8 passed, and `cargo clippy -p mlxcel-xla --release --features iree --lib --tests -- -D warnings` is clean.

**Real checkpoints:**

| Target | Result |
|---|---|
| `gemma-4-e2b-it-4bit`, generate | Coherent; same 64 tokens as the MLX backend; "Reply with the single word: yes" gives `yes` and stops |
| `gemma-4-e4b-it-4bit`, generate | Coherent; same text as the MLX backend; the France prompt gives `Paris` and stops |
| Both, `mlxcel-server` (two sequential, two concurrent requests) | `finish_reason: stop`; concurrent text equals the sequential text |
| Both, `scripts/xla/validate_arch.sh --device cuda --skip-structural` | Exit 0: token-exact against the f32 `local-task` continuation (40 tokens), serve reference-exact for 8 requests at `B_max = 4` |
| `gemma-3n-e4b-it-4bit` on XLA CUDA | Byte-identical before (2b2fd3f90) and after |
| MLX backend, E2B and E4B, two prompts | Byte-identical before and after |

There is no Hugging Face oracle venv on this host, so `validate_arch` used the script's XLA f32 CPU fallback as its oracle. That compares the CUDA graph with the same emitter's f32 graph, not with an independent implementation; the independent reference is the match with the MLX backend's text. The structural gate ran separately in the `validation` tests.

The real-checkpoint runs were first made on 2b2fd3f90. After the merges with main and the review fixes, E4B generate, Gemma 3n generate, `validate_arch.sh` for E2B and MLX greedy for both were rerun and gave the same text. The server runs were not repeated after the merges.

## 6. Changed Test Expectations

Both asserted the refusal this PR removes:

- `layouts_not_served_yet_are_refused_by_name`: the `num_kv_shared_layers` and `hidden_size_per_layer_input` cases are removed.
- `malformed_tables_are_refused_by_layer`: the closing `#4234` assertion is replaced by the refusal of a K=V table with `kv_source`.

## 7. Learning Points

- Freezing goldens from the unmodified code before a refactor turns "the move is behavior-preserving" into a byte comparison. Here it covered four graph kinds of Gemma 3n, including its BF16 rounding.
- A trait that carries only the arithmetic (`PleOps`) lets two families with different precision share one op order.
- A tiny fixture can compile under flags that the real shape cannot. The `[1536]` reduction fusion failure appeared only on the checkpoint, so its guard test reads the checkpoint's own config.
- A KV-shared layer depends on op order inside one decode step: the donor's write has to precede the shared layer's read, which the lower donor index guarantees in the emitted graph.

## 8. Change Summary

| Item | Value |
|---|---|
| Files changed | 40 |
| Lines added | +16,521 (about 14,650 of them MLIR goldens) |
| Lines deleted | -218 |

| Hash | Type | Message |
|---|---|---|
| `674f29e01` | test | freeze Gemma 3n tiny goldens before the PLE extraction |
| `64bbfca25` | refactor | share the Gemma 3n KV donor rule and PLE op order |
| `f5d221d02` | feat | Gemma 4 E2B/E4B KV sharing and per-layer input embeddings |
| `95f318e82` | docs | describe Gemma 4 E2B/E4B KV sharing and per-layer inputs |
| `8a021d889` | fix | load and compile the per-layer-input bundle on CUDA |
| `15ef2d4b7` | fix | tighten Gemma 4 KV-share and per-layer input checks |
| `e96258bdb` | merge | origin/main (#4238, #4239) |

## 9. Follow-up Actions and Caveats

- `embed_tokens_per_layer` is dequantized to f32 at load, about 9.4 GB (E2B) and 11.3 GB (E4B). A packed gather would remove most of that.
- The speed cost of compiling PLE decodes without aggressive fusion is unmeasured; the epic's end-of-run measurement should include E2B and E4B.
- `gemma4_e2b_cuda_decode_compiles` returns early without the checkpoint or a CUDA-capable `iree-compile`, so in CI it is skipped and passes without compiling anything. The fusion regression is guarded only on a host with the checkpoint.
- `validate_arch` ran against the XLA f32 fallback, not Hugging Face. A run with an HF oracle venv would add an independent check.
- Text only: the vision and audio towers, the prepared-embeddings prefill they need, and the `*-assistant-*` checkpoints stay on the MLX backend.
- The 4-bit projections are dequantized at load because the packed paths do not cover a stored table (unchanged from #4236).
