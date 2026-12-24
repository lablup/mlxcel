# Technical Report: PR #4238 - Gemma 4 26B-A4B parallel dense and routed MoE block on OpenXLA

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4233, part of epic #4202)
**Languages**: Rust (OpenXLA emitter, MoE routing and dispatch, config reader and weight list, shared spec crate, MLX Gemma 4 model), MLIR goldens
**Risk Level**: Medium (the shared MoE block gains an optional router input, a new router and a new expert activation; every other family passes `None` and keeps byte-identical goldens, and Gemma 4 26B-A4B becomes servable on OpenXLA with its 4-bit bank packed on device)

## Executive Summary

Before this PR the OpenXLA Gemma 4 reader refused `enable_moe_block = true` and sent the 26B-A4B checkpoints to the MLX backend (the refusal #4236 left in place). The 26B-A4B layer runs its dense GeGLU MLP and a routed GeGLU expert bank side by side, routes on the raw post-attention residual rather than on the experts' input, and uses a router (top-k on raw logits, softmax over the picks, per-expert scale) that no existing family had. This PR builds that block from the shared MoE components instead of a Gemma-only path: a new `MoeScoring::TopKSoftmax`, an optional `router_in` on `moe_block`, `ExpertAct::GeGlu` in the shared `expert_activation`, and `MoeConfig::parallel_dense` with `emit_parallel_moe_ffn` in the decoder layer.

On GB10 (IREE CUDA, `--temp 0`), gemma-4-26b-a4b-it-4bit and gemma-4-26b-a4b-it-qat-4bit generate and serve coherent text, and the f16 default and `MLXCEL_XLA_PRECISION=f32` give identical text. XLA and MLX part at about token 9 on one prompt and about token 40 on another; that gap was not investigated. MLX output on this branch is byte-identical to main.

## 1. Problem Statement

### 1.1 Background

Epic #4202 widens OpenXLA family coverage to what the MLX backend serves. #4236 added the per-layer attention table and the dense Gemma 4 decoders (31B, 12B) and split the 26B-A4B MoE block out to #4233. The released 26B-A4B text config is a 30-layer, 2816-wide decoder with `intermediate_size = 2112`, `num_experts = 128`, `top_k_experts = 8` and `moe_intermediate_size = 704`, and every layer is a MoE layer. Its FFN, over the post-attention residual `x`, is:

```
h1  = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(x)))
h2  = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x)))   routed on x
ffn = post_feedforward_layernorm(h1 + h2)

router(x):
  s   = proj(rms_norm(x) * scale * hidden^-0.5)
  idx = top_k(s, top_k_experts)
  w   = softmax(s[idx]) * per_expert_scale[idx]
```

### 1.2 Existing Issues

- **Refused at load**: `gemma4_config::gemma4` returned an error for `enable_moe_block = true` that named #4233 and the MLX backend.
- **No matching router**: the existing `MoeScoring` variants softmax (or sigmoid) over all experts first and then pick. Gemma 4 picks on the raw logits and softmaxes only the k picks, then multiplies by a learned `[E]` scale.
- **Router input fixed to the experts' input**: `moe_block` always projected the normed `hn` it dispatched to the experts. Gemma 4 routes on `x` through its own weightless RMS norm and `[H]` scale, while the experts read `pre_feedforward_layernorm_2(x)`.
- **No GeGLU experts**: `ExpertAct` had SwiGLU, relu2 and gpt-oss's clamped SwiGLU only.
- **A MoE layer replaced the dense MLP**: `take_layer_weights` and `weight_specs_q` dropped `down` / `gate` / `up` on every MoE layer, and `emit_ffn_body` had no branch that ran both.
- **MoE tensors assumed a prefix**: weight names were built as `{p}{weight_prefix}.{...}`, but Gemma 4's `router.proj` and `experts.switch_glu.*` sit directly under the layer.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Other MoE families' graphs move when `moe_block` gains a router input | High | Low (every other caller passes `None`, which takes the old `linear_seq(hn, router)` branch; `emit_all_reproduces_registered_goldens` passes with no golden re-frozen) |
| Emitted argument order drifts from the weight list | High | Low (review paired every `params[...]` of the tiny decode graph with `weight_specs_q`: 47 of 47 for the f32 bank, 59 of 59 for the packed bank) |
| OpenXLA and MLX read different Gemma 4 MoE fields or tensor names | High | Low (both read `mlxcel_model_spec::gemma4_moe`) |
| The f32 expert bank does not fit | High | Avoided (the affine bank stays packed; the f32 bank of the 4-bit checkpoint would be about 91 GB: 30 x 128 x 3 x 704 x 2816 x 4 bytes) |
| A routed-expert flip amplifies a small numeric difference | Medium | Unknown (section 5: XLA and MLX part mid-sequence, not investigated) |

## 2. Technical Review

### 2.1 Security

`config.json` and the safetensors were treated as untrusted. The implementation review and the security and performance pass found no CRITICAL or HIGH issue, so no code changed in response. The open items are in section 8. The two MEDIUM findings both predate this PR's surface or are shared by every MoE family:

| Finding | Severity | Status |
|---|---|---|
| MLX `validate_text_config` checks only that the three MoE fields are present, not their ranges; `top_k_experts` of 0 or above `num_experts`, or `moe_intermediate_size` of 0, still reaches `Router` (`gemma4.rs` casts `top_k_experts as i32`). Same behavior as before the PR; the XLA reader range-checks with `check_counts` | MEDIUM | Open |
| `check_counts` has no upper bound; `topk_onehots` unrolls `top_k` argmax rounds into the graph, so a huge `top_k_experts` and `num_experts` hangs or exhausts memory in the emitter before any weight is read. Shared by every MoE family | MEDIUM | Open |

The XLA reader refuses malformed fields by name: a missing `top_k_experts`, `top_k_experts` of 0 or 129 (above 128 experts) and `moe_intermediate_size` of 0 are each rejected (`malformed_moe_fields_are_refused_by_name`).

### 2.2 Performance

No throughput was measured; the PR does no performance work. Known costs:

- The packed bank's prefill computes every expert chunk rather than only the routed ones.
- The dense MLP and the routed bank both run on every layer, which is the model's design, not an emitter cost.

The packed affine bank stays on device (`Config::packed_expert_bank`), so resident weight memory is the 4-bit size. `router.proj` is a `WeightSpec::Whole` and goes through the shared per-tensor dequant plan, which is how the QAT export's 8-bit `router.proj` and `mlp.*` overrides load.

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none for valid configs. A Gemma 4 config with `enable_moe_block = true` but missing expert fields (the 31B config with the flag flipped) is still refused, now because `num_experts` is missing.
- **MLX behavior**: unchanged. `src/models/gemma4.rs` now takes its router, expert and norm names from `gemma4_moe` and calls `Gemma4Moe::from_fields` in `validate_text_config`. Greedy output on both 64-token prompts is byte-identical between a main-built binary and this branch.
- **Other OpenXLA families**: every `MoeConfig` literal gains `parallel_dense: false`; every `moe_block` caller outside the Gemma 4 path passes `router_in = None`; goldens unchanged.
- **Documentation**: the mlxcel-xla README Gemma 4 section describes the block, and `docs/supported-models.md` lists 26B-A4B (and the QAT export) on OpenXLA.
- **New dependencies**: none.

### 2.4 Code Quality

- No Gemma-only expert path: routing, dispatch and activation are the shared functions, each with one new arm.
- `emit_mlp_body` was split into `emit_mlp_core` (the MLP's `down` output) and the wrapper that applies `post_feedforward_layernorm`, so the parallel branch reuses the MLP without that norm.
- `MoeTensorNames` literals spread `..MoeTensorNames::SWITCH_MLP`, so the next field added to the struct does not touch every family reader.
- Tests added: three in `gemma4_config_tests.rs` (26B-A4B config read, weight list names, malformed fields), four in the spec crate's `gemma4_moe` module, and the `gemma4-moe-tiny` decode and prefill goldens. One existing expectation changed (section 4.7).

## 3. Technical Decisions

### 3.1 Compose the block from the shared MoE components

**Context:** Gemma 4 differs from the existing families in the router, the router input, the activation and the parallel dense branch, but the dispatch (masked-dense, packed decode, packed prefill), the top-k primitive and the bank layout are the ones the other families already use.

| Option | Pros | Cons |
|--------|------|------|
| A Gemma 4 expert path in its own module | No change to shared code | A second dispatch to keep in step with #3585's packed bank and with CUDA top-k exactness fixes |
| **Chosen: one new arm in each shared piece (`MoeScoring::TopKSoftmax`, `ExpertAct::GeGlu`, `router_in`, `parallel_dense`)** | Every dispatch gets GeGLU from one `expert_activation`; the router reuses `topk_onehots`, which is exact on CUDA with 32 or more experts | Shared signatures change, so every caller is touched (all with `None` / `false`) |

**Rationale:** a later family with any one of these traits (scaled router input, top-k-then-softmax, GeGLU experts, a dense branch beside the bank) gets it by configuration.

### 3.2 An optional router input instead of a second block

**Context:** the router reads `x`, the experts read `pre_feedforward_layernorm_2(x)`.

**Chosen:** `moe_block(..., hn, router_in: Option<&Val>, ...)`. When `router_in` is `None` and the layer has no `router_scale`, the router is `linear_seq(dot_operand(hn), router)` exactly as before, so no other graph changes. Otherwise `router_input` computes `last_axis_rms_norm(x, scale * hidden^-0.5)`: a weightless RMS norm with the scale and the root folded into one weight, as MLX folds them into one `fast_rms_norm` weight.

### 3.3 Top-k on raw logits, softmax over the picks

`topk_softmax_route` takes `topk_onehots` on the `[N, E]` logits, gathers the k picked values, and softmaxes them with the first pick as the stabilizing shift (the first pick is the row maximum). With `per_expert_scale` it broadcasts the `[E]` scale to `[N, E]` and gathers it through the same one-hots. `norm_topk_prob` is `false` and `routed_scaling_factor` is 1.0, since the softmax over the picks already sums to one. Exact ties break to the lower index, matching `topk_onehots` elsewhere. Review checked the math against MLX `Router::forward` (`argpartition`, then `softmax(take_along_axis(...))`).

### 3.4 Parallel dense as a `MoeConfig` flag

**Context:** a MoE layer used to replace the dense MLP.

**Chosen:** `MoeConfig::parallel_dense` plus `Config::is_parallel_moe_layer` and `Config::layer_has_dense_mlp(li)`, which is `layer_has_ffn(li) && (!is_moe_layer(li) || is_parallel_moe_layer(li))`. `take_layer_weights` and `weight_specs_q` use `layer_has_dense_mlp` instead of `has_ffn && !moe_layer`, so the predicate that decides "this layer takes MLP weights" is one function for both the emitter and the loader. `emit_ffn_body` now receives the residual `x`, and a parallel layer goes through `emit_parallel_moe_ffn`, which works at every `AttnLayout` rank (`Single`, `Ragged`, `Prefill`). The layer scalar and residual handling from #4236 stay in the decoder layer.

### 3.5 Gemma 4 names stay out of the `SWITCH_MLP` defaults

`MoeTensorNames` gains `router_input_scale`, `per_expert_scale` and `parallel_norms`. The first commit (`56dec8766`) made `SWITCH_MLP` carry Gemma 4's names as defaults; review flagged that a future `TopKSoftmax { scaled_input }` family would inherit them silently. The second commit (`605b63b1b`) made the three fields empty in `SWITCH_MLP` and moved the names into the Gemma 4 reader's own literal. That review item is therefore resolved on the branch.

### 3.6 Field reading in the spec crate

`mlxcel_model_spec::gemma4_moe` holds the tensor stems (`router`, `router.proj`, `router.scale`, `router.per_expert_scale`, `experts`, `switch_glu`, `experts.switch_glu`, the three extra norms) and `Gemma4Moe::from_fields` / `from_text_config`, which return `None` without `enable_moe_block` and name the first missing field otherwise. MLX `src/models/gemma4.rs` and the XLA reader `moe_families::gemma4_parallel_moe` read the same copy, following the `gemma4_layout` precedent from #4236. Range checks stay with the reader (`check_counts` on XLA); MLX does not range-check (section 2.1).

## 4. Implementation Details

```
config.json (gemma4 wrapper) -> text_config (gemma4_text, enable_moe_block)
  -> gemma4_config::gemma4
       -> moe_families::gemma4_parallel_moe  <- mlxcel_model_spec::gemma4_moe (also read by src/models/gemma4.rs)
       -> DenseSettings::moe -> Config::moe (the `_ => family_moe` arm of the model_type match)
  -> weights::weight_specs_q: dense mlp.*, router.proj, router.scale, router.per_expert_scale,
     experts.switch_glu.{gate,up,down}_proj, then the three parallel norms
  -> emitter/model.rs emit_transformer_layer
       -> emit_ffn_body(x1, hn2) -> emit_parallel_moe_ffn
            -> emit_mlp_core(hn2)                       -> post_feedforward_layernorm_1
            -> pre_feedforward_layernorm_2(x1) -> emit_moe_rows(router_in = x1)
                 -> moe_block -> router_input -> TopKSoftmax route -> GeGLU dispatch
                                                        -> post_feedforward_layernorm_2
            -> sum -> post_feedforward_layernorm
```

### 4.1 Routing (`emitter/moe_routing.rs`, `emitter/config.rs`)

`MoeScoring::TopKSoftmax { scaled_input, per_expert_scale }` routes to `topk_softmax_route` (section 3.3). `take_moe_weights` declares `moe_router_scale` `[H]` and `moe_per_expert_scale` `[E]` right after the router when the flags are set, and `weight_specs_q` lists `router.scale` and `router.per_expert_scale` at the same position.

### 4.2 Router input (`emitter/moe.rs`)

`moe_block` gains `router_in: Option<&Val>`, and `MoeLayerW` gains `router_scale`, `per_expert_scale` and `parallel_norms` (`Option<[Val; 3]>`). `emit_moe_rows` reshapes `router_in` to `[1, H]` alongside `hn` on the single-token decode layout. `emit_decode_batched_impl` (the superseded uniform batched decode) and `emit_moe_probe` pass `None`.

### 4.3 Expert activation

`ExpertAct::GeGlu` computes `gelu_tanh(gate) * up` in `expert_activation`, the one function the masked-dense, packed decode and packed prefill dispatches and the shared expert all call. It reuses the dense MLP's `gelu_tanh`, which became `pub(super)`. `has_gate()` is true for it, so the bank is read as gate, up and down.

### 4.4 Parallel block (`emitter/model.rs`)

Covered in section 3.4. The three extra norms are declared last among the MoE arguments (`moe_post_dense_ln`, `moe_pre_experts_ln`, `moe_post_experts_ln`) and listed last among the MoE weights, read under the layer prefix as `{p}{norm}.weight`.

### 4.5 Weights and the empty prefix (`weights.rs`)

`weight_specs_q` computes the MoE prefix once: `p` when `weight_prefix` is empty, else `{p}{weight_prefix}.`. Every MoE name is then `{mp}{stem}`, so Gemma 4 resolves to `layers.N.router.proj.weight` and `layers.N.experts.switch_glu.*`, and the other families' names are unchanged. `recurrent_checkpoint.rs` was not moved to this rule; it still formats `{p}{weight_prefix}.` (section 8).

### 4.6 Fixture (`assets/gemma4-moe-tiny/`)

A 2-layer toy (one sliding layer and one full K=V layer, hidden 64, 4 experts, top-2, expert width 32, 4-bit affine at group size 32) with `decode.mlir` and `prefill.mlir`. It is registered in `MOE_FAMILY_FIXTURES` and `REGISTERED` with `packed_experts: true`, the dispatch the real checkpoint takes. `freeze_moe_family_goldens` now parses each fixture's config and sets its `packed_experts` flag before emitting; the other six family fixtures have the flag off and their goldens did not change.

### 4.7 Changed expectation

`gemma4_config::tests::layouts_not_served_yet_are_refused_by_name`: the `enable_moe_block = true` case uses the 31B config with no expert fields. It is still refused, but by the new reader, so the assertion changed from `err.contains("MLX backend")` to `err.contains("num_experts")`. The test asserted the behavior this issue removes (the blanket refusal), so the expectation had to move with it; the case still proves an incomplete MoE config is refused by name.

## 5. Verification

GB10, IREE CUDA, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, `--temp 0`, as reported in the PR body:

| Checkpoint / check | Result |
|---|---|
| gemma-4-26b-a4b-it-4bit, generate, short capital-of-France question | "The capital of France is Paris.", stops on end of turn after 7 tokens |
| gemma-4-26b-a4b-it-4bit, "Write a short paragraph about the history of Paris." (64 tokens) | Coherent; f16 default and `MLXCEL_XLA_PRECISION=f32` give identical text |
| gemma-4-26b-a4b-it-4bit, serve | `finish_reason: stop` on the short prompt; "List three benefits of regular exercise." returns the same text as XLA generate |
| gemma-4-26b-a4b-it-qat-4bit (8-bit `mlp.*` and `router.proj` overrides) | Loads through the shared descriptor and answers the same way |
| MLX backend before and after | Greedy output on both 64-token prompts byte-identical (main-built binary vs this branch) |

**XLA vs MLX.** No HF oracle environment exists on this host, so `scripts/xla/validate_arch.sh --device cuda` was not run and the MLX backend was the independent reference. On the exercise prompt the two agree for about 40 tokens, then MLX writes "high blood pressure" and XLA writes "many types of cancer". On the Paris prompt they part at about token 9 ("evolving from" vs "beginning as"). Since XLA f16 and f32 agree with each other, the gap is on the MLX bf16 side or is a near-tie, and a routed-expert flip would amplify either. No logit or candidate-set comparison was made, so whether this is a near-tie or a routing difference is not established.

Unit, golden and lint runs reported: `cargo test -p mlxcel-xla --profile test-fast --lib` 762 passed (including `emit_all_reproduces_registered_goldens` and `registered_fixtures_are_byte_exact`, no other golden re-frozen); `cargo test -p mlxcel-model-spec --profile test-fast` 100 passed; `validate_arch.sh --model models/gemma-4-26b-a4b-it-4bit --structural-only` PASS; clippy `-D warnings` on `mlxcel-xla` and `mlxcel-model-spec` (lib and tests), on `mlxcel --lib --features cuda`, and on `mlxcel-xla --release --features iree`.

## 6. Learning Points

- **An `Option` parameter that defaults to the old expression keeps goldens as the regression test.** `router_in = None` plus no `router_scale` takes the exact pre-PR branch, so byte-identical goldens for every other registered fixture prove the shared change did not move them.
- **One predicate for "this layer takes dense MLP weights".** Using `layer_has_dense_mlp` in both the emitter's argument declarations and the loader's weight list removes a class of argument-order bugs; the review's 47 / 59 parameter pairing confirmed it on the tiny fixture.
- **Generic defaults should not carry one family's names.** Empty defaults in `SWITCH_MLP` make a new family that asks for a router scale fail to find a tensor instead of silently reading Gemma 4's.
- **Agreement between XLA precisions locates a gap, it does not close it.** f16 equal to f32 rules out XLA precision as the cause of the mid-sequence split from MLX, but only a logit-margin check at the split decides near-tie versus routing flip.

## 7. Change Summary

| Area | Files | Change |
|---|---|---|
| Routing and block | `emitter/moe_routing.rs`, `emitter/moe.rs`, `emitter/config.rs` | `MoeScoring::TopKSoftmax`, `ExpertAct::GeGlu`, `MoeConfig::parallel_dense`, `router_in`, `router_input`, `is_parallel_moe_layer`, `layer_has_dense_mlp` |
| Decoder layer | `emitter/model.rs`, `emitter/model_plamo2.rs` | `emit_ffn_body` takes the residual; `emit_moe_rows`, `emit_parallel_moe_ffn`, `emit_mlp_core` split; dense MLP weights kept on parallel layers; router scales and norms declared |
| Family readers | `emitter/moe_families.rs`, `emitter/gemma4_config.rs`, `emitter/dense_family.rs`, `jamba_config.rs`, `kimi_linear_config.rs`, `nemotron_h_config.rs`, `qwen3_next_config.rs`, `moe_families_hybrid.rs`, `emitter/mod.rs` | `gemma4_parallel_moe`, `DenseSettings::moe`, new `MoeTensorNames` fields, `..SWITCH_MLP` spread, `parallel_dense: false` everywhere else |
| Weights | `weights.rs`, `emitter/recurrent_checkpoint.rs` | Empty-prefix MoE names, router scales, parallel norms, GeGLU bank |
| Spec crate | `mlxcel-model-spec/src/gemma4_moe.rs`, `lib.rs` | Field reading and tensor names shared by both backends, 4 tests |
| MLX | `src/models/gemma4.rs` | Names from `gemma4_moe`; `Gemma4Moe::from_fields` in `validate_text_config` |
| Fixture and tests | `assets/gemma4-moe-tiny/*`, `validation.rs`, `validation_moe_families.rs`, `gemma4_config_tests.rs`, `moe_packed_tests.rs` | Packed decode and prefill goldens; freeze honors `packed_experts`; 3 new reader tests; one changed expectation |
| Docs | `mlxcel-xla/README.md`, `docs/supported-models.md` | 26B-A4B and its QAT export listed on OpenXLA |

28 files, +2566 / -93 (1665 of the additions are the two MLIR goldens).

| Hash | Type | Message |
|------|------|---------|
| `56dec8766` | feat | feat(xla): Gemma 4 26B-A4B parallel dense and routed MoE block |
| `605b63b1b` | refactor | refactor(xla): keep Gemma 4 names out of the switch_mlp defaults |

## 8. Follow-up Actions

- **XLA vs MLX split** (MEDIUM, from review): compare logit margins or candidate sets at the Paris prompt's token 9 and the exercise prompt's token 40 to tell a near-tie from a routing flip. Running `validate_arch.sh --device cuda` on a host with an HF oracle would also close the acceptance criterion this PR could not run.
- **Masked-dense GeGLU and `TopKSoftmax` coverage** (LOW): the tiny fixture covers only the packed bank; the masked-dense `ExpertAct::GeGlu` path and the router have no golden or numeric unit test.
- **MLX range checks** (MEDIUM, predates the PR): move `check_counts` into `Gemma4Moe` so both backends reject out-of-range counts the same way.
- **Upper bound in `check_counts`** (MEDIUM, all MoE families): cap `num_experts` and `top_k_experts` before `topk_onehots` unrolls the graph.
- **Uniform batched decode ignores `parallel_dense`** (LOW): `emit_decode_batched_impl` passes `router_in = None` and has no dense branch; it is unreachable for Gemma 4 only because the `layer_attn_table` refusal runs first. A `parallel_dense` refusal beside that check would hold if the order changes.
- **`recurrent_checkpoint.rs` prefix join** (LOW): it still builds `{p}{weight_prefix}.`, which gives `..` for an empty prefix. Nemotron-H is its only user today.
- **`emit_moe_probe` routes on `hn`** (LOW): a Gemma 4 probe checks the argument schema but not routing on the raw residual.
- **Performance**: the packed prefill computes every expert chunk; no measurement was taken. Deferred to the epic's performance pass.
- Resolved on the branch: Gemma 4 names as `SWITCH_MLP` defaults (`605b63b1b`, section 3.5).
