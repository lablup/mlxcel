# Technical Report: PR #4232 - gpt-oss on the OpenXLA backend: attention sinks, clamped SwiGLU experts with biases, mxfp4

**Date**: 2026-12-22
**Status**: Needs Follow-up, report recorded before merge (closes #4198, part of epic #4202)
**Languages**: Rust (OpenXLA emitter attention core, MoE FFN and packed bank, config reader, weight specs, IREE loader, shared spec crate, MLX gpt-oss model), Python (HF oracle script), MLIR goldens
**Risk Level**: Medium (two new shared emitter pieces that every attention and MoE graph passes through; existing families keep byte-identical goldens, but the full-model checks are coherence runs only, and the mxfp4 bank is dequantized to f32 at load)

## Executive Summary

The OpenXLA backend refused gpt-oss (`gpt_oss`) by name because it needs two things the emitter did not have: learned per-head attention sinks in the softmax, and a clamped, alpha-scaled SwiGLU expert activation with biases on the router and every expert projection. This PR adds both as shared pieces (`Config::attn_sinks`, `ExpertAct::ClampedSwiGlu`, `MoeConfig::expert_bias`), moves the gpt-oss constants into a new spec-crate module that the MLX model now also reads, and adds a reader that maps the config onto them. A 4-layer truncation of gpt-oss-20b-mxfp4 is token-exact against the HF fp32 oracle and reference-exact under `serve`, including a 218-token prompt that crosses the 128-token sliding window. The full gpt-oss-20b-mxfp4 and gpt-oss-120b-4bit checkpoints give coherent output under `generate` and `serve`. The security pass found one HIGH: an mxfp4 bank skipped the #4222 host-memory guard and could be OOM-killed. It is now refused by name when the f32 bank exceeds `MemTotal`.

## 1. Problem Statement

### 1.1 Background

Epic #4202 tracks OpenXLA model-family coverage. #4222 (closing #4196) added the MoE family readers and the host-memory guard on the dequantize-at-load fallback, and #4216 added a per-tensor QuantPlan for mixed quantization. YaRN came from #4195. After those, gpt-oss was the remaining MoE family whose blocker was math, not plumbing. The refusal text said so: "gpt-oss uses attention sinks and a clamped, alpha-scaled gated-SwiGLU expert activation, neither in the shared attention core nor the MoE FFN primitive yet (#4198)".

### 1.2 What gpt-oss needs

- **Attention sinks.** Each attention layer has `self_attn.sinks` `[n_q]`, one logit per query head. HF concatenates it as an extra column of the score matrix, softmaxes, and drops the column before the value product, so the sink only enlarges the denominator.
- **Clamped SwiGLU.** `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`, output `(g * sigmoid(alpha * g)) * (u + 1)`, with `alpha = 1.702` and `limit = swiglu_limit` (default 7.0).
- **Biases.** The router has a bias `[E]`, and every expert has gate, up and down biases (`[E, I]`, `[E, I]`, `[E, H]`). Attention has q/k/v and o_proj biases (`attention_bias`).
- **Alternating attention.** `layer_types` lists `sliding_attention` and `full_attention`; released checkpoints alternate, sliding first.
- **mxfp4 experts.** gpt-oss-20b ships mxfp4 experts beside affine attention, router and embeddings.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Sink head mapping wrong in one of the three score layouts | High (plausible but wrong text) | Medium (hand-value tests per layout; oracle gate on the truncation) |
| Shared activation refactor changes another family's graph | High | Low (all other goldens byte-identical) |
| mxfp4 bank dequant exhausts host memory on a shared box | High | High before the fix (HIGH finding) |
| A config value narrows badly to the f32 the graph embeds | Medium | Low (LOW finding, fixed) |

## 2. Technical Review

### 2.1 Security

| Issue | Severity | Status |
|-------|----------|--------|
| mxfp4 bank load skipped the #4222 host-memory guard | High | Fixed (`af38dbd5e`) |
| `swiglu_limit` validated as f64, embedded as f32 | Low | Fixed (`740ff2c49`, `af38dbd5e`) |
| Expert biases on a non-stacked bank panicked at load | Low | Fixed (`8164c1da3`, refused while the config is read) |
| Heads / kv-heads divisibility not checked | Low | Open, pre-existing on main (section 8) |
| `prefill_chunk_experts` byte estimate can overflow | Low | Open, pre-existing on main (section 8) |

**HIGH: the mxfp4 bank bypassed the host-memory guard.** #4222 put `refuse_unfittable_dequant` inside the packed path of `resolve_packed_experts`. A quantized MoE checkpoint whose top-level mode is not affine never takes that path: the packed bank computes the affine formula only, so `supports_packed_experts` is false and the function returned early. The whole bank was then dequantized to f32 with no size check. gpt-oss-20b needs about 71.2 GiB this way, and a gpt-oss-120b mxfp4 export about 458 GB, which would be OOM-killed and could take other workloads on a shared host with it. `resolve_packed_experts` now checks such a config first, before reading any weight and whatever `MLXCEL_XLA_PACKED_EXPERTS` says: `refuse_unfittable_non_affine_bank` compares `Config::dequantized_expert_bank_bytes()` (saturating `u128`, from #4222) to `/proc/meminfo` `MemTotal`. The error names the quant mode, says the packed bank computes the affine formula only, gives needed versus host GiB, and points to the MLX backend. An unknown host size still loads, as on the affine path. The test `an_unfittable_mxfp4_bank_is_refused_by_name` uses the real 20b shape (24 layers, 32 experts, 3 projections of 2880 by 2880): refused on 64 GiB, loaded on 121 GiB and when the host size is unknown.

**LOW: `swiglu_limit` is checked as f32.** The limit is a JSON f64 but the graph embeds it as an f32 constant. The first check (`is_finite() && > 0` on the f64) let a value beyond the f32 range become an infinite clamp, and let a tiny value such as `1e-50` underflow to 0, which zeroes every expert. The reader now narrows first and checks `limit_f32.is_finite() && limit_f32 > 0.0`. Both cases are in `gpt_oss_tests`.

### 2.2 Performance

No throughput claims; the GB10 runs are correctness runs. Two costs are structural and stated in the PR:

- **mxfp4 dequant at load.** The 20b bank becomes about 71 GiB of f32 in memory. The affine 120b-4bit bank stays packed.
- **Masked-dense dispatch.** A dequantized bank runs the masked-dense MoE path, which computes all 32 experts for every token and then combines by the top-k weights. The packed decode computes only the selected experts, but the packed bank needs an affine checkpoint.

The sink softmax adds one `maximum`, one `subtract`, one `exponential` and one `add` per row; it does not materialize the extra column.

### 2.3 Compatibility & Dependencies

- **Breaking Changes**: none. `attn_sinks` and `expert_bias` default to `false`, so every other family emits the same graph; the goldens of all other families are byte-identical.
- **New Dependencies**: none. `mlxcel-model-spec` gains a `gpt_oss` module.
- **MLX backend**: `src/models/gpt_oss.rs` and `gpt_oss_common.rs` now read `SWIGLU_ALPHA`, `DEFAULT_SWIGLU_LIMIT` and the default layer schedule from the spec crate. The values are the same as before (1.702, 7.0, alternating sliding first), so MLX output is unchanged.
- **Uniform batched decode**: `emit_decode_batched_with` keeps its own attention and refuses a sink config by name, pointing to the ragged decode. This decode is superseded, so it was not extended.
- **Stop tokens**: on both full models `<|end|>` does not stop generation and `<|return|>` does, as gpt-oss's harmony format intends.

### 2.4 Code Quality

- **Tests**: `emitter::gpt_oss_tests` (9) covers the reader's fields and defaults, refusals (unsupported schedule, wrong `layer_types` length, unknown kind, bad `swiglu_limit` including `1e-50`, top-k above the expert count, zero window, uniform batched decode), weight names in argument order, sink and bias arguments in every graph kind, packed-bank bias gather and slice, and hand values for the sink softmax (per-head sinks in the ragged and prefill layouts) and the clamped SwiGLU. A test-only f32 evaluator (`emitter/hlo_eval_tests.rs`) runs the emitted ops on concrete inputs, so those hand values check the graph rather than a re-implementation. `mlxcel-model-spec` adds 4 `gpt_oss` tests. `moe_compile_tests` compiles all nine MoE fixtures with IREE, both gpt-oss fixtures included.
- **Fixtures**: `assets/gpt-oss-tiny` (sliding/full layers, YaRN, biases, untied) with four frozen goldens in the byte-exact validation set; `assets/gpt-oss-packed-tiny` (same model, affine 4-bit bank) in the compile sweep for the biased packed decode and prefill.
- **Expectation change**: two tests asserted the refusal this issue removes, and only their gpt-oss rows were dropped: `("gpt_oss", "attention sinks")` in `from_json_defers_unsupported_moe_families`, and the `gpt_oss` / `#4198` row in `refused_moe_configs_fail_fast_by_name`.
- **Technical Debt**: reduced. Three copies of the expert activation (masked-dense, packed, shared expert) became one.

## 3. Technical Decisions

### 3.1 Sinks as one helper over three score layouts

**Context:** the shared attention core has three score layouts: single-token decode `[n_q, S]`, ragged decode `[B, n_q, S]`, and prefill `[n_kv, Lp, g, Lp]` (grouped by KV head).

**Alternatives Considered:**

| Option | Pros | Cons |
|--------|------|------|
| Concatenate a sink column, softmax, slice (the HF form) | Literal match to the reference | Materializes and slices an extra column in every layout; prefill's grouped layout needs its own concat axis |
| **Chosen: `attn_softmax_with_sinks` with `m = max(max_k s_k, sink)` and `exp(sink - m)` added to the denominator** | Same math, no extra column; one helper (`attention_probs`) for every graph kind | The head mapping has to be written per layout |

**Rationale:** `p = exp(s - m) / (sum exp(s - m) + exp(sink - m))` is exactly `softmax([s, sink])[..., :-1]`, and taking the max over the sink too keeps it stable when a sink dominates. `AttnLayout::sink_logits` maps query head `h = kv * g + j` onto each layout: unchanged for single, broadcast over the batch for ragged, and reshaped to `[n_kv, g]` then broadcast over the query positions for prefill. The per-layout hand-value tests use distinct per-head sinks so a wrong mapping fails.

### 3.2 One expert activation for every dispatch

**Context:** the masked-dense bank, the packed decode, the packed prefill and the shared expert each had their own `match` on `ExpertAct`.

**Chosen:** `moe::expert_activation(act, gate, up)` is now the only activation. The packed module's private copy was deleted, and `ExpertAct::has_gate` / `projections` replace the `== SwiGlu` checks in weight declaration, bank sizing and prefill chunk sizing.

**Rationale:** adding `ClampedSwiGlu` to four copies would have left one path free to diverge. With one function, a new activation reaches every dispatch at once. `ExpertAct` lost `Eq` because it now carries `f32` fields.

### 3.3 Biases as a separate, optional weight group

**Chosen:** `MoeConfig::expert_bias` adds `MoeBiasW { router, gate, up, down }`, always f32, declared last in the layer in the order `weights::weight_specs` lists them. The router bias is added to the logits before routing. The expert biases are added per expert in the masked-dense bank (`add_bank_bias`), gathered by expert id on packed decode (`gather_rows_nd`), and sliced per chunk on packed prefill. A config with expert biases on a non-stacked bank is refused while the config is read.

**Trade-offs:** keeping the biases f32 beside a packed bank costs a little device memory but avoids a quantized-bias format.

### 3.4 gpt-oss facts in the spec crate

**Chosen:** `mlxcel_model_spec::gpt_oss` holds `SWIGLU_ALPHA`, `DEFAULT_SWIGLU_LIMIT`, the tensor names (`self_attn.sinks`, `router`, `experts`), and the `layer_types` schedule with its validation. The XLA reader and the MLX model both read it, following the pattern #4220 set for checkpoint-layout facts, so the two backends cannot drift on these constants.

### 3.5 Only the released schedule, refused otherwise

**Context:** the emitter has `sliding_pattern` (a period), not a per-layer attention table.

**Chosen:** `gpt_oss_attention_schedule` accepts the alternating schedule (even layers sliding, odd full) as `sliding_pattern = 2`, or an all-full list with no window, and refuses any other schedule by name until the per-layer attention table is shared. Every released checkpoint uses the alternation.

### 3.6 mxfp4: dequantize at load, guarded

**Context:** the packed bank computes the affine formula only.

**Chosen:** an mxfp4 bank is dequantized to f32 at load, with the HIGH fix above refusing it when it cannot fit. Keeping mxfp4 packed (an mxfp4 in-graph dequant in the packed dispatches) is the follow-up.

## 4. Implementation Details

### 4.1 Architecture Changes

```
config.json (model_type = gpt_oss)
  -> Config::from_json
       attention: qkv / o biases from attention_bias, attn_sinks = true, untied
       moe_families::gpt_oss_attention_schedule -> (sliding_window, sliding_pattern = 2)
       moe_families::gpt_oss -> MoeConfig { Softmax, norm_topk_prob, ClampedSwiGlu { limit, alpha },
                                             names: router / Stacked("experts"), expert_bias = true }
  -> weights::weight_specs: + self_attn.sinks, + router / expert biases
  -> iree_packed_experts::resolve_packed_experts
       non-affine top-level mode -> refuse_unfittable_non_affine_bank (MemTotal)
  -> emitter
       emit_attention -> attention_probs -> attn_softmax_with_sinks (AttnLayout::sink_logits)
       moe_block -> router logits + bias -> route
                 -> masked-dense | packed decode | packed prefill
                      add_bank_bias / gather_rows_nd / slice
                      -> moe::expert_activation (ClampedSwiGlu)
```

### 4.2 Key Code Changes

- `src/lib/mlxcel-xla/src/emitter/model.rs`: `LayerW::sinks`, `AttnLayout::sink_logits`, `attn_softmax_with_sinks`, `attention_probs`, the uniform batched decode refusal, `MoeBiasW` declaration.
- `src/lib/mlxcel-xla/src/emitter/moe.rs`: `expert_activation`, `clamped_swiglu`, `add_bank_bias`, router bias, the shared expert on the shared activation.
- `src/lib/mlxcel-xla/src/emitter/moe_packed.rs`: private activation removed; bias gather on decode and per-chunk slice on prefill.
- `src/lib/mlxcel-xla/src/emitter/config.rs`: `ExpertAct::ClampedSwiGlu`, `has_gate`, `projections`, `MoeConfig::expert_bias`, `Config::attn_sinks`, the `gpt_oss` arm, the non-stacked bias refusal.
- `src/lib/mlxcel-xla/src/emitter/moe_families.rs`: `gpt_oss` and `gpt_oss_attention_schedule`, with the f32 `swiglu_limit` check.
- `src/lib/mlxcel-xla/src/iree_packed_experts.rs`: `refuse_unfittable_non_affine_bank`, shared `gib`.
- `src/lib/mlxcel-model-spec/src/gpt_oss.rs` (new, 204 lines).
- `spike/openxla/oracle_continuation.py`: `_fuse_gpt_oss_experts` re-fuses the MLX split bank into HF's `gate_up_proj` (gate in even columns, up in odd) and transposes `down_proj`, so the fp32 oracle can load gpt-oss.

## 5. Learning Points

### 5.1 A sink is a denominator term

Concatenate-then-drop reads like an extra token, but the dropped column never reaches the value product. Its only effect is `exp(sink - m)` in the denominator, which lets a head put probability mass "nowhere". Implemented that way, it needs no extra column, and including the sink in the row max keeps the softmax stable when the sink is large.

### 5.2 A guard placed on one branch does not cover the others

#4222's host-memory guard sat on the branch that tries to keep the bank packed. The non-affine checkpoint was dequantized because it could never take that branch, so the guard did not see it. A guard on a resource should sit where the resource is spent, or on every path that reaches it.

### 5.3 Validate a value in the type it is used in

`swiglu_limit` passed an f64 check and then became `inf` or `0` as the f32 constant in the graph. The fix is to check after the narrowing.

## 6. Further Learning

### Related PRs/Issues

- Issue #4198: this PR's issue.
- Epic #4202: OpenXLA model family coverage.
- Issue #4196 / PR #4222: MoE family readers and the host-memory guard that the HIGH fix extends.
- PR #4216: per-tensor QuantPlan, which loads mxfp4 experts beside affine attention, router and embeddings.
- Issue #4195: YaRN, used by gpt-oss.
- Issue #4191 / PR #4220: the spec-crate pattern for backend-neutral checkpoint facts.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 36 |
| Lines added | +3318 (1738 of them in the four golden MLIR files) |
| Lines deleted | -156 |
| New fixtures | 2 (`gpt-oss-tiny` with four goldens, `gpt-oss-packed-tiny` for the compile sweep) |

### Changes by Category

| Category | Count | Summary |
|----------|-------|---------|
| Feature | 1 family | gpt-oss reader on the OpenXLA backend |
| Shared primitives | 3 | `Config::attn_sinks`, `ExpertAct::ClampedSwiGlu`, `MoeConfig::expert_bias` |
| Refactor | 1 | `moe::expert_activation` is the single expert activation |
| Spec crate | 1 | `mlxcel_model_spec::gpt_oss`, read by the MLX model too |
| Safety | 3 | mxfp4 host-memory guard (HIGH), f32 `swiglu_limit`, non-stacked bias refusal |
| Oracle | 1 | HF fused-layout re-fuse in `oracle_continuation.py` |
| Documentation | 2 | `docs/supported-models.md`, `mlxcel-xla/README.md` |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `1505ba7b2` | feat | gpt-oss on shared attention sinks and clamped SwiGLU experts |
| `2cae25168` | update | document gpt-oss and test the packed expert biases |
| `8164c1da3` | update | compile the packed gpt-oss bank and refuse unstacked biases |
| `740ff2c49` | fix | refuse a gpt-oss swiglu_limit that overflows f32 |
| `af38dbd5e` | fix | refuse an unfittable mxfp4 MoE bank dequant by name |

## 8. Follow-up Actions

### Required

- [ ] **Keep mxfp4 packed.** The packed bank computes the affine formula only, so gpt-oss-20b's mxfp4 bank is dequantized to about 71 GiB of f32 and runs the masked-dense dispatch, which computes all 32 experts for every token. An mxfp4 in-graph dequant in the packed dispatches would remove both costs.
- [ ] **Full-model oracle gate.** The token-exact and serve-exact gates ran on the 4-layer truncation only. An fp32 HF oracle of the full 20b needs about 84 GB of host memory on top of the dequantized checkpoint, which did not fit beside the other workloads on the host. The full models were checked for coherence only.
- [ ] **Heads / kv-heads divisibility (pre-existing LOW on main).** `Config::group()` is `n_q.checked_div(n_kv).unwrap_or(0)`, and nothing refuses an `n_q` that is not a multiple of `n_kv`. The sink mapping `h = kv * g + j` (the prefill reshape of `[n_q]` to `[n_kv, g]`) assumes divisibility, as the grouped attention already did. The check belongs in the config reader.
- [ ] **`prefill_chunk_experts` overflow (pre-existing LOW on main).** `per_expert = 4 * (projections * i * h + n * ((projections - 1) * i + h))` uses unchecked `usize` arithmetic on config values; a malformed config wraps in release and panics in debug. It needs checked or saturating arithmetic.
- [ ] **Per-layer attention table.** Any `layer_types` schedule other than the alternation (or all full) is refused until the table is shared.

### Monitoring Required

- Memory headroom when gpt-oss-20b-mxfp4 is served on a shared GB10 host (about 71 GiB of f32 bank).
- An unknown host size (no `/proc/meminfo`) still loads the dequantized bank without a size check, as on the affine path.

## Appendix

### A. Test Results

Unit tests (per the PR and its commits): `cargo test -p mlxcel-xla --lib emitter::gpt_oss_tests` (9 passed), `cargo test -p mlxcel-model-spec gpt_oss` (4 passed), `emitter::moe_compile_tests` with IREE (nine fixtures compile), existing emitter, MoE, validation and weights tests unchanged apart from the two dropped rows. Clippy with `-D warnings` is clean on `mlxcel-xla` with and without `--features iree`. The two `iree_packed_experts` refusal tests were run standalone, because the crate's test binary does not link against the IREE runtime locally.

Real checkpoints on GB10 (CUDA, `MLXCEL_BACKEND=xla`):

| Checkpoint | Check | Result |
|---|---|---|
| gpt-oss-20b-mxfp4, 4-layer truncation (2 sliding, 2 full) | 5-token prompt, 40 tokens, vs HF fp32 oracle (`GptOssForCausalLM`, eager attention with sinks) | token-exact PASS; serve reference-exact PASS (B=4, 8 requests) |
| gpt-oss-20b-mxfp4, 4-layer truncation | 218-token prompt (past the 128-token window), 40 tokens | token-exact PASS; serve reference-exact PASS |
| gpt-oss-20b-mxfp4, full (bank dequantized at load) | `generate` with chat template | analysis channel, then "The capital of France is Paris." |
| gpt-oss-20b-mxfp4, full | `serve` `/v1/chat/completions` | two-sentence Rayleigh-scattering answer, analysis channel in `reasoning_content`, `finish_reason: stop` |
| gpt-oss-120b-4bit, full (packed affine bank, packed bias paths) | `generate` | analysis channel, then "Paris is the capital city of France." |
| gpt-oss-120b-4bit, full | `serve` | coherent two-sentence answer, reasoning split out, `finish_reason: stop` |

On both full models generation does not stop on `<|end|>` and stops on `<|return|>`.
