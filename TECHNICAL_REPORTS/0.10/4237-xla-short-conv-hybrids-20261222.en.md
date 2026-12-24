# Technical Report: PR #4237 - Short-conv mixer for LFM2, LFM2-MoE and GraniteMoeHybrid on OpenXLA

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4200, part of epic #4202)
**Languages**: Rust (OpenXLA emitter, loader and checkpoint validator, shared spec crate, one MLX model line), Python (fp32 oracle remap), MLIR goldens
**Risk Level**: Medium (three families become servable on OpenXLA; the F32 affine-metadata rule changes for every Dense-path family; the Granite `dt` default now differs between the two backends)

## Executive Summary

Before this PR the OpenXLA emitter refused `lfm2`, `lfm2_moe` and `granitemoehybrid` by model type. The PR adds a fifth recurrent mixer, `MixerKind::ShortConv`, for the LFM2 gated short convolution, puts GraniteMoeHybrid's Mamba2 and NoPE attention layers on the hybrid loop Nemotron-H already uses, and maps both MoE variants onto the shared router and expert bank from #4222. The short-conv mixer is built from the Mamba conv helpers and its only carried state is the conv tail `short_conv [L_conv, K-1, hidden]`, so it rides the existing recurrent state ABI (prefill outputs, decode globals, per-slot rows for continuous batching) without a new state path.

On GB10 all four checkpoints (lfm2-350m-8bit, lfm2-8b-a1b-4bit, granite-4.0-h-350m-4bit, granite-4.0-h-tiny-4bit) pass both `validate_arch.sh` execution gates: token-exact against an HF fp32 oracle over 40 greedy tokens, and batched serving equal to single-sequence output. Getting the Granite checkpoints there required one deliberate choice: the OpenXLA reader follows the transformers `time_step_limit` default `(0, inf)` rather than the mlx-lm floor of 0.001, so OpenXLA and MLX can now emit different tokens on the same Granite checkpoint. Two loader changes have scope beyond these families: fused projections can be uploaded as row bands, and F32 affine scales and biases are accepted for every family except Gemma3n.

## 1. Problem Statement

### 1.1 Background

Epic #4202 brings OpenXLA family coverage up to what the MLX backend serves. LFM2 (Liquid AI) interleaves full attention with a gated depthwise short convolution: `in_proj(x)` produces `[B, C, x]`, the conv runs over `B * x`, and the layer returns `out_proj(C * conv(B * x))`. LFM2-MoE keeps that schedule and replaces later dense FFNs with a sigmoid-routed expert bank. GraniteMoeHybrid (IBM Granite 4.0-H) interleaves Mamba2 mixers with NoPE attention, applies four scalar multipliers (embedding, attention, residual, logits), and ends every block in either a dense SwiGLU or a softmax top-k bank plus an always-on `shared_mlp` whose gate and up projections are fused into one tensor.

### 1.2 Existing Issues

- **Refusal by name**: `Config::from_json` rejected all three model types, so `MLXCEL_BACKEND=xla` could not load them.
- **No conv-only recurrent state**: every recurrent mixer on OpenXLA threaded two tensors (a recurrent state and a conv tail) or the RWKV7 set. A mixer with only a conv tail had no split or join in `RecurrentLayers`.
- **Fused shared expert**: the shared-expert loader knew only split `gate_proj` / `up_proj` / `down_proj` under the MoE prefix. Granite's `shared_mlp.input_linear` holds gate and up rows in one `[2 * I, H]` tensor, quantized or not.
- **F32 quant metadata**: `dequantize_affine_tensor` accepted an F32 scales/biases pair only for Molmo2 and only at rank 2. The lfm2-8b-a1b-4bit conversion stores all 155 of its `.scales` tensors as F32 (checked from the local header for this report; lfm2-350m-8bit and both Granite checkpoints use BF16). Rank-3 expert banks always decoded with 2-byte metadata strides.
- **Conv weight layout**: LFM2's MLX conversions store `conv.conv.weight` as `[C, K, 1]`; the graph declares the torch `[C, 1, K]`.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Existing hybrid graphs change because the shared layer loop gained residual scaling | High | Low (`scale_residual` emits nothing without `residual_multiplier`; Nemotron-H, Mamba2, Jamba and every other registered golden are byte-identical) |
| The broadened conv reshape catches another family's conv | High | Was real, fixed in review (section 3.6) |
| The F32 metadata rule admits a checkpoint that dequantizes wrongly | Medium | Low (F32 is exact to widen; stacked strides are checked against the tensor byte lengths) |
| OpenXLA and MLX disagree on Granite tokens | Medium | Certain on some prompts by design (section 3.5) |
| A hostile `conv_L_cache` sizes the conv state without limit | Medium | Low (bounded by the stored conv weight, section 2.1) |

## 2. Technical Review

### 2.1 Security

The conv tail `[L, K-1, hidden]` is allocated from `config.json`, so `conv_L_cache` alone could request an arbitrarily large state. `emitter/short_conv_checkpoint.rs` runs from `validate_recurrent_checkpoint` and requires every short-conv layer's `conv.conv.weight` to be `[C, 1, K]` or `[C, K, 1]`, with `in_proj` / `out_proj` and the optional bias matching the config. Header shapes are already checked against file size (`header_shapes`), so the state is bounded by bytes the checkpoint actually stores, the same argument Mamba's `conv_kernel` relies on.

Other checks the security review confirmed: layer counts go through `check_layer_count`; `full_attn_idxs` entries are range-checked and `layer_types` lengths must match the layer count; `lfm2_ffn_dim`, the Mamba widths and the fused shared-expert width use checked arithmetic; MoE counts go through `check_counts`. `QuantRawRows` and `StoredRows` bands are bounds-checked (`start < end <= rows`) before slicing.

Left as LOW: `ShortConvConfig::validate` does not check `3 * channels` or `(K - 1) * channels` for overflow, unlike `SsmConfig::validate`. The checkpoint cross-check computes `3 * channels` with `checked_mul` and runs first in `Config::from_json(model_dir)`, so it catches the case on the load path.

### 2.2 Performance

No throughput was measured. Properties that matter for later work:

- The short-conv step and the state split and join are graph ops; there is no new per-token host work or copy.
- lfm2-8b-a1b-4bit loads on the dequant-at-load path. `packed_scale_dtype` resolves only F16 and BF16 metadata, so the F32 scales make the packed expert path decline and every projection is widened to f32 at load. That works, and the gates pass, but the model is resident at f32 width instead of 4-bit.
- A fused `shared_mlp.input_linear` is widened once and shared by both row bands, so the split costs no second read.

### 2.3 Compatibility & Dependencies

- **Loader behavior change (all Dense-path families)**: a matching F32 scales/biases pair is now accepted for every `RuntimeConfig::Dense` config, rank 2 and rank 3, where it used to be accepted only for Molmo2 at rank 2. `RuntimeConfig` has two variants, so "every family except Gemma3n" is exactly the Dense path. A checkpoint that used to fail at load with "expected a matching F16/BF16 pair or Molmo2 F32 pair" now loads; the error text changed to "expected a matching F16, BF16 or F32 pair".
- **MLX behavior**: unchanged. `src/models/granitemoehybrid.rs` now reads its `(0.001, 100.0)` default from `mlxcel_model_spec::hybrid_layers::GRANITE_HYBRID_TIME_STEP_LIMIT`; the value and its existing test are the same.
- **Backend divergence on Granite**: OpenXLA defaults `time_step_limit` to `(0, inf)` (`GRANITE_HYBRID_HF_TIME_STEP_LIMIT`); MLX keeps the mlx-lm floor. `docs/supported-models.md` and the mlxcel-xla README say so.
- **CI**: `MLXCEL_FREEZE_HYBRID_FAMILIES` (the golden freeze switch) joins the env-var docs allowlist next to the other freeze variables.
- **New dependencies**: none.

### 2.4 Code Quality

- `ssm_short_conv.rs` (132 lines) is small because it composes `conv1d_over_left_context`, `tail_of_left_context` and `conv1d_causal_step` from `ssm.rs` instead of writing a second conv, so prefill and decode round the same way as Mamba.
- `moe_families.rs` exposes `Fields` and `check_counts` as `pub(super)` so `moe_families_hybrid.rs` reads config fields with the same typed reader.
- The Mamba2 checkpoint validator now takes FFN tensor names from `scheme_names` instead of hard-coding `pre_ff_layernorm` and `feed_forward.*`. For Jamba and Falcon-H1 `scheme_names` returns exactly those names, so their checks are unchanged.
- Review notes left open (LOW): `granite_hybrid_moe` repeats the field reading of `granitemoe` instead of sharing a helper, and the `lfm2_attention_layers` doc comment says "every other name a conv layer" while the code refuses any `layer_types` entry other than `conv` or `full_attention`.

## 3. Technical Decisions

### 3.1 Short conv as a recurrent mixer whose only state is the conv tail

**Context:** LFM2's conv is causal with kernel `K = conv_L_cache` (3 in the releases), so decoding one token needs the last `K - 1` conv inputs and nothing else.

**Decision:** `MixerKind::ShortConv` is a recurrent mixer with one state tensor, `short_conv [L_conv, K-1, hidden]` in f32. `Config::state_tensors` returns that single spec when `short_conv` is set. `RecurrentLayers` gained `split_conv_tails` and `join_conv_tails`: the prefill takes `[K-1, C]` rows, single decode `[1, K-1, C]`, ragged decode `[B, K-1, C]` sliced from the per-slot `[B, L, K-1, C]`, and the join writes each layer's tail back with `dynamic_update_slice`. `MixerLayerState::Conv` carries the row.

**Why not a new state path:** threading the tail through the existing ABI gives `@state_import`, per-slot continuous batching and the prefill-to-decode handoff for free. The handoff is checked on real IREE by `tests/xla_short_conv_single_seq.rs` (a prefill of 1, 2 or all but one prompt tokens followed by decodes equals a full-prompt prefill on a synthetic three-layer LFM2 whose output depends on prompt history).

### 3.2 Backend-neutral facts in `mlxcel_model_spec::hybrid_layers`

**Decision:** the new spec module holds the rules a second backend would otherwise re-derive: `lfm2_attention_layers` (attention when an index is in `full_attn_idxs`, else when `layer_types[i] == "full_attention"`), `lfm2_ffn_dim` (the reference auto-adjust `int(2 * ff / 3)`, optional multiplier, round up to `block_multiple_of`; 6656 becomes 4608 for LFM2-350M), `short_conv_in_proj_rows` (the `[B, C, x]` split), `granite_hybrid_mamba_layers`, the LFM2 defaults, and both Granite `time_step_limit` constants.

**Scope as shipped:** the OpenXLA readers call these functions. The MLX GraniteMoeHybrid model reads `GRANITE_HYBRID_TIME_STEP_LIMIT`; the MLX LFM2 model still parses the same rules from its typed `ModelArgs`. An earlier revision of the module docs claimed the MLX LFM2 model read the helpers; the implementation review corrected that.

### 3.3 Three readers on shared primitives

| Family | Reader | Layers | FFN |
|---|---|---|---|
| `lfm2` | `emitter/lfm2_config.rs` | `ShortConv` or attention with per-head q/k RMSNorm | dense SwiGLU (`feed_forward.w1` / `w3` / `w2`) |
| `lfm2_moe` | same | same | first `num_dense_layers` dense, then `moe_families_hybrid::lfm2_moe` |
| `granitemoehybrid` | `granite_hybrid_from_json` in `emitter/nemotron_h_config.rs` | Mamba2 (`mamba.*`, full-width gated RMSNorm) or NoPE attention | dense at `shared_intermediate_size`, or `moe_families_hybrid::granite_hybrid_moe` |

All three go through the same branch of `emit_transformer_layer`: `x + mixer(norm(x))`, then a separately normed FFN. That branch now calls `scale_residual` on both the mixer output and the FFN output. For Granite this applies `residual_multiplier` to both branches; every other family leaves `residual_multiplier` unset and `scale_residual` returns its input, which is why the existing goldens stay byte-identical.

**Routing:** LFM2-MoE uses the shared sigmoid router in its ungrouped form (`n_group = topk_group = 1`), with `expert_bias` steering the top-k selection only and the combine weights taken from the unbiased scores, renormalized when `norm_topk_prob` and scaled by `routed_scaling_factor`. GraniteMoeHybrid uses the renormalized softmax top-k (`MoeScoring::Softmax`, `norm_topk_prob: true`) with router `router.layer`.

### 3.4 Row bands for a fused shared expert

**Context:** Granite's `shared_mlp.input_linear` is `[2 * I, H]`: gate rows first, then up rows.

**Decision:** `MoeTensorNames` gained `shared_layout`. `SharedExpertLayout::LayerFusedGateUp { gate_up, down }` makes `weight_specs_q` push two row bands of the fused tensor (ranges from `mlxcel_model_spec::fused_gate_up::fused_gate_up_rows`) and then the down projection. A band is `WeightSpec::StoredRows` when the bank is dequantized (rows widened to f32, uploaded as stored) or three `WeightSpec::QuantRawRows` specs (packed, scales, biases) when the bank stays packed. The packed band works because the U32 weight and its scales and biases share the `out` row axis, so a byte-range slice of each part is the same rows. `WeightSpec::quant_raw_part()` now answers "is this a raw quantized upload" for both variants, and the call sites that matched `QuantRaw` directly (the packed scale-dtype probes, the top-level packing check and the upload loop) use it.

**Alternative ruled out:** splitting the tensor into two checkpoint-level tensors at load (as the MLX sanitize does) would need either a rewritten checkpoint or a second naming layer in the loader. Bands keep the checkpoint as published and keep the emitter's argument list in the shared-expert shape it already declares.

### 3.5 Granite `dt`: follow transformers, not mlx-lm

**Context:** the Mamba2 mixer computes `dt = softplus(dt_raw + dt_bias)` and clamps it to `time_step_limit`. Granite 4.0-H configs do not set it. The transformers `GraniteMoeHybridConfig` default is `(0, inf)`, so the HF reference (and the `mamba_ssm` kernel) never clamps. mlx-lm passes no limit to `ssm_update`, whose default is `(0.001, 100.0)`.

**Evidence:** the first gate runs diverged from the HF oracle on the default prompt (350m at step 3, tiny at step 32). Rerunning the HF fp32 oracle with the mlx-lm floor reproduced the OpenXLA trajectory token for token, so the floor, not f32 drift, was the cause. Reading the checkpoint headers for this report shows how many heads the floor touches before any input contribution: 23 of 1344 heads in granite-4.0-h-350m-4bit and 69 of 1728 in granite-4.0-h-tiny-4bit have `softplus(dt_bias)` below 0.001, with a minimum of 4.2e-7 and 4.3e-11 respectively.

**Decision:** `granite_hybrid_from_json` defaults to `GRANITE_HYBRID_HF_TIME_STEP_LIMIT = (0.0, f32::INFINITY)`; an explicit config value still wins. The granitemoehybrid-tiny goldens were refrozen without the floor and ceiling ops. The MLX model was left on the mlx-lm default, because changing MLX numerics was out of scope for an OpenXLA issue. The consequence is a documented divergence between the two backends on these checkpoints (section 8).

### 3.6 The conv reshape must not catch Kimi Linear

**Context:** the IREE upload reshapes MLX-layout depthwise convs `[C, K, 1]` to the graph's `[C, 1, K]` by name in `whole_graph_shape`. The first version added `name.ends_with("conv.conv.weight")` for LFM2.

**Problem:** Kimi Linear's `self_attn.q_conv.conv.weight` (and `k_conv`, `v_conv`) also end in `conv.conv.weight`, and Kimi Linear's graph declares those convs as `[C, K, 1]`. An MLX conversion of Kimi Linear would have been relabelled `[C, 1, K]` and failed its upload. The security review rated it HIGH.

**Fix (`e2b62d7c3`):** the match is `.conv.conv.weight`. LFM2's `model.layers.{i}.conv.conv.weight` has the `.conv` segment; `q_conv.conv.weight` does not. `whole_graph_shape_tests` gained the LFM2 name and kept its Kimi Linear assertion. That test lives in `iree.rs`, which compiles only with the `iree` feature, so CI does not run it (section 8).

### 3.7 Accept F32 affine metadata everywhere except Gemma3n

**Decision:** `dequantize_affine_tensor` accepts a matching F32 pair for any `RuntimeConfig::Dense` config. F32 metadata is exact to widen, and the old rule was scoped to the one family then known to need it (Molmo2's 8-bit export). Rank-3 banks get `dequantize_affine_stacked_f32`, which shares a `dequantize_affine_stacked_with_metadata` body with the 16-bit variants and uses 4-byte metadata strides. Gemma3n, the other `RuntimeConfig` variant, keeps the 16-bit-only rule; the PR gives no reason beyond scope, and no Gemma3n checkpoint with F32 metadata was tried.

**Consequence:** this is a loader behavior change for every Dense-path family, not only LFM2. It only widens what loads; checkpoints that loaded before decode the same way.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
config.json -> Config::from_json
   lfm2 / lfm2_moe / granitemoehybrid -> refused by model_type

[After]
config.json -> Config::from_json
   lfm2 | lfm2_moe   -> lfm2_config::from_json
        layer_mixers: ShortConv | Attention      (hybrid_layers::lfm2_attention_layers)
        short_conv: ShortConvConfig { kernel, channels = hidden, bias }
        moe: moe_families_hybrid::lfm2_moe       (sigmoid, expert_bias selection-only)
   granitemoehybrid  -> nemotron_h_config::granite_hybrid_from_json
        layer_mixers: Mamba2 | Attention (NoPE)  (hybrid_layers::granite_hybrid_mamba_layers)
        ssm.time_step_limit default (0, inf)
        moe: moe_families_hybrid::granite_hybrid_moe (softmax top-k + LayerFusedGateUp shared_mlp)
Config::from_json(model_dir) -> validate_recurrent_checkpoint
        short_conv -> short_conv_checkpoint::validate_checkpoint
        Granite    -> Mamba2 validator (per-module quant width, fused shared_mlp)

emit_transformer_layer (recurrent branch):
   x1 = x + scale_residual(mixer(norm(x)))
   y  = x1 + scale_residual(ffn(norm(x1)))      scale_residual = identity without residual_multiplier
emit_recurrent_mixer:
   ShortConv -> ssm_short_conv::{short_conv_mixer_prefill, short_conv_mixer_step}
                 (ssm::conv1d_over_left_context / tail_of_left_context / conv1d_causal_step)
state: short_conv [L_conv, K-1, hidden] f32   (RecurrentLayers::split_conv_tails / join_conv_tails)

loader: WeightSpec::{StoredRows, QuantRawRows}; whole_graph_shape += ".conv.conv.weight"
        dequantize_affine_tensor: F32 pair for every Dense config, rank 2 and 3
```

### 4.2 Checkpoint validation

- `short_conv_checkpoint.rs` checks `conv.in_proj` `[3C, H]`, `conv.out_proj` `[H, C]` (plain or affine-packed, with metadata), the conv weight in either orientation, and the bias exactly when `conv_bias` is set; it refuses a short-conv config that declares no conv layer.
- The Mamba2 validator accepts `WeightScheme::GraniteMoeHybrid`, checks the router at `moe.names.router` and the correction bias at `moe.names.correction_bias`, checks the fused `shared_mlp` at `2 * I` rows, and checks each projection at the quant width `config.json` declares for its module. The Granite 4-bit exports quantize their routers at 8 bits, which a single global width would have refused.

### 4.3 Goldens and oracle

- `assets/{lfm2,lfm2-moe,granitemoehybrid}-tiny`: config plus prefill, prefill-logits, decode and ragged-decode (B=4) MLIR, registered in `validation_hybrid_families.rs` and frozen under `MLXCEL_FREEZE_HYBRID_FAMILIES=1`. They fail on main, where the reader refuses the model types. They are 6,782 of the PR's 9,314 added lines.
- `spike/openxla/oracle_continuation.py` remaps the mlx-lm tensors of the three families back to the transformers module tree: depthwise convs back to `[C, 1, K]`, LFM2-MoE dense FFN back to `w1` / `w3` / `w2` and its stacked bank to `experts.gate_up_proj` / `experts.down_proj`, Granite's split dense MLP back to the fused `shared_mlp.input_linear` / `output_linear` and its bank to `block_sparse_moe.input_linear` / `output_linear`.

### 4.4 Test expectations

No pre-existing expectation changed. One assertion inside the new `short_conv_tests.rs` moved from `(0.001, 100.0)` to `(0.0, f32::INFINITY)` with the `dt` fix (section 3.5); it was added by this PR.

## 5. Learning Points

### 5.1 When an oracle and the graph disagree, rerun the oracle with the graph's assumption

The Granite divergence looked like f32 drift in a long recurrence. Rerunning the HF fp32 oracle with the mlx-lm `dt` floor reproduced the OpenXLA tokens exactly, which turned an open-ended numerics hunt into a one-line config default. The general move: when the candidate encodes a default the reference does not, put that default into the reference and see whether the gap closes.

### 5.2 mlx-lm and transformers can disagree on unstated defaults

Neither Granite 4.0-H config sets `time_step_limit`. The two references fill the gap differently, and published weights contain heads far below the mlx-lm floor (down to about 4e-11). A port that copies defaults from one reference and validates against the other will fail, and the failure points at the arithmetic rather than at the default. Unset config keys deserve the same scrutiny as set ones.

### 5.3 Suffix matches on tensor names need a segment boundary

`ends_with("conv.conv.weight")` matched a different family's tensor. Anchoring on the separator (`.conv.conv.weight`) is the minimal fix; the durable rule is that every name-based layout rule should be tested against the names of every family that shares the code path, which is what `whole_graph_shape_tests` does when it runs.

### 5.4 Reuse the state ABI rather than adding a state path

Expressing the short conv as "a recurrent mixer whose state is only a conv tail" cost two small helpers in `RecurrentLayers`, and in return the prefill-to-decode handoff, `@state_import` and per-slot batching all worked without new code. The real-IREE handoff test is what confirms that the reuse is correct rather than assumed.

## 6. Further Learning

### Related PRs/Issues

- Issue #4200: short-conv mixer and the three families (this PR).
- Epic #4202: OpenXLA family coverage.
- PR #4222: MoE family readers and the shared router and bank this PR maps both MoE variants onto.
- PR #4223, #4231, #4232: merged into the branch at `cabc12e7c`; all four checkpoints were rerun on the merged head.
- ml-explore/mlx-lm#1354: the `Lfm2MoeSparseMoeBlock` routing reference.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 44 |
| Lines added | +9,314 (6,782 are the three golden fixtures) |
| Lines deleted | -99 |
| Tests added | 12 in `emitter/short_conv_tests.rs`, 4 in `hybrid_layers`, `dequantize_affine_stacked_f32_concatenates_expert_slabs`, the LFM2 name in `whole_graph_shape_tests`, 3 golden fixtures, `tests/xla_short_conv_single_seq.rs` (real IREE, ignored by default) |

### Changes by Category

| Category | Summary |
|----------|---------|
| Mixer | `MixerKind::ShortConv`, `ssm_short_conv.rs`, conv-tail state split and join |
| Readers | `lfm2_config.rs`, `granite_hybrid_from_json`, `moe_families_hybrid.rs` |
| Spec crate | `mlxcel_model_spec::hybrid_layers` |
| Loader | `StoredRows` / `QuantRawRows` row bands, F32 affine metadata for every Dense family, `.conv.conv.weight` reshape |
| Validation | `short_conv_checkpoint.rs`, Granite layout and per-module quant width in the Mamba2 validator |
| Oracle | mlx-lm to transformers remap for the three families |
| Documentation | `docs/supported-models.md`, mlxcel-xla README section, env-var allowlist |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `a04b9b53e` | feat | short-conv mixer for LFM2, LFM2-MoE and GraniteMoeHybrid |
| `fbca24622` | update | oracle remaps and docs for the short-conv hybrids |
| `8ffc3855e` | fix | widen F32 affine scales and biases for every family |
| `2a96ab6d4` | update | LFM2 and GraniteMoeHybrid on the OpenXLA backend (docs) |
| `0250fb7bd` | merge | merge origin/main |
| `975473ce7` | test | real-IREE short-conv prefill to decode handoff |
| `7d5b8113b` | fix | use the transformers dt limit for GraniteMoeHybrid |
| `e2b62d7c3` | fix | keep Kimi Linear short convs out of the LFM2 conv reshape |
| `be7314aa4` | merge | merge origin/main (at `cabc12e7c`) |
| `e4c469d63` | fix | allowlist the hybrid family golden freeze variable |
| `9bb7a778f` | test | cover the GraniteMoeHybrid checkpoint checks |

## 8. Follow-up Actions

### Required

- [ ] MLX GraniteMoeHybrid `dt` floor: the MLX model clamps `dt` at 0.001 (mlx-lm), while HF and now OpenXLA do not. Granite 4.0-H has heads well below the floor (section 3.5), so the MLX path deviates from HF on the same checkpoints and the two mlxcel backends can disagree. Deciding which default MLX should follow needs its own parity run; its `time_step_limit_defaults_to_ssm_update_default` test pins the current value.
- [ ] LFM2-8B packed path: lfm2-8b-a1b-4bit stores F32 affine metadata, and `packed_scale_dtype` resolves only F16 and BF16, so the model loads fully dequantized to f32. Teaching the packed path F32 metadata (or narrowing it to F16 at load when exact enough) would keep the 4-bit bank resident.
- [ ] CI coverage of iree-gated tests: `whole_graph_shape_tests` (which holds the Kimi Linear and LFM2 conv layout assertions) compiles only with the `iree` feature and does not run in CI, and `tests/xla_short_conv_single_seq.rs` is `#[ignore]` behind `xla-iree,test-utils`. The Kimi Linear regression in section 3.6 was caught by review, not by a test that runs.

### Monitoring Required

- LFM2-MoE renormalization epsilon: the shared sigmoid router guards the top-k sum with `1e-20`, the reference adds `1e-6`. With `num_experts_per_tok` sigmoid scores the sum is far above both, so the weights differ by a relative `1e-6 / sum`; the gates pass. It would matter only for a config whose selected scores sum near zero.

### Future Improvements

- `ShortConvConfig::validate` could check `3 * channels` and `(K - 1) * channels` for overflow, as `SsmConfig::validate` does, instead of relying on the checkpoint cross-check running first.
- `granite_hybrid_moe` could share the `granitemoe` field reader.
- The `lfm2_attention_layers` doc comment should say that `layer_types` entries other than `conv` and `full_attention` are refused.

## Appendix

### A. Test Results

From the PR body, on the merged tree:

- `cargo test -p mlxcel-xla --profile test-fast --lib emitter`: 461 passed; `--lib validation`: 19; `--lib weights`: 55; `emitter::short_conv_tests`: 12; `cargo test -p mlxcel-model-spec`: 85.
- `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests -- -D warnings` and the same with `--release --features iree`: clean. `cargo fmt --all --check`: clean.
- Nemotron-H, Mamba2 (`mamba-tiny`), Jamba and every other registered golden: byte-identical.
- `tests/xla_short_conv_single_seq.rs` on real IREE (CUDA): passes.

Real checkpoints on GB10, `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, release `cuda,xla-iree`, HF fp32 oracles from transformers 5.12.1 over 40 greedy tokens, prebuilt binaries under `gpu-lock`. Gate 1 is `xla_oracle_check` (token-exact); gate 2 is `xla_batch_bench --batch 4 --requests 8 --maxcap 24` (every batched request equals its single-sequence output).

| Checkpoint | Gate 1 | Gate 2 | `mlxcel generate` | `mlxcel serve` |
|---|---|---|---|---|
| lfm2-350m-8bit | PASS | PASS | coherent | coherent, 2 concurrent requests |
| lfm2-8b-a1b-4bit | PASS | PASS | coherent | coherent, 2 concurrent requests |
| granite-4.0-h-350m-4bit | PASS on three prompts | PASS | coherent | coherent, 2 concurrent requests |
| granite-4.0-h-tiny-4bit | PASS on two prompts | PASS | coherent | coherent, 2 concurrent requests |

The Granite prompts beyond the default are "In computer science, a linked list is" (both checkpoints) and "The history of the Roman Empire began" (350m). After merging main at `cabc12e7c`, both gates were rerun and pass on all four checkpoints with the default prompt, `mlxcel generate` is coherent on all four, and `mlxcel serve` answers two concurrent chat requests coherently on lfm2-8b-a1b-4bit and granite-4.0-h-tiny-4bit.

### B. Checkpoint facts gathered for this report

Read from the local safetensors headers (no GPU work):

| Checkpoint | `.scales` dtype | heads with `softplus(dt_bias) < 0.001` | min `softplus(dt_bias)` |
|---|---|---|---|
| lfm2-350m-8bit | BF16 (93 tensors) | n/a | n/a |
| lfm2-8b-a1b-4bit | F32 (155 tensors) | n/a | n/a |
| granite-4.0-h-350m-4bit | BF16 | 23 of 1344 | 4.2e-7 |
| granite-4.0-h-tiny-4bit | BF16 | 69 of 1728 | 4.3e-11 |

The PR body says "the LFM2 MLX conversions store them as F32"; among the local checkpoints only the LFM2-MoE conversion does, which matches the wording of commit `8ffc3855e`.
