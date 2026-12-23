# Technical Report: PR #4231 - MLA with MoE on the OpenXLA standard decoder path

**Date**: 2026-12-22
**Status**: Complete, report recorded before merge (closes #4197, part of epic #4202)
**Languages**: Rust (shared spec crate, OpenXLA emitter and loader, MLX model and loader code), MLIR goldens
**Risk Level**: Medium (four families become servable on OpenXLA; Youtu-VL and Kimi-Linear move onto the shared reader with byte-identical goldens; two MLX call sites now read the shared spec rules)

## Executive Summary

Before this PR the OpenXLA emitter served multi-head latent attention (MLA) only for Youtu-VL and Kimi-Linear, and refused DeepSeek-V2, DeepSeek-V3, GLM-4.7-Flash (`glm4_moe_lite`) and MiniCPM3 by family name. The PR makes MLA one attention variant of the standard decoder. One shared reader (`src/lib/mlxcel-xla/src/emitter/mla_config.rs`) parses the MLA dimensions, rope convention and softmax scale for all five standard-decoder MLA families, the loader picks the latent-expansion layout from the checkpoint's tensor names, and the MoE FFN after the attention is the shared MoE primitive with two DeepSeek routers.

Three real checkpoints run on GB10 through `MLXCEL_BACKEND=xla`: minicpm3-4b-4bit on all 62 layers, and deepseek-v2-lite-chat-4bit-mlx and glm-4.7-flash-4bit, whose oracle gates ran on 4-layer truncations. All three answer the probe prompt correctly through `mlxcel generate` and `mlxcel serve`, and pass both execution gates of `scripts/xla/validate_arch.sh` against an HF fp32 oracle. The backend-neutral rules (the kv layout choice, the YaRN softmax multiplier, the latent norm epsilon) live in a new `mlxcel_model_spec::mla` module.

## 1. Problem Statement

### 1.1 Background

Epic #4202 widens OpenXLA family coverage to what the MLX backend already serves. MLA (DeepSeek-V2 lineage) compresses keys and values into one normalized latent per token plus a small rotary sub-head, then expands the latent to per-head keys and values with a learned projection. The families that use it differ in small ways: whether the query has its own LoRA bottleneck, how the checkpoint stores the expansion, which RoPE layout applies, and whether YaRN scaling also corrects the softmax scale.

### 1.2 Existing Issues

- **Refusal by name**: `deepseek_v2`, `deepseek_v3`, `glm4_moe_lite` and `minicpm3` failed at config parse ("latent attention", "#4197", or a MiniCPM3-specific refusal), so none could run under `MLXCEL_BACKEND=xla`.
- **Per-family MLA parsing**: Youtu-VL and Kimi-Linear each built `MlaConfig` themselves. `q_lora_rank` was a `usize` in which Kimi-Linear's `0` meant "no q LoRA".
- **Two checkpoint layouts, one rule written twice**: Hugging Face checkpoints ship a fused `kv_b_proj`; mlx-lm conversions of GLM-4.7-Flash and Kimi-Linear ship the per-head `embed_q` / `unembed_out` pair. The MLX loader (`mlxcel_core::mla::decompose_kv_b_proj`) encoded the choice inline, and the OpenXLA loader had no equivalent.
- **YaRN softmax correction**: DeepSeek multiplies the softmax scale by `mscale(factor, mscale_all_dim)^2`. The formula existed only as inline f32 arithmetic in the MLX DeepSeek-V3 model.

### 1.3 Risk Assessment

| Risk | Impact | Likelihood |
|------|--------|------------|
| Youtu-VL or Kimi-Linear graphs change while moving onto the shared reader | High | Low (16 Youtu-VL graphs byte-identical, Kimi-Linear goldens unchanged) |
| Emitter argument order and loader tensor list disagree for one of the four layouts | High | Low (paired-by-position tests over all four layouts and three graph kinds) |
| YaRN mscale applied twice or not at all | High | Medium without a reference check (the transformers 5.12 class omits it, section 3.4) |
| A routing variant the graph does not compute is served silently | High | Low (refused by name) |

## 2. Technical Review

### 2.1 Security

The finalization commit (`473f20310`) adds three refusals at parse time, each naming the family:

| Input | After |
|-------|-------|
| MiniCPM3 with a derived `v_head_dim` (`hidden / heads`) of zero | refused |
| MiniCPM3 `rope_theta` present but not numeric | refused instead of silently defaulting to 10000 |
| YaRN softmax multiplier not finite as f32 | refused (`mla_attention`) |

`parse_mla` already refuses missing, zero or negative MLA dimensions and an odd `qk_rope_head_dim`, and `mla_attention` refuses `attention_bias = true`. The implementation and security reviews found no CRITICAL or HIGH issue. The sums and products of MLA dimensions (`q_head_dim`, `cache_dim`, `n_heads * q_head_dim`) are still unchecked; see section 8.

### 2.2 Performance

No throughput was measured. Two properties matter for later work:

- MLA configs keep f32 resident weights; only the routed expert bank stays packed as stored. MiniCPM3 is dense, so its MLP is also f32 under this pin.
- `emit_mla_attention` (`src/lib/mlxcel-xla/src/emitter/model.rs`) expands the whole latent cache slab (`context_capacity` rows) to per-head keys and values on every decode step. Its cost grows with context capacity rather than with the tokens actually cached; see section 8.

Resident weights on this path, from the checkpoint headers (non-expert tensors dequantized to f32, routed experts packed):

| Checkpoint | f32 | packed experts | total |
|---|---|---|---|
| minicpm3-4b-4bit | 15.88 GiB (MLA 3.12, embed and head 1.40, MLP and norms 11.35) | none | 15.88 GiB |
| deepseek-v2-lite-chat-4bit-mlx | 4.89 GiB (MLA 1.38) | 7.54 GiB | 12.43 GiB |
| glm-4.7-flash-4bit | 8.05 GiB (MLA 3.81) | 14.55 GiB | 22.60 GiB |

### 2.3 Compatibility & Dependencies

- **Breaking changes**: none at the API level. `MlaConfig.q_lora_rank` is now `Option<usize>` (crate-internal); Kimi-Linear's `0` sentinel became `None`.
- **MLX behavior**: unchanged. `decompose_kv_b_proj` and DeepSeek-V3 `get_attention_scale` now call the spec crate with the same arithmetic: the f64 mscale is narrowed to f32 at the same point as before.
- **Documentation**: `docs/supported-models.md` lists the MLA families on OpenXLA (alpha), and the mlxcel-xla README gains an "MLA on the standard decoder" section.
- **CI**: `MLXCEL_FREEZE_MLA_FAMILIES` is added to the env-var documentation allowlist (`7e8e30546`).
- **New dependencies**: none.

### 2.4 Code Quality

- `mla_config.rs` (232 lines) holds `parse_mla`, `mla_attention` and `adopt_kv_layout`; `mla_config_tests.rs` adds 14 test functions (the PR body counts 19 cases).
- `deepseek_v2_moe` joins `moe_families.rs` next to the existing `deepseek_sigmoid_moe`.
- MiniCPM3 reuses `dense_family_readers::minicpm_scalars`, extracted from the dense `minicpm` row during the merge with #4223, so both MiniCPM generations compute `scale_emb`, `scale_depth / sqrt(n_layers)` and `hidden / dim_model_base` in one place.

## 3. Technical Decisions

### 3.1 One shared MLA reader for five families

**Context:** Youtu-VL, DeepSeek-V2, DeepSeek-V3, GLM-4.7-Flash and MiniCPM3 share the attention but differ in a few switches.

**Decision:** one match arm in `Config::from_json` covers `youtu_vl | deepseek_v2 | deepseek_v3 | glm4_moe_lite | minicpm3` and calls `mla_attention(v, family, rope)`. The only per-family inputs are the rope convention and a few defaults:

| Family | RoPE | Notes |
|---|---|---|
| deepseek_v2 | `MlaRope::Interleaved` (remote complex rotary) | untied |
| deepseek_v3, glm4_moe_lite, youtu_vl | `MlaRope::InterleaveFlag` (`rope_interleave`, default on) | DeepSeek-V3 and GLM untied |
| minicpm3 | `MlaRope::HalfSplit` (LongRoPE) | `minicpm_scalars`, `rope_theta` default 10000, tied by default, `v_head_dim = hidden / heads` |

`parse_mla` returns `Ok(None)` without `kv_lora_rank`, so a config that lacks MLA dimensions is reported as "missing `kv_lora_rank`" rather than as an unsupported family. A `q_lora_rank` of `null` or absent selects the direct `q_proj` (DeepSeek-V2-Lite). Kimi-Linear keeps its own reader, sets `kv_layout: Split` and `fixed_latent_eps: false`, and shares `MlaConfig` and the emitter.

### 3.2 Pick the kv layout from tensor names, not from the family

**Context:** the same family can arrive in either layout depending on the converter (HF `kv_b_proj` versus mlx-lm's `embed_q` / `unembed_out`).

**Decision:** `mlxcel_model_spec::mla::kv_layout(prefix, has)` returns `Split` when `embed_q` exists, `Fused` when `kv_b_proj` exists, and `None` otherwise. `embed_q` wins because the MLX loader leaves an already-split prefix alone. `adopt_kv_layout` reads the safetensors header once, applies the rule to every attention layer, and refuses by name a layer with neither tensor, an `embed_q` without `unembed_out`, or a checkpoint that mixes the two layouts. The MLX `decompose_kv_b_proj` early return calls the same function, so the two loaders cannot disagree on which layout a checkpoint has.

**Weight order:** `weights::push_mla_attention_specs` lists `q_a_proj`, `q_a_layernorm`, `q_b_proj` (or `q_proj`), `kv_a_proj_with_mqa`, `kv_a_layernorm`, then `kv_b_proj` or `embed_q` and `unembed_out`, then `o_proj`. The emitter takes its arguments in that order. Tests pair the emitter arguments with the loader list by position for all four (q LoRA or direct q) x (fused or split) layouts across prefill, decode and ragged decode.

### 3.3 MoE routing on existing primitives

**Decision:** DeepSeek-V3 and GLM-4.7-Flash read the grouped sigmoid router already used for `glm4_moe` and `dots1` (`deepseek_sigmoid_moe`). DeepSeek-V2 gets `deepseek_v2_moe`: softmax scores, top-k, `greedy`, the first `first_k_dense_replace` layers dense, and `n_shared_experts` as one ungated SwiGLU. With `norm_topk_prob` and `top_k > 1` the picks are renormalized and not scaled; otherwise they are scaled by `routed_scaling_factor`, matching the remote-code `MoEGate`.

**Refused by name:** `group_limited_greedy` that drops groups (`topk_group < n_group`), because the shared softmax router has no per-group expert mask; `group_limited_greedy` that keeps every group is accepted, since it equals `greedy`. Also refused: `noaux_tc` or any other `topk_method`, a non-softmax `scoring_func`, and `moe_layer_freq` other than 1.

**Consequence:** full DeepSeek-V2 (which limits groups) stays refused; DeepSeek-V2-Lite (`greedy`, `n_group = 1`) is served.

### 3.4 Apply the YaRN softmax correction once

**Context:** DeepSeek YaRN does two things: it scales cos/sin by an `attention_factor` (the ratio of two mscales) and multiplies the softmax scale by `mscale(factor, mscale_all_dim)^2`. Applying either twice, or dropping the second, changes outputs.

**Decision:** `softmax_mscale(mscale_all_dim, factor)` returns `0.1 * mscale_all_dim * ln(factor) + 1` in f64 when `mscale_all_dim > 0` and `factor > 1`, else `None`. The OpenXLA attention multiplier is `q_head_dim^-0.5 * m^2`; the rotary `attention_factor` stays the mscale ratio. The MLX DeepSeek-V3 `get_attention_scale` now calls the same function and narrows to f32 at the same point.

**Evidence:** transformers 5.12's native `DeepseekV2Attention` omits the `m^2` factor that the checkpoint's own `modeling_deepseek.py` and MLX apply. Without it the HF stream departs from the remote-code reference at the third token (`[86521, 70640, 6939, ...]` versus `[86521, 70640, 3227, ...]`), so the oracle wrapper restores it (section 5.2).

### 3.5 Latent norms use the reference eps, not `rms_norm_eps`

**Context:** the DeepSeek-style references construct `q_a_layernorm` and `kv_a_layernorm` without an eps, so they use the RMSNorm default 1e-6 whatever `rms_norm_eps` says. GLM-4.7-Flash and MiniCPM3 set `rms_norm_eps = 1e-5`.

**Decision:** `LATENT_NORM_EPS = 1e-6` in the spec crate, applied when `fixed_latent_eps` is set (every family except Kimi-Linear, which keeps its model eps). When the model eps already equals 1e-6 the emitter reuses the shared constant, so DeepSeek-V2/V3 graphs gain no extra constant. Unlike `kv_layout` and `softmax_mscale`, this constant is not yet read by MLX code; see section 8.

## 4. Implementation Details

### 4.1 Architecture Changes

```
[Before]
config.json -> Config::from_json
   youtu_vl      -> own MLA parse
   kimi_linear   -> own MLA parse (q_lora_rank = 0 sentinel)
   deepseek_v2 / deepseek_v3 / glm4_moe_lite / minicpm3 -> refused by name

[After]
config.json -> Config::from_json
   youtu_vl | deepseek_v2 | deepseek_v3 | glm4_moe_lite | minicpm3
       -> mla_config::mla_attention(v, family, MlaRope)   (parse_mla + rope + softmax_mscale)
       -> moe: deepseek_v2_moe | deepseek_sigmoid_moe | none (minicpm3)
   kimi_linear -> own reader, MlaConfig { q_lora_rank: None, kv_layout: Split }
Config::from_json(model_dir) -> mla_config::adopt_kv_layout (safetensors header, spec::mla::kv_layout)
weights::push_mla_attention_specs  <->  model::emit_mla_attention  (same order)

mlxcel_model_spec::mla { kv_layout, softmax_mscale, LATENT_NORM_EPS }
   read by: OpenXLA config, loader, emitter
            MLX decompose_kv_b_proj (kv_layout), DeepSeek-V3 get_attention_scale (softmax_mscale)
```

### 4.2 Golden

`src/lib/mlxcel-xla/assets/deepseek-v3-tiny/` is a synthetic DeepSeek-V3 config (q LoRA, YaRN with the mscale correction, a leading dense layer, grouped sigmoid routing with a shared expert), registered in `validation_moe_families.rs` and frozen under `MLXCEL_FREEZE_MLA_FAMILIES=1` (`freeze_mla_family_goldens`). It fails on main, where the config is refused with "deepseek_v3 ... #4197". DeepSeek-V3 is too large to prove on a real checkpoint here; it shares its MLA and routing readers with GLM-4.7-Flash, which is proven.

### 4.3 Changed test expectations

These asserted the refusal this PR removes; only the asserted value changed:

- `emitter::config::tests::rejects_out_of_scope_dense_deltas`: the `glm4_moe_lite` case expects `kv_lora_rank` (a config without MLA dimensions) instead of `model_type`.
- `emitter::moe_families_tests::refused_moe_configs_fail_fast_by_name`: the `deepseek_v3` row expects `kv_lora_rank` instead of `#4197`.
- `emitter::tests::from_json_defers_unsupported_moe_families`: the DeepSeek rows expect `kv_lora_rank` instead of "latent attention".
- `emitter::tests::from_json_rejects_minicpm3_mla` is renamed `from_json_rejects_minicpm3_without_mla_dims` and expects `minicpm3` and `kv_lora_rank`.
- `emitter::kimi_linear_tests::kimi_linear_schedule_state_and_moe`: `mla.q_lora_rank` is asserted `None` instead of `0` (type change).

## 5. Learning Points

### 5.1 Let the checkpoint decide its own layout

The kv layout depends on the converter, not the architecture. Reading it from tensor names, with one rule both loaders call, removes a whole class of "right family, wrong converter" load failures and keeps the MLX and OpenXLA loaders consistent.

### 5.2 An oracle needs checking against the original remote code

The gates compare against `spike/openxla/oracle_continuation.py` (transformers 5.12). Two corrections were needed before that oracle could serve as the reference:

- A wrapper folds mlx-lm's split `embed_q` / `unembed_out` back into the HF `kv_b_proj` (the inverse of `decompose_kv_b_proj`).
- For DeepSeek-V2, the wrapper restores the YaRN `mscale^2` softmax factor that transformers 5.12 omits (section 3.4).
- transformers 5.12 has no MiniCPM3 class. The MiniCPM3 oracle uses the native class from transformers 5.20.1 with one patch: 5.20.1 reads `rope_parameters["factor"]`, which a LongRoPE config lacks. The value only matters with `mscale_all_dim`, which MiniCPM3-4B does not set, so it defaults to 1.0.

Without these, a token-exact gate would have certified a graph against the wrong reference.

### 5.3 Truncated checkpoints for oracle gates

The f32 oracles of the full DeepSeek-V2-Lite and GLM-4.7-Flash do not fit host memory. Their gates ran on the first 4 layers, with quantized tensors copied as stored. Each truncation keeps one dense layer and three MoE layers, so both the dense and routed paths are exercised. Full-depth runs of `generate` and `serve` cover the remaining layers, but without a token-exact reference.

## 6. Further Learning

### Related PRs/Issues

- Issue #4197: MLA with MoE on the standard decoder (this PR).
- Epic #4202: OpenXLA family coverage.
- PR #4223: dense family table; the merge moves the MiniCPM scalars into `dense_family_readers::minicpm_scalars` and drops the old MiniCPM3 refusal.
- PR #4222: MoE family readers whose `deepseek_sigmoid_moe` this PR reuses.

## 7. Change Summary

### Statistics

| Item | Value |
|------|-------|
| Files changed | 25 |
| Lines added | +5211 (about 3,900 are the `deepseek-v3-tiny` MLIR goldens and config) |
| Lines deleted | -155 |
| Tests added | 14 test functions in `mla_config_tests`, 2 in the spec `mla` module, 1 new golden fixture |

### Changes by Category

| Category | Summary |
|----------|---------|
| Architecture | shared `mla_config` reader, `mlxcel_model_spec::mla` |
| New families | deepseek_v2 (Lite), deepseek_v3, glm4_moe_lite, minicpm3 on OpenXLA |
| Routing | `deepseek_v2_moe`; `deepseek_sigmoid_moe` reused for V3 and GLM-4.7-Flash |
| Loader | `adopt_kv_layout`, fused and split expansion specs |
| Security | named refusals for degenerate MiniCPM3 and YaRN values |
| Documentation | `docs/supported-models.md`, mlxcel-xla README |

### Related Commits

| Hash | Type | Message |
|------|------|---------|
| `40eb6673e` | feat | MLA with MoE on the standard decoder path |
| `cccf329aa` | merge | merge origin/main (#4223 dense family table) |
| `7e8e30546` | fix | allowlist the MLA family golden freeze variable |
| `473f20310` | fix | refuse degenerate MLA config values on the XLA path |

## 8. Follow-up Actions

### Required

- [ ] MLX `deepseek_v2` routing: the MLX `MoEGate` always multiplies the top-k scores by `routed_scaling_factor` and ignores `norm_topk_prob`. The OpenXLA router and the remote-code reference renormalize instead when `norm_topk_prob` is true and `top_k > 1`. DeepSeek-V2-Lite (`norm_topk_prob = false`, `routed_scaling_factor = 1.0`) is unaffected; a config with `norm_topk_prob = true` would route differently on the two backends.
- [ ] MLX `glm4_moe_lite` latent norm eps: the MLX model builds `q_a_layernorm` and `kv_a_layernorm` with `rms_norm_eps` (1e-5 on glm-4.7-flash), while HF uses 1e-6. The OpenXLA path follows HF through `LATENT_NORM_EPS`; the MLX model should read the same constant.
- [ ] MLA dimension overflow: `q_head_dim`, `cache_dim` and the products with the head count are plain `usize` arithmetic. A hostile `config.json` with huge dimensions should be refused at parse time with checked arithmetic, as the OLMo reader from #4223 does for `d_model * mlp_ratio`.

### Future Improvements

- Decode cost: `emit_mla_attention` expands the whole `context_capacity` latent slab through `embed_q` / `unembed_out` (or `kv_b_proj`) on every decode step. Weight absorption (folding the key expansion into the query and the value expansion into `o_proj`, so attention runs directly on the latent) would avoid this per-step expansion. It would change the emitted graphs and needs goldens refrozen deliberately.
- MLX `deepseek_v2` keeps its own f32 mscale arithmetic; moving it to `softmax_mscale` (f64) could move an ulp, so it was left alone.

## Appendix

### A. Test Results

Unit and lint (from the PR body):

- `cargo test -p mlxcel-xla --profile test-fast mla` (the issue's acceptance command): 17 passed.
- With `--lib` and `validation:: emitter::kimi emitter::moe_families emitter::tests emitter::config emitter::rope`: 138 passed.
- `cargo test -p mlxcel-model-spec`: pass. `cargo clippy -p mlxcel-xla -p mlxcel-model-spec --lib --tests -- -D warnings`: clean.
- Youtu-VL: 16 graphs (synthetic and real config; OutIn and InOut; decode, decode f16, prefill, ragged 4) dumped before and after the change are byte-identical (`sha256sum -c` 16/16). Kimi-Linear and every other registered golden pass unchanged.

Real checkpoints on GB10, IREE CUDA (`--release --features cuda,xla-iree`), `MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=cuda`, greedy, prompt "What is the capital of France? Answer in one sentence.":

| Checkpoint | `mlxcel generate` | `mlxcel serve` |
|---|---|---|
| minicpm3-4b-4bit | "The capital of France is Paris." (7 tokens, EOS) | same, `stop` |
| deepseek-v2-lite-chat-4bit-mlx | "The capital of France is Paris." (7 tokens, EOS) | same, `stop` |
| glm-4.7-flash-4bit | 110 tokens of reasoning, `</think>`, then "The capital of France is Paris." | same, `stop`; streamed request token-identical |

`scripts/xla/validate_arch.sh --device cuda --skip-structural --oracle <json>` (gate 1 token-exact against the HF fp32 oracle over 40 tokens; gate 2 serve reference-exact, B_max 4, 8 requests):

| Checkpoint | gate 1 | gate 2 |
|---|---|---|
| minicpm3-4b-4bit (full, 62 layers) | PASS | PASS |
| deepseek-v2-lite-chat-4bit-mlx (layers 0-3) | PASS | PASS |
| glm-4.7-flash-4bit (layers 0-3) | PASS | PASS |

After merging main (#4223) the branch was rebuilt and `mlxcel generate` gave identical greedy token ids on all three checkpoints. The first GLM-4.7-Flash serve request exceeded the smoke script's 400 s curl bound; it completed with a 1500 s bound.
