# PR #4297 - Settle config semantics that differ between backends

**Date**: 2026-12-23

**Status**: Complete, report recorded before merge (closes #4245, part of epic #4242)

**Languages**: Rust (mlxcel-model-spec, mlxcel-core, mlxcel-xla, MLX models), Markdown (supported models)

**Risk Level**: Medium (changes MLX and OpenXLA output or load behavior for several families)

## Executive Summary

The MLX models, the OpenXLA readers and transformers read eight config semantics differently. This PR settles all eight and moves shared facts to `mlxcel-model-spec` or, for `rope_parameters`, `mlxcel-core`, so both backends read one definition.

Where the checkpoint ships modeling code, that code decides. The others follow the transformers implementation. Item 6 reverses the "flat key wins" rule of #2448, GLM-4.5 did not load on MLX before this PR, and a malformed `time_step_limit` is now an error.

## 1. Problem Statement

When the two mlxcel backends read the same config differently, an MLX-vs-OpenXLA difference can come from the config reading and not from the kernels, which makes parity checks ambiguous. transformers is a reference and can be wrong too: it omits the DeepSeek-V2 YaRN `mscale²` that the shipped modeling code applies.

## 2. The Eight Decisions

| # | Settled behavior | Reference that decided it | Side that was wrong |
|---|---|---|---|
| 1 | GLM-4.5 RoPE is half-split | `Glm4MoeAttention.rotate_half`, mlx-lm, vLLM, SGLang | MLX |
| 2 | DeepSeek-V2 divides the picks by their sum or scales them, never both | Shipped `MoEGate.forward` | MLX |
| 3 | GLM-4.7-Flash latent norms use a fixed 1e-6 | transformers `Glm4MoeLiteRMSNorm(q_lora_rank)` | MLX |
| 4 | GraniteMoeHybrid does not clamp `dt` by default | `GraniteMoeHybridConfig`, `mamba_ssm` | MLX |
| 5 | Llama 4 reads its layer schedule and q/k norm eps from the config | Meta `model.py`, HF | MLX |
| 6 | `rope_parameters` values win over flat keys | transformers 5 `convert_rope_params_to_dict` | Both |
| 7 | LFM2-MoE renormalizes by `sum + 1e-6` | HF, mlx-lm | OpenXLA |
| 8 | The ERNIE-4.5-MoE correction bias is on every MoE layer or on none, under either of two names | Shipped `modeling_ernie4_5_moe.py`, HF | Both |

### 2.1 GLM-4.5 RoPE layout

MLX rotated adjacent dimension pairs, as GLM-4 does. It now rotates half-split pairs, which OpenXLA already did. The GLM-4.5 repositories ship no modeling code, so transformers is the reference. GLM-4.5 also did not load on MLX at all: the block asked for GLM-4's four norms and failed on the missing `post_self_attn_layernorm`. It now has the two norms the checkpoint ships. A user can now load GLM-4.5 on MLX.

### 2.2 DeepSeek-V2 gate weights

With `norm_topk_prob` and `top_k > 1` the selected scores are divided by their sum and `routed_scaling_factor` is not applied. Otherwise they are only scaled. MLX always scaled and never read `norm_topk_prob`, and so do transformers and mlx-lm; the shipped code wins. A checkpoint that sets `norm_topk_prob: true` with more than one expert per token now gives different MLX output. Other configs are unchanged.

### 2.3 GLM-4.7-Flash latent norm eps

`q_a_layernorm` and `kv_a_layernorm` on MLX took `rms_norm_eps` (1e-5) and now take 1e-6, as OpenXLA and transformers do. mlx-lm and vLLM pass the config eps to these norms. A GLM-4.7-Flash user on MLX sees slightly different logits.

### 2.4 GraniteMoeHybrid `dt` clamp

A config without `time_step_limit` now means `(0, inf)` on both backends. MLX clamped to `(0.001, 100.0)`, the mlx-lm value; OpenXLA already did not clamp, so the removal in #4237 was right. The repositories ship no modeling code, and the published Granite 4.0-H checkpoints have heads with `softplus(dt_bias)` far below 0.001. A user of these checkpoints on MLX sees changed decay on those heads, and greedy text can differ from earlier releases and from mlx-lm. A config that declares the limit keeps it.

### 2.5 Llama 4 layer schedule and q/k norm eps

MLX hard-coded every fourth layer as NoPE and an L2 norm eps of 1e-6. It now reads `no_rope_layers`, `no_rope_layer_interval`, `layer_types` and `rms_norm_eps`, and refuses an inconsistent schedule at load. Meta's default eps is 1e-5, so a checkpoint with `use_qk_norm` and that eps gives slightly different MLX output. A checkpoint with a non-default schedule now runs that schedule.

### 2.6 `rope_parameters` precedence

This reverses the rule of #2448, under which a flat key won over the nested one. A nested `rope_theta` or `partial_rotary_factor` now replaces the flat value, the order transformers 5 uses. In the shared lift there is one exception, also from transformers: a non-empty legacy `rope_scaling` next to a one-block `rope_parameters` keeps the flat base. A config with differing flat and nested values now runs at the nested value. None of the 284 local configs scanned has such a difference.

The lift now also reaches the OpenXLA GraniteMoeHybrid, RecurrentGemma, Gemma 3n and OLMo readers, a DeepSeek-V4.1 `text_config`, and GLM-OCR. Readers that parse their own block (LFM2, Qwen3-Next on OpenXLA, Mistral4, Jina VLM, EmbeddingGemma2) were changed to prefer the nested value too.

### 2.7 LFM2-MoE renormalization eps

The OpenXLA router added 1e-20 to the denominator and now adds 1e-6 for LFM2-MoE. The eps is a per-family field of `MoeScoring::Sigmoid`, so the other sigmoid-routed families keep 1e-20. An OpenXLA user of LFM2-MoE sees expert weights that differ by about `1e-6 / sum`, relative.

### 2.8 ERNIE-4.5-MoE correction bias

Both backends now use one probe and one alias list. The accepted names are `e_score_correction_bias` and `moe_statics.e_score_correction_bias`, and the shape is `[E]` or `[1, E]`. MLX used a zero bias on any layer that lacked one, so a partial set loaded; it is now refused. OpenXLA looked only for the published name, so a conversion with the flattened name routed on plain scores; it now uses the bias. Conversions without the bias, such as those from mlx-community, behave as before.

## 3. Behavior Changes to Note

- Item 6 reverses the flat-key-wins choice of #2448.
- A malformed `time_step_limit` is now an error. On Mamba2, a short array or a non-numeric upper bound used to mean "no clamp". GraniteMoeHybrid already refused a malformed pair on both backends; on MLX it now also accepts `null`, `"Infinity"` and the `__float__` tag as written by transformers.
- A Llama 4 schedule that does not match the layer count, and an ERNIE-4.5-MoE checkpoint with the bias on only some MoE layers, are refused at load on MLX.

## 4. Verification

As recorded in the PR body. Greedy, 32 tokens on "The capital of France is", MLX against OpenXLA on CUDA, 4-bit checkpoints.

| Checkpoint | Result | Top-two margin at the split |
|---|---|---|
| granite-4.0-h-350m, granite-4.0-h-tiny, lfm2-8b-a1b, deepseek-v2-lite, llama-4-scout | Identical | none |
| ernie-4.5-21b-a3b | Splits | 0 (MLX top two 16.0 / 16.0) |
| glm-4.7-flash | Splits | 0 (126.0 / 126.0) |
| glm-4.5-air | Splits | 0.125 (one bf16 step) |

The first two splits are at exact ties. The GLM-4.5-Air margin of 0.125 is above the 0.05 near-tie threshold, so it does not count as a near-tie under that criterion. The PR body records no further explanation for it.

OpenXLA is token-exact against the HF f32 oracle on both Granite checkpoints and LFM2. DeepSeek-V2-Lite in f32 does not fit in memory, so only its first 8 layers were compared: exact once the oracle applies the `mscale²` of the shipped modeling code, which the native transformers port leaves out.

| Perplexity over 20,480 tokens | Before | After |
|---|---|---|
| GLM-4.7-Flash | 32.83 | 32.88 |
| Granite tiny | 31.75 | 31.26 |

These differences are small, and GLM-4.7-Flash is slightly worse after the change. They do not decide items 3 and 4, which rest on the reference code.

**Changed test expectations** (each asserted the behavior an item changes):

- Item 4: `granite_hybrid_time_step_limit_defaults_to_no_clamp`.
- Item 6: `nested_values_replace_flat_ones`, `every_flat_rope_theta_config_lifts_rope_parameters_and_nested_wins`, `granite_nested_rope_theta_wins_over_the_flat_one`, `nested_rope_theta_wins_over_the_flat_one` (Qwen3), `rope_parameters_base_wins_over_flat_rope_theta` (Mage-VL), `lfm2_rope_theta_reads_the_nested_rope_parameters_layout`.
- Item 7: the `lfm2-moe-tiny` golden, where only the epsilon constant differs.

## 5. Not Fixed and Limits

- MLX DeepSeek-V2 ignores `topk_method: group_limited_greedy`.
- `mistral4.rs` and `longcat_flash_ngram.rs` use the config epsilon for MLA latent norms where the HF default is 1e-6.
- MLX Llama 4 ignores `moe_layers` and panics on `interleave_moe_layer_step: 0`.
- The GLM-4.5-Air split is not settled as a near-tie (see section 4).
- DeepSeek-V2-Lite was compared with HF on its first 8 layers only.

## 6. Change Summary

| Item | Value |
|---|---|
| Files changed | 58 (without this report) |
| Lines added | +1271 |
| Lines deleted | -340 |

| Hash | Type | Message |
|---|---|---|
| `c98552105` | fix | settle config semantics that differ between MLX, XLA and HF |
| `854c01077` | fix | take the runtime config in the ERNIE bias shape hook |
| `fe3b87035` | fix | lift nested RoPE bases in the remaining readers |
| `96fad25e4` | test | qualify the json macro in the DeepSeek-V4.1 test |
| `b66c5bf9c` | merge | origin/main |
