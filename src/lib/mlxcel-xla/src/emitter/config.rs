// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Emitter config for the dense architectures the OpenXLA backend serves.
//! The hard-coded [`Config::llama_3_2_1b`] matches spike/openxla/model_jax.py;
//! [`Config::from_json`] reads the same shape from a checkpoint's `config.json`.
//!
//! The config carries orthogonal architecture switches the emitter branches on,
//! so a new dense family is a combination of flags rather than a new code path:
//! the RoPE kind (llama3 vs plain, plus an optional per-layer local base for
//! Gemma3, an interleaved layout and a partial width for Cohere / StableLM),
//! whether q/k/v projections carry a bias (Qwen2), the LM-head tie, MLX
//! quantization, the Gemma embedding scale / `(1+w)` RMSNorm / GeGLU MLP, the
//! per-layer norm placement ([`NormStyle`]), an optional q/k normalization
//! ([`QkNorm`]: per-head for Qwen3 / Gemma3, flat for OLMo2 / OLMo3), the
//! sliding-window schedule (window + pattern period), and a per-layer NoPE mask
//! (SmolLM3). Llama / Qwen2 / Gemma2 keep their exact previous flag combinations,
//! so their emitted graphs are byte-for-byte unchanged.
//!
//! A second dense pack (issue #499) rides the same flags with a config / naming
//! delta and no new emit: Seed-OSS / MiMo (the Qwen2 bias forward), InternLM3
//! (plain / in-context `dynamic` RoPE), and ExaOne 3.x (llama3 RoPE with GPT-2-style
//! tensor names, selected by [`WeightScheme`]). A third pack (issue #498) adds the
//! per-family deltas the shared core needs for the parallel-block and norm-variant
//! families: a mean-subtract LayerNorm (with an optional affine bias), a parallel
//! attention + MLP block (Cohere/Cohere2), interleaved / partial RoPE, a dense
//! (non-gated) MLP (StarCoder2), the o_proj / MLP biases, and the Granite / MiniCPM
//! scalar multipliers, plus the Phi3 fused q/k/v and gate/up projections split at
//! load. Out-of-scope deltas an emit would get wrong (interleaved RoPE where the
//! family is not validated, an unsupported activation, an unimplemented RoPE
//! scaling scheme, MiniCPM3's MLA) are rejected rather than mis-emitted.

use super::builder::ProjectionLayout;
use super::mamba1_config::mamba1_from_json;
use super::moe_families::MoeTensorNames;
use super::moe_packed::{ExpertSlot, PackedExpertSpecs};
use super::prefill_plan::PrefillEntry;
use super::recurrent_config::mamba2_from_json;
pub use super::recurrent_config::{MixerKind, StateElem, StateTensorSpec};
use super::recurrent_gemma_config::recurrent_gemma_from_json;
use mlxcel_model_spec::config::parse_hf_config_json_tracked;
use mlxcel_model_spec::quant::QuantSpec;

/// The largest MoE top-k whose multi-row decode keeps aggressive fusion
/// ([`Config::multi_row_decode_needs_default_fusion`], issue #4196).
pub const FUSED_MULTI_ROW_TOP_K: usize = 6;

/// The largest hidden size whose multi-row decode compiles for Metal with
/// aggressive fusion ([`Config::metal_decode_needs_default_fusion`]).
const METAL_FUSED_EMBED_WIDTH: usize = 4096;

/// The largest odd part of a hidden size (the size with its factors of two
/// removed) for which the same holds.
const METAL_FUSED_EMBED_ODD_PART: usize = 32;

/// The largest number of routed experts for which the same holds at every
/// tested count.
const METAL_FUSED_ROUTER_EXPERTS: usize = 56;

/// The largest buffer, in bytes, that a graph addresses correctly on Metal
/// ([`Config::check_metal_buffers`]).
const METAL_BUFFER_BYTES: u64 = 1 << 32;

/// The same for one stacked expert weight, measured right at 3 GiB and wrong at
/// 3.98.
const METAL_EXPERT_BYTES: u64 = 3 << 30;

/// The attention scores (query heads x capacity x capacity) up to which a
/// one-pass Metal prefill is right at any context capacity. Past it, IREE
/// 3.14.0 computes wrong K, V and logits unless the capacity is a multiple of
/// [`METAL_CAPACITY_MULTIPLE`] ([`Config::check_metal_buffers`]).
const METAL_ANY_CAPACITY_SCORES: u64 = 1 << 27;

/// Multiples of 16 were right in f16 and f32. In f32 a multiple of 8 was too.
const METAL_CAPACITY_MULTIPLE: usize = 16;

/// How the RoPE inverse-frequency table is computed. Every kind shares the
/// `outer(pos, inv_freq)` table build (see [`rope`](super::rope)); they differ
/// in `inv_freq` and in the attention factor that scales the cos/sin tables.
/// A `rope_scaling` block is read into one by
/// [`rope_config`](super::rope_config).
#[derive(Clone, Debug, PartialEq)]
pub enum RopeScaling {
    /// Plain RoPE: `inv_freq[i] = 1 / theta^(2i/head_dim)` (Qwen2, Qwen3, Gemma,
    /// SmolLM3, OLMo2, Cohere, and plain-RoPE Llama without a `rope_scaling` block).
    Plain,
    /// Llama3 RoPE scaling, byte-for-byte with HF `_compute_llama3_parameters`.
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        orig_ctx: usize,
    },
    /// YaRN (OLMo 3.1, DeepSeek-style `mscale` configs, ministral-3's
    /// `rope_parameters`), matching HF `_compute_yarn_parameters`: the
    /// ramp-masked mix of interpolated and extrapolated frequencies, with the
    /// resolved attention factor scaling cos and sin (#4195).
    Yarn {
        factor: f64,
        orig_ctx: f64,
        beta_fast: f64,
        beta_slow: f64,
        /// Floor / ceil the correction band (HF default `true`).
        truncate: bool,
        /// Declared `attention_factor`, else the `mscale` / `mscale_all_dim`
        /// ratio, else `0.1 * ln(factor) + 1`.
        attention_factor: f64,
    },
    /// Phi-3/Phi-4 SuScaled LongRoPE. `factors` / `amplitude` are the long
    /// table and its attention scale. `short` is the table used while the
    /// compiled context capacity fits in `original_max_position_embeddings`;
    /// `None` rotates with the long table at every capacity (Phi4MM, whose
    /// released runtime always materializes the long table, and blocks with no
    /// `short_factor`).
    LongRope {
        factors: Vec<f64>,
        amplitude: f64,
        short: Option<LongRopeShort>,
    },
    /// Proportional partial RoPE (Gemma 4 full-attention layers, mlx-lm
    /// `ProportionalRoPE`, #4199). The table spans the whole head: pair `i`
    /// below `floor(partial_rotary_factor * head_dim / 2)` rotates at
    /// `theta^-(2i / head_dim)`, and every later pair has zero frequency, so
    /// it passes through.
    Proportional { partial_rotary_factor: f64 },
}

/// The short LongRoPE table and the context it covers (#4195).
#[derive(Clone, Debug, PartialEq)]
pub struct LongRopeShort {
    /// `short_factor`, `rotary_width / 2` entries.
    pub factors: Vec<f64>,
    /// The attention scale applied with the short table.
    pub amplitude: f64,
    /// `original_max_position_embeddings`: a capacity above it selects the
    /// long table.
    pub original_max: usize,
}

/// Official Phi4MM request-time LoRA contract.
///
/// The ranks and scales affect graph shapes and numerics, so they are part of
/// the emitted artifact identity rather than mutable serving configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phi4LoraConfig {
    pub speech_rank: usize,
    pub speech_scale: f32,
    pub vision_rank: usize,
    pub vision_scale: f32,
}

/// Per-layer norm placement. The three dense patterns differ in where the
/// RMSNorms sit relative to the attention / MLP sublayers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormStyle {
    /// Llama / Qwen2 / Qwen3 / Gemma1 / SmolLM3 / Cohere / Phi3 / StableLM /
    /// StarCoder2 / Granite: pre-norm. `input_layernorm` normalizes the residual
    /// before attention; `post_attention_layernorm` normalizes it before the MLP.
    /// Two norms per layer, both on the input side.
    Plain,
    /// Gemma2 / Gemma3: pre-norm wrapped by post-norms. `input_layernorm` before
    /// attention, then `post_attention_layernorm` on the attention output before
    /// the residual; `pre_feedforward_layernorm` before the MLP, then
    /// `post_feedforward_layernorm` on the MLP output before the residual. Four
    /// norms per layer.
    GemmaFf,
    /// OLMo2 / OLMo3: reordered (post) norm. No `input_layernorm`; attention and
    /// the MLP consume the raw residual, and `post_attention_layernorm` /
    /// `post_feedforward_layernorm` normalize each sublayer's OUTPUT before its
    /// residual add. Two norms per layer, both on the output side.
    OlmoPost,
}

/// Activation for non-gated feed-forward blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseMlpActivation {
    Gelu,
    Relu2,
}

/// Optional q/k normalization applied to the projected query / key before RoPE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QkNorm {
    /// `true` normalizes each head independently over `head_dim` (Qwen3, Gemma3;
    /// weight shape `[head_dim]`). `false` normalizes the whole flattened
    /// projection over `n_q*head_dim` / `n_kv*head_dim` (OLMo2, OLMo3; weight
    /// shapes `[n_q*head_dim]` / `[n_kv*head_dim]`).
    pub per_head: bool,
    /// `true` uses Gemma's `(1 + weight)` RMSNorm (Gemma3); `false` the raw weight
    /// (Qwen3, OLMo2, OLMo3).
    pub one_plus: bool,
    /// No learned weight: `x * rsqrt(mean(x^2) + eps)` (Llama 4's
    /// `Llama4TextL2Norm`, #4201). The checkpoint then has no `q_norm` /
    /// `k_norm` tensors and `one_plus` is unused.
    pub weightless: bool,
    /// Only the layers that rotate with RoPE normalize q and k (Llama 4
    /// skips its NoPE layers); see [`Config::layer_qk_norm`].
    pub rope_layers_only: bool,
}

/// How the three temporal/height/width frequency sources are assigned to the
/// rotary-frequency columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MropeLayout {
    /// Qwen2/Qwen2.5-VL: contiguous temporal, height, and width sections.
    Chunked,
    /// Qwen3-VL: the existing MLX step-3 axis-selection layout.
    Interleaved,
}

/// Validated multimodal three-axis RoPE configuration.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MropeConfig {
    /// Section widths over the half-rotary frequency dimension, ordered T/H/W.
    pub sections: [usize; 3],
    pub layout: MropeLayout,
}

/// Multi-head latent-attention dimensions, shared by every MLA family on the
/// standard decoder (DeepSeek-V2/V3, GLM-4.7-Flash, MiniCPM3, Youtu-VL) and by
/// Kimi-Linear's attention layers (issue #4197). Parsed by
/// [`parse_mla`](super::mla_config::parse_mla).
///
/// MLA caches one normalized KV latent plus the decoupled rotary key instead of
/// materializing one full K/V pair per attention head. These dimensions and the
/// two weight layouts affect graph signatures and resident cache shapes, so
/// they are part of [`Config`] and therefore the compiled-artifact identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MlaConfig {
    /// The query LoRA rank: `Some` projects q through `q_a_proj`,
    /// `q_a_layernorm` and `q_b_proj`; `None` (`q_lora_rank: null`,
    /// DeepSeek-V2-Lite, Kimi-Linear) through one direct `q_proj`.
    pub q_lora_rank: Option<usize>,
    /// How the checkpoint ships the latent-to-key/value expansion
    /// (`kv_b_proj`, or the per-head `embed_q` / `unembed_out` pair), adopted
    /// from its tensor names by `Config::from_json`.
    pub kv_layout: mlxcel_model_spec::mla::KvLayout,
    /// The latent RMSNorm epsilon: `false` uses `rms_norm_eps` (Kimi-Linear),
    /// `true` the DeepSeek-style references' fixed
    /// [`LATENT_NORM_EPS`](mlxcel_model_spec::mla::LATENT_NORM_EPS).
    pub fixed_latent_eps: bool,
    /// Whether the decode graphs attend over the cached latent instead of
    /// expanding it to per-head keys and values (issue #4251). The loader sets
    /// it from `MLXCEL_XLA_MLA_ABSORB`
    /// ([`mla_absorb_requested`](super::mla_config::mla_absorb_requested)); off
    /// for every parsed config, so the committed goldens stay byte-identical.
    pub absorb_decode: bool,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

impl MlaConfig {
    pub fn q_head_dim(self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn cache_dim(self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }

    /// Refuse a zero width, and any width whose sum or per-head product over
    /// `n_q` query heads the emitter and the loader could not form exactly
    /// (issue #4244). Call it before [`Self::q_head_dim`] or
    /// [`Self::cache_dim`], which add unchecked.
    pub fn validate(self, n_q: usize) -> Result<(), String> {
        let (rank, nope, rope, v) = (
            self.kv_lora_rank,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
        );
        for (name, value) in [
            ("num_attention_heads", n_q),
            ("q_lora_rank", self.q_lora_rank.unwrap_or(1)),
            ("kv_lora_rank", rank),
            ("qk_nope_head_dim", nope),
            ("qk_rope_head_dim", rope),
            ("v_head_dim", v),
        ] {
            if value == 0 {
                return Err(format!("MLA `{name}` must be positive, got 0"));
            }
        }
        // The bound `mlxcel_core::mla::MlaGeometry::check` puts on the latent.
        if i32::try_from(rank).is_err() {
            return Err(format!("MLA `kv_lora_rank` {rank} does not fit an i32"));
        }
        if rank.checked_add(rope).is_none() {
            return Err(format!(
                "MLA cache width kv_lora_rank {rank} + qk_rope_head_dim {rope} overflows"
            ));
        }
        for (names, a, b) in [
            ("qk_nope_head_dim + qk_rope_head_dim", nope, rope),
            ("qk_nope_head_dim + v_head_dim", nope, v),
        ] {
            if a.checked_add(b).and_then(|w| w.checked_mul(n_q)).is_none() {
                return Err(format!(
                    "MLA num_attention_heads {n_q} * ({names} = {a} + {b}) overflows"
                ));
            }
        }
        // `n_q * v_head_dim` is below the second product, which has passed.
        Ok(())
    }
}

/// The checkpoint tensor-naming scheme (issue #499). Almost every Llama-family
/// checkpoint uses the standard HF layout
/// (`model.layers.{i}.self_attn.q_proj.weight`, `model.embed_tokens.weight`,
/// `model.norm.weight`); ExaOne 3.x instead keeps the original GPT-2-style names
/// (`transformer.h.{i}.attn.attention.q_proj.weight`, `transformer.wte.weight`,
/// `transformer.ln_f.weight`, and a `c_fc_0` / `c_fc_1` / `c_proj` gated MLP). The
/// scheme is a loader-only concern: it maps the emitter's fixed arg order to the
/// checkpoint's tensor names (`weight_names` in [`weight_names`](crate::weight_names)),
/// so it never changes an emitted graph and two configs that differ only in scheme
/// emit byte-for-byte identical StableHLO.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WeightScheme {
    /// Standard HF Llama-family names (Llama, Qwen2, Gemma2, ERNIE-4.5, Seed-OSS,
    /// MiMo, InternLM3, Cohere, Phi3, StableLM, StarCoder2, Granite, MiniCPM, ...).
    #[default]
    Llama,
    /// ExaOne 3.x GPT-2-style names (`transformer.h.{i}...`, gated MLP `c_fc_0` /
    /// `c_fc_1` / `c_proj`, `out_proj` attention output).
    Exaone,
    /// OLMo (`hf_olmo`) names under `model.transformer`: fused `att_proj` QKV
    /// and fused `ff_proj` up/gate per block, and no norm tensors (#4194).
    Olmo,
    /// HunYuan dense v1: the Llama names with the q/k norms called
    /// `query_layernorm` / `key_layernorm` (#4194).
    Hunyuan,
    /// GLM-4: the Llama names with the sandwich norms called
    /// `post_self_attn_layernorm` (attention output), `post_attention_layernorm`
    /// (MLP input) and `post_mlp_layernorm` (MLP output) (#4194).
    Glm4,
    /// Molmo2's OLMo-style names under a VLM `language_model.*` namespace.
    Molmo2,
    /// Molmo v1's OLMo-style decoder layout under `language_model.model`, with
    /// fused `att_proj` QKV and fused `ff_proj` gate/up projections.
    Molmo,
    /// HF `Mamba2ForCausalLM` names (`backbone.embeddings`, `backbone.layers.{i}.norm`
    /// and `.mixer.*`, `backbone.norm_f`, issue #3338). MLX conversions keep them.
    Mamba2,
    /// HF `MambaForCausalLM` / `FalconMambaForCausalLM` names. The outer model
    /// names match Mamba2, but the mixer has separate `x_proj` and `dt_proj`
    /// tensors and a per-channel `A_log [d_inner, N]` (issue #3348).
    Mamba1,
    /// Nemotron-H hybrid backbone with one mixer or FFN per block.
    NemotronH,
    /// Falcon-H1 parallel attention and Mamba2 blocks.
    FalconH1,
    /// PLaMo 2 hybrid (`model.layers.layers.{i}`, `mixer.*`, four offset
    /// norms per block, fused `qkv_proj` and `gate_up_proj`).
    Plamo2,
    /// Jamba: `model.layers.{i}.mamba.*` or `self_attn.*` per block, then
    /// `pre_ff_layernorm` and a dense or MoE `feed_forward` (issue #3349).
    Jamba,
    /// RWKV7: `model.embeddings`, `model.layers.{i}.attn.*` (the time mix),
    /// `.ffn.*` (the channel mix) and `.attn_norm` / `.ffn_norm` (issue #3355).
    Rwkv7,
    /// RecurrentGemma (Griffin): `model.layers.{i}.temporal_block.*` (RG-LRU or
    /// attention), `temporal_pre_norm` / `channel_pre_norm`, and `mlp_block.*`
    /// (issue #3356).
    RecurrentGemma,
    /// Qwen3.5 text hybrid under a VLM wrapper: the language model is nested at
    /// `model.language_model.*`, with standard per-layer suffixes
    /// (`self_attn.*`, `linear_attn.*`, `mlp.*`; issue #3353).
    Qwen35,
    /// Kimi-Linear (issue #3354): `model.layers.{i}.self_attn.*` with a KDA
    /// delta-rule mixer on the linear layers and MLA on the attention layers,
    /// plus a sigmoid-routed MoE `mlp`. The KDA mixer's tensor list is named by
    /// `weights::push_kda_layer_specs`; the MLA layer reuses the split per-head
    /// `embed_q` / `unembed_out` layout.
    KimiLinear,
    /// LFM2 (issue #4200): `model.layers.{i}.conv.*` (short conv) or
    /// `self_attn.*` (with `out_proj` and per-head `q_layernorm` /
    /// `k_layernorm`), `operator_norm` / `ffn_norm`, the dense SwiGLU as
    /// `feed_forward.w1` / `w3` / `w2`, and the final `embedding_norm`.
    Lfm2,
    /// LFM2-MoE (issue #4200): the LFM2 names, with the dense layers' SwiGLU as
    /// `feed_forward.gate_proj` / `up_proj` / `down_proj` and the MoE bank under
    /// `feed_forward` (`gate`, `expert_bias`, `switch_mlp`).
    Lfm2Moe,
    /// GraniteMoeHybrid (issue #4200): the standard HF names, a Mamba2 mixer
    /// under `model.layers.{i}.mamba.*`, and the MoE under `block_sparse_moe`
    /// with its always-on `shared_mlp`.
    GraniteMoeHybrid,
    /// Llama 4 text (issue #4201): the standard HF names, with a dense
    /// layer's MLP and the MoE block under `feed_forward`.
    Llama4,
}

/// MLX weight quantization (`config.json` `quantization`). The linear /
/// embedding `*.weight` tensors are stored packed as `U32` with companion
/// `*.scales` (and, for affine, `*.biases`); the loader dequantizes each one
/// with the spec the shared [`QuantPlan`](mlxcel_model_spec::quant::QuantPlan)
/// resolves for it from its safetensors header (issue #4193): affine
/// `q * scale + bias` per group of `group_size` input columns at any loadable
/// width, or the MXFP4 / NVFP4 / MXFP8 block-float decode.
///
/// `bits` / `group_size` are the top-level pair, which the packed in-graph
/// paths run when the top-level mode is affine ([`QuantConfig::is_affine`]),
/// and a MoE expert bank also when it is block-float ([`QuantConfig::packs_experts`]).
/// Built by [`QuantConfig::affine`] or from `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantConfig {
    pub bits: usize,
    pub group_size: usize,
    pub(super) plan: std::sync::Arc<mlxcel_model_spec::quant::QuantPlan>,
}

/// A Mixture-of-Experts FFN's always-on shared-expert branch (issue #500). A plain
/// SwiGLU MLP of `intermediate` hidden width, run on every token in parallel with
/// the routed experts and added to the routed output. Qwen2-MoE additionally gates
/// it by `sigmoid(x @ Wg^T)` (`gated = true`, a per-token scalar); DeepSeek adds it
/// ungated (`gated = false`). Mixtral has no shared expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SharedExpertConfig {
    /// The shared expert's SwiGLU intermediate width.
    pub intermediate: usize,
    /// Multiply the shared-expert output by `sigmoid(x @ Wg^T)` (Qwen2-MoE). When
    /// `false` the branch is added ungated (DeepSeek), and no gate weight is taken.
    pub gated: bool,
}

/// How the router scores and selects experts. The softmax form preserves the
/// issue-#500 router byte-for-byte. The sigmoid form is Nemotron-H / DeepSeek-style:
/// selection may add a correction bias and restrict candidates to the best expert
/// groups, while the combine weights always come from the uncorrected sigmoid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoeScoring {
    Softmax,
    /// ERNIE-4.5-MoE (issue #4196): softmax scores plus a per-expert
    /// correction bias rank the experts; the combine weights are the
    /// uncorrected softmax scores of the picks, renormalized over them with a
    /// `1e-12` floor on the sum. The bias is a `[1, E]` arg.
    SoftmaxCorrected,
    Sigmoid {
        correction_bias: bool,
        n_group: usize,
        topk_group: usize,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        /// What the renormalization adds to the sum of the picks' scores: the
        /// family's reference value from [`mlxcel_model_spec::moe_router`]
        /// (issue #4245). Unused without `norm_topk_prob`.
        norm_eps: f32,
    },
    /// Gemma 4 26B-A4B (issue #4233): the top-k is taken on the raw router
    /// logits, and each pick's weight is the softmax over the k picked logits
    /// only. `scaled_input` routes on `rms_norm(x) * scale * hidden^-0.5`
    /// (a weightless RMS norm and a learned `[H]` scale) instead of the
    /// experts' input; `per_expert_scale` multiplies each pick's weight by
    /// its expert's learned `[E]` scale.
    TopKSoftmax {
        scaled_input: bool,
        per_expert_scale: bool,
    },
    /// Llama 4 (issue #4201, Hugging Face `Llama4Router` / `Llama4TextMoe`):
    /// the top-k experts by RAW logit (lower index on a tie), each weighted
    /// by `sigmoid(logit)`, with no renormalization or scaling. The weight
    /// multiplies the expert's INPUT: `sum_k expert_k(x * w_k)`, which is not
    /// `sum_k w_k * expert_k(x)` because the experts are nonlinear.
    SigmoidInputScaled,
}

impl MoeScoring {
    /// Whether the routing weights scale each selected expert's input
    /// instead of its output ([`MoeScoring::SigmoidInputScaled`]).
    #[must_use]
    pub fn scales_input(self) -> bool {
        matches!(self, Self::SigmoidInputScaled)
    }
}

/// The routed and shared experts' feed-forward activation and tensor schema.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExpertAct {
    /// `down(silu(gate(x)) * up(x))`, with gate/up/down projections.
    SwiGlu,
    /// `down(relu(up(x))^2)`, with only up/down projections.
    Relu2,
    /// gpt-oss (issue #4198): `g = min(gate(x), limit)`,
    /// `u = clamp(up(x), -limit, limit)`, then
    /// `down((g * sigmoid(alpha * g)) * (u + 1))`, with gate/up/down
    /// projections. The constants and the scalar reference are
    /// [`mlxcel_model_spec::gpt_oss`].
    ClampedSwiGlu { limit: f32, alpha: f32 },
    /// Gemma 4 (issue #4233): `down(gelu_tanh(gate(x)) * up(x))`, the dense
    /// Gemma GeGLU MLP's activation, with gate/up/down projections.
    GeGlu,
}

impl ExpertAct {
    /// Whether the experts have a gate projection (every gated form).
    #[must_use]
    pub fn has_gate(self) -> bool {
        !matches!(self, Self::Relu2)
    }

    /// The projections per expert: gate, up and down for a gated form, up
    /// and down for relu2.
    #[must_use]
    pub fn projections(self) -> usize {
        if self.has_gate() { 3 } else { 2 }
    }
}

/// Mixture-of-Experts FFN parameters (issues #500 / #3345). Existing families
/// use softmax routing and stacked SwiGLU experts. Nemotron-H uses grouped sigmoid
/// routing and stacked relu2 experts. `shared` is the always-on expert branch when
/// the family has one; `layer_mask` distinguishes Nemotron-H's `E` blocks from its
/// ordinary `-` FFN blocks, which both have [`MixerKind::None`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoeConfig {
    /// Total number of routed experts (`num_experts` / `num_local_experts`).
    pub n_experts: usize,
    /// Experts selected per token (`num_experts_per_tok`).
    pub top_k: usize,
    /// Each routed expert's SwiGLU intermediate width (`moe_intermediate_size`;
    /// Mixtral reuses `intermediate_size`).
    pub intermediate: usize,
    /// Renormalize the selected top-k routing probabilities to sum to one
    /// (`norm_topk_prob`). Mixtral always does; Qwen2-MoE reads the flag.
    pub norm_topk_prob: bool,
    /// Scale applied to the routed combine weights (`routed_scaling_factor`, 1.0
    /// for Mixtral / Qwen2-MoE). Emitted only when not exactly 1.0.
    pub routed_scaling_factor: f64,
    /// Router scoring and candidate-selection semantics.
    pub scoring: MoeScoring,
    /// Routed and shared expert activation / projection schema.
    pub expert_act: ExpertAct,
    /// The shared-expert branch, when the family has one (Qwen2-MoE / DeepSeek).
    pub shared: Option<SharedExpertConfig>,
    /// Layers with index `< first_k_dense` are ordinary dense SwiGLU MLP layers
    /// (DeepSeek `first_k_dense_replace`); 0 for an all-MoE model (Mixtral,
    /// Qwen2-MoE). A dense layer takes the dense `mlp.{gate,up,down}_proj` weights.
    pub first_k_dense: usize,
    /// Optional exact per-layer MoE mask. `None` uses `first_k_dense`; Nemotron-H
    /// stores one entry per hybrid block so dense `-` and MoE `E` stay distinct.
    pub layer_mask: Option<Vec<bool>>,
    /// The checkpoint's per-layer MoE weight-name prefix: `block_sparse_moe`
    /// (Mixtral) or `mlp` (Qwen2-MoE / DeepSeek). Read by the weight loader only.
    pub weight_prefix: &'static str,
    /// The router, expert-bank, shared-expert and correction-bias names under
    /// `weight_prefix` (issue #4196). Read by the weight loader only.
    pub names: MoeTensorNames,
    /// The router and every routed expert projection carry a bias (gpt-oss,
    /// issue #4198): `router.bias` `[E]` is added to the router logits, and
    /// the stacked `gate_proj.bias` / `up_proj.bias` `[E, I]` and
    /// `down_proj.bias` `[E, H]` to each expert's projections. `false` for
    /// every other family, whose graphs then carry no bias op.
    pub expert_bias: bool,
    /// Every MoE layer keeps its dense MLP beside the routed bank (Gemma 4
    /// 26B-A4B, issue #4233): the FFN is
    /// `post_ff(post_1(mlp(pre_ff(x))) + post_2(experts(pre_2(x))))` over the
    /// post-attention residual `x`, with the three extra norms named by
    /// [`MoeTensorNames::parallel_norms`]. `false` for every other family,
    /// whose MoE layers replace the dense MLP.
    pub parallel_dense: bool,
}

/// Selective state-space mixer family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SsmKind {
    /// Mamba2's head/group SSD form.
    Mamba2,
    /// Mamba1's diagonal recurrence. `bcdt_norm` selects the optional RMSNorm
    /// on the projected dt, B, and C tensors.
    Mamba1 { dt_rank: usize, bcdt_norm: BcdtNorm },
    /// PLaMo 2's Mamba2 variant: `in_proj` yields per-head interleaved `z`/`x`
    /// only, the conv runs over `x` alone (`conv_dim = d_inner`), and B, C and
    /// a `dt_rank`-wide dt come from a post-conv `bcdt_proj`, each RMS-normed
    /// with a learned weight, before `dt_proj` maps dt to the heads. The state
    /// is Mamba2's `[H, P, N]` (issue #3347).
    Plamo2 { dt_rank: usize },
}

/// The RMSNorm Mamba1 applies to the `x_proj` outputs (dt, B, C) before the
/// dt projection and the scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BcdtNorm {
    /// Plain Mamba: the projected dt, B, and C are used as they are.
    None,
    /// Falcon-Mamba: weightless RMSNorm over each of dt, B, and C.
    Weightless,
    /// Jamba: RMSNorm with learned `dt_layernorm` `[dt_rank]`, `b_layernorm`
    /// `[N]`, and `c_layernorm` `[N]` weights (issue #3349).
    Weighted,
}

impl BcdtNorm {
    /// Whether dt, B, and C are normalized at all.
    #[must_use]
    pub fn normalizes(self) -> bool {
        self != Self::None
    }
}

/// Selective state-space mixer parameters (epic #564).
///
/// One recurrent mixer layer folds each token into a fixed-size f32 state
/// (`h [H,P,N]` for Mamba2, `h [D,N]` for Mamba1) and carries the last `K-1`
/// pre-conv inputs as the conv tail. `emitter/ssm.rs` reads this.
#[derive(Clone, Debug, PartialEq)]
pub struct SsmConfig {
    /// The recurrence and projection layout this config uses.
    pub kind: SsmKind,
    /// H (HF `num_heads`).
    pub n_heads: usize,
    /// P (HF `head_dim`); `d_inner = H * P`.
    pub head_dim: usize,
    /// N (HF `state_size`, or `ssm_state_size`).
    pub state_size: usize,
    /// G (HF `n_groups`); head `h` reads B/C group `h / (H / G)`.
    pub n_groups: usize,
    /// K (HF `conv_kernel`).
    pub conv_kernel: usize,
    /// Mamba2: `d_inner + 2 * G * N`; Mamba1: `d_inner`.
    pub conv_dim: usize,
    /// HF `use_conv_bias`.
    pub use_conv_bias: bool,
    /// HF `use_bias` (in_proj / out_proj bias).
    pub use_bias: bool,
    /// Clamp applied to dt after softplus; `(0.0, f32::INFINITY)` means no clamp.
    pub time_step_limit: (f32, f32),
    /// Gated RMSNorm eps (HF `layer_norm_epsilon`).
    pub norm_eps: f32,
    /// `d_inner` for Mamba2 (one group); `d_inner / n_groups` for Nemotron-H.
    pub norm_group_size: usize,
    /// Prefill chunk length of the chunked-SSD scan (recorded in
    /// `spike/openxla/FINDINGS_ssm.md`).
    pub chunk_size: usize,
}

/// The prefill chunk length chosen by the #3337 lowering spike.
pub(crate) const SSM_DEFAULT_CHUNK_SIZE: usize = 128;

/// Largest `num_hidden_layers` a `config.json` may declare. The parser sizes
/// `Config::layer_mixers` by it before any checkpoint is read, so an unbounded
/// count from an untrusted config would be an allocation of that many bytes
/// (issue #3338). Released models stay far below this (126 for Llama 3.1 405B).
pub(crate) const MAX_CONFIG_LAYERS: usize = 1024;

/// `n_layers` when it is within [`MAX_CONFIG_LAYERS`].
pub(crate) fn check_layer_count(n_layers: usize) -> Result<usize, String> {
    if n_layers > MAX_CONFIG_LAYERS {
        return Err(format!(
            "config.json declares {n_layers} layers; at most {MAX_CONFIG_LAYERS} are supported"
        ));
    }
    Ok(n_layers)
}

impl SsmConfig {
    /// `d_inner = H * P`, the gated-norm and out_proj width.
    #[must_use]
    pub fn d_inner(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// The input projection width. Mamba2 uses
    /// `[z: d_inner, xBC: conv_dim, dt: H]`; Mamba1 uses `[x, z]`.
    #[must_use]
    pub fn in_proj_dim(&self) -> usize {
        match self.kind {
            SsmKind::Mamba2 => self.d_inner() + self.conv_dim + self.n_heads,
            SsmKind::Mamba1 { .. } => 2 * self.d_inner(),
            SsmKind::Plamo2 { .. } => 2 * self.d_inner(),
        }
    }

    /// Structural checks every emitter entry point relies on.
    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("n_heads", self.n_heads),
            ("head_dim", self.head_dim),
            ("state_size", self.state_size),
            ("n_groups", self.n_groups),
            ("conv_kernel", self.conv_kernel),
            ("norm_group_size", self.norm_group_size),
            ("chunk_size", self.chunk_size),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, value)| *value == 0) {
            return Err(format!("SsmConfig.{name} must be positive"));
        }
        if self.conv_kernel < 2 {
            return Err("SsmConfig.conv_kernel must be at least 2 (the tail is K-1 rows)".into());
        }
        if !self.n_heads.is_multiple_of(self.n_groups) {
            return Err(format!(
                "SsmConfig.n_heads={} is not a multiple of n_groups={}",
                self.n_heads, self.n_groups
            ));
        }
        // Every width below is checked: the dims will come from an untrusted
        // config.json (#3338), and a wrapped product could otherwise satisfy
        // the conv_dim equation with absurd values.
        let overflow = |what: &str| format!("SsmConfig {what} overflows usize");
        let d_inner = self
            .n_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| overflow("d_inner = n_heads * head_dim"))?;
        let expected = match self.kind {
            SsmKind::Mamba2 => {
                let expected = self
                    .n_groups
                    .checked_mul(self.state_size)
                    .and_then(|gn| gn.checked_mul(2))
                    .and_then(|bc| bc.checked_add(d_inner))
                    .ok_or_else(|| overflow("conv_dim = d_inner + 2*G*N"))?;
                expected
                    .checked_add(d_inner)
                    .and_then(|width| width.checked_add(self.n_heads))
                    .ok_or_else(|| overflow("Mamba2 in_proj_dim"))?;
                expected
            }
            SsmKind::Mamba1 { dt_rank, .. } => {
                if dt_rank == 0 {
                    return Err("SsmConfig Mamba1 dt_rank must be positive".into());
                }
                d_inner
                    .checked_mul(2)
                    .ok_or_else(|| overflow("Mamba1 in_proj_dim = 2*d_inner"))?;
                self.state_size
                    .checked_mul(2)
                    .and_then(|bc| bc.checked_add(dt_rank))
                    .ok_or_else(|| overflow("Mamba1 x_proj_dim = dt_rank + 2*state_size"))?;
                d_inner
            }
            SsmKind::Plamo2 { dt_rank } => {
                if dt_rank == 0 {
                    return Err("SsmConfig Plamo2 dt_rank must be positive".into());
                }
                d_inner
                    .checked_mul(2)
                    .ok_or_else(|| overflow("Plamo2 in_proj_dim = 2*d_inner"))?;
                self.state_size
                    .checked_mul(2)
                    .and_then(|bc| bc.checked_add(dt_rank))
                    .ok_or_else(|| overflow("Plamo2 bcdt_proj_dim = 2*state_size + dt_rank"))?;
                d_inner
            }
        };
        if self.conv_dim != expected {
            return Err(format!(
                "SsmConfig.conv_dim={} != the {:?} expected width {expected}",
                self.conv_dim, self.kind
            ));
        }
        if !d_inner.is_multiple_of(self.norm_group_size) {
            return Err(format!(
                "SsmConfig.norm_group_size={} does not divide d_inner={d_inner}",
                self.norm_group_size
            ));
        }
        d_inner
            .checked_mul(self.state_size)
            .ok_or_else(|| overflow("state H*P*N"))?;
        (self.conv_kernel - 1)
            .checked_mul(self.conv_dim)
            .ok_or_else(|| overflow("conv tail (K-1)*conv_dim"))?;
        let (low, high) = self.time_step_limit;
        // dt is clamped into [low, high]; a +inf floor or a -inf ceiling makes
        // every dt infinite and the state NaN.
        if low.is_nan()
            || high.is_nan()
            || low > high
            || low == f32::INFINITY
            || high == f32::NEG_INFINITY
        {
            return Err(format!(
                "SsmConfig.time_step_limit {low}..{high} is invalid"
            ));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(format!(
                "SsmConfig.norm_eps={} must be finite and positive",
                self.norm_eps
            ));
        }
        Ok(())
    }

    /// A small Mamba2 mixer for the pure-Rust emitter tests.
    #[cfg(test)]
    pub(crate) fn tiny_mamba2() -> Self {
        let (n_heads, head_dim, state_size, n_groups) = (4, 8, 16, 2);
        let d_inner = n_heads * head_dim;
        Self {
            kind: SsmKind::Mamba2,
            n_heads,
            head_dim,
            state_size,
            n_groups,
            conv_kernel: 4,
            conv_dim: d_inner + 2 * n_groups * state_size,
            use_conv_bias: true,
            use_bias: false,
            time_step_limit: (0.0, f32::INFINITY),
            norm_eps: 1e-5,
            norm_group_size: d_inner,
            chunk_size: 8,
        }
    }

    /// A small Mamba1 mixer for pure-Rust emitter tests.
    #[cfg(test)]
    pub(crate) fn tiny_mamba1(bcdt_norm: BcdtNorm) -> Self {
        let (d_inner, state_size) = (16, 4);
        Self {
            kind: SsmKind::Mamba1 {
                dt_rank: 2,
                bcdt_norm,
            },
            n_heads: 1,
            head_dim: d_inner,
            state_size,
            n_groups: 1,
            conv_kernel: 4,
            conv_dim: d_inner,
            use_conv_bias: true,
            use_bias: false,
            time_step_limit: (0.0, f32::INFINITY),
            norm_eps: if bcdt_norm.normalizes() { 1e-6 } else { 1e-5 },
            norm_group_size: d_inner,
            chunk_size: 4,
        }
    }
}

/// Static DeepStack schema declared by an architecture.
///
/// The target language-layer indices are part of the compiled artifact identity.
/// `max_visual_positions` is the compact side-input bucket; it is deliberately
/// independent from `context_capacity`, so the host never allocates a dense
/// `[layers, sequence, hidden]` tensor.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeepStackConfig {
    pub target_layer_indices: Vec<usize>,
    pub max_visual_positions: usize,
}

impl DeepStackConfig {
    fn validate_structure(&self, n_layers: usize) -> Result<(), String> {
        if self.target_layer_indices.is_empty() {
            return Err("DeepStack requires at least one target language layer".to_string());
        }
        if self.max_visual_positions == 0 {
            return Err("DeepStack max_visual_positions must be positive".to_string());
        }
        if self
            .target_layer_indices
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err("DeepStack target language layers must be sorted and unique".to_string());
        }
        if let Some(&layer) = self
            .target_layer_indices
            .iter()
            .find(|&&layer| layer >= n_layers)
        {
            return Err(format!(
                "DeepStack target language layer {layer} is outside [0,{n_layers})"
            ));
        }
        Ok(())
    }

    fn validate_capacity(&self, context_capacity: usize) -> Result<(), String> {
        if self.max_visual_positions > context_capacity {
            return Err(format!(
                "DeepStack max_visual_positions={} exceeds selected context capacity {context_capacity}",
                self.max_visual_positions
            ));
        }
        Ok(())
    }

    pub(crate) fn validate(&self, n_layers: usize, context_capacity: usize) -> Result<(), String> {
        self.validate_structure(n_layers)?;
        self.validate_capacity(context_capacity)
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Static sequence dimension shared by prefill, decode, and every KV cache.
    /// StableHLO shapes remain static; changing this value emits a distinct graph.
    pub context_capacity: usize,
    pub hidden: usize,
    pub inter: usize,
    pub n_layers: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub vocab: usize,
    /// RoPE inverse-frequency scheme for the global (full-attention) layers.
    pub rope: RopeScaling,
    /// q/k/v projections carry a bias (Qwen2 hard-codes it; Cohere / Granite /
    /// StableLM / StarCoder2 / Seed-OSS / MiMo / InternLM3 read it from config).
    /// Qwen3 drops the bias.
    pub qkv_bias: bool,
    /// The LM head shares the token-embedding matrix (HF `tie_word_embeddings`).
    /// `true` reuses `params['embed']` for the final projection; `false` adds a
    /// separate `params['lm_head']` weight (Llama-3.1-8B, larger Qwen2.5, OLMo2/3,
    /// Phi3, StableLM, MiniCPM).
    pub tie_word_embeddings: bool,
    /// MLX affine weight quantization, if the checkpoint is quantized (`None` for
    /// an unquantized bf16/f16/f32 checkpoint). The graph runs in f32; the loader
    /// dequantizes the packed weights at load.
    pub quantization: Option<QuantConfig>,
    /// Scale the input embeddings by `sqrt(hidden)` (the Gemma family).
    pub embed_scale: bool,
    /// Use Gemma's `(1 + weight)` RMSNorm on the layer / final norms (the Gemma
    /// family). The q/k norm has its own `one_plus` flag in [`QkNorm`].
    pub norm_one_plus: bool,
    /// GeGLU (`gelu_pytorch_tanh`) MLP activation instead of SwiGLU (silu) (the
    /// Gemma family).
    pub mlp_geglu: bool,
    /// Per-layer RMSNorm placement (see [`NormStyle`]).
    pub norm_style: NormStyle,
    /// Optional q/k normalization before RoPE (Qwen3 / Gemma3 per-head, OLMo2 /
    /// OLMo3 flat). `None` for Llama / Qwen2 / Gemma1/2 / SmolLM3 / the #498 pack.
    pub qk_norm: Option<QkNorm>,
    /// Gemma3 (and OLMo3) local RoPE base for the sliding (local) layers: those
    /// layers build their RoPE table from this base while the global layers use
    /// `rope_theta`. `None` means every layer shares the single `rope` table.
    pub rope_local_base: Option<f64>,
    /// Gemma2 query pre-attention scale base: the attention score scale is
    /// `query_pre_attn_scalar^-0.5`. `None` uses `head_dim^-0.5` (unless
    /// `attention_multiplier` overrides it).
    pub query_pre_attn_scalar: Option<f64>,
    /// Gemma2 attention logit soft-cap: `softcap * tanh(scores / softcap)` on the
    /// pre-mask scores. `None` for the other families (Gemma3's is null).
    pub attn_logit_softcap: Option<f32>,
    /// Gemma2 final logit soft-cap on the LM-head logits. `None` otherwise.
    pub final_logit_softcap: Option<f32>,
    /// Sliding-window attention size: `Some(window)` makes the local layers attend
    /// only to the last `window` keys, while the global layers keep full context.
    /// `None` means every layer is global. The local/global schedule is set by
    /// [`Config::is_sliding_layer`] via [`sliding_pattern`](Self::sliding_pattern).
    pub sliding_window: Option<usize>,
    /// Sliding-window schedule period: layer `li` is global iff `(li+1) %
    /// sliding_pattern == 0`, otherwise local. Gemma2 uses 2 (even layers local);
    /// Gemma3 uses `sliding_window_pattern` (6, i.e. 5 local : 1 global); OLMo3
    /// uses 4; Cohere2 uses `sliding_window_pattern` (4). Only meaningful when
    /// `sliding_window` is `Some`.
    pub sliding_pattern: usize,
    /// The embeddings-prefill caller supplies the authoritative base mask:
    /// Gemma3 VLM passes the transformers image mask (causal plus
    /// bidirectional image blocks, `f32::MIN` for masked cells). The emitter
    /// still intersects it with the sliding window on sliding layers, as
    /// transformers does. Token prefill remains causal/windowed.
    pub embeddings_prefill_uses_authoritative_mask: bool,
    /// Per-layer NoPE mask (SmolLM3): `use_rope_layers[li] == false` skips RoPE on
    /// that layer (`no_rope_layers`). `None` applies RoPE on every layer.
    pub use_rope_layers: Option<Vec<bool>>,
    /// Three-axis multimodal RoPE. `None` preserves the exact one-dimensional
    /// prefill/decode schemas and emitted modules.
    pub mrope: Option<MropeConfig>,
    /// DeepSeek-V3 style dense MLA attention. `None` retains the ordinary
    /// per-head K/V attention and cache contract.
    pub mla: Option<MlaConfig>,
    /// Optional sparse, prefill-only residual additions injected immediately
    /// after selected transformer layers. Ordinary embeddings prefill and decode
    /// ignore this declaration and keep their existing schemas.
    pub deepstack: Option<DeepStackConfig>,
    /// Mixture-of-Experts FFN parameters (issues #500 / #501). `Some` for a MoE
    /// architecture (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE); the FFN then routes the
    /// top-k of N experts instead of a dense MLP. `None` for a dense model, whose
    /// graphs are byte-for-byte unchanged (no MoE op is emitted).
    pub moe: Option<MoeConfig>,
    /// Checkpoint tensor-naming scheme (issue #499). Loader-only: it selects how
    /// [`weight_names`](crate::weight_names) maps the emitter's arg order onto the
    /// checkpoint tensors, so it never affects the emitted graph. `Llama` (the
    /// default) is the standard HF layout; `Exaone` is ExaOne 3.x's GPT-2-style
    /// names.
    pub weight_scheme: WeightScheme,

    // --- dense arch pack (issue #498): per-family deltas on the shared core ---
    /// The per-layer / final norms subtract the mean (true LayerNorm) rather than
    /// the RMSNorm the Llama family uses. `true` for Cohere/Cohere2
    /// (`CohereLayerNorm`) and StableLM/StarCoder2 (`nn.LayerNorm`). Llama / Qwen2 /
    /// Gemma keep RMSNorm (`false`), so their graphs are byte-identical.
    pub layernorm: bool,
    /// The per-layer / final norms carry an affine bias (`nn.LayerNorm` with
    /// `bias=True`). `true` for StableLM and StarCoder2; the emitter then takes and
    /// adds a per-norm bias arg. `false` (Cohere's bias-free `CohereLayerNorm`, and
    /// every RMSNorm arch) emits no bias op, so those graphs are unchanged.
    pub norm_bias: bool,
    /// Parallel attention + MLP block (Cohere/Cohere2): both sublayers read the one
    /// `input_layernorm` output and their results are summed into a single residual
    /// (`x + attn(ln(x)) + mlp(ln(x))`), so there is no `post_attention_layernorm`.
    /// `false` keeps the sequential two-residual Llama structure (byte-identical).
    pub parallel_block: bool,
    /// The `o_proj` output projection carries a bias (StarCoder2 `use_bias`).
    pub attn_o_bias: bool,
    /// The MLP projections carry biases (StarCoder2 `use_bias`; Granite `mlp_bias`).
    pub mlp_bias: bool,
    /// Dense (non-gated) MLP: `c_proj(act(c_fc(x)))` with a `gelu_tanh` activation
    /// and no gate projection (StarCoder2). `false` keeps the SwiGLU/GeGLU gated MLP.
    pub dense_mlp: bool,
    /// Activation of a non-gated dense MLP (StarCoder2 defaults to GELU).
    pub dense_mlp_activation: DenseMlpActivation,
    /// Interleaved ("traditional" / GPT-J) RoPE: adjacent dims `(2i, 2i+1)` rotate
    /// together (Cohere/Cohere2, `position_embedding_type = rope_gptj`). `false` is
    /// the half-split (GPT-NeoX / Llama) convention, so the Llama family is unchanged.
    pub rope_interleaved: bool,
    /// Partial-RoPE width: only the first `rotary_dim` of each head is rotated, the
    /// rest passes through (StableLM `partial_rotary_factor`). `None` rotates the
    /// full `head_dim` (Llama family), byte-identical.
    pub rotary_dim: Option<usize>,
    /// Apply RoPE only on the sliding-window (local) layers, leaving the
    /// full-attention layers position-free (Cohere2 NoPE on its every-`pattern`-th
    /// full layer). `false` applies RoPE on every layer (Llama family, Cohere v1).
    pub rope_on_sliding_only: bool,
    /// Apply the q/k norm after the RoPE rotation instead of before it (HunYuan
    /// dense, #4194). `false` keeps the norm before RoPE (Qwen3, Gemma3, OLMo2/3,
    /// EXAONE 4), byte-identical.
    pub qk_norm_after_rope: bool,
    /// The block and final norms have no learned weight (OLMo's non-parametric
    /// LayerNorm, #4194): the graph takes no norm argument and the loader reads
    /// no norm tensor. `false` for every family with norm tensors.
    pub norm_weightless: bool,
    /// Attention score scale override: the raw multiplier applied to the scores
    /// (Granite `attention_multiplier`, which replaces `head_dim^-0.5`). `None`
    /// uses [`Config::scale`]'s default. See [`Config::scale`].
    pub attention_multiplier: Option<f64>,
    /// Input-embedding scalar multiply (Granite `embedding_multiplier`, MiniCPM
    /// `scale_emb`). `None` leaves the embeddings unscaled by a scalar. Distinct
    /// from the Gemma `embed_scale` `sqrt(hidden)` normalizer (both can apply).
    pub embedding_multiplier: Option<f32>,
    /// Per-sublayer residual scalar: each attention / MLP output is multiplied by
    /// this before its residual add (Granite `residual_multiplier`, MiniCPM
    /// `scale_depth / sqrt(num_layers)`). `None` adds the raw output (Llama family).
    /// Only applies to the sequential block (parallel-block archs carry no scalar).
    pub residual_multiplier: Option<f32>,
    /// Final-logit scalar multiply (Cohere `logit_scale`). `None` leaves the logits
    /// unscaled.
    pub logit_mul: Option<f32>,
    /// Final-logit scalar divide (Granite `logits_scaling`; MiniCPM's pre-head
    /// `hidden / dim_model_base` divide, equivalent since the head is bias-free).
    /// `None` leaves the logits unscaled.
    pub logit_div: Option<f32>,
    /// The checkpoint fuses q/k/v into one `qkv_proj` weight (Phi3): the loader
    /// splits it into the emitter's separate `wq`/`wk`/`wv` args, so the emitted
    /// graph is the standard separate-projection shape. `false` for every arch that
    /// ships separate projections. Consumed by the weight loader (`iree.rs`); the
    /// emitter graph is unaffected.
    pub fused_qkv: bool,
    /// The checkpoint fuses gate/up into one `gate_up_proj` weight (Phi3): the
    /// loader splits it (gate first, up second) into the emitter's `gate`/`up` args.
    /// Consumed by the weight loader (`iree.rs`); the emitter graph is unaffected.
    pub fused_gate_up: bool,
    /// Per-request speech/vision adapters carried by the Phi4MM checkpoint.
    /// `None` preserves the existing dense graph signatures byte-for-byte.
    pub phi4_lora: Option<Phi4LoraConfig>,
    /// Layout the graph declares for projection weights (issue #2859). Set by
    /// the engine that emits the graph: the single-sequence session loads
    /// `InOut`, the continuous-batching engine keeps the checkpoint's `OutIn`.
    pub projection_layout: ProjectionLayout,
    /// Whether the ragged decode keeps the element-wise consumers of a shared
    /// projection out of its dispatch (issue #4406). Only the RWKV7 time mix
    /// reads it. Set by the continuous-batching engine on Metal
    /// ([`Self::set_ragged_device`]); off for every parsed config, so every
    /// other target's graph stays byte-identical.
    pub detach_shared_projections: bool,
    /// Both Metal engines use constant expert IDs for wide router reductions (#4475).
    pub metal_router: bool,
    /// Whether the graph declares the checkpoint's packed 4-bit projection
    /// tensors instead of f16-resident weights (issues #516 / #2889). Set by
    /// the loader from `MLXCEL_XLA_QUANT`; off for every test config, so the
    /// committed goldens stay byte-identical.
    pub packed_args: bool,
    /// Whether the MoE expert bank keeps the checkpoint's packed affine or block-float tensors
    /// resident and dequantizes them in the graph (issue #3585). Set by the
    /// loader (`builder::packed_experts_with_override`, on by default for a quantized
    /// MoE checkpoint off Metal) after it confirms every expert tensor is packed;
    /// off for every parsed config, so the committed goldens stay byte-identical.
    /// Read only through [`Config::packed_expert_bank`].
    pub packed_experts: bool,
    /// The quantization of each packed expert projection (issue #4298), set by
    /// the loader together with `packed_experts` from the tensors themselves;
    /// empty for every parsed config. Read only through
    /// [`Config::packed_expert_spec`].
    pub packed_expert_specs: PackedExpertSpecs,
    /// Whether `embed_tokens_per_layer` keeps the checkpoint's packed affine
    /// tensors resident, so a graph dequantizes only the rows its tokens gather
    /// (issue #4250). Set by the loader (`iree_packed_ple`, on for a quantized
    /// per-layer-input checkpoint off Metal); off for every parsed config, so
    /// the committed goldens stay byte-identical. Read only through
    /// [`Config::packed_ple_table`].
    pub packed_ple: bool,
    /// Whether the LM head is also declared packed (issue #2891): the checkpoint
    /// stores it 4-bit, so the native decode graph reads it through the GEMV and
    /// prefill dequantizes the same tensors in the graph. Set by the loader after
    /// inspecting the head tensor's dtype; off everywhere else.
    pub native_head: bool,
    /// Element type of the packed `scales` / `biases` args (issue #603). The
    /// loader resolves it from the safetensors header when it turns on
    /// `packed_args`, `packed_ple` or `packed_experts`, and reads it again for the upload dtype, so the declared
    /// arg and the uploaded buffer share one source. f16 everywhere else.
    pub quant_scale_dtype: super::QuantScaleDtype,
    /// The selective state-space mixer parameters (`Some` for a model with a
    /// Mamba2 layer, epic #564); `None` for every attention-only family.
    pub ssm: Option<SsmConfig>,
    /// Raw-HF Falcon-H1 branch multipliers and gated normalization.
    pub falcon_h1: Option<super::falcon_h1_config::FalconH1Config>,
    /// PLaMo 2 norm offsets, Q/K head scales and full-attention layers.
    pub plamo2: Option<super::plamo2_config::Plamo2Config>,
    /// RWKV7 WKV head count, head width, LoRA ranks and prefill chunk
    /// (`Some` for `model_type = "rwkv7"`, issue #3355).
    pub rwkv7: Option<super::rwkv7_config::Rwkv7Config>,
    /// Qwen3-Next / Qwen3.5 GatedDeltaNet (issue #3353) or Kimi-Linear KDA
    /// (issue #3354) delta-rule mixer dimensions; `None` for every family
    /// without a delta-rule layer. A config never has both `ssm` and `delta`
    /// set, and the `gate` field selects the scalar or per-channel primitive.
    pub delta: Option<super::delta::DeltaConfig>,
    /// Whether the delta mixer's checkpoint fuses its input projections
    /// (`in_proj_qkvz` / `in_proj_ba`, Qwen3-Next). When false the checkpoint
    /// ships the separate `in_proj_qkv` / `in_proj_z` / `in_proj_b` /
    /// `in_proj_a` projections (Qwen3.5).
    pub delta_fused_proj: bool,
    /// Whether the full-attention layers' `q_proj` also emits a per-head output
    /// gate that multiplies the attention output before `o_proj` (Qwen3-Next /
    /// Qwen3.5 `attn_output_gate`, issue #3353).
    pub q_gate: bool,
    /// Every attention layer carries learned per-head sink logits that join
    /// the softmax denominator and are dropped before the value product
    /// (gpt-oss `self_attn.sinks`, issue #4198). `false` for every other
    /// family, whose graphs then emit the plain softmax.
    pub attn_sinks: bool,
    /// The mixer of each layer (`len == n_layers`); `[Attention; n_layers]` for
    /// every attention-only family. Read through [`Config::layer_mixer`].
    pub layer_mixers: Vec<MixerKind>,
    /// The RG-LRU mixer parameters of a RecurrentGemma config (issue #3356);
    /// `None` for every other family.
    pub rglru: Option<super::recurrent_gemma_config::RgLruConfig>,
    /// The per-layer attention table of a family whose layers differ in shape
    /// (Gemma 4, #4199) or in schedule (Llama 4, and gpt-oss when its
    /// `layer_types` do not alternate).
    /// `None` for every uniform family, whose rows
    /// [`Config::layer_attn`] builds from the global fields above, so their
    /// graphs are byte-identical. Read through [`Config::layer_attn`].
    pub layer_attn_table: Option<Vec<super::layer_attn::LayerAttn>>,
    /// Normalize each value head with a weightless RMSNorm before it is
    /// cached (Gemma 4 `v_norm`). `false` caches the projected value as is.
    pub value_norm: bool,
    /// Each layer multiplies its output (residual included) by a learned
    /// `[1]` scalar (Gemma 4 `layer_scalar`). `false` emits no scalar.
    pub layer_scalar: bool,
    /// Per-layer input embeddings (Gemma 4 E2B / E4B, #4234): a second token
    /// embedding with one slice per layer, gated into each layer's output.
    /// `None` for every family without them, whose graphs are unchanged.
    pub per_layer_input: Option<super::ple::PerLayerInput>,
    /// Each layer's MLP width when the layers differ (Gemma 4
    /// `use_double_wide_mlp`). `None` gives every layer `inter`. Read through
    /// [`Config::layer_inter`].
    pub layer_mlp_widths: Option<Vec<usize>>,
    /// LFM2's gated short-conv mixer (issue #4200); `Some` exactly when some
    /// layer is [`MixerKind::ShortConv`]. Its conv tail is the only threaded
    /// state tensor.
    pub short_conv: Option<super::ssm_short_conv::ShortConvConfig>,
    /// The position-dependent query scale of Llama 4 (`attn_temperature_tuning`,
    /// #4201) and Ministral 3 (`llama_4_scaling_beta`, #4282). `None` for
    /// every other family, whose graphs then carry no scale. Which layers
    /// apply it is [`Config::layer_scales_query`].
    pub attn_temperature: Option<AttnTemperature>,
    /// A range of layers that runs more than once (issue #4280). `None` for
    /// every family so far, which runs each layer once. A reader that sets it
    /// has it checked by `Config::validate_dimensions`. Read through
    /// [`Config::layer_visits`].
    pub layer_loop: Option<super::layer_loop::LayerLoop>,
}

/// The query scale `log1p(floor((pos + position_offset) / floor_scale)) *
/// attn_scale + 1`. The scalar reference is
/// [`mlxcel_model_spec::llama4::query_scale`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnTemperature {
    /// Llama 4 `floor_scale`, Ministral 3 `original_max_position_embeddings`.
    pub floor_scale: usize,
    /// Llama 4 `attn_scale`, Ministral 3 `llama_4_scaling_beta`.
    pub attn_scale: f32,
    /// Added to the position before the division: 1 for Llama 4, 0 for
    /// Ministral 3.
    pub position_offset: usize,
    /// The layers whose queries are scaled.
    pub layers: TemperatureLayers,
}

/// Which layers an [`AttnTemperature`] scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TemperatureLayers {
    /// The layers without RoPE only (Llama 4).
    NoPe,
    /// Every layer (Ministral 3, whose layers all rotate).
    All,
}

/// Round an f32 to the nearest bfloat16 value, round-half-to-even (what
/// `torch.Tensor.to(torch.bfloat16)` does). Used for RecurrentGemma's
/// bfloat16-resident embedding normalizer.
fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    f32::from_bits(rounded & 0xFFFF_0000)
}

impl Config {
    /// Whether any MoE layer routes with the softmax router. The IREE decode
    /// compile keeps the default dispatch fusion for these configs (#3349).
    #[must_use]
    pub fn has_softmax_moe(&self) -> bool {
        self.moe.as_ref().is_some_and(|moe| {
            matches!(
                moe.scoring,
                MoeScoring::Softmax | MoeScoring::SoftmaxCorrected
            )
        })
    }

    /// Whether a decode graph of `rows` rows must compile without IREE's
    /// aggressive fusion because its MoE routes more than
    /// [`FUSED_MULTI_ROW_TOP_K`] experts per token (issue #4196). The routers
    /// pick their top-k with one argmax-and-mask step per expert; with two or
    /// more rows and aggressive fusion, the CUDA compile time of that chain
    /// grows without bound in k (see `decode_compile_flags` in `iree.rs`).
    #[must_use]
    pub fn multi_row_decode_needs_default_fusion(&self, rows: usize) -> bool {
        rows > 1
            && self
                .moe
                .as_ref()
                .is_some_and(|moe| moe.top_k > FUSED_MULTI_ROW_TOP_K)
    }

    /// Whether a decode graph of `rows` rows must compile for Metal without
    /// IREE's aggressive fusion (issue #4452). IREE 3.14.0 then fuses an
    /// index-dependent producer into a reduction, and its Metal pipeline cannot
    /// lower that dispatch: it needs a workgroup buffer of `index` values, or
    /// more than 32 KiB of workgroup memory. The rule follows three graph
    /// features, not families:
    ///
    /// - A key mask that only one attention layer reads is computed inside that
    ///   layer's softmax. This is how the tiny Cohere2, LFM2, LFM2-MoE,
    ///   Nemotron-H, PLaMo 2 and Kimi-Linear (#3358) fixtures fail. Released
    ///   checkpoints share each mask between layers and keep the fusion.
    /// - A multi-row decode gathers the token embeddings inside the first
    ///   layer's input norm. That fails at a hidden size above
    ///   [`METAL_FUSED_EMBED_WIDTH`], and below it when the odd part of the
    ///   hidden size exceeds [`METAL_FUSED_EMBED_ODD_PART`], whatever the
    ///   family.
    /// - An MoE router compares the expert indices inside its top-k reductions.
    ///   That fails above [`METAL_FUSED_ROUTER_EXPERTS`] experts, except at odd
    ///   multiples of 32 such as GLM-4.5's 160. Keep the default flags even
    ///   with constant expert IDs, which fix the remaining failures under
    ///   the default flags at 64 or more experts (#4475).
    ///
    /// The rule also covers some graphs that compile either way: single-row
    /// graphs with a one-reader mask, depending on the number of heads; expert
    /// counts that are not a multiple of 32, such as 72, at one row and partly at
    /// four; Llama 4's multi-row router; and a few small widths such as 1000.
    #[must_use]
    pub fn metal_decode_needs_default_fusion(&self, rows: usize) -> bool {
        let shift = self
            .hidden
            .trailing_zeros()
            .min(METAL_FUSED_EMBED_WIDTH.trailing_zeros());
        let wide = self.hidden > METAL_FUSED_EMBED_WIDTH
            || self.hidden >> shift > METAL_FUSED_EMBED_ODD_PART;
        let wide_router = self.moe.as_ref().is_some_and(|moe| {
            moe.n_experts > METAL_FUSED_ROUTER_EXPERTS && moe.n_experts % 64 != 32
        });
        self.key_mask_has_one_reader() || wide_router || (rows > 1 && wide && self.has_input_norm())
    }

    /// Whether the decode's last-built key mask feeds a single attention layer.
    /// The windowed mask is built from the causal one, so when a layer reads
    /// it, the causal mask has a second reader. Every visit of a looped layer
    /// is a reader of its own.
    fn key_mask_has_one_reader(&self) -> bool {
        let (windowed, causal): (Vec<usize>, Vec<usize>) = self
            .layer_visits()
            .map(|visit| visit.layer)
            .filter(|&li| self.layer_mixer(li).has_attention())
            .partition(|&li| self.is_windowed_layer(li));
        windowed.len() == 1 || (windowed.is_empty() && causal.len() == 1)
    }

    /// Hard-coded Llama-3.2-1B-Instruct values (config.json of the spike model).
    pub fn llama_3_2_1b() -> Self {
        Config {
            context_capacity: crate::DEFAULT_CONTEXT_CAPACITY,
            hidden: 2048,
            inter: 8192,
            n_layers: 16,
            n_q: 32,
            n_kv: 8,
            head_dim: 64,
            eps: 1e-5,
            rope_theta: 500000.0,
            vocab: 128256,
            rope: RopeScaling::Llama3 {
                factor: 32.0,
                low_freq_factor: 1.0,
                high_freq_factor: 4.0,
                orig_ctx: 8192,
            },
            qkv_bias: false,
            tie_word_embeddings: true,
            quantization: None,
            embed_scale: false,
            norm_one_plus: false,
            mlp_geglu: false,
            norm_style: NormStyle::Plain,
            qk_norm: None,
            rope_local_base: None,
            query_pre_attn_scalar: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            sliding_window: None,
            sliding_pattern: 2,
            embeddings_prefill_uses_authoritative_mask: false,
            use_rope_layers: None,
            mrope: None,
            mla: None,
            deepstack: None,
            moe: None,
            weight_scheme: WeightScheme::Llama,
            layernorm: false,
            norm_bias: false,
            parallel_block: false,
            attn_o_bias: false,
            mlp_bias: false,
            dense_mlp: false,
            dense_mlp_activation: DenseMlpActivation::Gelu,
            rope_interleaved: false,
            rotary_dim: None,
            rope_on_sliding_only: false,
            qk_norm_after_rope: false,
            norm_weightless: false,
            attention_multiplier: None,
            embedding_multiplier: None,
            residual_multiplier: None,
            logit_mul: None,
            logit_div: None,
            fused_qkv: false,
            fused_gate_up: false,
            phi4_lora: None,
            projection_layout: ProjectionLayout::OutIn,
            detach_shared_projections: false,
            metal_router: false,
            packed_args: false,
            packed_experts: false,
            packed_expert_specs: PackedExpertSpecs::new(),
            packed_ple: false,
            native_head: false,
            quant_scale_dtype: super::QuantScaleDtype::F16,
            ssm: None,
            falcon_h1: None,
            plamo2: None,
            rwkv7: None,
            delta: None,
            delta_fused_proj: false,
            q_gate: false,
            attn_sinks: false,
            layer_mixers: vec![MixerKind::Attention; 16],
            rglru: None,
            layer_attn_table: None,
            value_norm: false,
            layer_scalar: false,
            per_layer_input: None,
            layer_mlp_widths: None,
            short_conv: None,
            attn_temperature: None,
            layer_loop: None,
        }
    }

    /// Build a [`Config`] from a model's `config.json` text.
    ///
    /// Scope: the dense architectures Llama, Mistral, Ministral 3, Qwen2, Qwen3, Gemma1,
    /// Gemma2, Gemma3, SmolLM3, OLMo2/3, Seed-OSS, MiMo, InternLM3, ExaOne, Cohere, Cohere2, Phi3,
    /// StableLM, StarCoder2, Granite, and MiniCPM (RMSNorm / LayerNorm variants,
    /// SwiGLU / GeGLU / dense MLP, GQA/MHA, tied or untied embeddings, optional q/k
    /// norm, sliding windows, NoPE, parallel blocks, interleaved / partial RoPE,
    /// scalar multipliers, fused projections). Configs the emitter cannot yet
    /// reproduce are rejected with a clear error rather than silently mis-emitted:
    /// an unsupported `model_type`, a `llama` checkpoint with `attention_bias`, an
    /// unsupported activation, an o_proj / MLP bias on an arch with no emit for it,
    /// a `rope_scaling` scheme the emitter does not implement (see
    /// [`rope_config`](super::rope_config)), or MiniCPM3's MLA attention.
    ///
    /// Every family reader's result passes [`Config::validate_dimensions`]
    /// (issue #4244).
    ///
    /// The text alone does not say how the checkpoint stores its tensors, so a
    /// quantized GraniteMoE config is read as the fused layout and refused;
    /// [`Config::from_json`] accepts it when the checkpoint ships the stacked
    /// one (issue #4252).
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let config = Self::read_checked(s)?;
        super::moe_families::refuse_quantized_fused_bank(&config)?;
        Ok(config)
    }

    /// The family reader's result with its dimensions checked, before the
    /// checks that depend on the checkpoint's tensor layout.
    pub(crate) fn read_checked(s: &str) -> Result<Self, String> {
        let config = Self::read_json_str(s)?;
        config.validate_dimensions()?;
        Ok(config)
    }

    /// Dispatch to the family reader, without the shared dimension checks.
    fn read_json_str(s: &str) -> Result<Self, String> {
        // HF writes Python's bare `Infinity` into some configs (Mamba2's
        // `time_step_limit`); quote it only when the strict parse fails, so
        // every other config is parsed from its unchanged text.
        let (root, quoted_non_finite) =
            parse_hf_config_json_tracked(s).map_err(|e| format!("parse config.json: {e}"))?;
        // A quantization the OpenXLA loader cannot dequantize (a Hugging Face
        // quant_method such as ModelOpt or fp8, mxfp8, an unknown mode) is
        // refused by name before any family reader runs (issue #4193).
        super::quant_plan::parse_quantization(&root)?;
        let wrapper_model_type = root.get("model_type").and_then(serde_json::Value::as_str);
        let is_phi4mm = wrapper_model_type == Some("phi4mm");
        let is_molmo2 = wrapper_model_type == Some("molmo2");
        let is_gemma3_vlm_wrapper = wrapper_model_type == Some("gemma3")
            && root
                .get("vision_config")
                .is_some_and(serde_json::Value::is_object);
        // Qwen3.5 ships as a VLM wrapper (`model_type = "qwen3_5"`) whose text
        // hybrid lives in `text_config`; the vision tower is ignored (issue #3353).
        // Qwen3.5-MoE (`qwen3_5_moe`, issue #4196) is the same wrapper over the
        // MoE text hybrid.
        let is_qwen3_5_vlm_wrapper = matches!(wrapper_model_type, Some("qwen3_5" | "qwen3_5_moe"))
            && root
                .get("text_config")
                .is_some_and(serde_json::Value::is_object);
        let inferred_qwen3_vl_deepstack = if wrapper_model_type == Some("qwen3_vl") {
            let vision = root
                .get("vision_config")
                .and_then(serde_json::Value::as_object)
                .ok_or_else(|| {
                    "Qwen3-VL config.json missing object `vision_config` for DeepStack".to_string()
                })?;
            let visual_layers = vision
                .get("deepstack_visual_indexes")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    "Qwen3-VL config.json missing array \
                         `vision_config.deepstack_visual_indexes`"
                        .to_string()
                })?;
            if visual_layers.is_empty() {
                return Err(
                    "Qwen3-VL vision_config.deepstack_visual_indexes must not be empty".to_string(),
                );
            }
            Some(DeepStackConfig {
                // Qwen3-VL injects the ordered vision branches into the first
                // language layers. The actual vision layer indices remain part
                // of the vision artifact identity.
                target_layer_indices: (0..visual_layers.len()).collect(),
                max_visual_positions: super::qwen3_vl::QWEN3_VL_MAX_MERGED_VISUAL_POSITIONS,
            })
        } else {
            None
        };
        // Gemma 4 (`gemma4`, and the 12B `gemma4_unified`) nests its text
        // decoder in `text_config`; the vision and audio towers are not read
        // (#4199).
        let is_gemma4_wrapper = super::gemma4_config::is_wrapper(wrapper_model_type, &root);
        // Llama 4 (`llama4`, issue #4201) nests its text decoder in
        // `text_config`; the vision tower is not read.
        let is_llama4_wrapper = super::llama4_config::is_wrapper(wrapper_model_type, &root);
        // Mistral 3 (`mistral3`, issue #4282) nests a Ministral 3 decoder in
        // `text_config`; the vision tower is not read. Any other nested
        // decoder is refused by name.
        let is_mistral3_wrapper = super::mistral3_config::is_wrapper(wrapper_model_type, &root)?;
        let v = if matches!(
            wrapper_model_type,
            Some("llava" | "llava_next" | "molmo2" | "qwen3_vl")
        ) || is_gemma3_vlm_wrapper
            || is_qwen3_5_vlm_wrapper
            || is_gemma4_wrapper
            || is_llama4_wrapper
            || is_mistral3_wrapper
        {
            let mut text = root
                .get("text_config")
                .and_then(serde_json::Value::as_object)
                .cloned()
                .ok_or_else(|| {
                    format!(
                        "{} config.json missing object `text_config` for the XLA text graph",
                        wrapper_model_type.unwrap_or("VLM")
                    )
                })?;
            if is_gemma3_vlm_wrapper {
                // mlx-vlm's Gemma3 TextConfig supplies these architecture
                // defaults. mlx-community conversions commonly omit them from
                // the nested object, so resolve the same explicit contract here
                // instead of deriving head_dim from hidden_size (Gemma3's q
                // projection width is intentionally smaller than hidden_size).
                let defaults = [
                    ("num_attention_heads", serde_json::json!(8)),
                    ("num_key_value_heads", serde_json::json!(4)),
                    ("head_dim", serde_json::json!(256)),
                    ("rms_norm_eps", serde_json::json!(1.0e-6)),
                    ("vocab_size", serde_json::json!(262_208)),
                    ("rope_theta", serde_json::json!(1_000_000.0)),
                    ("rope_local_base_freq", serde_json::json!(10_000.0)),
                    ("query_pre_attn_scalar", serde_json::json!(256.0)),
                    ("sliding_window", serde_json::json!(1024)),
                    ("sliding_window_pattern", serde_json::json!(6)),
                ];
                for (name, value) in defaults {
                    text.entry(name.to_string()).or_insert(value);
                }
            }
            if is_mistral3_wrapper {
                super::mistral3_config::inherit_from_wrapper(&mut text, &root);
            }
            if mlxcel_model_spec::config_defaults::is_llava_text_defaults_wrapper(
                wrapper_model_type,
            ) {
                // LLaVA-1.5-7B conversions leave the Llama architecture fields
                // implicit; resolve the declared model type's HF defaults (#3366).
                mlxcel_model_spec::config_defaults::apply_llava_text_config_defaults(&mut text);
            }
            // mlx-community quantized VLMs commonly keep the affine scheme at
            // the wrapper level even though the tensors belong to the nested
            // language model.
            if !text.contains_key("quantization")
                && let Some(quantization) = root.get("quantization")
            {
                text.insert("quantization".to_string(), quantization.clone());
            }
            serde_json::Value::Object(text)
        } else {
            root
        };

        let model_type = v.get("model_type").and_then(serde_json::Value::as_str);

        // A dense family that differs from Llama only in configuration is a row
        // of the descriptor table (#4194). GraniteMoE takes the Granite row for
        // its block; its MoE FFN is read further down.
        let family = super::dense_family::block_lookup(model_type);

        // The checkpoint tensor naming: the family row's scheme, else the
        // standard HF Llama layout. Loader-only (see [`WeightScheme`]), so it
        // never changes the emitted graph.
        let weight_scheme = if let Some(family) = family {
            family.weight_scheme
        } else {
            match model_type {
                Some("molmo2_text") if is_molmo2 => WeightScheme::Molmo2,
                Some("molmo") => WeightScheme::Molmo,
                Some("kimi_linear") => WeightScheme::KimiLinear,
                _ => WeightScheme::Llama,
            }
        };

        // Qwen4-MoE (issue #4196) wraps the Qwen3.5 hybrid but adds mixers the
        // emitter does not have; refuse it by name before any field is read.
        if matches!(model_type, Some("qwen4_moe" | "qwen4_moe_text")) {
            return Err(
                "Qwen4-MoE adds hyper-connections (`hc_count` residual streams mixed \
                        by `attn_hyper_connection` / `mlp_hyper_connection`), n-gram \
                        embeddings and a sparse attention indexer to the Qwen3.5 hybrid; the \
                        OpenXLA emitter has none of them, so serve it on the MLX backend"
                    .to_string(),
            );
        }

        // MLX quantization: the shared descriptor (issue #4193), with what the
        // OpenXLA loader cannot dequantize refused here by name. The loader
        // dequantizes the packed weights; the emitted graph is unchanged.
        let quantization = super::quant_plan::parse_quantization(&v)?;

        // Mamba2 (issue #3338) has no attention fields at all; its config is
        // built by its own reader.
        if model_type == Some("falcon_h1") {
            return super::falcon_h1_config::from_json(&v, quantization);
        }
        if model_type == Some("plamo2") {
            return super::plamo2_config::from_json(&v, quantization);
        }
        if model_type == Some("jamba") {
            return super::jamba_config::from_json(&v, quantization);
        }
        if model_type == Some("rwkv7") {
            return super::rwkv7_config::from_json(&v, quantization);
        }
        if model_type == Some("nemotron_h") {
            return super::nemotron_h_config::from_json(&v, quantization);
        }
        // GraniteMoeHybrid (issue #4200): Mamba2 and NoPE attention layers on
        // the Nemotron-H hybrid loop, each followed by a dense or MoE FFN.
        if model_type == Some("granitemoehybrid") {
            return super::nemotron_h_config::granite_hybrid_from_json(&v, quantization);
        }
        // LFM2 / LFM2-MoE (issue #4200): gated short-conv and attention layers.
        if matches!(model_type, Some("lfm2" | "lfm2_moe")) {
            return super::lfm2_config::from_json(&v, quantization);
        }
        if model_type == Some("mamba2") {
            return mamba2_from_json(&v, quantization);
        }
        if matches!(model_type, Some("mamba" | "falcon_mamba")) {
            return mamba1_from_json(&v, quantization);
        }
        if model_type == Some("recurrent_gemma") {
            return recurrent_gemma_from_json(&v, quantization);
        }
        // Kimi-Linear (issue #3354) interleaves KDA delta-rule layers with MLA
        // attention and a sigmoid-routed MoE; its reader builds all of that.
        if model_type == Some("kimi_linear") {
            return super::kimi_linear_config::from_json(&v, quantization);
        }
        // Only the Mamba2 reader understands the quoted `Infinity`/`NaN`
        // spelling. Every reader below would see a string where a number was
        // written, treat an optional field as absent and take its default, so
        // refuse the document rather than load it with a changed value.
        if quoted_non_finite {
            return Err(format!(
                "config.json has a bare Infinity or NaN number, which model_type {} \
                 does not accept",
                model_type.unwrap_or("(unset)")
            ));
        }
        // Qwen3-Next / Qwen3.5 text hybrids (issue #3353): GatedDeltaNet layers
        // interleaved with gated full attention.
        if model_type == Some("qwen3_next") {
            return super::qwen3_next_config::from_json(
                &v,
                quantization,
                super::qwen3_next_config::Flavor::Qwen3Next,
            );
        }
        if matches!(model_type, Some("qwen3_5_text" | "qwen3_5_moe_text")) {
            return super::qwen3_next_config::from_json(
                &v,
                quantization,
                super::qwen3_next_config::Flavor::Qwen35,
            );
        }

        // transformers 5 configs keep RoPE under a nested `rope_parameters`
        // block (ministral-3, the per-layer-type OLMo 3 form). Lift it into the
        // flat `rope_theta` / `partial_rotary_factor` / `rope_scaling` /
        // `rope_local_base_freq` keys with the lift the MLX configs use (#4195).
        // The nested values win over flat ones (#4245). Only the dense reader
        // below sees this copy; the family readers above lift or parse their own
        // blocks.
        let lifted = {
            let mut lifted = v.clone();
            mlxcel_core::rope_parameters::lift_rope_parameters(&mut lifted);
            // A family with its own field names (OLMo) is then rewritten into
            // the Hugging Face Llama names, which keep only the flat base.
            match family.and_then(|f| f.canonicalize) {
                Some(canonicalize) => canonicalize(&lifted)?,
                None => lifted,
            }
        };
        let v = &lifted;
        let u = |k: &str| -> Result<usize, String> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
                .ok_or_else(|| format!("config.json missing integer `{k}`"))
        };
        let f = |k: &str| -> Result<f64, String> {
            v.get(k)
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("config.json missing number `{k}`"))
        };
        let ob = |k: &str| -> Option<bool> { v.get(k).and_then(serde_json::Value::as_bool) };
        let of = |k: &str| -> Option<f64> { v.get(k).and_then(serde_json::Value::as_f64) };
        let ou = |k: &str| -> Option<usize> {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .map(|x| x as usize)
        };
        // Some arches use alternate field names (ExaOne 3.x: `num_layers`), so this
        // reads the first present of a key list.
        let u_any = |keys: &[&str]| -> Result<usize, String> {
            keys.iter()
                .find_map(|k| v.get(*k).and_then(serde_json::Value::as_u64))
                .map(|x| x as usize)
                .ok_or_else(|| format!("config.json missing integer among {keys:?}"))
        };

        let hidden = u("hidden_size")?;
        let n_q = u("num_attention_heads")?;
        // head_dim is explicit in recent configs; otherwise it is hidden / heads.
        let mut head_dim = ou("head_dim").unwrap_or(hidden / n_q.max(1));
        // ExaOne 3.x uses `num_layers` in place of `num_hidden_layers`.
        let n_layers = check_layer_count(u_any(&["num_hidden_layers", "num_layers"])?)?;
        let declared_deepstack = match (
            v.get("deepstack_language_layer_indices"),
            v.get("deepstack_max_visual_positions"),
        ) {
            (None | Some(serde_json::Value::Null), None | Some(serde_json::Value::Null)) => None,
            (Some(value), Some(max_visual_positions))
                if !value.is_null() && !max_visual_positions.is_null() =>
            {
                let layers = value
                    .as_array()
                    .ok_or_else(|| {
                        "config.json deepstack_language_layer_indices must be an integer array"
                            .to_string()
                    })?
                    .iter()
                    .map(|value| {
                        value.as_u64().map(|layer| layer as usize).ok_or_else(|| {
                            "config.json deepstack_language_layer_indices must contain non-negative integers"
                                .to_string()
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let max_visual_positions = max_visual_positions.as_u64().ok_or_else(|| {
                    "config.json deepstack_max_visual_positions must be a positive integer"
                        .to_string()
                })? as usize;
                let config = DeepStackConfig {
                    target_layer_indices: layers,
                    max_visual_positions,
                };
                // Capacity is selected by RuntimeConfig after parsing. Validate
                // only intrinsic schema facts here so a 512-token graph may
                // legitimately declare a compact visual maximum above the
                // historical 256-token default.
                config.validate_structure(n_layers)?;
                Some(config)
            }
            _ => {
                return Err(
                    "config.json must declare DeepStack layer indices and max visual positions together"
                        .to_string(),
                );
            }
        };
        let deepstack = match (inferred_qwen3_vl_deepstack, declared_deepstack) {
            (Some(inferred), None) => {
                inferred.validate_structure(n_layers)?;
                Some(inferred)
            }
            (Some(_), Some(_)) => {
                return Err(
                    "Qwen3-VL DeepStack mapping is architecture-defined and must not be \
                     overridden in text_config"
                        .to_string(),
                );
            }
            (None, declared) => declared,
        };

        // Norm epsilon: `rms_norm_eps` (RMSNorm archs), else `layer_norm_eps`
        // (Cohere / StableLM LayerNorm), else `layer_norm_epsilon` (ExaOne), else
        // `norm_epsilon` (StarCoder2).
        let eps = of("rms_norm_eps")
            .or_else(|| of("layer_norm_eps"))
            .or_else(|| of("layer_norm_epsilon"))
            .or_else(|| of("norm_epsilon"))
            .ok_or(
                "config.json missing a norm epsilon (rms_norm_eps / layer_norm_eps / \
                 layer_norm_epsilon / norm_epsilon)",
            )? as f32;

        // Architecture-family flags, defaulted to the Llama baseline and overridden
        // per model_type below. `tie_default` is the arch's `tie_word_embeddings`
        // default (an explicit config field always wins).
        let mut qkv_bias = false;
        let mut tie_default = true;
        // The HF `default_theta` for a family whose configs omit `rope_theta`.
        let mut rope_theta_default: Option<f64> = None;
        let mut embed_scale = false;
        let mut norm_one_plus = false;
        let mut mlp_geglu = false;
        let mut norm_style = NormStyle::Plain;
        let mut qk_norm: Option<QkNorm> = None;
        let mut rope_local_base: Option<f64> = None;
        let mut query_pre_attn_scalar: Option<f64> = None;
        let mut attn_logit_softcap: Option<f32> = None;
        let mut final_logit_softcap: Option<f32> = None;
        let mut sliding_window: Option<usize> = None;
        let mut sliding_pattern = 2usize;
        let mut embeddings_prefill_uses_authoritative_mask = false;
        let mut use_rope_layers: Option<Vec<bool>> = None;
        // issue #498 dense arch pack flags.
        let mut layernorm = false;
        let mut norm_bias = false;
        let mut parallel_block = false;
        let mut attn_o_bias = false;
        let mut mlp_bias = false;
        let mut dense_mlp = false;
        let mut rope_interleaved = false;
        let mut rotary_dim: Option<usize> = None;
        let mut rope_on_sliding_only = false;
        let mut qk_norm_after_rope = false;
        let mut norm_weightless = false;
        let mut rope_base = mlxcel_model_spec::dense_family::RopeBase::Theta;
        let mut attention_multiplier: Option<f64> = None;
        let mut embedding_multiplier: Option<f32> = None;
        let mut residual_multiplier: Option<f32> = None;
        let mut logit_mul: Option<f32> = None;
        let mut logit_div: Option<f32> = None;
        let mut fused_qkv = false;
        let mut fused_gate_up = false;
        let mut attn_sinks = false;
        let mut mla: Option<MlaConfig> = None;
        // The per-layer attention table and block extras of a heterogeneous
        // family (Gemma 4, #4199), set through its dense family row. gpt-oss
        // stores a table for a schedule that does not alternate.
        let mut layer_attn_table = None;
        let mut value_norm = false;
        let mut layer_scalar = false;
        let mut per_layer_input = None;
        let mut layer_mlp_widths = None;
        let mut attn_temperature = None;
        // A table family's MoE FFN (Gemma 4 26B-A4B, #4233).
        let mut family_moe: Option<MoeConfig> = None;

        // Read a Gemma family's soft-caps + query scale (shared by gemma2 / gemma3).
        // Gemma3's soft-caps are null, so this yields `None` there.
        let read_gemma_common =
            |qpa: &mut Option<f64>, asc: &mut Option<f32>, fsc: &mut Option<f32>| {
                *qpa = Some(of("query_pre_attn_scalar").unwrap_or(head_dim as f64));
                *asc = of("attn_logit_softcapping").map(|x| x as f32);
                *fsc = of("final_logit_softcapping").map(|x| x as f32);
            };

        // Partial-RoPE width from `partial_rotary_factor` (only when < 1).
        let partial_rotary = |default: f64| -> Option<usize> {
            let prf = of("partial_rotary_factor").unwrap_or(default);
            (prf < 1.0).then_some((head_dim as f64 * prf) as usize)
        };

        // A table family resolves every per-family value from its row.
        if let Some(family) = family {
            let settings = family.settings(&super::dense_family::FamilyInput {
                config: v,
                hidden,
                head_dim,
                n_layers,
            })?;
            qkv_bias = settings.qkv_bias;
            attn_o_bias = settings.attn_o_bias;
            mlp_bias = settings.mlp_bias;
            tie_default = settings.tie_default;
            norm_style = settings.norm_style;
            layernorm = settings.layernorm;
            norm_bias = settings.norm_bias;
            norm_weightless = settings.norm_weightless;
            parallel_block = settings.parallel_block;
            qk_norm = settings.qk_norm;
            qk_norm_after_rope = settings.qk_norm_after_rope;
            rope_interleaved = settings.rope_interleaved;
            rotary_dim = settings.rotary_dim;
            rope_on_sliding_only = settings.rope_on_sliding_only;
            rope_base = settings.rope_base;
            dense_mlp = settings.dense_mlp;
            fused_qkv = settings.fused_qkv;
            fused_gate_up = settings.fused_gate_up;
            sliding_window = settings.sliding_window;
            sliding_pattern = settings.sliding_pattern;
            attention_multiplier = settings.attention_multiplier;
            embedding_multiplier = settings.embedding_multiplier;
            residual_multiplier = settings.residual_multiplier;
            logit_mul = settings.logit_mul;
            logit_div = settings.logit_div;
            embed_scale = settings.embed_scale;
            mlp_geglu = settings.mlp_geglu;
            final_logit_softcap = settings.final_logit_softcap;
            rope_local_base = settings.rope_local_base;
            layer_attn_table = settings.layer_attn_table;
            value_norm = settings.value_norm;
            layer_scalar = settings.layer_scalar;
            per_layer_input = settings.per_layer_input;
            layer_mlp_widths = settings.layer_mlp_widths;
            attn_temperature = settings.attn_temperature;
            family_moe = settings.moe;
        }

        match model_type {
            // Resolved from the dense family table above.
            _ if family.is_some() => {}
            Some("qwen2") | Some("qwen2_vl") | Some("qwen2_5_vl") => {
                // Qwen2-VL keeps the Qwen2 language configuration at the wrapper
                // root (unlike LLaVA's nested `text_config`). Its language graph
                // is therefore the ordinary Qwen2 graph with M-RoPE positions.
                qkv_bias = true;
            }
            Some("qwen3" | "qwen3_vl_text") => {
                // Qwen3 drops the Qwen2 bias and adds a per-head q/k RMSNorm (raw
                // weight, over head_dim) before RoPE.
                qk_norm = Some(QkNorm {
                    per_head: true,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
            }
            // Multi-head latent attention families on the standard decoder
            // (issue #4197): one shared MLA reader and attention emit. The MoE
            // FFN of DeepSeek-V2/V3 and GLM-4.7-Flash is built by the `moe`
            // block below; MiniCPM3 is dense and adds the MiniCPM scalars.
            Some(
                family
                @ ("youtu_vl" | "deepseek_v2" | "deepseek_v3" | "glm4_moe_lite" | "minicpm3"),
            ) => {
                let rope = match family {
                    "deepseek_v2" => super::mla_config::MlaRope::Interleaved,
                    "minicpm3" => super::mla_config::MlaRope::HalfSplit,
                    _ => super::mla_config::MlaRope::InterleaveFlag,
                };
                let attention = super::mla_config::mla_attention(v, family, rope)?;
                mla = Some(attention.mla);
                head_dim = attention.head_dim;
                rope_interleaved = attention.rope_interleaved;
                rotary_dim = Some(attention.rotary_dim);
                attention_multiplier = attention.attention_multiplier;
                match family {
                    // HF DeepSeek-V2/V3 and GLM-4.7-Flash default to untied.
                    "deepseek_v2" | "deepseek_v3" | "glm4_moe_lite" => tie_default = false,
                    "minicpm3" => {
                        (embedding_multiplier, residual_multiplier, logit_div) =
                            super::dense_family_readers::minicpm_scalars(
                                &super::dense_family::FamilyInput {
                                    config: v,
                                    hidden,
                                    head_dim,
                                    n_layers,
                                },
                            );
                        // MiniCPM3-4B ships no `rope_theta`; HF reads the
                        // `RotaryEmbeddingConfigMixin.default_theta` of 10000.
                        rope_theta_default = Some(10_000.0);
                    }
                    _ => {}
                }
            }
            Some("gemma") => {
                // Gemma1: Llama-shaped norm placement, but embedding scale, `(1+w)`
                // RMSNorm, and a GeGLU MLP. No soft-caps, sliding, or q/k norm.
                embed_scale = true;
                norm_one_plus = true;
                mlp_geglu = true;
            }
            Some("gemma2") => {
                embed_scale = true;
                norm_one_plus = true;
                mlp_geglu = true;
                norm_style = NormStyle::GemmaFf;
                sliding_pattern = 2;
                // The local-band predicate masks every key to `-1e30` at 0 and
                // wraps above `i32::MAX`, so the window is validated at parse
                // time (issue #2798). The 4096 default always validates.
                mlxcel_core::cache::cache_window(
                    "Gemma 2",
                    ou("sliding_window").unwrap_or(4096),
                    n_layers > 0,
                )?;
                sliding_window = Some(ou("sliding_window").unwrap_or(4096));
                read_gemma_common(
                    &mut query_pre_attn_scalar,
                    &mut attn_logit_softcap,
                    &mut final_logit_softcap,
                );
            }
            Some("gemma3") | Some("gemma3_text") => {
                embed_scale = true;
                norm_one_plus = true;
                mlp_geglu = true;
                norm_style = NormStyle::GemmaFf;
                // Gemma3: per-head `(1+w)` q/k norm, a 5:1 local:global schedule
                // (`sliding_window_pattern` = 6), and a local RoPE base for the
                // sliding layers (`rope_local_base_freq`) distinct from `rope_theta`.
                qk_norm = Some(QkNorm {
                    per_head: true,
                    one_plus: true,
                    weightless: false,
                    rope_layers_only: false,
                });
                sliding_pattern = ou("sliding_window_pattern").unwrap_or(6).max(1);
                mlxcel_core::cache::cache_window(
                    "Gemma 3",
                    ou("sliding_window").unwrap_or(4096),
                    n_layers > 0 && sliding_pattern > 1,
                )?;
                sliding_window = Some(ou("sliding_window").unwrap_or(4096));
                embeddings_prefill_uses_authoritative_mask = true;
                rope_local_base = Some(of("rope_local_base_freq").unwrap_or(10000.0));
                read_gemma_common(
                    &mut query_pre_attn_scalar,
                    &mut attn_logit_softcap,
                    &mut final_logit_softcap,
                );
            }
            Some("smollm3") => {
                // SmolLM3: Llama-shaped, with a per-layer NoPE mask. HF stores
                // `no_rope_layers[li]` as 1 = use RoPE, 0 = NoPE, so it maps directly
                // to `use_rope_layers`.
                if let Some(arr) = v
                    .get("no_rope_layers")
                    .and_then(serde_json::Value::as_array)
                {
                    let flags: Vec<bool> = arr
                        .iter()
                        .map(|x| x.as_i64().map(|n| n != 0).unwrap_or(true))
                        .collect();
                    if flags.iter().any(|&b| !b) {
                        use_rope_layers = Some(flags);
                    }
                }
            }
            Some("olmo2") => {
                // OLMo2: reordered (post) norm and a FLAT q/k RMSNorm over the whole
                // projection (raw weight). No input_layernorm.
                norm_style = NormStyle::OlmoPost;
                qk_norm = Some(QkNorm {
                    per_head: false,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
            }
            Some("olmo3") => {
                // OLMo3: OLMo2 plus a sliding-window schedule. The full-size
                // checkpoints (OLMo 3.1 32B) use yarn RoPE scaling on every layer,
                // as transformers' single `Olmo3RotaryEmbedding` does (#4195).
                norm_style = NormStyle::OlmoPost;
                qk_norm = Some(QkNorm {
                    per_head: false,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
                if let Some(w) = ou("sliding_window") {
                    // OLMo3 marks every `sliding_window_pattern`-th layer global;
                    // the layer_types list (3 sliding : 1 full) implies a period 4.
                    sliding_pattern = ou("sliding_window_pattern").unwrap_or(4).max(1);
                    mlxcel_core::cache::cache_window(
                        "OLMo3",
                        w,
                        n_layers > 0 && sliding_pattern > 1,
                    )?;
                    sliding_window = Some(w);
                }
                rope_local_base = of("rope_local_base_freq");
            }
            Some("phi3" | "phi4mm") => {
                // Fused qkv_proj / gate_up_proj (split at load); RMSNorm; untied.
                fused_qkv = true;
                fused_gate_up = true;
                tie_default = false;
                rotary_dim = partial_rotary(1.0);
            }
            Some("molmo2_text") if is_molmo2 => {
                // Molmo2 reuses the shared dense text graph: plain pre-norm,
                // fused QKV, per-head raw q/k RMSNorm, and fused SwiGLU. Its
                // checkpoint names and gate/up half ordering are loader-only
                // differences captured by WeightScheme::Molmo2.
                fused_qkv = true;
                fused_gate_up = true;
                tie_default = false;
                qk_norm = Some(QkNorm {
                    per_head: true,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
            }
            Some("molmo") => {
                rope_interleaved = match v.get("rope_impl").and_then(serde_json::Value::as_str) {
                    None | Some("llama") => false,
                    Some("interleave") => true,
                    Some(other) => {
                        return Err(format!(
                            "Molmo v1 XLA requires rope_impl = \"llama\" or \"interleave\", got {other:?}"
                        ));
                    }
                };
                if v.get("qkv_bias").and_then(serde_json::Value::as_bool) == Some(false) {
                    return Err("Molmo v1 XLA requires qkv_bias = true".to_string());
                }
                if !matches!(
                    v.get("layer_norm_type").and_then(serde_json::Value::as_str),
                    None | Some("rms")
                ) {
                    return Err("Molmo v1 XLA requires layer_norm_type = \"rms\"".to_string());
                }
                if v.get("tie_word_embeddings")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true)
                    || v.get("weight_tying").and_then(serde_json::Value::as_bool) == Some(true)
                {
                    return Err("Molmo v1 XLA requires an untied output head".to_string());
                }
                qkv_bias = true;
                tie_default = false;
                fused_qkv = true;
                fused_gate_up = true;
            }
            // MoE families (issues #500 / #501 / #4196). The attention flags are set
            // here; the MoE FFN itself is built by the `moe` block below. Mixtral is
            // Llama-style attention (no bias, plain RoPE); Qwen2-MoE is Qwen2
            // attention (q/k/v bias); Qwen3-MoE is Qwen3 attention (per-head q/k
            // RMSNorm, no bias); OLMoE is standard pre-norm attention with a flat
            // q/k RMSNorm. GLM-4.5 adds a q/k/v bias and partial RoPE, dots.llm1
            // the Qwen3 q/k norm, and ERNIE-4.5-MoE interleaved RoPE. Families whose
            // attention or routing the shared core / MoE primitive does not
            // reproduce are refused with a specific message rather than mis-emitted.
            Some("mixtral") => {}
            Some("qwen2_moe") => {
                qkv_bias = true;
            }
            Some("qwen3_moe") => {
                // Qwen3 attention: a per-head q/k RMSNorm (raw weight, over head_dim)
                // before RoPE, and no q/k/v bias. The MoE FFN is built below.
                qk_norm = Some(QkNorm {
                    per_head: true,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
            }
            Some("olmoe") => {
                // OLMoE attention: a FLAT q/k RMSNorm (raw weight, over the whole
                // projection, like OLMo2) before RoPE, on the standard pre-norm block.
                // `clip_qkv` (q/k/v projection clamping) has no emit: reject it
                // rather than silently drop the clamp.
                qk_norm = Some(QkNorm {
                    per_head: false,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
                if of("clip_qkv").is_some() {
                    return Err("the OpenXLA emitter does not support OLMoE `clip_qkv` \
                                (q/k/v projection clamping)"
                        .to_string());
                }
            }
            Some("glm4_moe") => {
                // GLM-4.5: q/k/v bias, RoPE over the first
                // `partial_rotary_factor` of each head in the layout the MLX
                // model shares, and an optional per-head q/k RMSNorm. Untied by
                // default.
                rope_interleaved =
                    mlxcel_model_spec::dense_family::GLM4_MOE_ROPE_LAYOUT.mlx_traditional();
                qkv_bias = ob("attention_bias").unwrap_or(false);
                rotary_dim = partial_rotary(1.0);
                if ob("use_qk_norm") == Some(true) {
                    qk_norm = Some(QkNorm {
                        per_head: true,
                        one_plus: false,
                        weightless: false,
                        rope_layers_only: false,
                    });
                }
                tie_default = false;
            }
            Some("dots1") => {
                // dots.llm1: Qwen3 attention (per-head q/k RMSNorm), untied.
                qkv_bias = ob("attention_bias").unwrap_or(false);
                qk_norm = Some(QkNorm {
                    per_head: true,
                    one_plus: false,
                    weightless: false,
                    rope_layers_only: false,
                });
                tie_default = false;
            }
            Some("ernie4_5_moe") => {
                // ERNIE-4.5: interleaved (GPT-J-style) RoPE, no bias, tied.
                if ob("use_bias") == Some(true) {
                    return Err("the OpenXLA emitter does not support ERNIE-4.5-MoE \
                                `use_bias = true` (projection biases on every linear)"
                        .to_string());
                }
                rope_interleaved = true;
            }
            Some("phimoe") => {
                return Err("PhiMoE (Phi-3.5-MoE) routes with sparsemixer (a two-step \
                            masked top-2 selection), which neither the softmax nor the \
                            sigmoid router of the shared MoE FFN primitive reproduces"
                    .to_string());
            }
            Some("gpt_oss") => {
                // gpt-oss (issue #4198): per-head attention sinks, q/k/v and
                // o_proj biases (`attention_bias`, true in every release),
                // untied, and the `layer_types` sliding / full schedule. The
                // clamped SwiGLU experts are the MoE reader's.
                let ab = ob("attention_bias").unwrap_or(true);
                qkv_bias = ab;
                attn_o_bias = ab;
                attn_sinks = true;
                tie_default = false;
                let schedule = super::moe_families::gpt_oss_attention_schedule(
                    v,
                    n_layers,
                    u("num_key_value_heads")?,
                    head_dim,
                )?;
                sliding_window = schedule.sliding_window;
                sliding_pattern = schedule.sliding_pattern;
                layer_attn_table = schedule.table;
            }
            other => {
                // The table families are listed from the table itself, so a
                // new row shows up here without editing this message.
                return Err(format!(
                    "the OpenXLA emitter supports the dense architectures {}, Qwen2, \
                     Qwen3, Gemma1/2/3, SmolLM3, OLMo2/3, Phi3, Phi4MM, Molmo, and Molmo2, plus \
                     the Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, GLM-4.5, dots.llm1, \
                     ERNIE-4.5-MoE, GraniteMoE, gpt-oss, and Llama 4 (text) \
                     mixture-of-experts architectures, \
                     plus the multi-head latent attention families DeepSeek-V2, \
                     DeepSeek-V3, GLM-4.7-Flash, MiniCPM3, and Youtu-VL, \
                     and the LFM2, LFM2-MoE, and GraniteMoeHybrid hybrids; \
                     config.json model_type = {other:?} (other MoE / MLA / \
                     novel-activation variants are follow-ups)",
                    super::dense_family::supported_labels()
                ));
            }
        }

        // Out-of-scope deltas an emit would get wrong are rejected rather than
        // silently dropped: an o_proj / MLP bias on an arch with no emit for it (the
        // #498 bias-bearing arches set the flag themselves and are exempt), and a
        // non-SwiGLU activation on a non-GeGLU, non-dense family (Gemma drives its
        // GeGLU with `mlp_geglu`, StarCoder2 its dense GELU with `dense_mlp`).
        if ob("attention_out_bias") == Some(true) && !attn_o_bias {
            return Err(
                "the OpenXLA emitter has no attention output (o_proj) bias for this \
                 architecture; config.json attention_out_bias = true is a follow-up"
                    .to_string(),
            );
        }
        if ob("mlp_bias") == Some(true) && !mlp_bias {
            return Err(
                "the OpenXLA emitter has no MLP bias for this architecture; \
                 config.json mlp_bias = true is a follow-up"
                    .to_string(),
            );
        }
        if !mlp_geglu && !dense_mlp {
            let act = v
                .get("hidden_act")
                .or_else(|| v.get("activation_function"))
                .and_then(serde_json::Value::as_str);
            if let Some(a) = act
                && a != "silu"
            {
                return Err(format!(
                    "the OpenXLA emitter emits a SwiGLU (silu) MLP for this architecture; \
                     config.json activation = {a:?} is unsupported"
                ));
            }
        }

        // rope_scaling is optional: absent -> plain RoPE (Qwen2.5, plain Llama).
        // The reader lives in `rope_config` (#4195): plain / default /
        // in-context dynamic, llama3, yarn and longrope; any other scheme fails
        // by name.
        let rope_scaling = v.get("rope_scaling");
        let rope = super::rope_config::rope_scaling_from_json(
            rope_scaling,
            &super::rope_config::RopeContext {
                model_type,
                rotary_width: rotary_dim.unwrap_or(head_dim),
                max_position_embeddings: ou("max_position_embeddings"),
                original_max_position_embeddings: ou("original_max_position_embeddings"),
                phi4mm: is_phi4mm,
            },
        )?;

        // The RoPE base: `rope_theta`, stretched once by a fixed NTK alpha for a
        // family whose facts say so (HunYuan dense, #4194).
        let rope_theta = super::rope_config::rope_base_from_json(
            rope_base,
            rope_scaling,
            // Only an absent or null `rope_theta` takes the family default; any
            // other non-number is refused by `f`.
            match (
                v.get("rope_theta").filter(|x| !x.is_null()),
                rope_theta_default,
            ) {
                (None, Some(default)) => default,
                _ => f("rope_theta")?,
            },
            rotary_dim.unwrap_or(head_dim),
        )?;

        let mrope = match rope_scaling.and_then(|scaling| scaling.get("mrope_section")) {
            None => None,
            Some(section) => {
                let values = section.as_array().ok_or_else(|| {
                    "config.json rope_scaling.mrope_section must be an integer array".to_string()
                })?;
                if values.len() != 3 {
                    return Err(format!(
                        "config.json rope_scaling.mrope_section must contain exactly 3 T/H/W axes, got {}",
                        values.len()
                    ));
                }
                let mut sections = [0usize; 3];
                for (axis, value) in values.iter().enumerate() {
                    let width = value.as_u64().ok_or_else(|| {
                        format!(
                            "config.json rope_scaling.mrope_section[{axis}] must be a positive integer"
                        )
                    })?;
                    sections[axis] = usize::try_from(width).map_err(|_| {
                        format!("config.json rope_scaling.mrope_section[{axis}] does not fit usize")
                    })?;
                    if sections[axis] == 0 {
                        return Err(format!(
                            "config.json rope_scaling.mrope_section[{axis}] must be positive"
                        ));
                    }
                }
                let rotary_width = rotary_dim.unwrap_or(head_dim);
                if rotary_width == 0 || !rotary_width.is_multiple_of(2) {
                    return Err(format!(
                        "M-RoPE rotary width {rotary_width} must be a positive even value"
                    ));
                }
                let section_sum = sections.iter().try_fold(0usize, |sum, &width| {
                    sum.checked_add(width)
                        .ok_or_else(|| "M-RoPE section sum overflowed".to_string())
                })?;
                if section_sum != rotary_width / 2 {
                    return Err(format!(
                        "M-RoPE T/H/W sections {sections:?} sum to {section_sum}, expected rotary_width/2 = {}",
                        rotary_width / 2
                    ));
                }
                let supported_family = matches!(
                    model_type,
                    Some("qwen2" | "qwen2_vl" | "qwen2_5_vl" | "qwen3" | "qwen3_vl_text")
                );
                if !supported_family {
                    return Err(format!(
                        "M-RoPE sections are only supported by the Qwen2/Qwen3 language backbone, got model_type={model_type:?}"
                    ));
                }
                let interleaved = rope_scaling
                    .and_then(|scaling| scaling.get("mrope_interleaved"))
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(matches!(model_type, Some("qwen3" | "qwen3_vl_text")));
                Some(MropeConfig {
                    sections,
                    layout: if interleaved {
                        MropeLayout::Interleaved
                    } else {
                        MropeLayout::Chunked
                    },
                })
            }
        };
        // The M-RoPE path builds its angles in-graph from `inv_freq` and has no
        // attention-factor multiply, so a scaled table with a magnitude
        // correction would be served without it.
        if mrope.is_some()
            && matches!(
                rope,
                RopeScaling::Yarn { .. } | RopeScaling::LongRope { .. }
            )
        {
            return Err(
                "M-RoPE sections combined with yarn or longrope RoPE scaling are not supported \
                 by the OpenXLA emitter"
                    .to_string(),
            );
        }

        // MoE FFN (issues #500 / #501 / #4196). A recognized MoE `model_type` builds a
        // `MoeConfig`; the FFN then routes the top-k of N experts. The router does a
        // softmax over ALL experts BEFORE the top-k (`scoring_func = "softmax"`), so
        // the primitive is shared across Mixtral / Qwen2-MoE / Qwen3-MoE / OLMoE. Field
        // names differ per family (Mixtral `num_local_experts` + `intermediate_size`;
        // Qwen2/3-MoE `num_experts` + `moe_intermediate_size`; OLMoE `num_experts` +
        // `intermediate_size`), so each is read explicitly rather than guessed.
        let moe = match model_type {
            Some("mixtral") => Some(MoeConfig {
                n_experts: u("num_local_experts")?,
                top_k: u("num_experts_per_tok")?,
                // Mixtral's experts use `intermediate_size` (no `moe_intermediate_size`).
                intermediate: u("intermediate_size")?,
                // Mixtral always renormalizes the selected top-k routing weights.
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
                scoring: MoeScoring::Softmax,
                expert_act: ExpertAct::SwiGlu,
                shared: None,
                first_k_dense: 0,
                layer_mask: None,
                weight_prefix: "block_sparse_moe",
                names: MoeTensorNames::SWITCH_MLP,
                expert_bias: false,
                parallel_dense: false,
            }),
            Some("qwen2_moe") => Some(MoeConfig {
                n_experts: u("num_experts")?,
                top_k: u("num_experts_per_tok")?,
                intermediate: u("moe_intermediate_size")?,
                norm_topk_prob: v
                    .get("norm_topk_prob")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
                routed_scaling_factor: 1.0,
                scoring: MoeScoring::Softmax,
                expert_act: ExpertAct::SwiGlu,
                shared: Some(SharedExpertConfig {
                    intermediate: u("shared_expert_intermediate_size")?,
                    // Qwen2-MoE gates the shared expert by sigmoid(x @ Wg^T).
                    gated: true,
                }),
                first_k_dense: 0,
                layer_mask: None,
                weight_prefix: "mlp",
                names: MoeTensorNames::SWITCH_MLP,
                expert_bias: false,
                parallel_dense: false,
            }),
            Some("qwen3_moe") => {
                // The shipped Qwen3-MoE checkpoints are all-MoE (`decoder_sparse_step`
                // = 1, empty `mlp_only_layers`). An interleaved dense/MoE schedule is
                // not expressible by the leading-dense `first_k_dense` prefix, so it is
                // rejected here rather than mis-routed.
                let step = ou("decoder_sparse_step").unwrap_or(1);
                let mlp_only = v
                    .get("mlp_only_layers")
                    .and_then(serde_json::Value::as_array)
                    .is_some_and(|a| !a.is_empty());
                if step != 1 || mlp_only {
                    return Err("the OpenXLA emitter supports all-MoE Qwen3-MoE \
                                (decoder_sparse_step = 1, empty mlp_only_layers); an \
                                interleaved dense/MoE layer schedule is not supported"
                        .to_string());
                }
                Some(MoeConfig {
                    n_experts: u("num_experts")?,
                    top_k: u("num_experts_per_tok")?,
                    intermediate: u("moe_intermediate_size")?,
                    // Qwen3-MoE reads the renormalization flag (softmax-before-top-k).
                    norm_topk_prob: v
                        .get("norm_topk_prob")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false),
                    routed_scaling_factor: 1.0,
                    scoring: MoeScoring::Softmax,
                    expert_act: ExpertAct::SwiGlu,
                    // Qwen3-MoE has no shared expert.
                    shared: None,
                    first_k_dense: 0,
                    layer_mask: None,
                    weight_prefix: "mlp",
                    names: MoeTensorNames::SWITCH_MLP,
                    expert_bias: false,
                    parallel_dense: false,
                })
            }
            Some("olmoe") => Some(MoeConfig {
                n_experts: u("num_experts")?,
                top_k: u("num_experts_per_tok")?,
                // OLMoE's experts use `intermediate_size` (no `moe_intermediate_size`).
                intermediate: u("intermediate_size")?,
                norm_topk_prob: v
                    .get("norm_topk_prob")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false),
                routed_scaling_factor: 1.0,
                scoring: MoeScoring::Softmax,
                expert_act: ExpertAct::SwiGlu,
                // OLMoE has no shared expert.
                shared: None,
                first_k_dense: 0,
                layer_mask: None,
                weight_prefix: "mlp",
                names: MoeTensorNames::SWITCH_MLP,
                expert_bias: false,
                parallel_dense: false,
            }),
            Some("glm4_moe" | "dots1") => Some(super::moe_families::deepseek_sigmoid_moe(
                v,
                if model_type == Some("dots1") {
                    "dots1"
                } else {
                    "glm4_moe"
                },
            )?),
            // DeepSeek-V3 and GLM-4.7-Flash route like GLM-4.5 (grouped sigmoid
            // with a correction bias); DeepSeek-V2 softmax-routes (issue #4197).
            Some("deepseek_v3") => {
                Some(super::moe_families::deepseek_sigmoid_moe(v, "deepseek_v3")?)
            }
            Some("glm4_moe_lite") => Some(super::moe_families::deepseek_sigmoid_moe(
                v,
                "glm4_moe_lite",
            )?),
            Some("deepseek_v2") => Some(super::moe_families::deepseek_v2_moe(v)?),
            Some("ernie4_5_moe") => Some(super::moe_families::ernie4_5_moe(v, n_layers)?),
            Some("granitemoe") => Some(super::moe_families::granitemoe(v)?),
            Some("gpt_oss") => Some(super::moe_families::gpt_oss(v)?),
            Some("llama4_text") => Some(super::moe_families::llama4(v, n_layers)?),
            _ => family_moe,
        };
        // The stacked expert biases (`MoeConfig::expert_bias`) are read and
        // added per expert of a stacked bank only.
        if let Some(m) = &moe
            && m.expert_bias
            && !matches!(m.names.bank, super::moe_families::ExpertBank::Stacked(_))
        {
            return Err("MoE expert biases need a stacked expert bank".to_string());
        }
        // Tied (share `embed` for the head) vs untied (separate `lm_head.weight`).
        // HF `PretrainedConfig` defaults this to `true`, but some arches default
        // untied (`tie_default`); an explicit config field always wins.
        let tie_word_embeddings = ob("tie_word_embeddings").unwrap_or(tie_default);
        let phi4_lora = if is_phi4mm {
            let parse = |name: &str| -> Result<(usize, f32), String> {
                let lora = v
                    .get(name)
                    .and_then(serde_json::Value::as_object)
                    .ok_or_else(|| format!("Phi4MM config missing object `{name}`"))?;
                let rank = lora
                    .get("r")
                    .and_then(serde_json::Value::as_u64)
                    .and_then(|value| usize::try_from(value).ok())
                    .filter(|rank| *rank > 0)
                    .ok_or_else(|| format!("Phi4MM `{name}.r` must be positive"))?;
                let alpha = lora
                    .get("lora_alpha")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|alpha| alpha.is_finite() && *alpha > 0.0)
                    .ok_or_else(|| {
                        format!("Phi4MM `{name}.lora_alpha` must be positive and finite")
                    })?;
                Ok((rank, (alpha / rank as f64) as f32))
            };
            let (speech_rank, speech_scale) = parse("speech_lora")?;
            let (vision_rank, vision_scale) = parse("vision_lora")?;
            Some(Phi4LoraConfig {
                speech_rank,
                speech_scale,
                vision_rank,
                vision_scale,
            })
        } else {
            None
        };

        // Llama 4's dense (non-MoE) layers use `intermediate_size_mlp`;
        // `intermediate_size` is the routed and shared expert width (#4201).
        let intermediate = if model_type == Some("llama4_text") {
            ou("intermediate_size_mlp")
                .unwrap_or(mlxcel_model_spec::llama4::DEFAULT_INTERMEDIATE_SIZE_MLP)
        } else {
            u("intermediate_size")?
        };
        let intermediate = if model_type == Some("molmo") {
            if !intermediate.is_multiple_of(2) {
                return Err(format!(
                    "Molmo fused intermediate_size={intermediate} must be even"
                ));
            }
            intermediate / 2
        } else {
            intermediate
        };

        Ok(Config {
            context_capacity: crate::DEFAULT_CONTEXT_CAPACITY,
            hidden,
            inter: intermediate,
            n_layers,
            n_q,
            n_kv: u("num_key_value_heads")?,
            head_dim,
            eps,
            rope_theta,
            vocab: u("vocab_size")?,
            rope,
            qkv_bias,
            tie_word_embeddings,
            quantization,
            embed_scale,
            norm_one_plus,
            mlp_geglu,
            norm_style,
            qk_norm,
            rope_local_base,
            query_pre_attn_scalar,
            attn_logit_softcap,
            final_logit_softcap,
            sliding_window,
            sliding_pattern,
            embeddings_prefill_uses_authoritative_mask,
            use_rope_layers,
            mrope,
            mla,
            deepstack,
            moe,
            weight_scheme,
            layernorm,
            norm_bias,
            parallel_block,
            attn_o_bias,
            mlp_bias,
            dense_mlp,
            dense_mlp_activation: DenseMlpActivation::Gelu,
            rope_interleaved,
            rotary_dim,
            rope_on_sliding_only,
            qk_norm_after_rope,
            norm_weightless,
            attention_multiplier,
            embedding_multiplier,
            residual_multiplier,
            logit_mul,
            logit_div,
            fused_qkv,
            fused_gate_up,
            phi4_lora,
            projection_layout: ProjectionLayout::OutIn,
            detach_shared_projections: false,
            metal_router: false,
            packed_args: false,
            packed_experts: false,
            packed_expert_specs: PackedExpertSpecs::new(),
            packed_ple: false,
            native_head: false,
            quant_scale_dtype: super::QuantScaleDtype::F16,
            ssm: None,
            falcon_h1: None,
            plamo2: None,
            rwkv7: None,
            delta: None,
            delta_fused_proj: false,
            q_gate: false,
            attn_sinks,
            layer_mixers: vec![MixerKind::Attention; n_layers],
            rglru: None,
            layer_attn_table,
            value_norm,
            layer_scalar,
            per_layer_input,
            layer_mlp_widths,
            short_conv: None,
            attn_temperature,
            layer_loop: None,
        })
    }

    /// Read and parse a model's `config.json` from its directory.
    ///
    /// A Falcon-H1 config then adopts the muP contract of its checkpoint
    /// (raw Hugging Face or mlx-lm conversion), read from the `conv1d.weight`
    /// shapes the recurrent cross-check already loads (#3806), and a
    /// gated-delta config the norm convention of its checkpoint (#4191).
    pub fn from_json(model_dir: &std::path::Path) -> Result<Self, String> {
        let p = model_dir.join("config.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("read {}: {e}", p.display()))?;
        refuse_looped_qwen3_5(model_dir, &s)?;
        let mut config = Self::read_checked(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        // GraniteMoE ships a fused gate/up bank or, in an mlx-lm export, a
        // stacked one; only the stacked bank can be quantized (#4252).
        super::moe_families::adopt_granitemoe_bank(&mut config, model_dir)?;
        super::moe_families::refuse_quantized_fused_bank(&config)
            .map_err(|e| format!("{}: {e}", p.display()))?;
        // ERNIE-4.5-MoE routes on its checkpoint's correction bias, if any (#4196).
        super::moe_families::adopt_ernie_correction_bias(&mut config, model_dir)?;
        // An MLA family declares the latent expansion its checkpoint ships:
        // `kv_b_proj` or the split `embed_q` / `unembed_out` pair (#4197).
        super::mla_config::adopt_kv_layout(&mut config, model_dir)?;
        // Resolve every packed tensor from the headers before any weight loads,
        // so an unsupported or inconsistent spec fails here (issue #4193).
        super::quant_plan::validate_checkpoint_quantization(model_dir, &config)
            .map_err(|e| format!("{}: {e}", model_dir.display()))?;
        if let Some(layout) = config.validate_recurrent_checkpoint(model_dir)? {
            super::falcon_h1_config::adopt_checkpoint_layout(&mut config, layout)
                .map_err(|e| format!("{}: {e}", p.display()))?;
        }
        // An mlx conversion of a gated-delta model has its norms pre-shifted.
        super::recurrent_checkpoint::adopt_delta_norm_layout(&mut config, model_dir)?;
        Ok(config)
    }

    /// Refuse a model on Metal when one of its f32 buffers passes
    /// [`METAL_BUFFER_BYTES`] at `rows` decode rows, or a stacked expert weight
    /// passes [`METAL_EXPERT_BYTES`] (issue #4452). IREE 3.14.0 addresses the
    /// part past the limit wrong, in the prefill and in the decode of either
    /// engine, so the model would answer with wrong tokens or fail the GPU
    /// command. The buffers to check are:
    ///
    /// - the token embedding, for example Gemma 4 31B's (5.25 GiB);
    /// - the per-layer embedding of Gemma 4 E2B (8.75 GiB), which never stays
    ///   packed on Metal;
    /// - each of the K and V caches, which grow with the rows, the context
    ///   capacity and the passes of a [`Config::layer_loop`]. Gemma 4 12B
    ///   passes the limit at four rows of 4096 tokens;
    /// - the per-slot recurrent state tensors of a looped decoder;
    /// - a stacked expert weight, which never stays packed on Metal. The one of
    ///   gpt-oss-120b takes 3.96 GiB; its router does not compile either.
    ///
    /// The attention scores of a prefill have no size limit: at 7168 tokens
    /// those of Llama 3.2 1B took 6.1 GiB in one pass and the tokens were right.
    /// Past [`METAL_ANY_CAPACITY_SCORES`] a one-pass prefill needs an aligned
    /// capacity instead: the same model answered with wrong tokens at 3000 and
    /// right ones at 3008. A chunked prefill (issue #4417) is right at any
    /// capacity, because its scores span whole chunks.
    ///
    /// # Errors
    /// When a buffer is over its limit, or the capacity is not aligned.
    pub(crate) fn check_metal_buffers(&self, rows: usize) -> Result<(), String> {
        const OTHER_BACKEND: &str = "use the MLX backend, or MLXCEL_XLA_DEVICE=local-task";
        let mut buffers = vec![
            (
                "token embedding",
                vec![self.vocab, self.hidden],
                METAL_BUFFER_BYTES,
                OTHER_BACKEND,
            ),
            (
                "KV cache",
                vec![
                    rows,
                    self.attn_layer_count(),
                    self.context_capacity,
                    self.cache_heads(),
                    self.cache_dim(),
                ],
                METAL_BUFFER_BYTES,
                "set MLXCEL_XLA_CONTEXT_CAPACITY to a lower multiple of 16, or use the MLX backend",
            ),
        ];
        if self.layer_loop.is_some_and(|l| l.passes > 1) {
            for state in self.state_tensors() {
                let mut shape = vec![rows];
                shape.extend(state.dims);
                buffers.push((state.name, shape, METAL_BUFFER_BYTES, OTHER_BACKEND));
            }
        }
        if let Some(input) = self.per_layer_input {
            buffers.push((
                "per-layer embedding",
                vec![input.vocab, self.n_layers * input.width],
                METAL_BUFFER_BYTES,
                OTHER_BACKEND,
            ));
        }
        if let Some(moe) = &self.moe {
            buffers.push((
                "expert weight",
                vec![moe.n_experts, moe.intermediate, self.hidden],
                METAL_EXPERT_BYTES,
                OTHER_BACKEND,
            ));
        }
        for (what, shape, limit, remedy) in buffers {
            let bytes = shape
                .iter()
                .fold(4u64, |bytes, &dim| bytes.saturating_mul(dim as u64));
            if bytes > limit {
                return Err(format!(
                    "the OpenXLA backend cannot run this model on Metal: its {what} {shape:?} \
                     takes {:.2} GiB in f32, and IREE handles at most {} GiB of it correctly \
                     there (issue #4452); {remedy}",
                    bytes as f64 / (1u64 << 30) as f64,
                    limit >> 30
                ));
            }
        }
        let one_pass = self.prefill_plan(PrefillEntry::Tokens).chunk().is_none()
            || self
                .prefill_plan(PrefillEntry::Embeddings)
                .chunk()
                .is_none()
            || self.deepstack.is_some();
        // Zero without attention: such a config has no query heads.
        let capacity = self.context_capacity;
        let scores = (self.n_q as u64)
            .saturating_mul(capacity as u64)
            .saturating_mul(capacity as u64);
        if one_pass
            && scores > METAL_ANY_CAPACITY_SCORES
            && !capacity.is_multiple_of(METAL_CAPACITY_MULTIPLE)
        {
            return Err(format!(
                "the OpenXLA backend cannot run this model on Metal at a context capacity of \
                 {capacity}: with {} attention heads IREE computes a prefill of that size wrong \
                 there (issue #4452); set MLXCEL_XLA_CONTEXT_CAPACITY to a multiple of \
                 {METAL_CAPACITY_MULTIPLE}",
                self.n_q
            ));
        }
        Ok(())
    }

    /// Shape the ragged decode graph for the HAL `device` that will run it. Only
    /// Metal differs (issue #4406, [`Self::detach_shared_projections`]).
    pub(crate) fn set_ragged_device(&mut self, device: &str) {
        self.detach_shared_projections = device == "metal";
    }

    /// Select the static sequence shape used by all emitted graphs and caches.
    pub fn with_context_capacity(mut self, context_capacity: usize) -> Result<Self, String> {
        self.context_capacity = crate::context::validate_context_capacity_value(context_capacity)?;
        if let Some(deepstack) = &self.deepstack {
            deepstack.validate(self.n_layers, self.context_capacity)?;
        }
        Ok(self)
    }

    /// Query heads per KV head; 0 for an attention-free config (no KV heads).
    pub fn group(&self) -> usize {
        self.n_q.checked_div(self.n_kv).unwrap_or(0)
    }

    /// Whether the issue #516 packed in-graph dequant path can apply: an MLX
    /// affine-quantized checkpoint in the standard (non-fused-qkv, non-fused-gate-up,
    /// non-dense-MLP, non-MoE) Llama layout the v1 packed path supports. Combined
    /// with the `MLXCEL_XLA_QUANT=packed` opt-in (`builder::quant_in_graph`) by BOTH
    /// the emitter (`take_weight`) and the loader (`weights::weight_specs`), so they
    /// agree on which projections carry packed args and never diverge.
    pub(crate) fn supports_packed_quant(&self) -> bool {
        // The in-graph dequant is the affine formula (issue #4193).
        self.quantization.as_ref().is_some_and(QuantConfig::is_affine)
            && !self.fused_qkv
            && !self.fused_gate_up
            && !self.dense_mlp
            && self.moe.is_none()
            && self.mla.is_none()
            // The SSM / delta mixers contract in_proj / out_proj with the
            // sequence helpers, which have no single-row native path
            // (issues #3338 / #3353).
            && self.ssm.is_none()
            && self.rglru.is_none()
            && self.delta.is_none()
            && self.short_conv.is_none()
    }

    /// Whether an MLX affine or block-float MoE expert bank can stay packed on device
    /// (issues #3585, #4249): a quantized checkpoint with a MoE config, in a
    /// mode the graph dequantizes ([`QuantConfig::packs_experts`]). Independent of
    /// [`Self::supports_packed_quant`], which excludes MoE and SSM configs for the
    /// attention / MLP projections; the expert bank is a separate gate so a hybrid
    /// such as Nemotron-H keeps its other weights f32 while the bank stays packed.
    pub(crate) fn supports_packed_experts(&self) -> bool {
        self.quantization
            .as_ref()
            .is_some_and(QuantConfig::packs_experts)
            && self.moe.is_some()
    }

    /// The quantization of `embed_tokens_per_layer` when the table stays packed,
    /// `None` when it is an f32 table (issue #4250). The single decision both
    /// the emitter (`model_ple.rs`) and the loader (`weights::weight_specs`)
    /// read, independent of the projection and expert-bank gates.
    pub(crate) fn packed_ple_table(&self) -> Option<&QuantConfig> {
        self.quantization
            .as_ref()
            .filter(|quant| self.packed_ple && quant.is_affine() && self.per_layer_input.is_some())
    }

    /// The single expert-bank packing decision both the emitter
    /// (`take_moe_weights`) and the loader (`weights::weight_specs`) read, so the
    /// declared args and the uploaded buffers always agree (issue #3585).
    pub(crate) fn packed_expert_bank(&self) -> bool {
        self.packed_experts && self.supports_packed_experts()
    }

    /// The quantization the packed projection `slot` of `layer` is declared,
    /// uploaded and dequantized with, `None` when the bank is not packed: the
    /// spec the loader resolved for the tensor, else the top-level one.
    pub(crate) fn packed_expert_spec(&self, layer: usize, slot: ExpertSlot) -> Option<QuantSpec> {
        let quant = self
            .quantization
            .as_ref()
            .filter(|_| self.packed_expert_bank())?;
        let resolved = self.packed_expert_specs.get(&(layer, slot)).copied();
        Some(resolved.unwrap_or_else(|| quant.packed_spec()))
    }

    /// Keep the expert bank packed with these per-tensor specs, or (`None`)
    /// as f32. Sets the flag and the table together, so they agree.
    pub(crate) fn set_packed_experts(&mut self, specs: Option<PackedExpertSpecs>) {
        self.packed_experts = specs.is_some();
        self.packed_expert_specs = specs.unwrap_or_default();
    }

    /// Set [`Self::packed_experts`] with every projection in the top-level spec
    /// and the scale type its mode implies: uint8 for a block-float bank, unchanged
    /// for an affine one. For a config that no checkpoint backs (a fixture or a
    /// graph dump); the loader reads both from the tensors instead.
    pub(crate) fn declare_packed_experts(&mut self, packed: bool) {
        self.set_packed_experts(packed.then(PackedExpertSpecs::new));
        let affine = self
            .quantization
            .as_ref()
            .is_some_and(QuantConfig::is_affine);
        if self.packed_expert_bank() && !affine {
            self.quant_scale_dtype = super::QuantScaleDtype::U8;
        }
    }

    /// Whether the checkpoint's packing matches the native ROCm GEMV kernel
    /// (issue #2889): MLX affine 4-bit with one scale and bias per group of 64
    /// inputs. Any other quantization keeps the f16 weight path, because the
    /// kernel hardcodes both the 8-lane nibble layout and the group width.
    pub(crate) fn native_qmv_supported(&self) -> bool {
        self.quantization
            .as_ref()
            .is_some_and(|q| q.is_affine() && q.bits == 4 && q.group_size == 64)
    }

    /// Whether the issue #572 f16-resident-weight path can apply: the standard
    /// (non-fused-qkv, non-fused-gate-up) layout where every linear projection the
    /// emitter takes via `take_weight` maps to a single whole-tensor loader spec
    /// (`WeightSpec::Proj`), not a row-slice of a fused tensor. Under f16 precision
    /// such projections are declared f16 args and uploaded f16-resident, halving
    /// their per-step weight DRAM read. Gated identically in the emitter
    /// (`take_weight`) and the loader (`weights::load_weights`) so the uploaded
    /// buffer dtype always matches the emitted arg. Independent of quantization (a
    /// dequantized 4-bit checkpoint is packed to f16 here just like a bf16 / f16
    /// one); the packed in-graph path (`supports_packed_quant`) takes precedence
    /// when its env opt-in is set, since it keeps the weights ui32-resident instead.
    pub(crate) fn supports_f16_resident(&self) -> bool {
        ((!self.fused_qkv && !self.fused_gate_up)
            || matches!(
                self.weight_scheme,
                WeightScheme::Molmo | WeightScheme::Olmo | WeightScheme::Glm4
            ))
            && self.mla.is_none()
    }

    /// Attention score scale. Granite supplies the raw multiplier directly
    /// (`attention_multiplier`, which replaces `head_dim^-0.5`); Gemma2/3 use
    /// `query_pre_attn_scalar^-0.5` (computed in f64 to match HF, since it can
    /// differ from `head_dim`); most families use `head_dim^-0.5`. The Llama /
    /// Qwen2 branch is unchanged.
    pub fn scale(&self) -> f32 {
        if let Some(am) = self.attention_multiplier {
            return am as f32;
        }
        match self.query_pre_attn_scalar {
            Some(q) => q.powf(-0.5) as f32,
            None => (self.head_dim as f32).powf(-0.5),
        }
    }

    /// Number of logical cache heads. MLA owns one compressed latent row per
    /// token; ordinary attention retains the checkpoint's KV-head count.
    pub fn cache_heads(&self) -> usize {
        if self.mla.is_some() || self.table_flattens_cache() {
            1
        } else {
            self.n_kv
        }
    }

    /// Elements in each logical cache row. MLA packs
    /// `[kv_lora_rank, qk_rope_head_dim]`; ordinary attention stores one head.
    /// A per-layer table (#4199) stores the widest layer's flattened
    /// `n_kv * head_dim`, of which each layer uses its own prefix.
    pub fn cache_dim(&self) -> usize {
        if let Some(width) = self.table_cache_width() {
            return width;
        }
        self.mla.map_or(self.head_dim, MlaConfig::cache_dim)
    }

    /// The RoPE rotation width: `rotary_dim` for a partial-RoPE arch (StableLM),
    /// else the full `head_dim` (Llama family). Always even.
    pub fn rotary_width(&self) -> usize {
        self.rotary_dim.unwrap_or(self.head_dim)
    }

    /// Whether this runtime uses an explicit T/H/W position schema.
    #[must_use]
    pub fn uses_mrope(&self) -> bool {
        self.mrope.is_some()
    }

    /// Gemma input-embedding normalizer `sqrt(hidden)` (computed in f64 then
    /// narrowed, matching HF's `hidden_size**0.5` cast to the activation dtype).
    /// RecurrentGemma keeps its `normalizer` buffer in bfloat16 and converts it to
    /// the activation dtype at use, so its scale is rounded to bf16 first.
    pub fn embed_normalizer(&self) -> f32 {
        let value = (self.hidden as f64).sqrt() as f32;
        if self.rglru.is_some() {
            bf16_round(value)
        } else {
            value
        }
    }

    /// Whether attention layer `li` uses sliding-window (local) attention. A
    /// windowed config marks layer `li` global iff `(li+1) % sliding_pattern == 0`,
    /// otherwise local (Gemma2 period 2 = even local; Gemma3 period 6 = 5 local : 1
    /// global; OLMo3 period 4; Cohere2 period `sliding_window_pattern`). A
    /// non-windowed config has no local layer, so its emitted graphs are unchanged.
    pub fn is_sliding_layer(&self, li: usize) -> bool {
        // A per-layer table (#4199) states each layer's kind outright.
        if let Some(table) = &self.layer_attn_table {
            return table
                .get(li)
                .is_some_and(|row| row.kind == super::layer_attn::AttnKind::Sliding);
        }
        if let Some(plamo2) = &self.plamo2 {
            return self.sliding_window.is_some() && !plamo2.full_attention.contains(&li);
        }
        // RecurrentGemma: every attention block uses the same local window, and
        // recurrent blocks carry no attention at all. Evaluated on the original
        // layer index, since the KV rows are compacted over attention layers only.
        if self.rglru.is_some() {
            return self.sliding_window.is_some() && self.layer_mixer(li).has_attention();
        }
        self.sliding_window.is_some() && !(li + 1).is_multiple_of(self.sliding_pattern.max(1))
    }

    /// Whether attention layer `li` applies RoPE at all: whether its
    /// [`Config::layer_attn`] row names a RoPE table. That row is the one
    /// place the per-layer gates meet (#4201): a stored table states it per
    /// row (Gemma 4, Llama 4 `no_rope_layers`), and a family without one
    /// derives it from `derived_rope_gate`.
    pub fn layer_uses_rope(&self, li: usize) -> bool {
        self.layer_attn(li).rope.is_some()
    }

    /// The q/k norm layer `li` applies: the config's [`QkNorm`], except on a
    /// NoPE layer of a family that normalizes its RoPE layers only (Llama 4).
    #[must_use]
    pub fn layer_qk_norm(&self, li: usize) -> Option<QkNorm> {
        self.qk_norm
            .filter(|qn| !qn.rope_layers_only || self.layer_uses_rope(li))
    }

    /// Whether layer `li` applies the [`AttnTemperature`] query scale.
    #[must_use]
    pub fn layer_scales_query(&self, li: usize) -> bool {
        self.attn_temperature.is_some_and(|t| match t.layers {
            TemperatureLayers::NoPe => !self.layer_uses_rope(li),
            TemperatureLayers::All => true,
        })
    }

    /// Whether the checkpoint carries learned `q_norm` / `k_norm` weights.
    #[must_use]
    pub fn has_qk_norm_weights(&self) -> bool {
        self.qk_norm.is_some_and(|qn| !qn.weightless)
    }

    /// The RoPE gate of a family without a stored table. Every layer rotates
    /// unless the config carries a NoPE mask (SmolLM3) that clears it, or the
    /// arch rotates only its sliding (local) layers (Cohere2 NoPE on its
    /// full-attention layers).
    pub(super) fn derived_rope_gate(&self, li: usize) -> bool {
        let masked = self
            .use_rope_layers
            .as_ref()
            .and_then(|v| v.get(li).copied())
            .unwrap_or(true);
        let sliding_ok = if self.rope_on_sliding_only {
            self.is_sliding_layer(li)
        } else {
            true
        };
        masked && sliding_ok
    }

    /// The local RoPE table base for the sliding (local) layers, when the config
    /// has a distinct one (Gemma3 / OLMo3). `None` means every layer shares the
    /// single global `rope` table.
    pub fn local_rope_layer(&self, li: usize) -> bool {
        if let Some(table) = &self.layer_attn_table {
            return table
                .get(li)
                .is_some_and(|row| row.rope == Some(super::layer_attn::RopeTableId::Local));
        }
        self.rope_local_base.is_some() && self.is_sliding_layer(li)
    }

    /// The layer has an `input_layernorm` applied to the residual before attention
    /// (all styles except OLMo2/3's reordered post-norm).
    pub fn has_input_norm(&self) -> bool {
        self.norm_style != NormStyle::OlmoPost
    }

    /// The layer normalizes the attention OUTPUT before the residual add
    /// (`post_attention_layernorm` in Gemma2/3 and OLMo2/3).
    pub fn has_post_attn_norm(&self) -> bool {
        matches!(self.norm_style, NormStyle::GemmaFf | NormStyle::OlmoPost)
    }

    /// The layer has a `pre_feedforward_layernorm` before the MLP (Gemma2/3).
    pub fn has_pre_ff_norm(&self) -> bool {
        self.norm_style == NormStyle::GemmaFf
    }

    /// The layer normalizes the MLP OUTPUT before the residual add
    /// (`post_feedforward_layernorm` in Gemma2/3 and OLMo2/3).
    pub fn has_post_ff_norm(&self) -> bool {
        matches!(self.norm_style, NormStyle::GemmaFf | NormStyle::OlmoPost)
    }

    /// Whether layer `li` is a MoE FFN layer (issue #500). True for a MoE config on
    /// every layer at or past `first_k_dense` (the leading dense layers a family
    /// like DeepSeek keeps as ordinary MLP). A dense config returns `false` for
    /// every layer, so its graphs emit no MoE op and stay byte-for-byte unchanged.
    pub fn is_moe_layer(&self, li: usize) -> bool {
        self.moe.as_ref().is_some_and(|m| {
            m.layer_mask
                .as_ref()
                .and_then(|mask| mask.get(li).copied())
                .unwrap_or(li >= m.first_k_dense)
        })
    }

    /// Whether MoE layer `li` keeps its dense MLP beside the routed bank
    /// ([`MoeConfig::parallel_dense`], Gemma 4 26B-A4B, issue #4233).
    pub fn is_parallel_moe_layer(&self, li: usize) -> bool {
        self.is_moe_layer(li) && self.moe.as_ref().is_some_and(|m| m.parallel_dense)
    }

    /// Whether layer `li` takes and runs the dense MLP: every FFN layer that
    /// is not MoE, plus a parallel MoE layer ([`Self::is_parallel_moe_layer`]).
    pub fn layer_has_dense_mlp(&self, li: usize) -> bool {
        self.layer_has_ffn(li) && (!self.is_moe_layer(li) || self.is_parallel_moe_layer(li))
    }

    /// The bytes of the routed and shared expert banks once dequantized to
    /// f32, the form the loader uploads them in when the bank cannot stay
    /// packed (issue #4196). Computed from the config alone, so a load can
    /// refuse a bank that would not fit before reading any weight. `0` for a
    /// dense config.
    #[must_use]
    pub fn dequantized_expert_bank_bytes(&self) -> u128 {
        let Some(m) = self.moe.as_ref() else {
            return 0;
        };
        let projections = m.expert_act.projections() as u128;
        let hidden = self.hidden as u128;
        // Saturating, so an absurd config reads as too big and is refused.
        let routed = (m.n_experts as u128).saturating_mul(m.intermediate as u128);
        let shared = m.shared.map_or(0, |s| s.intermediate as u128);
        let per_layer = projections
            .saturating_mul(hidden)
            .saturating_mul(routed.saturating_add(shared));
        let layers = (0..self.n_layers)
            .filter(|&li| self.is_moe_layer(li))
            .count() as u128;
        per_layer.saturating_mul(layers).saturating_mul(4)
    }
}

/// `Err` for a `qwen3_5` checkpoint with a `loop/` directory beside its weights
/// (the ACE-Music language model, #3938). Its `config.json` does not mention
/// the loop, so this backend would run the layers once each.
fn refuse_looped_qwen3_5(model_dir: &std::path::Path, config_json: &str) -> Result<(), String> {
    let looped = ["config.json", "weights.safetensors"]
        .iter()
        .any(|file| model_dir.join("loop").join(file).is_file());
    if !looped {
        return Ok(());
    }
    let model_type = mlxcel_model_spec::config::parse_hf_config_json(config_json)
        .ok()
        .and_then(|config| config.get("model_type")?.as_str().map(str::to_owned));
    match model_type.as_deref() {
        Some("qwen3_5" | "qwen3_5_text") => Err(format!(
            "{}: the XLA backend does not support the ACE-Music looped language model; use the \
             MLX backend",
            model_dir.display()
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_qwen3_5_directory_with_a_loop_is_refused() {
        let dir = tempfile::tempdir().expect("temp dir");
        let config = r#"{"model_type":"qwen3_5"}"#;
        assert_eq!(refuse_looped_qwen3_5(dir.path(), config), Ok(()));
        std::fs::write(dir.path().join("config.json"), config).expect("config.json");
        std::fs::create_dir(dir.path().join("loop")).expect("loop dir");
        std::fs::write(dir.path().join("loop/config.json"), "{}").expect("loop config");
        let error = Config::from_json(dir.path()).expect_err("refused");
        assert!(error.contains("ACE-Music"), "{error}");
        let other = r#"{"model_type":"llama"}"#;
        assert_eq!(refuse_looped_qwen3_5(dir.path(), other), Ok(()));
    }

    /// issue #2889: the native ROCm GEMV kernel hardcodes the 4-bit /
    /// group-64 packing, so any other quantization keeps the f16 path.
    #[test]
    fn native_qmv_requires_q4_group64() {
        let with = |quantization| {
            let mut config = Config::llama_3_2_1b();
            config.quantization = quantization;
            config.native_qmv_supported()
        };
        assert!(with(Some(QuantConfig::affine(4, 64))));
        assert!(!with(Some(QuantConfig::affine(8, 64))));
        assert!(!with(Some(QuantConfig::affine(4, 32))));
        assert!(!with(None));
    }

    #[test]
    fn gemma3_embeddings_prefill_owns_the_complete_external_mask() {
        let config = Config::from_json_str(
            r#"{"model_type":"gemma3_text","hidden_size":8,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,
                "num_hidden_layers":4,"rms_norm_eps":1e-6,"rope_theta":1000000,
                "rope_local_base_freq":10000,"sliding_window":2,
                "sliding_window_pattern":3,"vocab_size":12,
                "hidden_activation":"gelu_pytorch_tanh"}"#,
        )
        .unwrap();
        assert!(config.embeddings_prefill_uses_authoritative_mask);
        assert_eq!(config.sliding_window, Some(2));
        assert!(config.is_sliding_layer(0), "token prefill remains windowed");
    }

    #[test]
    fn gemma3_wrapper_uses_nested_text_config_and_wrapper_quantization() {
        let config = Config::from_json_str(
            r#"{"model_type":"gemma3","quantization":{"bits":4,"group_size":64},
                "vision_config":{},
                "text_config":{"model_type":"gemma3_text","hidden_size":2560,
                "intermediate_size":10240,"num_hidden_layers":34,"sliding_window":1024,
                "rope_scaling":{"factor":8.0,"rope_type":"linear"}}}"#,
        )
        .unwrap();
        assert!(config.embeddings_prefill_uses_authoritative_mask);
        assert_eq!(config.quantization.unwrap().bits, 4);
        assert_eq!(config.hidden, 2560);
        assert_eq!(config.n_q, 8);
        assert_eq!(config.n_kv, 4);
        assert_eq!(config.head_dim, 256);
        assert_eq!(config.rope, RopeScaling::Plain);
    }

    #[test]
    fn gemma3_root_text_config_remains_direct_without_vision() {
        let config = Config::from_json_str(
            r#"{"model_type":"gemma3","hidden_size":8,"num_attention_heads":2,
                "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,
                "num_hidden_layers":4,"rms_norm_eps":1e-6,"rope_theta":1000000,
                "rope_local_base_freq":10000,"sliding_window":2,
                "sliding_window_pattern":3,"vocab_size":12,
                "hidden_activation":"gelu_pytorch_tanh"}"#,
        )
        .unwrap();
        assert_eq!(config.hidden, 8);
        assert_eq!(config.n_q, 2);
        assert_eq!(config.n_kv, 1);
        assert_eq!(config.head_dim, 4);
        assert!(config.embeddings_prefill_uses_authoritative_mask);
    }

    /// ERNIE-4.5 is Llama with interleaved RoPE (`traditional = true` in the MLX
    /// model): it rotates the (2i, 2i+1) pairs, not the (i, i+d/2) halves. The
    /// dense family table serves it with the interleaved emit (#4194).
    #[test]
    fn parses_ernie4_5_with_interleaved_rope() {
        let j = r#"{"model_type":"ernie4_5","hidden_size":1024,"intermediate_size":3072,
            "num_hidden_layers":18,"num_attention_heads":16,"num_key_value_heads":2,
            "head_dim":128,"rms_norm_eps":1e-5,"rope_theta":500000,"vocab_size":103424,
            "tie_word_embeddings":true,"hidden_act":"silu","use_bias":false}"#;
        let c = Config::from_json_str(j).expect("ernie4_5 parses");
        assert!(c.rope_interleaved, "ernie4_5 rotates adjacent pairs");
    }

    /// Seed-OSS parses to a Qwen2-style bias forward: `attention_bias = true` turns
    /// on the q/k/v bias, `rope_type = "default"` is served as plain RoPE, and it is
    /// untied. `attention_out_bias = false` is accepted (only `true` is rejected).
    #[test]
    fn parses_seed_oss_as_qkv_bias_default_rope() {
        let j = r#"{"model_type":"seed_oss","hidden_size":5120,"intermediate_size":27648,
            "num_hidden_layers":64,"num_attention_heads":80,"num_key_value_heads":8,
            "head_dim":128,"rms_norm_eps":1e-6,"rope_theta":1e7,"vocab_size":155136,
            "tie_word_embeddings":false,"attention_bias":true,"attention_out_bias":false,
            "rope_scaling":{"rope_type":"default"},"hidden_act":"silu"}"#;
        let c = Config::from_json_str(j).expect("seed_oss parses");
        assert!(c.qkv_bias, "attention_bias=true -> q/k/v bias");
        assert_eq!(c.rope, RopeScaling::Plain, "rope_type default -> plain");
        assert!(!c.tie_word_embeddings, "seed_oss is untied");
    }

    /// MiMo parses to a Qwen2-style bias forward, and its config `sliding_window`
    /// is ignored (served globally, as for Qwen2), so it parses to `None`.
    #[test]
    fn parses_mimo_qkv_bias_ignores_sliding_window() {
        let j = r#"{"model_type":"mimo","hidden_size":4096,"intermediate_size":11008,
            "num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,
            "head_dim":128,"rms_norm_eps":1e-5,"rope_theta":640000,"vocab_size":151680,
            "tie_word_embeddings":false,"attention_bias":true,"sliding_window":32768,
            "use_sliding_window":true,"hidden_act":"silu"}"#;
        let c = Config::from_json_str(j).expect("mimo parses");
        assert!(c.qkv_bias);
        assert_eq!(c.rope, RopeScaling::Plain);
        assert_eq!(
            c.sliding_window, None,
            "non-gemma2 sliding_window is ignored"
        );
    }

    /// InternLM3 parses to a plain-RoPE untied Llama: `rope_type = "dynamic"` is
    /// served as plain (in-context), and `qkv_bias` drives the bias (false here).
    #[test]
    fn parses_internlm3_dynamic_rope_as_plain() {
        let j = r#"{"model_type":"internlm3","hidden_size":4096,"intermediate_size":10240,
            "num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":2,
            "head_dim":128,"rms_norm_eps":1e-5,"rope_theta":50000000,"vocab_size":128512,
            "tie_word_embeddings":false,"qkv_bias":false,
            "rope_scaling":{"rope_type":"dynamic","factor":6.0},"hidden_act":"silu"}"#;
        let c = Config::from_json_str(j).expect("internlm3 parses");
        assert_eq!(c.rope, RopeScaling::Plain, "dynamic -> plain (in-context)");
        assert!(!c.qkv_bias, "qkv_bias=false");
        assert!(!c.tie_word_embeddings);
        // A `qkv_bias = true` internlm3 turns the bias on.
        let biased = j.replace("\"qkv_bias\":false", "\"qkv_bias\":true");
        assert!(Config::from_json_str(&biased).unwrap().qkv_bias);
    }

    /// ExaOne 3.x parses to a llama3-RoPE tied Llama with the ExaOne weight scheme,
    /// reading the alternate field names (`num_layers`, `layer_norm_epsilon`).
    #[test]
    fn parses_exaone_alt_fields_and_scheme() {
        let j = r#"{"model_type":"exaone","hidden_size":2560,"intermediate_size":7168,
            "num_layers":30,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":80,
            "layer_norm_epsilon":1e-5,"rope_theta":1000000,"vocab_size":102400,
            "tie_word_embeddings":true,"activation_function":"silu",
            "rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
            "high_freq_factor":4.0,"original_max_position_embeddings":8192}}"#;
        let c = Config::from_json_str(j).expect("exaone parses");
        assert_eq!(c.weight_scheme, WeightScheme::Exaone);
        assert_eq!(c.n_layers, 30, "num_layers -> n_layers");
        assert_eq!(c.eps, 1e-5, "layer_norm_epsilon -> eps");
        assert_eq!(c.head_dim, 80);
        assert!(c.tie_word_embeddings);
        assert!(matches!(c.rope, RopeScaling::Llama3 { factor, .. } if factor == 8.0));
    }

    /// Unsupported deltas are rejected with a clear message rather than mis-emitted:
    /// an attention output bias, an MLP bias, a non-SwiGLU activation, an
    /// unsupported rope type (yarn), and an unsupported `model_type`.
    #[test]
    fn rejects_out_of_scope_dense_deltas() {
        let base = |extra: &str| {
            format!(
                r#"{{"model_type":"seed_oss","hidden_size":8,"intermediate_size":16,
                "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
                "rms_norm_eps":1e-6,"rope_theta":1e4,"vocab_size":10{extra}}}"#
            )
        };
        assert!(
            Config::from_json_str(&base(",\"attention_out_bias\":true"))
                .unwrap_err()
                .contains("o_proj"),
            "o_proj bias rejected"
        );
        assert!(
            Config::from_json_str(&base(",\"mlp_bias\":true"))
                .unwrap_err()
                .contains("MLP bias"),
            "mlp bias rejected"
        );
        assert!(
            Config::from_json_str(&base(",\"hidden_act\":\"gelu\""))
                .unwrap_err()
                .contains("SwiGLU"),
            "non-silu activation rejected"
        );
        assert!(
            Config::from_json_str(&base(",\"rope_scaling\":{\"rope_type\":\"yarn\"}"))
                .unwrap_err()
                .contains("yarn"),
            "yarn rope rejected"
        );
        // GLM-4.7-Flash is an MLA family since #4197: a config without its MLA
        // dimensions is refused by the missing field.
        let glm = r#"{"model_type":"glm4_moe_lite","hidden_size":8,"intermediate_size":16,
            "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
            "rms_norm_eps":1e-5,"rope_theta":1e4,"vocab_size":10}"#;
        assert!(
            Config::from_json_str(glm)
                .unwrap_err()
                .contains("kv_lora_rank"),
            "incomplete MLA config rejected"
        );
    }

    #[test]
    fn parses_and_validates_explicit_mrope_sections() {
        let config = |model_type: &str, scaling: &str| {
            format!(
                r#"{{"model_type":"{model_type}","hidden_size":12,"intermediate_size":24,
                "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
                "head_dim":6,"rms_norm_eps":1e-6,"rope_theta":1e6,"vocab_size":16,
                "tie_word_embeddings":true,"hidden_act":"silu",
                "rope_scaling":{{{scaling}}}}}"#
            )
        };
        let base = |model_type: &str, section: &str, extra: &str| {
            config(
                model_type,
                &format!(r#""rope_type":"mrope","mrope_section":{section}{extra}"#),
            )
        };

        let qwen2 =
            Config::from_json_str(&base("qwen2", "[1,1,1]", "")).expect("Qwen2 M-RoPE parses");
        assert_eq!(
            qwen2.mrope,
            Some(MropeConfig {
                sections: [1, 1, 1],
                layout: MropeLayout::Chunked,
            })
        );
        let qwen2_vl = Config::from_json_str(&base("qwen2_vl", "[1,1,1]", ""))
            .expect("Qwen2-VL root language config parses");
        assert_eq!(qwen2_vl.mrope, qwen2.mrope);
        assert!(qwen2_vl.qkv_bias);
        let qwen25_vl = Config::from_json_str(&base("qwen2_5_vl", "[1,1,1]", ""))
            .expect("Qwen2.5-VL root language config parses");
        assert_eq!(qwen25_vl.mrope, qwen2.mrope);
        assert!(qwen25_vl.qkv_bias);
        let qwen3 = Config::from_json_str(&base("qwen3", "[1,1,1]", "")).expect("Qwen3 parses");
        assert_eq!(
            qwen3.mrope.unwrap().layout,
            MropeLayout::Interleaved,
            "Qwen3 defaults to its interleaved layout"
        );
        let forced =
            Config::from_json_str(&base("qwen3", "[1,1,1]", ",\"mrope_interleaved\":false"))
                .expect("explicit layout override parses");
        assert_eq!(forced.mrope.unwrap().layout, MropeLayout::Chunked);

        let explicit_without_sections = config("qwen2", r#""rope_type":"mrope""#);
        let error = Config::from_json_str(&explicit_without_sections)
            .expect_err("explicit M-RoPE type without sections must fail");
        assert!(
            error.contains("requires rope_scaling.mrope_section"),
            "missing-section error identifies the required schema: {error}"
        );

        for (model_type, scaling, expected_layout) in [
            (
                "qwen2",
                r#""rope_type":"default","mrope_section":[1,1,1]"#,
                MropeLayout::Chunked,
            ),
            (
                "qwen3",
                r#""mrope_section":[1,1,1]"#,
                MropeLayout::Interleaved,
            ),
        ] {
            let parsed = Config::from_json_str(&config(model_type, scaling))
                .expect("M-RoPE sections are authoritative when rope type is default or omitted");
            assert_eq!(parsed.mrope.expect("M-RoPE config").layout, expected_layout);
        }

        for (json, needle) in [
            (base("qwen2", "[1,2]", ""), "exactly 3"),
            (base("qwen2", "[1,1,0]", ""), "positive"),
            (base("qwen2", "[1,1,2]", ""), "sum to"),
            (base("llama", "[1,1,1]", ""), "Qwen2/Qwen3"),
        ] {
            let error = Config::from_json_str(&json).expect_err("invalid M-RoPE must fail");
            assert!(
                error.contains(needle),
                "expected {needle:?} in validation error: {error}"
            );
        }
    }

    #[test]
    fn llava_wrapper_uses_nested_qwen2_text_config() {
        let j = r#"{
            "model_type":"llava",
            "quantization":{"bits":4,"group_size":64},
            "vision_config":{"model_type":"siglip_vision_model"},
            "text_config":{
                "model_type":"qwen2","hidden_size":1024,"intermediate_size":2816,
                "num_hidden_layers":24,"num_attention_heads":16,"num_key_value_heads":16,
                "rms_norm_eps":1e-6,"rope_theta":1000000,"vocab_size":152000,
                "tie_word_embeddings":true
            }
        }"#;
        let config = Config::from_json_str(j).expect("nested LLaVA text config parses");
        assert_eq!(config.hidden, 1024);
        assert_eq!(config.n_layers, 24);
        assert!(config.qkv_bias);
        assert_eq!(config.quantization, Some(QuantConfig::affine(4, 64)));
    }

    fn implicit_llama_llava_json(wrapper: &str, tie: Option<bool>) -> String {
        let mut text = serde_json::json!({"model_type": "llama", "vocab_size": 32064});
        if let Some(tie) = tie {
            text["tie_word_embeddings"] = serde_json::json!(tie);
        }
        serde_json::json!({
            "model_type": wrapper,
            "vision_config": {"model_type": "clip_vision_model"},
            "text_config": text
        })
        .to_string()
    }

    #[test]
    fn llava_and_llava_next_implicit_llama_text_config_resolve_alike() {
        for wrapper in ["llava", "llava_next"] {
            let config = Config::from_json_str(&implicit_llama_llava_json(wrapper, None))
                .unwrap_or_else(|error| panic!("{wrapper}: {error}"));
            assert_eq!(config.hidden, 4096, "{wrapper}");
            assert!(!config.tie_word_embeddings, "{wrapper}");
            assert_eq!(config.vocab, 32064, "{wrapper}");
        }
    }

    /// llava-v1.6-mistral-7b-4bit's `text_config` (#4191): the stated fields
    /// win, the rest are the `MistralConfig` defaults.
    #[test]
    fn llava_next_mistral_text_config_resolves_mistral_defaults() {
        let j = serde_json::json!({
            "model_type": "llava_next",
            "vision_config": {"model_type": "clip_vision_model"},
            "text_config": {
                "model_type": "mistral", "intermediate_size": 14336,
                "max_position_embeddings": 32768, "num_key_value_heads": 8,
                "rms_norm_eps": 1e-05, "rope_theta": 1000000.0,
                "sliding_window": null, "vocab_size": 32064
            }
        })
        .to_string();
        let config = Config::from_json_str(&j).expect("llava-next mistral parses");
        assert_eq!(config.hidden, 4096);
        assert_eq!(config.n_layers, 32);
        assert_eq!(config.n_q, 32);
        assert_eq!(config.n_kv, 8);
        assert_eq!(config.inter, 14336);
        assert_eq!(config.vocab, 32064);
        assert_eq!(config.rope_theta, 1_000_000.0);
        assert!(!config.tie_word_embeddings);
        assert!(!config.qkv_bias);
    }

    #[test]
    fn mistral_with_a_sliding_window_is_refused_by_name() {
        let j = serde_json::json!({
            "model_type": "llava_next",
            "vision_config": {"model_type": "clip_vision_model"},
            "text_config": {"model_type": "mistral", "sliding_window": 4096}
        })
        .to_string();
        let error = Config::from_json_str(&j).unwrap_err();
        assert!(error.contains("sliding_window = 4096"), "{error}");
    }

    #[test]
    fn llava_explicit_tie_flag_wins_over_llama_default() {
        let config = Config::from_json_str(&implicit_llama_llava_json("llava_next", Some(true)))
            .expect("explicit tie parses");
        assert!(config.tie_word_embeddings);
    }

    #[test]
    fn phi4mm_pins_longrope_and_both_adapter_contracts() {
        let config = Config::from_json_str(
            r#"{
                "model_type":"phi4mm","hidden_size":8,"intermediate_size":16,
                "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
                "head_dim":4,"partial_rotary_factor":1.0,"rms_norm_eps":1e-5,
                "rope_theta":10000.0,"vocab_size":32,"tie_word_embeddings":true,
                "max_position_embeddings":16,"original_max_position_embeddings":4,
                "hidden_act":"silu",
                "rope_scaling":{"type":"longrope","long_factor":[1.0,2.0]},
                "speech_lora":{"r":3,"lora_alpha":6},
                "vision_lora":{"r":2,"lora_alpha":5}
            }"#,
        )
        .expect("Phi4MM config");
        assert!(config.fused_qkv);
        assert!(config.fused_gate_up);
        assert_eq!(
            config.phi4_lora,
            Some(Phi4LoraConfig {
                speech_rank: 3,
                speech_scale: 2.0,
                vision_rank: 2,
                vision_scale: 2.5,
            })
        );
        let RopeScaling::LongRope {
            factors, amplitude, ..
        } = config.rope
        else {
            panic!("Phi4MM must preserve LongRoPE");
        };
        assert_eq!(factors, vec![1.0, 2.0]);
        let expected = (1.0 + (4.0f64).ln() / (4.0f64).ln()).sqrt();
        assert!((amplitude - expected).abs() < f64::EPSILON);
    }

    #[test]
    fn phi4mm_rejects_incomplete_lora_and_longrope_shapes() {
        let base = r#"{
            "model_type":"phi4mm","hidden_size":8,"intermediate_size":16,
            "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
            "head_dim":4,"partial_rotary_factor":1.0,"rms_norm_eps":1e-5,
            "rope_theta":10000.0,"vocab_size":32,
            "max_position_embeddings":16,"original_max_position_embeddings":4,
            "hidden_act":"silu",
            "rope_scaling":{"type":"longrope","long_factor":[1.0,2.0]},
            "speech_lora":{"r":3,"lora_alpha":6},
            "vision_lora":{"r":2,"lora_alpha":5}
        }"#;
        let missing = base.replace(
            r#""vision_lora":{"r":2,"lora_alpha":5}"#,
            r#""removed_vision_lora":null"#,
        );
        assert!(
            Config::from_json_str(&missing)
                .unwrap_err()
                .contains("vision_lora")
        );
        let wrong_factors = base.replace("[1.0,2.0]", "[1.0]");
        assert!(
            Config::from_json_str(&wrong_factors)
                .unwrap_err()
                .contains("requires 2")
        );
        let invalid_scale = base.replace(r#""lora_alpha":6"#, r#""lora_alpha":0"#);
        assert!(
            Config::from_json_str(&invalid_scale)
                .unwrap_err()
                .contains("positive and finite")
        );
    }

    /// Issue #2798: every family whose local-band predicate reads the window
    /// fails the parse for a value that cannot back it, and the default still
    /// parses.
    #[test]
    fn rejects_sliding_windows_the_local_band_cannot_use() {
        for model_type in ["gemma2", "gemma3_text", "olmo3", "cohere2"] {
            for window in [0u64, i32::MAX as u64 + 1] {
                let json = format!(
                    r#"{{"model_type":"{model_type}","hidden_size":8,
                        "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
                        "intermediate_size":16,"num_hidden_layers":4,
                        "rms_norm_eps":1e-6,"rope_theta":10000,"vocab_size":12,
                        "sliding_window":{window}}}"#
                );
                let err = Config::from_json_str(&json)
                    .expect_err("an unusable sliding window must fail the parse");
                assert!(err.contains("sliding_window"), "{model_type}: {err}");
                assert!(
                    err.contains(&format!("got {window}")),
                    "{model_type}: {err}"
                );
            }
            // The 4096 default is a valid window for the families that take
            // it when the config omits the field.
            let json = format!(
                r#"{{"model_type":"{model_type}","hidden_size":8,
                    "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
                    "intermediate_size":16,"num_hidden_layers":4,
                    "rms_norm_eps":1e-6,"rope_theta":10000,"vocab_size":12}}"#
            );
            let config = Config::from_json_str(&json)
                .unwrap_or_else(|err| panic!("{model_type} default window: {err}"));
            if model_type == "olmo3" {
                assert_eq!(config.sliding_window, None, "olmo3 needs the field");
            } else {
                assert_eq!(config.sliding_window, Some(4096), "{model_type}");
            }
        }
    }
}
