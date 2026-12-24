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

//! Checkpoint tensor names in the emitter's weight arg order (issue #449 M3 Stage
//! 2d; generalized to per-architecture naming schemes in #499, and to the qk-norm /
//! Gemma dense pack in #497).
//!
//! The IREE loader ([`iree`](crate::iree)) reads each weight the emitted graph
//! takes as an argument, in the emitter's exact arg order, from the checkpoint's
//! safetensors. [`weight_names`] produces that ordered name list from the model
//! [`Config`], mirroring `take_lm_head` / `take_layer_weights` in `emitter/model.rs`
//! exactly: embed, final_norm, then — for an untied checkpoint
//! (`tie_word_embeddings = false`) — the LM head, then per layer down, gate,
//! `input_layernorm` (unless the OLMo reordered post-norm drops it),
//! post_attention_layernorm, up, wk, wo, wq, wv, then the arch-conditional extras in
//! the emitter's order: the k/q/v projection biases (`qkv_bias`), the q/k norms
//! (`qk_norm`), and the feed-forward norms (`pre_feedforward_layernorm` for Gemma
//! 2/3, `post_feedforward_layernorm` for Gemma 2/3 and OLMo 2/3). Llama / Qwen2 /
//! Gemma2 have none of the new extras, so their name lists are byte-for-byte
//! unchanged.
//!
//! Only the *names* vary by [`WeightScheme`] (issue #499): almost every checkpoint
//! uses the standard HF Llama layout, while ExaOne 3.x keeps GPT-2-style names.
//! The scheme never changes the emitted graph, so a family that differs only in
//! naming reuses the proven Llama / Qwen2 forward and its structural goldens
//! unchanged; this module is the one place the naming delta lives.
//!
//! Pure Rust (no IREE), so the ordering is unit-tested without the `iree` feature
//! (the loader that consumes it is `iree`-gated).

use crate::emitter::{Config, WeightScheme};

/// The tensor-name pieces for one [`WeightScheme`]: the top-level embed /
/// final-norm / (untied) LM-head names, the per-layer prefix stem
/// (`"{stem}{i}."`), and each per-layer suffix, emitted in the emitter's arg order
/// under the same config gates as `take_layer_weights`. Consumed by both
/// [`weight_names`] here and [`weight_specs`](crate::weights::weight_specs) in
/// `weights.rs`, which is the single ordering authority the loader reads.
pub(crate) struct SchemeNames {
    /// Token-embedding weight name.
    pub(crate) embed: &'static str,
    /// Final RMSNorm weight name.
    pub(crate) final_norm: &'static str,
    /// Untied LM-head weight name (used only when `tie_word_embeddings = false`).
    pub(crate) lm_head: &'static str,
    /// Per-layer prefix stem; the full prefix is `format!("{stem}{i}.")`.
    pub(crate) layer_stem: &'static str,
    /// MLP down projection.
    pub(crate) down: &'static str,
    /// MLP gate projection (the activation input).
    pub(crate) gate: &'static str,
    /// `input_layernorm` (skipped for the OLMo reordered post-norm).
    pub(crate) input_layernorm: &'static str,
    /// `post_attention_layernorm`.
    pub(crate) post_attention_layernorm: &'static str,
    /// MLP up projection.
    pub(crate) up: &'static str,
    /// Attention key projection.
    pub(crate) k_proj: &'static str,
    /// Attention output projection.
    pub(crate) o_proj: &'static str,
    /// Attention query projection.
    pub(crate) q_proj: &'static str,
    /// Attention value projection.
    pub(crate) v_proj: &'static str,
    /// Attention key projection bias (used only for a `qkv_bias` arch).
    pub(crate) k_bias: &'static str,
    /// Attention query projection bias (used only for a `qkv_bias` arch).
    pub(crate) q_bias: &'static str,
    /// Attention value projection bias (used only for a `qkv_bias` arch).
    pub(crate) v_bias: &'static str,
    /// Query RMSNorm weight (used only for a `qk_norm` arch).
    pub(crate) q_norm: &'static str,
    /// Key RMSNorm weight (used only for a `qk_norm` arch).
    pub(crate) k_norm: &'static str,
    /// Pre-feed-forward norm (used only for the Gemma four-norm layer).
    pub(crate) pre_ff_norm: &'static str,
    /// Post-feed-forward norm (used only for Gemma 2/3 and OLMo 2/3).
    pub(crate) post_ff_norm: &'static str,
}

/// The name pieces for `scheme`. `Llama` reproduces the standard HF layout the
/// loader has always used (byte-for-byte, so Llama / Qwen2 / Gemma2 loading is
/// unchanged); `Exaone` is ExaOne 3.x's GPT-2-style layout, verified against the
/// checkpoint's `modeling_exaone.py` (gated MLP `c_proj(act(c_fc_0(x)) *
/// c_fc_1(x))`, so `c_fc_0` is the gate and `c_fc_1` the up projection; attention
/// under `attn.attention.*` with `out_proj` as o_proj).
pub(crate) fn scheme_names(scheme: WeightScheme) -> SchemeNames {
    match scheme {
        WeightScheme::Llama => SchemeNames {
            embed: "model.embed_tokens.weight",
            final_norm: "model.norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.",
            down: "mlp.down_proj.weight",
            gate: "mlp.gate_proj.weight",
            input_layernorm: "input_layernorm.weight",
            post_attention_layernorm: "post_attention_layernorm.weight",
            up: "mlp.up_proj.weight",
            k_proj: "self_attn.k_proj.weight",
            o_proj: "self_attn.o_proj.weight",
            q_proj: "self_attn.q_proj.weight",
            v_proj: "self_attn.v_proj.weight",
            k_bias: "self_attn.k_proj.bias",
            q_bias: "self_attn.q_proj.bias",
            v_bias: "self_attn.v_proj.bias",
            q_norm: "self_attn.q_norm.weight",
            k_norm: "self_attn.k_norm.weight",
            pre_ff_norm: "pre_feedforward_layernorm.weight",
            post_ff_norm: "post_feedforward_layernorm.weight",
        },
        WeightScheme::Exaone => SchemeNames {
            embed: "transformer.wte.weight",
            final_norm: "transformer.ln_f.weight",
            lm_head: "lm_head.weight",
            layer_stem: "transformer.h.",
            down: "mlp.c_proj.weight",               // down
            gate: "mlp.c_fc_0.weight",               // gate (activation input)
            input_layernorm: "ln_1.weight",          // in_ln
            post_attention_layernorm: "ln_2.weight", // post_ln
            up: "mlp.c_fc_1.weight",                 // up
            k_proj: "attn.attention.k_proj.weight",
            o_proj: "attn.attention.out_proj.weight",
            q_proj: "attn.attention.q_proj.weight",
            v_proj: "attn.attention.v_proj.weight",
            // ExaOne 3.x carries none of the conditional extras (qkv_bias, qk_norm,
            // and the feed-forward norms are all off for it), so the names below are
            // never emitted; they keep the scheme mapping total and mirror the
            // attention path where one exists.
            k_bias: "attn.attention.k_proj.bias",
            q_bias: "attn.attention.q_proj.bias",
            v_bias: "attn.attention.v_proj.bias",
            q_norm: "attn.attention.q_norm.weight",
            k_norm: "attn.attention.k_norm.weight",
            pre_ff_norm: "pre_feedforward_layernorm.weight",
            post_ff_norm: "post_feedforward_layernorm.weight",
        },
        WeightScheme::Molmo2 => SchemeNames {
            embed: "model.wte.embedding",
            final_norm: "model.ln_f.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.blocks.",
            down: "mlp.ff_out.weight",
            gate: "mlp.ff_proj.weight",
            input_layernorm: "attn_norm.weight",
            post_attention_layernorm: "ff_norm.weight",
            up: "mlp.ff_proj.weight",
            k_proj: "self_attn.att_proj.weight",
            o_proj: "self_attn.attn_out.weight",
            q_proj: "self_attn.att_proj.weight",
            v_proj: "self_attn.att_proj.weight",
            k_bias: "self_attn.att_proj.bias",
            q_bias: "self_attn.att_proj.bias",
            v_bias: "self_attn.att_proj.bias",
            q_norm: "self_attn.q_norm.weight",
            k_norm: "self_attn.k_norm.weight",
            pre_ff_norm: "ff_norm.weight",
            post_ff_norm: "ff_norm.weight",
        },
        WeightScheme::Molmo => SchemeNames {
            embed: "language_model.model.wte.embedding",
            final_norm: "language_model.model.ln_f.weight",
            lm_head: "language_model.model.ff_out.weight",
            layer_stem: "language_model.model.blocks.",
            down: "ff_out.weight",
            gate: "ff_proj.weight",
            input_layernorm: "attn_norm.weight",
            post_attention_layernorm: "ff_norm.weight",
            up: "ff_proj.weight",
            k_proj: "att_proj.weight",
            o_proj: "attn_out.weight",
            q_proj: "att_proj.weight",
            v_proj: "att_proj.weight",
            k_bias: "att_proj.bias",
            q_bias: "att_proj.bias",
            v_bias: "att_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // OLMo (`hf_olmo`, #4194): `model.transformer.blocks.{i}` with a fused
        // `att_proj` (q, k, v rows) and a fused `ff_proj` (up rows, then gate
        // rows, `weights::fused_gate_up`). Its LayerNorm has no parameters, so
        // no norm tensor is read (`Config::norm_weightless`), and it has no
        // biases or q/k norms.
        WeightScheme::Olmo => SchemeNames {
            embed: "model.transformer.wte.weight",
            final_norm: "unused.final_norm.weight",
            lm_head: "model.transformer.ff_out.weight",
            layer_stem: "model.transformer.blocks.",
            down: "ff_out.weight",
            gate: "ff_proj.weight",
            input_layernorm: "unused.input_layernorm.weight",
            post_attention_layernorm: "unused.post_attention_layernorm.weight",
            up: "ff_proj.weight",
            k_proj: "att_proj.weight",
            o_proj: "attn_out.weight",
            q_proj: "att_proj.weight",
            v_proj: "att_proj.weight",
            k_bias: "unused.k_proj.bias",
            q_bias: "unused.q_proj.bias",
            v_bias: "unused.v_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // HunYuan dense v1 (#4194): the Llama layout with its own q/k norm names.
        WeightScheme::Hunyuan => SchemeNames {
            q_norm: "self_attn.query_layernorm.weight",
            k_norm: "self_attn.key_layernorm.weight",
            ..scheme_names(WeightScheme::Llama)
        },
        // GLM-4 (#4194): the four sandwich norms in the emitter's Gemma-style
        // slots. `post_self_attn_layernorm` normalizes the attention output,
        // `post_attention_layernorm` the MLP input and `post_mlp_layernorm` the
        // MLP output.
        WeightScheme::Glm4 => SchemeNames {
            post_attention_layernorm: "post_self_attn_layernorm.weight",
            pre_ff_norm: "post_attention_layernorm.weight",
            post_ff_norm: "post_mlp_layernorm.weight",
            ..scheme_names(WeightScheme::Llama)
        },
        // Jamba shares Falcon-H1's outer names; its MoE router is `router`.
        WeightScheme::FalconH1 | WeightScheme::Jamba => SchemeNames {
            final_norm: "model.final_layernorm.weight",
            down: "feed_forward.down_proj.weight",
            gate: "feed_forward.gate_proj.weight",
            up: "feed_forward.up_proj.weight",
            post_attention_layernorm: "pre_ff_layernorm.weight",
            ..scheme_names(WeightScheme::Llama)
        },
        // PLaMo 2 (issue #3347): `model.layers.layers.{i}` blocks with four
        // offset norms around a `mixer` (attention or Mamba) and a fused MLP.
        // The q/k/v and gate/up names are row-sliced from the fused
        // `mixer.qkv_proj` / `mlp.gate_up_proj` (`weights::fused_qkv_name`).
        WeightScheme::Plamo2 => SchemeNames {
            embed: "model.embed_tokens.weight",
            final_norm: "model.norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.layers.",
            down: "mlp.down_proj.weight",
            gate: "mlp.gate_up_proj.weight",
            input_layernorm: "pre_mixer_norm.weight",
            post_attention_layernorm: "post_mixer_norm.weight",
            up: "mlp.gate_up_proj.weight",
            k_proj: "mixer.qkv_proj.weight",
            o_proj: "mixer.o_proj.weight",
            q_proj: "mixer.qkv_proj.weight",
            v_proj: "mixer.qkv_proj.weight",
            k_bias: "unused.k_bias",
            q_bias: "unused.q_bias",
            v_bias: "unused.v_bias",
            q_norm: "mixer.q_weight",
            k_norm: "mixer.k_weight",
            pre_ff_norm: "pre_mlp_norm.weight",
            post_ff_norm: "post_mlp_norm.weight",
        },
        // Qwen3.5 text under a VLM wrapper (issue #3353): the language model is
        // nested at `model.language_model.*`; the per-layer suffixes are the
        // standard HF names. `linear_attn.*` mixer names come from
        // `weights::push_ssm_layer_specs`.
        WeightScheme::Qwen35 => SchemeNames {
            embed: "model.language_model.embed_tokens.weight",
            final_norm: "model.language_model.norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.language_model.layers.",
            ..scheme_names(WeightScheme::Llama)
        },
        // LFM2 (issue #4200): the short-conv mixer tensors (`conv.*`) are
        // named by `weights::push_ssm_layer_specs`; the attention output is
        // `out_proj` and the per-head q/k norms `q_layernorm` / `k_layernorm`.
        WeightScheme::Lfm2 => SchemeNames {
            embed: "model.embed_tokens.weight",
            final_norm: "model.embedding_norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.",
            down: "feed_forward.w2.weight",
            gate: "feed_forward.w1.weight",
            input_layernorm: "operator_norm.weight",
            post_attention_layernorm: "ffn_norm.weight",
            up: "feed_forward.w3.weight",
            k_proj: "self_attn.k_proj.weight",
            o_proj: "self_attn.out_proj.weight",
            q_proj: "self_attn.q_proj.weight",
            v_proj: "self_attn.v_proj.weight",
            k_bias: "self_attn.k_proj.bias",
            q_bias: "self_attn.q_proj.bias",
            v_bias: "self_attn.v_proj.bias",
            q_norm: "self_attn.q_layernorm.weight",
            k_norm: "self_attn.k_layernorm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // LFM2-MoE (issue #4200): the dense layers' SwiGLU is stored under the
        // names the MLX sanitize renames `w1` / `w3` / `w2` to.
        WeightScheme::Lfm2Moe => SchemeNames {
            down: "feed_forward.down_proj.weight",
            gate: "feed_forward.gate_proj.weight",
            up: "feed_forward.up_proj.weight",
            ..scheme_names(WeightScheme::Lfm2)
        },
        // GraniteMoeHybrid (issue #4200): standard HF names; the Mamba2 mixer
        // under `mamba.*` is named by `weights::push_ssm_layer_specs`.
        WeightScheme::GraniteMoeHybrid => scheme_names(WeightScheme::Llama),
        // Llama 4 text (#4201): a dense layer's MLP is `feed_forward`, as is
        // the MoE block (`moe_families::llama4`). A `llama4` wrapper's
        // `language_model.` prefix is resolved by the loader.
        WeightScheme::Llama4 => SchemeNames {
            down: "feed_forward.down_proj.weight",
            gate: "feed_forward.gate_proj.weight",
            up: "feed_forward.up_proj.weight",
            ..scheme_names(WeightScheme::Llama)
        },
        WeightScheme::NemotronH => SchemeNames {
            down: "mixer.down_proj.weight",
            up: "mixer.up_proj.weight",
            k_proj: "mixer.k_proj.weight",
            o_proj: "mixer.o_proj.weight",
            q_proj: "mixer.q_proj.weight",
            v_proj: "mixer.v_proj.weight",
            k_bias: "mixer.k_proj.bias",
            q_bias: "mixer.q_proj.bias",
            v_bias: "mixer.v_proj.bias",
            ..scheme_names(WeightScheme::Mamba2)
        },
        // HF RecurrentGemma (issue #3356): `model.layers.{i}.temporal_block.*`
        // (RG-LRU or attention), the two block norms, and `mlp_block.*`. The
        // RG-LRU mixer tensors are named by `weights::push_rglru_layer_specs`;
        // the q/k-norm and feed-forward-norm names are never emitted.
        WeightScheme::RecurrentGemma => SchemeNames {
            embed: "model.embed_tokens.weight",
            final_norm: "model.final_norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.",
            down: "mlp_block.down_proj.weight",
            gate: "mlp_block.gate_proj.weight",
            input_layernorm: "temporal_pre_norm.weight",
            post_attention_layernorm: "channel_pre_norm.weight",
            up: "mlp_block.up_proj.weight",
            k_proj: "temporal_block.k_proj.weight",
            o_proj: "temporal_block.o_proj.weight",
            q_proj: "temporal_block.q_proj.weight",
            v_proj: "temporal_block.v_proj.weight",
            k_bias: "temporal_block.k_proj.bias",
            q_bias: "temporal_block.q_proj.bias",
            v_bias: "temporal_block.v_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // Kimi-Linear (issue #3354): standard `model.layers.{i}` blocks with the
        // block norms. The KDA and MLA mixer tensors, and the MLX-converted MoE
        // bank, are named by `weights::push_kimi_layer_specs`; the attention /
        // MLP names here are never emitted for this scheme.
        WeightScheme::KimiLinear => SchemeNames {
            embed: "model.embed_tokens.weight",
            final_norm: "model.norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.",
            down: "mlp.down_proj.weight",
            gate: "mlp.gate_proj.weight",
            input_layernorm: "input_layernorm.weight",
            post_attention_layernorm: "post_attention_layernorm.weight",
            up: "mlp.up_proj.weight",
            k_proj: "self_attn.k_proj.weight",
            o_proj: "self_attn.o_proj.weight",
            q_proj: "self_attn.q_proj.weight",
            v_proj: "self_attn.v_proj.weight",
            k_bias: "unused.k_proj.bias",
            q_bias: "unused.q_proj.bias",
            v_bias: "unused.v_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // HF Mamba2 (issue #3338). A Mamba2 layer reads only the block norm here
        // (`input_layernorm`); its mixer tensors are named by
        // `weights::push_ssm_layer_specs`. The attention / MLP names are never
        // emitted for this scheme.
        WeightScheme::Mamba2 | WeightScheme::Mamba1 => SchemeNames {
            embed: "backbone.embeddings.weight",
            final_norm: "backbone.norm_f.weight",
            lm_head: "lm_head.weight",
            layer_stem: "backbone.layers.",
            down: "unused.down.weight",
            gate: "unused.gate.weight",
            input_layernorm: "norm.weight",
            post_attention_layernorm: "unused.post_attention_layernorm.weight",
            up: "unused.up.weight",
            k_proj: "unused.k_proj.weight",
            o_proj: "unused.o_proj.weight",
            q_proj: "unused.q_proj.weight",
            v_proj: "unused.v_proj.weight",
            k_bias: "unused.k_proj.bias",
            q_bias: "unused.q_proj.bias",
            v_bias: "unused.v_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
        // HF fla-hub RWKV7 (issue #3355): `model.embeddings` / `model.norm` and
        // `model.layers.{i}.attn.*` / `.ffn.*`. The per-layer tensor names are
        // listed by `weights::push_rwkv7_layer_specs`; only the top-level names
        // come from this table.
        WeightScheme::Rwkv7 => SchemeNames {
            embed: "model.embeddings.weight",
            final_norm: "model.norm.weight",
            lm_head: "lm_head.weight",
            layer_stem: "model.layers.",
            down: "unused.down.weight",
            gate: "unused.gate.weight",
            input_layernorm: "attn_norm.weight",
            post_attention_layernorm: "ffn_norm.weight",
            up: "unused.up.weight",
            k_proj: "unused.k_proj.weight",
            o_proj: "unused.o_proj.weight",
            q_proj: "unused.q_proj.weight",
            v_proj: "unused.v_proj.weight",
            k_bias: "unused.k_proj.bias",
            q_bias: "unused.q_proj.bias",
            v_bias: "unused.v_proj.bias",
            q_norm: "unused.q_norm.weight",
            k_norm: "unused.k_norm.weight",
            pre_ff_norm: "unused.pre_ff_norm.weight",
            post_ff_norm: "unused.post_ff_norm.weight",
        },
    }
}

/// The MoE router tensor stem under a layer's `weight_prefix`: Jamba names it
/// `router`, every other MoE family `gate`.
pub(crate) fn moe_router_stem(scheme: WeightScheme) -> &'static str {
    match scheme {
        WeightScheme::Jamba => "router",
        _ => "gate",
    }
}

/// The dotted prefix of a layer's MoE tensors: `{layer}{weight_prefix}.`, or
/// the layer prefix itself for an empty `weight_prefix` (Gemma 4 keeps its MoE
/// tensors directly under the layer, #4233). `layer` ends with a dot.
///
/// Used by: `weights::weight_specs`, `weights::moe_projection_names` and the recurrent checkpoint validator
/// (`emitter/recurrent_checkpoint.rs`).
pub(crate) fn moe_tensor_prefix(layer: &str, weight_prefix: &str) -> String {
    if weight_prefix.is_empty() {
        layer.to_string()
    } else {
        format!("{layer}{weight_prefix}.")
    }
}

/// The checkpoint tensor names in the emitter's exact arg order for `cfg`, matching
/// `take_lm_head` / `take_layer_weights` in `emitter/model.rs`. This is the flat
/// name view of the single ordering authority
/// [`weight_specs`](crate::weights::weight_specs): it maps each spec to the
/// checkpoint tensor it reads, so the two never drift, and the naming schemes
/// (`cfg.weight_scheme`) plus every per-layer knob (the untied head, the
/// conditional `input_layernorm`, the q/k/v biases, the q/k norms, the feed-forward
/// norms, the #498 biases) come from that one place. A fused (Phi3) checkpoint
/// lists its fused tensor once per arg that row-slices it.
#[allow(dead_code)]
pub(crate) fn weight_names(cfg: &Config) -> Vec<String> {
    crate::weights::weight_specs(cfg)
        .iter()
        .map(|spec| spec.tensor_name().to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emitter::{NormStyle, QkNorm};

    /// A minimal config for the namer. Starts from the Llama-3.2-1B defaults (Plain
    /// norm, no bias, no q/k norm) and overrides the fields `weight_names` reads:
    /// `n_layers`, `tie_word_embeddings`, `qkv_bias`, `weight_scheme`. Tests that
    /// exercise the norm placement / q-k norm set `norm_style` / `qk_norm` directly.
    fn cfg(n_layers: usize, tie: bool, qkv_bias: bool, scheme: WeightScheme) -> Config {
        let mut c = Config::llama_3_2_1b();
        c.n_layers = n_layers;
        c.tie_word_embeddings = tie;
        c.qkv_bias = qkv_bias;
        c.weight_scheme = scheme;
        c
    }

    #[test]
    fn moe_tensor_prefix_joins_and_skips_an_empty_prefix() {
        let layer = "backbone.layers.2.";
        assert_eq!(
            moe_tensor_prefix(layer, "mixer"),
            "backbone.layers.2.mixer."
        );
        assert_eq!(moe_tensor_prefix(layer, ""), layer);
    }

    /// The Llama scheme reproduces the exact standard HF names the loader has
    /// always used, so Llama / Qwen2 / Gemma2 loading is byte-for-byte unchanged.
    #[test]
    fn llama_scheme_matches_the_standard_hf_layout() {
        let names = weight_names(&cfg(1, true, false, WeightScheme::Llama));
        assert_eq!(
            names,
            vec![
                "model.embed_tokens.weight",
                "model.norm.weight",
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.input_layernorm.weight",
                "model.layers.0.post_attention_layernorm.weight",
                "model.layers.0.mlp.up_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.o_proj.weight",
                "model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.v_proj.weight",
            ]
        );
    }

    /// Untied adds exactly the LM head, right after `final_norm`, before the layers.
    #[test]
    fn untied_inserts_lm_head_after_final_norm() {
        let names = weight_names(&cfg(1, false, false, WeightScheme::Llama));
        assert_eq!(names[2], "lm_head.weight");
        let fnorm = names.iter().position(|n| n == "model.norm.weight").unwrap();
        let lm = names.iter().position(|n| n == "lm_head.weight").unwrap();
        let l0 = names
            .iter()
            .position(|n| n.starts_with("model.layers.0."))
            .unwrap();
        assert!(fnorm < lm && lm < l0, "final_norm < lm_head < layer0");
    }

    /// A `qkv_bias` arch (Seed-OSS / MiMo / Qwen2) appends the three biases per
    /// layer in k/q/v order, after the nine core tensors.
    #[test]
    fn qkv_bias_appends_three_biases_in_k_q_v_order() {
        let names = weight_names(&cfg(1, false, true, WeightScheme::Llama));
        let idx = |n: &str| names.iter().position(|x| x == n).unwrap();
        let (v, bk, bq, bv) = (
            idx("model.layers.0.self_attn.v_proj.weight"),
            idx("model.layers.0.self_attn.k_proj.bias"),
            idx("model.layers.0.self_attn.q_proj.bias"),
            idx("model.layers.0.self_attn.v_proj.bias"),
        );
        assert!(v < bk && bk < bq && bq < bv, "wv < bk < bq < bv");
    }

    /// A `qk_norm` arch (Qwen3 / Gemma3 / OLMo2/3) appends q_norm then k_norm per
    /// layer, after the projections and after any biases.
    #[test]
    fn qk_norm_appends_q_then_k_norm_after_projections() {
        let mut c = cfg(1, true, false, WeightScheme::Llama);
        c.qk_norm = Some(QkNorm {
            per_head: true,
            one_plus: false,
            weightless: false,
            rope_layers_only: false,
        });
        let names = weight_names(&c);
        let idx = |n: &str| names.iter().position(|x| x == n).unwrap();
        let (v, qn, kn) = (
            idx("model.layers.0.self_attn.v_proj.weight"),
            idx("model.layers.0.self_attn.q_norm.weight"),
            idx("model.layers.0.self_attn.k_norm.weight"),
        );
        assert!(v < qn && qn < kn, "wv < q_norm < k_norm");
    }

    /// The Gemma four-norm layer keeps `input_layernorm` and adds the pre AND post
    /// feed-forward norms (pre before post), matching `take_layer_weights`.
    #[test]
    fn gemma_ff_adds_pre_then_post_feedforward_norm() {
        let mut c = cfg(1, true, false, WeightScheme::Llama);
        c.norm_style = NormStyle::GemmaFf;
        let names = weight_names(&c);
        assert!(
            names.iter().any(|n| n.ends_with("input_layernorm.weight")),
            "Gemma keeps input_layernorm"
        );
        let idx = |suf: &str| names.iter().position(|x| x.ends_with(suf)).unwrap();
        let pre = idx("pre_feedforward_layernorm.weight");
        let post = idx("post_feedforward_layernorm.weight");
        assert!(
            pre < post,
            "pre-feedforward norm before post-feedforward norm"
        );
    }

    /// The OLMo reordered post-norm drops `input_layernorm` and adds only the
    /// `post_feedforward_layernorm` (no pre), while keeping the q/k norm.
    #[test]
    fn olmo_post_norm_drops_input_norm_and_pre_ff() {
        let mut c = cfg(1, false, false, WeightScheme::Llama);
        c.norm_style = NormStyle::OlmoPost;
        c.qk_norm = Some(QkNorm {
            per_head: false,
            one_plus: false,
            weightless: false,
            rope_layers_only: false,
        });
        let names = weight_names(&c);
        assert!(
            !names.iter().any(|n| n.ends_with("input_layernorm.weight")),
            "OLMo post-norm has no input_layernorm"
        );
        assert!(
            names
                .iter()
                .any(|n| n.ends_with("post_feedforward_layernorm.weight")),
            "OLMo post-norm keeps the post-feedforward norm"
        );
        assert!(
            !names
                .iter()
                .any(|n| n.ends_with("pre_feedforward_layernorm.weight")),
            "OLMo post-norm has no pre-feedforward norm"
        );
        assert!(
            names.iter().any(|n| n.ends_with("q_norm.weight")),
            "OLMo keeps the flat q/k norm"
        );
    }

    /// The ExaOne scheme maps the emitter's arg order onto the GPT-2-style names,
    /// with the critical gated-MLP mapping (down←c_proj, gate←c_fc_0, up←c_fc_1)
    /// and `out_proj` as the attention output; it is tied (no LM head).
    #[test]
    fn exaone_scheme_maps_gpt2_style_names() {
        let names = weight_names(&cfg(1, true, false, WeightScheme::Exaone));
        assert_eq!(
            names,
            vec![
                "transformer.wte.weight",
                "transformer.ln_f.weight",
                "transformer.h.0.mlp.c_proj.weight", // down
                "transformer.h.0.mlp.c_fc_0.weight", // gate
                "transformer.h.0.ln_1.weight",       // in_ln
                "transformer.h.0.ln_2.weight",       // post_ln
                "transformer.h.0.mlp.c_fc_1.weight", // up
                "transformer.h.0.attn.attention.k_proj.weight", // wk
                "transformer.h.0.attn.attention.out_proj.weight", // wo
                "transformer.h.0.attn.attention.q_proj.weight", // wq
                "transformer.h.0.attn.attention.v_proj.weight", // wv
            ]
        );
    }

    /// The per-layer name count is stable: 9 core (+3 biases when qkv_bias), for
    /// every scheme.
    #[test]
    fn per_layer_counts_scale_with_the_deltas() {
        for scheme in [WeightScheme::Llama, WeightScheme::Exaone] {
            let base = weight_names(&cfg(2, true, false, scheme)).len();
            assert_eq!(base, 2 + 2 * 9, "embed+norm + 2 layers * 9 core");
            let biased = weight_names(&cfg(2, true, true, scheme)).len();
            assert_eq!(biased - base, 2 * 3, "qkv_bias adds 3 per layer");
        }
    }

    /// Qwen3.5's language model is nested under the VLM wrapper (issue #3353).
    #[test]
    fn qwen3_5_names_nest_under_the_language_model() {
        let text = r#"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text",
            "hidden_size":8,"num_hidden_layers":2,"intermediate_size":16,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,"vocab_size":12,
            "rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5},
            "layer_types":["linear_attention","full_attention"],"linear_num_key_heads":1,
            "linear_num_value_heads":1,"linear_key_head_dim":4,"linear_value_head_dim":4,
            "linear_conv_kernel_dim":4,"tie_word_embeddings":true}}"#;
        let c = crate::emitter::Config::from_json_str(text).expect("qwen3_5 parses");
        let names = weight_names(&c);
        assert_eq!(names[0], "model.language_model.embed_tokens.weight");
        assert_eq!(names[1], "model.language_model.norm.weight");
        // Layer 0 is the delta layer: dense MLP, block norms, then the mixer.
        assert!(
            names.contains(&"model.language_model.layers.0.linear_attn.in_proj_qkv.weight".into())
        );
        assert!(
            names.contains(&"model.language_model.layers.0.linear_attn.in_proj_z.weight".into())
        );
        assert!(names.contains(&"model.language_model.layers.0.linear_attn.conv1d.weight".into()));
        // Layer 1 is the gated full-attention layer.
        assert!(names.contains(&"model.language_model.layers.1.self_attn.q_proj.weight".into()));
        assert!(names.contains(&"model.language_model.layers.1.self_attn.q_norm.weight".into()));
        assert!(names.iter().all(|n| !n.starts_with("model.layers.")));
    }
}
