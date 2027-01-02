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

//! NemoChonk text geometry and per-module quantization, as the oMLX
//! conversion writes them (`text_config.model_type: "mistral_large5"`).

use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

/// Every tensor of the text decoder sits under this prefix in the canonical
/// (oMLX) names, and the `quantization` overrides are keyed by the same names.
pub(super) const PREFIX: &str = "language_model.model";
pub(super) const LM_HEAD: &str = "language_model.lm_head";

#[derive(Clone, Deserialize)]
pub struct Mistral5Config {
    pub text_config: TextConfig,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

#[derive(Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub activation_tanh_clamp_scale: f32,

    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub ffn_layer_types: Option<Vec<String>>,
    /// `D` for a block without an indexer, `F` for one that computes its own
    /// selection. Any other letter shares a selection between blocks, which no
    /// released checkpoint does.
    #[serde(default)]
    pub index_topk_pattern: Option<Vec<String>>,

    pub num_residual_streams: usize,
    pub wide_residual_max_forget: f32,

    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_householder: usize,
    #[serde(default)]
    pub linear_decay_lower_bound: Option<f32>,

    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub v_head_dim: Option<usize>,
    /// Absent or `null` on a NoPE checkpoint, the only kind released.
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub rope_parameters: Option<Value>,
    #[serde(default)]
    pub rope_scaling: Option<Value>,
    pub index_topk: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub indexer_norm_eps: f32,

    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_latent_size: usize,
    pub n_shared_experts: usize,
    pub routed_scaling_factor: f32,
    #[serde(default = "yes")]
    pub use_load_balancing_bias: bool,
    #[serde(default = "score_space")]
    pub router_bias_space: String,
    #[serde(default = "sigmoid")]
    pub scoring_func: String,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,

    #[serde(default)]
    pub eos_token_id: Option<super::super::llama3::EosTokenId>,
}

fn yes() -> bool {
    true
}
fn score_space() -> String {
    "score".into()
}
fn sigmoid() -> String {
    "sigmoid".into()
}

#[derive(Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(flatten)]
    overrides: HashMap<String, Value>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    /// Gated DeltaProduct linear attention (`M`).
    Gdp,
    /// Sparse multi-query attention (`*`).
    Attention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    Dense,
    Moe,
}

/// One decoder block: a mixer slot and the FFN slot that may follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: MixerKind,
    pub ffn: FfnKind,
}

/// Split a slot pattern (`M` GDP, `*` attention, `-` dense FFN, `E` MoE) into
/// blocks.
pub fn parse_pattern(pattern: &str) -> Result<Vec<Block>, String> {
    let mut blocks: Vec<Block> = Vec::new();
    // Whether the last block can still take an FFN slot.
    let mut open = false;
    for (slot, ch) in pattern.chars().enumerate() {
        let mixer = match ch {
            'M' => Some(MixerKind::Gdp),
            '*' => Some(MixerKind::Attention),
            _ => None,
        };
        if let Some(mixer) = mixer {
            blocks.push(Block {
                mixer,
                ffn: FfnKind::None,
            });
            open = true;
            continue;
        }
        let ffn = match ch {
            '-' => FfnKind::Dense,
            'E' => FfnKind::Moe,
            other => {
                return Err(format!(
                    "hybrid_layer_pattern: unknown slot {other:?} at position {slot}"
                ));
            }
        };
        match blocks.last_mut() {
            Some(block) if open => block.ffn = ffn,
            _ => {
                return Err(format!(
                    "hybrid_layer_pattern: FFN slot {ch:?} at position {slot} has no mixer"
                ));
            }
        }
        open = false;
    }
    Ok(blocks)
}

impl TextConfig {
    pub fn v_head_dim(&self) -> usize {
        self.v_head_dim.unwrap_or(self.head_dim)
    }

    /// Validate the geometry and return the blocks of the decoder.
    pub fn validate(&self) -> Result<Vec<Block>, String> {
        let fail = |msg: String| Err(format!("NemoChonk text_config: {msg}"));
        for (key, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_residual_streams", self.num_residual_streams),
            ("linear_num_key_heads", self.linear_num_key_heads),
            ("linear_num_value_heads", self.linear_num_value_heads),
            ("linear_key_head_dim", self.linear_key_head_dim),
            ("linear_value_head_dim", self.linear_value_head_dim),
            ("linear_conv_kernel_dim", self.linear_conv_kernel_dim),
            ("linear_num_householder", self.linear_num_householder),
            ("num_attention_heads", self.num_attention_heads),
            ("head_dim", self.head_dim),
            ("v_head_dim", self.v_head_dim()),
            ("index_topk", self.index_topk),
            ("index_n_heads", self.index_n_heads),
            ("index_head_dim", self.index_head_dim),
            ("n_routed_experts", self.n_routed_experts),
            ("moe_intermediate_size", self.moe_intermediate_size),
            ("moe_latent_size", self.moe_latent_size),
            ("n_shared_experts", self.n_shared_experts),
        ] {
            // The bound keeps every product of two or three of them in i32.
            if value == 0 || value > 1 << 20 {
                return fail(format!("{key} is {value}, expected 1..=1048576"));
            }
        }
        if self.linear_num_key_heads != self.linear_num_value_heads {
            return fail(format!(
                "linear_num_key_heads {} and linear_num_value_heads {} must match",
                self.linear_num_key_heads, self.linear_num_value_heads
            ));
        }
        if self.num_key_value_heads != 1 {
            return fail(format!(
                "num_key_value_heads is {}, only multi-query attention (1) is supported",
                self.num_key_value_heads
            ));
        }
        if self.rope_theta.is_some()
            || self.rope_parameters.as_ref().is_some_and(|v| !v.is_null())
            || self.rope_scaling.as_ref().is_some_and(|v| !v.is_null())
        {
            return fail("the decoder has no positional embedding, but a RoPE is declared".into());
        }
        if !(1..=self.n_routed_experts).contains(&self.num_experts_per_tok) {
            return fail(format!(
                "num_experts_per_tok {} must be in 1..={}",
                self.num_experts_per_tok, self.n_routed_experts
            ));
        }
        for (key, value, allowed) in [
            ("scoring_func", &self.scoring_func, &["sigmoid"][..]),
            (
                "router_bias_space",
                &self.router_bias_space,
                &["score", "logit"][..],
            ),
        ] {
            if !allowed.contains(&value.as_str()) {
                return fail(format!("{key} is {value:?}, expected one of {allowed:?}"));
            }
        }
        for (key, value) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("indexer_norm_eps", self.indexer_norm_eps),
            (
                "activation_tanh_clamp_scale",
                self.activation_tanh_clamp_scale,
            ),
        ] {
            if !(value.is_finite() && value > 0.0) {
                return fail(format!("{key} is {value}, expected a positive number"));
            }
        }
        if self.tie_word_embeddings {
            return fail("tied embeddings are not supported".into());
        }

        let blocks = parse_pattern(&self.hybrid_layer_pattern)
            .map_err(|e| format!("NemoChonk text_config: {e}"))?;
        if blocks.is_empty() || blocks.len() != self.num_hidden_layers {
            return fail(format!(
                "hybrid_layer_pattern has {} blocks, num_hidden_layers is {}",
                blocks.len(),
                self.num_hidden_layers
            ));
        }
        self.check_block_lists(&blocks)?;
        Ok(blocks)
    }

    /// The per-block lists restate the pattern; a disagreement means the
    /// checkpoint numbers its tensors some other way.
    fn check_block_lists(&self, blocks: &[Block]) -> Result<(), String> {
        let check = |key: &str,
                     list: &Option<Vec<String>>,
                     want: &dyn Fn(&Block) -> &'static [&'static str]| {
            let Some(list) = list else { return Ok(()) };
            if list.len() != blocks.len() {
                return Err(format!(
                    "NemoChonk text_config: {key} has {} entries for {} blocks",
                    list.len(),
                    blocks.len()
                ));
            }
            for (i, (got, block)) in list.iter().zip(blocks).enumerate() {
                let want = want(block);
                if !want.contains(&got.as_str()) {
                    return Err(format!(
                        "NemoChonk text_config: {key}[{i}] is {got:?}, but hybrid_layer_pattern \
                         makes it one of {want:?}"
                    ));
                }
            }
            Ok(())
        };
        check("layer_types", &self.layer_types, &|b| match b.mixer {
            MixerKind::Gdp => &["linear_attention"],
            MixerKind::Attention => &["full_attention", "sparse_attention"],
        })?;
        check("ffn_layer_types", &self.ffn_layer_types, &|b| match b.ffn {
            FfnKind::None => &["none"],
            FfnKind::Dense => &["dense"],
            FfnKind::Moe => &["moe"],
        })?;
        check(
            "index_topk_pattern",
            &self.index_topk_pattern,
            &|b| match b.mixer {
                MixerKind::Gdp => &["D"],
                MixerKind::Attention => &["F"],
            },
        )
    }
}

impl Mistral5Config {
    /// `(group_size, bits, mode)` of `module`, named as its tensors are.
    /// A module without `.scales` loads dense whatever this returns.
    pub fn quant(&self, module: &str) -> Result<(i32, i32, String), String> {
        let Some(q) = &self.quantization else {
            return Ok((64, 4, "affine".into()));
        };
        let (mut group, mut bits) = (q.group_size, q.bits);
        let mut mode = q.mode.as_deref().unwrap_or("affine");
        // A boolean entry marks a module as quantized with the defaults or
        // left dense; neither changes the parameters.
        if let Some(entry) = q.overrides.get(module).filter(|v| !v.is_boolean()) {
            let field = |key: &str| {
                entry
                    .get(key)
                    .and_then(Value::as_i64)
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| format!("quantization entry {module}: missing {key}: {entry}"))
            };
            group = field("group_size")?;
            bits = field("bits")?;
            mode = entry
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("affine");
        }
        if !matches!(mode, "affine" | "mxfp4" | "mxfp8") {
            return Err(format!("{module}: unsupported quantization mode {mode:?}"));
        }
        mlxcel_core::layers::validate_quantization_params(group, bits)
            .map_err(|e| format!("{module}: {e}"))?;
        Ok((group, bits, mode.to_string()))
    }
}
