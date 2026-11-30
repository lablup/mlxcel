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

//! Flint's checkpoint geometry and per-module affine quantization.

use super::llama3::EosTokenId;
use super::rope_utils::RopeScalingSpec;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

#[derive(Deserialize)]
pub struct ModelArgs {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub layer_types: Vec<String>,
    pub sliding_window: Option<usize>,
    #[serde(default = "yes")]
    pub use_sliding_window: bool,
    pub no_rope_layer_indices: Option<Vec<usize>>,
    pub rope_theta: f32,
    #[serde(default)]
    pub rope_parameters: Value,
    pub rope_scaling: Option<RopeScalingSpec>,
    pub hidden_act: String,
    pub router_score_function: String,
    pub softmax_type: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_only_layers: Vec<usize>,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "yes")]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub eos_token_id: Option<EosTokenId>,
    pub quantization: Option<Quantization>,
    #[serde(default)]
    pub mlx_export: Export,
}

fn yes() -> bool {
    true
}

#[derive(Default, Deserialize)]
pub struct Export {
    pub embedding_bits: Option<i32>,
}

#[derive(Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
    pub mode: Option<String>,
    #[serde(flatten)]
    overrides: HashMap<String, Value>,
}

impl ModelArgs {
    pub fn quant(&self, module: &str) -> Result<(i32, i32), String> {
        let Some(q) = &self.quantization else {
            return Ok((64, 4));
        };
        let mut group = q.group_size;
        let mut bits = q.bits;
        let mut mode = q.mode.as_deref().unwrap_or("affine");
        if let Some(v) = q
            .overrides
            .get(module)
            .or_else(|| q.overrides.get(&format!("language_model.{module}")))
            // mlx-lm records a module its predicate skipped as `false` (and
            // may record a default-quantized one as `true`). Neither changes
            // the parameters: an unquantized module ships no `.scales` and
            // loads dense.
            .filter(|v| !v.is_boolean())
        {
            let entry: crate::models::config::QuantizationArgs =
                serde_json::from_value(v.clone()).map_err(|e| format!("{module}: {e}"))?;
            group = entry.group_size.unwrap_or(group);
            bits = entry.bits.unwrap_or(bits);
            if let Some(declared) = v.get("mode").and_then(Value::as_str) {
                mode = declared;
            }
        } else if module == "model.embed_tokens"
            && let Some(embedding_bits) = self.mlx_export.embedding_bits
        {
            bits = embedding_bits;
        }
        if mode != "affine" {
            return Err(format!(
                "{module}: unsupported Flint quantization mode {mode}"
            ));
        }
        mlxcel_core::layers::validate_quantization_params(group, bits)
            .map_err(|e| format!("{module}: {e}"))?;
        Ok((group, bits))
    }

    pub fn uses_rope(&self, layer: usize) -> bool {
        self.no_rope_layer_indices
            .as_ref()
            .map_or(self.layer_types[layer] == "sliding_attention", |indices| {
                !indices.contains(&layer)
            })
    }

    pub fn rope_base(&self) -> Result<f32, String> {
        // The two upstream configs disagree on precedence. The vendor's
        // rope_parameters block, when present, replaces the legacy block.
        let spec = if self.rope_parameters.is_null() {
            self.rope_scaling.clone().unwrap_or_default()
        } else {
            serde_json::from_value(self.rope_parameters.clone())
                .map_err(|e| format!("rope_parameters: {e}"))?
        };
        if spec.rope_type() != "default" {
            return Err(format!(
                "unsupported Flint rope_scaling type {}",
                spec.rope_type()
            ));
        }
        let base = self
            .rope_parameters
            .get("rope_theta")
            .and_then(Value::as_f64)
            .map_or(self.rope_theta, |v| v as f32);
        if !base.is_finite() || base <= 0.0 {
            return Err("Flint rope_theta must be finite and positive".into());
        }
        Ok(base)
    }

    pub fn validate(&self) -> Result<i32, String> {
        if !(1..=1024).contains(&self.num_hidden_layers)
            || self.layer_types.len() != self.num_hidden_layers
            || self
                .layer_types
                .iter()
                .any(|v| !matches!(v.as_str(), "sliding_attention" | "full_attention"))
        {
            return Err("Flint layer_types must name one full_attention or sliding_attention layer per num_hidden_layers (1..=1024)".into());
        }
        for (key, ids) in [
            ("mlp_only_layers", self.mlp_only_layers.as_slice()),
            (
                "no_rope_layer_indices",
                self.no_rope_layer_indices.as_deref().unwrap_or_default(),
            ),
        ] {
            if ids.len() > self.num_hidden_layers
                || ids.iter().any(|i| *i >= self.num_hidden_layers)
            {
                return Err(format!("invalid Flint {key}"));
            }
        }
        if !(1..=4096).contains(&self.num_experts)
            || !(1..=self.num_experts).contains(&self.num_experts_per_tok)
        {
            return Err(
                "Flint num_experts_per_tok must be in 1..=num_experts (at most 4096 experts)"
                    .into(),
            );
        }
        for (key, value, expected) in [
            ("hidden_act", &self.hidden_act, "silu"),
            (
                "router_score_function",
                &self.router_score_function,
                "sigmoid",
            ),
            ("softmax_type", &self.softmax_type, "learnable"),
        ] {
            if value != expected {
                return Err(format!("Flint {key} must be {expected}, got {value}"));
            }
        }
        if self.num_key_value_heads == 0
            || self.num_attention_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.head_dim < 2
            || !self.head_dim.is_multiple_of(2)
            || self
                .num_attention_heads
                .checked_mul(self.head_dim)
                .is_none_or(|v| v > i32::MAX as usize)
        {
            return Err("invalid Flint attention head geometry".into());
        }
        if [
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.moe_intermediate_size,
        ]
        .iter()
        .any(|&v| v == 0 || v > i32::MAX as usize)
            || self.shared_expert_intermediate_size > i32::MAX as usize
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
        {
            return Err("invalid Flint layer dimensions or rms_norm_eps".into());
        }
        self.rope_base()?;
        let window = self.sliding_window.filter(|_| self.use_sliding_window);
        super::model_owned::cache_window(
            "Flint",
            window.unwrap_or(0),
            window.is_some() && self.layer_types.iter().any(|s| s == "sliding_attention"),
        )
    }
}
