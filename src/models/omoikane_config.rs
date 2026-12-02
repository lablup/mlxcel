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

//! Omoikane decoder configuration.
use crate::models::config::QuantizationArgs;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub tie_word_embeddings: bool,
    pub gdn_config: GdnConfig,
    pub mla_config: MlaConfig,
    #[serde(deserialize_with = "deserialize_moe")]
    pub moe_config: Option<MoeConfig>,
    pub mla_layer_indices: Vec<usize>,
    pub dense_layer_indices: Vec<usize>,
    pub eos_token_id: Option<Value>,
    pub quantization: Option<QuantizationArgs>,
}
impl Default for ModelArgs {
    fn default() -> Self {
        Self {
            model_type: "omoikane".into(),
            vocab_size: 131072,
            hidden_size: 256,
            num_hidden_layers: 10,
            intermediate_size: 768,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            gdn_config: GdnConfig::default(),
            mla_config: MlaConfig::default(),
            moe_config: Some(default_moe()),
            mla_layer_indices: vec![3, 7],
            dense_layer_indices: vec![0, 9],
            eos_token_id: None,
            quantization: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GdnConfig {
    pub num_heads: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    pub short_conv_kernel: usize,
    pub conv_bias: bool,
    pub qk_l2norm: bool,
}
impl Default for GdnConfig {
    fn default() -> Self {
        Self {
            num_heads: 4,
            head_dim_k: 64,
            head_dim_v: 64,
            short_conv_kernel: 4,
            conv_bias: false,
            qk_l2norm: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct MlaConfig {
    pub num_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub rope_theta: f32,
}
impl Default for MlaConfig {
    fn default() -> Self {
        Self {
            num_heads: 4,
            q_lora_rank: 128,
            kv_lora_rank: 64,
            qk_nope_head_dim: 48,
            qk_rope_head_dim: 16,
            v_head_dim: 64,
            rope_theta: 100_000.0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub n_routed_experts: usize,
    pub moe_intermediate_size: usize,
    #[serde(default = "one")]
    pub n_shared_experts: usize,
    #[serde(default = "four")]
    pub num_experts_per_tok: usize,
    #[serde(default = "enabled")]
    pub norm_topk_prob: bool,
    #[serde(default = "unit_scale")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub group_limited_routing: GroupLimitedRouting,
}

fn one() -> usize {
    1
}
fn four() -> usize {
    4
}
fn enabled() -> bool {
    true
}
fn unit_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct GroupLimitedRouting {
    pub n_group: usize,
    pub topk_group: usize,
}

impl Default for GroupLimitedRouting {
    fn default() -> Self {
        Self {
            n_group: 1,
            topk_group: 1,
        }
    }
}

// Only absent/null selects the shipped MoE architecture. An explicit config
// must supply its routed expert count and width; {} disables MoE entirely.
fn default_moe() -> MoeConfig {
    MoeConfig {
        n_routed_experts: 16,
        moe_intermediate_size: 96,
        n_shared_experts: one(),
        num_experts_per_tok: four(),
        norm_topk_prob: enabled(),
        routed_scaling_factor: unit_scale(),
        group_limited_routing: GroupLimitedRouting {
            n_group: 4,
            topk_group: 2,
        },
    }
}

fn deserialize_moe<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<MoeConfig>, D::Error> {
    match Value::deserialize(deserializer)? {
        Value::Null => Ok(Some(default_moe())),
        Value::Object(fields) if fields.is_empty() => Ok(None),
        value => serde_json::from_value(value)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map_or(64, QuantizationArgs::get_group_size)
    }

    pub fn bits(&self) -> i32 {
        self.quantization
            .as_ref()
            .map_or(4, QuantizationArgs::get_bits)
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        crate::loading::checked_eos_token_ids(self.eos_token_id.as_ref()).unwrap_or_default()
    }

    pub fn validate(&self) -> Result<(), String> {
        let g = &self.gdn_config;
        let a = &self.mla_config;
        let dim = |name, n: usize| {
            if n == 0 || n > i32::MAX as usize {
                Err(format!(
                    "omoikane: {name} must fit a positive MLX dimension"
                ))
            } else {
                Ok(())
            }
        };
        for (name, n) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("intermediate_size", self.intermediate_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("gdn.num_heads", g.num_heads),
            ("gdn.head_dim_k", g.head_dim_k),
            ("gdn.head_dim_v", g.head_dim_v),
            ("gdn.short_conv_kernel", g.short_conv_kernel),
            ("mla.num_heads", a.num_heads),
            ("mla.q_lora_rank", a.q_lora_rank),
            ("mla.kv_lora_rank", a.kv_lora_rank),
            ("mla.v_head_dim", a.v_head_dim),
            ("mla.qk_rope_head_dim", a.qk_rope_head_dim),
            ("mla.qk_nope_head_dim", a.qk_nope_head_dim),
        ] {
            dim(name, n)?;
        }
        dim(
            "GDN conv width",
            g.num_heads.saturating_mul(2 * g.head_dim_k + g.head_dim_v),
        )?;
        dim(
            "MLA query width",
            a.num_heads
                .saturating_mul(a.qk_nope_head_dim + a.qk_rope_head_dim),
        )?;
        dim(
            "MLA KV width",
            a.num_heads
                .saturating_mul(a.qk_nope_head_dim + a.v_head_dim),
        )?;
        dim(
            "MLA latent + RoPE width",
            a.kv_lora_rank + a.qk_rope_head_dim,
        )?;
        if !a.qk_rope_head_dim.is_multiple_of(2) {
            return Err("omoikane: rotate-half RoPE requires an even qk_rope_head_dim".into());
        }
        if !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !a.rope_theta.is_finite()
            || a.rope_theta <= 0.0
        {
            return Err("omoikane: rms_norm_eps and rope_theta must be finite and positive".into());
        }
        // The sanitizer visits each layer, and the decoder reserves a layer vector.
        if self.num_hidden_layers > 1024 {
            return Err("omoikane: num_hidden_layers exceeds 1024".into());
        }
        if let Some(m) = &self.moe_config {
            dim("n_routed_experts", m.n_routed_experts)?;
            dim("moe_intermediate_size", m.moe_intermediate_size)?;
            if m.n_shared_experts != 0 {
                dim(
                    "shared expert width",
                    m.n_shared_experts.saturating_mul(m.moe_intermediate_size),
                )?;
            }
            let groups = &m.group_limited_routing;
            if groups.n_group == 0
                || !m.n_routed_experts.is_multiple_of(groups.n_group)
                || groups.topk_group == 0
                || groups.topk_group > groups.n_group
            {
                return Err("omoikane: invalid group_limited_routing for n_routed_experts".into());
            }
            let selected = m.n_routed_experts / groups.n_group * groups.topk_group;
            if m.num_experts_per_tok == 0 || m.num_experts_per_tok > selected {
                return Err(
                    "omoikane: num_experts_per_tok exceeds selected group capacity or is zero"
                        .into(),
                );
            }
            if !m.routed_scaling_factor.is_finite() {
                return Err("omoikane: routed_scaling_factor must be finite".into());
            }
        }
        crate::loading::checked_eos_token_ids(self.eos_token_id.as_ref())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn absent_and_null_moe_select_checkpoint_defaults() {
        for raw in [json!({}), json!({"moe_config":null})] {
            let args: ModelArgs = serde_json::from_value(raw).unwrap();
            args.validate().unwrap();
            assert_eq!(args.mla_layer_indices, [3, 7]);
            assert_eq!(args.dense_layer_indices, [0, 9]);
            let moe = args.moe_config.unwrap();
            assert_eq!((moe.n_routed_experts, moe.moe_intermediate_size), (16, 96));
            let routing = moe.group_limited_routing;
            assert_eq!((routing.n_group, routing.topk_group), (4, 2));
        }
    }

    #[test]
    fn empty_moe_selects_all_dense() {
        let args: ModelArgs = serde_json::from_value(json!({"moe_config":{}})).unwrap();
        args.validate().unwrap();
        assert!(args.moe_config.is_none());
    }

    #[test]
    fn explicit_nested_configs_merge_over_block_defaults() {
        let args: ModelArgs = serde_json::from_value(json!({
            "mla_config":{"rope_theta":2000000.0}, "gdn_config":{"conv_bias":true},
            "moe_config":{"n_routed_experts":8,"moe_intermediate_size":32},
            "eos_token_id":[1,2], "quantization":{"bits":8, "group_size":32}
        }))
        .unwrap();
        args.validate().unwrap();
        assert_eq!(args.mla_config.rope_theta, 2000000.0);
        assert_eq!(args.mla_config.qk_nope_head_dim, 48);
        assert!(args.gdn_config.conv_bias && args.gdn_config.qk_l2norm);
        assert_eq!(args.eos_token_ids(), [1, 2]);
        assert_eq!((args.bits(), args.group_size()), (8, 32));
        let moe = args.moe_config.unwrap();
        assert_eq!(moe.group_limited_routing.n_group, 1);
        assert_eq!(moe.num_experts_per_tok, 4);
        assert!(moe.norm_topk_prob);
    }

    #[test]
    fn single_expert_groups_allowed_but_invalid_top_k_rejected() {
        let mut args = ModelArgs::default();
        let moe = args.moe_config.as_mut().unwrap();
        moe.n_routed_experts = 4;
        moe.num_experts_per_tok = 2;
        args.validate().unwrap();
        args.moe_config.as_mut().unwrap().num_experts_per_tok = 3;
        assert!(args.validate().unwrap_err().contains("num_experts_per_tok"));
    }
}
