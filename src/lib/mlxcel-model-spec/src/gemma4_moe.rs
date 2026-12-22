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

//! Gemma 4 mixture-of-experts facts (the 26B-A4B layout, #4233).
//!
//! With `enable_moe_block`, every Gemma 4 layer runs its dense GeGLU MLP and
//! a routed GeGLU expert bank side by side on the post-attention residual
//! `x`:
//!
//! ```text
//! h1 = post_feedforward_layernorm_1(mlp(pre_feedforward_layernorm(x)))
//! (idx, w) = router(x)
//! h2 = post_feedforward_layernorm_2(experts(pre_feedforward_layernorm_2(x), idx, w))
//! ffn = post_feedforward_layernorm(h1 + h2)
//!
//! router(x):
//!   s   = proj(rms_norm(x) * scale * hidden_size^-0.5)
//!   idx = top_k(s, top_k_experts)
//!   w   = softmax(s[idx]) * per_expert_scale[idx]
//! ```
//!
//! The config fields and tensor names below are read by the MLX model
//! (`src/models/gemma4.rs`) and by the OpenXLA emitter
//! (`mlxcel-xla` `emitter/moe_families.rs`), so both build the same block.
//! Port of `Router` / `Experts` / `DecoderLayer` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/language.py>.

use serde_json::Value;

/// The router stem under the layer prefix.
pub const ROUTER: &str = "router";
/// The router's quantizable `[num_experts, hidden]` logit projection.
pub const ROUTER_PROJ: &str = "router.proj";
/// The router's `[hidden]` input scale, applied after a weightless RMS norm
/// together with `hidden_size^-0.5`.
pub const ROUTER_SCALE: &str = "router.scale";
/// The router's `[num_experts]` scale on each picked expert's weight.
pub const ROUTER_PER_EXPERT_SCALE: &str = "router.per_expert_scale";
/// The experts stem under the layer prefix.
pub const EXPERTS: &str = "experts";
/// The stacked bank's stem under [`EXPERTS`].
pub const SWITCH_GLU: &str = "switch_glu";
/// The stacked `[num_experts, out, in]` GeGLU bank (`gate_proj`, `up_proj`,
/// `down_proj`) under the layer prefix: [`EXPERTS`]`.`[`SWITCH_GLU`].
pub const EXPERT_BANK: &str = "experts.switch_glu";
/// The norm on the dense MLP output, before the sum.
pub const POST_FEEDFORWARD_LAYERNORM_1: &str = "post_feedforward_layernorm_1";
/// The norm on the experts' input.
pub const PRE_FEEDFORWARD_LAYERNORM_2: &str = "pre_feedforward_layernorm_2";
/// The norm on the experts' output, before the sum.
pub const POST_FEEDFORWARD_LAYERNORM_2: &str = "post_feedforward_layernorm_2";

/// The routed-expert counts of a Gemma 4 `text_config` with
/// `enable_moe_block = true`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gemma4Moe {
    /// Routed experts per layer (`num_experts`).
    pub num_experts: usize,
    /// Experts picked per token (`top_k_experts`).
    pub top_k_experts: usize,
    /// Each expert's GeGLU width (`moe_intermediate_size`).
    pub moe_intermediate_size: usize,
}

impl Gemma4Moe {
    /// The MoE facts from already-parsed fields: `None` without
    /// `enable_moe_block`, an error naming the first missing field otherwise.
    /// The counts' ranges are the reader's to check.
    pub fn from_fields(
        enable_moe_block: bool,
        num_experts: Option<usize>,
        top_k_experts: Option<usize>,
        moe_intermediate_size: Option<usize>,
    ) -> Result<Option<Self>, String> {
        if !enable_moe_block {
            return Ok(None);
        }
        let required = |value: Option<usize>, key: &str| {
            value.ok_or_else(|| {
                format!("Gemma4 text_config with `enable_moe_block = true` is missing `{key}`")
            })
        };
        Ok(Some(Self {
            num_experts: required(num_experts, "num_experts")?,
            top_k_experts: required(top_k_experts, "top_k_experts")?,
            moe_intermediate_size: required(moe_intermediate_size, "moe_intermediate_size")?,
        }))
    }

    /// The MoE facts of a Gemma 4 `text_config` object, as
    /// [`Self::from_fields`]; a present field of the wrong type is an error.
    pub fn from_text_config(text_config: &Value) -> Result<Option<Self>, String> {
        let optional = |key: &str| -> Result<Option<usize>, String> {
            match text_config.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        format!("Gemma4 text_config `{key}` must be a non-negative integer")
                    }),
            }
        };
        let enable = match text_config.get("enable_moe_block") {
            None | Some(Value::Null) => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                "Gemma4 text_config `enable_moe_block` must be a boolean".to_string()
            })?,
        };
        Self::from_fields(
            enable,
            optional("num_experts")?,
            optional("top_k_experts")?,
            optional("moe_intermediate_size")?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dense_config_has_no_moe() {
        assert_eq!(Gemma4Moe::from_text_config(&json!({})), Ok(None));
        assert_eq!(
            Gemma4Moe::from_text_config(&json!({"enable_moe_block": false, "num_experts": 4})),
            Ok(None)
        );
    }

    #[test]
    fn moe_config_reads_the_26b_counts() {
        let moe = Gemma4Moe::from_text_config(&json!({
            "enable_moe_block": true,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
        }));
        assert_eq!(
            moe,
            Ok(Some(Gemma4Moe {
                num_experts: 128,
                top_k_experts: 8,
                moe_intermediate_size: 704,
            }))
        );
    }

    #[test]
    fn missing_and_mistyped_fields_are_named() {
        let err = Gemma4Moe::from_text_config(&json!({
            "enable_moe_block": true,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
        }))
        .unwrap_err();
        assert!(err.contains("`num_experts`"), "{err}");
        let err = Gemma4Moe::from_text_config(&json!({
            "enable_moe_block": true,
            "num_experts": -1,
        }))
        .unwrap_err();
        assert!(err.contains("`num_experts` must be"), "{err}");
        let err = Gemma4Moe::from_text_config(&json!({"enable_moe_block": "yes"})).unwrap_err();
        assert!(
            err.contains("`enable_moe_block` must be a boolean"),
            "{err}"
        );
    }

    #[test]
    fn joined_names_extend_their_stems() {
        for name in [ROUTER_PROJ, ROUTER_SCALE, ROUTER_PER_EXPERT_SCALE] {
            assert!(name.starts_with(&format!("{ROUTER}.")), "{name}");
        }
        assert_eq!(EXPERT_BANK, format!("{EXPERTS}.{SWITCH_GLU}"));
    }
}
