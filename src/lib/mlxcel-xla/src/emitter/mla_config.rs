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

//! Shared multi-head latent attention (MLA) config reader for the standard
//! decoder path (issue #4197).
//!
//! Every MLA family reads its dimensions through [`parse_mla`] and its
//! attention flags through [`mla_attention`]; the attention itself is the one
//! `emit_mla_attention` in `model.rs`, and a MoE family's FFN is the shared MoE
//! primitive. The checkpoint's latent-expansion layout is adopted by
//! [`adopt_kv_layout`] from the tensor names, with the rule the MLX loader uses
//! ([`mlxcel_model_spec::mla::kv_layout`]).
//!
//! | family | q | expansion | RoPE | scale |
//! |---|---|---|---|---|
//! | `deepseek_v2` | LoRA or direct | `kv_b_proj` | interleaved | YaRN mscale |
//! | `deepseek_v3` | LoRA | `kv_b_proj` or split | `rope_interleave` (true) | YaRN mscale |
//! | `glm4_moe_lite` | LoRA | `kv_b_proj` or split | `rope_interleave` (true) | YaRN mscale |
//! | `minicpm3` | LoRA | `kv_b_proj` | half-split | YaRN mscale |
//! | `youtu_vl` | LoRA | `kv_b_proj` | `rope_interleave` (true) | YaRN mscale |

use serde_json::Value;

use mlxcel_model_spec::mla::{KvLayout, kv_layout, softmax_mscale};

use super::config::{Config, MlaConfig, WeightScheme};

/// The attention flags an MLA family arm sets on its `Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MlaAttention {
    pub mla: MlaConfig,
    /// The score head width `qk_nope_head_dim + qk_rope_head_dim`.
    pub head_dim: usize,
    /// RoPE rotates only the `qk_rope_head_dim` sub-head.
    pub rotary_dim: usize,
    /// GPT-J-style interleaved pairs (DeepSeek) or half-split (MiniCPM3).
    pub rope_interleaved: bool,
    /// The softmax scale when the DeepSeek YaRN correction applies:
    /// `q_head_dim^-0.5 * mscale^2`. `None` keeps `q_head_dim^-0.5`.
    pub attention_multiplier: Option<f64>,
}

/// The rotation convention of an MLA family's rope sub-head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MlaRope {
    /// `rope_interleave` from the config, interleaved when absent (DeepSeek-V3,
    /// GLM-4.7-Flash, Youtu-VL; HF `apply_rotary_pos_emb_interleave`).
    InterleaveFlag,
    /// Always interleaved (DeepSeek-V2's complex rotary).
    Interleaved,
    /// Always half-split (MiniCPM3's `rotate_half`).
    HalfSplit,
}

fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|x| !x.is_null())
}

fn positive(v: &Value, family: &str, key: &str) -> Result<Option<usize>, String> {
    match field(v, key) {
        None => Ok(None),
        Some(x) => x
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .map(Some)
            .ok_or_else(|| format!("{family} MLA `{key}` must be a positive integer, got {x}")),
    }
}

/// The HF default for a dimension a family's config may leave out: MiniCPM3's
/// `v_head_dim` is `hidden_size / num_attention_heads`. A zero quotient is no
/// default, so the key is reported missing.
fn default_dim(v: &Value, family: &str, key: &str) -> Option<usize> {
    if family != "minicpm3" || key != "v_head_dim" {
        return None;
    }
    let hidden = field(v, "hidden_size")?.as_u64()?;
    let heads = field(v, "num_attention_heads")?.as_u64()?;
    usize::try_from(hidden.checked_div(heads)?)
        .ok()
        .filter(|d| *d > 0)
}

/// Parse a family's MLA dimensions. `Ok(None)` for a config with no
/// `kv_lora_rank` (no MLA); otherwise every dimension must be positive, the
/// rope sub-head even, and a `q_lora_rank` of `null` (or absent) selects the
/// direct `q_proj`. Errors name `family`.
pub(super) fn parse_mla(v: &Value, family: &str) -> Result<Option<MlaConfig>, String> {
    let Some(kv_lora_rank) = positive(v, family, "kv_lora_rank")? else {
        return Ok(None);
    };
    let dim = |key: &str| -> Result<usize, String> {
        positive(v, family, key)?
            .or_else(|| default_dim(v, family, key))
            .ok_or_else(|| format!("{family} MLA config.json missing integer `{key}`"))
    };
    let parsed = MlaConfig {
        q_lora_rank: positive(v, family, "q_lora_rank")?,
        kv_layout: KvLayout::Fused,
        fixed_latent_eps: true,
        absorb_decode: false,
        kv_lora_rank,
        qk_nope_head_dim: dim("qk_nope_head_dim")?,
        qk_rope_head_dim: dim("qk_rope_head_dim")?,
        v_head_dim: dim("v_head_dim")?,
    };
    if !parsed.qk_rope_head_dim.is_multiple_of(2) {
        return Err(format!(
            "{family} MLA qk_rope_head_dim {} must be even for RoPE",
            parsed.qk_rope_head_dim
        ));
    }
    Ok(Some(parsed))
}

/// The MLA attention flags of an MLA family: its dimensions ([`parse_mla`],
/// required here), the rope convention, and the softmax scale. A q / kv /
/// o projection bias (`attention_bias = true`) has no MLA emit and is refused.
pub(super) fn mla_attention(
    v: &Value,
    family: &str,
    rope: MlaRope,
) -> Result<MlaAttention, String> {
    if field(v, "attention_bias").and_then(Value::as_bool) == Some(true) {
        return Err(format!(
            "the OpenXLA {family} MLA emitter does not support attention_bias = true \
             for q_a_proj, kv_a_proj_with_mqa, or o_proj"
        ));
    }
    let mla = parse_mla(v, family)?
        .ok_or_else(|| format!("{family} MLA config.json missing integer `kv_lora_rank`"))?;
    let rope_interleaved = match rope {
        MlaRope::InterleaveFlag => field(v, "rope_interleave")
            .and_then(Value::as_bool)
            .unwrap_or(true),
        MlaRope::Interleaved => true,
        MlaRope::HalfSplit => false,
    };
    // Checked before the first sum of the dimensions (issue #4244).
    let n_q = positive(v, family, "num_attention_heads")?
        .ok_or_else(|| format!("{family} MLA config.json missing integer `num_attention_heads`"))?;
    mla.validate(n_q).map_err(|e| format!("{family} {e}"))?;
    let head_dim = mla.q_head_dim();
    let scaling = field(v, "rope_scaling");
    let number = |key: &str| scaling.and_then(|s| field(s, key)).and_then(Value::as_f64);
    let attention_multiplier = softmax_mscale(number("mscale_all_dim"), number("factor"))
        .map(|m| (head_dim as f64).powf(-0.5) * m * m);
    // The graph carries the scale as f32, so it must stay finite there.
    if let Some(scale) = attention_multiplier
        && !(scale as f32).is_finite()
    {
        return Err(format!(
            "{family} MLA softmax scale {scale} from rope_scaling `mscale_all_dim` / \
             `factor` must be finite"
        ));
    }
    Ok(MlaAttention {
        mla,
        head_dim,
        rotary_dim: mla.qk_rope_head_dim,
        rope_interleaved,
        attention_multiplier,
    })
}

/// Adopt the checkpoint's MLA latent-expansion layout: the split `embed_q` /
/// `unembed_out` pair when every attention layer ships it, the fused
/// `kv_b_proj` when every one ships that. A checkpoint with neither, or with a
/// mix, is refused by name. No-op without MLA, for Kimi-Linear (its own
/// loader reads the split pair), and for a directory without weights.
pub(super) fn adopt_kv_layout(
    config: &mut Config,
    model_dir: &std::path::Path,
) -> Result<(), String> {
    if config.mla.is_none() || config.weight_scheme == WeightScheme::KimiLinear {
        return Ok(());
    }
    if !model_dir.join("model.safetensors").is_file()
        && !model_dir.join("model.safetensors.index.json").is_file()
    {
        return Ok(());
    }
    let files = super::recurrent_checkpoint::checkpoint_files(model_dir)?;
    let header = super::quant_plan::checkpoint_header(files)?;
    let stem = crate::weight_names::scheme_names(config.weight_scheme).layer_stem;
    let mut adopted: Option<KvLayout> = None;
    for li in (0..config.n_layers).filter(|&li| config.attn_layer_index(li).is_some()) {
        let prefix = format!("{stem}{li}.self_attn");
        let layout = kv_layout(&prefix, |name| header.contains_key(name)).ok_or_else(|| {
            format!(
                "{}: MLA layer {li} ships neither `{prefix}.kv_b_proj.weight` nor the \
                 `{prefix}.embed_q.weight` / `unembed_out.weight` pair",
                model_dir.display()
            )
        })?;
        if layout == KvLayout::Split
            && !header.contains_key(&format!("{prefix}.{}", mlxcel_model_spec::mla::UNEMBED_OUT))
        {
            return Err(format!(
                "{}: MLA layer {li} ships `{prefix}.embed_q.weight` without its \
                 `unembed_out.weight`",
                model_dir.display()
            ));
        }
        match adopted {
            None => adopted = Some(layout),
            Some(first) if first != layout => {
                return Err(format!(
                    "{}: MLA layers mix the fused kv_b_proj and the split embed_q / \
                     unembed_out expansion; expected one layout for every layer",
                    model_dir.display()
                ));
            }
            Some(_) => {}
        }
    }
    if let (Some(layout), Some(mla)) = (adopted, config.mla.as_mut()) {
        mla.kv_layout = layout;
    }
    Ok(())
}

/// Environment switch for the absorbed MLA decode (issue #4251). It takes the
/// spellings of the MLX path's `MLXCEL_MLA_ABSORBED`: an on or off spelling
/// forces the form, and an unset or unrecognized value keeps
/// [`MLA_ABSORB_DEFAULT`].
pub const MLA_ABSORB_ENV: &str = "MLXCEL_XLA_MLA_ABSORB";

/// Whether an unset [`MLA_ABSORB_ENV`] absorbs. On: the absorbed decode
/// measured faster than the expanded one on GB10 with DeepSeek-V2-Lite,
/// GLM-4.7-Flash and MiniCPM3-4B, at a 256 and a 2048 capacity (issue #4251).
pub(super) const MLA_ABSORB_DEFAULT: bool = true;

/// [`mla_absorb_requested`] with the raw [`MLA_ABSORB_ENV`] value passed in, so
/// unit tests cover every branch without mutating the process env.
pub(super) fn mla_absorb_with_override(raw: Option<&str>) -> bool {
    mlxcel_core::mla::AbsorbedMode::parse(raw).resolve(MLA_ABSORB_DEFAULT)
}

/// Whether the loader selects the absorbed MLA decode graphs
/// ([`MlaConfig::absorb_decode`]), from [`MLA_ABSORB_ENV`].
#[must_use]
#[cfg_attr(not(feature = "iree"), allow(dead_code))]
pub fn mla_absorb_requested() -> bool {
    mla_absorb_with_override(std::env::var(MLA_ABSORB_ENV).ok().as_deref())
}

#[cfg(test)]
#[path = "mla_config_tests.rs"]
mod tests;
