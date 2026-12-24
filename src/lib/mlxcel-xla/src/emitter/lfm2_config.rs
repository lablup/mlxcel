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

//! The LFM2 / LFM2-MoE config reader (issue #4200).
//!
//! Each layer is a gated short conv ([`MixerKind::ShortConv`]) or full
//! attention with a per-head q/k RMSNorm, chosen by the shared schedule rule
//! ([`mlxcel_model_spec::hybrid_layers::lfm2_attention_layers`]), and every
//! layer ends in a SwiGLU FFN: dense for `lfm2` and for the first
//! `num_dense_layers` of `lfm2_moe`, the sigmoid-routed MoE of
//! [`moe_families::lfm2_moe`](super::moe_families) after that. The block is
//! the standard pre-norm `x + mixer(norm(x))`, `x + ffn(norm(x))`, so the
//! shared hybrid layer loop emits it.

use mlxcel_model_spec::hybrid_layers::{
    LFM2_DEFAULT_CONV_L_CACHE, LFM2_DEFAULT_ROPE_THETA, lfm2_attention_layers, lfm2_ffn_dim,
};
use serde_json::Value;

use super::config::{
    Config, MixerKind, NormStyle, QkNorm, QuantConfig, RopeScaling, WeightScheme, check_layer_count,
};
use super::config_bounds::check_attention_dims;
use super::ssm_short_conv::ShortConvConfig;

pub(super) fn from_json(v: &Value, quantization: Option<QuantConfig>) -> Result<Config, String> {
    let moe_family = v.get("model_type").and_then(Value::as_str) == Some("lfm2_moe");
    let family = if moe_family { "lfm2_moe" } else { "lfm2" };
    let get = |key: &str| v.get(key).filter(|x| !x.is_null());
    let opt_uint = |key: &str| -> Result<Option<usize>, String> {
        get(key)
            .map(|x| {
                x.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| format!("{family} `{key}` must be a non-negative integer"))
            })
            .transpose()
    };
    let uint = |key: &str| -> Result<usize, String> {
        opt_uint(key)?.ok_or_else(|| format!("{family} config.json missing integer `{key}`"))
    };
    let boolean = |key: &str, default: bool| -> Result<bool, String> {
        get(key).map_or(Ok(default), |x| {
            x.as_bool()
                .ok_or_else(|| format!("{family} `{key}` must be a boolean"))
        })
    };
    let number = |key: &str| -> Result<Option<f64>, String> {
        get(key)
            .map(|x| {
                x.as_f64()
                    .ok_or_else(|| format!("{family} `{key}` must be a number"))
            })
            .transpose()
    };

    let hidden = uint("hidden_size")?;
    let n_layers = check_layer_count(uint("num_hidden_layers")?)?;
    let vocab = uint("vocab_size")?;
    let n_q = uint("num_attention_heads")?;
    let n_kv = opt_uint("num_key_value_heads")?.unwrap_or(n_q);
    for (name, x) in [
        ("hidden_size", hidden),
        ("num_hidden_layers", n_layers),
        ("vocab_size", vocab),
        ("num_attention_heads", n_q),
        ("num_key_value_heads", n_kv),
    ] {
        if x == 0 {
            return Err(format!("{family} `{name}` must be positive"));
        }
    }
    if !hidden.is_multiple_of(n_q) {
        return Err(format!(
            "{family} hidden_size {hidden} must be a multiple of num_attention_heads {n_q}"
        ));
    }
    check_attention_dims(family, n_q, n_kv, hidden / n_q)?;
    if get("rope_scaling").is_some() {
        return Err(format!(
            "{family} rope_scaling is not supported (every LFM2 release uses plain RoPE)"
        ));
    }
    if let Some(kind) = get("rope_parameters")
        .and_then(|p| p.get("rope_type"))
        .and_then(Value::as_str)
        .filter(|kind| *kind != "default")
    {
        return Err(format!(
            "{family} rope_parameters.rope_type {kind:?} is not supported (plain RoPE only)"
        ));
    }
    // The nested base wins, as in `mlxcel_core::rope_parameters` (#4245).
    let rope_theta = match get("rope_parameters")
        .and_then(|p| p.get("rope_theta"))
        .and_then(Value::as_f64)
    {
        Some(theta) => theta,
        None => number("rope_theta")?.unwrap_or(LFM2_DEFAULT_ROPE_THETA),
    };
    let eps = number("norm_eps")?.unwrap_or(1e-5) as f32;

    let attention = lfm2_attention_layers(v, n_layers)?;
    let layer_mixers: Vec<MixerKind> = attention
        .iter()
        .map(|&a| {
            if a {
                MixerKind::Attention
            } else {
                MixerKind::ShortConv
            }
        })
        .collect();
    let short_conv = layer_mixers
        .contains(&MixerKind::ShortConv)
        .then(|| -> Result<ShortConvConfig, String> {
            let sc = ShortConvConfig {
                kernel: opt_uint("conv_L_cache")?.unwrap_or(LFM2_DEFAULT_CONV_L_CACHE),
                channels: hidden,
                bias: boolean("conv_bias", false)?,
            };
            sc.validate()?;
            Ok(sc)
        })
        .transpose()?;

    // The dense SwiGLU width. `lfm2` sizes it from `block_ff_dim` (or the
    // transformers 5 `intermediate_size`) with the auto-adjust rule; `lfm2_moe`
    // configs carry the final `intermediate_size`.
    let ff_dim = match opt_uint("intermediate_size")? {
        Some(dim) => dim,
        None => uint("block_ff_dim")?,
    };
    let inter = lfm2_ffn_dim(
        ff_dim,
        boolean("block_auto_adjust_ff_dim", !moe_family)?,
        number("block_ffn_dim_multiplier")?,
        opt_uint("block_multiple_of")?.unwrap_or(256),
    )?;
    if inter == 0 {
        return Err(format!("{family} feed-forward width must be positive"));
    }
    let moe = if moe_family {
        Some(super::moe_families_hybrid::lfm2_moe(v, n_layers)?)
    } else {
        None
    };
    let tie_word_embeddings = match get("tie_word_embeddings") {
        Some(_) => boolean("tie_word_embeddings", true)?,
        None => boolean("tie_embedding", true)?,
    };
    Ok(Config {
        hidden,
        inter,
        vocab,
        n_layers,
        n_q,
        n_kv,
        head_dim: hidden / n_q,
        eps,
        rope_theta,
        rope: RopeScaling::Plain,
        qk_norm: Some(QkNorm {
            per_head: true,
            one_plus: false,
            weightless: false,
            rope_layers_only: false,
        }),
        tie_word_embeddings,
        norm_style: NormStyle::Plain,
        weight_scheme: if moe_family {
            WeightScheme::Lfm2Moe
        } else {
            WeightScheme::Lfm2
        },
        moe,
        short_conv,
        layer_mixers,
        quantization,
        ..Config::llama_3_2_1b()
    })
}
