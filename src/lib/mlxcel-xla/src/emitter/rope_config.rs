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

//! Reader for the `rope_scaling` block of a dense `config.json` (#4195).
//!
//! It turns the block into a [`RopeScaling`] and nothing else: the tables are
//! built in [`rope`](super::rope) from the shared arithmetic in
//! `mlxcel_core::rope_scaling_math`. The reader is kept apart from the rest of
//! [`Config::from_json_str`](super::config::Config::from_json_str) so it can
//! move into the backend-neutral model spec crate (#4203) as one unit.
//!
//! A transformers 5 `rope_parameters` block reaches this reader as
//! `rope_scaling`: the dense reader lifts it first through
//! `mlxcel_core::rope_parameters::lift_rope_parameters`, the lift the MLX
//! configs use.

use super::config::{LongRopeShort, RopeScaling};
use mlxcel_model_spec::dense_family::{
    NTK_ALPHA_SCALING_TYPE, RopeBase, ntk_alpha_applies, ntk_alpha_rope_base,
};
use serde_json::Value;

/// The config values outside the block that a scheme reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RopeContext<'a> {
    /// `model_type` of the text config.
    pub model_type: Option<&'a str>,
    /// The rotated width (`head_dim`, or the partial-RoPE `rotary_dim`).
    pub rotary_width: usize,
    /// Top-level `max_position_embeddings`.
    pub max_position_embeddings: Option<usize>,
    /// Top-level `original_max_position_embeddings` (Phi-3 writes it there).
    pub original_max_position_embeddings: Option<usize>,
    /// Phi4MM always rotates with its long table.
    pub phi4mm: bool,
}

/// Read a `rope_scaling` block (absent or `null` is plain RoPE).
///
/// Supported: plain, `default`, in-context `dynamic`, `mrope`, Gemma 3's
/// `linear`, `llama3`, `yarn` and `longrope` / `su`. Any other scheme fails
/// with an error naming it.
pub(crate) fn rope_scaling_from_json(
    scaling: Option<&Value>,
    ctx: &RopeContext<'_>,
) -> Result<RopeScaling, String> {
    let scaling = match scaling {
        None | Some(Value::Null) => return Ok(RopeScaling::Plain),
        Some(scaling) => scaling,
    };
    let rope_type = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(Value::as_str);
    let has_mrope_section = scaling.get("mrope_section").is_some();
    if rope_type == Some("mrope") && !has_mrope_section {
        return Err("config.json rope_scaling.rope_type = \"mrope\" requires \
             rope_scaling.mrope_section"
            .to_string());
    }
    match rope_type {
        // `default` is HF's identity rope (Seed-OSS). `dynamic` NTK
        // (InternLM2/3) is identity within the original context and only
        // rescales beyond it, so short / in-context generation is served as
        // plain RoPE here (both use `rope_theta`); the long-context NTK rescale
        // is a follow-up. Some Qwen/GLM configs omit the type while carrying
        // the M-RoPE section table; the table is the explicit schema signal in
        // that representation.
        Some("default") | Some("dynamic") | Some("mrope") => Ok(RopeScaling::Plain),
        // The qualified Gemma3 MLX implementation and upstream mlx-vlm Gemma3
        // model select distinct local/global bases but do not apply the
        // conversion metadata's legacy linear scaling block. Preserve that
        // reference contract instead of silently applying a different HF-only
        // position scale.
        Some("linear") if ctx.model_type == Some("gemma3_text") => Ok(RopeScaling::Plain),
        None if has_mrope_section => Ok(RopeScaling::Plain),
        // Gemma 4 full-attention layers (#4199): the exponents are normalized
        // by the whole head and only the leading fraction of pairs rotates.
        // Only Gemma 4 defines it; any other family keeps the named refusal,
        // since its rotary width may already carry the partial factor.
        Some("proportional")
            if matches!(ctx.model_type, Some("gemma4_text" | "gemma4_unified_text")) =>
        {
            Ok(RopeScaling::Proportional {
                partial_rotary_factor: optional_number(
                    scaling,
                    "proportional",
                    "partial_rotary_factor",
                )?
                .unwrap_or(mlxcel_model_spec::gemma4_layout::DEFAULT_PARTIAL_ROTARY_FACTOR),
            })
        }
        Some("llama3") => llama3_from_json(scaling),
        Some("yarn") => yarn_from_json(scaling, ctx),
        Some("longrope") if ctx.phi4mm => phi4mm_longrope_from_json(scaling, ctx),
        Some("longrope") | Some("su") => longrope_from_json(scaling, ctx),
        other => Err(format!(
            "the OpenXLA emitter supports plain / default / (in-context) dynamic, \
             proportional (Gemma 4 only), llama3, yarn and longrope RoPE scaling; config.json \
             rope_scaling.rope_type = {other:?} is not supported"
        )),
    }
}

/// The RoPE base a family rotates with (#4194).
///
/// [`RopeBase::Theta`] is `rope_theta` as written. [`RopeBase::NtkAlpha`]
/// (HunYuan dense) stretches it once by a fixed `alpha` when the block's type
/// is `dynamic`: `theta * alpha^(d / (d - 2))` with `d` the rotated width,
/// through the arithmetic the MLX model uses
/// (`mlxcel_model_spec::dense_family::ntk_alpha_rope_base`). transformers
/// applies the stretch only for a non-zero `alpha`, so an absent, `null` or
/// zero `alpha` leaves the base unchanged; [`rope_scaling_from_json`] serves
/// the same `dynamic` block as plain RoPE on the stretched base.
pub(crate) fn rope_base_from_json(
    rule: RopeBase,
    scaling: Option<&Value>,
    theta: f64,
    rotary_width: usize,
) -> Result<f64, String> {
    let scaling = match (rule, scaling) {
        (RopeBase::NtkAlpha, Some(scaling)) if !scaling.is_null() => scaling,
        _ => return Ok(theta),
    };
    let rope_type = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(Value::as_str);
    if rope_type != Some(NTK_ALPHA_SCALING_TYPE) {
        return Ok(theta);
    }
    const SCHEME: &str = NTK_ALPHA_SCALING_TYPE;
    let alpha = match optional_number(scaling, SCHEME, "alpha")? {
        Some(alpha) if ntk_alpha_applies(rope_type, Some(alpha as f32)) => {
            positive(SCHEME, "alpha", alpha)?
        }
        _ => return Ok(theta),
    };
    if rotary_width <= 2 {
        return Err(format!(
            "config.json rope_scaling ({SCHEME}) `alpha` needs a rotated width above 2, \
             got {rotary_width}"
        ));
    }
    let base = ntk_alpha_rope_base(theta as f32, alpha as f32, rotary_width);
    positive(SCHEME, "alpha-scaled rope_theta", f64::from(base))
}

fn llama3_from_json(scaling: &Value) -> Result<RopeScaling, String> {
    let sf = |k: &str| -> Result<f64, String> {
        scaling
            .get(k)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("config.json rope_scaling missing number `{k}`"))
    };
    let orig_ctx = scaling
        .get("original_max_position_embeddings")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| {
            "config.json rope_scaling missing `original_max_position_embeddings`".to_string()
        })?;
    Ok(RopeScaling::Llama3 {
        factor: sf("factor")?,
        low_freq_factor: sf("low_freq_factor")?,
        high_freq_factor: sf("high_freq_factor")?,
        orig_ctx,
    })
}

/// An optional number in the block: absent or `null` is `None`, anything
/// that is not a number is an error naming the key.
fn optional_number(scaling: &Value, scheme: &str, key: &str) -> Result<Option<f64>, String> {
    match scaling.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value.as_f64().map(Some).ok_or_else(|| {
            format!("config.json rope_scaling ({scheme}) `{key}` must be a number, got {value}")
        }),
    }
}

/// A positive value that stays finite in f32 (the tables are built and
/// scaled in f32), or an error naming the key.
fn positive(scheme: &str, key: &str, value: f64) -> Result<f64, String> {
    if value.is_finite() && (value as f32).is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(format!(
            "config.json rope_scaling ({scheme}) `{key}` = {value} must be a positive finite number"
        ))
    }
}

/// The trained context a scheme is fitted to: the block's
/// `original_max_position_embeddings`, then the top-level one (the order
/// `models::phi3::ModelArgs::original_max_position_embeddings` reads them).
fn original_context(
    scaling: &Value,
    scheme: &str,
    ctx: &RopeContext<'_>,
) -> Result<Option<usize>, String> {
    match scaling.get("original_max_position_embeddings") {
        None | Some(Value::Null) => Ok(ctx.original_max_position_embeddings),
        Some(value) => value.as_u64().map(|n| Some(n as usize)).ok_or_else(|| {
            format!(
                "config.json rope_scaling ({scheme}) `original_max_position_embeddings` must be \
                 a non-negative integer, got {value}"
            )
        }),
    }
}

/// YaRN, matching transformers' `_compute_yarn_parameters`.
///
/// `factor` falls back to `max_position_embeddings / original` as
/// transformers does; the original context falls back to
/// `max_position_embeddings`. The attention factor is resolved here by the
/// transformers rule (`mlxcel_core::rope_scaling_math::transformers_yarn_attention_factor`):
/// a declared `attention_factor`, else the `mscale` / `mscale_all_dim` ratio
/// when both are non-zero, else `0.1 * ln(factor) + 1`.
fn yarn_from_json(scaling: &Value, ctx: &RopeContext<'_>) -> Result<RopeScaling, String> {
    const SCHEME: &str = "yarn";
    let orig = original_context(scaling, SCHEME, ctx)?
        .or(ctx.max_position_embeddings)
        .ok_or_else(|| {
            "config.json rope_scaling.rope_type = \"yarn\" requires \
             `original_max_position_embeddings` (or `max_position_embeddings`)"
                .to_string()
        })?;
    let orig_ctx = positive(SCHEME, "original_max_position_embeddings", orig as f64)?;
    let factor = match optional_number(scaling, SCHEME, "factor")? {
        Some(factor) => factor,
        None => match ctx.max_position_embeddings {
            Some(max) => max as f64 / orig_ctx,
            None => {
                return Err(
                    "config.json rope_scaling.rope_type = \"yarn\" requires a numeric \
                     `factor`"
                        .to_string(),
                );
            }
        },
    };
    let factor = positive(SCHEME, "factor", factor)?;
    // transformers reads `beta_fast or 32` / `beta_slow or 1`.
    let beta = |key: &str, default: f64| -> Result<f64, String> {
        match optional_number(scaling, SCHEME, key)? {
            None => Ok(default),
            Some(0.0) => Ok(default),
            Some(value) => positive(SCHEME, key, value),
        }
    };
    let beta_fast = beta("beta_fast", 32.0)?;
    let beta_slow = beta("beta_slow", 1.0)?;
    let truncate = match scaling.get("truncate") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(truncate)) => *truncate,
        Some(other) => {
            return Err(format!(
                "config.json rope_scaling (yarn) `truncate` must be a boolean, got {other}"
            ));
        }
    };
    let declared = optional_number(scaling, SCHEME, "attention_factor")?
        .map(|value| positive(SCHEME, "attention_factor", value))
        .transpose()?;
    let non_negative = |key: &str| -> Result<Option<f64>, String> {
        match optional_number(scaling, SCHEME, key)? {
            Some(value) if !(value.is_finite() && value >= 0.0) => Err(format!(
                "config.json rope_scaling (yarn) `{key}` = {value} must be a non-negative finite number"
            )),
            value => Ok(value),
        }
    };
    let mscale = non_negative("mscale")?;
    let mscale_all_dim = non_negative("mscale_all_dim")?;
    let attention_factor = mlxcel_core::rope_scaling_math::transformers_yarn_attention_factor(
        factor as f32,
        declared.map(|value| value as f32),
        mscale.map(|value| value as f32),
        mscale_all_dim.map(|value| value as f32),
    ) as f64;
    Ok(RopeScaling::Yarn {
        factor,
        orig_ctx,
        beta_fast,
        beta_slow,
        truncate,
        attention_factor,
    })
}

/// A factor list of exactly `rotary_width / 2` positive finite entries.
fn factor_list(
    scaling: &Value,
    key: &str,
    ctx: &RopeContext<'_>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(values) = scaling.get(key).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let half = ctx.rotary_width / 2;
    let values = values
        .as_array()
        .ok_or_else(|| format!("LongRoPE rope_scaling.{key} must be an array of numbers"))?;
    let factors = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_f64()
                .filter(|factor| factor.is_finite() && *factor > 0.0)
                .ok_or_else(|| {
                    format!("LongRoPE rope_scaling.{key}[{index}] must be a positive finite number")
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if factors.len() != half {
        return Err(format!(
            "LongRoPE rope_scaling.{key} requires {half} entries (rotary width / 2), got {}",
            factors.len()
        ));
    }
    Ok(Some(factors))
}

/// LongRoPE (SuScaled RoPE) for every family but Phi4MM.
///
/// Both tables are kept; [`rope`](super::rope) rotates with `short_factor`
/// when the compiled context capacity fits in
/// `original_max_position_embeddings` and with `long_factor` beyond it. That
/// is transformers' `Phi3LongRoPEScaledRotaryEmbedding` choice for a sequence
/// that fills the capacity, and the capacity is part of the artifact identity
/// (the tables are constants of the emitted graph, and the vmfb cache key
/// carries the capacity), so the two regimes never share an artifact.
///
/// The attention scale is a declared `attention_factor` for both tables, else
/// the table's own `short_mscale` / `long_mscale`, else
/// `sqrt(1 + ln(M / L) / ln(L))` (`longrope_default_scale`), as
/// `models::phi3::SuRope` resolves it. A block without `short_factor` uses
/// the long table at every capacity, as the MLX path does.
fn longrope_from_json(scaling: &Value, ctx: &RopeContext<'_>) -> Result<RopeScaling, String> {
    const SCHEME: &str = "longrope";
    let long = factor_list(scaling, "long_factor", ctx)?
        .ok_or_else(|| "LongRoPE requires rope_scaling.long_factor".to_string())?;
    let short = factor_list(scaling, "short_factor", ctx)?;
    let original = original_context(scaling, SCHEME, ctx)?
        .ok_or_else(|| "LongRoPE requires original_max_position_embeddings".to_string())?;
    if original <= 1 {
        return Err(format!(
            "LongRoPE original_max_position_embeddings = {original} must be greater than 1"
        ));
    }
    let declared = optional_number(scaling, SCHEME, "attention_factor")?
        .map(|value| positive(SCHEME, "attention_factor", value))
        .transpose()?;
    let scale_for = |key: &str| -> Result<f64, String> {
        if let Some(declared) = declared {
            return Ok(declared);
        }
        if let Some(mscale) = optional_number(scaling, SCHEME, key)? {
            return positive(SCHEME, key, mscale);
        }
        let maximum = ctx.max_position_embeddings.ok_or_else(|| {
            "LongRoPE requires max_position_embeddings for its default attention scale".to_string()
        })?;
        Ok(mlxcel_core::rope_scaling_math::longrope_default_scale(
            maximum, original,
        ))
    };
    let amplitude = scale_for("long_mscale")?;
    let short = match short {
        Some(factors) => Some(LongRopeShort {
            factors,
            amplitude: scale_for("short_mscale")?,
            original_max: original,
        }),
        None => None,
    };
    Ok(RopeScaling::LongRope {
        factors: long,
        amplitude,
        short,
    })
}

/// Phi4MM's LongRoPE: the released runtime always materializes the long
/// table, with the amplitude derived from max / original context.
fn phi4mm_longrope_from_json(
    scaling: &Value,
    ctx: &RopeContext<'_>,
) -> Result<RopeScaling, String> {
    let values = scaling
        .get("long_factor")
        .and_then(Value::as_array)
        .ok_or_else(|| "Phi4MM LongRoPE requires rope_scaling.long_factor".to_string())?;
    let factors = values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            value
                .as_f64()
                .ok_or_else(|| format!("Phi4MM rope_scaling.long_factor[{index}] must be finite"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if factors.len() != ctx.rotary_width / 2
        || factors
            .iter()
            .any(|factor| !factor.is_finite() || *factor <= 0.0)
    {
        return Err(format!(
            "Phi4MM LongRoPE requires {} positive finite factors, got {}",
            ctx.rotary_width / 2,
            factors.len()
        ));
    }
    let original = ctx
        .original_max_position_embeddings
        .ok_or_else(|| "Phi4MM LongRoPE requires original_max_position_embeddings".to_string())?;
    let maximum = ctx
        .max_position_embeddings
        .ok_or_else(|| "Phi4MM LongRoPE requires max_position_embeddings".to_string())?;
    if original <= 1 || maximum < original {
        return Err(format!(
            "invalid Phi4MM LongRoPE context bounds: original={original}, maximum={maximum}"
        ));
    }
    let amplitude = mlxcel_core::rope_scaling_math::longrope_default_scale(maximum, original);
    Ok(RopeScaling::LongRope {
        factors,
        amplitude,
        short: None,
    })
}
