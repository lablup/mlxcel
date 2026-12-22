// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0

//! Raw Hugging Face Falcon-H1 dimensions and muP semantics.
//!
//! The config alone describes a raw Hugging Face checkpoint, whose weights
//! carry no muP multiplier, so every factor is applied at runtime. An mlx-lm
//! conversion (`mlx-community/Falcon-H1-*`) already has every multiplier
//! except `key_multiplier` folded into its weights, with two gaps: `v_proj`
//! lacks `attention_in_multiplier` and no bias is scaled. [`Config::from_json`]
//! tells the two apart from the checkpoint's `conv1d.weight` orientation
//! ([`mlxcel_model_spec::falcon_h1_layout`], shared with the MLX loader) and
//! [`adopt_checkpoint_layout`] then sets the folded factors to 1.0 and records
//! the two gaps ([`MlxFoldGaps`]) for the emitter to close, so both backends
//! read a checkpoint under the same contract (#3806).
use super::builder::{Builder, Val};
use super::config::{
    Config, MixerKind, QuantConfig, RopeScaling, SsmConfig, SsmKind, WeightScheme,
    check_layer_count,
};
use super::config_bounds::{check_attention_dims, check_attention_heads};
use super::recurrent_config::json_f32;
use super::ssm::{scale, to_f32};
use mlxcel_model_spec::falcon_h1_layout::FalconH1Layout;
use serde_json::Value;

/// Runtime factors for original HF weights, which have not folded muP scaling.
/// For an mlx-lm conversion ([`FalconH1Layout::Mlx`]) every factor but `key`
/// is 1.0 here, since the weights already carry it (see the module docs).
#[derive(Clone, Debug)]
pub struct FalconH1Config {
    /// The checkpoint contract these factors follow. Parsing a config alone
    /// assumes [`FalconH1Layout::RawHf`]; [`Config::from_json`] reads it from
    /// the checkpoint.
    pub layout: FalconH1Layout,
    /// What an mlx-lm conversion's weights still owe on top of the factors
    /// below; [`MlxFoldGaps::NONE`] for a raw checkpoint, whose runtime
    /// factors already cover every weight and bias.
    pub mlx_gaps: MlxFoldGaps,
    pub attention_in: f32,
    pub attention_out: f32,
    pub key: f32,
    pub ssm_in: f32,
    pub ssm_out: f32,
    pub ssm_channels: [f32; 5],
    pub mlp: [f32; 2],
    pub rms_norm: bool,
    pub norm_before_gate: bool,
    pub out_bias: bool,
}

/// The muP scaling an mlx-lm conversion leaves out of its weights (#3806).
/// mlx-lm `falcon_h1.py` `sanitize()` folds `attention_in_multiplier` into
/// `q_proj` and `k_proj` but not `v_proj`, and scales `*.weight` tensors
/// only, so every bias keeps its raw value while the reference scales it by
/// the output-side factor of its module (the input-side `attention_in` and
/// `ssm_in` never reach a bias: `(W (s x) + b) t = s t W x + t b`). The
/// emitter closes both gaps at runtime, so the weights (packed or not) are
/// used as stored. `key_multiplier` is applied to the `k_proj` output,
/// bias included, on both layouts, so `k_proj` owes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlxFoldGaps {
    /// `attention_in_multiplier`, owed by the `v_proj` weight only:
    /// `v = value_in * (W_v x) + b_v`.
    pub value_in: f32,
    /// `attention_out_multiplier`, owed by the `o_proj` bias.
    pub attention_out_bias: f32,
    /// `ssm_out_multiplier`, owed by the `mamba.out_proj` bias.
    pub ssm_out_bias: f32,
    /// `mlp_multipliers`, owed by the `gate_proj` and `down_proj` biases.
    pub mlp_bias: [f32; 2],
    /// `ssm_multipliers` (the `mup_vector` segments `z, x, B, C, dt`), owed
    /// by the `mamba.in_proj` bias.
    pub ssm_channels_bias: [f32; 5],
}

impl MlxFoldGaps {
    /// Nothing owed: a raw checkpoint, or a conversion whose config has every
    /// gap factor at 1.0 (every released Falcon-H1 config).
    pub const NONE: Self = Self {
        value_in: 1.0,
        attention_out_bias: 1.0,
        ssm_out_bias: 1.0,
        mlp_bias: [1.0; 2],
        ssm_channels_bias: [1.0; 5],
    };
}

pub(super) fn from_json(v: &Value, quantization: Option<QuantConfig>) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|x| !x.is_null());
    let uint = |key: &str, default: Option<usize>| -> Result<usize, String> {
        get(key).map_or_else(
            || default.ok_or_else(|| format!("falcon_h1 missing `{key}`")),
            |x| {
                x.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("falcon_h1 `{key}` must be a positive integer"))
            },
        )
    };
    let boolean = |key: &str, default: bool| -> Result<bool, String> {
        get(key).map_or(Ok(default), |x| {
            x.as_bool()
                .ok_or_else(|| format!("falcon_h1 `{key}` must be boolean"))
        })
    };
    let float = |key: &str, default: f32| -> Result<f32, String> {
        let f = get(key).map_or(Ok(default), |x| json_f32(x, key))?;
        if !f.is_finite() {
            return Err(format!("falcon_h1 `{key}` must be finite"));
        }
        Ok(f)
    };
    let factors = |key: &str, count: usize| -> Result<Vec<f32>, String> {
        match get(key) {
            None => Ok(vec![1.0; count]),
            Some(Value::Array(xs)) if xs.len() == count => xs
                .iter()
                .map(|x| {
                    let f = json_f32(x, key)?;
                    if f.is_finite() {
                        Ok(f)
                    } else {
                        Err(format!("falcon_h1 `{key}` must be finite"))
                    }
                })
                .collect(),
            _ => Err(format!("falcon_h1 `{key}` must have {count} multipliers")),
        }
    };
    let hidden = uint("hidden_size", None)?;
    let n_layers = check_layer_count(uint("num_hidden_layers", None)?)?;
    let n_q = uint("num_attention_heads", None)?;
    let n_kv = uint("num_key_value_heads", Some(n_q))?;
    check_attention_heads("falcon_h1", n_q, n_kv)?;
    let head_dim = uint("head_dim", Some(hidden / n_q))?;
    check_attention_dims("falcon_h1", n_q, n_kv, head_dim)?;
    if !head_dim.is_multiple_of(2) {
        return Err(format!("falcon_h1 head_dim {head_dim} must be even"));
    }
    let d_inner = match get("mamba_d_ssm") {
        Some(_) => uint("mamba_d_ssm", None)?,
        None => hidden
            .checked_mul(uint("mamba_expand", Some(2))?)
            .ok_or("falcon_h1 SSM width overflow")?,
    };
    let n_heads = uint("mamba_n_heads", Some(128))?;
    if n_heads == 0 {
        return Err("falcon_h1 `mamba_n_heads` must be positive".into());
    }
    let ssm_head_dim = match get("mamba_d_head") {
        Some(Value::String(text)) if text == "auto" => d_inner / n_heads,
        Some(_) => uint("mamba_d_head", None)?,
        None => uint("mamba_head_dim", Some(d_inner / n_heads))?,
    };
    if n_heads.checked_mul(ssm_head_dim) != Some(d_inner) || ssm_head_dim == 0 {
        return Err("falcon_h1 mamba_n_heads * mamba_d_head must equal mamba_d_ssm".into());
    }
    let n_groups = uint("mamba_n_groups", Some(1))?;
    if n_groups == 0 {
        return Err("falcon_h1 `mamba_n_groups` must be positive".into());
    }
    let state_size = uint("mamba_d_state", Some(256))?;
    let conv_dim = n_groups
        .checked_mul(state_size)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(d_inner))
        .ok_or("falcon_h1 conv_dim overflow")?;
    let eps = float("rms_norm_eps", 1e-5)?;
    let channels: [f32; 5] = factors("ssm_multipliers", 5)?
        .try_into()
        .map_err(|_| "ssm_multipliers length")?;
    let mlp: [f32; 2] = factors("mlp_multipliers", 2)?
        .try_into()
        .map_err(|_| "mlp_multipliers length")?;
    let time_step_limit = match get("time_step_limit") {
        None => (0.0, f32::INFINITY),
        Some(Value::Array(pair)) if pair.len() == 2 => (
            json_f32(&pair[0], "time_step_limit[0]")?,
            json_f32(&pair[1], "time_step_limit[1]")?,
        ),
        _ => return Err("falcon_h1 time_step_limit must be a pair".into()),
    };
    let ssm = SsmConfig {
        kind: SsmKind::Mamba2,
        n_heads,
        head_dim: ssm_head_dim,
        state_size,
        n_groups,
        conv_kernel: uint("mamba_d_conv", Some(4))?,
        conv_dim,
        use_conv_bias: boolean("mamba_conv_bias", true)?,
        use_bias: boolean("mamba_proj_bias", false)?,
        time_step_limit,
        norm_eps: eps,
        norm_group_size: d_inner / n_groups,
        chunk_size: uint("mamba_chunk_size", Some(256))?,
    };
    ssm.validate()?;
    if get("hidden_act").is_some_and(|x| x.as_str() != Some("silu")) {
        return Err("falcon_h1 hidden_act must be silu".into());
    }
    // These optional modes change the reference topology and need their own contract.
    if get("attn_layer_indices").is_some()
        || get("sliding_window").is_some()
        || get("rope_scaling").is_some()
        || get("mup_vector").is_some()
    {
        return Err("falcon_h1 sparse attention, sliding_window, rope_scaling and explicit mup_vector are unsupported; use ssm_multipliers".into());
    }
    let inter = match get("intermediate_size") {
        Some(_) => uint("intermediate_size", None)?,
        None => hidden
            .checked_mul(uint("mlp_expansion_factor", Some(4))?)
            .ok_or("falcon_h1 MLP width overflow")?,
    };
    // HF folds a legacy `rope_scaling` block into `rope_parameters`, so both
    // must be the identity; anything else would be silently served unscaled.
    let rope_params = get("rope_parameters");
    for (key, params) in [
        ("rope_parameters", rope_params),
        ("rope_scaling", get("rope_scaling")),
    ] {
        if params.is_some_and(|params| {
            params
                .get("rope_type")
                .or_else(|| params.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("default")
                != "default"
        }) {
            return Err(format!("falcon_h1 only default {key} are supported"));
        }
    }
    let rope_theta = rope_params
        .and_then(|p| p.get("rope_theta"))
        .or_else(|| get("rope_theta"))
        .map_or(Ok(10000.0), |x| {
            x.as_f64().ok_or("falcon_h1 rope_theta must be numeric")
        })?;
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err("falcon_h1 rope_theta must be positive".into());
    }
    Ok(Config {
        hidden,
        inter,
        n_layers,
        n_q,
        n_kv,
        head_dim,
        eps,
        rope_theta,
        // The Llama-3.2 base below carries Llama3 scaling; Falcon-H1 is plain.
        rope: RopeScaling::Plain,
        vocab: uint("vocab_size", None)?,
        tie_word_embeddings: boolean("tie_word_embeddings", false)?,
        qkv_bias: boolean("attention_bias", false)?,
        attn_o_bias: boolean("attention_bias", false)?,
        mlp_bias: boolean("mlp_bias", false)?,
        embedding_multiplier: Some(float("embedding_multiplier", 1.0)?),
        logit_mul: Some(float("lm_head_multiplier", 1.0)?),
        weight_scheme: WeightScheme::FalconH1,
        layer_mixers: vec![MixerKind::ParallelMamba2Attention; n_layers],
        ssm: Some(ssm),
        quantization,
        falcon_h1: Some(FalconH1Config {
            layout: FalconH1Layout::RawHf,
            mlx_gaps: MlxFoldGaps::NONE,
            attention_in: float("attention_in_multiplier", 1.0)?,
            attention_out: float("attention_out_multiplier", 1.0)?,
            key: float("key_multiplier", 1.0)?,
            ssm_in: float("ssm_in_multiplier", 1.0)?,
            ssm_out: float("ssm_out_multiplier", 1.0)?,
            ssm_channels: channels,
            mlp,
            rms_norm: boolean("mamba_rms_norm", false)?,
            norm_before_gate: boolean("mamba_norm_before_gate", true)?,
            out_bias: boolean("projectors_bias", false)?,
        }),
        ..Config::llama_3_2_1b()
    })
}

/// Whether every factor the raw layout leaves unfolded (all but `key`) is
/// 1.0, so a raw and an mlx-lm checkpoint of this config carry the same
/// weights: the `fold_is_identity` input of
/// [`mlxcel_model_spec::falcon_h1_layout::falcon_h1_layout`].
pub(super) fn raw_fold_is_identity(c: &Config, f: &FalconH1Config) -> bool {
    [
        c.embedding_multiplier.unwrap_or(1.0),
        c.logit_mul.unwrap_or(1.0),
        f.attention_in,
        f.attention_out,
        f.ssm_in,
        f.ssm_out,
    ]
    .into_iter()
    .chain(f.mlp)
    .chain(f.ssm_channels)
    .all(|factor| factor == 1.0)
}

/// Adopt the muP contract of the checkpoint `layout` (#3806), the one the MLX
/// loader uses (`src/models/falcon_h1.rs`):
///
/// - [`FalconH1Layout::RawHf`]: nothing changes; every factor stays a runtime
///   factor, as in `transformers` `modeling_falcon_h1.py`.
/// - [`FalconH1Layout::Mlx`]: mlx-lm's `sanitize()` folded every multiplier
///   except `key_multiplier` into the weights (it routes that one to a
///   `key_proj.weight` no checkpoint has, ml-explore/mlx-lm#2144), so the
///   folded factors become 1.0 and `key` stays a runtime factor, applied
///   exactly once. `embed_tokens` carries `embedding_multiplier`, so a tied
///   head scales its logits by `lm_head_multiplier / embedding_multiplier`
///   (the reference's `E h * lm_head_multiplier`); an untied `lm_head`
///   already carries `lm_head_multiplier`. What the fold left out (`v_proj`'s
///   `attention_in_multiplier` and every bias's output-side factor) is
///   recorded in [`FalconH1Config::mlx_gaps`] and applied at runtime, so a
///   conversion of a config with non-unit factors and biases reads as the
///   reference does. No released config has either gap.
///
/// A tied head on an mlx-lm conversion is refused when f32 cannot hold that
/// logit ratio ([`mlxcel_model_spec::falcon_h1_layout::tied_head_logit_ratio`]: not
/// finite, or underflowing to zero while `lm_head_multiplier` is non-zero; a
/// subnormal ratio is kept), naming both fields. The raw and untied readings
/// never divide.
///
/// Adopting a layout the config already follows does nothing, so a second
/// call cannot overwrite the recorded gaps with the factors the first one
/// already set to 1.0.
pub(super) fn adopt_checkpoint_layout(
    c: &mut Config,
    layout: FalconH1Layout,
) -> Result<(), String> {
    let Some(f) = c.falcon_h1.as_mut() else {
        return Ok(());
    };
    if f.layout == layout {
        return Ok(());
    }
    if f.layout == FalconH1Layout::Mlx {
        return Err("falcon_h1 config already follows the MLX checkpoint layout".into());
    }
    // Only raw Hugging Face to MLX is left.
    //
    // Written as the factors a config without these keys parses to, so the
    // graph is the one of the same config with the folded factors at 1.0
    // (plus the gaps below, which emit nothing at 1.0).
    let embedding = c.embedding_multiplier.unwrap_or(1.0);
    let lm_head = c.logit_mul.unwrap_or(1.0);
    c.logit_mul = Some(if c.tie_word_embeddings {
        mlxcel_model_spec::falcon_h1_layout::tied_head_logit_ratio(lm_head, embedding).ok_or_else(
            || {
                format!(
                    "falcon_h1 `lm_head_multiplier` / `embedding_multiplier` ({lm_head} / \
                     {embedding}) must be a finite f32 that does not underflow to zero for the \
                     tied head of an mlx-lm conversion, whose embed_tokens already carries \
                     embedding_multiplier"
                )
            },
        )?
    } else {
        1.0
    });
    f.layout = layout;
    f.mlx_gaps = MlxFoldGaps {
        value_in: f.attention_in,
        attention_out_bias: f.attention_out,
        ssm_out_bias: f.ssm_out,
        mlp_bias: f.mlp,
        ssm_channels_bias: f.ssm_channels,
    };
    c.embedding_multiplier = Some(1.0);
    f.attention_in = 1.0;
    f.attention_out = 1.0;
    f.ssm_in = 1.0;
    f.ssm_out = 1.0;
    f.ssm_channels = [1.0; 5];
    f.mlp = [1.0; 2];
    Ok(())
}

/// The bias a projection of an mlx-lm conversion adds in place of its stored
/// `bias`, whose weight carries the output-side muP `factor` but whose bias
/// does not ([`MlxFoldGaps`]): `factor * bias`, so the projection computes the
/// reference `W' x + factor * b`, scaling the bias before the one add (a
/// correction added after `W' x + b` can cancel in f32: `b = 2^26`,
/// `factor = 2^-26` gives 0, not 1). The stored bias itself (no op emitted)
/// at factor 1.0, so raw graphs and those of every released conversion are
/// unchanged.
pub(super) fn owed_bias(b: &mut Builder, bias: Option<&Val>, factor: f32) -> Option<Val> {
    bias.map(|bias| {
        let bias = to_f32(b, bias);
        scale(b, &bias, factor)
    })
}

/// `value_in * (W_v x) + b_v` from the head-shaped, bias-free `v = W_v x`
/// (`[.., n_kv, head_dim]`) of an mlx-lm conversion, whose `v_proj` lacks
/// `attention_in_multiplier` ([`MlxFoldGaps::value_in`]); the caller projects
/// `v` without `b_v` whenever `value_in` is not 1.0, so `b_v` is added once,
/// after the scaling (as in the reference `v_proj(attention_in * x)`; adding
/// `(1 - value_in) * b_v` to `value_in * (W_v x + b_v)` instead can cancel in
/// f32). At 1.0 `v` already carries `b_v` and nothing is emitted.
pub(super) fn apply_owed_value_in(
    b: &mut Builder,
    v: Val,
    bias: Option<&Val>,
    value_in: f32,
) -> Val {
    if value_in == 1.0 {
        return v;
    }
    let scaled = scale(b, &v, value_in);
    let Some(bias) = bias else {
        return scaled;
    };
    let rank = v.ty.shape.len();
    let heads = v.ty.shape[rank - 2..].to_vec();
    let bias = to_f32(b, bias);
    let bias = b.reshape(&bias, heads);
    let bias = b.broadcast(&bias, &[rank - 2, rank - 1], v.ty.shape.clone());
    b.add(&scaled, &bias)
}
