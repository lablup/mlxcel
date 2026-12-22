// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0

//! Nemotron-H's independent attention, Mamba2, and feed-forward blocks.

use super::config::{
    Config, DenseMlpActivation, ExpertAct, MixerKind, MoeConfig, MoeScoring, NormStyle,
    QuantConfig, RopeScaling, SSM_DEFAULT_CHUNK_SIZE, SharedExpertConfig, SsmConfig, SsmKind,
    WeightScheme, check_layer_count,
};
use super::recurrent_config::json_f32;
use serde_json::Value;

pub(super) fn from_json(v: &Value, quantization: Option<QuantConfig>) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let uint = |key: &str, default: Option<usize>| -> Result<usize, String> {
        match get(key) {
            Some(x) => x
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("nemotron_h `{key}` must be a non-negative integer")),
            None => default.ok_or_else(|| format!("nemotron_h missing `{key}`")),
        }
    };
    let boolean = |key: &str, default: bool| -> Result<bool, String> {
        get(key).map_or(Ok(default), |x| {
            x.as_bool()
                .ok_or_else(|| format!("nemotron_h `{key}` must be a boolean"))
        })
    };
    // A non-null override wins over both block-name aliases, as on the MLX path.
    // Bound the schedule before allocating its normalized copy.
    for key in [
        "hybrid_override_pattern",
        "layers_block_type",
        "layer_types",
    ] {
        if let Some(value) = get(key) {
            if let Some(text) = value.as_str() {
                check_layer_count(text.len())?;
            }
            if let Some(entries) = value.as_array() {
                check_layer_count(entries.len())?;
            }
        }
    }
    let codes = if let Some(pattern) = get("hybrid_override_pattern") {
        match pattern {
            Value::String(text) => text.chars().map(|c| c.to_string()).collect::<Vec<_>>(),
            Value::Array(entries) => entries
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| "nemotron_h pattern entries must be strings".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("nemotron_h hybrid_override_pattern must be a string or array".into()),
        }
    } else {
        get("layers_block_type")
            .or_else(|| get("layer_types"))
            .and_then(Value::as_array)
            .ok_or("nemotron_h requires hybrid_override_pattern, layers_block_type or layer_types")?
            .iter()
            .map(|x| match x.as_str() {
                Some("attention" | "full_attention") => Ok("*".to_string()),
                Some("conv" | "linear_attention" | "mamba") => Ok("M".to_string()),
                Some("mlp") => Ok("-".to_string()),
                Some("moe") => Ok("E".to_string()),
                _ => Err(format!("nemotron_h unknown block name {x}")),
            })
            .collect::<Result<Vec<_>, _>>()?
    };
    let n_layers = check_layer_count(codes.len())?;
    if n_layers == 0 {
        return Err("nemotron_h requires at least one block".into());
    }
    // Saved transformers configs may omit num_hidden_layers. The schedule is
    // authoritative, matching NemotronHConfig::post_init on the MLX path.
    let moe_layer_mask: Vec<bool> = codes.iter().map(|code| code == "E").collect();
    let layer_mixers = codes
        .iter()
        .map(|code| match code.as_str() {
            "M" => Ok(MixerKind::Mamba2),
            "*" => Ok(MixerKind::Attention),
            "-" => Ok(MixerKind::None),
            "E" => Ok(MixerKind::None),
            _ => Err(format!("nemotron_h unknown block code {code:?}")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let hidden = uint("hidden_size", None)?;
    let inter = uint("intermediate_size", None)?;
    let vocab = uint("vocab_size", None)?;
    let n_q = uint("num_attention_heads", None)?;
    let n_kv = uint("num_key_value_heads", Some(n_q))?;
    for (name, x) in [
        ("hidden_size", hidden),
        ("intermediate_size", inter),
        ("vocab_size", vocab),
        ("num_attention_heads", n_q),
        ("num_key_value_heads", n_kv),
    ] {
        if x == 0 {
            return Err(format!("nemotron_h `{name}` must be positive"));
        }
    }
    let head_dim = uint(
        "attention_head_dim",
        Some(uint("head_dim", Some(hidden / n_q))?),
    )?;
    if head_dim == 0
        || !n_q.is_multiple_of(n_kv)
        || n_q.checked_mul(head_dim).is_none()
        || n_kv.checked_mul(head_dim).is_none()
    {
        return Err("nemotron_h invalid attention dimensions".into());
    }
    let n_heads = uint("mamba_num_heads", None)?;
    let ssm_head_dim = uint("mamba_head_dim", None)?;
    let n_groups = uint("n_groups", Some(1))?;
    let state_size = uint("ssm_state_size", None)?;
    let d_inner = n_heads
        .checked_mul(ssm_head_dim)
        .ok_or("nemotron_h d_inner overflow")?;
    let conv_dim = n_groups
        .checked_mul(state_size)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(d_inner))
        .ok_or("nemotron_h conv_dim overflow")?;
    if n_groups == 0 {
        return Err("nemotron_h n_groups must be positive".into());
    }
    let norm_eps =
        get("layer_norm_epsilon").map_or(Ok(1e-5), |x| json_f32(x, "layer_norm_epsilon"))?;
    let time_step_limit = match get("time_step_limit") {
        None => (0.0, f32::INFINITY),
        Some(Value::Array(pair)) if pair.len() == 2 => (
            json_f32(&pair[0], "time_step_limit[0]")?,
            json_f32(&pair[1], "time_step_limit[1]")?,
        ),
        _ => return Err("nemotron_h time_step_limit must be a pair".into()),
    };
    for (key, expected) in [("mamba_hidden_act", "silu"), ("mlp_hidden_act", "relu2")] {
        if let Some(act) = get(key)
            && act.as_str() != Some(expected)
        {
            return Err(format!("nemotron_h `{key}` must be {expected}"));
        }
    }
    let moe = if moe_layer_mask.iter().any(|&is_moe| is_moe) {
        if get("moe_latent_size").is_some() {
            return Err(
                "nemotron_h MoE `moe_latent_size` is unsupported (latent projections are not emitted)"
                    .to_string(),
            );
        }
        let n_experts = uint("n_routed_experts", None)?;
        let top_k = uint("num_experts_per_tok", None)?;
        let intermediate = uint("moe_intermediate_size", Some(inter))?;
        let n_group = uint("n_group", Some(1))?;
        let topk_group = uint("topk_group", Some(n_group))?;
        if n_experts == 0 || top_k == 0 || top_k > n_experts || intermediate == 0 {
            return Err(format!(
                "nemotron_h MoE requires positive expert dimensions with num_experts_per_tok <= n_routed_experts; got experts={n_experts}, top_k={top_k}, intermediate={intermediate}"
            ));
        }
        if n_group == 0 || !n_experts.is_multiple_of(n_group) {
            return Err(format!(
                "nemotron_h MoE n_routed_experts={n_experts} must be divisible by positive n_group={n_group}"
            ));
        }
        let experts_per_group = n_experts / n_group;
        if experts_per_group < 2 {
            return Err(format!(
                "nemotron_h MoE grouped routing needs at least two experts per group, got {experts_per_group}"
            ));
        }
        if topk_group == 0 || topk_group > n_group {
            return Err(format!(
                "nemotron_h MoE topk_group={topk_group} must be between 1 and n_group={n_group}"
            ));
        }
        let candidate_capacity = topk_group
            .checked_mul(experts_per_group)
            .ok_or("nemotron_h MoE grouped candidate capacity overflow")?;
        if top_k > candidate_capacity {
            return Err(format!(
                "nemotron_h MoE num_experts_per_tok={top_k} exceeds grouped candidate capacity {candidate_capacity} (topk_group={topk_group}, experts_per_group={experts_per_group})"
            ));
        }
        let routed_scaling_factor = get("routed_scaling_factor")
            .map_or(Ok(1.0), |value| json_f32(value, "routed_scaling_factor"))?;
        if !routed_scaling_factor.is_finite() {
            return Err("nemotron_h MoE routed_scaling_factor must be finite".to_string());
        }
        let norm_topk_prob = boolean("norm_topk_prob", false)?;
        let n_shared = uint("n_shared_experts", Some(0))?;
        let shared = if n_shared == 0 {
            None
        } else {
            let intermediate = uint("moe_shared_expert_intermediate_size", None)?;
            if intermediate == 0 {
                return Err(
                    "nemotron_h MoE shared expert intermediate size must be positive".to_string(),
                );
            }
            Some(SharedExpertConfig {
                intermediate,
                gated: false,
            })
        };
        Some(MoeConfig {
            n_experts,
            top_k,
            intermediate,
            norm_topk_prob,
            routed_scaling_factor: f64::from(routed_scaling_factor),
            scoring: MoeScoring::Sigmoid {
                correction_bias: true,
                n_group,
                topk_group,
                routed_scaling_factor,
                norm_topk_prob,
            },
            expert_act: ExpertAct::Relu2,
            shared,
            first_k_dense: 0,
            layer_mask: Some(moe_layer_mask),
            weight_prefix: "mixer",
            names: crate::emitter::moe_families::MoeTensorNames::SWITCH_MLP,
            expert_bias: false,
            parallel_dense: false,
        })
    } else {
        None
    };
    let ssm = SsmConfig {
        kind: SsmKind::Mamba2,
        n_heads,
        head_dim: ssm_head_dim,
        state_size,
        n_groups,
        conv_kernel: uint("conv_kernel", Some(4))?,
        conv_dim,
        use_conv_bias: boolean("use_conv_bias", true)?,
        use_bias: boolean("use_bias", false)?,
        time_step_limit,
        norm_eps,
        norm_group_size: d_inner / n_groups,
        chunk_size: uint(
            "chunk_size",
            Some(uint("mamba_chunk_size", Some(SSM_DEFAULT_CHUNK_SIZE))?),
        )?,
    };
    ssm.validate()?;
    Ok(Config {
        hidden,
        inter,
        vocab,
        n_layers,
        n_q,
        n_kv,
        head_dim,
        eps: norm_eps,
        rope_theta: 10000.0,
        rope: RopeScaling::Plain,
        use_rope_layers: Some(vec![false; n_layers]),
        tie_word_embeddings: boolean("tie_word_embeddings", false)?,
        qkv_bias: boolean("attention_bias", false)?,
        attn_o_bias: boolean("attention_bias", false)?,
        mlp_bias: boolean("mlp_bias", false)?,
        dense_mlp: true,
        dense_mlp_activation: DenseMlpActivation::Relu2,
        norm_style: NormStyle::Plain,
        weight_scheme: WeightScheme::NemotronH,
        moe,
        ssm: Some(ssm),
        layer_mixers,
        quantization,
        ..Config::llama_3_2_1b()
    })
}

/// GraniteMoeHybrid (`granitemoehybrid`, issue #4200) on the Nemotron-H hybrid
/// layer loop: `layer_types` picks a Mamba2 mixer
/// ([`mlxcel_model_spec::hybrid_layers::granite_hybrid_mamba_layers`]) or
/// attention, NoPE when `position_embedding_type` is `nope`, for every layer,
/// and every layer then runs a dense SwiGLU (`num_local_experts` 0) or the
/// GraniteMoE-routed bank plus its fused `shared_mlp`
/// ([`moe_families_hybrid::granite_hybrid_moe`](super::moe_families_hybrid)).
/// Both residual branches are scaled by `residual_multiplier`, the embeddings
/// by `embedding_multiplier` and the logits divided by `logits_scaling`; the
/// attention scale is `attention_multiplier`.
pub(super) fn granite_hybrid_from_json(
    v: &Value,
    quantization: Option<QuantConfig>,
) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let uint = |key: &str, default: Option<usize>| -> Result<usize, String> {
        match get(key) {
            Some(x) => x
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("granitemoehybrid `{key}` must be a non-negative integer")),
            None => default.ok_or_else(|| format!("granitemoehybrid missing `{key}`")),
        }
    };
    let boolean = |key: &str, default: bool| -> Result<bool, String> {
        get(key).map_or(Ok(default), |x| {
            x.as_bool()
                .ok_or_else(|| format!("granitemoehybrid `{key}` must be a boolean"))
        })
    };
    let number = |key: &str| -> Result<f32, String> {
        get(key)
            .ok_or_else(|| format!("granitemoehybrid missing `{key}`"))
            .and_then(|x| json_f32(x, key))
    };
    for (key, expected) in [
        ("normalization_function", "rmsnorm"),
        ("hidden_act", "silu"),
    ] {
        if let Some(value) = get(key)
            && value.as_str() != Some(expected)
        {
            return Err(format!(
                "granitemoehybrid `{key}` must be {expected}, got {value}"
            ));
        }
    }
    if get("rope_scaling").is_some() {
        return Err("granitemoehybrid rope_scaling is not supported (plain RoPE or NoPE)".into());
    }
    let mamba = mlxcel_model_spec::hybrid_layers::granite_hybrid_mamba_layers(v)?;
    let n_layers = check_layer_count(mamba.len())?;
    if n_layers == 0 || uint("num_hidden_layers", Some(n_layers))? != n_layers {
        return Err(format!(
            "granitemoehybrid layer_types has {n_layers} entries, which must be positive and \
             match num_hidden_layers"
        ));
    }
    let hidden = uint("hidden_size", None)?;
    let vocab = uint("vocab_size", None)?;
    let n_q = uint("num_attention_heads", None)?;
    let n_kv = uint("num_key_value_heads", Some(n_q))?;
    for (name, x) in [
        ("hidden_size", hidden),
        ("vocab_size", vocab),
        ("num_attention_heads", n_q),
        ("num_key_value_heads", n_kv),
    ] {
        if x == 0 {
            return Err(format!("granitemoehybrid `{name}` must be positive"));
        }
    }
    if !hidden.is_multiple_of(n_q) || !n_q.is_multiple_of(n_kv) {
        return Err("granitemoehybrid invalid attention dimensions".into());
    }
    let moe = super::moe_families_hybrid::granite_hybrid_moe(v)?;
    // A dense config runs the `shared_mlp` (split into `mlp` by the MLX
    // sanitize) at `shared_intermediate_size`.
    let inter = match uint("shared_intermediate_size", Some(0))? {
        0 => uint("intermediate_size", None)?,
        width => width,
    };
    if inter == 0 {
        return Err("granitemoehybrid feed-forward width must be positive".into());
    }
    let n_heads = uint("mamba_n_heads", Some(128))?;
    let ssm_head_dim = uint("mamba_d_head", Some(64))?;
    let n_groups = uint("mamba_n_groups", Some(1))?;
    let state_size = uint("mamba_d_state", Some(128))?;
    if n_groups == 0 {
        return Err("granitemoehybrid mamba_n_groups must be positive".into());
    }
    let d_inner = n_heads
        .checked_mul(ssm_head_dim)
        .ok_or("granitemoehybrid d_inner overflow")?;
    let conv_dim = n_groups
        .checked_mul(state_size)
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add(d_inner))
        .ok_or("granitemoehybrid conv_dim overflow")?;
    let eps = number("rms_norm_eps")?;
    let time_step_limit = match get("time_step_limit") {
        // The transformers default (no clamp), not the mlx-lm `ssm_update` one.
        None => mlxcel_model_spec::hybrid_layers::GRANITE_HYBRID_HF_TIME_STEP_LIMIT,
        Some(Value::Array(pair)) if pair.len() == 2 => (
            json_f32(&pair[0], "time_step_limit[0]")?,
            json_f32(&pair[1], "time_step_limit[1]")?,
        ),
        _ => return Err("granitemoehybrid time_step_limit must be a pair".into()),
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
        // The gated RMSNorm normalizes all of d_inner at once.
        norm_group_size: d_inner,
        chunk_size: SSM_DEFAULT_CHUNK_SIZE,
    };
    ssm.validate()?;
    let nope = match get("position_embedding_type") {
        None => false,
        Some(kind) => match kind.as_str() {
            Some("nope") => true,
            Some("rope") => false,
            _ => {
                return Err(format!(
                    "granitemoehybrid position_embedding_type {kind} is not rope or nope"
                ));
            }
        },
    };
    let attention_bias = boolean("attention_bias", false)?;
    let layer_mixers = mamba
        .iter()
        .map(|&m| {
            if m {
                MixerKind::Mamba2
            } else {
                MixerKind::Attention
            }
        })
        .collect();
    Ok(Config {
        hidden,
        inter,
        vocab,
        n_layers,
        n_q,
        n_kv,
        head_dim: hidden / n_q,
        eps,
        rope_theta: get("rope_theta").map_or(Ok(10000.0), |x| json_f32(x, "rope_theta"))? as f64,
        rope: RopeScaling::Plain,
        use_rope_layers: nope.then(|| vec![false; n_layers]),
        tie_word_embeddings: boolean("tie_word_embeddings", true)?,
        qkv_bias: attention_bias,
        attn_o_bias: attention_bias,
        mlp_bias: boolean("mlp_bias", false)?,
        attention_multiplier: Some(
            get("attention_multiplier")
                .and_then(Value::as_f64)
                .ok_or("granitemoehybrid `attention_multiplier` must be a number")?,
        ),
        embedding_multiplier: Some(number("embedding_multiplier")?),
        residual_multiplier: Some(number("residual_multiplier")?),
        logit_div: Some(number("logits_scaling")?),
        norm_style: NormStyle::Plain,
        weight_scheme: WeightScheme::GraniteMoeHybrid,
        moe,
        ssm: Some(ssm),
        layer_mixers,
        quantization,
        ..Config::llama_3_2_1b()
    })
}
