// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Kimi-Linear (`model_type = "kimi_linear"`) config reader and checkpoint
//! cross-check (epic #564, issue #3354).
//!
//! Kimi-Linear interleaves two token mixers: KDA (Kimi Delta Attention, the
//! per-channel gated delta rule) on the layers listed in
//! `linear_attn_config.kda_layers` (1-based, as HF and MLX read it), and MLA on
//! every other layer. Both feed a dense or SwiGLU MoE FFN selected per layer,
//! and the MoE router is the sigmoid grouped router (issue #3345).
//!
//! The checkpoint this reader validates is the MLX-converted layout (the same
//! one `src/models/kimi_linear.rs` reads after sanitizing): the KDA `q_conv` /
//! `k_conv` / `v_conv` short convs are separate tensors, `A_log` is flattened to
//! `[Hv]`, `dt_bias` to `[Hv*Dk]`, the MLA layer ships a per-head
//! `embed_q` / `unembed_out` pair, and the MoE experts are stacked in
//! `mlp.switch_mlp.*`. Loading a raw per-expert HF checkpoint on this path is
//! refused by the loader's missing-tensor error.

use std::collections::HashMap;

use super::config::{
    Config, ExpertAct, MixerKind, MlaConfig, MoeConfig, MoeScoring, NormStyle, QuantConfig,
    RopeScaling, SharedExpertConfig, WeightScheme, check_layer_count,
};
use super::delta::{DELTA_DEFAULT_CHUNK, DeltaConfig, DeltaGate};
use super::recurrent_config::json_f32;
use serde_json::Value;

/// Read the KDA + MLA + sigmoid-MoE configuration of an HF `kimi_linear`
/// `config.json`.
pub(super) fn from_json(v: &Value, quantization: Option<QuantConfig>) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let usize_key = |key: &str| -> Result<usize, String> {
        get(key)
            .and_then(Value::as_u64)
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| format!("kimi_linear config.json missing integer `{key}`"))
    };
    let usize_or = |key: &str, default: usize| -> Result<usize, String> {
        match get(key) {
            None => Ok(default),
            Some(_) => usize_key(key),
        }
    };
    let bool_or = |key: &str, default: bool| -> Result<bool, String> {
        match get(key) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("kimi_linear config.json `{key}` must be a boolean")),
        }
    };
    let f32_or = |key: &str, default: f32| -> Result<f32, String> {
        match get(key) {
            None => Ok(default),
            Some(value) => json_f32(value, key),
        }
    };

    let hidden = usize_key("hidden_size")?;
    let n_layers = check_layer_count(usize_key("num_hidden_layers")?)?;
    let vocab = usize_key("vocab_size")?;
    let n_q = usize_key("num_attention_heads")?;
    let n_kv = usize_or("num_key_value_heads", n_q)?;
    let intermediate = usize_key("intermediate_size")?;
    let nominal_head_dim = usize_or("head_dim", 0)?;
    let rope_theta = match get("rope_theta") {
        None => 10000.0,
        Some(value) => value
            .as_f64()
            .ok_or_else(|| "kimi_linear config.json `rope_theta` must be a number".to_string())?,
    };
    let eps = f32_or("rms_norm_eps", 1e-6)?;

    // `linear_attn_config`: the KDA head geometry and the 1-based linear layers.
    let la =
        get("linear_attn_config").ok_or("kimi_linear config.json missing `linear_attn_config`")?;
    let la_usize = |key: &str| -> Result<usize, String> {
        la.get(key)
            .and_then(Value::as_u64)
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| format!("kimi_linear linear_attn_config missing integer `{key}`"))
    };
    let linear_num_heads = la_usize("num_heads")?;
    let linear_head_dim = la_usize("head_dim")?;
    let conv_kernel = match la.get("short_conv_kernel_size") {
        None | Some(Value::Null) => 4,
        Some(value) => value
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or("kimi_linear short_conv_kernel_size must be an integer")?,
    };
    let kda_layers: Vec<usize> = la
        .get("kda_layers")
        .and_then(Value::as_array)
        .ok_or("kimi_linear linear_attn_config missing `kda_layers`")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .ok_or_else(|| "kimi_linear kda_layers must hold positive integers".to_string())
        })
        .collect::<Result<_, _>>()?;

    let delta = DeltaConfig {
        n_k_heads: linear_num_heads,
        n_v_heads: linear_num_heads,
        head_k_dim: linear_head_dim,
        head_v_dim: linear_head_dim,
        gate: DeltaGate::PerChannel,
        chunk: DELTA_DEFAULT_CHUNK,
        conv_kernel,
        use_qk_l2norm: true,
    };
    delta.validate()?;

    // Per-layer mixer schedule. `kda_layers` is 1-based; every other layer is
    // MLA attention.
    let mut layer_mixers = vec![MixerKind::Attention; n_layers];
    let mut seen = vec![false; n_layers];
    for &one_based in &kda_layers {
        if one_based == 0 || one_based > n_layers {
            return Err(format!(
                "kimi_linear kda_layers entry {one_based} is outside 1..={n_layers}"
            ));
        }
        let li = one_based - 1;
        if seen[li] {
            return Err(format!("kimi_linear kda_layers repeats layer {one_based}"));
        }
        seen[li] = true;
        layer_mixers[li] = MixerKind::Kda;
    }

    let has_attention = layer_mixers.contains(&MixerKind::Attention);
    let qk_nope = usize_or("qk_nope_head_dim", nominal_head_dim)?;
    let qk_rope = usize_or("qk_rope_head_dim", 0)?;
    let v_head = usize_or("v_head_dim", nominal_head_dim)?;
    let kv_lora_rank = usize_key("kv_lora_rank")?;
    if bool_or("mla_use_nope", false)? {
        return Err("kimi_linear mla_use_nope = true is not supported".to_string());
    }
    // Kimi-Linear projects q directly and ships the split `embed_q` /
    // `unembed_out` expansion (its own `kimi::take_layer_weights` declares it).
    let mla = has_attention.then_some(MlaConfig {
        q_lora_rank: None,
        kv_layout: mlxcel_model_spec::mla::KvLayout::Split,
        fixed_latent_eps: false,
        absorb_decode: false,
        kv_lora_rank,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim: v_head,
    });
    if let Some(m) = mla {
        if m.kv_lora_rank == 0
            || m.qk_nope_head_dim == 0
            || m.qk_rope_head_dim == 0
            || m.v_head_dim == 0
        {
            return Err("kimi_linear MLA dimensions must all be positive".to_string());
        }
        if !m.qk_rope_head_dim.is_multiple_of(2) {
            return Err("kimi_linear qk_rope_head_dim must be even for RoPE".to_string());
        }
    }

    // MoE FFN (sigmoid grouped router, issue #3345).
    let n_experts = usize_or("num_experts", 0)?;
    let moe_intermediate = usize_or("moe_intermediate_size", 0)?;
    let top_k = usize_or("num_experts_per_token", 1)?;
    let num_shared = usize_or("num_shared_experts", 0)?;
    let moe = if n_experts > 0 {
        let act = get("moe_router_activation_func")
            .and_then(Value::as_str)
            .unwrap_or("sigmoid");
        if act != "sigmoid" {
            return Err(format!(
                "kimi_linear MoE router activation {act:?} is not supported (only sigmoid)"
            ));
        }
        if top_k == 0 || top_k > n_experts {
            return Err(format!(
                "kimi_linear num_experts_per_token={top_k} is outside 1..={n_experts}"
            ));
        }
        if moe_intermediate == 0 {
            return Err("kimi_linear moe_intermediate_size must be positive".to_string());
        }
        let first_k_dense = usize_or("first_k_dense_replace", 0)?;
        let freq = usize_or("moe_layer_freq", 1)?.max(1);
        let n_group = usize_or("num_expert_group", 1)?;
        let topk_group = usize_or("topk_group", 1)?;
        if n_group == 0 || topk_group == 0 || topk_group > n_group {
            return Err(format!(
                "kimi_linear num_expert_group={n_group} / topk_group={topk_group} is invalid"
            ));
        }
        if !n_experts.is_multiple_of(n_group) {
            return Err(format!(
                "kimi_linear num_experts={n_experts} is not a multiple of num_expert_group={n_group}"
            ));
        }
        let layer_mask: Vec<bool> = (0..n_layers)
            .map(|li| li >= first_k_dense && li.is_multiple_of(freq))
            .collect();
        let shared = (num_shared > 0).then(|| SharedExpertConfig {
            intermediate: moe_intermediate
                .checked_mul(num_shared)
                .unwrap_or(moe_intermediate),
            gated: false,
        });
        Some(MoeConfig {
            n_experts,
            top_k,
            intermediate: moe_intermediate,
            norm_topk_prob: bool_or("moe_renormalize", true)?,
            routed_scaling_factor: f64::from(f32_or("routed_scaling_factor", 1.0)?),
            scoring: MoeScoring::Sigmoid {
                correction_bias: true,
                n_group,
                topk_group,
                routed_scaling_factor: f32_or("routed_scaling_factor", 1.0)?,
                norm_topk_prob: bool_or("moe_renormalize", true)?,
            },
            expert_act: ExpertAct::SwiGlu,
            shared,
            first_k_dense,
            layer_mask: Some(layer_mask),
            weight_prefix: "mlp",
            names: crate::emitter::moe_families::MoeTensorNames::SWITCH_MLP,
            expert_bias: false,
            parallel_dense: false,
        })
    } else {
        None
    };

    if hidden == 0 || vocab == 0 || n_q == 0 {
        return Err(
            "kimi_linear hidden_size / vocab_size / num_attention_heads must be positive".into(),
        );
    }
    let head_dim = mla.map_or(linear_head_dim, MlaConfig::q_head_dim);
    // Kimi's MLA rotates only the decoupled `qk_rope` slice, like Youtu-VL's
    // DeepSeek-V3 backbone; the RoPE tables are built at that width.
    let rotary_dim = mla.map(|m| m.qk_rope_head_dim);
    Ok(Config {
        hidden,
        inter: intermediate,
        n_layers,
        n_q,
        n_kv,
        head_dim,
        eps,
        rope_theta,
        vocab,
        rope: RopeScaling::Plain,
        qkv_bias: false,
        tie_word_embeddings: bool_or("tie_word_embeddings", false)?,
        quantization,
        norm_style: NormStyle::Plain,
        weight_scheme: WeightScheme::KimiLinear,
        mla,
        moe,
        delta: Some(delta),
        rotary_dim,
        layer_mixers,
        ..Config::llama_3_2_1b()
    })
}

/// Cross-check the config against the MLX-converted checkpoint headers.
pub(super) fn validate_checkpoint(
    c: &Config,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let delta = c
        .delta
        .as_ref()
        .ok_or("a kimi_linear config has no DeltaConfig")?;
    let check = |name: &str, want: &[usize]| -> Result<(), String> {
        match shapes.get(name) {
            Some(got) if got.as_slice() == want => Ok(()),
            Some(got) => Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies {want:?}"
            )),
            None => Err(format!("checkpoint has no tensor {name}")),
        }
    };
    let h = c.hidden;
    let proj = delta.projection_dim();
    let (hv, dk) = (delta.n_v_heads, delta.head_k_dim);
    check("model.embed_tokens.weight", &[c.vocab, h])?;
    check("model.norm.weight", &[h])?;
    if !c.tie_word_embeddings {
        check("lm_head.weight", &[c.vocab, h])?;
    }
    for li in 0..c.n_layers {
        let p = format!("model.layers.{li}.");
        check(&format!("{p}input_layernorm.weight"), &[h])?;
        check(&format!("{p}post_attention_layernorm.weight"), &[h])?;
        let attn = format!("{p}self_attn.");
        if c.layer_mixer(li) == MixerKind::Kda {
            for name in ["q_proj", "k_proj", "v_proj"] {
                check(&format!("{attn}{name}.weight"), &[proj, h])?;
            }
            for name in ["q_conv", "k_conv", "v_conv"] {
                check(
                    &format!("{attn}{name}.conv.weight"),
                    &[proj, delta.conv_kernel, 1],
                )?;
            }
            check(&format!("{attn}f_a_proj.weight"), &[dk, h])?;
            check(&format!("{attn}f_b_proj.weight"), &[proj, dk])?;
            check(&format!("{attn}b_proj.weight"), &[hv, h])?;
            check(&format!("{attn}g_a_proj.weight"), &[dk, h])?;
            check(&format!("{attn}g_b_proj.weight"), &[proj, dk])?;
            check(&format!("{attn}A_log"), &[hv])?;
            check(&format!("{attn}dt_bias"), &[hv * dk])?;
            check(&format!("{attn}o_norm.weight"), &[dk])?;
            check(&format!("{attn}o_proj.weight"), &[h, proj])?;
        } else {
            let m = c
                .mla
                .as_ref()
                .ok_or("a kimi_linear attention layer has no MlaConfig")?;
            let qd = c.n_q * m.q_head_dim();
            check(&format!("{attn}q_proj.weight"), &[qd, h])?;
            check(
                &format!("{attn}kv_a_proj_with_mqa.weight"),
                &[m.cache_dim(), h],
            )?;
            check(&format!("{attn}kv_a_layernorm.weight"), &[m.kv_lora_rank])?;
            check(
                &format!("{attn}embed_q.weight"),
                &[c.n_q, m.kv_lora_rank, m.qk_nope_head_dim],
            )?;
            check(
                &format!("{attn}unembed_out.weight"),
                &[c.n_q, m.v_head_dim, m.kv_lora_rank],
            )?;
            check(&format!("{attn}o_proj.weight"), &[h, c.n_q * m.v_head_dim])?;
        }
        let mp = format!("{p}mlp.");
        if c.is_moe_layer(li) {
            let m = c.moe.as_ref().expect("a MoE layer has a MoeConfig");
            let mi = m.intermediate;
            check(&format!("{mp}gate.weight"), &[m.n_experts, h])?;
            check(&format!("{mp}e_score_correction_bias"), &[m.n_experts])?;
            check(
                &format!("{mp}switch_mlp.gate_proj.weight"),
                &[m.n_experts, mi, h],
            )?;
            check(
                &format!("{mp}switch_mlp.up_proj.weight"),
                &[m.n_experts, mi, h],
            )?;
            check(
                &format!("{mp}switch_mlp.down_proj.weight"),
                &[m.n_experts, h, mi],
            )?;
        } else {
            check(&format!("{mp}gate_proj.weight"), &[c.inter, h])?;
            check(&format!("{mp}up_proj.weight"), &[c.inter, h])?;
            check(&format!("{mp}down_proj.weight"), &[h, c.inter])?;
        }
    }
    Ok(())
}
