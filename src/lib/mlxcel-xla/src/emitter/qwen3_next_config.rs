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

//! Qwen3-Next and Qwen3.5 text `config.json` parsing (epic #564, issue #3353).
//!
//! Both families interleave GatedDeltaNet layers (`linear_attention`) with gated
//! full-attention layers (`full_attention`). They differ in the checkpoint
//! layout, not the math: Qwen3-Next fuses the delta input projections into
//! `in_proj_qkvz` / `in_proj_ba`, while Qwen3.5 ships separate `in_proj_qkv` /
//! `in_proj_z` / `in_proj_b` / `in_proj_a` tensors. Qwen3.5 also nests its text
//! model under a VLM wrapper (`model.language_model.*`), which selects
//! [`WeightScheme::Qwen35`](super::config::WeightScheme::Qwen35).
//!
//! The layer schedule follows HF: `layer_types[i]` names the mixer directly, or
//! `full_attention_interval` derives it (layer `i` is attention iff
//! `(i + 1) % interval == 0`). MoE layers follow `mlp_only_layers` /
//! `decoder_sparse_step` (`(i + 1) % step == 0`), and both families normalize
//! everything with the `(1 + w)` RMSNorm, including the per-head q/k norms.

use serde_json::Value;

use super::config::{
    Config, ExpertAct, MixerKind, MoeConfig, MoeScoring, NormStyle, QkNorm, QuantConfig,
    RopeScaling, SharedExpertConfig, WeightScheme, check_layer_count,
};
use super::delta::{DELTA_DEFAULT_CHUNK, DeltaConfig, DeltaGate};

/// Which checkpoint layout the reader is building for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Flavor {
    /// Qwen3-Next: standard `model.layers.*` names, fused delta projections.
    Qwen3Next,
    /// Qwen3.5 text under a VLM wrapper: `model.language_model.*` names,
    /// separate delta projections.
    Qwen35,
}

/// Build a Qwen3-Next / Qwen3.5 text config from the HF field names.
pub(super) fn from_json(
    v: &Value,
    quantization: Option<QuantConfig>,
    flavor: Flavor,
) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let uint = |key: &str, default: Option<usize>| -> Result<usize, String> {
        match get(key) {
            Some(x) => x
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| format!("qwen3_next `{key}` must be a non-negative integer")),
            None => default.ok_or_else(|| format!("qwen3_next config.json missing `{key}`")),
        }
    };
    let boolean = |key: &str, default: bool| -> Result<bool, String> {
        get(key).map_or(Ok(default), |x| {
            x.as_bool()
                .ok_or_else(|| format!("qwen3_next `{key}` must be a boolean"))
        })
    };
    // `rope_theta` / `partial_rotary_factor` live either at the top level (older
    // conversions) or inside transformers 5's `rope_parameters` block.
    let rope_params = get("rope_parameters").filter(|value| value.is_object());
    let rope_f = |key: &str, default: Option<f64>| -> Result<f64, String> {
        let value = get(key).and_then(Value::as_f64).or_else(|| {
            rope_params
                .and_then(|params| params.get(key))
                .and_then(Value::as_f64)
        });
        match (value, default) {
            (Some(x), _) => Ok(x),
            (None, Some(x)) => Ok(x),
            (None, None) => Err(format!("qwen3_next config.json missing `{key}`")),
        }
    };

    if let Some(act) = get("hidden_act")
        && act.as_str() != Some("silu")
    {
        return Err(format!(
            "qwen3_next hidden_act {act} is not supported (the MLP and mixer are silu-gated)"
        ));
    }
    let hidden = uint("hidden_size", None)?;
    // Qwen3.5-MoE text configs (issue #4196) carry no dense `intermediate_size`:
    // every layer is MoE. It is resolved after the MoE schedule below.
    let dense_inter = match get("intermediate_size") {
        Some(_) => Some(uint("intermediate_size", None)?),
        None => None,
    };
    let n_q = uint("num_attention_heads", None)?;
    let n_kv = uint("num_key_value_heads", Some(n_q))?;
    let head_dim = uint("head_dim", Some(hidden / n_q.max(1)))?;
    let vocab = uint("vocab_size", None)?;
    for (name, value) in [
        ("hidden_size", hidden),
        ("intermediate_size", dense_inter.unwrap_or(1)),
        ("num_attention_heads", n_q),
        ("num_key_value_heads", n_kv),
        ("head_dim", head_dim),
        ("vocab_size", vocab),
    ] {
        if value == 0 {
            return Err(format!("qwen3_next `{name}` must be positive"));
        }
    }
    if !n_q.is_multiple_of(n_kv) {
        return Err("qwen3_next invalid attention dimensions".into());
    }
    let eps = get("rms_norm_eps").map_or(Ok(1e-6), |x| {
        x.as_f64()
            .map(|f| f as f32)
            .ok_or_else(|| "qwen3_next `rms_norm_eps` must be a number".to_string())
    })?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(format!(
            "qwen3_next rms_norm_eps {eps} must be finite and positive"
        ));
    }
    let rope_theta = rope_f("rope_theta", Some(10_000.0))?;
    let partial_rotary = rope_f("partial_rotary_factor", Some(0.25))?;
    if !(0.0 < partial_rotary && partial_rotary <= 1.0) {
        return Err(format!(
            "qwen3_next partial_rotary_factor {partial_rotary} must be in (0, 1]"
        ));
    }
    let rotary_dim = (head_dim as f64 * partial_rotary) as usize;
    if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
        return Err(format!(
            "qwen3_next partial rotary width {rotary_dim} (head_dim {head_dim} x {partial_rotary}) \
             must be a positive even number no larger than head_dim"
        ));
    }

    // The mixer schedule: an explicit `layer_types` list, else the
    // `full_attention_interval` period.
    let n_layers = check_layer_count(uint("num_hidden_layers", None)?)?;
    let full_interval = uint("full_attention_interval", Some(4))?;
    if full_interval == 0 {
        return Err("qwen3_next full_attention_interval must be positive".into());
    }
    let layer_mixers = match get("layer_types") {
        Some(value) => {
            let entries = value
                .as_array()
                .ok_or("qwen3_next `layer_types` must be an array")?;
            check_layer_count(entries.len())?;
            if entries.len() != n_layers {
                return Err(format!(
                    "qwen3_next layer_types has {} entries for {n_layers} layers",
                    entries.len()
                ));
            }
            entries
                .iter()
                .map(|entry| match entry.as_str() {
                    Some("linear_attention") => Ok(MixerKind::GatedDelta),
                    Some("full_attention") => Ok(MixerKind::Attention),
                    other => Err(format!("qwen3_next unknown layer type {other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        }
        None => (0..n_layers)
            .map(|i| {
                if (i + 1).is_multiple_of(full_interval) {
                    MixerKind::Attention
                } else {
                    MixerKind::GatedDelta
                }
            })
            .collect(),
    };
    if !layer_mixers.contains(&MixerKind::GatedDelta) {
        return Err("qwen3_next config declares no linear_attention layer".into());
    }

    // GatedDeltaNet dimensions.
    let n_k_heads = uint("linear_num_key_heads", None)?;
    let n_v_heads = uint("linear_num_value_heads", None)?;
    let head_k_dim = uint("linear_key_head_dim", None)?;
    let head_v_dim = uint("linear_value_head_dim", None)?;
    let conv_kernel = uint("linear_conv_kernel_dim", Some(4))?;
    let delta = DeltaConfig {
        n_k_heads,
        n_v_heads,
        head_k_dim,
        head_v_dim,
        gate: DeltaGate::Scalar,
        chunk: DELTA_DEFAULT_CHUNK,
        conv_kernel,
        use_qk_l2norm: true,
    };
    delta
        .validate()
        .map_err(|e| format!("qwen3_next delta config: {e}"))?;

    // MoE schedule: `num_experts > 0`, the layer not in `mlp_only_layers`, and
    // `(i + 1) % decoder_sparse_step == 0`.
    let n_experts = uint("num_experts", Some(0))?;
    let sparse_step = uint("decoder_sparse_step", Some(1))?;
    if n_experts > 0 && sparse_step == 0 {
        return Err("qwen3_next decoder_sparse_step must be positive".into());
    }
    let mlp_only: Vec<usize> = get("mlp_only_layers")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .map(|entry| {
                    entry
                        .as_u64()
                        .and_then(|x| usize::try_from(x).ok())
                        .ok_or_else(|| {
                            "qwen3_next mlp_only_layers entries must be integers".to_string()
                        })
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    let moe_layer_mask: Vec<bool> = (0..n_layers)
        .map(|i| n_experts > 0 && !mlp_only.contains(&i) && (i + 1).is_multiple_of(sparse_step))
        .collect();
    let moe = if moe_layer_mask.iter().any(|&is_moe| is_moe) {
        let top_k = uint("num_experts_per_tok", None)?;
        let expert_inter = uint("moe_intermediate_size", None)?;
        if top_k == 0 || top_k > n_experts || expert_inter == 0 {
            return Err(format!(
                "qwen3_next MoE requires num_experts_per_tok <= num_experts and a positive \
                 moe_intermediate_size; got experts={n_experts}, top_k={top_k}, \
                 moe_intermediate_size={expert_inter}"
            ));
        }
        let shared_inter = uint("shared_expert_intermediate_size", Some(0))?;
        let shared = (shared_inter > 0).then_some(SharedExpertConfig {
            intermediate: shared_inter,
            // Qwen3-Next gates the shared expert by `sigmoid(x @ Wg^T)`.
            gated: true,
        });
        Some(MoeConfig {
            n_experts,
            top_k,
            intermediate: expert_inter,
            // Qwen3.5-MoE configs omit the field and renormalize the top-k
            // weights (MLX `qwen3_5.rs` defaults it to true); Qwen3-Next
            // defaults to false, as MLX `qwen3_next.rs` does.
            norm_topk_prob: boolean("norm_topk_prob", flavor == Flavor::Qwen35)?,
            routed_scaling_factor: 1.0,
            scoring: MoeScoring::Softmax,
            expert_act: ExpertAct::SwiGlu,
            shared,
            first_k_dense: 0,
            layer_mask: Some(moe_layer_mask.clone()),
            weight_prefix: "mlp",
            names: crate::emitter::moe_families::MoeTensorNames::SWITCH_MLP,
            expert_bias: false,
            parallel_dense: false,
        })
    } else {
        None
    };

    let inter = match (dense_inter, &moe) {
        (Some(inter), _) => inter,
        // No layer takes the dense MLP, so its width is never read.
        (None, Some(moe)) if moe_layer_mask.iter().all(|&is_moe| is_moe) => moe.intermediate,
        (None, _) => return Err("qwen3_next config.json missing `intermediate_size`".into()),
    };

    let attention_bias = boolean("attention_bias", false)?;
    let weight_scheme = match flavor {
        Flavor::Qwen3Next => WeightScheme::Llama,
        Flavor::Qwen35 => WeightScheme::Qwen35,
    };
    Ok(Config {
        hidden,
        inter,
        n_layers,
        n_q,
        n_kv,
        head_dim,
        eps,
        rope_theta,
        vocab,
        rope: RopeScaling::Plain,
        qkv_bias: attention_bias,
        attn_o_bias: attention_bias,
        tie_word_embeddings: boolean("tie_word_embeddings", false)?,
        quantization,
        norm_style: NormStyle::Plain,
        // Both families carry the `(1 + w)` RMSNorm everywhere, and a per-head
        // `(1 + w)` q/k norm on the attention layers.
        norm_one_plus: true,
        qk_norm: Some(QkNorm {
            per_head: true,
            one_plus: true,
            weightless: false,
            rope_layers_only: false,
        }),
        // The attention `q_proj` emits a per-head output gate (`attn_output_gate`,
        // true in every released Qwen3-Next / Qwen3.5 text config).
        q_gate: boolean("attn_output_gate", true)?,
        rotary_dim: Some(rotary_dim),
        weight_scheme,
        moe,
        delta: Some(delta),
        delta_fused_proj: flavor == Flavor::Qwen3Next,
        layer_mixers,
        ..Config::llama_3_2_1b()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN3_NEXT: &str = r#"{"model_type":"qwen3_next","hidden_size":16,
        "num_hidden_layers":4,"intermediate_size":24,"num_attention_heads":4,
        "num_key_value_heads":2,"head_dim":8,"vocab_size":32,"rms_norm_eps":1e-5,
        "tie_word_embeddings":true,
        "rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.5},
        "layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        "linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":8,
        "linear_value_head_dim":8,"linear_conv_kernel_dim":4,"num_experts":4,
        "num_experts_per_tok":2,"decoder_sparse_step":2,"moe_intermediate_size":12,
        "shared_expert_intermediate_size":20,"norm_topk_prob":true}"#;

    #[test]
    fn qwen3_next_parses_the_hybrid_schedule_and_delta_dims() {
        let c = Config::from_json_str(QWEN3_NEXT).expect("qwen3_next parses");
        assert_eq!(
            c.layer_mixers,
            [
                MixerKind::GatedDelta,
                MixerKind::GatedDelta,
                MixerKind::GatedDelta,
                MixerKind::Attention
            ]
        );
        let delta = c.delta.as_ref().expect("delta config");
        assert_eq!((delta.n_k_heads, delta.n_v_heads), (2, 4));
        assert_eq!((delta.head_k_dim, delta.head_v_dim), (8, 8));
        assert_eq!((delta.conv_kernel, delta.chunk), (4, DELTA_DEFAULT_CHUNK));
        assert!(delta.use_qk_l2norm && delta.gate == DeltaGate::Scalar);
        assert!(c.delta_fused_proj, "Qwen3-Next fuses in_proj_qkvz/ba");
        assert!(c.q_gate && c.norm_one_plus);
        assert_eq!(
            c.qk_norm,
            Some(QkNorm {
                per_head: true,
                one_plus: true,
                weightless: false,
                rope_layers_only: false,
            })
        );
        assert_eq!(c.rotary_dim, Some(4));
        assert_eq!(c.weight_scheme, WeightScheme::Llama);
        // MoE on the odd layers, dense MLP on the even ones.
        assert!(c.is_moe_layer(1) && c.is_moe_layer(3));
        assert!(!c.is_moe_layer(0) && !c.is_moe_layer(2));
        let moe = c.moe.as_ref().expect("moe config");
        assert_eq!((moe.n_experts, moe.top_k), (4, 2));
        assert_eq!(moe.scoring, MoeScoring::Softmax);
        assert_eq!(
            moe.shared,
            Some(SharedExpertConfig {
                intermediate: 20,
                gated: true
            })
        );
        // Every layer has an FFN; the three delta layers carry state.
        assert!((0..4).all(|li| c.layer_has_ffn(li)));
        assert_eq!(c.recurrent_layer_count(), 3);
        let state = c.state_tensors();
        assert_eq!(state[0].name, "delta_s");
        assert_eq!(state[0].dims, vec![3, 4, 8, 8]);
        assert_eq!(state[1].name, "delta_conv");
        assert_eq!(state[1].dims, vec![3, 3, 64]);
    }

    #[test]
    fn qwen3_next_honours_an_explicit_attn_output_gate_flag() {
        let ungated = QWEN3_NEXT.replacen(
            r#""shared_expert_intermediate_size":20,"#,
            r#""shared_expert_intermediate_size":20,"attn_output_gate":false,"#,
            1,
        );
        let c = Config::from_json_str(&ungated).expect("qwen3_next parses");
        assert!(!c.q_gate, "an explicit false must drop the per-head q gate");
    }

    #[test]
    fn qwen3_5_nested_text_config_uses_the_language_model_scheme() {
        let text = QWEN3_NEXT
            .replacen(
                r#""model_type":"qwen3_next""#,
                r#""model_type":"qwen3_5_text""#,
                1,
            )
            .replacen(r#""num_experts":4"#, r#""num_experts":0"#, 1)
            .replacen(r#""num_experts_per_tok":2,"#, "", 1)
            .replacen(r#""shared_expert_intermediate_size":20,"#, "", 1);
        let wrapper = format!(r#"{{"model_type":"qwen3_5","text_config":{text}}}"#);
        let c = Config::from_json_str(&wrapper).expect("qwen3_5 wrapper parses");
        assert_eq!(c.weight_scheme, WeightScheme::Qwen35);
        assert!(!c.delta_fused_proj, "Qwen3.5 ships separate projections");
        assert!(c.moe.is_none());
        assert_eq!(c.recurrent_layer_count(), 3);
    }

    /// An mlx-vlm conversion stores the conv as `[C, K, 1]` and has already
    /// added one to every RMSNorm weight, so its norms are plain `w`; the raw
    /// Hugging Face export (`[C, 1, K]`) keeps `(1 + w)` (#4191).
    #[test]
    fn delta_norm_convention_follows_the_checkpoint_conv_layout() {
        for (conv, one_plus) in [(vec![64, 1, 4], true), (vec![64, 4, 1], false)] {
            let dir = tempfile::tempdir().expect("tempdir");
            let shapes: Vec<(String, Vec<usize>)> = (0..3)
                .map(|li| {
                    (
                        format!("model.layers.{li}.linear_attn.conv1d.weight"),
                        conv.clone(),
                    )
                })
                .collect();
            crate::emitter::recurrent_tests::write_safetensors(
                &dir.path().join("model.safetensors"),
                &shapes,
            );
            let mut c = Config::from_json_str(QWEN3_NEXT).expect("qwen3_next parses");
            crate::emitter::recurrent_checkpoint::adopt_delta_norm_layout(&mut c, dir.path())
                .expect("adopt");
            assert_eq!(c.norm_one_plus, one_plus, "conv {conv:?}");
            assert_eq!(
                c.qk_norm.map(|q| q.one_plus),
                Some(one_plus),
                "conv {conv:?}"
            );
        }
    }
}
