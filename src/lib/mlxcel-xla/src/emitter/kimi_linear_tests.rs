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

//! Kimi-Linear config, weight-order, and graph-structure tests (issue #3354).

use std::collections::HashMap;

use super::config::{Config, MixerKind};
use super::kimi_linear_config::validate_checkpoint;
use super::{emit_decode, emit_decode_ragged, emit_prefill};

const TINY: &str = include_str!("../../assets/kimi_linear/config.json");

fn tiny() -> Config {
    Config::from_json_str(TINY).expect("tiny kimi_linear parses")
}

fn with(key: &str, value: serde_json::Value) -> Result<Config, String> {
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    v[key] = value;
    Config::from_json_str(&v.to_string())
}

#[test]
fn kimi_linear_schedule_state_and_moe() {
    let c = tiny();
    use MixerKind::{Attention, Kda};
    assert_eq!(c.layer_mixers, [Kda, Kda, Kda, Attention]);
    assert_eq!(c.attn_layer_count(), 1);
    assert_eq!(c.attn_layer_index(3), Some(0));
    assert_eq!(c.attn_layer_index(0), None);
    assert_eq!(c.state_layer_index(0), Some(0));
    assert_eq!(c.state_layer_index(2), Some(2));
    assert_eq!(c.state_layer_index(3), None);
    assert!(
        (0..4).all(|li| c.layer_has_ffn(li)),
        "every block has an FFN"
    );
    assert!((0..4).all(|li| c.is_moe_layer(li)), "all layers are MoE");
    assert!(c.has_kv_cache() && c.has_recurrent_state() && c.pins_f32_precision());

    let delta = c.delta.as_ref().unwrap();
    assert_eq!(delta.projection_dim(), 64);
    assert_eq!(delta.conv_dim(), 192);
    let state = c.state_tensors();
    assert_eq!(state[0].name, "delta_s");
    assert_eq!(state[0].dims, [3, 4, 16, 16]);
    assert_eq!(state[1].name, "delta_conv");
    assert_eq!(state[1].dims, [3, 3, 192]);

    let mla = c.mla.expect("MLA config");
    assert_eq!(mla.q_lora_rank, None, "Kimi MLA projects q directly");
    assert_eq!(c.head_dim, mla.q_head_dim(), "scale is q_head_dim^-0.5");
    let moe = c.moe.as_ref().unwrap();
    assert_eq!((moe.n_experts, moe.top_k, moe.intermediate), (8, 2, 16));
    assert!(matches!(
        moe.scoring,
        super::config::MoeScoring::Sigmoid {
            correction_bias: true,
            n_group: 1,
            topk_group: 1,
            ..
        }
    ));
}

#[test]
fn kimi_linear_weight_order_matches_the_checkpoint() {
    let c = tiny();
    let names = crate::weight_names::weight_names(&c);
    let kda = |li: usize| {
        let p = |s: &str| format!("model.layers.{li}.{s}");
        let mut v = vec![
            p("input_layernorm.weight"),
            p("post_attention_layernorm.weight"),
        ];
        for s in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.q_conv.conv.weight",
            "self_attn.k_conv.conv.weight",
            "self_attn.v_conv.conv.weight",
            "self_attn.f_a_proj.weight",
            "self_attn.f_b_proj.weight",
            "self_attn.b_proj.weight",
            "self_attn.g_a_proj.weight",
            "self_attn.g_b_proj.weight",
            "self_attn.A_log",
            "self_attn.dt_bias",
            "self_attn.o_norm.weight",
            "self_attn.o_proj.weight",
            "mlp.gate.weight",
            "mlp.e_score_correction_bias",
            "mlp.switch_mlp.gate_proj.weight",
            "mlp.switch_mlp.up_proj.weight",
            "mlp.switch_mlp.down_proj.weight",
        ] {
            v.push(p(s));
        }
        v
    };
    let mut want = vec![
        "model.embed_tokens.weight".to_string(),
        "model.norm.weight".to_string(),
    ];
    for li in 0..3 {
        want.extend(kda(li));
    }
    let p = |s: &str| format!("model.layers.3.{s}");
    for s in [
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.embed_q.weight",
        "self_attn.unembed_out.weight",
        "self_attn.o_proj.weight",
        "mlp.gate.weight",
        "mlp.e_score_correction_bias",
        "mlp.switch_mlp.gate_proj.weight",
        "mlp.switch_mlp.up_proj.weight",
        "mlp.switch_mlp.down_proj.weight",
    ] {
        want.push(p(s));
    }
    assert_eq!(names, want);
}

#[test]
fn kimi_linear_checkpoint_check_accepts_exact_shapes() {
    let c = tiny();
    let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
    shapes.insert("model.embed_tokens.weight".into(), vec![128, 32]);
    shapes.insert("model.norm.weight".into(), vec![32]);
    for li in 0..4 {
        let p = |s: &str| format!("model.layers.{li}.{s}");
        shapes.insert(p("input_layernorm.weight"), vec![32]);
        shapes.insert(p("post_attention_layernorm.weight"), vec![32]);
        if li < 3 {
            for s in ["q_proj", "k_proj", "v_proj"] {
                shapes.insert(p(&format!("self_attn.{s}.weight")), vec![64, 32]);
            }
            for s in ["q_conv", "k_conv", "v_conv"] {
                shapes.insert(p(&format!("self_attn.{s}.conv.weight")), vec![64, 4, 1]);
            }
            shapes.insert(p("self_attn.f_a_proj.weight"), vec![16, 32]);
            shapes.insert(p("self_attn.f_b_proj.weight"), vec![64, 16]);
            shapes.insert(p("self_attn.b_proj.weight"), vec![4, 32]);
            shapes.insert(p("self_attn.g_a_proj.weight"), vec![16, 32]);
            shapes.insert(p("self_attn.g_b_proj.weight"), vec![64, 16]);
            shapes.insert(p("self_attn.A_log"), vec![4]);
            shapes.insert(p("self_attn.dt_bias"), vec![64]);
            shapes.insert(p("self_attn.o_norm.weight"), vec![16]);
            shapes.insert(p("self_attn.o_proj.weight"), vec![32, 64]);
        } else {
            shapes.insert(p("self_attn.q_proj.weight"), vec![48, 32]);
            shapes.insert(p("self_attn.kv_a_proj_with_mqa.weight"), vec![20, 32]);
            shapes.insert(p("self_attn.kv_a_layernorm.weight"), vec![16]);
            shapes.insert(p("self_attn.embed_q.weight"), vec![4, 16, 8]);
            shapes.insert(p("self_attn.unembed_out.weight"), vec![4, 8, 16]);
            shapes.insert(p("self_attn.o_proj.weight"), vec![32, 32]);
        }
        shapes.insert(p("mlp.gate.weight"), vec![8, 32]);
        shapes.insert(p("mlp.e_score_correction_bias"), vec![8]);
        shapes.insert(p("mlp.switch_mlp.gate_proj.weight"), vec![8, 16, 32]);
        shapes.insert(p("mlp.switch_mlp.up_proj.weight"), vec![8, 16, 32]);
        shapes.insert(p("mlp.switch_mlp.down_proj.weight"), vec![8, 32, 16]);
    }
    validate_checkpoint(&c, &shapes).expect("exact shapes pass");
    let mut bad = shapes.clone();
    bad.insert(
        "model.layers.1.self_attn.g_b_proj.weight".into(),
        vec![64, 32],
    );
    let error = validate_checkpoint(&c, &bad).unwrap_err();
    assert!(error.contains("g_b_proj"), "{error}");
    let mut missing = shapes;
    missing.remove("model.layers.0.self_attn.dt_bias");
    assert!(validate_checkpoint(&c, &missing).is_err());
}

#[test]
fn kimi_linear_graphs_carry_kda_state_mla_and_sigmoid_moe() {
    let mut c = tiny();
    c.context_capacity = 32;
    for graph in [
        emit_decode(&c, false),
        emit_prefill(&c, false),
        emit_decode_ragged(&c, 4, false).unwrap(),
    ] {
        // KDA weights on the linear layers, MLA weights on the attention layer.
        for (li, name) in [
            (0, "kda_q_proj"),
            (2, "kda_o_norm"),
            (0, "kda_a_log"),
            (3, "mla_kv_a"),
            (3, "mla_embed_q"),
        ] {
            assert!(
                graph.contains(&format!("['layers'][{li}]['{name}']")),
                "{li} {name}"
            );
        }
        assert!(!graph.contains("['layers'][0]['mla_q']"));
        // Both state tensors are threaded, and there is no Mamba state.
        assert!(graph.contains("delta_s") && graph.contains("delta_conv"));
        assert!(!graph.contains("ssm_h") && !graph.contains("ssm_conv"));
        // One compact MLA KV row per sequence.
        assert!(graph.contains("1x32x1x20xf32>"), "one compact KV row");
        // The sigmoid router's correction bias and stacked experts.
        assert!(graph.contains("['layers'][0]['moe_correction_bias']"));
        assert!(graph.contains("['layers'][0]['moe_up']"));
    }
}

#[test]
fn kimi_linear_rejects_unsupported_variants() {
    for (key, value) in [
        ("mla_use_nope", serde_json::json!(true)),
        ("moe_router_activation_func", serde_json::json!("softmax")),
        (
            "linear_attn_config",
            serde_json::json!({"kda_layers": [5], "num_heads": 4, "head_dim": 16}),
        ),
        (
            "linear_attn_config",
            serde_json::json!({"kda_layers": [1, 1], "num_heads": 4, "head_dim": 16}),
        ),
        ("num_experts_per_token", serde_json::json!(9)),
    ] {
        assert!(with(key, value.clone()).is_err(), "{key} {value}");
    }
}

#[test]
fn freeze_kimi_linear_goldens() {
    if std::env::var("MLXCEL_FREEZE_KIMI_LINEAR").as_deref() != Ok("1") {
        return;
    }
    use crate::validation::{GraphKind, emit_graphs};
    for (kind, name) in [
        (GraphKind::Decode { sample: true }, "decode.mlir"),
        (GraphKind::Prefill { sample: true }, "prefill.mlir"),
        (GraphKind::Prefill { sample: false }, "prefill_logits.mlir"),
        (
            GraphKind::DecodeRagged {
                b_max: 4,
                sample: false,
            },
            "decode_ragged_logits_b4.mlir",
        ),
    ] {
        let graph = emit_graphs(TINY, &[kind]).unwrap();
        std::fs::write(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("assets/kimi_linear")
                .join(name),
            &graph[0].1,
        )
        .unwrap();
    }
}
