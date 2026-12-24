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

//! RWKV7 config, weight-order and state-ABI checks (issue #3355). The numeric
//! gates against the reference are the OpenXLA RWKV7 oracles.

use super::config::{Config, MixerKind, StateElem, StateTensorSpec, WeightScheme};
use super::model::{emit_decode, emit_decode_ragged, emit_prefill};
use crate::weights::{WeightSpec, weight_specs_q};

const TINY: &str = include_str!("../../assets/rwkv7/config.json");

fn tiny() -> Config {
    Config::from_json_str(TINY).expect("tiny rwkv7 parses")
}

fn with(key: &str, value: serde_json::Value) -> Result<Config, String> {
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    v[key] = value;
    Config::from_json_str(&v.to_string())
}

#[test]
fn rwkv7_schedule_and_state_abi() {
    let c = tiny();
    assert_eq!(c.layer_mixers, vec![MixerKind::Rwkv7; 3]);
    assert_eq!(c.weight_scheme, WeightScheme::Rwkv7);
    assert_eq!((c.hidden, c.inter, c.n_layers, c.vocab), (8, 16, 3, 40));
    assert_eq!((c.n_q, c.n_kv, c.head_dim), (0, 0, 4));
    assert!(!c.has_kv_cache(), "RWKV7 has no attention layer");
    assert!(c.has_recurrent_state() && c.pins_f32_precision());
    assert_eq!((0..3).filter(|&li| c.layer_has_ffn(li)).count(), 3);
    assert!(!c.is_ffn_free_ssm_layer(0));
    assert_eq!(c.state_layer_index(0), Some(0));
    assert_eq!(c.state_layer_index(2), Some(2));
    let r = c.rwkv7.as_ref().expect("rwkv7 config");
    assert_eq!((r.n_heads, r.head_dim), (2, 4));
    assert_eq!((r.w_rank, r.a_rank, r.v_rank, r.g_rank), (2, 2, 2, 3));
    assert_eq!(r.chunk_size, 128);
    assert_eq!(
        c.state_tensors(),
        vec![
            StateTensorSpec {
                name: "wkv_s",
                dims: vec![3, 2, 4, 4],
                elem: StateElem::F32,
            },
            StateTensorSpec {
                name: "shift_attn",
                dims: vec![3, 8],
                elem: StateElem::F32,
            },
            StateTensorSpec {
                name: "shift_ffn",
                dims: vec![3, 8],
                elem: StateElem::F32,
            },
        ]
    );
    // The recurrent ABI refuses the graphs that have no state contract.
    assert!(c.reject_recurrent("embeddings prefill").is_err());
    assert!(c.reject_recurrent("uniform batched decode").is_err());
    assert_eq!(crate::config_json_has_recurrent_state(TINY), Ok(true));
}

#[test]
fn rwkv7_config_reads_the_fla_hub_spelling() {
    // The published 0.1B checkpoint's own config.json fields that the reference
    // relies on: HF's `num_heads` (32) is NOT the head count (hidden/head_dim
    // = 12) and the reader must ignore it, as `src/models/rwkv7.rs` does.
    let text = serde_json::json!({
        "model_type": "rwkv7",
        "hidden_size": 768,
        "intermediate_size": 3072,
        "num_hidden_layers": 12,
        "vocab_size": 65536,
        "head_dim": 64,
        "num_heads": 32,
        "a_low_rank_dim": 64,
        "v_low_rank_dim": 32,
        "gate_low_rank_dim": 128,
        "decay_low_rank_dim": 64,
        "norm_eps": 1e-5,
        "hidden_act": "sqrelu",
        "norm_bias": true,
        "tie_word_embeddings": false
    })
    .to_string();
    let c = Config::from_json_str(&text).expect("fla-hub config parses");
    let r = c.rwkv7.as_ref().expect("rwkv7 config");
    assert_eq!((r.n_heads, r.head_dim), (12, 64));
    assert_eq!(c.state_tensors()[0].dims, vec![12, 12, 64, 64]);
    assert!(!c.tie_word_embeddings);
    assert_eq!(r.chunk_size, super::rwkv7_config::RWKV7_DEFAULT_CHUNK);
}

#[test]
fn rwkv7_rejects_unsupported_variants() {
    assert!(with("hidden_act", serde_json::json!("gelu")).is_err());
    assert!(
        with(
            "quantization",
            serde_json::json!({"bits": 4, "group_size": 64})
        )
        .is_err()
    );
    assert!(with("head_dim", serde_json::json!(3)).is_err());
    assert!(with("xla_chunk_size", serde_json::json!(6)).is_err());
    assert!(with("decay_low_rank_dim", serde_json::json!(0)).is_err());
    assert!(with("norm_eps", serde_json::json!(0.0)).is_err());
}

#[test]
fn rwkv7_weight_order_is_lock_step_with_the_checkpoint_names() {
    let c = tiny();
    let names = crate::weight_names::weight_names(&c);
    let mut expected = vec![
        "model.embeddings.weight".to_string(),
        "model.norm.weight".to_string(),
        // Untied checkpoint: the head follows the final norm.
        "lm_head.weight".to_string(),
    ];
    for li in 0..3 {
        let p = format!("model.layers.{li}.");
        let a = format!("{p}attn.");
        expected.push(format!("{p}attn_norm.weight"));
        expected.push(format!("{p}ffn_norm.weight"));
        if li == 0 {
            expected.push(format!("{p}pre_norm.weight"));
        }
        for name in ["x_r", "x_w", "x_k", "x_v", "x_a", "x_g"] {
            expected.push(format!("{a}{name}"));
        }
        for name in ["k_k", "k_a", "r_k"] {
            expected.push(format!("{a}{name}"));
        }
        for name in ["r_proj", "k_proj", "v_proj", "o_proj"] {
            expected.push(format!("{a}{name}.weight"));
        }
        expected.push(format!("{a}g_norm.weight"));
        expected.push(format!("{a}g_norm.bias"));
        for lora in ["w_lora", "a_lora"] {
            expected.push(format!("{a}{lora}.lora.0.weight"));
            expected.push(format!("{a}{lora}.lora.2.weight"));
            expected.push(format!("{a}{lora}.lora.2.bias"));
        }
        expected.push(format!("{a}g_lora.lora.0.weight"));
        expected.push(format!("{a}g_lora.lora.2.weight"));
        if li > 0 {
            expected.push(format!("{a}v_lora.lora.0.weight"));
            expected.push(format!("{a}v_lora.lora.2.weight"));
            expected.push(format!("{a}v_lora.lora.2.bias"));
        }
        expected.push(format!("{p}ffn.key.weight"));
        expected.push(format!("{p}ffn.value.weight"));
        expected.push(format!("{p}ffn.x_k"));
    }
    assert_eq!(names, expected);
}

#[test]
fn rwkv7_graphs_thread_the_three_state_tensors() {
    let b = tiny().with_context_capacity(9).expect("capacity");
    for (name, graph) in [
        ("prefill", emit_prefill(&b, true)),
        ("decode", emit_decode(&b, true)),
        ("ragged", emit_decode_ragged(&b, 4, false).expect("ragged")),
    ] {
        for state in ["wkv_s", "shift_attn", "shift_ffn"] {
            assert!(graph.contains(state), "{name} threads {state}");
        }
        for banned in ["scatter", "stablehlo.while", "stablehlo.custom_call"] {
            assert!(!graph.contains(banned), "{name} must not emit {banned}");
        }
    }
    let decode = emit_decode(&b, true);
    assert!(decode.contains("@state_import"));
    assert!(!decode.contains("@kv_import"), "no KV cache to import");
    assert!(!decode.contains("kcache"));
    // The prefill returns one result per state tensor after the logits.
    let prefill = emit_prefill(&b, true);
    let main = prefill
        .lines()
        .find(|line| line.contains("func.func public @main"))
        .expect("main");
    assert!(
        main.contains("-> (tensor<i32>, tensor<3x2x4x4xf32>, tensor<3x8xf32>, tensor<3x8xf32>)"),
        "{main}"
    );
    assert!(
        main.contains("tensor<3x2x4x4xf32> loc(\"wkv_s\")")
            && main.contains("tensor<3x8xf32> loc(\"shift_attn\")")
            && main.contains("tensor<3x8xf32> loc(\"shift_ffn\")"),
        "{main}"
    );
}

#[test]
fn rwkv7_f16_keeps_mixer_inputs_in_f32() {
    use super::builder::Precision;
    use super::model::{emit_decode_ragged_with, emit_decode_with, emit_prefill_with};

    let c = tiny().with_context_capacity(9).expect("capacity");
    for graph in [
        emit_prefill_with(&c, false, Precision::F16),
        emit_decode_with(&c, false, Precision::F16),
        emit_decode_ragged_with(&c, 4, false, Precision::F16).expect("ragged"),
    ] {
        // The single-sequence and ragged paths use different weight layouts.
        // Count only the RHS of a projection, excluding the scan contractions.
        let projections = |a: usize, b: usize, ty: &str| {
            let in_out = format!(", tensor<{a}x{b}x{ty}>");
            let out_in = format!(", tensor<{b}x{a}x{ty}>");
            graph
                .lines()
                .filter(|line| line.contains("stablehlo.dot_general"))
                .filter(|line| line.contains(&in_out) || line.contains(&out_in))
                .count()
        };
        assert_eq!(projections(8, 3, "f32"), 2 * c.n_layers, "gate adapter");
        assert_eq!(
            projections(8, 8, "f32"),
            3 * c.n_layers,
            "key, value, receptance"
        );
        assert_eq!(projections(8, 8, "f16"), c.n_layers, "time-mix output");
        assert_eq!(projections(8, 16, "f32"), 2 * c.n_layers, "channel mix");
        assert_eq!(projections(8, 40, "f16"), 1, "language model head");
    }
}

/// issue #4406: on Metal the ragged decode reads the key and receptance
/// projections back through a concatenate, so IREE cannot fuse their
/// element-wise consumers into the matmul. No other target's graph changes, nor
/// does any other graph.
#[test]
fn rwkv7_ragged_decode_detaches_shared_projections_on_metal_only() {
    use super::builder::Precision;
    use super::model::{emit_decode_ragged_with, emit_decode_with, emit_prefill_with};

    let plain = tiny().with_context_capacity(9).expect("capacity");
    for precision in [Precision::F32, Precision::F16] {
        for rows in [4, 8] {
            let ragged = |c: &Config| emit_decode_ragged_with(c, rows, false, precision).unwrap();
            for device in ["cuda", "hip", "local-task"] {
                let mut c = plain.clone();
                c.set_ragged_device(device);
                assert_eq!(ragged(&c), ragged(&plain), "{device} B={rows}");
            }
            let mut metal = plain.clone();
            metal.set_ragged_device("metal");
            let (half, whole) = (format!("tensor<{rows}x2x4xf32>"), 2 * rows);
            let joined = format!("({half}, {half}) -> tensor<{whole}x2x4xf32>");
            let count = |graph: &str| {
                graph
                    .lines()
                    .filter(|line| line.contains("stablehlo.concatenate"))
                    .filter(|line| line.contains(&joined))
                    .count()
            };
            assert_eq!(count(&ragged(&metal)), metal.n_layers, "one per layer");
            assert_eq!(count(&ragged(&plain)), 0);
            assert_eq!(
                emit_decode_with(&metal, false, precision),
                emit_decode_with(&plain, false, precision)
            );
            assert_eq!(
                emit_prefill_with(&metal, false, precision),
                emit_prefill_with(&plain, false, precision)
            );
        }
    }
}

#[test]
fn rwkv7_prefill_chunks_the_scan() {
    let at = |chunk: usize| {
        let mut c = tiny();
        if let Some(r) = c.rwkv7.as_mut() {
            r.chunk_size = chunk;
        }
        let c = c.with_context_capacity(16).expect("capacity");
        emit_prefill(&c, false)
    };
    let small = at(2);
    let large = at(8);
    assert!(
        large.lines().count() < small.lines().count(),
        "a wider chunk needs fewer scan ops: {} vs {}",
        large.lines().count(),
        small.lines().count()
    );
    // A per-row unroll would emit `capacity` recurrence products; the chunked
    // scan emits `2 * log2(chunk)` per chunk instead.
    let products = large.matches("batching_dims = [0, 1] x [0, 1]").count();
    assert!(
        products < 16 * 12,
        "the scan must not unroll per prompt row, got {products} batched products"
    );
}

#[test]
fn rwkv7_quantization_is_rejected_in_the_spec_list() {
    let c = tiny();
    assert!(weight_specs_q(&c, true).is_empty() || c.quantization.is_none());
    // Every RWKV7 spec is f32-resident and reads a real tensor name.
    for spec in weight_specs_q(&c, false) {
        assert!(!spec.tensor_name().starts_with("unused."));
        assert!(matches!(spec, WeightSpec::Whole(_) | WeightSpec::Proj(_)));
    }
}

#[test]
fn freeze_rwkv7_goldens() {
    if std::env::var("MLXCEL_FREEZE_RWKV7").as_deref() != Ok("1") {
        return;
    }
    use crate::validation::{GraphKind, emit_graphs};
    for (kind, name) in [
        (GraphKind::Decode { sample: true }, "decode.mlir"),
        (GraphKind::Prefill { sample: true }, "prefill.mlir"),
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
                .join("assets/rwkv7")
                .join(name),
            &graph[0].1,
        )
        .unwrap();
    }
}
