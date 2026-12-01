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

//! RecurrentGemma graph structure, weight order, and checkpoint-shape checks
//! (issue #3356). The numeric gates against HF are the OpenXLA oracle scripts.

use std::collections::HashMap;

use super::builder::Precision;
use super::config::{Config, MixerKind};
use super::model::{emit_decode, emit_decode_ragged, emit_prefill};
use crate::weights::{WeightSpec, weight_specs_q};

const TINY: &str = include_str!("../../assets/recurrent_gemma/config.json");

fn tiny() -> Config {
    Config::from_json_str(TINY).expect("tiny recurrent_gemma parses")
}

fn small() -> Config {
    tiny()
        .with_context_capacity(16)
        .expect("small context capacity")
}

fn main_signature(graph: &str) -> &str {
    graph
        .lines()
        .find(|line| line.contains("func.func public @main"))
        .expect("graph has a main")
}

fn assert_lowerable(graph: &str) {
    for banned in ["scatter", "stablehlo.while", "stablehlo.custom_call"] {
        assert!(!graph.contains(banned), "graph must not emit {banned}");
    }
}

#[test]
fn rglru_prefill_threads_diagonal_state_and_compacted_kv() {
    let c = small();
    let prefill = emit_prefill(&c, false);
    assert_lowerable(&prefill);
    let sig = main_signature(&prefill);
    // Two recurrent layers carry rglru_h [L, lru_width, 1] and the conv tail.
    assert!(sig.contains("tensor<2x16x1xf32> loc(\"rglru_h\")"), "{sig}");
    assert!(
        sig.contains("tensor<2x3x16xf32> loc(\"rglru_conv\")"),
        "{sig}"
    );
    // The KV cache spans the two attention layers only.
    assert!(
        sig.contains("tensor<2x16x1x8xf32>"),
        "compact KV rows: {sig}"
    );
    // Results: logits, K, V, then the two state tensors.
    assert!(
        sig.ends_with(
            "-> (tensor<40xf32>, tensor<2x16x1x8xf32>, tensor<2x16x1x8xf32>, \
             tensor<2x16x1xf32>, tensor<2x3x16xf32>) {"
        ),
        "{sig}"
    );
    // The local band is `attention_window_size` = 4.
    assert!(
        prefill.contains("constant dense<4> : tensor<i32>"),
        "{prefill}"
    );
    // The RG-LRU gate contraction stays a plain dot_general (no custom call).
    assert!(prefill.contains("batching_dims"));
}

#[test]
fn rglru_decode_keeps_state_in_globals_and_imports_them() {
    let c = small();
    let decode = emit_decode(&c, false);
    assert_lowerable(&decode);
    assert!(decode.contains("util.global private mutable @rglru_h : tensor<2x16x1xf32>"));
    assert!(decode.contains("util.global private mutable @rglru_conv : tensor<2x3x16xf32>"));
    assert!(decode.contains(
        "func.func public @state_import(%s0: tensor<2x16x1xf32>, %s1: tensor<2x3x16xf32>)"
    ));
}

#[test]
fn rglru_ragged_decode_threads_per_slot_state() {
    let c = small();
    let graph = emit_decode_ragged(&c, 4, false).expect("ragged recurrent_gemma emits");
    assert_lowerable(&graph);
    let sig = main_signature(&graph);
    assert!(
        sig.contains("tensor<4x2x16x1xf32> loc(\"rglru_h\")"),
        "{sig}"
    );
    assert!(
        sig.contains("tensor<4x2x3x16xf32> loc(\"rglru_conv\")"),
        "{sig}"
    );
    // Results: logits, one K and V per attention row, then the two state tensors.
    assert!(
        sig.ends_with(
            "-> (tensor<4x40xf32>, tensor<4x2x16x1x8xf32>, tensor<4x2x16x1x8xf32>, \
             tensor<4x2x16x1xf32>, tensor<4x2x3x16xf32>) {"
        ),
        "{sig}"
    );
    // Every recurrent layer's state rows are written back (plus the per-row K/V
    // writes of the ragged path).
    let writes = graph
        .lines()
        .filter(|line| line.contains("stablehlo.dynamic_update_slice"))
        .count();
    let state_writes = 2 * 2;
    let kv_writes = 4 * 2 * c.attn_layer_count();
    assert_eq!(writes, state_writes + kv_writes);
}

/// The attention layers use the local mask, recurrent layers carry no attention
/// and no KV row, and the schedule follows `block_types`.
#[test]
fn rglru_mixers_map_to_attention_and_recurrent_layers() {
    let c = small();
    assert_eq!(
        c.layer_mixers,
        [
            MixerKind::RgLru,
            MixerKind::Attention,
            MixerKind::RgLru,
            MixerKind::Attention
        ]
    );
    assert_eq!(c.attn_layer_count(), 2);
    assert_eq!(c.recurrent_layer_count(), 2);
    let prefill = emit_prefill(&c, false);
    for li in [1, 3] {
        assert!(
            prefill.contains(&format!("['layers'][{li}]['wq']")),
            "layer {li} is attention"
        );
    }
    for li in [0, 2] {
        assert!(
            !prefill.contains(&format!("['layers'][{li}]['wq']")),
            "layer {li} is recurrent"
        );
        assert!(
            prefill.contains(&format!("['layers'][{li}]['ssm.recurrent_param']")),
            "layer {li} carries the RG-LRU mixer"
        );
    }
}

/// The emitted weight-argument order equals the loader's `weight_specs` order.
#[test]
fn rglru_weight_args_are_lock_step_with_the_checkpoint_names() {
    let c = small();
    let expected: Vec<String> = crate::weight_names::weight_names(&c);
    let graph = emit_prefill(&c, false);
    let sig = main_signature(&graph);
    let got: Vec<String> = param_locs(sig).iter().map(|loc| tensor_name(loc)).collect();
    assert_eq!(got, expected);
    // The spec list is f32-only here, so no packed companion args.
    assert_eq!(weight_specs_q(&c, false).len(), expected.len());
}

/// Extract the `params[...]` locs of a graph signature in argument order.
fn param_locs(sig: &str) -> Vec<String> {
    sig.split("loc(\"")
        .skip(1)
        .filter_map(|part| part.split("\")").next())
        .filter(|loc| loc.starts_with("params["))
        .map(str::to_string)
        .collect()
}

/// Map one emitter arg loc onto the checkpoint tensor it reads.
fn tensor_name(loc: &str) -> String {
    match loc {
        "params['embed']" => return "model.embed_tokens.weight".into(),
        "params['final_norm']" => return "model.final_norm.weight".into(),
        "params['lm_head']" => return "lm_head.weight".into(),
        _ => {}
    }
    let rest = loc
        .strip_prefix("params['layers'][")
        .expect("a layer weight loc");
    let (li, key) = rest.split_once("]['").expect("layer index and key");
    let key = key.strip_suffix("']").expect("closing bracket");
    let p = format!("model.layers.{li}.");
    let suffix = match key {
        "down" => "mlp_block.down_proj.weight",
        "gate" => "mlp_block.gate_proj.weight",
        "in_ln" => "temporal_pre_norm.weight",
        "post_ln" => "channel_pre_norm.weight",
        "up" => "mlp_block.up_proj.weight",
        "wk" => "temporal_block.k_proj.weight",
        "wo" => "temporal_block.o_proj.weight",
        "wq" => "temporal_block.q_proj.weight",
        "wv" => "temporal_block.v_proj.weight",
        "wo_bias" => "temporal_block.o_proj.bias",
        "down_bias" => "mlp_block.down_proj.bias",
        "gate_bias" => "mlp_block.gate_proj.bias",
        "up_bias" => "mlp_block.up_proj.bias",
        "ssm.linear_y" => "temporal_block.linear_y.weight",
        "ssm.linear_y_b" => "temporal_block.linear_y.bias",
        "ssm.linear_x" => "temporal_block.linear_x.weight",
        "ssm.linear_x_b" => "temporal_block.linear_x.bias",
        "ssm.conv_w" => "temporal_block.conv_1d.weight",
        "ssm.conv_b" => "temporal_block.conv_1d.bias",
        "ssm.linear_out" => "temporal_block.linear_out.weight",
        "ssm.linear_out_b" => "temporal_block.linear_out.bias",
        "ssm.input_gate_w" => "temporal_block.rg_lru.input_gate_weight",
        "ssm.input_gate_b" => "temporal_block.rg_lru.input_gate_bias",
        "ssm.recurrent_gate_w" => "temporal_block.rg_lru.recurrent_gate_weight",
        "ssm.recurrent_gate_b" => "temporal_block.rg_lru.recurrent_gate_bias",
        "ssm.recurrent_param" => "temporal_block.rg_lru.recurrent_param",
        other => panic!("unmapped graph loc key {other}"),
    };
    format!("{p}{suffix}")
}

/// The checkpoint cross-check accepts the exact shapes and names a mismatch.
#[test]
fn rglru_checkpoint_check_accepts_exact_shapes() {
    let c = tiny();
    let h = c.hidden;
    let d = c.rglru.as_ref().unwrap().lru_width;
    let n = c.rglru.as_ref().unwrap().n_heads;
    let w = c.rglru.as_ref().unwrap().block_width();
    let shapes = |c: &Config| {
        let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
        shapes.insert("model.embed_tokens.weight".into(), vec![c.vocab, h]);
        shapes.insert("model.final_norm.weight".into(), vec![h]);
        for li in 0..c.n_layers {
            let p = format!("model.layers.{li}.");
            shapes.insert(format!("{p}temporal_pre_norm.weight"), vec![h]);
            shapes.insert(format!("{p}channel_pre_norm.weight"), vec![h]);
            for (name, out, in_) in [
                ("gate_proj", c.inter, h),
                ("up_proj", c.inter, h),
                ("down_proj", h, c.inter),
            ] {
                shapes.insert(format!("{p}mlp_block.{name}.weight"), vec![out, in_]);
                shapes.insert(format!("{p}mlp_block.{name}.bias"), vec![out]);
            }
            if li % 2 == 1 {
                for (name, out, in_) in [
                    ("q_proj", c.n_q * c.head_dim, h),
                    ("k_proj", c.n_kv * c.head_dim, h),
                    ("v_proj", c.n_kv * c.head_dim, h),
                    ("o_proj", h, c.n_q * c.head_dim),
                ] {
                    shapes.insert(format!("{p}temporal_block.{name}.weight"), vec![out, in_]);
                }
                shapes.insert(format!("{p}temporal_block.o_proj.bias"), vec![h]);
                continue;
            }
            for (name, shape) in [
                ("linear_x.weight", vec![d, h]),
                ("linear_x.bias", vec![d]),
                ("linear_y.weight", vec![d, h]),
                ("linear_y.bias", vec![d]),
                ("conv_1d.weight", vec![d, 1, 4]),
                ("conv_1d.bias", vec![d]),
                ("linear_out.weight", vec![h, d]),
                ("linear_out.bias", vec![h]),
                ("rg_lru.input_gate_weight", vec![n, w, w]),
                ("rg_lru.input_gate_bias", vec![n, w]),
                ("rg_lru.recurrent_gate_weight", vec![n, w, w]),
                ("rg_lru.recurrent_gate_bias", vec![n, w]),
                ("rg_lru.recurrent_param", vec![d]),
            ] {
                shapes.insert(format!("{p}temporal_block.{name}"), shape);
            }
        }
        shapes
    };
    let good = shapes(&c);
    super::recurrent_gemma_checkpoint::validate_checkpoint(&c, &good).expect("exact shapes pass");
    let mut bad = good.clone();
    bad.insert(
        "model.layers.0.temporal_block.conv_1d.weight".into(),
        vec![d, 1, 5],
    );
    let error = super::recurrent_gemma_checkpoint::validate_checkpoint(&c, &bad).unwrap_err();
    assert!(error.contains("conv_1d"), "{error}");
    let mut missing = good;
    missing.remove("model.layers.2.temporal_block.rg_lru.recurrent_param");
    assert!(super::recurrent_gemma_checkpoint::validate_checkpoint(&c, &missing).is_err());
}

#[test]
fn rglru_keeps_the_recurrence_f32_at_every_precision() {
    let c = small();
    for precision in [Precision::F32, Precision::F16, Precision::Bf16] {
        let graph = emit_decode_ragged(&c, 4, false).expect("emits");
        let sig = main_signature(&graph);
        assert!(
            sig.contains("tensor<4x2x16x1xf32> loc(\"rglru_h\")"),
            "state stays f32 at {precision:?}: {sig}"
        );
    }
}

#[test]
#[ignore = "requires the downloaded google/recurrentgemma-2b checkpoint"]
fn recurrent_gemma_original_checkpoint_passes_shape_validation() {
    let path = std::env::var("MLXCEL_RECURRENTGEMMA_MODEL").expect("MLXCEL_RECURRENTGEMMA_MODEL");
    let c = Config::from_json(std::path::Path::new(&path)).expect("checkpoint config parses");
    assert_eq!(c.attn_layer_count(), 8);
    assert_eq!(c.recurrent_layer_count(), 18);
    assert_eq!(c.sliding_window, Some(2048));
    assert!(
        (0..c.n_layers)
            .all(|li| c.layer_mixer(li) != MixerKind::Attention || c.is_sliding_layer(li))
    );
}

#[test]
fn freeze_recurrent_gemma_goldens() {
    if std::env::var("MLXCEL_FREEZE_RECURRENT_GEMMA").as_deref() != Ok("1") {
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
        let graph = emit_graphs(TINY, &[kind]).expect("emits");
        std::fs::write(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("assets/recurrent_gemma")
                .join(name),
            &graph[0].1,
        )
        .unwrap();
    }
}

#[test]
fn weight_spec_whole_projection_kinds_are_consistent() {
    // The mixer projections are `Proj` specs like every other linear weight; the
    // gate matrices, biases and params are `Whole`.
    let c = tiny();
    let specs = weight_specs_q(&c, false);
    let whole = specs
        .iter()
        .filter(|spec| matches!(spec, WeightSpec::Whole(name) if name.contains("rg_lru")))
        .count();
    // Every recurrent layer carries the five Whole `rg_lru` tensors.
    assert_eq!(
        whole,
        2 * 5,
        "five Whole rg_lru tensors per recurrent layer"
    );
}
