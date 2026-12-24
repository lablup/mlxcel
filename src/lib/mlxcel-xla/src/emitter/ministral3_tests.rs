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

//! Ministral 3 and Devstral Small 2 (#4282): the `mistral3` wrapper, the head
//! it declares, the query scale in every graph kind, and the refusals.

use mlxcel_model_spec::llama4::{MINISTRAL3_POSITION_OFFSET, query_scale};
use serde_json::{Value, json};

use crate::emitter::builder::{Builder, Ty};
use crate::emitter::config::{
    AttnTemperature, Config, RopeScaling, TemperatureLayers, WeightScheme,
};
use crate::emitter::hlo_eval_tests::{Eval, Tensor};
use crate::emitter::mla_absorb_tests::{logits_with, relative_error};
use crate::emitter::model::{emit_decode_buffer_abi, temperature_qscale};
use crate::emitter::rope_hf_reference::MINISTRAL3_CONFIG;
use crate::emitter::{
    Precision, emit_decode, emit_decode_batched, emit_decode_ragged_with, emit_prefill,
    emit_prefill_with,
};
use crate::weights::weight_specs;

const TINY: &str = include_str!("../../assets/ministral3-tiny/config.json");
/// The fixture's `original_max_position_embeddings`.
const ORIGINAL: usize = 4;
const CAPACITY: usize = 16;
/// Large enough that a missing or misplaced scale moves the logits.
const BETA: f32 = 2.0;

fn tiny_json() -> Value {
    serde_json::from_str(TINY).unwrap()
}

fn parse(v: &Value) -> Result<Config, String> {
    Config::from_json_str(&v.to_string())
}

/// The fixture with `text_config` edited.
fn with_text(edit: impl FnOnce(&mut Value)) -> Value {
    let mut v = tiny_json();
    edit(&mut v["text_config"]);
    v
}

fn with_beta(beta: Value) -> Value {
    with_text(|t| t["rope_parameters"]["llama_4_scaling_beta"] = beta)
}

fn graph_config(beta: f32, layers: usize) -> Config {
    let mut v = with_beta(json!(beta));
    v["text_config"]["num_hidden_layers"] = json!(layers);
    parse(&v).unwrap().with_context_capacity(CAPACITY).unwrap()
}

fn has_lm_head(c: &Config) -> bool {
    weight_specs(c)
        .iter()
        .any(|spec| spec.tensor_name() == "lm_head.weight")
}

#[test]
fn wrapper_reads_the_ministral3_decoder() {
    let c = parse(&tiny_json()).unwrap();
    assert_eq!(c.weight_scheme, WeightScheme::Llama);
    assert_eq!((c.hidden, c.n_layers, c.head_dim), (8, 2, 4));
    assert!(matches!(c.rope, RopeScaling::Yarn { factor, orig_ctx, .. }
        if factor == 16.0 && orig_ctx == 4.0));
    assert_eq!(
        c.attn_temperature,
        Some(AttnTemperature {
            floor_scale: ORIGINAL,
            attn_scale: 0.1,
            position_offset: 0,
            layers: TemperatureLayers::All,
        })
    );
    assert!((0..2).all(|li| c.layer_uses_rope(li) && c.layer_scales_query(li)));

    // A top-level `ministral3` config takes the same row, and must say
    // whether its head is tied.
    let mut bare = tiny_json()["text_config"].clone();
    assert!(parse(&bare).unwrap_err().contains("tie_word_embeddings"));
    bare["tie_word_embeddings"] = json!(false);
    let bare = parse(&bare).unwrap();
    assert_eq!(bare.attn_temperature, c.attn_temperature);
    assert!(!bare.tie_word_embeddings);
}

/// The released 3B config.
#[test]
fn the_released_3b_config_parses() {
    let c = Config::from_json_str(MINISTRAL3_CONFIG).unwrap();
    assert_eq!((c.n_layers, c.hidden, c.inter), (26, 3072, 9216));
    assert!(c.tie_word_embeddings, "text_config declares a tied head");
    let t = c.attn_temperature.unwrap();
    assert_eq!((t.floor_scale, t.attn_scale), (16384, 0.1));
    assert_eq!(c.rope_theta, 1e6);
}

/// The 8B and Devstral wrappers declare the untied head at the root only.
#[test]
fn an_untied_head_is_inherited_from_the_wrapper_root() {
    let c = parse(&tiny_json()).unwrap();
    assert!(
        !c.tie_word_embeddings,
        "the root's `false` reaches the config"
    );
    assert!(has_lm_head(&c), "and the stored head is loaded");

    let explicit = with_text(|t| t["tie_word_embeddings"] = json!(true));
    let c = parse(&explicit).unwrap();
    assert!(c.tie_word_embeddings, "an explicit text_config value wins");
    assert!(!has_lm_head(&c));

    let null = with_text(|t| t["tie_word_embeddings"] = Value::Null);
    assert!(!parse(&null).unwrap().tie_word_embeddings);

    let mut absent = tiny_json();
    absent
        .as_object_mut()
        .unwrap()
        .remove("tie_word_embeddings");
    assert!(
        parse(&absent).unwrap().tie_word_embeddings,
        "wrapper default"
    );

    let mut text = tiny_json();
    text["tie_word_embeddings"] = json!("no");
    assert!(parse(&text).unwrap_err().contains("tie_word_embeddings"));
}

/// The inheritance is the `mistral3` wrapper's own.
#[test]
fn other_wrappers_do_not_inherit_the_root_head() {
    let tied = |root: Value| {
        let mut v = json!({
            "model_type": "llava",
            "tie_word_embeddings": root,
            "text_config": tiny_json()["text_config"].clone(),
        });
        v["text_config"]["model_type"] = json!("llama");
        parse(&v).unwrap().tie_word_embeddings
    };
    assert_eq!(tied(json!(true)), tied(json!(false)));
}

#[test]
fn wrapper_quantization_reaches_the_decoder() {
    for key in ["quantization", "quantization_config"] {
        let mut v = tiny_json();
        v[key] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
        assert!(parse(&v).unwrap().quantization.is_some(), "{key}");
    }
    let mut fp8 = tiny_json();
    fp8["quantization_config"] = json!({"quant_method": "fp8"});
    let err = parse(&fp8).unwrap_err();
    assert!(err.contains("\"fp8\""), "{err}");
}

/// The graph's scale at `n - 1`, `n` and `2n` equals the reference shared with
/// the MLX model. Llama 4's offset would step one position early.
#[test]
fn query_scale_graph_steps_at_the_original_context() {
    for n in [ORIGINAL, 16_384] {
        let mut v = tiny_json();
        v["text_config"]["rope_parameters"]["original_max_position_embeddings"] = json!(n);
        let c = parse(&v).unwrap();
        let positions = [0, n - 1, n, 2 * n - 1, 2 * n, 9 * n];
        let mut b = Builder::new();
        let pos = Builder::arg(0, Ty::new(vec![positions.len()], "i32"));
        let scale = temperature_qscale(&mut b, &c, &pos, true).expect("a scale");
        let input = positions.iter().map(|&p| p as f32).collect();
        let mut ev = Eval::new(b.body(), vec![Tensor::new(vec![positions.len()], input)]);
        let got = ev.get(&scale.name).data;
        assert_eq!((got[0], got[1]), (1.0, 1.0));
        for (value, &p) in got.iter().zip(&positions) {
            let want = query_scale(p, MINISTRAL3_POSITION_OFFSET, n, 0.1);
            assert!((value - want).abs() < 1e-6, "n {n} pos {p}: {value} {want}");
        }
        assert!(got[2] > 1.069 && got[2] == got[3] && got[4] > got[3]);
    }
}

/// `value` with every layer's query projection multiplied by `scale`.
fn scale_wq(loc: &str, mut value: Tensor, scale: f32) -> Tensor {
    if loc.ends_with("['wq']") {
        value.data.iter_mut().for_each(|x| *x *= scale);
    }
    value
}

fn scale_at(pos: usize) -> f32 {
    query_scale(pos, MINISTRAL3_POSITION_OFFSET, ORIGINAL, BETA)
}

/// RoPE is linear, so a decode at one position with scale `s` equals the
/// unscaled graph whose query projections are all multiplied by `s`. Dropping
/// the scale from the graph, or from one layer, fails this.
#[test]
fn single_decode_scales_the_query_of_every_layer() {
    let graph = |beta| emit_decode_buffer_abi(&graph_config(beta, 2), Precision::F32);
    let (scaled, plain) = (graph(BETA), graph(0.0));
    for pos in [0, ORIGINAL - 1, ORIGINAL, 2 * ORIGINAL, CAPACITY - 1] {
        let row = [(3, pos)];
        let got = logits_with(&scaled, &row, |_, v| v);
        let want = logits_with(&plain, &row, |loc, v| scale_wq(loc, v, scale_at(pos)));
        assert!(relative_error(&got, &want) < 1e-5, "pos {pos}");
        let unscaled = logits_with(&plain, &row, |_, v| v);
        let moved = relative_error(&got, &unscaled);
        assert_eq!(moved > 1e-3, pos >= ORIGINAL, "pos {pos}: moved {moved}");
    }
}

/// Rows on either side of the threshold each get their own scale.
#[test]
fn ragged_decode_scales_each_row_by_its_position() {
    let graph =
        |beta| emit_decode_ragged_with(&graph_config(beta, 2), 3, false, Precision::F32).unwrap();
    let (scaled, plain) = (graph(BETA), graph(0.0));
    let rows = [(3, 2), (7, ORIGINAL), (5, 9)];
    let got = logits_with(&scaled, &rows, |_, v| v);
    let vocab = got.len() / rows.len();
    for (r, &(_, pos)) in rows.iter().enumerate() {
        let want = logits_with(&plain, &rows, |loc, v| scale_wq(loc, v, scale_at(pos)));
        let span = r * vocab..(r + 1) * vocab;
        assert!(
            relative_error(&got[span.clone()], &want[span]) < 1e-5,
            "row {r} at {pos}"
        );
    }
    assert!(scale_at(ORIGINAL) > scale_at(2) && scale_at(9) > scale_at(ORIGINAL));
}

/// One layer: the last prompt position's logits depend on its own query only,
/// so its scale can again be moved into the weights.
#[test]
fn prefill_scales_each_position() {
    let graph = |beta| emit_prefill_with(&graph_config(beta, 1), false, Precision::F32);
    let (scaled, plain) = (graph(BETA), graph(0.0));
    let run = |mlir: &str, len: usize, scale: f32| {
        logits_with(mlir, &[], |loc, v| match loc {
            "tokens" => {
                let ids = (0..CAPACITY).map(|i| ((i * 7 + 3) % 10) as f32).collect();
                Tensor::new(v.shape, ids)
            }
            "positions" => Tensor::new(v.shape, (0..CAPACITY).map(|i| i as f32).collect()),
            "real_len" => Tensor::new(v.shape, vec![len as f32]),
            _ => scale_wq(loc, v, scale),
        })
    };
    for len in [ORIGINAL, ORIGINAL + 1, 2 * ORIGINAL + 1, CAPACITY] {
        let got = run(&scaled, len, 1.0);
        let want = run(&plain, len, scale_at(len - 1));
        assert!(relative_error(&got, &want) < 1e-5, "length {len}");
        let moved = relative_error(&got, &run(&plain, len, 1.0));
        assert_eq!(moved > 1e-3, len > ORIGINAL, "length {len}: moved {moved}");
    }
}

/// Without a beta the graph is the plain YaRN Llama one, byte for byte.
#[test]
fn no_beta_emits_the_plain_llama_graph() {
    let mut llama = tiny_json()["text_config"].clone();
    llama["model_type"] = json!("llama");
    llama["tie_word_embeddings"] = json!(false);
    let llama = parse(&llama).unwrap();
    assert_eq!(llama.attn_temperature, None);
    let absent = with_text(|t| {
        let rope = t["rope_parameters"].as_object_mut().unwrap();
        rope.remove("llama_4_scaling_beta");
        // Harmless without a beta: YaRN falls back to the model's context.
        rope.insert("original_max_position_embeddings".into(), json!(ORIGINAL));
    });
    for v in [with_beta(json!(0)), with_beta(Value::Null), absent] {
        let c = parse(&v).unwrap();
        assert_eq!(c.attn_temperature, None);
        assert_eq!(emit_decode(&c, true), emit_decode(&llama, true));
        assert_eq!(emit_prefill(&c, true), emit_prefill(&llama, true));
    }
    let scaled = parse(&tiny_json()).unwrap();
    assert_ne!(emit_decode(&scaled, true), emit_decode(&llama, true));
}

/// The superseded uniform batched decode has its own attention without a
/// query scale; it must not drop the scale silently.
#[test]
fn uniform_batched_decode_refuses_the_query_scale() {
    let err = emit_decode_batched(&parse(&tiny_json()).unwrap(), 2, false).unwrap_err();
    assert!(err.contains("llama_4_scaling_beta"), "{err}");
    assert!(emit_decode_batched(&parse(&with_beta(json!(0))).unwrap(), 2, false).is_ok());
}

#[test]
fn unsupported_variants_are_refused_by_name() {
    let refused = |v: &Value, needle: &str| {
        let err = parse(v).expect_err(needle);
        assert!(err.contains(needle), "{needle}: {err}");
    };
    refused(
        &with_text(|t| t["sliding_window"] = json!(4096)),
        "sliding_window = 4096",
    );
    for types in [
        json!(["full_attention", "sliding_attention"]),
        json!("full_attention"),
    ] {
        refused(
            &with_text(|t| t["layer_types"] = types.clone()),
            "layer_types",
        );
    }
    parse(&with_text(|t| {
        t["layer_types"] = json!(["full_attention", "full_attention"]);
    }))
    .unwrap();
    refused(
        &with_text(|t| t["attention_bias"] = json!(true)),
        "attention_bias",
    );

    // Bidirectional checkpoints, marked in the decoder or at the wrapper root.
    refused(
        &with_text(|t| t["is_causal"] = json!(false)),
        "is_causal = false",
    );
    let mut root = tiny_json();
    root["is_causal"] = json!(false);
    refused(&root, "is_causal = false");
    for (key, value) in [
        ("architectures", json!(["NemotronForDecision"])),
        (
            "auto_map",
            json!({"AutoModel": "modeling_nemotron_decision.NemotronForDecision"}),
        ),
    ] {
        let mut bare = tiny_json()["text_config"].clone();
        bare[key] = value.clone();
        refused(&bare, "NemotronForDecision");
        let mut root = tiny_json();
        root[key] = value;
        refused(&root, "NemotronForDecision");
    }

    for beta in [json!(-0.1), json!("0.1"), json!(1e39)] {
        refused(&with_beta(beta), "llama_4_scaling_beta");
    }
    for original in [json!(0), json!(1u64 << 31), json!(-4), Value::Null] {
        refused(
            &with_text(|t| {
                t["rope_parameters"]["original_max_position_embeddings"] = original.clone();
            }),
            "original_max_position_embeddings",
        );
    }

    // A flat block without the beta overrides `rope_parameters`, flat or per
    // layer type.
    for nested in [false, true] {
        refused(
            &with_text(|t| {
                if nested {
                    let block = t["rope_parameters"].take();
                    t["rope_parameters"] = json!({"full_attention": block});
                }
                t["rope_scaling"] = json!({
                    "type": "yarn", "factor": 16.0,
                    "original_max_position_embeddings": ORIGINAL
                });
            }),
            "rope_parameters.llama_4_scaling_beta",
        );
    }
    refused(
        &with_text(|t| t["rope_parameters"] = Value::Null),
        "neither `rope_parameters` nor `rope_scaling`",
    );
    refused(
        &with_text(|t| t["is_causal"] = json!("false")),
        "is_causal = \"false\"",
    );

    for decoder in ["mistral", "mistral4"] {
        refused(
            &with_text(|t| t["model_type"] = json!(decoder)),
            &format!("text_config.model_type = Some(\"{decoder}\")"),
        );
    }
    refused(&json!({"model_type": "mistral3"}), "text_config");
}
