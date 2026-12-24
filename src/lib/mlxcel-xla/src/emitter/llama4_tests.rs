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

//! Llama 4 (issue #4201): the config reader, the checkpoint names, the
//! chunked key masks and the temperature scale against Hugging Face's
//! definitions, and the refusals.

use mlxcel_model_spec::llama4 as spec;
use serde_json::{Value, json};

use crate::emitter::builder::{Builder, Ty};
use crate::emitter::config::{
    AttnTemperature, Config, MoeScoring, TemperatureLayers, WeightScheme,
};
use crate::emitter::hlo_eval_tests::{Eval, Tensor};
use crate::emitter::layer_attn::{AttnKind, AttnWindow, RopeTableId};
use crate::emitter::model::{
    consts_for_tests, decode_key_masks, ragged_key_masks, temperature_qscale, token_prefill_masks,
};
use crate::emitter::moe_families::ExpertBank;
use crate::emitter::{emit_decode, emit_decode_ragged, emit_prefill};
use crate::weights::weight_specs;

const TINY: &str = include_str!("../../assets/llama4-tiny/config.json");

fn tiny() -> Config {
    Config::from_json_str(TINY).unwrap_or_else(|e| panic!("llama4-tiny parses: {e}"))
}

fn tiny_json() -> Value {
    serde_json::from_str(TINY).unwrap()
}

fn parse(v: &Value) -> Result<Config, String> {
    Config::from_json_str(&v.to_string())
}

fn names(c: &Config) -> Vec<String> {
    weight_specs(c)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect()
}

/// Hugging Face's chunked causal mask: query `q` sees key `s` iff `s <= q`
/// and both fall in the same `chunk` block (`chunked_causal_mask_function`).
fn hf_chunked(q: usize, s: usize, chunk: usize) -> bool {
    s <= q && s / chunk == q / chunk
}

#[test]
fn tiny_config_states_the_llama4_schedule() {
    let c = tiny();
    assert_eq!(c.weight_scheme, WeightScheme::Llama4);
    assert!(c.rope_interleaved, "Llama 4 rotates complex pairs");
    assert!(!c.tie_word_embeddings);
    assert_eq!(c.inter, 10, "dense layers use intermediate_size_mlp");
    assert_eq!(c.attn_window(), Some(AttnWindow::Chunked(4)));
    for li in 0..3 {
        let row = c.layer_attn(li);
        assert_eq!(row.kind, AttnKind::Chunked, "layer {li}");
        assert_eq!(row.window, Some(4));
        assert_eq!(row.rope, Some(RopeTableId::Global));
        assert!(c.layer_uses_rope(li));
        assert!(c.is_windowed_layer(li));
        assert!(!c.is_sliding_layer(li));
        assert!(c.layer_qk_norm(li).is_some(), "RoPE layer {li} norms q/k");
    }
    let nope = c.layer_attn(3);
    assert_eq!(
        (nope.kind, nope.window, nope.rope),
        (AttnKind::Full, None, None)
    );
    assert!(!c.layer_uses_rope(3));
    assert!(!c.is_windowed_layer(3));
    assert_eq!(c.layer_qk_norm(3), None, "a NoPE layer skips the L2 norm");
    let qn = c.qk_norm.expect("use_qk_norm");
    assert!(qn.per_head && qn.weightless && qn.rope_layers_only && !qn.one_plus);
    assert!(c.qk_norm_after_rope);
    assert!(!c.has_qk_norm_weights());
    assert_eq!(
        c.attn_temperature,
        Some(AttnTemperature {
            floor_scale: 4,
            attn_scale: 0.1,
            position_offset: 1,
            layers: TemperatureLayers::NoPe,
        })
    );
    // Every row has the global shape: the cache keeps `[n_kv, head_dim]`.
    assert!(!c.table_flattens_cache());
    assert_eq!((c.cache_heads(), c.cache_dim()), (2, 4));
    assert_eq!(c.kv_row_dims(0), (2, 4));

    let moe = c.moe.as_ref().expect("a MoE config");
    assert_eq!((moe.n_experts, moe.top_k, moe.intermediate), (4, 1, 6));
    assert_eq!(moe.scoring, MoeScoring::SigmoidInputScaled);
    assert!(moe.scoring.scales_input());
    let shared = moe.shared.as_ref().expect("the shared expert");
    assert_eq!((shared.intermediate, shared.gated), (6, false));
    assert_eq!(
        moe.layer_mask.as_deref(),
        Some(&[false, true, false, true][..])
    );
    assert_eq!(moe.names.bank, ExpertBank::Stacked("experts"));
    assert!(!c.has_softmax_moe());
}

/// The released config's `attn_temperature_tuning = 4`, an absent
/// `no_rope_layers` (every fourth layer NoPE) and explicit `moe_layers`.
#[test]
fn defaults_follow_hugging_face() {
    let mut v = tiny_json();
    let o = v.as_object_mut().unwrap();
    for key in [
        "no_rope_layers",
        "attention_chunk_size",
        "floor_scale",
        "attn_scale",
        "attn_temperature_tuning",
        "intermediate_size_mlp",
        "interleave_moe_layer_step",
    ] {
        o.remove(key);
    }
    o.insert("moe_layers".into(), json!([0, 2]));
    let c = parse(&v).unwrap();
    assert_eq!(
        c.attn_window(),
        Some(AttnWindow::Chunked(spec::DEFAULT_ATTENTION_CHUNK_SIZE))
    );
    assert_eq!(
        (0..4).map(|li| c.layer_uses_rope(li)).collect::<Vec<_>>(),
        [true, true, true, false]
    );
    assert_eq!(
        c.attn_temperature,
        Some(AttnTemperature {
            floor_scale: spec::DEFAULT_FLOOR_SCALE,
            attn_scale: spec::DEFAULT_ATTN_SCALE,
            position_offset: 1,
            layers: TemperatureLayers::NoPe,
        })
    );
    assert_eq!(c.inter, spec::DEFAULT_INTERMEDIATE_SIZE_MLP);
    assert_eq!(
        c.moe.as_ref().unwrap().layer_mask.as_deref(),
        Some(&[true, false, true, false][..])
    );
    // `attn_temperature_tuning: false` drops the scale.
    let mut off = tiny_json();
    off["attn_temperature_tuning"] = json!(false);
    assert_eq!(parse(&off).unwrap().attn_temperature, None);
    // `use_qk_norm: false` drops the L2 norm.
    let mut no_norm = tiny_json();
    no_norm["use_qk_norm"] = json!(false);
    assert_eq!(parse(&no_norm).unwrap().qk_norm, None);
}

/// Without a `no_rope_layers` list the NoPE schedule follows
/// `no_rope_layer_interval`; a declared list wins over it.
#[test]
fn no_rope_layer_interval_drives_an_undeclared_schedule() {
    let schedule = |v: &Value| {
        let c = parse(v).unwrap();
        (0..4).map(|li| c.layer_uses_rope(li)).collect::<Vec<_>>()
    };
    let mut v = tiny_json();
    v["no_rope_layer_interval"] = json!(2);
    assert_eq!(schedule(&v), [true, true, true, false], "the list wins");
    v.as_object_mut().unwrap().remove("no_rope_layers");
    assert_eq!(schedule(&v), [true, false, true, false]);
    v["no_rope_layers"] = json!([]);
    assert_eq!(schedule(&v), [true, false, true, false]);
}

/// The released checkpoint layout: the `llama4` wrapper nests the decoder in
/// `text_config` and keeps the quantization at the top level.
#[test]
fn wrapper_reads_the_text_config_and_its_quantization() {
    let v = json!({
        "model_type": "llama4",
        "text_config": tiny_json(),
        "vision_config": {"model_type": "llama4_vision_model", "hidden_size": 16},
        "quantization": {"group_size": 64, "bits": 4},
    });
    let c = parse(&v).unwrap();
    assert_eq!(c.weight_scheme, WeightScheme::Llama4);
    assert!(
        c.quantization.is_some(),
        "the top-level quantization is kept"
    );
    assert!(c.supports_packed_experts());
}

#[test]
fn checkpoint_names_follow_the_mlx_conversion() {
    let c = tiny();
    let n = names(&c);
    let has = |name: &str| n.iter().any(|x| x == name);
    // A dense layer's MLP and a MoE layer's block are under `feed_forward`.
    assert!(has("model.layers.0.feed_forward.gate_proj.weight"), "{n:?}");
    assert!(has("model.layers.0.feed_forward.down_proj.weight"));
    assert!(!has("model.layers.0.feed_forward.router.weight"));
    assert!(has("model.layers.1.feed_forward.router.weight"));
    assert!(has("model.layers.1.feed_forward.experts.gate_proj.weight"));
    assert!(has("model.layers.1.feed_forward.experts.up_proj.weight"));
    assert!(has("model.layers.1.feed_forward.experts.down_proj.weight"));
    assert!(has(
        "model.layers.1.feed_forward.shared_expert.gate_proj.weight"
    ));
    assert!(has(
        "model.layers.1.feed_forward.shared_expert.down_proj.weight"
    ));
    assert!(!has("model.layers.1.feed_forward.gate_proj.weight"));
    // The L2 norm has no weight.
    assert!(
        !n.iter()
            .any(|x| x.contains("q_norm") || x.contains("k_norm"))
    );
    assert!(has("lm_head.weight"));
}

/// The decode key mask of a chunked layer matches Hugging Face's chunked
/// causal mask at every decode position of a three-chunk context, and the
/// NoPE layers' base mask is plain causal.
#[test]
fn decode_chunk_mask_matches_hugging_face() {
    let c = tiny();
    let (seq, chunk) = (12, 4);
    for pos in 0..seq {
        let mut b = Builder::new();
        let k = consts_for_tests(&mut b, &c);
        let cache_len = Builder::arg(0, Ty::scalar("i32"));
        let (full, chunked) = decode_key_masks(&mut b, &c, &k, &cache_len, seq);
        let chunked = chunked.expect("the chunked mask");
        let mut ev = Eval::new(b.body(), vec![Tensor::new(vec![], vec![pos as f32])]);
        let full = ev.get(&full.name).data;
        let chunked = ev.get(&chunked.name).data;
        for s in 0..seq {
            assert_eq!(full[s] == 0.0, s <= pos, "causal pos {pos} key {s}");
            assert_eq!(
                chunked[s] == 0.0,
                hf_chunked(pos, s, chunk),
                "chunked pos {pos} key {s}"
            );
        }
    }
}

#[test]
fn ragged_chunk_mask_matches_hugging_face_per_row() {
    let c = tiny();
    let (seq, bsz, chunk) = (12, 4, 4);
    let positions = [0usize, 3, 4, 11];
    let mut b = Builder::new();
    let k = consts_for_tests(&mut b, &c);
    let cache_len = Builder::arg(0, Ty::new(vec![bsz], "i32"));
    let (_, chunked) = ragged_key_masks(&mut b, &c, &k, &cache_len, bsz, seq);
    let chunked = chunked.expect("the chunked mask");
    let pos: Vec<f32> = positions.iter().map(|&p| p as f32).collect();
    let mut ev = Eval::new(b.body(), vec![Tensor::new(vec![bsz], pos)]);
    let m = ev.get(&chunked.name).data;
    for (row, &q) in positions.iter().enumerate() {
        for s in 0..seq {
            assert_eq!(
                m[row * seq + s] == 0.0,
                hf_chunked(q, s, chunk),
                "row {row} pos {q} key {s}"
            );
        }
    }
}

#[test]
fn prefill_chunk_mask_matches_hugging_face() {
    let c = tiny();
    let (lp, chunk) = (10, 4);
    let mut b = Builder::new();
    let k = consts_for_tests(&mut b, &c);
    let (causal, chunked) = token_prefill_masks(&mut b, &c, &k, lp);
    let chunked = chunked.expect("the chunked mask");
    let mut ev = Eval::new(b.body(), vec![]);
    let causal = ev.get(&causal.name).data;
    let m = ev.get(&chunked.name).data;
    for q in 0..lp {
        for s in 0..lp {
            assert_eq!(causal[q * lp + s] == 0.0, s <= q);
            assert_eq!(
                m[q * lp + s] == 0.0,
                hf_chunked(q, s, chunk),
                "query {q} key {s}"
            );
        }
    }
}

/// The graph's query scale equals the spec reference (and so Hugging Face's
/// `log1p(floor((pos + 1) / floor_scale)) * attn_scale + 1`) across the
/// `floor_scale` steps, at the released `floor_scale = 8192` as well.
#[test]
fn temperature_scale_graph_matches_the_reference() {
    for (floor_scale, positions) in [
        (4usize, vec![0usize, 1, 2, 3, 4, 7, 8, 15, 100]),
        (8192, vec![0, 8190, 8191, 8192, 16383, 16384, 1_000_000]),
    ] {
        let mut v = tiny_json();
        v["floor_scale"] = json!(floor_scale);
        let c = parse(&v).unwrap();
        let mut b = Builder::new();
        let pos = Builder::arg(0, Ty::new(vec![positions.len()], "i32"));
        let scale = temperature_qscale(&mut b, &c, &pos, true).expect("a scale");
        let input: Vec<f32> = positions.iter().map(|&p| p as f32).collect();
        let mut ev = Eval::new(b.body(), vec![Tensor::new(vec![positions.len()], input)]);
        let got = ev.get(&scale.name).data;
        for (i, &p) in positions.iter().enumerate() {
            let want = spec::temperature_scale(p, floor_scale, 0.1);
            assert!(
                (got[i] - want).abs() < 1e-6,
                "floor_scale {floor_scale} pos {p}: got {} want {want}",
                got[i]
            );
        }
    }
    // No temperature, no scale.
    let mut off = tiny_json();
    off["attn_temperature_tuning"] = json!(false);
    let c = parse(&off).unwrap();
    let mut b = Builder::new();
    let pos = Builder::arg(0, Ty::scalar("i32"));
    assert!(temperature_qscale(&mut b, &c, &pos, true).is_none());
}

/// Every graph kind builds the temperature scale and the chunk mask once.
#[test]
fn every_graph_kind_emits_the_llama4_pieces() {
    let c = tiny().with_context_capacity(16).unwrap();
    let graphs = [
        ("prefill", emit_prefill(&c, false), "tensor<16x16xi32>"),
        ("decode", emit_decode(&c, false), "tensor<16xi32>"),
        (
            "ragged",
            emit_decode_ragged(&c, 2, false).unwrap(),
            "tensor<2x16xi32>",
        ),
    ];
    for (kind, g, mask_ty) in &graphs {
        assert_eq!(
            g.matches("stablehlo.log_plus_one").count(),
            1,
            "{kind}: one temperature scale per graph"
        );
        // The chunk mask divides the query and key positions by the chunk.
        let chunk_divides = g
            .lines()
            .filter(|l| l.contains("stablehlo.divide") && l.ends_with(mask_ty))
            .count();
        assert_eq!(chunk_divides, 2, "{kind}: one chunk mask per graph");
    }
    // Without temperature tuning the scale disappears.
    let mut off = tiny_json();
    off["attn_temperature_tuning"] = json!(false);
    let off = parse(&off).unwrap().with_context_capacity(16).unwrap();
    assert!(!emit_decode(&off, false).contains("stablehlo.log_plus_one"));
}

#[test]
fn out_of_scope_configs_are_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value), needle: &str| {
        let mut v = tiny_json();
        edit(&mut v);
        let err = parse(&v).expect_err(needle);
        assert!(err.contains(needle), "{needle}: {err}");
    };
    refused(&|v| v["floor_scale"] = json!(0), "floor_scale");
    refused(&|v| v["floor_scale"] = json!(-8), "floor_scale");
    refused(&|v| v["floor_scale"] = json!(1.5), "floor_scale");
    refused(
        &|v| v["attention_chunk_size"] = json!(0),
        "attention_chunk_size",
    );
    refused(
        &|v| v["attention_chunk_size"] = Value::Null,
        "attention_chunk_size = null",
    );
    refused(
        &|v| v["no_rope_layers"] = json!([1, 1, 0]),
        "no_rope_layers",
    );
    refused(
        &|v| v["no_rope_layers"] = json!([1, 1, 2, 0]),
        "no_rope_layers",
    );
    refused(
        &|v| v["layer_types"] = json!(["sliding_attention", "full_attention"]),
        "layer_types",
    );
    refused(
        &|v| v["layer_types"] = json!("chunked_attention"),
        "layer_types",
    );
    refused(
        &|v| v["layer_types"] = json!({"0": "full_attention"}),
        "must be an array",
    );
    for bad in [
        json!(0),
        json!(-4),
        json!(2.5),
        json!("4"),
        json!(1u64 << 31),
    ] {
        refused(
            &|v| v["no_rope_layer_interval"] = bad.clone(),
            "no_rope_layer_interval",
        );
    }
    refused(&|v| v["moe_layers"] = json!([7]), "moe_layers");
    refused(&|v| v["num_experts_per_tok"] = json!(5), "llama4 MoE");
    // A non-positive floor_scale is harmless when tuning is off.
    let mut off = tiny_json();
    off["attn_temperature_tuning"] = json!(false);
    off["floor_scale"] = json!(0);
    assert!(parse(&off).is_ok());
}

/// A config whose layers all attend fully (`attention_chunk_size = null`
/// with every layer NoPE) needs no chunk.
#[test]
fn a_null_chunk_is_fine_without_chunked_layers() {
    let mut v = tiny_json();
    v["attention_chunk_size"] = Value::Null;
    v["no_rope_layers"] = json!([0, 0, 0, 0]);
    let c = parse(&v).unwrap();
    assert_eq!(c.attn_window(), None);
    assert!((0..4).all(|li| c.layer_attn(li).kind == AttnKind::Full));
}
