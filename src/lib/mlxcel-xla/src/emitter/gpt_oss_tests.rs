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

//! gpt-oss on the shared attention core and MoE primitive (issue #4198): the
//! reader, the checkpoint names, the sink softmax and the clamped SwiGLU
//! against hand-computed values, and the graphs that refuse sinks.

use super::builder::{Builder, Ty, Val};
use super::config::{Config, ExpertAct, MoeScoring, RopeScaling};
use super::hlo_eval_tests::{Eval, Tensor};
use super::layer_attn::AttnKind;
use super::model::{
    ScoreLayoutForTests, attention_probs_for_tests, attn_softmax, consts_for_tests,
};
use super::{emit_decode, emit_decode_batched, emit_decode_ragged, emit_prefill};
use crate::weights::{QuantPart, weight_specs};

const TINY: &str = include_str!("../../assets/gpt-oss-tiny/config.json");
/// The same model at packable widths with an affine 4-bit bank.
const PACKED_TINY: &str = include_str!("../../assets/gpt-oss-packed-tiny/config.json");
/// The same widths with eight experts, top-4 routing and an mxfp4 bank.
const MXFP4_TINY: &str = include_str!("../../assets/gpt-oss-mxfp4-tiny/config.json");

fn tiny() -> Config {
    Config::from_json_str(TINY).unwrap_or_else(|e| panic!("gpt-oss-tiny parses: {e}"))
}

fn names(c: &Config) -> Vec<String> {
    weight_specs(c)
        .iter()
        .map(|s| s.tensor_name().to_string())
        .collect()
}

fn position(names: &[String], name: &str) -> usize {
    names
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("{name} in {names:?}"))
}

fn arg(idx: usize, shape: Vec<usize>) -> Val {
    Builder::arg(idx, Ty::f32(shape))
}

fn close(got: f32, want: f64, what: &str) {
    assert!(
        (f64::from(got) - want).abs() < 2e-6,
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn gpt_oss_reads_sinks_biases_window_and_clamped_experts() {
    let c = tiny();
    assert!(c.attn_sinks);
    assert!(
        c.qkv_bias && c.attn_o_bias,
        "attention_bias covers q/k/v and o"
    );
    assert!(!c.tie_word_embeddings);
    assert_eq!(c.sliding_window, Some(4));
    assert!(c.is_sliding_layer(0) && !c.is_sliding_layer(1));
    assert!(matches!(c.rope, RopeScaling::Yarn { .. }));
    let m = c.moe.as_ref().expect("gpt-oss is MoE");
    assert_eq!((m.n_experts, m.top_k, m.intermediate), (4, 2, 6));
    assert_eq!(m.scoring, MoeScoring::Softmax);
    assert!(m.norm_topk_prob && m.expert_bias && m.shared.is_none());
    assert_eq!(
        m.expert_act,
        ExpertAct::ClampedSwiGlu {
            limit: 7.0,
            alpha: mlxcel_model_spec::gpt_oss::SWIGLU_ALPHA,
        }
    );
    assert!(c.is_moe_layer(0) && c.is_moe_layer(1));
}

#[test]
fn gpt_oss_defaults_follow_the_reference() {
    // No layer_types: the alternating schedule; no swiglu_limit: 7.0; no
    // num_experts_per_tok: experts_per_token.
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("layer_types");
    o.remove("swiglu_limit");
    o.remove("num_experts_per_tok");
    let c = Config::from_json_str(&v.to_string()).unwrap();
    assert!(c.is_sliding_layer(0) && !c.is_sliding_layer(1));
    let m = c.moe.unwrap();
    assert_eq!(m.top_k, 2);
    assert!(matches!(m.expert_act, ExpertAct::ClampedSwiGlu { limit, .. } if limit == 7.0));
    // An all-full schedule needs no window.
    let full = TINY.replace("\"sliding_attention\"", "\"full_attention\"");
    let c = Config::from_json_str(&full).unwrap();
    assert_eq!(c.sliding_window, None);
}

#[test]
fn gpt_oss_refuses_what_the_primitives_do_not_compute() {
    use serde_json::json;
    let with = |key: &str, value: serde_json::Value| {
        let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
        v[key] = value;
        Config::from_json_str(&v.to_string()).unwrap_err()
    };
    let cases = [
        (
            with("layer_types", json!(["sliding_attention"])),
            "1 entries for 2 layers",
        ),
        (
            with("layer_types", json!(["sliding_attention", "chunked"])),
            "chunked",
        ),
        (with("swiglu_limit", json!(-1.0)), "swiglu_limit"),
        (with("swiglu_limit", json!(1e300)), "swiglu_limit"),
        (with("swiglu_limit", json!(1e-50)), "swiglu_limit"),
        (with("num_experts_per_tok", json!(5)), "experts-per-token"),
        (with("sliding_window", json!(0)), "sliding"),
    ];
    for (err, needle) in cases {
        assert!(err.contains(needle), "{needle:?} in {err}");
        assert!(!err.contains("#501"), "{err}");
    }
    // The superseded uniform batched decode keeps its own attention.
    let err = emit_decode_batched(&tiny(), 2, false).unwrap_err();
    assert!(err.contains("attention sinks"), "{err}");
}

/// A schedule that does not alternate is stored as a per-layer table. Its rows
/// emit exactly the graph the period-2 schedule emits when the kinds agree, so
/// the table changes only which layers are windowed.
#[test]
fn gpt_oss_reads_any_layer_types_schedule_into_the_table() {
    assert!(tiny().layer_attn_table.is_none(), "the released schedule");
    let json = TINY
        .replace("\"num_hidden_layers\": 2", "\"num_hidden_layers\": 3")
        .replace(
            "[\"sliding_attention\", \"full_attention\"]",
            "[\"full_attention\", \"sliding_attention\", \"sliding_attention\"]",
        );
    let c = Config::from_json_str(&json).unwrap_or_else(|e| panic!("parses: {e}"));
    assert_eq!(c.sliding_window, Some(4));
    let table = c.layer_attn_table.as_ref().expect("a stored table");
    let kinds: Vec<_> = table.iter().map(|row| (row.kind, row.window)).collect();
    assert_eq!(
        kinds,
        [
            (AttnKind::Full, None),
            (AttnKind::Sliding, Some(4)),
            (AttnKind::Sliding, Some(4)),
        ]
    );
    assert!(!c.table_flattens_cache(), "the cache keeps its row");

    // The same rows as a table and as the period-2 pattern: equal graphs.
    let pattern = tiny();
    let mut stored = pattern.clone();
    stored.layer_attn_table = Some(pattern.attn_table());
    stored.validate_layer_attn().expect("a valid table");
    assert_eq!(emit_prefill(&stored, false), emit_prefill(&pattern, false));
    assert_eq!(emit_decode(&stored, false), emit_decode(&pattern, false));
    assert_eq!(
        emit_decode_ragged(&stored, 2, false).unwrap(),
        emit_decode_ragged(&pattern, 2, false).unwrap()
    );
    // Swapping the kinds changes the graph.
    let table = stored.layer_attn_table.as_mut().expect("stored above");
    table.swap(0, 1);
    assert_ne!(emit_prefill(&stored, false), emit_prefill(&pattern, false));
}

#[test]
fn gpt_oss_names_its_checkpoint_tensors_in_arg_order() {
    let n = names(&tiny());
    for layer in 0..2 {
        let p = |s: &str| format!("model.layers.{layer}.{s}");
        let o_bias = position(&n, &p("self_attn.o_proj.bias"));
        let sinks = position(&n, &p("self_attn.sinks"));
        assert_eq!(sinks, o_bias + 1, "sinks follow the o_proj bias");
        let router = position(&n, &p("mlp.router.weight"));
        let down = position(&n, &p("mlp.experts.down_proj.weight"));
        assert!(router < position(&n, &p("mlp.experts.gate_proj.weight")));
        let biases: Vec<usize> = [
            "mlp.router.bias",
            "mlp.experts.gate_proj.bias",
            "mlp.experts.up_proj.bias",
            "mlp.experts.down_proj.bias",
        ]
        .iter()
        .map(|s| position(&n, &p(s)))
        .collect();
        assert_eq!(
            biases,
            (down + 1..down + 5).collect::<Vec<_>>(),
            "router and expert biases follow the bank"
        );
    }
    assert!(n.iter().any(|x| x == "lm_head.weight"));
    assert!(!n.iter().any(|x| x.contains("switch_mlp")));
}

#[test]
fn every_graph_kind_takes_the_sinks_and_expert_biases() {
    let c = tiny();
    let graphs = [
        ("prefill", emit_prefill(&c, false)),
        ("decode", emit_decode(&c, false)),
        ("ragged", emit_decode_ragged(&c, 2, false).unwrap()),
    ];
    for (kind, g) in graphs {
        for needle in [
            "['sinks']",
            "['moe_router_bias']",
            "['moe_gate_bias']",
            "['moe_up_bias']",
            "['moe_down_bias']",
        ] {
            assert_eq!(g.matches(needle).count(), 2, "{kind}: {needle} per layer");
        }
    }
}

/// `[1, 2, 3]` with sink 0: `p_j = e^{s_j} / (e + e^2 + e^3 + 1)`, the
/// sink absorbing `1 / 31.1929`; a sink of `-inf` restores the plain softmax.
#[test]
fn sink_softmax_matches_hand_values() {
    let c = tiny();
    let mut b = Builder::new();
    let k = consts_for_tests(&mut b, &c);
    let scores = arg(0, vec![4, 3]);
    let sinks = arg(1, vec![4]);
    let with = attention_probs_for_tests(
        &mut b,
        &c,
        &k,
        ScoreLayoutForTests::Single,
        &scores,
        Some(&sinks),
    );
    let without = attn_softmax(&mut b, &k, &scores, 1);
    let rows = [
        [1.0, 2.0, 3.0],
        [1.0, 2.0, 3.0],
        [0.5, 0.5, 0.5],
        [-2.0, 0.0, 40.0],
    ];
    let sink_vals = [0.0, f32::NEG_INFINITY, 3.0, 50.0];
    let mut ev = Eval::new(
        b.body(),
        vec![
            Tensor::new(vec![4, 3], rows.concat()),
            Tensor::new(vec![4], sink_vals.to_vec()),
        ],
    );
    let p = ev.get(&with.name).data;
    // Row 0: the literal values.
    close(p[0], 0.087_144_32, "e^1 / 31.1929");
    close(p[1], 0.236_882_8, "e^2 / 31.1929");
    close(p[2], 0.643_914_3, "e^3 / 31.1929");
    // Row 1: a -inf sink is the plain softmax.
    let plain = ev.get(&without.name).data;
    for j in 0..3 {
        close(p[3 + j], f64::from(plain[j]), "-inf sink");
    }
    // Row 2: three equal scores and a sink 2.5 above them.
    let want = 1.0 / (3.0 + (2.5f64).exp());
    for j in 0..3 {
        close(p[6 + j], want, "equal scores");
    }
    // Row 3: a sink above every score keeps the row finite.
    let denom = (-52f64).exp() + (-50f64).exp() + (-10f64).exp() + 1.0;
    close(p[11], (-10f64).exp() / denom, "large sink");
    assert!(p.iter().all(|x| x.is_finite()));
}

/// The ragged `[B, n_q, S]` and prefill `[n_kv, Lp, g, Lp]` layouts give
/// query head `h = kv * g + j` its own sink `sinks[h]`.
#[test]
fn sink_softmax_reads_each_heads_sink_in_every_layout() {
    let c = tiny();
    let (nq, nkv, g) = (c.n_q, c.n_kv, c.group());
    assert_eq!((nq, nkv, g), (4, 2, 2));
    let sinks = [0.0f32, 1.0, -1.0, 2.0];
    let reference = |row: &[f32], sink: f32| -> Vec<f64> {
        let m = row.iter().copied().fold(sink, f32::max) as f64;
        let e: Vec<f64> = row.iter().map(|&s| (f64::from(s) - m).exp()).collect();
        let d = e.iter().sum::<f64>() + (f64::from(sink) - m).exp();
        e.into_iter().map(|x| x / d).collect()
    };
    // Ragged: B = 2 rows, S = 3 keys.
    {
        let mut b = Builder::new();
        let k = consts_for_tests(&mut b, &c);
        let scores = arg(0, vec![2, nq, 3]);
        let s = arg(1, vec![nq]);
        let out = attention_probs_for_tests(
            &mut b,
            &c,
            &k,
            ScoreLayoutForTests::Ragged { bsz: 2 },
            &scores,
            Some(&s),
        );
        let data: Vec<f32> = (0..2 * nq * 3).map(|i| (i % 5) as f32 * 0.5).collect();
        let mut ev = Eval::new(
            b.body(),
            vec![
                Tensor::new(vec![2, nq, 3], data.clone()),
                Tensor::new(vec![nq], sinks.to_vec()),
            ],
        );
        let p = ev.get(&out.name).data;
        for row in 0..2 {
            for (h, &sink) in sinks.iter().enumerate().take(nq) {
                let at = (row * nq + h) * 3;
                let want = reference(&data[at..at + 3], sink);
                for j in 0..3 {
                    close(p[at + j], want[j], &format!("ragged row {row} head {h}"));
                }
            }
        }
    }
    // Prefill: Lp = 2, scores [n_kv, Lp, g, Lp].
    {
        let lp = 2;
        let mut b = Builder::new();
        let k = consts_for_tests(&mut b, &c);
        let scores = arg(0, vec![nkv, lp, g, lp]);
        let s = arg(1, vec![nq]);
        let out = attention_probs_for_tests(
            &mut b,
            &c,
            &k,
            ScoreLayoutForTests::Prefill { lp },
            &scores,
            Some(&s),
        );
        let data: Vec<f32> = (0..nkv * lp * g * lp).map(|i| i as f32 * 0.25).collect();
        let mut ev = Eval::new(
            b.body(),
            vec![
                Tensor::new(vec![nkv, lp, g, lp], data.clone()),
                Tensor::new(vec![nq], sinks.to_vec()),
            ],
        );
        let p = ev.get(&out.name).data;
        for kv in 0..nkv {
            for t in 0..lp {
                for j in 0..g {
                    let at = ((kv * lp + t) * g + j) * lp;
                    let want = reference(&data[at..at + lp], sinks[kv * g + j]);
                    for q in 0..lp {
                        close(p[at + q], want[q], &format!("prefill kv {kv} t {t} j {j}"));
                    }
                }
            }
        }
    }
}

/// The emitted clamped SwiGLU against hand values and the spec crate's
/// scalar reference: inside the clamp, the gate clamped from above only, and
/// `up` clamped on both sides.
#[test]
fn clamped_swiglu_matches_hand_values() {
    use mlxcel_model_spec::gpt_oss::{DEFAULT_SWIGLU_LIMIT, SWIGLU_ALPHA, clamped_swiglu};
    let c = tiny();
    let mut b = Builder::new();
    let k = consts_for_tests(&mut b, &c);
    let gate = arg(0, vec![5]);
    let up = arg(1, vec![5]);
    let out =
        super::moe::clamped_swiglu(&mut b, &k, &gate, &up, DEFAULT_SWIGLU_LIMIT, SWIGLU_ALPHA);
    let g = [1.0f32, 10.0, -20.0, 1.0, 0.0];
    let u = [0.5f32, 9.0, 1.0, -9.0, 3.0];
    let mut ev = Eval::new(
        b.body(),
        vec![
            Tensor::new(vec![5], g.to_vec()),
            Tensor::new(vec![5], u.to_vec()),
        ],
    );
    let p = ev.get(&out.name).data;
    let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
    close(p[0], 1.5 * sig(1.702), "gate 1, up 0.5");
    assert!((p[0] - 1.268_69).abs() < 1e-4, "{}", p[0]);
    close(p[1], 7.0 * sig(1.702 * 7.0) * 8.0, "gate and up clamp to 7");
    assert!(p[2].abs() < 1e-12, "a very negative gate is not clamped");
    close(p[3], -6.0 * sig(1.702), "up clamps to -7");
    close(p[4], 0.0, "zero gate");
    for i in 0..5 {
        let want = clamped_swiglu(g[i], u[i], DEFAULT_SWIGLU_LIMIT, SWIGLU_ALPHA);
        assert!((p[i] - want).abs() <= 1e-6 * want.abs().max(1.0), "{i}");
    }
}

/// An affine-quantized bank stays packed (gpt-oss-120b-4bit): the expert
/// biases are gathered by expert id on the decode graphs and sliced per
/// chunk on prefill, beside the packed weights.
#[test]
fn packed_bank_adds_the_expert_biases_in_both_dispatches() {
    let mut c = Config::from_json_str(PACKED_TINY).unwrap();
    assert!(c.supports_packed_experts());
    c.packed_experts = true;
    let bias = "tensor<4x64xf32>";
    let decode = emit_decode(&c, false);
    let ragged = emit_decode_ragged(&c, 2, false).unwrap();
    for (kind, g) in [("decode", &decode), ("ragged", &ragged)] {
        let gathers = g
            .lines()
            .filter(|l| l.contains("stablehlo.gather") && l.contains(&format!("({bias}")))
            .count();
        // gate, up and down biases (all [4, 64] here) in each of two layers.
        assert_eq!(gathers, 6, "{kind}: bias rows gathered by expert id");
    }
    let prefill = emit_prefill(&c, false);
    let slices = prefill
        .lines()
        .filter(|l| l.contains("stablehlo.slice") && l.contains(&format!("({bias})")))
        .count();
    assert!(slices >= 6, "prefill slices the bias per chunk: {slices}");
}

/// [`MXFP4_TINY`] with its bank packed, as the loader records it.
fn packed_mxfp4() -> Config {
    let mut c = Config::from_json_str(MXFP4_TINY).unwrap();
    assert!(c.supports_packed_experts() && !c.supports_packed_quant());
    c.declare_packed_experts(true);
    c
}

/// An mxfp4 bank stays packed without biases (issue #4249): the decode graphs
/// gather the rows of the `top_k` routed experts only, the prefill graph walks
/// the bank in slices, and each projection takes two args where the affine one
/// takes three.
#[test]
fn packed_mxfp4_decode_gathers_only_the_routed_experts() {
    let c = packed_mxfp4();
    let (experts, top_k) = {
        let m = c.moe.as_ref().unwrap();
        (m.n_experts, m.top_k)
    };
    assert_eq!((experts, top_k), (8, 4));
    // 64 rows of 64 columns: 8 words and 2 groups of 32 per row.
    let (words, groups) = (64 * 8, 64 * 2);
    // Results of the gathers over a packed operand, `(rows, columns)`.
    let gathered = |g: &str, elt: &str| -> Vec<(usize, usize)> {
        g.lines()
            .filter(|l| l.contains("\"stablehlo.gather\"") && l.contains(&format!("x{elt}>,")))
            .map(|l| {
                let ty = l.rsplit_once("tensor<").unwrap().1;
                let mut dims = ty.split('x').map(|d| d.parse().ok());
                (dims.next().unwrap().unwrap(), dims.next().unwrap().unwrap())
            })
            .collect()
    };
    // Three rows gather 12 experts, a count no bank dimension shares.
    let ragged_rows = 3;
    let decode = emit_decode(&c, false);
    let ragged = emit_decode_ragged(&c, ragged_rows, false).unwrap();
    for (kind, g, n) in [("decode", &decode, 1), ("ragged", &ragged, ragged_rows)] {
        // gate, up and down in each of two layers.
        assert_eq!(gathered(g, "ui32"), vec![(n * top_k, words); 6], "{kind}");
        assert_eq!(gathered(g, "ui8"), vec![(n * top_k, groups); 6], "{kind}");
        assert!(
            !g.contains("8x64x64xf32"),
            "{kind} never holds the f32 bank"
        );
    }
    let prefill = emit_prefill(&c, false);
    assert!(gathered(&prefill, "ui32").is_empty() && gathered(&prefill, "ui8").is_empty());
    for g in [&decode, &ragged, &prefill] {
        assert!(!g.contains(".biases"), "mxfp4 has no biases");
        assert_eq!(
            g.matches("tensor<256x1xf32>\n").count(),
            1,
            "one scale table"
        );
        assert_eq!(g.matches(".scales\")").count(), 6);
        assert!(g.contains(&format!(
            "tensor<8x{words}xui32> loc(\"params['layers'][0]['moe_up']"
        )));
        assert!(g.contains(&format!(
            "tensor<8x{groups}xui8> loc(\"params['layers'][0]['moe_up']"
        )));
    }
    // The loader uploads the same args in the same order.
    let parts: Vec<(String, QuantPart)> = weight_specs(&c)
        .iter()
        .filter_map(|s| s.quant_raw_part().map(|(n, p)| (n.to_string(), p)))
        .collect();
    let want: Vec<(String, QuantPart)> = (0..2)
        .flat_map(|layer| ["gate_proj", "up_proj", "down_proj"].map(|proj| (layer, proj)))
        .flat_map(|(layer, proj)| {
            let stem = format!("model.layers.{layer}.mlp.experts.{proj}");
            [
                (format!("{stem}.weight"), QuantPart::Packed),
                (format!("{stem}.scales"), QuantPart::Scales),
            ]
        })
        .collect();
    assert_eq!(parts, want);
}

/// The packed mxfp4 bank computes the clamped SwiGLU experts of the bank the
/// host decoder dequantizes, on both dispatches (issue #4249).
#[test]
fn packed_mxfp4_experts_match_a_host_reference() {
    use super::moe::{MoeBiasW, MoeDispatch, MoeLayerW, StoredWeight};
    use super::moe_packed::{PackedFormat, PackedParts, PackedProj, routed_experts};
    use super::moe_routing::Route;
    use crate::weights_block_float::dequantize_block_float_stacked;
    use mlxcel_model_spec::gpt_oss::{SWIGLU_ALPHA, clamped_swiglu};

    let c = packed_mxfp4();
    let moe = c.moe.as_ref().unwrap();
    // Three tokens, the bank's eight experts, and square 64-wide projections.
    let (n, e, w) = (3usize, moe.n_experts, 64usize);
    let mut state = 0x9E37_79B9_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let mut b = Builder::new();
    let k = consts_for_tests(&mut b, &c);
    let mut args: Vec<Tensor> = Vec::new();
    let mut take = |t: Tensor, elt: &'static str| {
        let v = Builder::arg(args.len(), Ty::new(t.shape.clone(), elt));
        args.push(t);
        v
    };
    // The gate, up and down banks: random codes under scales near 2^-7, and
    // the same bytes through the loader's decoder.
    let spec = c.quantization.as_ref().unwrap().packed_spec();
    let mut host: Vec<Vec<f32>> = Vec::new();
    let mut bank = || {
        let words: Vec<u32> = (0..e * w * w / 8).map(|_| next()).collect();
        let scales: Vec<u8> = (0..e * w * w / 32)
            .map(|_| 118 + (next() % 6) as u8)
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let dense = dequantize_block_float_stacked(&bytes, &scales, e, w, w / 8, spec, None);
        host.push(dense.unwrap());
        let scales = scales.iter().map(|&s| f32::from(s)).collect();
        StoredWeight::Packed(PackedProj {
            parts: PackedParts {
                packed: take(Tensor::from_u32(vec![e, w * w / 8], &words), "ui32"),
                scales: take(Tensor::new(vec![e, w * w / 32], scales), "ui8"),
                format: PackedFormat::Mxfp4,
            },
            experts: Some(e),
            out: w,
            in_: w,
            bits: spec.bits,
            group_size: spec.group_size,
        })
    };
    let (gate, up, down) = (bank(), bank(), bank());
    let ramp = |len: usize, step: f32| -> Vec<f32> {
        (0..len).map(|i| ((i % 17) as f32 - 8.0) * step).collect()
    };
    let bias = [0.02, 0.03, 0.05].map(|step| ramp(e * w, step));
    let hidden = ramp(n * w, 0.125);
    let picks = [[5usize, 0, 7, 2], [1, 6, 3, 4], [7, 5, 1, 0]];
    let weights = [
        [0.5f32, 0.25, 0.125, 0.125],
        [0.4, 0.3, 0.2, 0.1],
        [0.7, 0.1, 0.1, 0.1],
    ];
    let hn = take(Tensor::new(vec![n, w], hidden.clone()), "f32");
    let mut stacked = |i: usize| take(Tensor::new(vec![e, w], bias[i].clone()), "f32");
    let (gate_bias, up_bias, down_bias) = (stacked(0), stacked(1), stacked(2));
    let column = |j: usize| (0..n).map(move |t| (t, j));
    let mut route = Route {
        idx: Vec::new(),
        onehots: Vec::new(),
        weights: Vec::new(),
        zeros: None,
    };
    for j in 0..moe.top_k {
        let ids = column(j).map(|(t, j)| picks[t][j] as f32).collect();
        route.idx.push(take(Tensor::new(vec![n], ids), "i32"));
        let hot = (0..n * e).map(|i| f32::from(picks[i / e][j] == i % e));
        let hot = Tensor::new(vec![n, e], hot.collect());
        route.onehots.push(take(hot, "i1"));
        let share = column(j).map(|(t, j)| weights[t][j]).collect();
        route.weights.push(take(Tensor::new(vec![n], share), "f32"));
    }
    let layer = MoeLayerW {
        router: hn.clone(),
        correction_bias: None,
        w_gate: Some(gate),
        w_up: up,
        w_down: down,
        shared: None,
        bias: Some(MoeBiasW {
            router: hn.clone(),
            gate: Some(gate_bias),
            up: up_bias,
            down: down_bias,
        }),
        router_scale: None,
        per_expert_scale: None,
        parallel_norms: None,
    };

    let project = |p: usize, x: &[f32], expert: usize| -> Vec<f32> {
        (0..w)
            .map(|row| {
                let at = (expert * w + row) * w;
                let dot: f32 = (0..w).map(|i| host[p][at + i] * x[i]).sum();
                dot + bias[p][expert * w + row]
            })
            .collect()
    };
    let mut want = vec![0f32; n * w];
    for t in 0..n {
        for j in 0..moe.top_k {
            let x = &hidden[t * w..][..w];
            let (g, u) = (project(0, x, picks[t][j]), project(1, x, picks[t][j]));
            let act: Vec<f32> = g
                .iter()
                .zip(&u)
                .map(|(&g, &u)| clamped_swiglu(g, u, 7.0, SWIGLU_ALPHA))
                .collect();
            for (i, y) in project(2, &act, picks[t][j]).iter().enumerate() {
                want[t * w + i] += weights[t][j] * y;
            }
        }
    }
    assert!(want.iter().any(|v| v.abs() > 0.5), "a real output");
    for dispatch in [
        MoeDispatch::Decode,
        MoeDispatch::Prefill { chunk: Some(3) },
        MoeDispatch::Prefill { chunk: Some(e) },
    ] {
        let out = routed_experts(&mut b, moe, &layer, &k, &hn, &route, n, w, dispatch);
        let got = Eval::new(b.body(), args.clone()).get(&out.name);
        assert_eq!(got.shape, [n, w]);
        for (i, (g, r)) in got.data.iter().zip(&want).enumerate() {
            // The sums run in different orders.
            let close = (g - r).abs() <= 1e-4 * r.abs().max(1.0);
            assert!(close, "{dispatch:?} at {i}: {g}, want {r}");
        }
    }
}
