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

use super::config::{Block, FfnKind, MixerKind, parse_pattern};
use super::*;
use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::utils::array_to_vec_f32;
use serde_json::{Value, json};

/// The released slot pattern.
const NANO: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

fn values(a: &MlxArray) -> Vec<f32> {
    let a = astype(a, dtype::FLOAT32);
    let n: i32 = mlxcel_core::array_shape(&a).iter().product();
    array_to_vec_f32(&mlxcel_core::reshape(&a, &[n]))
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{what}[{i}]: {g} vs {w}"
        );
    }
}

/// Reproducible values in `(-scale, scale)`, different per name.
fn noise(name: &str, shape: &[i32], scale: f32) -> UniquePtr<MlxArray> {
    let mut s = name.bytes().fold(0x9e37_79b9_7f4a_7c15_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    let n: i32 = shape.iter().product();
    let data: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        })
        .collect();
    mlxcel_core::from_slice_f32(&data, shape)
}

const HIDDEN: i32 = 8;
const STREAMS: i32 = 3;

/// Five blocks: dense GDP, bare GDP, MoE attention, MoE GDP, bare attention.
fn config(topk: usize) -> Value {
    json!({
        "model_type": "mistral_large5",
        "text_config": {
            "model_type": "mistral_large5",
            "vocab_size": 16, "hidden_size": HIDDEN, "num_hidden_layers": 5,
            "intermediate_size": 12, "rms_norm_eps": 1e-5, "tie_word_embeddings": false,
            "activation_tanh_clamp_scale": 2.0, "hybrid_layer_pattern": "M-M*EME*",
            "num_residual_streams": STREAMS, "wide_residual_max_forget": 0.1,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "linear_key_head_dim": 4, "linear_value_head_dim": 2,
            "linear_conv_kernel_dim": 4, "linear_num_householder": 3,
            "linear_decay_lower_bound": null,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "v_head_dim": 6,
            "index_topk": topk, "index_n_heads": 4, "index_head_dim": 3, "indexer_norm_eps": 1e-6,
            "n_routed_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 6,
            "moe_latent_size": 4, "n_shared_experts": 1, "routed_scaling_factor": 3.16,
            "use_load_balancing_bias": true, "router_bias_space": "score",
            "scoring_func": "sigmoid", "norm_topk_prob": true, "eos_token_id": 2
        }
    })
}

fn parsed(config: &Value) -> Mistral5Config {
    serde_json::from_value(config.clone()).expect("config parses")
}

fn weights() -> WeightMap {
    let mut w = WeightMap::new();
    let mut put = |name: String, shape: &[i32], scale: f32| {
        let t = noise(&name, shape, scale);
        w.insert(name, t);
    };
    let m = PREFIX;
    put(format!("{m}.embed_tokens.weight"), &[16, HIDDEN], 1.0);
    put(format!("{m}.norm.weight"), &[HIDDEN], 1.0);
    put(
        format!("{m}.wide_residual_readout.read_logit"),
        &[STREAMS],
        1.0,
    );
    put(format!("{LM_HEAD}.weight"), &[16, HIDDEN], 1.0);
    for (i, block) in parse_pattern("M-M*EME*").unwrap().iter().enumerate() {
        let p = format!("{m}.layers.{i}");
        let a = format!("{p}.self_attn");
        put(format!("{p}.input_layernorm.weight"), &[HIDDEN], 1.0);
        let mut wide = |branch: &str| {
            for leaf in ["read_logit", "write_logit", "retention_logit"] {
                put(format!("{p}.{branch}.{leaf}"), &[STREAMS], 2.0);
            }
        };
        wide("attention_wide_residual");
        if block.ffn != FfnKind::None {
            wide("ffn_wide_residual");
            put(
                format!("{p}.post_attention_layernorm.weight"),
                &[HIDDEN],
                1.0,
            );
        }
        match block.mixer {
            // q 8, k 24, v 12, gate 4.
            MixerKind::Gdp => {
                put(format!("{a}.wqkv_gate.weight"), &[48, HIDDEN], 0.8);
                put(format!("{a}.w_decay_beta.weight"), &[8, HIDDEN], 0.8);
                put(format!("{a}.conv1d.weight"), &[44, 4, 1], 0.8);
                put(format!("{a}.A_log"), &[2], 1.0);
                put(format!("{a}.dt_bias"), &[2], 1.0);
                put(format!("{a}.o_norm.weight"), &[4], 1.0);
                put(format!("{a}.o_proj.weight"), &[HIDDEN, 4], 0.8);
            }
            MixerKind::Attention => {
                put(format!("{a}.qkv_proj.weight"), &[8 + 4 + 6, HIDDEN], 1.0);
                put(format!("{a}.o_proj.weight"), &[HIDDEN, 12], 1.0);
                for (norm, width) in [("q_input_norm", HIDDEN), ("k_norm", 3)] {
                    put(format!("{a}.indexer.{norm}.weight"), &[width], 1.0);
                    put(format!("{a}.indexer.{norm}.bias"), &[width], 0.5);
                }
                put(format!("{a}.indexer.wq_b.weight"), &[12, HIDDEN], 1.0);
                put(format!("{a}.indexer.wk.weight"), &[3, HIDDEN], 1.0);
                put(
                    format!("{a}.indexer.weights_proj.weight"),
                    &[4, HIDDEN],
                    1.0,
                );
            }
        }
        let f = format!("{p}.mlp");
        match block.ffn {
            FfnKind::None => {}
            FfnKind::Dense => {
                put(format!("{f}.w1.weight"), &[12, HIDDEN], 1.0);
                put(format!("{f}.w2.weight"), &[HIDDEN, 12], 0.5);
            }
            FfnKind::Moe => {
                put(
                    format!("{f}.shortcut_wide_residual.read_logit"),
                    &[STREAMS],
                    2.0,
                );
                put(format!("{f}.shortcut_norm.weight"), &[HIDDEN], 1.0);
                put(format!("{f}.gate.weight"), &[4, HIDDEN], 1.0);
                put(format!("{f}.router_biases"), &[4], 0.2);
                put(
                    format!("{f}.routed_expert_down_proj.weight"),
                    &[4, HIDDEN],
                    1.0,
                );
                put(format!("{f}.routed_expert_norm.weight"), &[4], 1.0);
                put(
                    format!("{f}.routed_expert_up_proj.weight"),
                    &[HIDDEN, 4],
                    0.5,
                );
                put(format!("{f}.switch_mlp.w1.weight"), &[4, 6, 4], 1.0);
                put(format!("{f}.switch_mlp.w2.weight"), &[4, 4, 6], 1.0);
                put(format!("{f}.shared_experts.w1.weight"), &[6, HIDDEN], 1.0);
                put(format!("{f}.shared_experts.w2.weight"), &[HIDDEN, 6], 0.5);
            }
        }
    }
    w
}

fn model(topk: usize) -> Mistral5Model {
    Mistral5Model::from_weights(&mut weights(), &parsed(&config(topk))).expect("model builds")
}

fn ids(rows: &[&[i32]]) -> UniquePtr<MlxArray> {
    let flat: Vec<i32> = rows.concat();
    mlxcel_core::from_slice_i32(&flat, &[rows.len() as i32, rows[0].len() as i32])
}

fn step(m: &Mistral5Model, tokens: &[i32], state: &mut [LayerState]) -> Vec<f32> {
    let out = m
        .forward_layer_state(&LayerStateForward::tokens(&ids(&[tokens])), &mut [state])
        .expect("forward runs");
    values(&out)
}

#[test]
fn released_pattern_is_forty_blocks() {
    let blocks = parse_pattern(NANO).unwrap();
    let count = |f: &dyn Fn(&Block) -> bool| blocks.iter().filter(|b| f(b)).count();
    assert_eq!(blocks.len(), 40);
    assert_eq!(count(&|b| b.mixer == MixerKind::Gdp), 32);
    assert_eq!(count(&|b| b.mixer == MixerKind::Attention), 8);
    assert_eq!(count(&|b| b.ffn == FfnKind::Moe), 28);
    assert_eq!(count(&|b| b.ffn == FfnKind::Dense), 4);
    assert_eq!(count(&|b| b.ffn == FfnKind::None), 8);
}

#[test]
fn bad_patterns_and_settings_fail_at_parse() {
    assert!(parse_pattern("-M").unwrap_err().contains("no mixer"));
    assert!(parse_pattern("M-E").unwrap_err().contains("no mixer"));
    assert!(
        parse_pattern("MX")
            .unwrap_err()
            .contains("unknown slot 'X'")
    );
    for (key, value, want) in [
        ("rope_theta", json!(10000.0), "positional"),
        ("num_hidden_layers", json!(6), "num_hidden_layers"),
        ("num_experts_per_tok", json!(5), "num_experts_per_tok"),
        ("router_bias_space", json!("weights"), "router_bias_space"),
        (
            "ffn_layer_types",
            json!(["moe", "none", "moe", "moe", "none"]),
            "ffn_layer_types[0]",
        ),
        (
            "index_topk_pattern",
            json!(["D", "D", "S", "D", "F"]),
            "index_topk_pattern[2]",
        ),
    ] {
        let mut c = config(4);
        c["text_config"][key] = value;
        let err = parsed(&c).text_config.validate().unwrap_err();
        assert!(err.contains(want), "{key}: {err}");
    }
}

#[test]
fn quantization_overrides_are_per_module() {
    let mut c = config(4);
    let experts = format!("{PREFIX}.layers.2.mlp.switch_mlp.w1");
    let gdp = format!("{PREFIX}.layers.0.self_attn.o_proj");
    c["quantization"] = json!({
        "group_size": 64, "bits": 4, "mode": "affine",
        experts.clone(): {"group_size": 32, "bits": 4, "mode": "mxfp4"},
        gdp.clone(): {"group_size": 64, "bits": 8},
    });
    let c = parsed(&c);
    assert_eq!(c.quant(&experts).unwrap(), (32, 4, "mxfp4".into()));
    assert_eq!(c.quant(&gdp).unwrap(), (64, 8, "affine".into()));
    assert_eq!(c.quant("other").unwrap(), (64, 4, "affine".into()));
}

#[test]
fn other_layouts_are_refused_by_name() {
    let names =
        |list: &'static [&'static str]| move |f: &str| Ok(list.iter().any(|name| name.contains(f)));
    let omlx: &[&str] = &["language_model.model.layers.0.self_attn.wqkv_gate.weight"];
    layout::check(&config(4), names(omlx)).expect("the oMLX layout loads");

    let with = |f: &dyn Fn(&mut Value)| {
        let mut c = config(4);
        f(&mut c);
        c
    };
    let cases: [(Value, &'static [&'static str], &str); 7] = [
        (
            with(&|c| c["text_config"]["model_type"] = json!("mistral_large5_text")),
            &["language_model.model.layers.0.attn_read_logit"],
            "mistral_large5_text layout",
        ),
        (
            json!({"model_type": "mistral_large5", "hidden_size": 3072}),
            &["model.layers.3.mlp.experts.w1.weight"],
            "flat mistral_large5 layout",
        ),
        (
            json!({"model_type": "nemochonk"}),
            &["model.layers.0.linear_attn.q_proj.weight"],
            "slot-numbered layout",
        ),
        (
            json!({"model_type": "nemochonk"}),
            &["layers.0.attention.wq.weight"],
            "pre-stacked consolidated layout",
        ),
        (
            json!({"model_type": "mistral5", "text_config": {"model_type": "mistral5"}}),
            &["language_model.model.layers.0.attention.qkv.weight"],
            "mlx-vlm mistral5 layout",
        ),
        (
            with(&|c| c["quantization_config"] = json!({"quant_method": "exl3"})),
            omlx,
            "\"exl3\"",
        ),
        (
            config(4),
            &["something.else"],
            "no language_model.model.layers.0.self_attn.wqkv_gate",
        ),
    ];
    for (config, tensors, want) in cases {
        let err = layout::check(&config, names(tensors)).unwrap_err();
        assert!(err.contains(want), "{want}: {err}");
        assert!(err.contains("supported: the oMLX"), "{err}");
    }
}

#[test]
fn a_bad_tensor_is_named_with_its_expected_shape() {
    let key = format!("{PREFIX}.layers.0.self_attn.dt_bias");
    let mut w = weights();
    w.remove(&key);
    let err = Mistral5Model::from_weights(&mut w, &parsed(&config(4)))
        .err()
        .unwrap();
    assert!(err.contains(&key) && err.contains("[2]"), "{err}");
    w = weights();
    w.insert(key.clone(), noise("x", &[3], 1.0));
    let err = Mistral5Model::from_weights(&mut w, &parsed(&config(4)))
        .err()
        .unwrap();
    assert!(err.contains(&key) && err.contains("[3]"), "{err}");
}

#[test]
fn image_and_mtp_tensors_are_ignored() {
    let mut w = weights();
    w.insert(
        "vision_tower.patch_conv.weight".into(),
        noise("v", &[2], 1.0),
    );
    w.insert(
        "language_model.mtp.norm.weight".into(),
        noise("m", &[2], 1.0),
    );
    Mistral5Model::from_weights(&mut w, &parsed(&config(4))).expect("model builds");
    assert!(
        !w.keys()
            .any(|k| k.contains("vision_tower") || k.contains(".mtp."))
    );
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn residual_read_and_write_match_hand_computed_values() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let mut c = config(4);
    c["text_config"]["hidden_size"] = json!(2);
    let c = parsed(&c);
    let (read, write, keep) = ([0.5, -1.0, 2.0], [1.0, 0.0, -0.5], [3.0, -2.0, 0.25]);
    let mut w = WeightMap::new();
    for (leaf, v) in [
        ("read_logit", read),
        ("write_logit", write),
        ("retention_logit", keep),
    ] {
        w.insert(format!("r.{leaf}"), mlxcel_core::from_slice_f32(&v, &[3]));
    }
    let conn = Connection::load(
        &Loader {
            weights: &w,
            config: &c,
        },
        "r",
    )
    .unwrap();
    let s = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let u = [10.0, -10.0];
    let streams = mlxcel_core::from_slice_f32(&s, &[1, 1, 3, 2]);
    let want: Vec<f32> = (0..2)
        .map(|d| (0..3).map(|i| sig(read[i]) * s[i * 2 + d]).sum())
        .collect();
    assert_close(&values(&conn.read(&streams)), &want, 1e-6, "read");
    let want: Vec<f32> = (0..6)
        .map(|j| {
            let i = j / 2;
            s[j] * (1.0 - 0.1 * sig(-keep[i])) + u[j % 2] * 2.0 * sig(write[i])
        })
        .collect();
    let out = conn.write(&streams, &mlxcel_core::from_slice_f32(&u, &[1, 1, 2]));
    assert_close(&values(&out), &want, 1e-6, "write");
}

#[test]
fn router_bias_moves_the_selection_and_not_the_weights() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let c = parsed(&config(4));
    let logits = [2.0, 1.0, 0.0, -1.0];
    let select = |bias: [f32; 4]| {
        let router = moe::Router::new(
            &c.text_config,
            Some(mlxcel_core::from_slice_f32(&bias, &[4])),
        );
        let (idx, w) = router.select(&mlxcel_core::from_slice_f32(&logits, &[1, 4]));
        let mut pairs: Vec<(i32, f32)> = values(&idx)
            .iter()
            .map(|i| *i as i32)
            .zip(values(&w))
            .collect();
        pairs.sort_by_key(|p| p.0);
        pairs
    };
    let weight =
        |i: usize, other: usize| 3.16 * sig(logits[i]) / (sig(logits[i]) + sig(logits[other]));
    for (bias, pair) in [([0.0; 4], [0, 1]), ([0.0, 0.0, 0.0, 5.0], [0, 3])] {
        let got = select(bias);
        assert_eq!(got.iter().map(|p| p.0 as usize).collect::<Vec<_>>(), pair);
        let want = [weight(pair[0], pair[1]), weight(pair[1], pair[0])];
        assert_close(
            &got.iter().map(|p| p.1).collect::<Vec<_>>(),
            &want,
            1e-5,
            "weights",
        );
    }
}

#[test]
fn the_moe_shortcut_reads_the_streams_before_the_mixer_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let m = model(64);
    let block = &m.blocks[3];
    let (
        Mixer::Gdp(gdp),
        Ffn::Moe {
            moe,
            norm,
            streams,
            shortcut,
            shortcut_norm,
        },
    ) = (&block.mixer, &block.ffn)
    else {
        panic!("block 3 is a GDP block with an MoE");
    };
    let s = noise("streams", &[1, 4, STREAMS, HIDDEN], 1.0);
    let mut state = m.fresh_state();
    let got = values(&block.forward(&s, &mut [&mut state[3]]));

    let y = gdp.forward(
        &block.norm.forward(&block.streams.read(&s)),
        &mut crate::models::gated_delta::GatedDeltaCache::new(),
    );
    let s1 = block.streams.write(&s, &y);
    let with_shortcut_from = |from: &MlxArray| {
        let routed = shortcut_norm.forward(&shortcut.read(from));
        let x = norm.forward(&streams.read(&s1));
        values(&streams.write(&s1, &moe.forward(&x, &routed)))
    };
    assert_close(&got, &with_shortcut_from(&s), 1e-6, "pre-mixer shortcut");
    let after = with_shortcut_from(&s1);
    let gap = got
        .iter()
        .zip(&after)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(gap > 1e-3, "the two readings must differ here: {gap}");
}

/// The GDP layer in scalar arithmetic, from the definition.
fn gdp_reference(w: &WeightMap, p: &str, x: &[f32], l: usize) -> Vec<f32> {
    let get = |leaf: &str| values(&w[&format!("{p}.{leaf}")]);
    let hid = HIDDEN as usize;
    let matvec = |m: &[f32], v: &[f32]| -> Vec<f32> {
        m.chunks(v.len())
            .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
            .collect()
    };
    let silu = |v: f32| v * sig(v);
    let l2 = |v: &[f32]| -> Vec<f32> {
        let n = (v.iter().map(|a| a * a).sum::<f32>() + 1e-6).sqrt();
        v.iter().map(|a| a / n).collect()
    };
    let (h, r, dk, dv) = (2, 3, 4, 2);
    let channels = h * dk + h * r * (dk + dv);
    let (proj, db_w, conv) = (
        get("wqkv_gate.weight"),
        get("w_decay_beta.weight"),
        get("conv1d.weight"),
    );
    let (a_log, dt_bias) = (get("A_log"), get("dt_bias"));
    let (o_norm, o_proj) = (get("o_norm.weight"), get("o_proj.weight"));
    let raw: Vec<Vec<f32>> = (0..l)
        .map(|t| matvec(&proj, &x[t * hid..(t + 1) * hid]))
        .collect();
    let mut state = vec![0.0f32; h * dv * dk];
    let mut out = Vec::new();
    for t in 0..l {
        let mixed: Vec<f32> = (0..channels)
            .map(|c| {
                let sum = (0..4)
                    .filter(|i| t + i >= 3)
                    .map(|i| raw[t + i - 3][c] * conv[c * 4 + i])
                    .sum();
                silu(sum)
            })
            .collect();
        let db = matvec(&db_w, &x[t * hid..(t + 1) * hid]);
        let mut y = vec![0.0f32; h * dv];
        for head in 0..h {
            let q = l2(&mixed[head * dk..(head + 1) * dk]);
            let g = (-(a_log[head].exp()) * (1.0 + (db[head] + dt_bias[head]).exp()).ln()).exp();
            let s = &mut state[head * dv * dk..(head + 1) * dv * dk];
            s.iter_mut().for_each(|v| *v *= g);
            for step in 0..r {
                let at = h * dk + (head * r + step) * dk;
                let k = l2(&mixed[at..at + dk]);
                let v = &mixed[h * dk + h * r * dk + (head * r + step) * dv..][..dv];
                let beta = sig(db[h + head * r + step]);
                for row in 0..dv {
                    let pred: f32 = (0..dk).map(|d| s[row * dk + d] * k[d]).sum();
                    for d in 0..dk {
                        s[row * dk + d] += beta * (v[row] - pred) * k[d];
                    }
                }
            }
            for row in 0..dv {
                let dot: f32 = (0..dk).map(|d| s[row * dk + d] * q[d]).sum();
                let gate = silu(raw[t][channels + head * dv + row]);
                y[head * dv + row] = dot * (dk as f32).powf(-0.5) * gate;
            }
            let part = &mut y[head * dv..(head + 1) * dv];
            let rms = (part.iter().map(|v| v * v).sum::<f32>() / dv as f32 + 1e-5).sqrt();
            for (row, v) in part.iter_mut().enumerate() {
                *v = *v / rms * o_norm[head * dv + row];
            }
        }
        out.extend(matvec(&o_proj, &y));
    }
    out
}

#[test]
fn gdp_matches_a_scalar_reference_in_one_pass_and_in_chunks() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (w, c) = (weights(), parsed(&config(4)));
    let p = format!("{PREFIX}.layers.0.self_attn");
    let layer = gdp::Gdp::load(
        &Loader {
            weights: &w,
            config: &c,
        },
        &p,
    )
    .unwrap();
    let l = 7;
    let x = noise("gdp-x", &[1, l, HIDDEN], 1.0);
    let want = gdp_reference(&w, &p, &values(&x), l as usize);
    for cuts in [vec![0, l], vec![0, 2, 3, l], (0..=l).collect::<Vec<_>>()] {
        let mut cache = crate::models::gated_delta::GatedDeltaCache::new();
        let got: Vec<f32> = cuts
            .windows(2)
            .flat_map(|c| {
                let part = mlxcel_core::utils::slice_axis(&x, 1, c[0], c[1]);
                values(&layer.forward(&part, &mut cache))
            })
            .collect();
        assert_close(&got, &want, 2e-4, &format!("gdp {cuts:?}"));
        assert_eq!(cache.offset, l);
    }
}

#[test]
fn decay_lower_bound_floors_the_log_gate() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (w, mut c) = (weights(), config(4));
    let p = format!("{PREFIX}.layers.0.self_attn");
    let x = noise("gdp-x", &[1, 7, HIDDEN], 1.0);
    let run = |c: &Value| {
        let c = parsed(c);
        let layer = gdp::Gdp::load(
            &Loader {
                weights: &w,
                config: &c,
            },
            &p,
        )
        .unwrap();
        values(&layer.forward(&x, &mut crate::models::gated_delta::GatedDeltaCache::new()))
    };
    let free = run(&c);
    c["text_config"]["linear_decay_lower_bound"] = json!(-1e6);
    assert_close(
        &run(&c),
        &free,
        1e-6,
        "a bound below every gate changes nothing",
    );
    c["text_config"]["linear_decay_lower_bound"] = json!(-0.01);
    assert!(run(&c).iter().zip(&free).any(|(a, b)| (a - b).abs() > 1e-3));
}

/// Sparse attention from the definition: each query keeps its `topk` best
/// causal keys by indexer score, then runs plain softmax attention. A row whose
/// last kept and first dropped scores are equal (the ReLU makes exact zeros)
/// has no single right answer and comes back as NaN.
fn attention_reference(w: &WeightMap, p: &str, x: &[f32], l: usize, topk: usize) -> Vec<f32> {
    let get = |leaf: &str| values(&w[&format!("{p}.{leaf}")]);
    let hid = HIDDEN as usize;
    let matvec = |m: &[f32], v: &[f32]| -> Vec<f32> {
        m.chunks(v.len())
            .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
            .collect()
    };
    let layer_norm = |v: &[f32], leaf: &str| -> Vec<f32> {
        let (g, b) = (get(&format!("{leaf}.weight")), get(&format!("{leaf}.bias")));
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|a| (a - mean) * (a - mean)).sum::<f32>() / v.len() as f32;
        (0..v.len())
            .map(|i| (v[i] - mean) / (var + 1e-6).sqrt() * g[i] + b[i])
            .collect()
    };
    let (h, dk, dv, ih, id) = (2, 4, 6, 4, 3);
    let row = |t: usize| &x[t * hid..(t + 1) * hid];
    let (qkv_w, wk) = (get("qkv_proj.weight"), get("indexer.wk.weight"));
    let (wq_b, wp) = (
        get("indexer.wq_b.weight"),
        get("indexer.weights_proj.weight"),
    );
    let o = get("o_proj.weight");
    let qkv: Vec<_> = (0..l).map(|t| matvec(&qkv_w, row(t))).collect();
    let ik: Vec<_> = (0..l)
        .map(|t| layer_norm(&matvec(&wk, row(t)), "indexer.k_norm"))
        .collect();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let mut out = Vec::new();
    for t in 0..l {
        let iq = matvec(&wq_b, &layer_norm(row(t), "indexer.q_input_norm"));
        let head_w = matvec(&wp, row(t));
        let mut keys: Vec<(f32, usize)> = (0..=t)
            .map(|j| {
                let s = (0..ih)
                    .map(|i| dot(&iq[i * id..(i + 1) * id], &ik[j]).max(0.0) * head_w[i])
                    .sum::<f32>();
                (s * ((ih * id) as f32).powf(-0.5), j)
            })
            .collect();
        keys.sort_by(|a, b| b.0.total_cmp(&a.0));
        let tied = keys.len() > topk && keys[topk - 1].0 == keys[topk].0;
        keys.truncate(topk);
        let mut y = Vec::new();
        for head in 0..h {
            let q = &qkv[t][head * dk..(head + 1) * dk];
            let e: Vec<f32> = keys
                .iter()
                .map(|(_, j)| (dot(q, &qkv[*j][h * dk..h * dk + dk]) * 0.5).exp())
                .collect();
            let z: f32 = e.iter().sum();
            for d in 0..dv {
                y.push(
                    keys.iter()
                        .zip(&e)
                        .map(|((_, j), e)| e / z * qkv[*j][h * dk + dk + d])
                        .sum(),
                );
            }
        }
        let row = matvec(&o, &y);
        out.extend(row.iter().map(|v| if tied { f32::NAN } else { *v }));
    }
    out
}

/// [`assert_close`] over the rows the reference decides, which must be most.
fn assert_decided_rows_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let (g, w): (Vec<f32>, Vec<f32>) = got.iter().zip(want).filter(|(_, w)| !w.is_nan()).unzip();
    assert!(w.len() * 4 >= want.len() * 3, "{what}: {} decided", w.len());
    assert_close(&g, &w, tol, what);
}

#[test]
fn attention_matches_a_scalar_reference_on_both_sides_of_the_threshold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let w = weights();
    let p = format!("{PREFIX}.layers.2.self_attn");
    let l = 9;
    let x = noise("attn-x", &[1, l, HIDDEN], 1.0);
    for topk in [3, 9, 20] {
        let c = parsed(&config(topk));
        let layer = attention::SparseMqa::load(
            &Loader {
                weights: &w,
                config: &c,
            },
            &p,
        )
        .unwrap();
        let want = attention_reference(&w, &p, &values(&x), l as usize, topk);
        for cuts in [vec![0, l], vec![0, 2, 5, l], (0..=l).collect::<Vec<_>>()] {
            let mut cache = KVCache::new();
            let got: Vec<f32> = cuts
                .windows(2)
                .flat_map(|c| {
                    let part = mlxcel_core::utils::slice_axis(&x, 1, c[0], c[1]);
                    values(&layer.forward(&part, &mut [&mut cache]))
                })
                .collect();
            assert_decided_rows_close(&got, &want, 2e-4, &format!("topk {topk} {cuts:?}"));
        }
    }
}

#[test]
fn a_long_prompt_crosses_the_row_tiles() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let w = weights();
    let p = format!("{PREFIX}.layers.2.self_attn");
    let c = parsed(&config(5));
    let layer = attention::SparseMqa::load(
        &Loader {
            weights: &w,
            config: &c,
        },
        &p,
    )
    .unwrap();
    let x = noise("attn-long", &[1, 70, HIDDEN], 1.0);
    let want = attention_reference(&w, &p, &values(&x), 70, 5);
    let got = values(&layer.forward(&x, &mut [&mut KVCache::new()]));
    assert_decided_rows_close(&got, &want, 5e-4, "70 rows");
}

const PROMPT: [i32; 11] = [3, 7, 1, 15, 4, 4, 9, 12, 0, 6, 11];

#[test]
fn chunked_and_stepped_prompts_match_one_pass() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let m = model(4);
    let whole = step(&m, &PROMPT, &mut m.fresh_state());
    for cuts in [vec![0, 3, 6, 11], (0..=11).collect::<Vec<usize>>()] {
        let mut state = m.fresh_state();
        let got: Vec<f32> = cuts
            .windows(2)
            .flat_map(|c| step(&m, &PROMPT[c[0]..c[1]], &mut state))
            .collect();
        assert_close(&got, &whole, 1e-3, &format!("{cuts:?}"));
    }
}

#[test]
fn the_kept_position_is_that_row_of_the_full_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let m = model(4);
    let all = step(&m, &PROMPT, &mut m.fresh_state());
    let input = ids(&[&PROMPT]);
    let request = LayerStateForward::tokens(&input).with_last_pos(Some(8));
    let out = m
        .forward_layer_state(&request, &mut [&mut m.fresh_state()])
        .unwrap();
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::FLOAT32);
    assert_close(&values(&out), &all[8 * 16..9 * 16], 1e-4, "row 8");
}

#[test]
fn a_batched_step_matches_each_row_alone_across_the_threshold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let m = model(4);
    // Three keys: dense after the step. Nine keys: sparse.
    let prompts: [&[i32]; 2] = [&PROMPT[..3], &PROMPT[..9]];
    let next = [5, 8];
    let prefill = || {
        prompts
            .iter()
            .map(|p| {
                let mut state = m.fresh_state();
                step(&m, p, &mut state);
                state
            })
            .collect::<Vec<_>>()
    };
    let (mut alone, mut batch) = (prefill(), prefill());
    for token in next {
        let want: Vec<f32> = alone
            .iter_mut()
            .flat_map(|state| step(&m, &[token], state))
            .collect();
        let mut rows: Vec<&mut [LayerState]> = batch.iter_mut().map(Vec::as_mut_slice).collect();
        assert!(m.rows_stack(&rows));
        let input = ids(&[&[token], &[token]]);
        let got = m
            .forward_layer_state(&LayerStateForward::tokens(&input), &mut rows)
            .unwrap();
        assert_close(&values(&got), &want, 1e-3, "batched step");
    }
    for (a, b) in alone.iter().zip(&batch) {
        let offsets = |s: &[LayerState]| s.iter().map(LayerState::offset).collect::<Vec<_>>();
        assert_eq!(offsets(a), offsets(b));
    }
}

#[test]
fn half_precision_weights_keep_float32_logits_and_decay() {
    let mut w = weights();
    for (name, t) in &mut w {
        let keep = ["_logit", "A_log", "dt_bias", "router_biases"];
        if !keep.iter().any(|k| name.contains(k)) {
            *t = astype(t, dtype::BFLOAT16);
        }
    }
    let m = Mistral5Model::from_weights(&mut w, &parsed(&config(4))).unwrap();
    let mut state = m.fresh_state();
    let out = m
        .forward_layer_state(
            &LayerStateForward::tokens(&ids(&[&PROMPT])),
            &mut [&mut state],
        )
        .unwrap();
    assert_eq!(mlxcel_core::array_dtype(&out), dtype::FLOAT32);
    let gdp = state[0].as_recurrent().unwrap();
    assert_eq!(
        mlxcel_core::array_dtype(gdp.get("state_cache").unwrap()),
        dtype::FLOAT32
    );
    assert_eq!(
        mlxcel_core::array_dtype(gdp.get("conv_state").unwrap()),
        dtype::BFLOAT16
    );
}
