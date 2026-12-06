// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0
use super::config::{Config, MixerKind, RopeScaling};
use super::falcon_h1_config::MlxFoldGaps;
use super::{emit_decode, emit_decode_ragged, emit_prefill};
const TINY: &str = include_str!("../../assets/falcon_h1/config.json");

#[test]
fn falcon_h1_dual_state_and_explicit_independent_widths() {
    let c = Config::from_json_str(TINY).unwrap();
    assert_eq!(c.layer_mixers, [MixerKind::ParallelMamba2Attention; 2]);
    assert_eq!(c.attn_layer_count(), 2);
    for li in 0..2 {
        assert_eq!(c.attn_layer_index(li), Some(li));
        assert_eq!(c.state_layer_index(li), Some(li));
        assert!(c.layer_has_ffn(li));
    }
    assert_eq!(c.head_dim, 4);
    assert_eq!(c.ssm.as_ref().unwrap().head_dim, 6);
    assert_eq!(c.ssm.as_ref().unwrap().d_inner(), 24);
    assert_eq!(c.inter, 24);
    assert_eq!(c.state_tensors()[0].dims, [2, 4, 6, 4]);
    assert_eq!(c.state_tensors()[1].dims, [2, 3, 40]);
    assert!(c.pins_f32_precision());
    assert!(c.check_ssm_norm_grouping().is_ok());
    assert_eq!(crate::config_json_has_recurrent_state(TINY), Ok(true));
    assert!(
        !c.parallel_block,
        "Cohere's attention+MLP topology is distinct"
    );
    assert_eq!(c.embedding_multiplier, Some(0.75));
    assert_eq!(
        c.logit_mul,
        Some(0.625),
        "raw tied head must not divide by embedding scale"
    );
}

#[test]
fn falcon_h1_all_graphs_take_both_mixers_and_second_norm() {
    let mut c = Config::from_json_str(TINY).unwrap();
    c.context_capacity = 32;
    let names = crate::weight_names::weight_names(&c);
    assert_eq!(names.len(), 2 + 16 * 2);
    assert!(names.contains(&"model.final_layernorm.weight".into()));
    assert!(!names.iter().any(|x| x.contains("mamba.norm")));
    for li in 0..2 {
        for suffix in [
            "pre_ff_layernorm.weight",
            "feed_forward.gate_proj.weight",
            "self_attn.k_proj.weight",
            "mamba.in_proj.weight",
        ] {
            assert!(names.contains(&format!("model.layers.{li}.{suffix}")));
        }
    }
    for graph in [
        emit_decode(&c, false),
        emit_prefill(&c, false),
        emit_decode_ragged(&c, 4, false).unwrap(),
    ] {
        for li in 0..2 {
            for name in ["ssm.in_proj", "wq", "post_ln", "gate"] {
                assert!(graph.contains(&format!("['layers'][{li}]['{name}']")));
            }
        }
        assert!(graph.contains("ssm_h") && graph.contains("ssm_conv"));
        assert!(
            graph.contains("2x32x2x4xf32>"),
            "KV rows exist in the graph signature"
        );
    }
}

#[test]
fn falcon_h1_optional_norm_bias_and_auto_head_dimension() {
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    v["mamba_d_head"] = serde_json::json!("auto");
    v["mamba_rms_norm"] = serde_json::json!(true);
    v["mamba_proj_bias"] = serde_json::json!(true);
    let c = Config::from_json_str(&v.to_string()).unwrap();
    assert_eq!(c.ssm.as_ref().unwrap().head_dim, 6);
    let names = crate::weight_names::weight_names(&c);
    assert!(names.contains(&"model.layers.0.mamba.norm.weight".into()));
    assert!(names.contains(&"model.layers.0.mamba.in_proj.bias".into()));
    assert!(!names.contains(&"model.layers.0.mamba.out_proj.bias".into()));
    let after = emit_decode(&c, false);
    v["mamba_norm_before_gate"] = serde_json::json!(true);
    let before = emit_decode(&Config::from_json_str(&v.to_string()).unwrap(), false);
    assert_ne!(
        before, after,
        "gating order changes the emitted computation"
    );
    v["mamba_rms_norm"] = serde_json::json!(false);
    let before = emit_decode(&Config::from_json_str(&v.to_string()).unwrap(), false);
    v["mamba_norm_before_gate"] = serde_json::json!(false);
    let after = emit_decode(&Config::from_json_str(&v.to_string()).unwrap(), false);
    assert_eq!(before, after, "without a norm, gating always occurs once");
}

#[test]
fn falcon_h1_uses_plain_rope() {
    // The parser spreads the Llama-3.2 base, whose Llama3 scaling only bends
    // low-frequency bands and so stays invisible to short prompts.
    let c = Config::from_json_str(TINY).unwrap();
    assert_eq!(c.rope, RopeScaling::Plain);
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    v["rope_theta"] = serde_json::json!(1e11);
    v["rope_scaling"] = serde_json::Value::Null;
    v["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 1e11});
    let c = Config::from_json_str(&v.to_string()).unwrap();
    assert_eq!(c.rope, RopeScaling::Plain);
    assert_eq!(c.rope_theta, 1e11);
}

#[test]
fn falcon_h1_rejects_non_default_rope_scaling() {
    for key in ["rope_parameters", "rope_scaling"] {
        for field in ["rope_type", "type"] {
            let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
            v[key] = serde_json::json!({field: "linear", "factor": 4.0});
            let err = Config::from_json_str(&v.to_string()).unwrap_err();
            assert!(err.contains(key), "{key}.{field}: {err}");
        }
    }
}

#[test]
fn falcon_h1_rejects_invalid_dimensions_and_factors() {
    for (key, value) in [
        ("mamba_d_head", serde_json::json!(4)),
        ("mamba_n_groups", serde_json::json!(0)),
        ("mamba_n_heads", serde_json::json!(0)),
        ("ssm_multipliers", serde_json::json!([1, 2])),
        ("mlp_multipliers", serde_json::json!([1, 2, 3])),
        ("key_multiplier", serde_json::json!("Infinity")),
        ("rope_theta", serde_json::json!(-1)),
    ] {
        let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
        v[key] = value;
        assert!(Config::from_json_str(&v.to_string()).is_err(), "{key}");
    }
}

#[test]
#[ignore = "requires the downloaded raw-HF Falcon-H1 checkpoint"]
fn falcon_h1_original_checkpoint_passes_shape_validation() {
    let path = std::env::var("MLXCEL_FALCON_H1_MODEL").expect("MLXCEL_FALCON_H1_MODEL");
    let c = Config::from_json(std::path::Path::new(&path)).unwrap();
    assert!(c.has_kv_cache() && c.has_recurrent_state());
}
/// The `conv1d.weight` orientation of a synthetic checkpoint (#3806).
#[derive(Clone, Copy)]
enum Conv {
    /// PyTorch `[C, 1, K]`: a raw Hugging Face export.
    Raw,
    /// `[C, K, 1]`: an mlx-lm conversion.
    Mlx,
    /// Layer 0 raw, the others MLX.
    Mixed,
}

/// Every tensor the Falcon-H1 reader checks for config `v`, with the given
/// conv orientation, in MLX affine-packed form when `v` has a `quantization`
/// block (the 4-bit `mlx-community` uploads).
fn falcon_checkpoint_shapes(v: &serde_json::Value, conv: Conv) -> Vec<(String, Vec<usize>)> {
    let n = |key: &str| v[key].as_u64().unwrap() as usize;
    let (h, inter, vocab) = (n("hidden_size"), n("intermediate_size"), n("vocab_size"));
    let (q, kv, hd) = (
        n("num_attention_heads"),
        n("num_key_value_heads"),
        n("head_dim"),
    );
    let (di, heads, gs) = (
        n("mamba_d_ssm"),
        n("mamba_n_heads"),
        n("mamba_n_groups") * n("mamba_d_state"),
    );
    let (cd, k) = (di + 2 * gs, n("mamba_d_conv"));
    let quant = v.get("quantization").map(|q| {
        (
            q["bits"].as_u64().unwrap() as usize,
            q["group_size"].as_u64().unwrap() as usize,
        )
    });
    let mut shapes = Vec::new();
    let proj = |shapes: &mut Vec<(String, Vec<usize>)>, name: String, out: usize, in_: usize| {
        match quant {
            None => shapes.push((format!("{name}.weight"), vec![out, in_])),
            Some((bits, group)) => {
                shapes.push((format!("{name}.weight"), vec![out, in_ * bits / 32]));
                shapes.push((format!("{name}.scales"), vec![out, in_ / group]));
                shapes.push((format!("{name}.biases"), vec![out, in_ / group]));
            }
        }
    };
    proj(&mut shapes, "model.embed_tokens".into(), vocab, h);
    shapes.push(("model.final_layernorm.weight".into(), vec![h]));
    if v["tie_word_embeddings"] == serde_json::json!(false) {
        proj(&mut shapes, "lm_head".into(), vocab, h);
    }
    let bias = |key: &str| v.get(key) == Some(&serde_json::json!(true));
    for li in 0..n("num_hidden_layers") {
        let p = format!("model.layers.{li}.");
        for norm in ["input_layernorm", "pre_ff_layernorm"] {
            shapes.push((format!("{p}{norm}.weight"), vec![h]));
        }
        for (name, out, in_) in [
            ("self_attn.q_proj", q * hd, h),
            ("self_attn.k_proj", kv * hd, h),
            ("self_attn.v_proj", kv * hd, h),
            ("self_attn.o_proj", h, q * hd),
            ("feed_forward.gate_proj", inter, h),
            ("feed_forward.up_proj", inter, h),
            ("feed_forward.down_proj", h, inter),
            ("mamba.in_proj", 2 * di + 2 * gs + heads, h),
            ("mamba.out_proj", h, di),
        ] {
            proj(&mut shapes, format!("{p}{name}"), out, in_);
            let biased = if name.starts_with("self_attn.") {
                bias("attention_bias")
            } else {
                name.starts_with("feed_forward.") && bias("mlp_bias")
            };
            if biased {
                shapes.push((format!("{p}{name}.bias"), vec![out]));
            }
        }
        if bias("mamba_proj_bias") {
            shapes.push((
                format!("{p}mamba.in_proj.bias"),
                vec![2 * di + 2 * gs + heads],
            ));
        }
        if bias("projectors_bias") {
            shapes.push((format!("{p}mamba.out_proj.bias"), vec![h]));
        }
        let raw = match conv {
            Conv::Raw => true,
            Conv::Mlx => false,
            Conv::Mixed => li == 0,
        };
        let conv_shape = if raw { vec![cd, 1, k] } else { vec![cd, k, 1] };
        shapes.push((format!("{p}mamba.conv1d.weight"), conv_shape));
        shapes.push((format!("{p}mamba.conv1d.bias"), vec![cd]));
        for name in ["dt_bias", "A_log", "D"] {
            shapes.push((format!("{p}mamba.{name}"), vec![heads]));
        }
    }
    shapes
}

/// A model directory holding config `v` and a zero-filled checkpoint.
fn falcon_checkpoint_dir(v: &serde_json::Value, conv: Conv) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), v.to_string()).unwrap();
    super::recurrent_tests::write_safetensors(
        &dir.path().join("model.safetensors"),
        &falcon_checkpoint_shapes(v, conv),
    );
    dir
}

/// Every graph the runtime compiles for a Falcon-H1 config.
fn falcon_graphs(c: &Config) -> Vec<String> {
    vec![
        emit_decode(c, false),
        emit_prefill(c, false),
        emit_decode_ragged(c, 4, false).unwrap(),
    ]
}

/// `v` with every factor an mlx-lm conversion folds set to 1.0 and
/// `key_multiplier` kept: the runtime factors the MLX loader applies to that
/// conversion (`src/models/falcon_h1.rs`). The tied head keeps the
/// `lm_head_multiplier / embedding_multiplier` logit ratio.
fn mlx_lm_runtime_factors(v: &serde_json::Value) -> serde_json::Value {
    let mut unit = v.clone();
    let factor = |key: &str| v[key].as_f64().unwrap() as f32;
    unit["lm_head_multiplier"] = if v["tie_word_embeddings"] == serde_json::json!(true) {
        serde_json::json!(factor("lm_head_multiplier") / factor("embedding_multiplier"))
    } else {
        serde_json::json!(1.0)
    };
    for key in [
        "embedding_multiplier",
        "attention_in_multiplier",
        "attention_out_multiplier",
        "ssm_in_multiplier",
        "ssm_out_multiplier",
    ] {
        unit[key] = serde_json::json!(1.0);
    }
    unit["ssm_multipliers"] = serde_json::json!([1.0, 1.0, 1.0, 1.0, 1.0]);
    unit["mlp_multipliers"] = serde_json::json!([1.0, 1.0]);
    unit
}

/// `v` with `attention_in_multiplier` at 1.0 and no bias, as every released
/// Falcon-H1 config: an mlx-lm conversion of it owes nothing beyond the
/// runtime factors ([`MlxFoldGaps::NONE`]).
fn without_fold_gaps(v: &serde_json::Value) -> serde_json::Value {
    let mut v = v.clone();
    v["attention_in_multiplier"] = serde_json::json!(1.0);
    for key in BIAS_KEYS {
        v[key] = serde_json::json!(false);
    }
    v
}

/// Every Falcon-H1 bias switch: q/k/v/o, gate/up/down, `mamba.out_proj` and
/// `mamba.in_proj`.
const BIAS_KEYS: [&str; 4] = [
    "attention_bias",
    "mlp_bias",
    "projectors_bias",
    "mamba_proj_bias",
];

/// TINY as an untied, a tied, and a 4-bit affine-quantized config.
fn falcon_variants() -> Vec<(&'static str, serde_json::Value)> {
    let tied: serde_json::Value = serde_json::from_str(TINY).unwrap();
    let mut untied = tied.clone();
    untied["tie_word_embeddings"] = serde_json::json!(false);
    let mut quantized = untied.clone();
    quantized["quantization"] = serde_json::json!({"bits": 4, "group_size": 8});
    vec![("tied", tied), ("untied", untied), ("4-bit", quantized)]
}

/// Issue #3806: an mlx-lm conversion (MLX `[C, K, 1]` conv) already carries
/// every muP factor except `key_multiplier`, so the emitted graphs must apply
/// only that one (and the tied-head ratio). On `main` every factor was
/// applied a second time and these graphs equalled the raw ones. The config
/// has no fold gap here (`attention_in_multiplier` 1.0, no bias), as every
/// released one; the gaps are covered below.
#[test]
fn falcon_h1_mlx_layout_checkpoint_applies_folded_factors_once() {
    for (label, v) in falcon_variants() {
        let v = without_fold_gaps(&v);
        let dir = falcon_checkpoint_dir(&v, Conv::Mlx);
        let c = Config::from_json(dir.path()).unwrap_or_else(|e| panic!("{label}: {e}"));
        let expected = Config::from_json_str(&mlx_lm_runtime_factors(&v).to_string()).unwrap();
        let raw = Config::from_json_str(&v.to_string()).unwrap();
        let graphs = falcon_graphs(&c);
        assert!(
            graphs == falcon_graphs(&expected),
            "{label}: an mlx-lm conversion must emit the folded factors as 1.0"
        );
        assert!(
            graphs != falcon_graphs(&raw),
            "{label}: the raw-HF graphs apply every factor again"
        );
        // `key_multiplier` is never folded by mlx-lm: dropping it changes the graph.
        let mut keyless = mlx_lm_runtime_factors(&v);
        keyless["key_multiplier"] = serde_json::json!(1.0);
        let keyless = Config::from_json_str(&keyless.to_string()).unwrap();
        assert!(
            graphs != falcon_graphs(&keyless),
            "{label}: key_multiplier stays a runtime factor"
        );
        let f = c.falcon_h1.as_ref().unwrap();
        assert_eq!(f.key, 1.25, "{label}");
        assert_eq!(
            (f.attention_in, f.attention_out, f.ssm_in, f.ssm_out),
            (1.0, 1.0, 1.0, 1.0),
            "{label}"
        );
        assert_eq!((f.ssm_channels, f.mlp), ([1.0; 5], [1.0; 2]), "{label}");
        assert_eq!(f.mlx_gaps.value_in, 1.0, "{label}");
        assert_eq!(c.embedding_multiplier, Some(1.0), "{label}");
        let tied = v["tie_word_embeddings"] == serde_json::json!(true);
        let logit = if tied { 0.625f32 / 0.75f32 } else { 1.0 };
        assert_eq!(c.logit_mul, Some(logit), "{label}");
    }
}

/// A raw Hugging Face checkpoint (PyTorch `[C, 1, K]` conv) keeps every
/// factor at runtime: its graphs are those of the config alone, which the
/// goldens pin.
#[test]
fn falcon_h1_raw_layout_checkpoint_keeps_every_runtime_factor() {
    for (label, v) in falcon_variants() {
        let dir = falcon_checkpoint_dir(&v, Conv::Raw);
        let c = Config::from_json(dir.path()).unwrap_or_else(|e| panic!("{label}: {e}"));
        let raw = Config::from_json_str(&v.to_string()).unwrap();
        assert!(
            falcon_graphs(&c) == falcon_graphs(&raw),
            "{label}: raw-HF graphs unchanged"
        );
        assert_eq!(c.embedding_multiplier, Some(0.75), "{label}");
        assert_eq!(c.logit_mul, Some(0.625), "{label}");
        let f = c.falcon_h1.as_ref().unwrap();
        assert_eq!((f.attention_in, f.key, f.ssm_out), (0.5, 1.25, 0.375));
        assert_eq!(f.ssm_channels, [0.5, 1.25, 0.75, 1.5, 0.875]);
        assert_eq!(f.mlp, [1.125, 0.25]);
        assert_eq!(f.mlx_gaps, MlxFoldGaps::NONE, "{label}: raw owes nothing");
    }
}

/// Layers that disagree on the conv orientation cannot be read under one
/// contract; on `main` such a checkpoint loaded.
#[test]
fn falcon_h1_checkpoint_refuses_mixed_conv_layouts() {
    for (label, v) in falcon_variants() {
        let dir = falcon_checkpoint_dir(&v, Conv::Mixed);
        let err = Config::from_json(dir.path()).expect_err(label);
        assert!(
            err.contains("mixes conv1d layouts")
                && err.contains("model.layers.0.mamba.conv1d.weight")
                && err.contains("model.layers.1.mamba.conv1d.weight"),
            "{label}: {err}"
        );
    }
}

/// `[conv_dim, 1, 1]` would be both layouts, but this reader refuses
/// `mamba_d_conv = 1` at parse time (the conv tail is `K - 1` rows), before
/// the layout question arises.
#[test]
fn falcon_h1_d_conv_one_is_refused_before_the_layout_is_read() {
    let mut v: serde_json::Value = serde_json::from_str(TINY).unwrap();
    v["mamba_d_conv"] = serde_json::json!(1);
    for unit in [false, true] {
        let v = if unit {
            mlx_lm_runtime_factors(&v)
        } else {
            v.clone()
        };
        let dir = falcon_checkpoint_dir(&v, Conv::Mlx);
        let err = Config::from_json(dir.path()).unwrap_err();
        assert!(err.contains("conv_kernel"), "{err}");
    }
}

/// The number of separate factors in [`MlxFoldGaps`].
const GAP_COUNT: usize = 10;

/// Set gap `index` of `gaps` to 1.0 (closed) and return its name.
fn close_gap(gaps: &mut MlxFoldGaps, index: usize) -> String {
    match index {
        0 => gaps.value_in = 1.0,
        1 => gaps.attention_out_bias = 1.0,
        2 => gaps.ssm_out_bias = 1.0,
        3 | 4 => gaps.mlp_bias[index - 3] = 1.0,
        _ => gaps.ssm_channels_bias[index - 5] = 1.0,
    }
    [
        "value_in",
        "attention_out_bias",
        "ssm_out_bias",
        "mlp_bias[0]",
        "mlp_bias[1]",
        "ssm_channels_bias[0]",
        "ssm_channels_bias[1]",
        "ssm_channels_bias[2]",
        "ssm_channels_bias[3]",
        "ssm_channels_bias[4]",
    ][index]
        .to_string()
}

/// The layout is recorded, and an MLX-layout checkpoint records what mlx-lm
/// leaves out of its fold ([`MlxFoldGaps`]): `attention_in_multiplier` on
/// `v_proj` and the output-side factor of every bias. Each one changes the
/// emitted graphs exactly where its tensor exists, and nothing is emitted for
/// a raw checkpoint or a gap-free conversion. (On `main` these were not
/// applied; the commit before this one only warned. The numeric check is
/// `tests/xla_falcon_h1.rs`.)
#[test]
fn falcon_h1_mlx_layout_records_and_emits_what_mlx_lm_leaves_unfolded() {
    use mlxcel_core::falcon_h1_layout::FalconH1Layout;
    let parsed = Config::from_json_str(TINY).unwrap();
    assert_eq!(
        parsed.falcon_h1.as_ref().unwrap().layout,
        FalconH1Layout::RawHf,
        "a config alone assumes raw HF"
    );
    for (label, v) in falcon_variants() {
        let mut biased = v.clone();
        for key in BIAS_KEYS {
            biased[key] = serde_json::json!(true);
        }
        for (conv, layout) in [
            (Conv::Raw, FalconH1Layout::RawHf),
            (Conv::Mlx, FalconH1Layout::Mlx),
        ] {
            let c = Config::from_json(falcon_checkpoint_dir(&biased, conv).path())
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let f = c.falcon_h1.as_ref().unwrap();
            assert_eq!(f.layout, layout, "{label}");
            let want = match layout {
                FalconH1Layout::RawHf => MlxFoldGaps::NONE,
                FalconH1Layout::Mlx => MlxFoldGaps {
                    value_in: 0.5,
                    attention_out_bias: 0.875,
                    ssm_out_bias: 0.375,
                    mlp_bias: [1.125, 0.25],
                    ssm_channels_bias: [0.5, 1.25, 0.75, 1.5, 0.875],
                },
            };
            assert_eq!(f.mlx_gaps, want, "{label} {layout:?}");
        }

        // Every gap moves the graphs once its tensor exists: resetting any
        // single one to 1.0 changes them.
        let c = Config::from_json(falcon_checkpoint_dir(&biased, Conv::Mlx).path()).unwrap();
        let graphs = falcon_graphs(&c);
        for gap in 0..GAP_COUNT {
            let mut closed = c.clone();
            let name = close_gap(&mut closed.falcon_h1.as_mut().unwrap().mlx_gaps, gap);
            assert!(
                falcon_graphs(&closed) != graphs,
                "{label}: the {name} gap must reach the graphs"
            );
        }

        // Without biases only `v_proj`'s gap remains: the bias gaps emit
        // nothing, and closing the V gap gives the gap-free graphs.
        let c = Config::from_json(falcon_checkpoint_dir(&v, Conv::Mlx).path()).unwrap();
        let unbiased = falcon_graphs(&c);
        let mut no_bias_gaps = c.clone();
        let gaps = &mut no_bias_gaps.falcon_h1.as_mut().unwrap().mlx_gaps;
        *gaps = MlxFoldGaps {
            value_in: gaps.value_in,
            ..MlxFoldGaps::NONE
        };
        assert!(falcon_graphs(&no_bias_gaps) == unbiased, "{label}");
        let mut gap_free = c.clone();
        gap_free.falcon_h1.as_mut().unwrap().mlx_gaps = MlxFoldGaps::NONE;
        assert!(
            unbiased != falcon_graphs(&gap_free),
            "{label}: V gap emitted"
        );
        let expected = Config::from_json_str(&mlx_lm_runtime_factors(&v).to_string()).unwrap();
        assert!(
            falcon_graphs(&gap_free) == falcon_graphs(&expected),
            "{label}: with the V gap closed, the folded factors are emitted as 1.0"
        );
    }
}

/// The tied head of an mlx-lm conversion scales its logits by
/// `lm_head_multiplier / embedding_multiplier`, so a ratio f32 cannot hold is
/// refused there, naming both fields: a zero `embedding_multiplier`, two
/// finite factors whose quotient overflows, or one that underflows to zero
/// (`2^-60 / 2^100`, both exact in f32, as is the reference logit, and
/// `2^-100 / 2^50`, half the smallest subnormal). The largest finite, the
/// smallest normal and subnormal ratios still load (`2^-126 / 2 = 2^-127` is
/// exact, and so is `2 * 2^-127`, a normal logit), a zero
/// `lm_head_multiplier` gives zero logits as in the reference, and the raw
/// and untied readings never divide.
#[test]
fn falcon_h1_mlx_layout_tied_head_refuses_a_logit_ratio_f32_cannot_hold() {
    let p = |e: i32| 2f64.powi(e);
    for (label, v) in falcon_variants() {
        let tied = v["tie_word_embeddings"] == serde_json::json!(true);
        for (lm_head, embedding, ratio) in [
            (0.625, 0.0, None),
            (0.0, 0.0, None),
            (1e20, 1e-20, None),
            (f32::MAX as f64, 0.5, None),
            (p(-60), p(100), None),
            (f32::MIN_POSITIVE as f64, f32::MAX as f64, None),
            (p(-100), p(50), None),
            (
                f32::MIN_POSITIVE as f64,
                2.0,
                Some(f32::from_bits(0x0040_0000)),
            ),
            (p(-100), p(49), Some(f32::from_bits(1))),
            (f32::MAX as f64, 1.0, Some(f32::MAX)),
            (f32::MAX as f64, -1.0, Some(-f32::MAX)),
            (f32::MIN_POSITIVE as f64, 1.0, Some(f32::MIN_POSITIVE)),
            (0.0, 3.0, Some(0.0)),
        ] {
            let mut v = v.clone();
            v["lm_head_multiplier"] = serde_json::json!(lm_head);
            v["embedding_multiplier"] = serde_json::json!(embedding);
            let case = format!("{label} {lm_head} / {embedding}");
            let mlx = Config::from_json(falcon_checkpoint_dir(&v, Conv::Mlx).path());
            assert_eq!(mlx.is_err(), tied && ratio.is_none(), "{case}: {mlx:?}");
            match mlx {
                Err(err) => assert!(
                    err.contains("lm_head_multiplier") && err.contains("embedding_multiplier"),
                    "{case}: {err}"
                ),
                Ok(c) => assert_eq!(
                    c.logit_mul,
                    Some(if tied { ratio.unwrap() } else { 1.0 }),
                    "{case}"
                ),
            }
            Config::from_json(falcon_checkpoint_dir(&v, Conv::Raw).path())
                .unwrap_or_else(|e| panic!("{case}: {e}"));
        }
    }
}

/// Adopting the layout a config already follows changes nothing: a second
/// MLX adoption keeps the recorded gaps and the tied ratio (it would
/// otherwise record the 1.0 factors the first one left and drop every gap),
/// and a raw adoption after an MLX one is refused.
#[test]
fn falcon_h1_adopting_a_checkpoint_layout_twice_is_a_no_op() {
    use super::falcon_h1_config::adopt_checkpoint_layout;
    use mlxcel_core::falcon_h1_layout::FalconH1Layout;
    for (label, v) in falcon_variants() {
        let mut biased = v.clone();
        for key in BIAS_KEYS {
            biased[key] = serde_json::json!(true);
        }
        let c = Config::from_json(falcon_checkpoint_dir(&biased, Conv::Mlx).path()).unwrap();
        assert_ne!(c.falcon_h1.as_ref().unwrap().mlx_gaps, MlxFoldGaps::NONE);
        let mut again = c.clone();
        adopt_checkpoint_layout(&mut again, FalconH1Layout::Mlx).unwrap();
        assert_eq!(again.logit_mul, c.logit_mul, "{label}");
        assert_eq!(
            again.falcon_h1.as_ref().unwrap().mlx_gaps,
            c.falcon_h1.as_ref().unwrap().mlx_gaps,
            "{label}"
        );
        assert!(falcon_graphs(&again) == falcon_graphs(&c), "{label}");
        let err = adopt_checkpoint_layout(&mut again, FalconH1Layout::RawHf).unwrap_err();
        assert!(err.contains("MLX checkpoint layout"), "{label}: {err}");

        let raw = Config::from_json(falcon_checkpoint_dir(&biased, Conv::Raw).path()).unwrap();
        let mut again = raw.clone();
        adopt_checkpoint_layout(&mut again, FalconH1Layout::RawHf).unwrap();
        assert!(falcon_graphs(&again) == falcon_graphs(&raw), "{label}");
    }
}

#[test]
fn freeze_falcon_h1_goldens() {
    if std::env::var("MLXCEL_FREEZE_FALCON_H1").as_deref() != Ok("1") {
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
                .join("assets/falcon_h1")
                .join(name),
            &graph[0].1,
        )
        .unwrap();
    }
}
