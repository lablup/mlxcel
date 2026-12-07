// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
// SPDX-License-Identifier: Apache-2.0
use super::config::{Config, MixerKind, RopeScaling};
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

/// The tiny config's Falcon-H1 tensors: two parallel attention+Mamba2 blocks
/// with a dense FFN each. `conv_dim = G*N*2 + d_inner = 2*4*2 + 24 = 40`, so
/// `in_proj_dim = d_inner + conv_dim + n_heads = 24 + 40 + 4 = 68`.
fn tiny_checkpoint_shapes(conv_kernel: usize) -> Vec<(String, Vec<usize>)> {
    let (h, di, cd, inter, vocab) = (16usize, 24usize, 40usize, 24usize, 32usize);
    let (n_q, n_kv, hd) = (4usize, 2usize, 4usize);
    let in_proj = di + cd + 4;
    let mut shapes: Vec<(String, Vec<usize>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, h]),
        ("model.final_layernorm.weight".into(), vec![h]),
    ];
    for li in 0..2 {
        let p = format!("model.layers.{li}.");
        shapes.push((format!("{p}input_layernorm.weight"), vec![h]));
        let a = format!("{p}self_attn.");
        for (name, out) in [
            ("q_proj", n_q * hd),
            ("k_proj", n_kv * hd),
            ("v_proj", n_kv * hd),
            ("o_proj", h),
        ] {
            let in_ = if name == "o_proj" { n_q * hd } else { h };
            shapes.push((format!("{a}{name}.weight"), vec![out, in_]));
        }
        shapes.push((format!("{p}pre_ff_layernorm.weight"), vec![h]));
        for (name, out, in_) in [
            ("gate_proj", inter, h),
            ("up_proj", inter, h),
            ("down_proj", h, inter),
        ] {
            shapes.push((format!("{p}feed_forward.{name}.weight"), vec![out, in_]));
        }
        let m = format!("{p}mamba.");
        shapes.push((format!("{m}in_proj.weight"), vec![in_proj, h]));
        shapes.push((format!("{m}out_proj.weight"), vec![h, di]));
        shapes.push((format!("{m}conv1d.weight"), vec![cd, 1, conv_kernel]));
        shapes.push((format!("{m}conv1d.bias"), vec![cd]));
        for name in ["dt_bias", "A_log", "D"] {
            shapes.push((format!("{m}{name}"), vec![4]));
        }
    }
    shapes
}

/// The OpenXLA Falcon-H1 emitter applies every muP multiplier from
/// `config.json` at runtime, which is correct for raw Hugging Face weights
/// (issue #3414).
///
/// An mlx-lm conversion has already folded the same factors into its weights,
/// and the only evidence available to the checkpoint reader is the `conv1d`
/// layout: `[C, K, 1]` is the MLX conversion, `[C, 1, K]` is torch. The reader
/// must refuse the folded one instead of scaling it twice (issue #3806).
#[test]
fn falcon_h1_refuses_the_folded_mlx_layout_that_would_scale_twice() {
    let c = Config::from_json_str(TINY).expect("tiny falcon-h1 parses");
    // The tiny config carries real muP multipliers, so the second scale is
    // not a no-op it could absorb.
    assert!(c.applies_mup_multipliers());
    assert_eq!(c.embedding_multiplier, Some(0.75));

    let dir = tempfile::tempdir().expect("tempdir");
    // The raw Hugging Face checkpoint is what this path targets: accepted.
    let raw = tiny_checkpoint_shapes(4);
    super::recurrent_tests::write_safetensors(&dir.path().join("model.safetensors"), &raw);
    c.validate_recurrent_checkpoint(dir.path())
        .expect("the raw-HF [C, 1, K] layout is accepted");

    // The same bytes under the MLX conversion's [C, K, 1] layout: refused.
    let mut folded = raw.clone();
    for (name, shape) in &mut folded {
        if name.ends_with("conv1d.weight") {
            *shape = vec![40, 4, 1];
        }
    }
    super::recurrent_tests::write_safetensors(&dir.path().join("model.safetensors"), &folded);
    let error = c
        .validate_recurrent_checkpoint(dir.path())
        .expect_err("a folded mlx-lm conversion is refused");
    assert!(error.contains("conv1d"), "{error}");
    assert!(error.contains("mlx-lm"), "{error}");
    assert!(error.contains("twice"), "{error}");
    assert!(
        error.contains("Falcon-H1-0.5B-Instruct"),
        "the message must name the checkpoint to use instead: {error}"
    );
}

/// A recurrent scheme that applies no runtime muP multiplier keeps accepting
/// the MLX `conv1d` layout, because nothing would be scaled twice there. This
/// pins the guard to Falcon-H1 rather than to the layout alone.
#[test]
fn a_recurrent_scheme_without_mup_multipliers_still_accepts_the_mlx_layout() {
    // Same shape family as the tiny Falcon-H1 fixture, but a plain Mamba2
    // config: no muP multipliers, so no double scale is possible.
    let text = r#"{
      "model_type": "mamba2", "hidden_size": 16, "num_hidden_layers": 2,
      "vocab_size": 40, "num_heads": 4, "head_dim": 8, "state_size": 16,
      "n_groups": 2, "conv_kernel": 4, "expand": 2, "use_conv_bias": true,
      "use_bias": false, "time_step_limit": [0.0, Infinity],
      "layer_norm_epsilon": 1e-05, "chunk_size": 256, "rms_norm": true,
      "hidden_act": "silu", "tie_word_embeddings": true
    }"#;
    let c = Config::from_json_str(text).expect("tiny mamba2 parses");
    assert!(!c.applies_mup_multipliers());
    // hidden 16, expand 2 -> d_inner 32, H 4, N 16, G 2, conv_dim 2*16*2+32 = 96.
    let m = "backbone.layers.0.mixer.";
    let shapes: Vec<(String, Vec<usize>)> = vec![
        ("backbone.embeddings.weight".into(), vec![40, 16]),
        ("backbone.norm_f.weight".into(), vec![16]),
        ("backbone.layers.0.norm.weight".into(), vec![16]),
        (format!("{m}in_proj.weight"), vec![32 + 64 + 32 + 4, 16]),
        (format!("{m}out_proj.weight"), vec![16, 32]),
        // The MLX conversion's [C, K, 1] layout, carrying the same bytes.
        (format!("{m}conv1d.weight"), vec![96, 4, 1]),
        (format!("{m}conv1d.bias"), vec![96]),
        (format!("{m}dt_bias"), vec![4]),
        (format!("{m}A_log"), vec![4]),
        (format!("{m}D"), vec![4]),
        (format!("{m}norm.weight"), vec![32]),
        ("backbone.layers.1.norm.weight".into(), vec![16]),
        (
            "backbone.layers.1.mixer.in_proj.weight".into(),
            vec![32 + 64 + 32 + 4, 16],
        ),
        (
            "backbone.layers.1.mixer.out_proj.weight".into(),
            vec![16, 32],
        ),
        (
            "backbone.layers.1.mixer.conv1d.weight".into(),
            vec![96, 4, 1],
        ),
        ("backbone.layers.1.mixer.conv1d.bias".into(), vec![96]),
        ("backbone.layers.1.mixer.dt_bias".into(), vec![4]),
        ("backbone.layers.1.mixer.A_log".into(), vec![4]),
        ("backbone.layers.1.mixer.D".into(), vec![4]),
        ("backbone.layers.1.mixer.norm.weight".into(), vec![32]),
    ];
    let dir = tempfile::tempdir().expect("tempdir");
    super::recurrent_tests::write_safetensors(&dir.path().join("model.safetensors"), &shapes);
    c.validate_recurrent_checkpoint(dir.path())
        .expect("a scheme with no runtime multipliers accepts the MLX layout");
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
