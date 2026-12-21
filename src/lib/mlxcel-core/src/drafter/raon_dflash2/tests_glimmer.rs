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

//! Unit tests for the Muse Glimmer DFlash2 drafters of issue #4133: the
//! published configs, the logit knobs, the affine weight planes, the
//! layer-output target gate, and the whole-block draft.

use super::config::{DFlash2FeatureLayout, DFlash2WeightQuant, RaonDFlash2Config};
use super::drafter::RaonDFlash2Drafter;
use super::model::scale_logits;
use super::sanitize::{expected_shapes, sanitize_weights};
use super::tests::{Lcg, release_config, tiny_weights, values};
use crate::drafter::Drafter;
use crate::dtype;
use crate::ffi;
use crate::layers::{Embedding, UnifiedEmbedding};
use serde_json::json;

/// `z-lab/Muse-Glimmer-30B-DFlash2` `config.json`, reduced to the fields the
/// loader reads.
fn glimmer_10_config() -> serde_json::Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": false,
        "dflash_config": {
            "block_size": 16, "conv_group_size": 16, "conv_kernel_size": 2,
            "final_logit_softcapping": 20.0, "mask_token_id": 201818,
            "output_multiplier": 0.19611613513818404, "selector_rank": 256,
            "selector_top_k": 16, "target_layer_ids": [1, 13, 25, 37, 49]
        },
        "head_dim": 128, "hidden_act": "silu", "hidden_size": 6656,
        "intermediate_size": 19968,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
        "num_target_layers": 52, "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "sliding_window": 2048, "tie_word_embeddings": false, "use_sliding_window": true,
        "vocab_size": 202048
    })
}

/// `kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit`: the 1.5 contract (no
/// logit knobs) with MLX affine planes.
fn glimmer_15_mlx_config() -> serde_json::Value {
    let mut c = glimmer_10_config();
    let d = c["dflash_config"].as_object_mut().expect("object");
    d.remove("final_logit_softcapping");
    d.remove("output_multiplier");
    c["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    c
}

#[test]
fn the_glimmer_configs_parse_as_one_row_per_tap_non_causal() {
    let cfg = RaonDFlash2Config::from_json(&glimmer_10_config()).expect("1.0 config loads");
    assert_eq!(cfg.layout, DFlash2FeatureLayout::MixedHidden);
    assert!(!cfg.causal, "is_causal: false");
    assert_eq!(cfg.target_feature_size, 5 * 6656);
    assert_eq!((cfg.block_size, cfg.window), (16, 2048));
    assert_eq!(cfg.num_target_layers, Some(52));
    assert!((cfg.output_multiplier - 0.196_116_14).abs() < 1e-7);
    assert_eq!(cfg.final_logit_softcapping, Some(20.0));
    assert_eq!(cfg.weight_quant, None);

    let cfg = RaonDFlash2Config::from_json(&glimmer_15_mlx_config()).expect("MLX config loads");
    assert_eq!(cfg.output_multiplier, 1.0);
    assert_eq!(cfg.final_logit_softcapping, None);
    assert_eq!(
        cfg.weight_quant,
        Some(DFlash2WeightQuant {
            group_size: 64,
            bits: 4
        })
    );
    assert_eq!(cfg.linear_quant(), (64, 4));
}

#[test]
fn fractional_q4_is_left_to_the_binary_loader() {
    let mut c = glimmer_15_mlx_config();
    c.as_object_mut().expect("object").remove("quantization");
    c["quantization_config"] =
        json!({"quant_method": "fractional_q4", "bits": 4, "group_size": 256});
    let err = RaonDFlash2Config::from_json(&c).expect_err("packed weights");
    assert!(err.contains("fractional_q4"), "{err}");
    assert!(err.contains("drafter loader"), "{err}");
}

#[test]
fn logit_knobs_and_quantization_are_validated() {
    let cases: [(&str, serde_json::Value); 8] = [
        (
            "final_logit_softcapping",
            json!({"dflash_config": {"final_logit_softcapping": 1e-45}}),
        ),
        (
            "output_multiplier",
            json!({"dflash_config": {"output_multiplier": 0.0}}),
        ),
        (
            "output_multiplier",
            json!({"dflash_config": {"output_multiplier": -1.0}}),
        ),
        (
            "final_logit_softcapping",
            json!({"dflash_config": {"final_logit_softcapping": 0.0}}),
        ),
        (
            "affine quantization",
            json!({"quantization": {"group_size": 64, "bits": 7}}),
        ),
        (
            "affine quantization",
            json!({"quantization": {"group_size": 256, "bits": 4}}),
        ),
        (
            "per-module",
            json!({"quantization": {"group_size": 64, "bits": 4, "fc": {"bits": 8}}}),
        ),
        (
            "mode",
            json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}),
        ),
    ];
    for (needle, patch) in cases {
        let mut c = glimmer_10_config();
        for (k, v) in patch.as_object().expect("object") {
            match v.as_object() {
                Some(inner) if k == "dflash_config" => {
                    for (ik, iv) in inner {
                        c[k][ik] = iv.clone();
                    }
                }
                _ => c[k] = v.clone(),
            }
        }
        let err = RaonDFlash2Config::from_json(&c).expect_err(needle);
        assert!(err.contains(needle), "{needle}: {err}");
    }
}

#[test]
fn the_layer_output_gate_admits_a_glimmer_shaped_target_only() {
    let cfg = RaonDFlash2Config::from_json(&glimmer_10_config()).expect("config");
    cfg.validate_layer_output_target(52, 6656, 202048)
        .expect("Glimmer 1.0 and 1.5 match");
    for (layers, hidden, vocab, needle) in [
        (53, 6656, 202048, "num_target_layers"),
        (49, 6656, 202048, "target_layer_ids"),
        (52, 5120, 202048, "hidden_size"),
        (52, 6656, 201088, "vocab_size"),
    ] {
        let err = cfg
            .validate_layer_output_target(layers, hidden, vocab)
            .expect_err(needle);
        assert!(err.contains(needle), "{needle}: {err}");
    }
    // The stream gate still refuses a single-stream target of these widths.
    let err = cfg
        .validate_target(52, None, 6656, 202048)
        .expect_err("no mixer");
    assert!(err.contains("hyper-connection"), "{err}");
    // The Raon stream layout never pairs with a layer-output target.
    let raon = RaonDFlash2Config::from_json(&release_config()).expect("raon");
    let err = raon
        .validate_layer_output_target(25, raon.hidden_size, raon.vocab_size)
        .expect_err("stream layout");
    assert!(err.contains("pre-mixer"), "{err}");
}

#[test]
fn scale_logits_is_the_targets_soft_cap() {
    let x = ffi::from_slice_f32(&[-200.0, -3.0, 0.0, 5.0, 150.0], &[1, 5]);
    let got = values(&scale_logits(ffi::copy(&x), 0.5, Some(20.0)));
    for (g, v) in got.iter().zip([-200.0f32, -3.0, 0.0, 5.0, 150.0]) {
        let want = 20.0 * (v * 0.5 / 20.0).tanh();
        assert!((g - want).abs() < 1e-4, "{g} vs {want}");
    }
    let got = values(&scale_logits(ffi::copy(&x), 1.0, None));
    assert_eq!(got, vec![-200.0, -3.0, 0.0, 5.0, 150.0]);
}

/// A tiny non-causal, one-row-per-tap drafter shaped like the Glimmer one.
fn tiny_glimmer_json(quant: Option<(i32, i32)>) -> serde_json::Value {
    let mut c = json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": false,
        "layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 16,
        "num_target_layers": 4,
        "dflash_config": {
            "block_size": 6, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 31, "selector_rank": 4, "selector_top_k": 3,
            "target_layer_ids": [1, 3], "output_multiplier": 0.5,
            "final_logit_softcapping": 4.0
        },
        "head_dim": 16, "hidden_size": 64, "intermediate_size": 64,
        "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 10000.0},
        "vocab_size": 32
    });
    if let Some((group_size, bits)) = quant {
        c["quantization"] = json!({"group_size": group_size, "bits": bits});
    }
    c
}

fn bind_embedding(drafter: &mut RaonDFlash2Drafter, cfg: &RaonDFlash2Config, seed: u64) {
    let embed = Lcg(seed ^ 0x51).array(&[cfg.vocab_size as i32, cfg.hidden_size as i32], 0.5);
    drafter.model.embed_tokens = Some(UnifiedEmbedding::Regular(Embedding::new(embed)));
}

fn tiny_glimmer_drafter(seed: u64) -> (RaonDFlash2Drafter, RaonDFlash2Config) {
    let cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(None)).expect("tiny config");
    let mut weights = tiny_weights(&cfg, seed);
    sanitize_weights(&mut weights, &cfg).expect("inventory complete");
    let mut drafter = RaonDFlash2Drafter::from_weights(&weights, cfg.clone()).expect("builds");
    bind_embedding(&mut drafter, &cfg, seed);
    (drafter, cfg)
}

/// With the whole trained block run every round (muse-inference's contract),
/// a narrow verify width drafts exactly the head of the trained-width draft,
/// although the block is non-causal; the `n`-row block does not.
#[test]
fn a_full_block_drafts_the_head_of_the_trained_block() {
    let sampler = crate::generate::SamplingConfig::default();
    let draft = |full: bool, width: usize| {
        let (mut drafter, cfg) = tiny_glimmer_drafter(21);
        drafter.model.full_block = full;
        let feats = Lcg(23).array(&[1, 5, cfg.target_feature_size as i32], 1.0);
        drafter
            .draft_block(7, Some(&feats), width, &sampler)
            .expect("drafts")
    };
    let wide = draft(true, 6);
    assert_eq!(wide, draft(false, 6), "the trained width is the same block");
    for width in 2..6 {
        assert_eq!(draft(true, width), wide[..width - 1], "width {width}");
    }
    let differs = (2..6).any(|width| draft(false, width) != wide[..width - 1]);
    assert!(
        differs,
        "a shorter non-causal block should move the earlier rows"
    );
}

/// A single-stream target that declares the layer-output contract, as the
/// Muse Glimmer wrappers do.
struct LayerOutputTarget {
    embed: UnifiedEmbedding,
    layers: usize,
    feeds: bool,
}

impl crate::generate::LanguageModel for LayerOutputTarget {
    fn forward(
        &self,
        _input_ids: &ffi::MlxArray,
        _caches: &mut [crate::layers::KVCache],
        _mask: Option<&ffi::MlxArray>,
    ) -> cxx::UniquePtr<ffi::MlxArray> {
        unreachable!("the pairing gate does not run the target")
    }
    fn make_caches(&self) -> Vec<crate::layers::KVCache> {
        Vec::new()
    }
    fn num_layers(&self) -> usize {
        self.layers
    }
    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed.clone_shared())
    }
    fn feeds_dflash2_layer_outputs(&self) -> bool {
        self.feeds
    }
}

#[test]
fn a_layer_output_target_pairs_and_binds_the_full_block() {
    let (mut drafter, cfg) = tiny_glimmer_drafter(5);
    let table = || {
        UnifiedEmbedding::Regular(Embedding::new(
            Lcg(9).array(&[cfg.vocab_size as i32, cfg.hidden_size as i32], 0.5),
        ))
    };
    let glimmer = LayerOutputTarget {
        embed: table(),
        layers: 4,
        feeds: true,
    };
    drafter
        .validate_target_compat(&glimmer)
        .expect("a single-stream target that feeds its layer outputs pairs");
    assert!(!drafter.model.full_block);
    drafter.bind(&glimmer).expect("binds");
    assert!(drafter.model.full_block, "bind follows the target contract");
    assert!(!drafter.drafts_batched());

    let plain = LayerOutputTarget {
        embed: table(),
        layers: 4,
        feeds: false,
    };
    let err = drafter
        .validate_target_compat(&plain)
        .expect_err("a plain target without the contract");
    assert!(err.to_string().contains("hyper-connection"), "{err}");
    drafter.bind(&plain).expect("binds");
    assert!(!drafter.model.full_block);

    let deeper = LayerOutputTarget {
        embed: table(),
        layers: 6,
        feeds: true,
    };
    let err = drafter
        .validate_target_compat(&deeper)
        .expect_err("trained on a 4-layer target");
    assert!(err.to_string().contains("num_target_layers"), "{err}");
}

fn is_linear(key: &str) -> bool {
    key.ends_with("_proj.weight") || key.ends_with("_projection.weight") || key == "fc.weight"
}

/// Affine planes of every linear, as an MLX conversion stores them.
fn quantized_weights(cfg: &RaonDFlash2Config, seed: u64) -> crate::weights::WeightMap {
    let (group, bits) = cfg.linear_quant();
    let mut w = tiny_weights(cfg, seed);
    for (key, _) in expected_shapes(cfg) {
        if !is_linear(&key) {
            continue;
        }
        let dense = w.remove(&key).expect("present");
        let q = ffi::quantize_weights(&dense, group, bits);
        let prefix = key.strip_suffix(".weight").expect("weight key");
        w.insert(key.clone(), ffi::quantized_weights_w(&q));
        w.insert(
            format!("{prefix}.scales"),
            ffi::quantized_weights_scales(&q),
        );
        w.insert(
            format!("{prefix}.biases"),
            ffi::quantized_weights_biases(&q),
        );
    }
    w
}

#[test]
fn affine_planes_load_and_draft() {
    let cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(Some((32, 4)))).expect("config");
    let mut weights = quantized_weights(&cfg, 31);
    sanitize_weights(&mut weights, &cfg).expect("affine inventory");
    let mut drafter = RaonDFlash2Drafter::from_weights(&weights, cfg.clone()).expect("builds");
    bind_embedding(&mut drafter, &cfg, 31);
    let feats = Lcg(33).array(&[1, 4, cfg.target_feature_size as i32], 1.0);
    let draft = drafter
        .draft_block(
            3,
            Some(&feats),
            4,
            &crate::generate::SamplingConfig::default(),
        )
        .expect("drafts");
    assert_eq!(draft.len(), 3);
    assert!(
        draft
            .iter()
            .all(|&t| (0..cfg.vocab_size as i32).contains(&t))
    );
}

#[test]
fn sanitize_checks_affine_planes_against_the_dense_shape() {
    let cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(Some((32, 4)))).expect("config");
    // Scales of the wrong group count.
    let mut w = quantized_weights(&cfg, 41);
    w.insert(
        "fc.scales".into(),
        ffi::ones(&[cfg.hidden_size as i32, 3], dtype::FLOAT32),
    );
    let err = sanitize_weights(&mut w, &cfg).expect_err("scales");
    assert!(err.contains("quantized fc"), "{err}");
    // No biases.
    let mut w = quantized_weights(&cfg, 41);
    w.remove("layers.0.mlp.up_proj.biases");
    let err = sanitize_weights(&mut w, &cfg).expect_err("biases");
    assert!(err.contains("layers.0.mlp.up_proj"), "{err}");
    // Quantized planes without a quantization block in config.json.
    let dense_cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(None)).expect("config");
    let mut w = quantized_weights(&cfg, 41);
    let err = sanitize_weights(&mut w, &dense_cfg).expect_err("undeclared");
    assert!(err.contains("declares no quantization"), "{err}");
    // A tensor the forward reads dense.
    let mut w = quantized_weights(&cfg, 41);
    w.insert(
        "candidate_selector.successor_codebook.scales".into(),
        ffi::ones(&[32, 1], dtype::FLOAT32),
    );
    let err = sanitize_weights(&mut w, &cfg).expect_err("codebook");
    assert!(err.contains("reads it dense"), "{err}");
}

/// A plane whose shape fits but whose dtype MLX cannot run throws at the
/// first forward, which aborts the process across the cxx bridge; sanitize
/// refuses each one as a load error instead.
#[test]
fn sanitize_refuses_dtypes_and_extras_mlx_would_throw_on() {
    let cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(Some((32, 4)))).expect("config");
    let h = cfg.hidden_size as i32;
    let packed_shape = |w: &crate::weights::WeightMap| ffi::array_shape(&w["fc.weight"]);
    // A packed weight stored as float.
    let mut w = quantized_weights(&cfg, 51);
    let shape = packed_shape(&w);
    w.insert("fc.weight".into(), ffi::zeros(&shape, dtype::FLOAT32));
    let err = sanitize_weights(&mut w, &cfg).expect_err("float packed weight");
    assert!(err.contains("uint32"), "{err}");
    // Integer scales.
    let mut w = quantized_weights(&cfg, 51);
    let shape = ffi::array_shape(&w["fc.scales"]);
    w.insert("fc.scales".into(), ffi::zeros(&shape, dtype::UINT32));
    let err = sanitize_weights(&mut w, &cfg).expect_err("integer scales");
    assert!(err.contains("fc.scales"), "{err}");
    // Scales and biases of different float dtypes.
    let mut w = quantized_weights(&cfg, 51);
    let shape = ffi::array_shape(&w["fc.biases"]);
    w.insert("fc.biases".into(), ffi::zeros(&shape, dtype::BFLOAT16));
    let scales = ffi::astype(&w["fc.scales"], dtype::FLOAT16);
    w.insert("fc.scales".into(), scales);
    let err = sanitize_weights(&mut w, &cfg).expect_err("mixed dtypes");
    assert!(err.contains("different dtypes"), "{err}");
    // A dense norm stored as integers.
    let dense_cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(None)).expect("config");
    let mut w = tiny_weights(&dense_cfg, 52);
    w.insert("norm.weight".into(), ffi::zeros(&[h], dtype::INT32));
    let err = sanitize_weights(&mut w, &dense_cfg).expect_err("integer norm");
    assert!(err.contains("norm.weight"), "{err}");
    // An output bias of the wrong length, and an NVFP4 global scale.
    let mut w = tiny_weights(&dense_cfg, 52);
    w.insert(
        "layers.0.self_attn.q_proj.bias".into(),
        ffi::zeros(&[h + 1], dtype::FLOAT32),
    );
    let err = sanitize_weights(&mut w, &dense_cfg).expect_err("bias");
    assert!(err.contains("q_proj.bias"), "{err}");
    let mut w = tiny_weights(&dense_cfg, 52);
    w.insert("fc.global_scale".into(), ffi::ones(&[1], dtype::FLOAT32));
    let err = sanitize_weights(&mut w, &dense_cfg).expect_err("global scale");
    assert!(err.contains("global_scale"), "{err}");
}

/// The packed width is computed in i64: an fc input width near i32::MAX
/// times 8 bits overflows i32, which would panic (or wrap past the check)
/// rather than refuse the plane.
#[test]
fn sanitize_packed_width_does_not_overflow() {
    let mut cfg = RaonDFlash2Config::from_json(&tiny_glimmer_json(Some((32, 8)))).expect("config");
    let mut w = quantized_weights(&cfg, 53);
    cfg.target_feature_size = 1_000_000_000;
    let err = sanitize_weights(&mut w, &cfg).expect_err("oversized fc");
    assert!(err.contains("quantized fc"), "{err}");
}

/// The width peek reads `config.json` bounded: a FIFO in its place is
/// refused without blocking, as are the other pre-load config reads (#3954).
#[cfg(unix)]
#[test]
fn the_dflash2_config_reads_refuse_a_fifo() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("config.json");
    let c_path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).expect("c path");
    // SAFETY: `c_path` is a valid NUL-terminated path inside a temp dir this
    // test owns, and `mkfifo` only creates a filesystem entry at it.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    assert!(!RaonDFlash2Config::is_raon_dflash2_dir(dir.path()));
    assert!(RaonDFlash2Config::from_dir(dir.path()).is_none());
    assert_eq!(
        crate::drafter::peek_raon_dflash2_default_block_size(dir.path()),
        None
    );
    assert!(RaonDFlash2Drafter::load(dir.path()).is_err());
}

#[test]
fn the_glimmer_drafters_default_to_their_measured_width() {
    let cfg = RaonDFlash2Config::from_json(&glimmer_10_config()).expect("config");
    assert_eq!(
        cfg.default_verify_width(),
        super::LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH
    );
    // The packed 1.5 assistant does not parse in core, but its width does.
    let dir = tempfile::tempdir().expect("temp dir");
    let mut packed = glimmer_15_mlx_config();
    packed
        .as_object_mut()
        .expect("object")
        .remove("quantization");
    packed["quantization_config"] =
        json!({"quant_method": "fractional_q4", "bits": 4, "group_size": 256});
    std::fs::write(dir.path().join("config.json"), packed.to_string()).expect("config");
    assert_eq!(
        crate::drafter::peek_raon_dflash2_default_block_size(dir.path()),
        Some(super::LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH)
    );
}
