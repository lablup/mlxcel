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

//! Unit tests for the mixed-hidden (SpecForge) DFlash2 layout of issue
//! #3771: the published Qwen4-35B-A3B config, the refusals of what the
//! forward does not implement, the target gate, and the causal block mask.

use super::attention::sliding_causal_mask;
use super::config::{DFlash2FeatureLayout, MIXED_HIDDEN_DEFAULT_VERIFY_WIDTH, RaonDFlash2Config};
use super::drafter::RaonDFlash2Drafter;
use super::sanitize::sanitize_weights;
use super::tests::{Lcg, release_config, tiny_weights, values};
use crate::drafter::Drafter;
use crate::dtype;
use crate::ffi;
use crate::layers::{Embedding, UnifiedEmbedding};
use serde_json::json;

/// The published `RadixArk/Qwen4-35B-A3B-Dflash2` config (revision
/// cb9d9b21), reduced to the fields the loader reads or refuses on.
fn qwen4_config() -> serde_json::Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
        "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
        "tie_word_embeddings": false, "intermediate_size": 6144, "hidden_act": "silu",
        "rms_norm_eps": 1e-06, "use_gemma_norm": false, "num_attention_heads": 16,
        "is_causal": true,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "sliding_window": 2048, "use_sliding_window": true, "rope_theta": 10000000,
        "partial_rotary_factor": 1.0,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0,
                            "rope_type": "default", "use_fope": false},
        "rope_is_neox_style": true, "attention_sink_bias": false,
        "num_key_value_heads": 2, "head_dim": 128, "block_size": 8,
        "num_target_layers": null, "has_embed_tokens": false,
        "dflash_config": {
            "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": null, "mask_token_id": 248077, "mask_token": "<|MASK|>",
            "attention_mode": "gqa", "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
            "final_logit_softcapping": null, "projector_type": null,
            "attention_sink_bias": false, "attention_value_scale": null
        },
        "specforge_artifact": {"format": "sglang", "version": 1}
    })
}

#[test]
fn the_qwen4_config_parses_as_the_mixed_causal_layout() {
    let cfg = RaonDFlash2Config::from_json(&qwen4_config()).expect("published config loads");
    assert_eq!(cfg.layout, DFlash2FeatureLayout::MixedHidden);
    assert!(
        cfg.causal,
        "is_causal: true is a causal draft block (sglang)"
    );
    assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(cfg.target_streams_per_layer, 1);
    // `fc.weight` of the checkpoint is [2048, 10240]: one mixed row per tap.
    assert_eq!(cfg.target_feature_size, 5 * 2048);
    assert_eq!((cfg.block_size, cfg.window, cfg.conv_taps), (8, 2048, 2));
    assert_eq!((cfg.selector_top_k, cfg.selector_rank), (16, 256));
    assert_eq!(cfg.mask_token_id, 248077);
    assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert_eq!(
        cfg.default_verify_width(),
        MIXED_HIDDEN_DEFAULT_VERIFY_WIDTH
    );
    assert!(RaonDFlash2Config::is_raon_dflash2_config(&qwen4_config()));

    // A 40-layer, 2048-wide hyper-connection target with 248320 tokens feeds
    // it whatever its stream count; a tap past the depth, another width or
    // vocabulary does not, and neither does a plain-residual target of the
    // same widths (Qwen3.5-35B-A3B), which has no mixer to collapse.
    cfg.validate_target(40, Some(4), 2048, 248320)
        .expect("Qwen4-35B-A3B matches");
    for streams in [None, Some(1)] {
        let err = cfg
            .validate_target(40, streams, 2048, 248320)
            .expect_err("a plain-residual target of the same widths");
        assert!(err.contains("hyper-connection"), "{err}");
    }
    let err = cfg
        .validate_target(35, Some(4), 2048, 248320)
        .expect_err("layer 35 of 35");
    assert!(err.contains("target_layer_ids"), "{err}");
    let err = cfg
        .validate_target(40, Some(4), 2560, 248320)
        .expect_err("width");
    assert!(err.contains("hidden_size"), "{err}");
    let err = cfg
        .validate_target(40, Some(4), 2048, 259840)
        .expect_err("vocabulary");
    assert!(err.contains("vocab_size"), "{err}");
}

#[test]
fn the_raon_config_keeps_its_layout_and_values() {
    let cfg = RaonDFlash2Config::from_json(&release_config()).expect("release config loads");
    assert_eq!(cfg.layout, DFlash2FeatureLayout::PreMixerStreams);
    assert!(!cfg.causal);
    assert_eq!(cfg.target_streams_per_layer, 4);
    assert_eq!(cfg.target_feature_size, 51200);
    assert_eq!(cfg.window, 2048);
    assert_eq!(cfg.default_verify_width(), super::DEFAULT_VERIFY_WIDTH);
    // The Raon gate still counts streams.
    assert!(cfg.validate_target(25, Some(1), 2560, 259840).is_err());
}

#[test]
fn the_mixed_layout_refuses_what_the_forward_does_not_implement() {
    let cases: [(&str, &str, serde_json::Value); 12] = [
        (
            "output_multiplier",
            "dflash_config",
            json!({"output_multiplier": 2.0}),
        ),
        (
            "final_logit_softcapping",
            "dflash_config",
            json!({"final_logit_softcapping": 30.0}),
        ),
        (
            "attention_sink_bias",
            "",
            json!({"attention_sink_bias": true}),
        ),
        ("use_gemma_norm", "", json!({"use_gemma_norm": true})),
        ("has_embed_tokens", "", json!({"has_embed_tokens": true})),
        (
            "attention_mode",
            "dflash_config",
            json!({"attention_mode": "mla"}),
        ),
        (
            "layer_types",
            "",
            json!({"layer_types": ["full_attention", "sliding_attention", "sliding_attention",
                                   "sliding_attention", "sliding_attention"]}),
        ),
        ("sliding_window", "", json!({"sliding_window": null})),
        (
            "use_sliding_window",
            "",
            json!({"use_sliding_window": false}),
        ),
        (
            "rope_scaling.rope_type",
            "",
            json!({"rope_scaling": {"rope_theta": 10000000, "rope_type": "yarn"}}),
        ),
        (
            "rope_parameters.use_fope",
            "",
            json!({"rope_parameters": {"rope_theta": 10000000, "use_fope": true}}),
        ),
        ("disagree", "dflash_config", json!({"causal": false})),
    ];
    for (field, block, patch) in cases {
        let mut c = qwen4_config();
        for (k, v) in patch.as_object().expect("object") {
            if block.is_empty() {
                c[k] = v.clone();
            } else {
                c[block][k] = v.clone();
            }
        }
        let err = RaonDFlash2Config::from_json(&c).expect_err(field);
        assert!(err.contains(field), "{field}: {err}");
    }
    // An explicit non-causal mixed drafter is served non-causally.
    let mut c = qwen4_config();
    c["is_causal"] = json!(false);
    assert!(!RaonDFlash2Config::from_json(&c).expect("loads").causal);
}

#[test]
fn sliding_causal_mask_opens_the_context_and_the_rows_before_each_row() {
    // Three context positions, a three-row block, window 4: row i sees the
    // keys whose relative position is in (i - 4, i].
    let mask = values(&sliding_causal_mask(3, 3, 4, dtype::FLOAT32));
    let open = |v: f32| v == 0.0;
    #[rustfmt::skip]
    let expected = [
        // ctx -3 -2 -1 | block 0  1  2
        true, true, true,   true, false, false,
        false, true, true,  true, true, false,
        false, false, true, true, true, true,
    ];
    let got: Vec<bool> = mask.iter().map(|&v| open(v)).collect();
    assert_eq!(got, expected);
    assert!(mask.iter().all(|&v| v == 0.0 || v == f32::NEG_INFINITY));
}

fn tiny_mixed_drafter(seed: u64, causal: bool) -> (RaonDFlash2Drafter, RaonDFlash2Config) {
    let c = json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": causal,
        "layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 16,
        "dflash_config": {
            "block_size": 6, "conv_group_size": 4, "conv_kernel_size": 2,
            "mask_token_id": 31, "selector_rank": 4, "selector_top_k": 3,
            "target_layer_ids": [0, 2]
        },
        "head_dim": 4, "hidden_size": 8, "intermediate_size": 12,
        "num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 10000.0},
        "vocab_size": 32
    });
    let cfg = RaonDFlash2Config::from_json(&c).expect("tiny mixed config");
    let mut weights = tiny_weights(&cfg, seed);
    sanitize_weights(&mut weights, &cfg).expect("inventory complete");
    let mut drafter = RaonDFlash2Drafter::from_weights(&weights, cfg.clone()).expect("builds");
    let embed = Lcg(seed ^ 0x51).array(&[cfg.vocab_size as i32, cfg.hidden_size as i32], 0.5);
    drafter.model.embed_tokens = Some(UnifiedEmbedding::Regular(Embedding::new(embed)));
    (drafter, cfg)
}

/// Under a causal block, row `j` reads only rows `0..=j` (attention, the
/// grouped convolution and the selector chain are all causal), so a narrower
/// block proposes exactly the head of a wider one. The non-causal drafter
/// lets the trailing masks move the earlier rows, which is what makes the
/// mask observable.
#[test]
fn a_causal_block_proposes_the_head_of_a_wider_block() {
    let sampler = crate::generate::SamplingConfig::default();
    let draft = |causal: bool, width: usize| {
        let (mut drafter, cfg) = tiny_mixed_drafter(13, causal);
        assert!(drafter.is_mixed_hidden_dflash2() && !drafter.is_raon_dflash2());
        let feats = Lcg(17).array(&[1, 7, cfg.target_feature_size as i32], 1.0);
        drafter
            .draft_block(5, Some(&feats), width, &sampler)
            .expect("drafts")
    };
    let wide = draft(true, 6);
    for width in 2..6 {
        assert_eq!(draft(true, width), wide[..width - 1], "width {width}");
    }
    let differs = (2..6).any(|width| draft(false, width) != draft(false, 6)[..width - 1]);
    assert!(
        differs,
        "the non-causal block should let later rows reach earlier ones"
    );
}

#[test]
fn mixed_features_of_the_vendor_width_are_a_draft_error() {
    let (mut drafter, cfg) = tiny_mixed_drafter(3, true);
    let sampler = crate::generate::SamplingConfig::default();
    // Four streams per tap, the vendor width, is not what `fc` reads.
    let wide = ffi::ones(&[1, 2, 4 * cfg.target_feature_size as i32], dtype::FLOAT32);
    let err = drafter
        .draft_block(1, Some(&wide), 4, &sampler)
        .expect_err("vendor-width features");
    assert!(err.to_string().contains("wide"), "{err}");
}

/// A target whose embedding table is 4-bit quantized, as the released
/// Qwen4-35B-A3B MLX conversions are.
struct QuantizedTableTarget {
    embed: UnifiedEmbedding,
    layers: usize,
}

impl crate::generate::LanguageModel for QuantizedTableTarget {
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
    fn residual_stream_count(&self) -> Option<usize> {
        Some(4)
    }
}

/// The pairing gate reads the hidden width off an embedded row: a 4-bit
/// table stores `hidden / 8` packed columns, which the drafter must not
/// mistake for the width (it did, and refused the real pairing).
#[test]
fn the_pairing_gate_reads_the_width_of_a_quantized_table() {
    let (vocab, hidden) = (32, 64);
    let table = Lcg(5).array(&[vocab, hidden], 0.5);
    let q = ffi::quantize_weights(&table, 64, 4);
    let mut weights = crate::weights::WeightMap::new();
    weights.insert("embed.weight".into(), ffi::quantized_weights_w(&q));
    weights.insert("embed.scales".into(), ffi::quantized_weights_scales(&q));
    weights.insert("embed.biases".into(), ffi::quantized_weights_biases(&q));
    let embed = UnifiedEmbedding::from_weights(&weights, "embed", 64, 4).expect("quantized table");
    assert_ne!(
        ffi::array_shape(embed.weight())[1],
        hidden,
        "the table is packed"
    );

    let c = json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": true,
        "layer_types": ["sliding_attention"], "sliding_window": 16,
        "dflash_config": {
            "block_size": 4, "conv_group_size": 16, "conv_kernel_size": 2,
            "mask_token_id": 31, "selector_rank": 4, "selector_top_k": 3,
            "target_layer_ids": [1, 3]
        },
        "head_dim": 16, "hidden_size": hidden, "intermediate_size": 32,
        "num_attention_heads": 4, "num_hidden_layers": 1, "num_key_value_heads": 2,
        "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000.0},
        "vocab_size": vocab
    });
    let cfg = RaonDFlash2Config::from_json(&c).expect("config");
    let mut w = tiny_weights(&cfg, 9);
    sanitize_weights(&mut w, &cfg).expect("inventory");
    let drafter = RaonDFlash2Drafter::from_weights(&w, cfg).expect("builds");
    let target = QuantizedTableTarget { embed, layers: 4 };
    drafter
        .validate_target_compat(&target)
        .expect("a quantized table of the drafter's width pairs");
    let shallow = QuantizedTableTarget {
        embed: target.embed.clone_shared(),
        layers: 3,
    };
    let err = drafter
        .validate_target_compat(&shallow)
        .expect_err("tap 3 of 3 layers");
    assert!(err.to_string().contains("target_layer_ids"), "{err}");
}
