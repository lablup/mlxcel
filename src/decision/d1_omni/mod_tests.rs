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

//! d1-omni detection, config and request checks, plus the helpers the other
//! d1-omni tests share.

use std::path::PathBuf;

use serde_json::{Value, json};

use super::prompt::Prefix;
use super::{D1_OMNI_MEDIA, D1_OMNI_TYPES, D1OmniConfig, MEDIA_EXCLUSIVE};
use crate::decision::loader::{DecisionKind, detect_decision_kind};
use crate::decision::{DecisionError, DecisionMedia, MediaPresence, Question, validate_questions};

/// `tests/fixtures/decision/d1_omni_parity.json`, generated from mlx-vlm by
/// `generate_d1_omni_fixture.py`.
pub(crate) fn fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/decision/d1_omni_parity.json"
    ))
    .expect("fixture parses")
}

/// The published `config.json` of `LiquidAI/d1-omni-600M`.
pub(crate) fn published_config() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/decision/d1_omni_config.json"
    ))
    .expect("config fixture parses")
}

/// `models/{name}` when it holds a complete checkpoint; `None` skips,
/// unless `MLXCEL_REQUIRE_MODELS` is set.
pub(crate) fn checkpoint(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join(name);
    let ready = dir.join("tokenizer.json").is_file()
        && dir.join("config.json").is_file()
        && dir.join("model.safetensors").is_file();
    if !ready {
        let reason = format!("models/{name} not present (mlxcel download LiquidAI/d1-omni-600M)");
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
        }
        eprintln!("skipping: {reason}");
    }
    ready.then_some(dir)
}

/// The cats photo the README's image example uses.
pub(crate) fn cats() -> image::DynamicImage {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sam3/cats.png");
    image::DynamicImage::ImageRgb8(image::open(path).expect("cats decodes").to_rgb8())
}

/// The README's speech clip, decoded the way the server and CLI decode it.
pub(crate) fn speech() -> Vec<f32> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/audio/speech.flac");
    let bytes = std::fs::read(path).expect("speech fixture reads");
    crate::decision::media::decode_audio_16k(&bytes).expect("speech decodes")
}

/// The media a fixture request names.
pub(crate) fn request_media(request: &Value) -> DecisionMedia {
    match request["media"].as_str() {
        Some("images") => DecisionMedia {
            images: vec![cats()],
            ..DecisionMedia::default()
        },
        Some("audio") => DecisionMedia {
            audio: Some(speech()),
            ..DecisionMedia::default()
        },
        _ => DecisionMedia::default(),
    }
}

/// `questions` through the shared validation, as `predict` sees them.
pub(crate) fn validated(questions: &Value, media: MediaPresence) -> Vec<(String, Question)> {
    validate_questions(
        D1_OMNI_TYPES,
        D1_OMNI_MEDIA,
        Some(&json!("state")),
        questions,
        media,
    )
    .expect("valid questions")
}

pub(crate) fn question(spec: Value) -> Question {
    validated(&json!({ "q": spec }), MediaPresence::default())
        .remove(0)
        .1
}

#[test]
fn the_published_config_is_detected_as_d1_omni() {
    assert_eq!(
        detect_decision_kind(&published_config()).expect("detected"),
        DecisionKind::D1Omni
    );
    assert_eq!(DecisionKind::D1Omni.as_str(), "d1_omni");
}

/// d1-omni's `auto_map` names `modeling_d1.D1OmniModel`: the LFM2.5-VL d1
/// detector (an `lfm2_vl` model type with a `D1Model` auto_map) must not
/// claim it, and d1-omni's arm must not claim the LFM2.5-VL d1 config.
#[test]
fn d1_omni_and_lfm2_vl_d1_do_not_claim_each_other() {
    assert!(!crate::decision::d1::is_d1_config(&published_config()));
    let lfm2_vl_d1 = json!({
        "model_type": "lfm2_vl",
        "auto_map": {"AutoModel": "modeling_d1.D1Model"},
    });
    assert_eq!(
        detect_decision_kind(&lfm2_vl_d1).expect("detected"),
        DecisionKind::D1
    );
}

#[test]
fn config_reads_the_lengths_and_temperatures() {
    let config = D1OmniConfig::from_config(&published_config());
    assert_eq!(config.max_length, 16384);
    assert_eq!(config.image_text_length, 896);
    assert_eq!(config.audio_text_length, 15360);
    assert_eq!(config.head_layers, 2);
    let choice = config.temperatures["choice:2"].as_f64().expect("number");
    assert!((choice - 1.746_514_558_792_114_3).abs() < 1e-12, "{choice}");
}

#[test]
fn text_length_follows_the_media_and_refuses_a_full_context() {
    let config = D1OmniConfig::from_config(&published_config());
    assert_eq!(config.text_length(Prefix::Text, 0), Ok(16384));
    assert_eq!(config.text_length(Prefix::Images, 234), Ok(896));
    assert_eq!(config.text_length(Prefix::Images, 16000), Ok(384));
    assert_eq!(config.text_length(Prefix::Audio, 131), Ok(15360));
    assert_eq!(config.text_length(Prefix::Audio, 2000), Ok(14384));
    assert_eq!(
        config.text_length(Prefix::Images, 16330),
        Err(DecisionError::InvalidInput(
            "the media take 16330 of the 16384 positions; send fewer images".to_string()
        ))
    );
}

#[test]
fn declarations_are_choice_score_bool_over_images_and_audio() {
    use crate::decision::{MediaKind, QuestionKind};
    assert_eq!(
        D1_OMNI_TYPES,
        &[
            QuestionKind::Choice,
            QuestionKind::Score,
            QuestionKind::Bool
        ]
    );
    assert_eq!(D1_OMNI_MEDIA, &[MediaKind::Image, MediaKind::Audio]);
    assert_eq!(MEDIA_EXCLUSIVE, fixture()["exclusivity_error"]);
}

/// A quantized head triple is checked against its declared packing at
/// load: a scales plane that matches no packing is an error naming the
/// tensor (before the fix it reached MLX's `dequantize`, whose C++ exception
/// aborts the process).
#[test]
fn a_misshaped_quantized_head_tensor_fails_at_load() {
    let mut head = mlxcel_core::weights::WeightMap::new();
    let prefix = "head.head.layers.0.linear1";
    // 8-bit, group 64: `[8, 16]` packed words are 64 inputs, one group.
    head.insert(
        format!("{prefix}.weight"),
        mlxcel_core::zeros(&[8, 16], mlxcel_core::dtype::UINT32),
    );
    head.insert(
        format!("{prefix}.scales"),
        mlxcel_core::zeros(&[8, 3], mlxcel_core::dtype::FLOAT32),
    );
    head.insert(
        format!("{prefix}.biases"),
        mlxcel_core::zeros(&[8, 5], mlxcel_core::dtype::FLOAT32),
    );
    let error = super::dequantize_head(head, 64, 8)
        .err()
        .expect("a misshaped head triple is refused");
    assert!(error.to_string().contains(prefix), "{error}");
}

/// A well-formed quantized head triple still dequantizes to its dense
/// `[out, in]` weight, with the scales and biases dropped.
#[test]
fn a_quantized_head_tensor_dequantizes_to_its_dense_weight() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dense: Vec<f32> = (0..8 * 64).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
    let dense = mlxcel_core::from_slice_f32(&dense, &[8, 64]);
    let packed = mlxcel_core::quantize_weights(&dense, 64, 8);
    let prefix = "head.head.layers.0.linear1";
    let mut head = mlxcel_core::weights::WeightMap::new();
    head.insert(
        format!("{prefix}.weight"),
        mlxcel_core::quantized_weights_w(&packed),
    );
    head.insert(
        format!("{prefix}.scales"),
        mlxcel_core::quantized_weights_scales(&packed),
    );
    head.insert(
        format!("{prefix}.biases"),
        mlxcel_core::quantized_weights_biases(&packed),
    );
    let head = super::dequantize_head(head, 64, 8).expect("a valid triple dequantizes");
    assert!(!head.contains_key(&format!("{prefix}.scales")));
    assert!(!head.contains_key(&format!("{prefix}.biases")));
    let weight = &head[&format!("{prefix}.weight")];
    assert_eq!(mlxcel_core::array_shape(weight), [8, 64]);
    let got = mlxcel_core::utils::array_to_vec_f32(weight);
    let want = mlxcel_core::utils::array_to_vec_f32(&dense);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(worst < 1e-2, "dequantized weight is off by {worst}");
}

/// The f32 checkpoint for the request-limit tests, serialized with the
/// other checkpoint tests.
fn limits_model() -> Option<super::D1OmniModel> {
    let dir = checkpoint("d1-omni-600m")?;
    Some(super::D1OmniModel::load(&dir).expect("d1-omni f32 loads"))
}

fn bool_questions(media: MediaPresence) -> Vec<(String, Question)> {
    validated(
        &json!({"q": {"type": "bool", "instructions": "Is anyone speaking?"}}),
        media,
    )
}

/// A 1 x 400000 strip fits the 16384 positions but would run one SigLIP2
/// crop of about 40000 patches: it is refused as invalid input before the tower.
#[test]
fn a_narrow_strip_image_is_refused_before_the_tower() {
    let _serial = crate::test_support::checkpoint_serial::decision_checkpoint_serial();
    let Some(model) = limits_model() else {
        return;
    };
    let strip = image::DynamicImage::new_rgb8(400_000, 1);
    let media = DecisionMedia {
        images: vec![strip],
        ..DecisionMedia::default()
    };
    let questions = bool_questions(MediaPresence {
        images: true,
        ..MediaPresence::default()
    });
    match model.distributions(None, &questions, &media) {
        Err(DecisionError::InvalidInput(message)) => {
            assert!(message.starts_with("images[0]: "), "{message}");
            assert!(message.contains("too narrow"), "{message}");
        }
        other => panic!("expected InvalidInput, got {:?}", other.map(|r| r.1)),
    }
}

/// A NaN or infinite sample is the caller's input error (400), not a NaN
/// answer the shared result check reports as a 500.
#[test]
fn non_finite_audio_is_invalid_input() {
    let _serial = crate::test_support::checkpoint_serial::decision_checkpoint_serial();
    let Some(model) = limits_model() else {
        return;
    };
    let questions = bool_questions(MediaPresence {
        audio: true,
        ..MediaPresence::default()
    });
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut samples = vec![0.01f32; 16_000];
        samples[4_000] = bad;
        let media = DecisionMedia {
            audio: Some(samples),
            ..DecisionMedia::default()
        };
        match model.distributions(None, &questions, &media) {
            Err(DecisionError::InvalidInput(message)) => {
                assert_eq!(message, super::audio::NON_FINITE_AUDIO);
            }
            other => panic!("{bad}: expected InvalidInput, got {:?}", other.map(|r| r.1)),
        }
    }
}

/// An all-zero clip (numerically ill-conditioned upstream) and a clip
/// shorter than half a second are scored without a crash, and the planned
/// prefix length is the one the audio tower produces.
#[test]
fn silent_and_short_audio_do_not_crash() {
    let _serial = crate::test_support::checkpoint_serial::decision_checkpoint_serial();
    let Some(model) = limits_model() else {
        return;
    };
    let questions = bool_questions(MediaPresence {
        audio: true,
        ..MediaPresence::default()
    });
    for samples in [vec![0.0f32; 32_000], vec![0.05f32; 10]] {
        let len = samples.len();
        let media = DecisionMedia {
            audio: Some(samples),
            ..DecisionMedia::default()
        };
        match model.distributions(None, &questions, &media) {
            Ok((p, _)) => assert_eq!(p[0].len(), 2, "{len} samples"),
            Err(DecisionError::InvalidInput(message)) => {
                assert_eq!(message, super::audio::NON_FINITE_AUDIO, "{len} samples");
            }
            Err(error) => panic!("{len} samples: {error:?}"),
        }
    }
}
