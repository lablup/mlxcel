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
