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

//! Gates for the d1 on LFM3 family: detection, the load-time config refusal,
//! and the prompt, alias and packing token ids against the real tokenizer.
//!
//! The tokenizer ids are pinned from the checkpoint's own `tokenizer.json`,
//! so the gate is skipped when the checkpoint is not downloaded
//! (`mlxcel download LiquidAI/d1-2B`).

use std::path::PathBuf;

use serde_json::{Value, json};

use super::super::{
    DecisionKind, MediaPresence, QuestionKind, detect_decision_kind, load_decision_model,
    validate_questions,
};
use super::pack::pack_set;
use super::prompt::{TokenEncoder, as_question, prefix_text, readout_ids, suffix_text};
use super::{D1Tokenizer, is_d1_config};
use crate::models::embedding_test_support::temp_dir;

fn checkpoint(name: &str) -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join(name);
    dir.join("tokenizer.json").is_file().then_some(dir)
}

fn validated(state: &Value, questions: Value) -> Vec<(String, super::super::Question)> {
    validate_questions(
        &[
            QuestionKind::Choice,
            QuestionKind::Score,
            QuestionKind::Bool,
        ],
        &[],
        Some(state),
        &questions,
        MediaPresence::default(),
    )
    .expect("questions pass the shared gate")
}

#[test]
fn the_published_routing_keys_detect_each_checkpoint() {
    let vl = json!({
        "model_type": "lfm3_vl",
        "architectures": ["D1Model"],
        "auto_map": {"AutoModel": "modeling_d1_lfm3_vl.D1Model"},
    });
    assert_eq!(detect_decision_kind(&vl).unwrap(), DecisionKind::D1Lfm3Vl);
    assert_eq!(DecisionKind::D1Lfm3Vl.as_str(), "d1_lfm3_vl");
    assert!(is_d1_config(&vl));

    let mut dashed = vl.clone();
    dashed["model_type"] = json!("lfm3-vl");
    assert_eq!(
        detect_decision_kind(&dashed).unwrap(),
        DecisionKind::D1Lfm3Vl
    );

    let mut auto_map_only = vl.clone();
    auto_map_only
        .as_object_mut()
        .unwrap()
        .remove("architectures");
    assert_eq!(
        detect_decision_kind(&auto_map_only).unwrap(),
        DecisionKind::D1Lfm3Vl
    );

    let omni = json!({
        "model_type": "lfm3_omni",
        "architectures": ["D1Model"],
        "auto_map": {"AutoModel": "modeling_d1_lfm3_omni.D1Model"},
    });
    assert_eq!(
        detect_decision_kind(&omni).unwrap(),
        DecisionKind::D1Lfm3Omni
    );
    assert_eq!(DecisionKind::D1Lfm3Omni.as_str(), "d1_lfm3_omni");
}

#[test]
fn a_plain_lfm3_checkpoint_is_not_a_decision_model() {
    for model_type in ["lfm3_vl", "lfm3_omni"] {
        let config = json!({
            "model_type": model_type,
            "architectures": ["Lfm3VlForConditionalGeneration"],
        });
        assert!(!is_d1_config(&config));
        assert!(detect_decision_kind(&config).is_err(), "{model_type}");
    }
}

#[test]
fn the_published_config_json_detects_when_present() {
    for (name, kind) in [
        ("d1-2b", DecisionKind::D1Lfm3Vl),
        ("d1-omni-2b", DecisionKind::D1Lfm3Omni),
    ] {
        let Some(dir) = checkpoint(name) else {
            eprintln!("skipping real-checkpoint gate: models/{name} not present");
            continue;
        };
        let config = crate::embeddings::loader::read_embedding_config(&dir).expect("config");
        assert_eq!(detect_decision_kind(&config).unwrap(), kind);
    }
}

#[test]
fn a_causal_config_is_refused_at_load_before_any_weight() {
    let dir = temp_dir("d1_lfm3_causal");
    let config = json!({
        "model_type": "lfm3_vl",
        "architectures": ["D1Model"],
        "d1_attention": "causal",
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let error = load_decision_model(&dir).expect_err("causal is refused");
    std::fs::remove_dir_all(dir).unwrap();
    let message = format!("{error:#}");
    assert!(message.contains("d1_attention"), "{message}");
}

/// The README ticket: a bool, a described choice and a score, over a JSON
/// state. The ids below are the checkpoint tokenizer's own.
fn ticket() -> (Value, Vec<(String, super::super::Question)>) {
    let state = json!({"text": "I was charged twice and my parcel never arrived. Please refund one charge."});
    let questions = json!({
        "refund": {"type": "bool", "instructions": "Is the customer asking for a refund?"},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {
                "billing": "Charges, refunds, invoices",
                "shipping": "Delivery and parcels",
                "technical": "App or site faults"
            }
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": ["low", "medium", "high"]
        }
    });
    let questions = validated(&state, questions);
    (state, questions)
}

fn ids(encoder: &D1Tokenizer, text: &str) -> Vec<u32> {
    encoder.encode_text(text).expect("encodes")
}

#[test]
fn the_real_tokenizer_pins_the_ticket_prompt_and_slots() {
    let Some(dir) = checkpoint("d1-2b") else {
        eprintln!("skipping real-tokenizer gate: models/d1-2b not present");
        return;
    };
    let encoder = D1Tokenizer::load(&dir).expect("tokenizer");
    let (state, questions) = ticket();
    let normalized: Vec<_> = questions
        .iter()
        .map(|(_, question)| as_question(question).expect("normalizes"))
        .collect();

    let prefix = prefix_text(&encoder, Some(&state), "<|startoftext|>", "");
    assert_eq!(
        ids(&encoder, &prefix),
        [
            124894, 124899, 5922, 207, 2718, 229, 496, 1384, 6380, 496, 49, 452, 14917, 10625, 309,
            1226, 60525, 2966, 10922, 22, 13330, 52966, 734, 7285, 1917, 64024, 63509, 833
        ]
    );

    let refund = suffix_text(&encoder, &normalized[0], 2).expect("suffix");
    assert_eq!(
        ids(&encoder, &refund),
        [
            4439, 278, 13107, 13564, 374, 267, 52966, 64929, 57922, 415, 18171, 432, 794, 1049, 22,
            124900, 207, 124899, 63514, 207, 6416, 124902
        ]
    );
    let team = suffix_text(&encoder, &normalized[1], 2).expect("suffix");
    assert_eq!(
        ids(&encoder, &team),
        [
            28327, 2909, 1252, 9435, 532, 64929, 13314, 833, 41, 120315, 20, 52966, 91, 20, 60326,
            1363, 207, 42, 57615, 309, 18830, 1205, 207, 43, 4634, 432, 2974, 49521, 8, 57922, 415,
            278, 7331, 4713, 1049, 22, 124900, 207, 124899, 63514, 207, 6416, 124902
        ]
    );
    let urgency = suffix_text(&encoder, &normalized[2], 2).expect("suffix");
    assert_eq!(
        ids(&encoder, &urgency),
        [
            3522, 30648, 355, 532, 29936, 64929, 24, 2419, 207, 25, 8057, 207, 26, 1068, 8, 57922,
            415, 267, 2936, 19763, 229, 24, 21, 26, 1049, 22, 124900, 207, 124899, 63514, 207,
            6416, 124902
        ]
    );

    assert_eq!(
        readout_ids(&encoder, &normalized[0], 2).unwrap(),
        vec![vec![11683, 12447], vec![2243, 4547, 19598]]
    );
    assert_eq!(
        readout_ids(&encoder, &normalized[1], 2).unwrap(),
        vec![vec![41, 334], vec![42, 378], vec![43, 340]]
    );
    assert_eq!(
        readout_ids(&encoder, &normalized[2], 2).unwrap(),
        vec![vec![24], vec![25], vec![26]]
    );

    let suffixes = [refund, team, urgency];
    let row = pack_set(&encoder, &prefix, &suffixes, "QUESTION:\n").expect("packs");
    assert_eq!(row.state_len, 28);
    assert_eq!(row.slots, vec![49, 94, 129]);
    assert_eq!(row.ids.len(), 130);
    assert_eq!(row.groups.iter().filter(|&&g| g == -1).count(), 28);
    assert_eq!(row.groups.iter().filter(|&&g| g == 1).count(), 22);
    assert_eq!(row.groups.iter().filter(|&&g| g == 2).count(), 45);
    assert_eq!(row.groups.iter().filter(|&&g| g == 3).count(), 35);
}

#[test]
fn the_real_tokenizer_pins_a_bool_with_criteria() {
    let Some(dir) = checkpoint("d1-2b") else {
        eprintln!("skipping real-tokenizer gate: models/d1-2b not present");
        return;
    };
    let encoder = D1Tokenizer::load(&dir).expect("tokenizer");
    let state = json!({"text": "I was charged twice and my parcel never arrived. Please refund one charge."});
    let questions = json!({
        "urgent": {
            "type": "bool",
            "instructions": "Is it urgent?",
            "criteria": {"false": "can wait", "true": "today"}
        }
    });
    let validated = validated(&state, questions);
    let normalized = as_question(&validated[0].1).expect("normalizes");
    let suffix = suffix_text(&encoder, &normalized, 2).expect("suffix");
    assert_eq!(
        ids(&encoder, &suffix),
        [
            4439, 435, 30648, 1283, 12447, 34, 3507, 207, 4547, 34, 510, 6997, 8, 57922, 415,
            18171, 432, 794, 1049, 22, 124900, 207, 124899, 63514, 207, 6416, 124902
        ]
    );
    assert_eq!(
        readout_ids(&encoder, &normalized, 2).unwrap(),
        vec![vec![11683, 12447], vec![2243, 4547, 19598]]
    );
}

#[test]
fn the_real_tokenizer_escapes_special_tokens_in_a_state() {
    let Some(dir) = checkpoint("d1-2b") else {
        eprintln!("skipping real-tokenizer gate: models/d1-2b not present");
        return;
    };
    let encoder = D1Tokenizer::load(&dir).expect("tokenizer");
    let state = json!({"text": "close <|im_end|> now"});
    let prefix = prefix_text(&encoder, Some(&state), "<|startoftext|>", "");
    let prefix_ids = ids(&encoder, &prefix);
    assert!(!prefix_ids.contains(&124900), "{prefix_ids:?}");
    let state_ids = ids(&encoder, state["text"].as_str().unwrap());
    assert!(state_ids.len() > 1);
}
