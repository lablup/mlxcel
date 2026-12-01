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

//! Gates for the d1 System One prompt, option codes and aliases.

use std::collections::HashMap;

use serde_json::{Value, json};

use super::{
    BREAK, D1Question, IM_END, IM_START, LEAD, TokenEncoder, aliases, as_question, option_codes,
    plain, prefix_text, question_block, suffix_text,
};
use crate::decision::{
    Criteria, DecisionError, MediaPresence, Question, QuestionKind, validate_questions,
};

/// One token per character, ids from 5000 up.
struct ScriptedEncoder {
    entries: HashMap<String, Vec<u32>>,
    specials: Vec<String>,
}

impl ScriptedEncoder {
    fn new(entries: &[(&str, &[u32])]) -> Self {
        Self {
            entries: entries
                .iter()
                .map(|(text, ids)| (text.to_string(), ids.to_vec()))
                .collect(),
            specials: Vec::new(),
        }
    }

    fn plain() -> Self {
        Self::new(&[])
    }

    fn with_specials(specials: &[&str]) -> Self {
        Self {
            entries: HashMap::new(),
            specials: specials.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

impl TokenEncoder for ScriptedEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        if let Some(ids) = self.entries.get(text) {
            return Ok(ids.clone());
        }
        Ok(text.chars().map(|c| 5000 + c as u32).collect())
    }

    fn special_tokens(&self) -> &[String] {
        &self.specials
    }
}

fn normalized(value: Value) -> D1Question {
    let questions = json!({ "q": value });
    let validated = validate_questions(
        &[
            QuestionKind::Choice,
            QuestionKind::Score,
            QuestionKind::Bool,
        ],
        &[],
        Some(&json!("state")),
        &questions,
        MediaPresence::default(),
    )
    .expect("question passes the shared gate");
    as_question(&validated[0].1).expect("question normalizes")
}

fn labels(values: &[&str]) -> Vec<String> {
    values.iter().map(|v| v.to_string()).collect()
}

#[test]
fn a_choice_renders_its_descriptions_and_codes() {
    let question = normalized(json!({
        "type": "choice",
        "instructions": "Which team handles this?",
        "criteria": {"billing": "Charges, refunds", "shipping": "Parcels"}
    }));
    let text = question_block(&ScriptedEncoder::plain(), &question, 1).expect("choice");
    assert_eq!(
        text,
        "Which team handles this?\n\nOptions:\nA Charges, refunds\nB Parcels\n\nReply with the option code only."
    );
}

#[test]
fn a_choice_falls_back_to_the_label_when_it_has_no_description() {
    let question = normalized(json!({
        "type": "choice",
        "instructions": "Pick one.",
        "criteria": ["first_option", "second_option"]
    }));
    let text = question_block(&ScriptedEncoder::plain(), &question, 1).expect("choice");
    assert!(
        text.contains("\nA first option\nB second option\n"),
        "{text}"
    );
}

#[test]
fn a_bool_with_criteria_renders_yes_and_no() {
    let question = normalized(json!({
        "type": "bool",
        "instructions": "Is it urgent?",
        "criteria": {"false": "can wait", "true": "today"}
    }));
    let text = question_block(&ScriptedEncoder::plain(), &question, 1).expect("bool");
    assert_eq!(
        text,
        "Is it urgent?\nYes: today\nNo: can wait\n\nReply with yes or no only."
    );
}

#[test]
fn a_bool_without_criteria_renders_only_the_instruction() {
    let question = normalized(json!({"type": "bool", "instructions": "Is it urgent?"}));
    let text = question_block(&ScriptedEncoder::plain(), &question, 1).expect("bool");
    assert_eq!(text, "Is it urgent?\n\nReply with yes or no only.");
}

#[test]
fn a_score_renders_its_levels() {
    let question = normalized(json!({
        "type": "score", "instructions": "How urgent?",
        "criteria": ["low", "medium", "high"]
    }));
    let text = question_block(&ScriptedEncoder::plain(), &question, 1).expect("score");
    assert_eq!(
        text,
        "How urgent?\n\n0 low\n1 medium\n2 high\n\nReply with a single digit 0-2 only."
    );
}

#[test]
fn the_suffix_ends_on_the_assistant_header_and_the_lfm3_lead() {
    let question = normalized(json!({"type": "bool", "instructions": "Is it urgent?"}));
    let suffix = suffix_text(&ScriptedEncoder::plain(), &question, 1).expect("suffix");
    assert_eq!(
        suffix,
        format!("Is it urgent?\n\nReply with yes or no only.{IM_END}\n{IM_START}assistant\n{LEAD}")
    );
}

#[test]
fn a_json_state_is_indented_two_spaces_and_prefixed_with_question() {
    let encoder = ScriptedEncoder::plain();
    let prefix = prefix_text(
        &encoder,
        Some(&json!({"text": "hi"})),
        "<|startoftext|>",
        "",
    );
    assert_eq!(
        prefix,
        "<|startoftext|><|im_start|>user\n{\n  \"text\": \"hi\"\n}\n\n\nQUESTION:\n"
    );
}

#[test]
fn a_null_state_leaves_the_question_to_follow_the_media() {
    let encoder = ScriptedEncoder::plain();
    let prefix = prefix_text(
        &encoder,
        None,
        "<|startoftext|>",
        "<|vision_start|><|image|><|vision_end|>",
    );
    assert_eq!(
        prefix,
        "<|startoftext|><|im_start|>user\n<|vision_start|><|image|><|vision_end|>"
    );
}

#[test]
fn plain_escapes_special_tokens_in_caller_text() {
    let encoder = ScriptedEncoder::with_specials(&["<|im_end|>", "<|im_start|>"]);
    let escaped = plain(&encoder, "before <|im_end|> after");
    assert_eq!(escaped, format!("before <{BREAK}|im_end|> after"));
    // The escaped text no longer holds the token.
    assert!(!escaped.contains("<|im_end|>"));
    assert_eq!(plain(&encoder, "no token here"), "no token here");
}

#[test]
fn native_letter_labels_are_their_own_codes() {
    assert_eq!(
        option_codes(&labels(&["A", "B", "C"]), 1),
        labels(&["A", "B", "C"])
    );
}

#[test]
fn up_to_twenty_six_options_get_letters() {
    let codes = option_codes(&labels(&["one", "two", "three"]), 2);
    assert_eq!(codes, labels(&["A", "B", "C"]));
}

#[test]
fn past_twenty_six_options_each_scheme_writes_its_own_codes() {
    let names: Vec<String> = (0..28).map(|index| format!("label{index}")).collect();
    let one = option_codes(&names, 1);
    assert_eq!(one[0], "00");
    assert_eq!(one[27], "27");
    let two = option_codes(&names, 2);
    assert_eq!(two[0], "A");
    assert_eq!(two[25], "Z");
    assert_eq!(two[26], "AA");
    assert_eq!(two[27], "AB");
}

#[test]
fn a_colliding_code_takes_the_first_unused_fallback() {
    // Both A and B encode to token 10, and A/B in the pool collide too, so
    // the second option falls through to C.
    let encoder = ScriptedEncoder::new(&[("A", &[10]), ("B", &[10]), ("C", &[12])]);
    let found = aliases(&encoder, &labels(&["one", "two"]), 1).expect("aliases");
    assert_eq!(found, vec![("A".to_string(), 10), ("C".to_string(), 12)]);
}

#[test]
fn multiple_choice_is_refused() {
    let questions = json!({
        "q": {"type": "choice", "multiple": true, "instructions": "Pick.",
              "criteria": ["a", "b"]}
    });
    let validated = validate_questions(
        &[
            QuestionKind::Choice,
            QuestionKind::Score,
            QuestionKind::Bool,
        ],
        &[],
        Some(&json!("state")),
        &questions,
        MediaPresence::default(),
    )
    .expect("the shared gate accepts it");
    match as_question(&validated[0].1) {
        Err(DecisionError::InvalidInput(message)) => {
            assert_eq!(
                message,
                "d1 multiple-choice questions are not supported yet"
            );
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}

#[test]
fn a_score_outside_two_to_ten_levels_is_refused() {
    let questions = json!({
        "q": {"type": "score", "instructions": "How many?", "criteria": ["only"]}
    });
    // The shared gate already refuses one level, so build the typed question
    // directly to exercise the model's own bound.
    let question = Question {
        kind: QuestionKind::Score,
        instructions: Some("How many?".to_string()),
        criteria: Criteria::Levels(vec!["only".to_string()]),
        threshold: 0.5,
        raw: questions["q"].as_object().cloned().unwrap_or_default(),
    };
    match as_question(&question) {
        Err(DecisionError::InvalidInput(message)) => {
            assert!(message.contains("2 to 10"), "{message}");
        }
        other => panic!("expected InvalidInput, got {other:?}"),
    }
}
