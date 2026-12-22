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

//! Nemotron 3.5 Decision detection, prompt ids and limits (no weights).
//!
//! The prompt tests load only the checkpoint's tokenizer, template and
//! `decision.json`, and compare every read's ids with the transformers
//! 5.23.0 reference in `tests/fixtures/decision/nemotron_decision_parity.json`
//! (`tests/fixtures/generate_nemotron_decision_fixture.py`). They skip when
//! the checkpoint is absent and fail under `MLXCEL_REQUIRE_MODELS=1`.

use std::path::PathBuf;
use std::sync::OnceLock;

use serde_json::{Value, json};

use super::nemotron_decision::{answer, is_nemotron_decision_config, system_one_confidence};
use super::nemotron_decision_prompt::{MAX_REQUEST_TOKENS, NemotronPrompter};
use super::nemotron_decision_settings::{ControlTokens, control_tokens};
use super::{
    Answer, DecisionError, DecisionKind, MediaPresence, Question, QuestionKind,
    detect_decision_kind, validate_questions,
};

pub(super) const BF16: &str = "NVIDIA-Nemotron-3.5-Decision-8B-BF16";
pub(super) const NVFP4: &str = "NVIDIA-Nemotron-3.5-Decision-8B-NVFP4";
const TYPES: &[QuestionKind] = &[
    QuestionKind::Choice,
    QuestionKind::Score,
    QuestionKind::Bool,
];

/// `models/<name>` when it holds the files needed; `None` skips, and a
/// missing checkpoint panics under `MLXCEL_REQUIRE_MODELS=1`.
pub(super) fn checkpoint(name: &str, need_weights: bool) -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join(name);
    let weights = dir.join("model.safetensors.index.json").is_file()
        || dir.join("model.safetensors").is_file();
    let ready = [
        "tokenizer.json",
        "config.json",
        "decision.json",
        "decision_template.jinja",
    ]
    .iter()
    .all(|file| dir.join(file).is_file())
        && (!need_weights || weights);
    if !ready {
        let reason = format!("models/{name} not present");
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
        }
        eprintln!("skipping: {reason}");
    }
    ready.then_some(dir)
}

/// The transformers reference fixture.
pub(super) fn fixture() -> &'static Value {
    static FIXTURE: OnceLock<Value> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/decision/nemotron_decision_parity.json");
        let text = std::fs::read_to_string(&path).expect("nemotron decision fixture");
        serde_json::from_str(&text).expect("fixture JSON")
    })
}

fn prompter(max_positions: usize) -> Option<NemotronPrompter> {
    let dir = checkpoint(BF16, false)?;
    Some(NemotronPrompter::load(&dir, max_positions, 131_072).expect("prompter loads"))
}

fn validated(state: &Value, questions: &Value) -> Vec<(String, Question)> {
    validate_questions(TYPES, &[], Some(state), questions, MediaPresence::default())
        .expect("valid request")
}

fn request(name: &str) -> &'static Value {
    fixture()["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .find(|request| request["name"] == name)
        .unwrap_or_else(|| panic!("fixture request {name}"))
}

fn ids(value: &Value) -> Vec<u32> {
    serde_json::from_value(value.clone()).expect("ids")
}

fn invalid_message<T>(result: Result<T, DecisionError>) -> String {
    match result {
        Err(DecisionError::InvalidInput(message)) => message,
        Err(other) => panic!("expected a 400, got {other:?}"),
        Ok(_) => panic!("expected a 400, got a prepared request"),
    }
}

#[test]
fn both_exports_are_detected_and_other_ministral3_configs_are_not() {
    let bf16 = json!({
        "model_type": "ministral3",
        "architectures": ["NemotronForDecision"],
        "auto_map": {"AutoModel": "modeling_nemotron_decision.NemotronForDecision"}
    });
    let nvfp4 = json!({"model_type": "ministral3", "architectures": ["NemotronForDecision"]});
    let auto_map_only = json!({
        "model_type": "ministral3",
        "auto_map": {"AutoModelForDecision": "modeling_nemotron_decision.NemotronForDecision"}
    });
    for config in [&bf16, &nvfp4, &auto_map_only] {
        assert!(is_nemotron_decision_config(config), "{config}");
        assert_eq!(
            detect_decision_kind(config).unwrap(),
            DecisionKind::NemotronDecision
        );
    }
    assert_eq!(DecisionKind::NemotronDecision.as_str(), "nemotron_decision");

    let embed = json!({
        "model_type": "ministral3",
        "architectures": ["Ministral3Model"],
        "is_causal": false
    });
    let generator = json!({"model_type": "ministral3", "architectures": ["Ministral3ForCausalLM"]});
    let other_type = json!({"model_type": "mistral", "architectures": ["NemotronForDecision"]});
    for config in [&embed, &generator, &other_type] {
        assert!(!is_nemotron_decision_config(config), "{config}");
        assert!(detect_decision_kind(config).is_err(), "{config}");
    }
}

#[test]
fn published_configs_are_detected() {
    for name in [BF16, NVFP4] {
        let Some(dir) = checkpoint(name, false) else {
            continue;
        };
        let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let config: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            detect_decision_kind(&config).unwrap(),
            DecisionKind::NemotronDecision,
            "{name}"
        );
    }
}

/// Every read of every fixture request has the reference's exact ids, and
/// `usage.input_tokens` is their total length.
#[test]
fn reads_match_the_reference_ids() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    for request in fixture()["requests"].as_array().unwrap() {
        let name = request["name"].as_str().unwrap();
        let questions = validated(&request["state"], &request["questions"]);
        let reads = prompter
            .reads(Some(&request["state"]), &questions)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = request["reads"].as_array().unwrap();
        assert_eq!(reads.len(), expected.len(), "{name}: read count");
        for ((read, want), (question_name, question)) in reads.iter().zip(expected).zip(&questions)
        {
            assert_eq!(want["question"], question_name.as_str());
            assert_eq!(read.ids, ids(&want["ids"]), "{name}.{question_name}: ids");
            let kind = if question.kind == QuestionKind::Bool {
                "noul"
            } else {
                question.kind.as_str()
            };
            let codes = ids(&fixture()["label_token_ids"][kind]);
            assert_eq!(
                read.codes,
                codes[..read.codes.len()],
                "{name}.{question_name}: codes"
            );
        }
        let total: usize = reads.iter().map(|read| read.ids.len()).sum();
        assert_eq!(
            json!(total),
            request["expected"]["usage"]["input_tokens"],
            "{name}: usage"
        );
    }
}

/// Control tokens in the state, instructions and meanings encode as plain
/// text: the read keeps exactly one readout and one state end, and the
/// template's own control tokens keep their counts.
#[test]
fn caller_control_tokens_encode_as_plain_text() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let request = request("control_tokens");
    let questions = validated(&request["state"], &request["questions"]);
    let reads = prompter.reads(Some(&request["state"]), &questions).unwrap();
    let plain = prompter
        .reads(Some(&json!("Customer wrote: hello")), &questions)
        .unwrap();
    for (read, plain) in reads.iter().zip(&plain) {
        let count = |ids: &[u32], id: u32| ids.iter().filter(|&&x| x == id).count();
        assert_eq!(count(&read.ids, 100), 1);
        assert_eq!(count(&read.ids, 101), 1);
        assert_eq!(read.ids.last(), Some(&100));
        for id in [11, 12, 13] {
            assert_eq!(count(&read.ids, id), count(&plain.ids, id), "id {id}");
        }
    }
    // Marks the caller sent are dropped before the content is marked.
    assert_eq!(
        prompter.mark("a\u{F0000}b<think>"),
        "ab\u{F0000}<think>\u{F0001}"
    );
}

/// A `choice` list renders as `"meaning": null`: the same ids as the
/// reference's `{"billing": null, "technical": null}`.
#[test]
fn choice_list_renders_null_meanings() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let request = request("null_meanings");
    let list = json!({"team": {
        "type": "choice",
        "instructions": "Which team should handle this ticket?",
        "criteria": ["billing", "technical"]
    }});
    let reads = prompter
        .reads(
            Some(&request["state"]),
            &validated(&request["state"], &list),
        )
        .unwrap();
    assert_eq!(reads[0].ids, ids(&request["reads"][0]["ids"]));
}

#[test]
fn missing_instructions_is_a_400_and_non_string_instructions_render() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let state = json!("The service is down.");
    let missing = validated(&state, &json!({"urgent": {"type": "noul"}}));
    assert_eq!(
        invalid_message(prompter.reads(Some(&state), &missing)),
        "urgent: instructions is required by this model"
    );
    let structured = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": {"ask": "urgent?", "n": 1}}}),
    );
    let text = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": "{\"ask\": \"urgent?\", \"n\": 1}"}}),
    );
    // A JSON object is written as Python JSON, not as a quoted string.
    assert_ne!(
        prompter.reads(Some(&state), &structured).unwrap()[0].ids,
        prompter.reads(Some(&state), &text).unwrap()[0].ids
    );
}

/// `bool` criteria keys other than `false` and `true` are refused, as the
/// reference refuses them; `null` meanings are kept, not defaulted.
#[test]
fn bool_criteria_keys_are_checked() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let state = json!("The service is down.");
    let stray = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": "Urgent?", "criteria": {"yes": "Urgent"}}}),
    );
    assert_eq!(
        invalid_message(prompter.reads(Some(&state), &stray)),
        "urgent: boolean criteria may only contain false and true"
    );
    let defaults = validated(
        &state,
        &json!({"u": {"type": "noul", "instructions": "Urgent?"}}),
    );
    let nulls = validated(
        &state,
        &json!({"u": {"type": "noul", "instructions": "Urgent?", "criteria": {"false": null}}}),
    );
    assert_ne!(
        prompter.reads(Some(&state), &defaults).unwrap()[0].ids,
        prompter.reads(Some(&state), &nulls).unwrap()[0].ids
    );
}

#[test]
fn option_question_and_length_limits_are_400s() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let state = json!("The service is down.");
    let levels: Vec<String> = (0..257).map(|i| format!("level {i}")).collect();
    let too_many_options = validated(
        &state,
        &json!({"severity": {"type": "score", "instructions": "How bad?", "criteria": levels}}),
    );
    assert_eq!(
        invalid_message(prompter.reads(Some(&state), &too_many_options)),
        "severity: at most 256 options are supported"
    );
    let labels: Vec<String> = (0..256).map(|i| format!("team{i}")).collect();
    let at_limit = validated(
        &state,
        &json!({"team": {"type": "choice", "instructions": "Who?", "criteria": labels}}),
    );
    assert_eq!(
        prompter.reads(Some(&state), &at_limit).unwrap()[0]
            .codes
            .len(),
        256
    );

    let mut questions = serde_json::Map::new();
    for i in 0..513 {
        questions.insert(
            format!("q{i}"),
            json!({"type": "noul", "instructions": "Urgent?"}),
        );
    }
    let too_many_questions = validated(&state, &Value::Object(questions));
    assert_eq!(
        invalid_message(prompter.reads(Some(&state), &too_many_questions)),
        "questions must contain 1\u{2013}512 named questions"
    );

    let Some(short) = self::prompter(64) else {
        return;
    };
    let one = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": "Urgent?"}}),
    );
    let message = invalid_message(short.reads(Some(&state), &one));
    assert!(
        message.starts_with("urgent: ")
            && message.ends_with(" tokens exceed max_input_tokens=64; input is not truncated"),
        "{message}"
    );
    assert_eq!(short.read_limit, 64);
    assert_eq!(prompter.read_limit, 131_072);
}

/// The request-level bound stops a request whose reads together exceed
/// [`MAX_REQUEST_TOKENS`] before any forward runs.
#[test]
fn request_token_bound_is_a_400() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    // Tens of thousands of tokens of state, read once per question.
    let state = json!("status ok ".repeat(30_000));
    let mut questions = serde_json::Map::new();
    for i in 0..256 {
        questions.insert(
            format!("q{i}"),
            json!({"type": "noul", "instructions": "Urgent?"}),
        );
    }
    let message = invalid_message(
        prompter.reads(Some(&state), &validated(&state, &Value::Object(questions))),
    );
    assert!(
        message.contains(&format!("more than {MAX_REQUEST_TOKENS} tokens in total")),
        "{message}"
    );
}

/// The shared-contract answers and the reference confidence, from the
/// fixture's own probabilities.
#[test]
fn answers_follow_the_shared_contract_and_keep_the_reference_confidence() {
    let request = request("card");
    let questions = validated(&request["state"], &request["questions"]);
    let expected = &request["expected"]["answers"];
    for (name, question) in &questions {
        let want = &expected[name.as_str()];
        let probabilities: Vec<f64> = match question.kind {
            QuestionKind::Bool => {
                let p = want["noul"].as_f64().unwrap();
                vec![1.0 - p, p]
            }
            _ => want["probabilities"]
                .as_object()
                .unwrap()
                .values()
                .map(|p| p.as_f64().unwrap())
                .collect(),
        };
        let built = answer(question, probabilities.clone()).unwrap();
        match (&built, question.kind) {
            (
                Answer::Choice {
                    value, metadata, ..
                },
                QuestionKind::Choice,
            ) => {
                assert_eq!(value, want["choice"].as_str().unwrap());
                let confidence = metadata["system_one_confidence"].as_f64().unwrap();
                assert!((confidence - want["confidence"].as_f64().unwrap()).abs() < 1e-9);
            }
            (
                Answer::Score {
                    value, metadata, ..
                },
                QuestionKind::Score,
            ) => {
                assert!((value - want["score"].as_f64().unwrap()).abs() < 1e-9);
                let confidence = metadata["system_one_confidence"].as_f64().unwrap();
                assert!((confidence - want["confidence"].as_f64().unwrap()).abs() < 1e-9);
                assert_eq!(metadata["legend"], want["legend"]);
            }
            (Answer::Bool { probability, .. }, QuestionKind::Bool) => {
                assert!((probability - want["noul"].as_f64().unwrap()).abs() < 1e-12);
            }
            other => panic!("{name}: unexpected answer {other:?}"),
        }
    }
    assert_eq!(system_one_confidence(QuestionKind::Choice, &[1.0]), 1.0);
    assert_eq!(
        system_one_confidence(QuestionKind::Choice, &[0.5, 0.5]),
        0.0
    );
}

/// Without `chat_control_tokens`, the control tokens are every special added
/// token plus the non-whitespace added tokens the template writes, as
/// transformers' `_get_control_tokens` falls back to; with the list, the
/// special tokens plus the listed ones.
#[test]
fn control_tokens_keep_special_tokens_without_the_list() {
    let added = json!([
        {"id": 1, "content": "<s>", "special": true},
        {"id": 101, "content": "<SPECIAL_101>", "special": true},
        {"id": 12, "content": "<think>", "special": false},
        {"id": 13, "content": "</think>", "special": false},
        {"id": 14, "content": "<tool_call>", "special": false},
        {"id": 20, "content": "\n", "special": false}
    ]);
    let template = "<|im_start|>user\n{{ decision_content }}<think></think>";
    let flat = |control: ControlTokens| {
        let mut tokens: Vec<String> = control.tokens().iter().cloned().collect();
        tokens.sort();
        tokens
    };

    let (fallback, ids) = control_tokens(&added, None, template);
    assert_eq!(
        flat(fallback),
        ["</think>", "<SPECIAL_101>", "<s>", "<think>"],
        "special tokens count even when the template does not write them"
    );
    assert_eq!(ids["<SPECIAL_101>"], 101);
    assert_eq!(ids.len(), 6);

    let listed = ["<tool_call>".to_string()];
    let (listed, _) = control_tokens(&added, Some(&listed), template);
    assert_eq!(flat(listed), ["<SPECIAL_101>", "<s>", "<tool_call>"]);
}

/// A copy of the BF16 sidecars in a temp dir, with `decision.json` and
/// `tokenizer_config.json` replaced when given.
fn sidecars(decision: Option<Value>, tokenizer_config: Option<&str>) -> Option<tempfile::TempDir> {
    let source = checkpoint(BF16, false)?;
    let dir = tempfile::tempdir().expect("temp dir");
    for file in [
        "tokenizer.json",
        "decision_template.jinja",
        "decision.json",
        "tokenizer_config.json",
    ] {
        std::fs::copy(source.join(file), dir.path().join(file)).expect("copy sidecar");
    }
    if let Some(decision) = decision {
        std::fs::write(dir.path().join("decision.json"), decision.to_string()).expect("write");
    }
    if let Some(config) = tokenizer_config {
        std::fs::write(dir.path().join("tokenizer_config.json"), config).expect("write");
    }
    Some(dir)
}

/// The sidecar checks the reference makes at load: the state separator must
/// be an added token, and a damaged `chat_control_tokens` is refused rather
/// than silently replaced by the template fallback.
#[test]
fn damaged_sidecars_are_load_errors() {
    let Some(source) = checkpoint(BF16, false) else {
        return;
    };
    let mut decision: Value =
        serde_json::from_str(&std::fs::read_to_string(source.join("decision.json")).unwrap())
            .unwrap();
    decision["state_end_token_id"] = json!(50_000);
    let dir = sidecars(Some(decision), None).unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 131_072)
            .err()
            .unwrap()
    );
    assert!(
        error.contains("state_end_token_id 50000 is not an added tokenizer token"),
        "{error}"
    );

    let dir = sidecars(None, Some(r#"{"chat_control_tokens": "<think>"}"#)).unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 131_072)
            .err()
            .unwrap()
    );
    assert!(
        error.contains("chat_control_tokens must be a list of strings"),
        "{error}"
    );

    let dir = sidecars(None, Some("{not json")).unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 131_072)
            .err()
            .unwrap()
    );
    assert!(error.contains("invalid tokenizer_config.json"), "{error}");

    // Ids outside the backbone's embedding rows reach an unchecked `take`.
    let mut decision: Value =
        serde_json::from_str(&std::fs::read_to_string(source.join("decision.json")).unwrap())
            .unwrap();
    decision["readout_token_id"] = json!(200_000);
    let dir = sidecars(Some(decision), None).unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 131_072)
            .err()
            .unwrap()
    );
    assert!(
        error.contains("readout_token_id 200000 is outside the backbone vocab_size 131072"),
        "{error}"
    );
    let dir = sidecars(None, None).unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 1_000)
            .err()
            .unwrap()
    );
    assert!(error.contains("backbone vocab_size is 1000"), "{error}");

    // A template that does not end the question part with the readout is a
    // startup error, not a 400 on every request.
    let dir = sidecars(None, None).unwrap();
    let template = std::fs::read_to_string(source.join("decision_template.jinja")).unwrap();
    assert!(template.contains("<SPECIAL_100>"));
    std::fs::write(
        dir.path().join("decision_template.jinja"),
        template.replace("<SPECIAL_100>", ""),
    )
    .unwrap();
    let error = format!(
        "{:#}",
        NemotronPrompter::load(dir.path(), 262_144, 131_072)
            .err()
            .unwrap()
    );
    assert!(
        error.contains("decision template") && error.contains("exactly one trailing trained mask"),
        "{error}"
    );

    // An absent list still loads, with the template fallback.
    let dir = sidecars(None, Some("{}")).unwrap();
    assert!(NemotronPrompter::load(dir.path(), 262_144, 131_072).is_ok());
}

/// Content that cannot fit `read_limit` tokens is refused by its byte length
/// before it is rendered or tokenized.
#[test]
fn oversized_content_is_refused_before_tokenizing() {
    let Some(short) = prompter(64) else {
        return;
    };
    let limit = short.byte_limit;
    assert!((64..usize::MAX).contains(&limit), "{limit}");
    let state = json!("The service is down.");
    let one = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": "Urgent?"}}),
    );

    // Over the byte limit by the state alone: refused with the bytes message.
    let huge = json!("x".repeat(limit + 1));
    let message = invalid_message(short.reads(Some(&huge), &validated(&huge, &one_question())));
    assert!(
        message.starts_with("state: ")
            && message.ends_with(" bytes cannot fit max_input_tokens=64; input is not truncated"),
        "{message}"
    );

    // Just under the byte limit but over the token limit: the token message.
    let digits = json!("0123456789".repeat((limit - 400) / 10));
    let message = invalid_message(short.reads(Some(&digits), &validated(&digits, &one_question())));
    assert!(
        message.starts_with("urgent: ") && message.contains(" tokens exceed max_input_tokens=64"),
        "{message}"
    );

    // The state fits, the question's instructions push the read over.
    let long = validated(
        &state,
        &json!({"urgent": {"type": "noul", "instructions": "y".repeat(limit)}}),
    );
    let message = invalid_message(short.reads(Some(&state), &long));
    assert!(
        message.starts_with("urgent: ")
            && message.contains(" bytes cannot fit max_input_tokens=64"),
        "{message}"
    );
    assert!(short.reads(Some(&state), &one).is_err_and(|e| matches!(
        e,
        DecisionError::InvalidInput(m) if m.contains(" tokens exceed max_input_tokens=64")
    )));

    // The default limit scales the same bound: refused fast, not tokenized.
    let Some(full) = prompter(262_144) else {
        return;
    };
    let huge = json!("x".repeat(full.byte_limit + 1));
    let message = invalid_message(full.reads(Some(&huge), &validated(&huge, &one_question())));
    assert!(message.starts_with("state: "), "{message}");
}

fn one_question() -> Value {
    json!({"urgent": {"type": "noul", "instructions": "Urgent?"}})
}

/// Overlapping control tokens: the longest match wins, a lone `<` and a
/// partial token stay plain, and an adversarial input is returned unchanged.
#[test]
fn marking_prefers_the_longest_control_token() {
    let Some(prompter) = prompter(262_144) else {
        return;
    };
    let wrap = |token: &str| format!("\u{F0000}{token}\u{F0001}");
    assert_eq!(
        prompter.mark("<SPECIAL_10<SPECIAL_100><<|im_end|>"),
        format!(
            "<SPECIAL_10{}<{}",
            wrap("<SPECIAL_100>"),
            wrap("<|im_end|>")
        )
    );
    assert_eq!(prompter.mark("a < b <"), "a < b <");
    assert_eq!(prompter.mark("<SPECIAL_1000>"), "<SPECIAL_1000>");

    let adversarial = "<SPECIAL_".repeat(1 << 17);
    assert_eq!(prompter.mark(&adversarial), adversarial);
}
