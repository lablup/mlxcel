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

//! d1-omni prompt rendering and the ids `prompt.encode` produces, pinned
//! against mlx-vlm (`tests/fixtures/decision/d1_omni_parity.json`).

use serde_json::{Value, json};

use super::super::mod_tests::{checkpoint, fixture, question};
use super::{
    D1OmniTokenizer, OPTIONS_DO_NOT_FIT, Prefix, check_question, encode_row, escape,
    render_options, serialize_state, temperature_key,
};
use crate::decision::DecisionError;

#[test]
fn escape_rewrites_every_delimiter_shaped_name() {
    assert_eq!(escape("a <|reserved_7|> b"), "a <¦reserved_7¦> b");
    assert_eq!(escape("<|mask|><|im_end|>"), "<¦mask¦><¦im_end¦>");
    // Not a `<|name|>`: an empty name, a space, an unclosed bar.
    assert_eq!(escape("<||> <|a b|> <|x"), "<||> <|a b|> <|x");
    assert_eq!(escape("<|<|ok|>"), "<|<¦ok¦>");
}

#[test]
fn state_serializes_like_json_dumps_without_ascii_escapes() {
    assert_eq!(serialize_state(&json!("plain")), "plain");
    assert_eq!(
        serialize_state(&json!({"customer": "Jürgen", "amount": 12.5, "items": [1, 2]})),
        r#"{"customer": "Jürgen", "amount": 12.5, "items": [1, 2]}"#
    );
}

#[test]
fn options_render_per_media() {
    let team = question(json!({
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "Charges", "technical": "", "sales": {"scope": "plans"}},
    }));
    assert_eq!(
        render_options(&team, Prefix::Text),
        [
            "billing: Charges",
            "technical",
            r#"sales: {"scope": "plans"}"#
        ]
    );
    assert_eq!(
        render_options(&team, Prefix::Audio),
        [
            "option_000: Charges",
            "option_001: technical",
            r#"option_002: {"scope": "plans"}"#
        ]
    );
    let bare = question(json!({"type": "bool", "instructions": "Cats?"}));
    assert_eq!(
        render_options(&bare, Prefix::Text),
        [
            "false: no, the statement does not hold",
            "true: yes, the statement holds"
        ]
    );
    assert_eq!(
        render_options(&bare, Prefix::Images),
        ["false: no", "true: yes"]
    );
    let described = question(json!({
        "type": "bool",
        "instructions": "Angry?",
        "criteria": {"yes": "upset", "no": ""},
    }));
    assert_eq!(
        render_options(&described, Prefix::Text),
        ["false: no, the statement does not hold", "true: upset"]
    );
    assert_eq!(
        render_options(&described, Prefix::Images),
        ["false: no, the statement does not hold", "true: upset"]
    );
    assert_eq!(
        render_options(&described, Prefix::Audio),
        ["false: no", "true: yes"]
    );
    let levels = question(json!({
        "type": "score",
        "instructions": "How urgent?",
        "criteria": ["low", {"level": "high"}],
    }));
    assert_eq!(
        render_options(&levels, Prefix::Audio),
        ["level 0: low", r#"level 1: {"level": "high"}"#]
    );
}

#[test]
fn temperature_keys_name_the_type_and_the_bucket() {
    let bool_q = question(json!({"type": "bool", "instructions": "?"}));
    assert_eq!(temperature_key(&bool_q), "noul:2");
    let many: serde_json::Map<String, Value> =
        (0..12).map(|i| (format!("l{i}"), Value::Null)).collect();
    let choice = question(json!({"type": "choice", "instructions": "?", "criteria": many}));
    assert_eq!(temperature_key(&choice), "choice:11+");
}

#[test]
fn model_checks_refuse_what_as_question_refuses() {
    let missing = question(json!({"type": "bool"}));
    assert_eq!(
        check_question(&missing),
        Err(DecisionError::InvalidInput(
            "a question needs `instructions`".to_string()
        ))
    );
    let levels: Vec<String> = (0..11).map(|i| format!("level {i}")).collect();
    let long = question(json!({"type": "score", "instructions": "?", "criteria": levels}));
    assert_eq!(
        check_question(&long),
        Err(DecisionError::InvalidInput(
            "a score needs criteria: a list of 2 to 10 level descriptions, lowest first"
                .to_string()
        ))
    );
    let doubled = question(json!({
        "type": "bool",
        "instructions": "?",
        "criteria": {"true": "a", "yes": "b"},
    }));
    assert_eq!(
        check_question(&doubled),
        Err(DecisionError::InvalidInput(
            r#"bool criteria describe "true" and "false" (or "yes" and "no"), got keys 'true', 'yes'"#
                .to_string()
        ))
    );
    let unknown = question(json!({
        "type": "bool",
        "instructions": "?",
        "criteria": {"maybe": "a"},
    }));
    assert!(check_question(&unknown).is_err());
    let fine = question(json!({
        "type": "bool",
        "instructions": "?",
        "criteria": {"no": "a", "true": "b"},
    }));
    assert_eq!(check_question(&fine), Ok(()));
}

/// Every `sequences` case of the fixture: a text choice, a text bool with
/// criteria, `yes` / `no` keys, a score over a JSON state with a forged
/// delimiter, the `<|...|>` escape in the instructions, a truncated state,
/// the budget failure, an image bool without criteria, an image choice, an
/// audio choice and an audio bool over `{}`.
#[test]
fn rows_match_upstream_encode() {
    let Some(dir) = checkpoint("d1-omni-600m") else {
        return;
    };
    let tok = D1OmniTokenizer::load(&dir).expect("tokenizer loads");
    let fixture = fixture();
    let special = &fixture["special_ids"];
    assert_eq!(u64::from(tok.bos), special["bos"]);
    assert_eq!(u64::from(tok.state), special["state"]);
    assert_eq!(u64::from(tok.question), special["q"]);
    assert_eq!(u64::from(tok.option), special["opt"]);
    assert_eq!(u64::from(tok.option_end), special["opt_end"]);
    assert_eq!(u64::from(tok.decide), special["decide"]);
    assert_eq!(u64::from(tok.marker), special["mask"]);
    for case in fixture["sequences"].as_array().expect("sequences") {
        let name = case["name"].as_str().unwrap_or("case");
        let mut spec = case["question"].clone();
        if spec["type"] == "noul" {
            spec["type"] = json!("bool");
        }
        let q = question(spec);
        let prefix = match case["media"].as_str() {
            Some("images") => Prefix::Images,
            Some("audio") => Prefix::Audio,
            _ => Prefix::Text,
        };
        let state = tok
            .encode(&serialize_state(&case["state"]))
            .expect("state encodes");
        let max_len = case["max_len"].as_u64().expect("max_len") as usize;
        let result = encode_row(&tok, &state, &q, max_len, prefix);
        match case.get("error") {
            Some(error) => {
                assert_eq!(error, OPTIONS_DO_NOT_FIT, "{name}");
                assert_eq!(
                    result,
                    Err(DecisionError::InvalidInput(OPTIONS_DO_NOT_FIT.to_string())),
                    "{name}"
                );
            }
            None => {
                let (ids, markers) = result.unwrap_or_else(|e| panic!("{name}: {e}"));
                let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).expect("ids");
                let want_markers: Vec<usize> =
                    serde_json::from_value(case["markers"].clone()).expect("markers");
                assert_eq!(ids, want, "{name}: ids");
                assert_eq!(markers, want_markers, "{name}: markers");
                for &m in &markers {
                    assert_eq!(ids[m], tok.marker, "{name}: marker at {m}");
                }
            }
        }
    }
}
