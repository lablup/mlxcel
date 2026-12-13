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

//! The prompt, plan and score text against ACE-Music's own functions, from
//! `tests/fixtures/generate_ace_music_stages_fixture.py`.

use std::path::Path;

use serde_json::Value;

use super::language;
use super::plan::{Given, Plan, PlanField, given_prefix, replace_duration};
use super::prompt::UserPrompt;
use super::score::{ScoreValues, complete_bars};
use super::tokens::{StageTokenizer, TokenIds};
use crate::musicgen::python_text::strip;
use crate::musicgen::stage_decode::TextCodec;

fn fixture(section: &str) -> Value {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ace_music_stages/text.json");
    let mut all: Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    all[section].take()
}

fn cases(section: &str) -> Vec<Value> {
    let Value::Array(cases) = fixture(section) else {
        panic!("{section} is not a list");
    };
    cases
}

fn text<'a>(case: &'a Value, name: &str) -> &'a str {
    case[name].as_str().expect(name)
}

#[test]
fn prompts_equal_the_reference_byte_for_byte() {
    for case in cases("prompts") {
        let user = UserPrompt::new(strip(text(&case, "caption")), strip(text(&case, "lyrics")));
        let use_abc = case["use_abc"].as_bool().expect("use_abc");
        assert_eq!(user.chat(use_abc), text(&case, "prompt"));
    }
}

/// Token ids with the published tokenizer, Thai and Hindi lyrics included.
#[test]
fn prompt_tokens_equal_the_reference() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/ACE-Music-V1-Flash-8bit/lm");
    if !dir.join("tokenizer.json").exists() {
        eprintln!("skipped: no tokenizer at {}", dir.display());
        return;
    }
    let tokenizer = StageTokenizer::load(&dir).expect("tokenizer");
    let ids = fixture("ids");
    let id = |name: &str| ids[name].as_i64().expect(name) as i32;
    let expected = TokenIds {
        first_music: id("first"),
        end_of_text: id("end_of_text"),
        stops: [
            id("end_of_text"),
            ids["stops"][1].as_i64().expect("stop") as i32,
        ],
    };
    assert_eq!(tokenizer.ids(), &expected);
    assert_eq!(id("last"), id("first") + super::tokens::MUSIC_CODES - 1);
    assert_eq!(tokenizer.encode("</think>").expect("ids"), [id("think")]);
    for case in cases("prompts") {
        let prompt = text(&case, "prompt");
        let expected: Vec<i32> = serde_json::from_value(case["ids"].clone()).expect("ids");
        let shown: String = prompt.chars().skip(140).take(60).collect();
        assert_eq!(
            tokenizer.encode(prompt).expect("ids"),
            expected,
            "{shown:?}"
        );
    }
}

#[test]
fn complete_bars_equal_the_reference() {
    for case in cases("scores") {
        let ours = complete_bars(text(&case, "text")).unwrap_or_default();
        assert_eq!(ours, text(&case, "complete"), "{:?}", text(&case, "text"));
    }
}

#[test]
fn score_values_equal_the_reference() {
    for case in cases("score_metas") {
        let score = text(&case, "score");
        let ours = ScoreValues::read(score);
        let Some(expected) = case["metas"].as_object() else {
            // The reference raises: a division by zero or an integer too large
            // for a float. Here the tempo is not finite, which a request
            // refuses.
            assert!(!ours.bpm.expect("a tempo").is_finite(), "{score:?}");
            continue;
        };
        let written = |name: &str| expected.get(name).and_then(Value::as_str);
        let tempo = written("bpm").map(|bpm| bpm.parse::<f64>().expect("bpm"));
        assert_eq!(ours.bpm, tempo, "{score:?}");
        assert_eq!(ours.key_scale.as_deref(), written("keyscale"), "{score:?}");
        assert_eq!(
            ours.time_signature.as_deref(),
            written("timesignature"),
            "{score:?}"
        );
    }
}

#[test]
fn given_values_are_forced_like_the_reference() {
    for case in cases("given") {
        let mut given: Vec<Given> = Vec::new();
        for field in [
            PlanField::Bpm,
            PlanField::Duration,
            PlanField::KeyScale,
            PlanField::TimeSignature,
        ] {
            if let Some(value) = case["given"].get(field.name()) {
                given.push((field, value.as_str().expect("text").to_string()));
            }
        }
        let ours = given_prefix(text(&case, "plan"), &given);
        assert_eq!(ours.as_deref(), case["forced"].as_str(), "{given:?}");
    }
}

/// Plans whose fields read differently on purpose: as they were written,
/// where the reference converts them to another type first.
const READ_AS_TEXT: [(&str, &str, &str); 5] = [
    ("caption: 2024\n", "caption", "2024"),
    ("caption: yes\n", "caption", "yes"),
    ("language: no\n", "language", "no"),
    ("timesignature: 3:4\n", "timesignature", "3:4"),
    ("bpm: 120.50\n", "bpm", "120.50"),
];

/// Harmless YAML the reference's parser refuses and this one reads.
const ACCEPTED_HERE: [&str; 2] = [
    "duration:\t60",
    "a: &a x\na2: &a y\nkeyscale: *a\nduration: 60",
];

/// A line break of YAML 1.1 inside quotes, which the reference folds.
const REFUSED_HERE: &str = "caption: \"a\u{85}b\"\nduration: 60";

#[test]
fn plans_are_accepted_and_read_like_the_reference() {
    let (mut as_text, mut lenient) = (0, 0);
    for case in cases("plans") {
        let body = text(&case, "body");
        let shown: String = body.chars().take(60).collect();
        let ours = Plan::parse(&format!("<think>\n{body}\n</think>"));
        let Some(duration) = case["duration"].as_f64() else {
            let accepted = ACCEPTED_HERE.contains(&body);
            lenient += usize::from(accepted);
            assert_eq!(ours.is_ok(), accepted, "{shown:?}");
            continue;
        };
        if body == REFUSED_HERE {
            assert!(ours.is_err());
            continue;
        }
        let ours = ours.unwrap_or_else(|error| panic!("refused {shown:?}: {error}"));
        assert_eq!(ours.duration_seconds, duration, "{shown:?}");
        let metadata = &ours.metadata;
        for (name, value) in [
            ("bpm", &metadata.bpm),
            ("caption", &metadata.caption),
            ("keyscale", &metadata.key_scale),
            ("language", &metadata.language),
            ("timesignature", &metadata.time_signature),
        ] {
            let exception = READ_AS_TEXT
                .iter()
                .find(|(start, field, _)| body.starts_with(start) && *field == name);
            let expected = match exception {
                Some((_, _, written)) => {
                    as_text += 1;
                    Some(*written)
                }
                None => case["fields"][name][1].as_str(),
            };
            assert_eq!(value.as_deref(), expected, "{name} of {shown:?}");
        }
    }
    assert_eq!(as_text, READ_AS_TEXT.len());
    assert_eq!(lenient, ACCEPTED_HERE.len());
}

#[test]
fn durations_are_replaced_like_the_reference() {
    for case in cases("replaced") {
        let plan = text(&case, "plan");
        let ours = replace_duration(plan, "30").ok();
        assert_eq!(ours.as_deref(), case["out"].as_str(), "{plan:?}");
    }
}

/// `null` marks lyrics the reference hands to its classifier, where this port
/// asks for the language.
#[test]
fn languages_equal_the_reference() {
    for case in cases("languages") {
        let ours = language::resolve(text(&case, "lyrics"), None, case["planned"].as_str());
        assert_eq!(ours.ok().as_deref(), case["language"].as_str(), "{case}");
    }
}
