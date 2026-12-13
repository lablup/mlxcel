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

use super::*;
use serde_json::Value;

fn refs() -> Value {
    serde_json::from_str(include_str!(
        "../../../tests/fixtures/ace_music_dit/refs.json"
    ))
    .unwrap()
}

fn condition(case: &Value) -> Condition {
    let text = |name: &str| case[name].as_str().map(str::to_string);
    let mut condition = Condition {
        caption: text("caption").unwrap(),
        lyrics: text("lyrics").unwrap(),
        duration_seconds: case["duration_seconds"].as_f64().unwrap(),
        bpm: text("bpm"),
        time_signature: text("timesignature"),
        key_scale: text("keyscale"),
        vocal_language: text("vocal_language").unwrap(),
    };
    if let Some(repeat) = case["repeat"].as_array() {
        let unit = |i: usize| {
            let unit = repeat[i][0].as_str().unwrap();
            unit.repeat(repeat[i][1].as_u64().unwrap() as usize)
        };
        (condition.caption, condition.lyrics) = (unit(0), unit(1));
    }
    condition
}

#[test]
fn prompts_match_the_reference_text() {
    let mut checked = 0;
    for case in refs()["conditions"].as_array().unwrap() {
        let Some(texts) = case["texts"].as_array() else {
            continue;
        };
        let got = condition(case).format().unwrap();
        assert_eq!(got.caption, texts[0].as_str().unwrap());
        assert_eq!(got.lyrics, texts[1].as_str().unwrap());
        checked += 1;
    }
    assert_eq!(checked, 2);
}

/// Needs the checkpoint's tokenizer; skips without it.
#[test]
fn token_ids_match_the_reference() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("models/ACE-Music-V1-Flash-8bit/dit/tokenizer");
    if !dir.is_dir() {
        eprintln!("skipping: {} is missing", dir.display());
        return;
    }
    let tokenizer = ConditionTokenizer::load(&dir).unwrap();
    for case in refs()["conditions"].as_array().unwrap() {
        let ids = tokenizer
            .encode(&condition(case).format().unwrap())
            .unwrap();
        for (index, got) in [ids.caption, ids.lyrics].iter().enumerate() {
            assert_eq!(got.len() as u64, case["lengths"][index].as_u64().unwrap());
            let want: Vec<i32> = serde_json::from_value(case["ids"][index].clone()).unwrap();
            assert!(got.ends_with(&want), "{:?}", &got[got.len() - want.len()..]);
        }
    }
}

#[test]
fn bad_duration_and_missing_language_are_refused() {
    let good = condition(&refs()["conditions"][0]);
    for duration in [0.0, -3.0, f64::NAN, f64::INFINITY] {
        let mut bad = good.clone();
        bad.duration_seconds = duration;
        let error = bad.format().unwrap_err().to_string();
        assert!(error.contains(&duration.to_string()), "{error}");
    }
    let mut bad = good;
    bad.vocal_language = " ".to_string();
    assert!(bad.format().unwrap_err().to_string().contains("zxx"));
}
