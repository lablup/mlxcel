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

use super::StageError;
use super::plan::PlanField;
use super::request::{Prepared, SongRequest};

const SCORE: &str = "X:1\nM:3/4\nQ:1/4=90\nK:Bb\nB2 d2 f2|b6|c2";

fn request() -> SongRequest {
    SongRequest {
        caption: " calm piano \n".to_string(),
        lyrics: "\n[Verse]\nwords\n".to_string(),
        ..SongRequest::default()
    }
}

fn given(prepared: &Prepared) -> Vec<(PlanField, &str)> {
    prepared
        .given
        .iter()
        .map(|(field, value)| (*field, value.as_str()))
        .collect()
}

fn refused(request: &SongRequest) -> &'static str {
    match Prepared::new(request) {
        Err(StageError::Request { field, .. }) => field,
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn values_are_written_as_the_plan_writes_them() {
    let prepared = Prepared::new(&SongRequest {
        bpm: Some(120.0),
        duration: Some(45.5),
        key_scale: Some(" F# minor ".to_string()),
        time_signature: Some(String::new()),
        ..request()
    })
    .expect("request");
    assert_eq!(prepared.caption, "calm piano");
    assert_eq!(prepared.lyrics, "[Verse]\nwords");
    assert_eq!(
        given(&prepared),
        [
            (PlanField::Bpm, "120"),
            (PlanField::Duration, "45.5"),
            (PlanField::KeyScale, "F# minor"),
        ]
    );
    assert_eq!(prepared.music_limit, 1137);
}

#[test]
fn the_music_limit_follows_a_given_duration_only() {
    let limit = |duration| {
        Prepared::new(&SongRequest {
            duration,
            ..request()
        })
        .expect("request")
        .music_limit
    };
    assert_eq!(limit(None), 15_000);
    assert_eq!(limit(Some(0.08)), 2);
    assert_eq!(limit(Some(10.0)), 250);
    assert_eq!(limit(Some(1e300)), 15_000);
}

#[test]
fn a_score_gives_what_the_request_leaves_open() {
    let prepared = Prepared::new(&SongRequest {
        score: Some(SCORE.to_string()),
        bpm: Some(100.5),
        ..request()
    })
    .expect("request");
    assert!(prepared.use_abc);
    assert_eq!(
        prepared.score.as_deref(),
        Some("X:1\nM:3/4\nQ:1/4=90\nK:Bb\nB2 d2 f2|b6|")
    );
    assert_eq!(
        given(&prepared),
        [
            (PlanField::Bpm, "100.5"),
            (PlanField::KeyScale, "B\u{266d} major"),
            (PlanField::TimeSignature, "3"),
        ]
    );
    let blank = SongRequest {
        score: Some(" \n".to_string()),
        ..request()
    };
    assert_eq!(Prepared::new(&blank).expect("request").score, None);
}

#[test]
fn unusable_values_are_refused_by_field() {
    let text = |value: &str| Some(value.to_string());
    for (field, request) in [
        (
            "caption",
            SongRequest {
                caption: "\u{1c} \n".to_string(),
                ..request()
            },
        ),
        (
            "score",
            SongRequest {
                score: text("CDEF|"),
                ..request()
            },
        ),
        (
            "score",
            SongRequest {
                score: text("Q:1/0=100\nK:C\nCDEF|"),
                ..request()
            },
        ),
        (
            "score",
            SongRequest {
                score: text("Q:1/1=100\nK:C\nCDEF|"),
                ..request()
            },
        ),
    ] {
        assert_eq!(refused(&request), field);
    }
    let huge = SongRequest {
        score: Some(format!("K:C\n{}", "CDEF|".repeat(60_000))),
        ..request()
    };
    assert_eq!(refused(&huge), "score");
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 0.0, 0.079] {
        let duration = SongRequest {
            duration: Some(value),
            ..request()
        };
        assert_eq!(refused(&duration), "duration", "{value}");
        let bpm = SongRequest {
            bpm: Some(value),
            ..request()
        };
        assert_eq!(refused(&bpm), "bpm", "{value}");
    }
    for value in [
        "C\nduration: 1",
        "C\u{85}x",
        "C\u{2028}x",
        "F #minor",
        "a: b",
        "\"C",
        "- C",
        "C\u{0}",
        "C</think>",
        "<think>C",
        &"C".repeat(65),
    ] {
        let key = SongRequest {
            key_scale: text(value),
            ..request()
        };
        assert_eq!(refused(&key), "key_scale", "{value:?}");
        let metre = SongRequest {
            time_signature: text(value),
            ..request()
        };
        assert_eq!(refused(&metre), "time_signature", "{value:?}");
    }
    let long = "e".repeat(65);
    for value in ["unknown", "zxx", "N/A", "en,ko", "en ko", "en\nko", &long] {
        let language = SongRequest {
            vocal_language: text(value),
            ..request()
        };
        assert_eq!(refused(&language), "vocal_language", "{value:?}");
    }
}
