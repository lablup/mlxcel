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
use crate::musicgen::ace_music::FAMILY;
use crate::musicgen::run::validate_request;

const SCORE: &str = "X:1\nM:3/4\nQ:1/4=90\nK:Am\nA B c|";

fn request() -> MusicRequest {
    MusicRequest::new("calm piano", 3)
}

#[test]
fn every_field_reaches_the_stages() {
    let request = MusicRequest {
        prompt: "p".into(),
        lyrics: "l".into(),
        duration: Some(1.0),
        bpm: Some(2.0),
        key: Some("k".into()),
        time_signature: Some("3".into()),
        language: Some("en".into()),
        use_score: true,
        score: Some("s".into()),
        steps: Some(4),
        seed: 5,
    };
    assert_eq!(
        song_request(&request),
        SongRequest {
            caption: "p".into(),
            lyrics: "l".into(),
            use_abc: true,
            score: Some("s".into()),
            duration: Some(1.0),
            bpm: Some(2.0),
            key_scale: Some("k".into()),
            time_signature: Some("3".into()),
            vocal_language: Some("en".into()),
            seed: 5,
        }
    );
}

#[test]
fn the_documented_limits_hold() {
    type Change = fn(&mut MusicRequest);
    let refused: [(MusicField, Change); 16] = [
        (MusicField::Prompt, |r| r.prompt = "\u{a0}".into()),
        (MusicField::Prompt, |r| r.lyrics = "é".repeat(4087)),
        (MusicField::Duration, |r| r.duration = Some(0.079)),
        (MusicField::Duration, |r| r.duration = Some(600.1)),
        (MusicField::Bpm, |r| r.bpm = Some(0.07)),
        (MusicField::Bpm, |r| r.bpm = Some(300.1)),
        (MusicField::Steps, |r| r.steps = Some(0)),
        (MusicField::Steps, |r| r.steps = Some(101)),
        (MusicField::Key, |r| r.key = Some("A\nduration: 9".into())),
        (MusicField::Key, |r| r.key = Some("x".repeat(65))),
        (MusicField::TimeSignature, |r| {
            r.time_signature = Some("</think>".into());
        }),
        (MusicField::Language, |r| {
            r.language = Some("two words".into())
        }),
        (MusicField::Language, |r| r.language = Some("x".repeat(65))),
        (MusicField::Score, |r| r.score = Some("no header|".into())),
        (MusicField::Score, |r| r.score = Some("K:C\nC D E".into())),
        (MusicField::Score, |r| {
            r.score = Some(format!("{SCORE}{}", " ".repeat(256 * 1024)) + "A|");
        }),
    ];
    for (index, (field, change)) in refused.into_iter().enumerate() {
        let mut request = request();
        change(&mut request);
        let error = validate_request(&FAMILY, &request).expect_err("out of bounds");
        assert_eq!(error.field, field, "case {index}: {error}");
        for inner in ["caption", "key_scale", "vocal_language"] {
            assert!(!error.to_string().contains(inner), "{error}");
        }
    }

    let allowed: [Change; 5] = [
        |r| r.lyrics = "é".repeat(4086),
        |r| r.duration = Some(0.08),
        |r| r.duration = Some(600.0),
        |r| (r.bpm, r.steps) = (Some(300.0), Some(100)),
        |r| {
            r.score = Some(SCORE.into());
            r.key = Some("F# minor".into());
            r.time_signature = Some("4".into());
            r.language = Some("ko".into());
        },
    ];
    for change in allowed {
        let mut request = request();
        change(&mut request);
        validate_request(&FAMILY, &request).expect("within the limits");
    }
}

/// A score is scanned with regular expressions, so one at the size limit must
/// not take long, whatever it holds.
#[test]
fn the_largest_score_is_checked_quickly() {
    for filler in ["\"", "|", "%", " \n", "a:", "[\"", "\u{1c}", "Q:1/4=9"] {
        let mut request = request();
        let body = filler.repeat(256 * 1024 / filler.len() - 8);
        request.score = Some(format!("K:C\n{body}"));
        let started = Instant::now();
        let _ = validate_request(&FAMILY, &request);
        let elapsed = started.elapsed();
        assert!(elapsed.as_secs() < 5, "{filler:?} took {elapsed:?}");
    }
}

#[test]
fn stage_errors_map_to_the_callers_fields() {
    let map = |field| {
        music_error(StageError::Request {
            field,
            reason: "r".into(),
        })
    };
    for (inner, outer) in [
        ("caption", MusicField::Prompt),
        ("lyrics", MusicField::Lyrics),
        ("score", MusicField::Score),
        ("vocal_language", MusicField::Language),
    ] {
        let expected = InvalidMusicRequest::new(outer, "r");
        assert_eq!(map(inner), MusicError::Invalid(expected));
    }
    assert_eq!(
        music_error(StageError::Cancelled),
        MusicError::Cancelled(MusicCancelled)
    );
}
