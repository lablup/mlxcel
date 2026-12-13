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

use std::sync::atomic::Ordering;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::pipeline::MusicCancelled;
use crate::musicgen::testing::{STUB, StubModel};

fn request() -> MusicRequest {
    MusicRequest::new("a song", 7)
}

#[test]
fn every_limit_names_its_field() {
    type Change = fn(&mut MusicRequest);
    let cases: [(MusicField, Change); 16] = [
        (MusicField::Prompt, |r| r.prompt = " \n".into()),
        (MusicField::Prompt, |r| r.prompt = "x".repeat(21)),
        (MusicField::Prompt, |r| r.lyrics = "x".repeat(15)),
        (MusicField::Duration, |r| r.duration = Some(0.9)),
        (MusicField::Duration, |r| r.duration = Some(9.1)),
        (MusicField::Duration, |r| r.duration = Some(f64::NAN)),
        (MusicField::Duration, |r| r.duration = Some(f64::INFINITY)),
        (MusicField::Bpm, |r| r.bpm = Some(9.0)),
        (MusicField::Bpm, |r| r.bpm = Some(21.0)),
        (MusicField::Steps, |r| r.steps = Some(1)),
        (MusicField::Steps, |r| r.steps = Some(4)),
        (MusicField::Score, |r| r.score = Some("x".repeat(9))),
        (MusicField::Score, |r| r.score = Some("  ".into())),
        (MusicField::Score, |r| {
            r.score = Some("x".into());
            r.use_score = false;
        }),
        (MusicField::Key, |r| r.key = Some("H".into())),
        (MusicField::Bpm, |r| r.bpm = Some(-f64::NAN)),
    ];
    for (index, (field, change)) in cases.into_iter().enumerate() {
        let mut request = request();
        change(&mut request);
        let error = validate_request(&STUB, &request).expect_err("out of bounds");
        assert_eq!(error.field, field, "case {index}: {error}");
    }
}

#[test]
fn the_limits_themselves_are_allowed() {
    let mut request = request();
    // 6 characters with 14, in 2-byte letters and surrounded by space.
    request.lyrics = format!(" {}\n", "é".repeat(14));
    request.score = Some(" 12345678 ".into());
    for (duration, bpm, steps) in [(1.0, 10.0, 2), (9.0, 20.0, 3)] {
        request.duration = Some(duration);
        request.bpm = Some(bpm);
        request.steps = Some(steps);
        validate_request(&STUB, &request).expect("within the limits");
    }
}

#[test]
fn a_run_keeps_the_samples_in_range_and_reports_the_level() {
    let _guard = mlx_test_guard();
    let music = run_request(&mut StubModel::default(), &request(), &mut |_| Ok(())).expect("run");
    assert_eq!(music.seed, 7);
    assert_eq!(music.level.peak, 2.0);
    assert!(music.level.gain < 0.5);
    assert_eq!(music.output.samples[2], music.level.gain);
    assert_eq!(music.output.tokens, [7, 7]);
}

#[test]
fn an_error_from_the_callback_ends_the_run() {
    let _guard = mlx_test_guard();
    let mut model = StubModel::default();
    let mut seen = Vec::new();
    let result = run_request(&mut model, &request(), &mut |point| {
        seen.push((point.stage, point.index));
        (point.index < 2).then_some(()).ok_or(MusicCancelled)
    });
    assert_eq!(result, Err(MusicError::Cancelled(MusicCancelled)));
    assert_eq!(seen, [("write", 0), ("write", 1), ("write", 2)]);
    assert_eq!(model.evaluations.load(Ordering::SeqCst), 2);
}

#[test]
fn unusable_audio_is_a_failure() {
    let _guard = mlx_test_guard();
    for samples in [vec![], vec![0.0; 3], vec![0.0, f32::NAN]] {
        let mut model = StubModel {
            samples: Some(samples),
            ..Default::default()
        };
        let result = run_request(&mut model, &request(), &mut |_| Ok(()));
        assert!(matches!(result, Err(MusicError::Failed(_))), "{result:?}");
    }
}
