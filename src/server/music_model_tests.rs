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
use crate::musicgen::MusicField;
use crate::musicgen::testing::{STUB, stub_checkpoint};

static FAMILY: &[MusicFamily] = &[STUB];

fn load(path: &Path) -> Result<MusicWorkerProvider> {
    let options = MusicLoadOptions::default();
    let timeout = Duration::from_secs(30);
    MusicWorkerProvider::load_from(path, options, "stub-id".into(), 2, timeout, FAMILY)
}

fn flag(set: bool) -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(set))
}

#[test]
fn a_provider_checks_and_runs_its_family() {
    let _guard = mlx_test_guard();
    let dir = stub_checkpoint();
    let provider = load(dir.path()).expect("load");
    assert_eq!(provider.model_id(), "stub-id");
    assert_eq!(provider.family(), "stub");

    let mut request = MusicRequest::new("a song", 11);
    request.steps = Some(9);
    let error = provider.validate(&request).expect_err("past the limit");
    assert_eq!(error.field, MusicField::Steps);

    request.steps = None;
    provider.validate(&request).expect("valid");
    let music = provider.generate(request, flag(false)).expect("a song");
    assert_eq!(music.output.tokens, [11, 7]);
}

#[test]
fn errors_keep_their_kind_and_the_worker_survives_them() {
    let _guard = mlx_test_guard();
    let dir = stub_checkpoint();
    let provider = load(dir.path()).expect("load");
    let run = |prompt: &str, cancelled| {
        provider
            .generate(MusicRequest::new(prompt, 1), flag(cancelled))
            .err()
    };
    assert!(matches!(
        run("late", false),
        Some(AudioModelError::InvalidMusic(error)) if error.field == MusicField::Language
    ));
    assert!(matches!(
        run("broken", false),
        Some(AudioModelError::Inference(reason)) if reason == "the stub broke"
    ));
    assert!(matches!(
        run("a song", true),
        Some(AudioModelError::Cancelled)
    ));
    assert!(run("a song", false).is_none());
}

#[test]
fn cancelling_stops_at_the_next_evaluation() {
    let _guard = mlx_test_guard();
    let request = flag(false);
    let cancel = MusicCancel::for_test(&request);
    let set = Arc::clone(&request);
    let model = crate::musicgen::testing::StubModel {
        during: Some(Box::new(move |index| {
            if index == 1 {
                set.store(true, Ordering::Release);
            }
        })),
        ..Default::default()
    };
    let evaluations = Arc::clone(&model.evaluations);
    let mut engine = MusicEngine {
        model: Box::new(model),
    };
    let result = engine.generate_music(MusicRequest::new("a song", 1), &cancel);
    assert!(matches!(result, Err(AudioModelError::Cancelled)));
    assert_eq!(evaluations.load(Ordering::SeqCst), 2);
}

#[test]
fn a_checkpoint_that_cannot_load_is_an_error() {
    let empty = tempfile::tempdir().expect("a directory");
    let error = load(empty.path()).err().expect("no family");
    assert!(error.to_string().contains("no music generation family"));
    let dir = stub_checkpoint();
    std::fs::remove_file(dir.path().join("weights")).expect("remove");
    let error = load(dir.path()).err().expect("incomplete");
    assert_eq!(error.to_string(), "missing: weights");
}
