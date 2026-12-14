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

//! The whole family on the released checkpoint.
//!
//! Ignored: they read the checkpoint root from `MLXCEL_ACE_MUSIC_DIR`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::{
    FAMILIES, GeneratedMusic, MusicCancelled, MusicError, MusicGenerationModel, MusicLoadOptions,
    MusicProgress, MusicRequest, resolve_family, run_request,
};
use crate::server::music_model::{MusicModelProvider, MusicWorkerProvider};

/// Samples per channel and music token.
const TOKEN_SAMPLES: usize = 1920;

fn root() -> PathBuf {
    let name = "MLXCEL_ACE_MUSIC_DIR";
    PathBuf::from(std::env::var(name).expect(name))
}

fn load() -> Box<dyn MusicGenerationModel> {
    let options = MusicLoadOptions::default();
    let family = resolve_family(&root(), &options, FAMILIES).expect("a family");
    (family.load)(&root(), &options).expect("load")
}

fn request() -> MusicRequest {
    MusicRequest {
        lyrics: "[Verse]\nMorning light on the harbour wall\nI hear the gulls before they call"
            .to_string(),
        duration: Some(12.0),
        language: Some("en".to_string()),
        steps: Some(4),
        ..MusicRequest::new("a calm folk song with acoustic guitar and a soft voice", 5)
    }
}

fn sing(model: &mut dyn MusicGenerationModel) -> GeneratedMusic {
    run_request(model, &request(), &mut |_| Ok(())).expect("a song")
}

#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_DIR"]
fn the_server_and_a_direct_run_make_the_same_song() {
    let _guard = mlx_test_guard();
    let mut model = load();
    let first = sing(model.as_mut());
    let song = &first.output;
    assert_eq!((song.sample_rate, song.channels), (48_000, 2));
    assert_eq!(song.samples.len(), song.tokens.len() * TOKEN_SAMPLES * 2);
    assert!(song.score.is_some() && song.plan.contains("bpm"));
    let names: Vec<_> = song.stages.iter().map(|stage| stage.name).collect();
    assert_eq!(
        names,
        ["plan", "score", "music", "dit", "decoder", "loudness"]
    );

    let second = sing(model.as_mut());
    assert_eq!(second.output.tokens, song.tokens);
    assert_eq!(second.output.samples, song.samples);
    drop(model);

    let provider = MusicWorkerProvider::load(
        &root(),
        MusicLoadOptions::default(),
        "music".to_string(),
        1,
        Duration::from_secs(600),
    )
    .expect("load");
    let served = provider
        .generate(request(), Arc::new(AtomicBool::new(false)))
        .expect("a song");
    assert_eq!(served.output.tokens, song.tokens);
    assert_eq!(served.output.samples, song.samples);
}

#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_DIR"]
fn the_estimate_covers_the_peak_of_short_and_long_songs() {
    use mlxcel_core::memory::{peak_memory, reset_peak_memory};
    let _guard = mlx_test_guard();
    let mut model = load();
    let options = MusicLoadOptions::default();
    let mut sizes = Vec::new();
    for seconds in [10.0, 600.0] {
        let estimate =
            super::super::memory::estimate(&root(), &options, Some(seconds)).expect("an estimate");
        let request = MusicRequest {
            // One pass costs the memory of many.
            steps: Some(1),
            duration: Some(seconds),
            ..MusicRequest::new("a warm instrumental jazz trio", 42)
        };
        let mut stages = vec![("load", 0)];
        reset_peak_memory();
        let song = run_request(model.as_mut(), &request, &mut |point| {
            if stages.last().is_some_and(|(name, _)| *name != point.stage) {
                stages.push((point.stage, 0));
                reset_peak_memory();
            }
            stages.last_mut().expect("a stage").1 = peak_memory();
            Ok(())
        })
        .expect("a song");
        stages.last_mut().expect("a stage").1 = peak_memory();
        let peak = stages.iter().map(|stage| stage.1).max().expect("a stage");
        println!(
            "{seconds} s, {} tokens: peak {peak}, estimate {}, {stages:?}",
            song.output.tokens.len(),
            estimate.total_bytes
        );
        sizes.push((estimate.total_bytes, peak));
    }
    for (estimate, peak) in sizes {
        assert!(estimate >= peak, "{estimate} is under {peak}");
        assert!(estimate < peak / 2 * 3, "{estimate} is far over {peak}");
    }
}

#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_DIR"]
fn every_stage_stops_where_it_is_told_to() {
    let _guard = mlx_test_guard();
    let mut model = load();
    for (stage, index) in [
        ("plan", 3),
        ("score", 3),
        ("music", 3),
        ("dit", 1),
        ("decoder", 0),
        ("loudness", 1),
    ] {
        let stopped = AtomicBool::new(false);
        let error = run_request(model.as_mut(), &request(), &mut |point: MusicProgress| {
            assert!(!stopped.load(Ordering::SeqCst), "{stage} went on");
            if point.stage == stage && point.index == index {
                stopped.store(true, Ordering::SeqCst);
                return Err(MusicCancelled);
            }
            Ok(())
        })
        .err();
        assert!(stopped.load(Ordering::SeqCst), "{stage} was not reached");
        assert!(
            matches!(error, Some(MusicError::Cancelled(_))),
            "{stage}: {error:?}"
        );
    }
    sing(model.as_mut());
}
