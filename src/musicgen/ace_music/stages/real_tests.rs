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

//! The stages on the released checkpoint.
//!
//! Ignored: they read the checkpoint's `lm` directory from
//! `MLXCEL_ACE_MUSIC_LM_DIR`, and the comparison a reference file from
//! `MLXCEL_ACE_MUSIC_STAGES_REFERENCE`, which
//! `generate_ace_music_stages_fixture.py --checkpoint <dir> --output <file>`
//! writes.

use std::path::PathBuf;

use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, dtype};

use super::driver::sampling;
use super::{AceMusicLm, FinishReason, Song, SongRequest, SongStage, StageError};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::stage_decode::StageModel;

const LYRICS: &str = "[Verse]\nMorning light on the harbour wall\nI hear the gulls before they \
                      call\n\n[Chorus]\nCarry me home";

fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).expect(name))
}

fn load() -> AceMusicLm {
    AceMusicLm::load(&path("MLXCEL_ACE_MUSIC_LM_DIR"), Some(2)).expect("load")
}

fn ints(tensor: &MlxArray) -> Vec<i32> {
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(tensor, dtype::INT32))
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

fn floats(tensor: &MlxArray) -> Vec<f32> {
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(tensor, dtype::FLOAT32))
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

/// How far one stage is from the reference over its positions.
struct Distance {
    /// Largest difference of a raw score at the first position.
    logit: f32,
    /// Positions that keep another set of tokens.
    other_sets: usize,
    /// Largest total variation distance of a position.
    variation: f64,
}

/// Teacher-force the reference's tokens through one stage.
fn compare(lm: &mut AceMusicLm, stage: SongStage, name: &str, expected: &WeightMap) -> Distance {
    let get = |part: &str| &expected[&format!("{name}_{part}")];
    let (prefix, ids) = (ints(get("prefix")), ints(get("ids")));
    let (kept, probs) = (ints(get("kept")), floats(get("probs")));
    let width = kept.len() / ids.len();
    let rule = sampling(stage);
    lm.model
        .start(&prefix, || Ok::<_, String>(()))
        .expect("prefill");
    let logit = floats(&lm.model.stage_scores(stage))
        .iter()
        .zip(&floats(get("logits")))
        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
    let mut distance = Distance {
        logit,
        other_sets: 0,
        variation: 0.0,
    };
    for at in 0..ids.len() {
        let ours = floats(&lm.model.distribution(stage, &rule, &ids[..at]));
        let mut ours: Vec<(i32, f32)> = ours
            .iter()
            .enumerate()
            .filter(|(_, p)| **p > 0.0)
            .map(|(index, p)| (lm.model.token(stage, index).expect("token"), *p))
            .collect();
        let row = at * width..(at + 1) * width;
        let mut theirs: Vec<(i32, f32)> = kept[row.clone()]
            .iter()
            .copied()
            .zip(probs[row].iter().copied())
            .filter(|(id, _)| *id >= 0)
            .collect();
        ours.sort_unstable_by_key(|(id, _)| *id);
        theirs.sort_unstable_by_key(|(id, _)| *id);
        let names = |row: &[(i32, f32)]| row.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        distance.other_sets += usize::from(names(&ours) != names(&theirs));
        let mass = |row: &[(i32, f32)], id: i32| {
            row.iter()
                .find(|(other, _)| *other == id)
                .map_or(0.0, |(_, p)| f64::from(*p))
        };
        let mut union = [names(&ours), names(&theirs)].concat();
        union.sort_unstable();
        union.dedup();
        let variation = union
            .iter()
            .map(|&id| (mass(&ours, id) - mass(&theirs, id)).abs())
            .sum::<f64>()
            / 2.0;
        distance.variation = distance.variation.max(variation);
        lm.model.feed(ids[at]).expect("feed");
    }
    distance
}

/// The distribution a token is drawn from, at 256 positions of every stage.
/// The scores are bit-exact, so the same tokens must survive both cuts; the
/// probabilities may differ in their last bits.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR / _STAGES_REFERENCE"]
fn real_checkpoint_distributions_match_the_reference() {
    let _guard = mlx_test_guard();
    let expected = load_safetensors(path("MLXCEL_ACE_MUSIC_STAGES_REFERENCE")).expect("reference");
    let mut lm = load();
    for (stage, name) in [
        (SongStage::Plan, "plan"),
        (SongStage::Score, "abc"),
        (SongStage::Music, "music"),
    ] {
        let distance = compare(&mut lm, stage, name, &expected);
        eprintln!(
            "{name}: largest logit difference {:e}, {} positions with another token set, largest \
             total variation {:e}",
            distance.logit, distance.other_sets, distance.variation
        );
        assert_eq!(distance.logit, 0.0, "{name}");
        assert_eq!(distance.other_sets, 0, "{name}");
        assert!(distance.variation < 1e-5, "{name}");
    }
}

fn describe(song: &Song) {
    eprintln!("{}", song.plan);
    if let Some(score) = &song.score {
        eprintln!("{score}");
    }
    for stage in &song.stages {
        if stage.finish == FinishReason::Given {
            continue;
        }
        let seconds = stage.elapsed.as_secs_f64();
        eprintln!(
            "{:?}: {:?}, {} tokens in {seconds:.2} s, {:.1} tokens/s with the prefill",
            stage.stage,
            stage.finish,
            stage.tokens,
            stage.tokens as f64 / seconds
        );
    }
    eprintln!("warnings: {:?}", song.warnings);
    eprintln!("condition: {:?}", song.condition);
}

fn check(song: &Song, seconds: f64) {
    assert_eq!(song.condition.duration_seconds, seconds);
    assert_eq!(song.condition.lyrics, LYRICS);
    assert!(!song.codes.is_empty() && song.codes.len() <= (seconds * 25.0) as usize);
    assert!(song.codes.iter().all(|&code| code < 32_768));
    assert_eq!(song.stages.last().expect("stages").stage, SongStage::Music);
}

fn request(use_abc: bool) -> SongRequest {
    SongRequest {
        caption: "acoustic folk, fingerpicked guitar, soft female vocals".to_string(),
        lyrics: LYRICS.to_string(),
        use_abc,
        duration: Some(12.0),
        vocal_language: Some("en".to_string()),
        seed: 3939,
        ..SongRequest::default()
    }
}

#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR"]
fn real_checkpoint_writes_a_score_and_music() {
    let _guard = mlx_test_guard();
    let song = load().write_song(&request(true), |_| Ok(())).expect("song");
    describe(&song);
    check(&song, 12.0);
    assert!(song.score.is_some());
    assert_eq!(song.stages.len(), 3);
}

/// Without a score, twice: equal seeds give equal songs, whatever the global
/// generator did in between, and another seed another one.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR"]
fn real_checkpoint_repeats_a_song_for_its_seed() {
    let _guard = mlx_test_guard();
    let mut lm = load();
    let first = lm.write_song(&request(false), |_| Ok(())).expect("song");
    describe(&first);
    check(&first, 12.0);
    assert_eq!(first.score, None);
    // The sequence's caches are not kept after the call, which ends in a
    // song or in a caller's cancellation alike.
    assert!(lm.model.is_released());
    let mut asked = 0;
    let cancelled = lm.write_song(&request(false), |_| {
        asked += 1;
        if asked < 4 {
            Ok(())
        } else {
            Err(StageError::Cancelled)
        }
    });
    assert_eq!(cancelled.expect_err("cancelled"), StageError::Cancelled);
    assert!(lm.model.is_released());
    // A server recovers from a panic and keeps the model.
    let mut asked = 0;
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lm.write_song(&request(false), |_| {
            asked += 1;
            assert!(asked < 4, "a panic in the middle of a song");
            Ok(())
        })
    }));
    assert!(panicked.is_err());
    assert!(lm.model.is_released());
    mlxcel_core::random_seed(1);
    let second = lm.write_song(&request(false), |_| Ok(())).expect("song");
    assert_eq!(second.plan, first.plan);
    assert_eq!(second.codes, first.codes);
    let other = SongRequest {
        seed: 3940,
        ..request(false)
    };
    let other = lm.write_song(&other, |_| Ok(())).expect("song");
    assert_ne!(other.codes, first.codes);
}

/// Every given value ends up in the plan the real model writes.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR"]
fn real_checkpoint_keeps_given_values_and_a_supplied_score() {
    let _guard = mlx_test_guard();
    let song = load()
        .write_song(
            &SongRequest {
                score: Some(
                    "X:1\nM:3/4\nL:1/8\nQ:1/4=132\nK:Bbm\nB2 d2 f2|f2 d2 B2|F6|".to_string(),
                ),
                ..request(true)
            },
            |_| Ok(()),
        )
        .expect("song");
    describe(&song);
    check(&song, 12.0);
    assert_eq!(song.condition.bpm.as_deref(), Some("132"));
    assert_eq!(song.condition.key_scale.as_deref(), Some("B\u{266d} minor"));
    assert_eq!(song.condition.time_signature.as_deref(), Some("3"));
    assert_eq!(song.stages[1].finish, FinishReason::Given);
}
