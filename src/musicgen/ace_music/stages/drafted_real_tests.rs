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

//! Drafting on the released checkpoint.
//!
//! Ignored: they read `MLXCEL_ACE_MUSIC_LM_DIR` and
//! `MLXCEL_ACE_MUSIC_DRAFTER_DIR`.

use std::path::PathBuf;

use mlxcel_core::dtype;

use super::super::driver::sampling;
use super::super::tokens::StageTokenizer;
use super::super::{SongRequest, driver, request::Prepared};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::stage_draft::DraftRule;

const LYRICS: &str = "[Verse]\nMorning light on the harbour wall\nI hear the gulls before they call\nCoffee steam and a folded map\nThe kettle hums and the windows tap\n\n[Chorus]\nCarry me home on the evening tide\nLanterns low on the water side\n";

fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).expect(name))
}

fn load(rule: DraftRule, bits: Option<i32>) -> (StageLm, StageTokenizer) {
    let dir = path("MLXCEL_ACE_MUSIC_LM_DIR");
    let tokenizer = StageTokenizer::load(&dir).expect("tokenizer");
    let mut lm = StageLm::load(&dir, Some(2), tokenizer.ids()).expect("load");
    let options = DraftOptions {
        plan: 8,
        score: 8,
        music: 8,
        bits,
        rules: [rule; 3],
    };
    lm.load_drafter(
        &path("MLXCEL_ACE_MUSIC_DRAFTER_DIR"),
        &options,
        tokenizer.ids(),
    )
    .expect("drafter");
    (lm, tokenizer)
}

/// A 60 s song. The first two requests are the epic's sample songs.
fn request(index: usize) -> SongRequest {
    let (caption, lyrics, language, seed) = [
        (
            "a warm instrumental jazz trio with piano, upright bass and brushed drums",
            "",
            None,
            42,
        ),
        (
            "a calm folk song with acoustic guitar and a soft female voice",
            LYRICS,
            Some("en"),
            7,
        ),
        (
            "driving electronic track with a deep bass, arpeggiated synths and a male singer",
            "[Verse]\nNeon over empty streets\nEvery window keeps the beat\n\n[Chorus]\nRun with me \
             until the morning",
            Some("en"),
            3944,
        ),
    ][index];
    SongRequest {
        caption: caption.to_string(),
        lyrics: lyrics.to_string(),
        use_abc: true,
        duration: Some(60.0),
        vocal_language: language.map(str::to_string),
        seed,
        ..SongRequest::default()
    }
}

fn floats(tensor: &MlxArray) -> Vec<f32> {
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::astype(tensor, dtype::FLOAT32))
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .collect()
}

/// Runs the model without drafts and keeps every sequence it decodes.
struct Recorder<'a> {
    lm: &'a mut StageLm,
    stage: SongStage,
    sequences: Vec<(SongStage, u64, Vec<i32>, Vec<i32>)>,
}

impl StageModel for Recorder<'_> {
    type Vocabulary = SongStage;

    fn context(&self) -> usize {
        self.lm.context()
    }

    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
        self.sequences
            .push((self.stage, 0, prompt.to_vec(), Vec::new()));
        // No stage is entered, so the plain prefill runs.
        self.lm.start(prompt, before_evaluation)
    }

    fn feed(&mut self, token: i32) -> Result<(), String> {
        self.lm.feed(token)
    }

    fn sample(
        &mut self,
        stage: SongStage,
        sampling: &StageSampling,
        history: &[i32],
        draw: Draw,
    ) -> Result<i32, String> {
        let token = self.lm.sample(stage, sampling, history, draw)?;
        let sequence = self.sequences.last_mut().expect("a sequence");
        sequence.1 = draw.seed;
        sequence.3.push(token);
        Ok(token)
    }

    fn enter(&mut self, stage: SongStage) {
        self.stage = stage;
    }
}

/// The plain sequences of one song: stage, seed, prompt, tokens.
fn sequences(
    lm: &mut StageLm,
    tokenizer: &StageTokenizer,
    request: &SongRequest,
) -> Vec<(SongStage, u64, Vec<i32>, Vec<i32>)> {
    let request = Prepared::new(request).expect("request");
    let mut recorder = Recorder {
        lm,
        stage: SongStage::Plan,
        sequences: Vec::new(),
    };
    driver::write_song(
        &mut recorder,
        tokenizer,
        tokenizer.ids(),
        &request,
        &mut |_| Ok(()),
    )
    .expect("song");
    recorder.sequences
}

/// How good each way to draft is, position by position in a block, along the
/// text the model writes itself: the chance that a proposal is accepted given
/// that the ones before it were.
///
/// - greedy: the drafter's best token is the stage's draw.
/// - coupled: the drafter's draw with the stage's noise is the stage's draw.
/// - overlap: `sum(min(p, q))`, what accepting with probability `p / q` and
///   drawing again from the residual reaches. The bound for that verifier.
///
/// The per-round figure assumes nothing beyond these: it follows every block
/// to its first rejection (greedy, coupled) or weighs it by the product of
/// its overlaps.
#[test]
#[ignore = "needs the ACE-Music checkpoint"]
fn real_checkpoint_acceptance_of_each_verifier() {
    let _guard = mlx_test_guard();
    const COUNT: usize = 7;
    for bits in [None, Some(8), Some(4)] {
        let (mut lm, tokenizer) = load(DraftRule::Greedy, bits);
        // Per stage: blocks, then greedy, coupled and overlap per position,
        // and accepted per round of each.
        let mut sums = [(0usize, [[0.0f64; COUNT]; 3], [[0.0f64; COUNT]; 3]); 3];
        for request in (0..3).map(request) {
            for (stage, seed, prompt, text) in sequences(&mut lm, &tokenizer, &request) {
                let rule = sampling(stage);
                let sum = &mut sums[stage as usize];
                lm.enter(stage);
                lm.start(&prompt, || Ok::<_, String>(())).expect("prefill");
                let mut at = 1;
                while at + COUNT <= text.len() {
                    let anchor = text[at - 1];
                    let held: Vec<i32> = lm.positions(stage, &rule, &text[..at]);
                    let round = RoundSampling {
                        sampling: &rule,
                        history: &held,
                        draw: Draw { seed, position: at },
                    };
                    let told: Vec<_> = text[at..at + COUNT]
                        .iter()
                        .map(|&token| {
                            let position = lm.head(stage).index_of(token).unwrap_or(0) as i32;
                            mlxcel_core::from_slice_i32(&[position], &[1, 1])
                        })
                        .collect();
                    let told_refs: Vec<&MlxArray> =
                        told.iter().filter_map(|t| t.as_ref()).collect();
                    let mut drafts = Vec::new();
                    let drafter = lm.drafter.as_mut().expect("drafter");
                    let draft = drafter
                        .propose_told(stage, anchor, COUNT, |step, scores| {
                            let q = round.distribution(scores, &told_refs[..step]);
                            let coupled =
                                crate::musicgen::stage_decode::Pick::new(&q, round.draw_at(step));
                            let greedy = mlxcel_core::argmax(scores, -1, true);
                            drafts.push((q, coupled.index, greedy));
                            mlxcel_core::copy(&told[step])
                        })
                        .expect("draft");
                    let anchor = mlxcel_core::from_slice_i32(&[anchor], &[1, 1]);
                    let input = mlxcel_core::concatenate_many(&[&anchor, &draft.tokens], 1);
                    let block = lm
                        .model
                        .verify_layer_state(&input, &mut lm.state, drafter.taps())
                        .expect("verify");
                    lm.model
                        .rollback_layer_state(&mut lm.state, &block, COUNT)
                        .expect("rollback");
                    drafter.follower.follow(&block.taps, COUNT);
                    let scores = lm.head(stage).scores(&block.hidden);
                    let size = mlxcel_core::array_shape(&scores)[2];
                    sum.0 += 1;
                    let mut alive = [1.0f64; 3];
                    for (step, (q, coupled, greedy)) in drafts.iter().enumerate() {
                        let row = step as i32;
                        let row = mlxcel_core::slice(&scores, &[0, row, 0], &[1, row + 1, size]);
                        let row = mlxcel_core::reshape(&row, &[1, size]);
                        let p = round.distribution(&row, &told_refs[..step]);
                        let less = mlxcel_core::less(&p, q);
                        let overlap =
                            mlxcel_core::sum_axis(&mlxcel_core::where_cond(&less, &p, q), -1, true);
                        let truth = mlxcel_core::item_i32(&told[step]);
                        let hit = |array: &MlxArray| {
                            let array = mlxcel_core::astype(array, dtype::INT32);
                            f64::from(u8::from(mlxcel_core::item_i32(&array) == truth))
                        };
                        let rates = [
                            hit(greedy),
                            hit(coupled),
                            f64::from(mlxcel_core::item_f32(&overlap)),
                        ];
                        for (way, rate) in rates.into_iter().enumerate() {
                            alive[way] *= rate;
                            sum.1[way][step] += rate;
                            sum.2[way][step] += alive[way];
                        }
                    }
                    at += COUNT;
                }
            }
        }
        for (stage, (blocks, each, alive)) in ["plan", "score", "music"].iter().zip(&sums) {
            for (way, name) in ["greedy", "coupled", "overlap"].iter().enumerate() {
                let mean =
                    |row: &[f64; COUNT]| row.map(|sum| (sum / *blocks as f64 * 1e3).round() / 1e3);
                let alive = mean(&alive[way]);
                let mut total = 0.0;
                let per_round = alive.map(|rate| {
                    total += rate;
                    (total * 1e3).round() / 1e3
                });
                println!(
                    "bits {bits:?} {stage} ({blocks} blocks) {name}: per position {:?}, accepted \
                     per round by length {per_round:?}",
                    mean(&each[way])
                );
            }
        }
    }
}

/// How far the scores of verified blocks are from those of single steps, and
/// beside it how far single steps are from each other when only the prefill is
/// cut differently. Both are the same function of the same tokens, so the
/// second is the noise plain decoding already has.
///
/// The score error is the largest of any token; the distance is the total
/// variation between the distributions the stage draws from.
#[test]
#[ignore = "needs the ACE-Music checkpoint"]
fn real_checkpoint_blocks_against_single_steps() {
    let _guard = mlx_test_guard();
    const COUNT: usize = 8;
    let (mut lm, tokenizer) = load(DraftRule::Greedy, Some(8));
    for request in (0..3).map(request) {
        for (stage, _, prompt, text) in sequences(&mut lm, &tokenizer, &request) {
            let text = &text[..text.len().min(400)];
            let rule = sampling(stage);
            let mut single = Vec::new();
            lm.start(&prompt, || Ok::<_, String>(())).expect("prefill");
            for &token in text {
                lm.feed(token).expect("feed");
                single.push(mlxcel_core::copy(&lm.stage_scores(stage)));
                mlxcel_core::eval(single.last().expect("scores"));
            }
            let report = |lm: &StageLm, name: &str, rows: &[UniquePtr<MlxArray>]| {
                let (mut differing, mut worst, mut total, mut far) = (0, 0.0f32, 0.0, 0.0f32);
                for (at, (row, expected)) in rows.iter().zip(&single).enumerate() {
                    let error = floats(row)
                        .iter()
                        .zip(floats(expected))
                        .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
                    let held = lm.positions(stage, &rule, &text[..=at]);
                    let round = RoundSampling {
                        sampling: &rule,
                        history: &held,
                        draw: Draw {
                            seed: 0,
                            position: 0,
                        },
                    };
                    let law = |row: &MlxArray| floats(&round.distribution(row, &[]));
                    let distance: f32 = law(row)
                        .iter()
                        .zip(law(expected))
                        .map(|(a, b)| (a - b).abs() / 2.0)
                        .sum();
                    differing += usize::from(error > 0.0);
                    worst = worst.max(error);
                    total += distance;
                    far = far.max(distance);
                }
                println!(
                    "{stage:?} {name}: {differing} of {} positions differ, scores by at most \
                     {worst}, distance mean {:.5}, largest {far:.5}",
                    rows.len(),
                    total / rows.len() as f32
                );
            };

            lm.start(&prompt, || Ok::<_, String>(())).expect("prefill");
            let mut blocks = Vec::new();
            for tokens in text.chunks(COUNT) {
                let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
                let block = lm
                    .model
                    .verify_layer_state(&input, &mut lm.state, &[])
                    .expect("verify");
                let scores = lm.head(stage).scores(&block.hidden);
                let size = mlxcel_core::array_shape(&scores)[2];
                for row in 0..tokens.len() as i32 {
                    let row = mlxcel_core::slice(&scores, &[0, row, 0], &[1, row + 1, size]);
                    let row = mlxcel_core::reshape(&row, &[1, size]);
                    mlxcel_core::eval(&row);
                    blocks.push(row);
                }
            }
            let mut other = Vec::new();
            lm.state = lm.model.make_layer_state().expect("state");
            for tokens in prompt.chunks(61) {
                lm.run(tokens).expect("prefill");
            }
            for &token in text {
                lm.feed(token).expect("feed");
                other.push(mlxcel_core::copy(&lm.stage_scores(stage)));
                mlxcel_core::eval(other.last().expect("scores"));
            }
            report(&lm, "blocks", &blocks);
            report(&lm, "other prefill", &other);
        }
    }
}

/// Tokens per second and accepted proposals per round for every draft length
/// and both rules, beside plain decoding, in one process. A stage's time is
/// its report's, prefill included. Needs an optimized build.
fn sweep(index: usize) {
    let _guard = mlx_test_guard();
    let (mut lm, tokenizer) = load(DraftRule::Greedy, Some(8));
    let request = Prepared::new(&request(index)).expect("request");
    let mut first: Option<Vec<u32>> = None;
    let mut sing = |lm: &mut StageLm, name: &str| {
        let song = driver::write_song(lm, &tokenizer, tokenizer.ids(), &request, &mut |_| Ok(()))
            .expect("song");
        lm.release();
        print!("request {index} {name}:");
        for report in &song.stages {
            let seconds = report.elapsed.as_secs_f64();
            let speed = report.tokens as f64 / seconds;
            print!(" {:?} {} tokens {speed:.1}/s", report.stage, report.tokens);
            if let Some(drafts) = report.drafts {
                let rounds = drafts.rounds as f64;
                print!(" accepted {:.2}", drafts.accepted as f64 / rounds);
            }
            print!(";");
        }
        let plain = first.get_or_insert_with(|| song.codes.clone());
        let equal = plain
            .iter()
            .zip(&song.codes)
            .take_while(|(a, b)| a == b)
            .count();
        println!(" first {equal} music tokens equal");
    };
    let drafter = lm.drafter.take();
    sing(&mut lm, "warm-up");
    lm.drafter = drafter;
    for length in 1..=8 {
        let drafter = lm.drafter.take();
        sing(&mut lm, "plain");
        lm.drafter = drafter;
        for rule in [DraftRule::Greedy, DraftRule::Coupled] {
            let drafter = lm.drafter.as_mut().expect("drafter");
            drafter.options = DraftOptions {
                plan: length,
                score: length,
                music: length,
                bits: Some(8),
                rules: [rule; 3],
            };
            sing(&mut lm, &format!("{rule:?} {length}"));
        }
    }
}

#[test]
#[ignore = "needs the ACE-Music checkpoint"]
fn real_checkpoint_speed_instrumental() {
    sweep(0);
}

#[test]
#[ignore = "needs the ACE-Music checkpoint"]
fn real_checkpoint_speed_lyrics() {
    sweep(1);
}

#[test]
#[ignore = "needs the ACE-Music checkpoint"]
fn real_checkpoint_speed_other() {
    sweep(2);
}
