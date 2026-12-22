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
//! Drafted stages against the same stages decoded one token at a time, on a
//! tiny loop model.

use mlxcel_core::array_to_raw_bytes;

use super::super::drafter_test_support::Drafter;
use super::super::driver::sampling;
use super::tests::{FIRST_MUSIC, stage_lm_at, token_ids};
use super::*;
use crate::models::ace_music_loop::test_support::{max_error, values};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::musicgen::stage_decode::{Stage, StageEnd, TextCodec};
use crate::musicgen::stage_draft::DraftRule;

const STAGES: [SongStage; 3] = [SongStage::Plan, SongStage::Score, SongStage::Music];
const PROMPT: [i32; 6] = [5, 9, 2, 40, 7, 33];

/// Token `n` reads as `n;`, so a marker can name one token or two.
struct Numbers;

impl TextCodec for Numbers {
    fn encode(&self, _: &str) -> Result<Vec<i32>, String> {
        unreachable!("these stages take tokens")
    }

    fn decode(&self, ids: &[i32]) -> Result<String, String> {
        Ok(ids.iter().map(|id| format!("{id};")).collect())
    }
}

fn options(length: usize, rule: DraftRule) -> DraftOptions {
    DraftOptions {
        plan: length,
        score: length,
        music: length,
        bits: None,
        rules: [rule; 3],
    }
}

/// The tiny model with a drafter of random weights.
fn drafting_lm(depth: usize, length: usize, rule: DraftRule) -> StageLm {
    let mut lm = stage_lm_at(Some(depth));
    let drafter = Drafter::new(FIRST_MUSIC + MUSIC_CODES, 3).write();
    lm.load_drafter(drafter.path(), &options(length, rule), &token_ids())
        .expect("drafter");
    lm
}

/// The most tokens one round may draft on this host and still compare the
/// drafted text with plain decoding bit for bit, at most `most`.
///
/// On GPU generations 13 and 14 the Metal dense-product overlay sends a product
/// of up to `MLXCEL_DENSE_GEMV_ROWS` rows through per-row GEMV and a wider
/// block through the steel GEMM tile, which sums in another order (issue
/// #3468). A verify block wider than the cap then parts from the single-token
/// chain, and drafting can change a song (see Drafting in
/// docs/music-generation.md; issue #3877). The default cap is 2 (#3774), and
/// this clamp assumes no chip's default goes below it, so two rows stay exact
/// and the exact-text comparisons run at that width there.
/// Generation 15 and later route such products to `gemv_wide` instead, where
/// these tests pass at their full draft lengths, so the clamp leaves them
/// alone.
fn exact_draft_length(most: usize) -> usize {
    if mlxcel_core::hardware::get_hardware().few_row_dense_gemv() {
        return most.min(1);
    }
    most
}

struct Ask<'a> {
    stage: SongStage,
    sampling: StageSampling,
    marker: Option<&'a str>,
    stop_tokens: &'a [i32],
    limit: usize,
    seed: u64,
}

impl Ask<'_> {
    /// `stage` with its own sampling and no end but the limit.
    fn new(stage: SongStage, limit: usize, seed: u64) -> Self {
        Self {
            stage,
            sampling: sampling(stage),
            marker: None,
            stop_tokens: &[],
            limit,
            seed,
        }
    }

    fn run<M: StageModel<Vocabulary = SongStage>>(&self, model: &mut M) -> (StageEnd, Vec<i32>) {
        let mut ids = Vec::new();
        let mut shown = Vec::new();
        let end = Stage {
            prompt: &PROMPT,
            vocabulary: self.stage,
            sampling: self.sampling,
            marker: self.marker,
            stop_tokens: self.stop_tokens,
            limit: self.limit,
            seed: self.seed,
        }
        .decode(model, &Numbers, &mut ids, |tokens| {
            shown.push(tokens.to_vec());
            Ok::<_, String>(())
        })
        .expect("decode");
        // A caller may use what it is shown at once, so none of it is taken
        // back and no proposal is in it.
        for tokens in &shown {
            assert!(ids.starts_with(tokens), "{tokens:?} of {ids:?}");
        }
        (end, ids)
    }
}

/// The proposals `tokens` of `stage`, as a drafter gives them.
fn draft_of(lm: &StageLm, stage: SongStage, tokens: &[i32]) -> RestrictedDraft {
    let position = |&token: &i32| lm.head(stage).index_of(token).expect("in the stage") as i32;
    let positions: Vec<i32> = tokens.iter().map(position).collect();
    let shape = [1, tokens.len() as i32];
    RestrictedDraft {
        positions: mlxcel_core::from_slice_i32(&positions, &shape),
        tokens: mlxcel_core::from_slice_i32(tokens, &shape),
    }
}

/// Proposes what it is told, in place of the drafter: the plain text, with
/// every token at a position `wrong` names replaced.
struct Told<'a> {
    lm: &'a mut StageLm,
    text: &'a [i32],
    count: usize,
    wrong: fn(usize) -> bool,
    /// Tokens each round gave.
    taken: Vec<usize>,
}

impl StageModel for Told<'_> {
    type Vocabulary = SongStage;

    fn context(&self) -> usize {
        self.lm.context()
    }

    fn start<E: From<String>>(
        &mut self,
        prompt: &[i32],
        before_evaluation: impl FnMut() -> Result<(), E>,
    ) -> Result<(), E> {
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
        self.lm.sample(stage, sampling, history, draw)
    }

    fn enter(&mut self, stage: SongStage) {
        self.lm.enter(stage);
    }

    fn advance(&mut self, step: Step<'_, SongStage>) -> Result<Vec<i32>, String> {
        let at = step.history.len();
        let count = self.count.min(step.most - 1).min(self.text.len() - at);
        let (Some(anchor), 1..) = (step.unfed, count) else {
            return self.lm.advance(step);
        };
        let head = self.lm.head(step.vocabulary);
        let tokens: Vec<i32> = (at..at + count)
            .map(|position| {
                let right = self.text[position];
                if !(self.wrong)(position) {
                    return right;
                }
                let next = head.index_of(right).expect("in the stage") + 1;
                head.token(next % head.len()).expect("a token")
            })
            .collect();
        let draft = draft_of(self.lm, step.vocabulary, &tokens);
        let history = self
            .lm
            .positions(step.vocabulary, step.sampling, step.history);
        let round = RoundSampling {
            sampling: step.sampling,
            history: &history,
            draw: step.draw,
        };
        let taken = self.lm.verify(anchor, &draft, step.vocabulary, &round)?;
        self.taken.push(taken.len());
        Ok(taken)
    }
}

/// The text is the plain text at every depth, in every stage, for both ways
/// to draft and every draft length.
#[test]
fn a_drafted_stage_writes_the_plain_text() {
    let _guard = mlx_test_guard();
    const LIMIT: usize = 16;
    use DraftRule::{Coupled, Greedy};
    let cases = [
        (1, SongStage::Score, 8, Coupled),
        (2, SongStage::Plan, 7, Greedy),
        (2, SongStage::Plan, 7, Coupled),
        (2, SongStage::Score, 1, Greedy),
        (2, SongStage::Score, 8, Coupled),
        (2, SongStage::Music, 4, Greedy),
        (2, SongStage::Music, 4, Coupled),
        (3, SongStage::Score, 5, Greedy),
    ];
    let most = exact_draft_length(8);
    for depth in [1, 2, 3] {
        let mut plain = stage_lm_at(Some(depth));
        for (_, stage, length, rule) in cases.into_iter().filter(|case| case.0 == depth) {
            let length = length.min(most);
            {
                let mut drafted = drafting_lm(depth, length, rule);
                for seed in 0..5 {
                    let ask = Ask::new(stage, LIMIT, seed);
                    let expected = ask.run(&mut plain);
                    assert_eq!(expected.1.len(), LIMIT);
                    let what = format!("depth {depth} {stage:?} {length} {rule:?} seed {seed}");
                    assert_eq!(ask.run(&mut drafted), expected, "{what}");
                    let counts = drafted.take_counts();
                    assert!(counts.rounds > 0, "{what}");
                    assert!(counts.drafted <= counts.rounds * length, "{what}");
                }
            }
        }
    }
}

/// Greedy decoding is the case `top_k = 1`.
#[test]
fn greedy_text_is_the_plain_text() {
    let _guard = mlx_test_guard();
    let mut plain = stage_lm_at(None);
    let mut drafted = drafting_lm(2, exact_draft_length(5), DraftRule::Greedy);
    for stage in STAGES {
        let mut ask = Ask::new(stage, 30, 0);
        ask.sampling.top_k = 1;
        assert_eq!(ask.run(&mut drafted), ask.run(&mut plain), "{stage:?}");
    }
}

/// Proposals that are right, wrong, or wrong now and then give the plain text.
/// Right ones fill the round, wrong ones leave one token of it. The penalty
/// window of the music stage reaches across rounds and into the block.
#[test]
fn the_text_does_not_depend_on_the_proposals() {
    let _guard = mlx_test_guard();
    const LIMIT: usize = 60;
    let mut lm = drafting_lm(2, 1, DraftRule::Greedy);
    let mut plain = stage_lm_at(None);
    for stage in STAGES {
        let ask = Ask::new(stage, LIMIT, 9);
        let expected = ask.run(&mut plain);
        let rules: [(fn(usize) -> bool, &str); 4] = [
            (|_| false, "right"),
            (|_| true, "wrong"),
            (|at| at % 3 == 0, "every third wrong"),
            (|at| at % 7 == 6, "every seventh wrong"),
        ];
        for (wrong, name) in rules {
            for count in [4, 8] {
                let mut told = Told {
                    lm: &mut lm,
                    text: &expected.1,
                    count,
                    wrong,
                    taken: Vec::new(),
                };
                assert_eq!(ask.run(&mut told), expected, "{stage:?} {name} {count}");
                match name {
                    "right" => {
                        let full = (LIMIT - 1) / (count + 1);
                        assert!(told.taken[..full].iter().all(|&taken| taken == count + 1));
                    }
                    "wrong" => assert!(told.taken.iter().all(|&taken| taken == 1)),
                    _ => {}
                }
            }
        }
    }
}

/// A strong penalty over a window shorter than a block, where a token that
/// was just drafted counts already: the case a penalty built from the text
/// before the block gets wrong.
#[test]
fn the_penalty_counts_the_tokens_of_the_block() {
    let _guard = mlx_test_guard();
    let count = exact_draft_length(8);
    let mut lm = drafting_lm(1, 1, DraftRule::Greedy);
    let mut plain = stage_lm_at(Some(1));
    for window in [1, 3, 20] {
        let mut ask = Ask::new(SongStage::Score, 40, 5);
        ask.sampling = StageSampling {
            temperature: 0.5,
            top_k: 2,
            top_p: 1.0,
            penalty: 1.5,
            window,
        };
        let expected = ask.run(&mut plain);
        let mut distinct = expected.1.clone();
        distinct.sort_unstable();
        distinct.dedup();
        assert!(distinct.len() < expected.1.len(), "nothing repeats");
        let mut told = Told {
            lm: &mut lm,
            text: &expected.1,
            count,
            wrong: |_| false,
            taken: Vec::new(),
        };
        assert_eq!(ask.run(&mut told), expected, "window {window}");
        assert_eq!(told.taken[0], count + 1, "window {window}");
    }
}

/// A marker, a stop token and the limit end the stage at the same token as in
/// plain decoding when they fall inside a block, and what the block held
/// beyond them is not part of the text. The next stage starts clean.
#[test]
fn a_stage_can_end_inside_a_block() {
    let _guard = mlx_test_guard();
    let mut lm = drafting_lm(2, 1, DraftRule::Greedy);
    let mut plain = stage_lm_at(None);
    let long = Ask::new(SongStage::Score, 30, 2).run(&mut plain).1;
    // The first block after the first token holds tokens 1 to 9.
    let marker = format!("{};{};", long[3], long[4]);
    let stop = [long[5]];
    for (name, marker, stops, limit) in [
        ("marker", Some(marker.as_str()), &[][..], 30),
        ("stop token", None, &stop[..], 30),
        ("limit", None, &[][..], 6),
    ] {
        let mut ask = Ask::new(SongStage::Score, limit, 2);
        (ask.marker, ask.stop_tokens) = (marker, stops);
        let expected = ask.run(&mut plain);
        assert!(expected.1.len() < 9, "{name}");
        let mut told = Told {
            lm: &mut lm,
            text: &long,
            count: 8,
            wrong: |_| false,
            taken: Vec::new(),
        };
        assert_eq!(ask.run(&mut told), expected, "{name}");
        assert_eq!(told.taken.len(), 1, "{name}");
    }
}

/// After rounds that kept everything, a part and nothing of their proposals,
/// the drafter scores what one that read the whole text at once scores: it has
/// read every token the model ran once, in order, and no dropped one. The text
/// cannot show this, since a drafter that lost its place only proposes worse.
#[test]
fn the_drafter_reads_every_kept_token_once() {
    let _guard = mlx_test_guard();
    const STAGE: SongStage = SongStage::Score;
    const COUNT: usize = 5;
    let mut plain = stage_lm_at(None);
    let ask = Ask::new(STAGE, 40, 3);
    let text = ask.run(&mut plain).1;
    let scores = |lm: &mut StageLm, anchor: i32| -> Vec<Vec<f32>> {
        let mut rows = Vec::new();
        lm.drafter
            .as_mut()
            .expect("drafter")
            .propose_told(STAGE, anchor, COUNT, |step, scores| {
                rows.push(values(scores));
                mlxcel_core::from_slice_i32(&[step as i32], &[1, 1])
            })
            .expect("draft");
        rows
    };

    let mut lm = drafting_lm(2, COUNT, DraftRule::Greedy);
    lm.enter(STAGE);
    lm.start(&PROMPT, || Ok::<_, String>(())).expect("prefill");
    let mut at = 1;
    for wrong in [None, Some(2), Some(0), None, Some(4)] {
        // A round's draft moves the drafter's cache on; what it proposes is
        // replaced.
        scores(&mut lm, text[at - 1]);
        let mut told = text[at..at + COUNT].to_vec();
        if let Some(wrong) = wrong {
            told[wrong] = (told[wrong] + 1) % 50;
        }
        let draft = draft_of(&lm, STAGE, &told);
        let history = lm.positions(STAGE, &ask.sampling, &text[..at]);
        let round = RoundSampling {
            sampling: &ask.sampling,
            history: &history,
            draw: Draw {
                seed: ask.seed,
                position: at,
            },
        };
        let taken = lm
            .verify(text[at - 1], &draft, STAGE, &round)
            .expect("round");
        assert_eq!(taken.len(), wrong.unwrap_or(COUNT) + 1);
        assert_eq!(taken, text[at..at + taken.len()]);
        at += taken.len();
    }

    let mut whole = drafting_lm(2, COUNT, DraftRule::Greedy);
    whole.enter(STAGE);
    let run = [&PROMPT[..], &text[..at - 1]].concat();
    whole.start(&run, || Ok::<_, String>(())).expect("prefill");
    let followed = |lm: &StageLm| lm.drafter.as_ref().expect("drafter").follower.followed();
    assert_eq!([followed(&lm), followed(&whole)], [run.len(); 2]);
    let anchor = text[at - 1];
    let (rounds, whole) = (scores(&mut lm, anchor), scores(&mut whole, anchor));
    let error = rounds
        .iter()
        .zip(&whole)
        .fold(0.0f32, |worst, (a, b)| worst.max(max_error(a, b)));
    println!("max error {error}");
    assert!(error <= 0.0625, "{error}");
}

/// The caller is asked before every round and can end the stage there.
#[test]
fn a_caller_can_cancel_between_rounds() {
    let _guard = mlx_test_guard();
    let mut lm = drafting_lm(1, 4, DraftRule::Greedy);
    let mut ids = Vec::new();
    let mut asked = Vec::new();
    let ask = Ask::new(SongStage::Score, 40, 1);
    let end = Stage {
        prompt: &PROMPT,
        vocabulary: ask.stage,
        sampling: ask.sampling,
        marker: None,
        stop_tokens: &[],
        limit: ask.limit,
        seed: ask.seed,
    }
    .decode(&mut lm, &Numbers, &mut ids, |tokens| {
        asked.push(tokens.len());
        if asked.len() == 4 {
            return Err("cancelled".to_string());
        }
        Ok(())
    });
    assert_eq!(end, Err("cancelled".to_string()));
    assert_eq!(asked.len(), 4);
    assert_eq!(asked[..2], [0, 1], "the prompt, then the first round");
    assert_eq!(*asked.last().expect("asked"), ids.len());
    lm.release();
    assert!(lm.is_released());
    assert_eq!(lm.take_counts(), DraftCounts::default(), "of no later song");
    assert!(lm.round(5, 1, &step(&ask)).is_err(), "nothing to continue");
    // Neither the cancelled stage nor the failed round reaches the next song.
    assert_eq!(ask.run(&mut lm), ask.run(&mut stage_lm_at(Some(1))));
}

/// Weights that are not numbers cost proposals, never the text.
#[test]
fn a_drafter_without_numbers_changes_nothing() {
    let _guard = mlx_test_guard();
    let mut plain = stage_lm_at(Some(1));
    for rule in [DraftRule::Greedy, DraftRule::Coupled] {
        let mut drafter = Drafter::new(FIRST_MUSIC + MUSIC_CODES, 3);
        for weight in drafter.weights.values_mut() {
            *weight = mlxcel_core::multiply_scalar(weight, f32::NAN);
        }
        let mut lm = stage_lm_at(Some(1));
        lm.load_drafter(drafter.write().path(), &options(4, rule), &token_ids())
            .expect("drafter");
        for stage in STAGES {
            let ask = Ask::new(stage, 12, 2);
            assert_eq!(ask.run(&mut lm), ask.run(&mut plain), "{stage:?} {rule:?}");
            assert!(lm.take_counts().rounds > 0, "{stage:?} {rule:?}");
        }
    }
}

fn step<'a>(ask: &'a Ask<'_>) -> Step<'a, SongStage> {
    Step {
        unfed: Some(5),
        vocabulary: ask.stage,
        sampling: &ask.sampling,
        history: &[5],
        draw: Draw {
            seed: 0,
            position: 1,
        },
        most: 9,
    }
}

/// A drafter whose weights cannot be used leaves the model as it was, which a
/// caller that did not ask for drafting goes on with.
#[test]
fn a_drafter_that_fails_to_load_leaves_plain_decoding() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm_at(Some(1));
    let mut drafter = Drafter::new(FIRST_MUSIC + MUSIC_CODES, 3);
    drafter.weights.remove("fc.weight");
    let error = lm
        .load_drafter(
            drafter.write().path(),
            &options(4, DraftRule::Greedy),
            &token_ids(),
        )
        .expect_err("refused");
    assert!(
        error.starts_with("drafter: ") && error.contains("fc"),
        "{error}"
    );
    let ask = Ask::new(SongStage::Score, 8, 1);
    assert_eq!(ask.run(&mut lm), ask.run(&mut stage_lm_at(Some(1))));
    assert_eq!(lm.take_counts().rounds, 0);
}

/// A stage told not to draft runs the plain path beside stages that do.
#[test]
fn a_stage_without_drafts_takes_the_plain_path() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm_at(None);
    let drafter = Drafter::new(FIRST_MUSIC + MUSIC_CODES, 3).write();
    let only_music = DraftOptions {
        plan: 0,
        score: 0,
        ..options(3, DraftRule::Greedy)
    };
    lm.load_drafter(drafter.path(), &only_music, &token_ids())
        .expect("drafter");
    let mut plain = stage_lm_at(None);
    for stage in STAGES {
        let ask = Ask::new(stage, 12, 4);
        assert_eq!(ask.run(&mut lm), ask.run(&mut plain), "{stage:?}");
        let rounds = lm.take_counts().rounds;
        assert_eq!(rounds > 0, stage == SongStage::Music, "{stage:?}");
    }
}

/// The block's scores are the single steps' scores, bit for bit, in every
/// stage: the property the equal texts above rest on.
#[test]
fn block_scores_equal_single_step_scores() {
    let _guard = mlx_test_guard();
    const BLOCK: [i32; 6] = [12, 3, 3, 44, 20, 8];
    let mut lm = drafting_lm(2, 1, DraftRule::Greedy);
    lm.start(&PROMPT, || Ok::<_, String>(())).expect("prefill");
    let input = mlxcel_core::from_slice_i32(&BLOCK, &[1, BLOCK.len() as i32]);
    let block = lm
        .model
        .verify_layer_state(&input, &mut lm.state, &[])
        .expect("verify");
    let blocks = STAGES.map(|stage| array_to_raw_bytes(&lm.head(stage).scores(&block.hidden)));
    lm.start(&PROMPT, || Ok::<_, String>(())).expect("prefill");
    for (row, &token) in BLOCK.iter().enumerate() {
        lm.feed(token).expect("feed");
        for (stage, block) in STAGES.into_iter().zip(&blocks) {
            let single = array_to_raw_bytes(&lm.stage_scores(stage));
            let row = &block[row * single.len()..(row + 1) * single.len()];
            assert!(row == single, "{stage:?} token {token}");
        }
    }
}
