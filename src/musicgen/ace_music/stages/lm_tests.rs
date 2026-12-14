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

//! The stage heads over a tiny random-weight loop model whose table has a row
//! for every music token.

use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::dtype;
use serde_json::json;

use super::super::driver::sampling;
use super::*;
use crate::models::ace_music_loop::test_support::{Checkpoint, HIDDEN, VOCAB, values};
use crate::models::embedding_test_support::mlx_test_guard;

pub(super) const FIRST_MUSIC: i32 = VOCAB as i32;
const STAGES: [SongStage; 3] = [SongStage::Plan, SongStage::Score, SongStage::Music];

fn stage_lm() -> StageLm {
    stage_lm_at(None)
}

pub(super) fn token_ids() -> TokenIds {
    TokenIds {
        first_music: FIRST_MUSIC,
        end_of_text: 50,
        stops: [50, 52],
    }
}

pub(super) fn stage_lm_at(depth: Option<usize>) -> StageLm {
    let mut checkpoint = Checkpoint::new();
    let table = checkpoint
        .weights
        .get_mut("language_model.model.embed_tokens.weight")
        .expect("table");
    let codes: Vec<f32> = (0..MUSIC_CODES * HIDDEN)
        .map(|at| (at % 1009 * 7919 % 1009) as f32 / 504.5 - 1.0)
        .collect();
    let codes = mlxcel_core::from_slice_f32(&codes, &[MUSIC_CODES, HIDDEN]);
    *table = mlxcel_core::concatenate(table, &mlxcel_core::astype(&codes, dtype::BFLOAT16), 0);
    checkpoint.config["text_config"]["vocab_size"] = json!(FIRST_MUSIC + MUSIC_CODES);
    StageLm::load(checkpoint.write().path(), depth, &token_ids()).expect("load")
}

/// What each stage may emit, in the order of its scores.
fn vocabulary(stage: SongStage) -> Vec<i32> {
    match stage {
        SongStage::Plan => (0..FIRST_MUSIC).collect(),
        SongStage::Score => (0..50).collect(),
        SongStage::Music => [50, 52]
            .into_iter()
            .chain(FIRST_MUSIC..FIRST_MUSIC + MUSIC_CODES)
            .collect(),
    }
}

/// After a prefill and after a fed token, every stage scores its own tokens
/// with the logits of the whole model.
#[test]
fn a_stage_scores_its_tokens_like_the_full_head() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm();
    let full = |lm: &StageLm, tokens: &[i32]| {
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let mut state = lm.model.make_layer_state().expect("state");
        let request = LayerStateForward::tokens(&input).with_last_pos(Some(tokens.len() - 1));
        let logits = lm
            .model
            .forward_layer_state(&request, &mut [state.as_mut_slice()])
            .expect("logits");
        values(&logits)
    };
    let check = |lm: &StageLm, tokens: &[i32], bound: f32| {
        let logits = full(lm, tokens);
        for stage in STAGES {
            let ids = vocabulary(stage);
            let named: Vec<i32> = (0..ids.len())
                .map(|at| lm.token(stage, at).expect("token"))
                .collect();
            assert_eq!(named, ids, "{stage:?}");
            assert_eq!(lm.token(stage, ids.len()), None, "{stage:?} scores more");
            let worst = values(&lm.scores(stage).expect("scores"))
                .iter()
                .zip(&ids)
                .fold(0.0f32, |worst, (ours, &id)| {
                    worst.max((ours - logits[id as usize]).abs())
                });
            assert!(worst <= bound, "{stage:?}: {worst:e}");
        }
    };
    let prompt = [5, 9, 2, 40, 7];
    lm.start(&prompt, || Ok::<_, String>(())).expect("prefill");
    check(&lm, &prompt, 0.0);
    lm.feed(FIRST_MUSIC + 77).expect("feed");
    // One prefill and a cached step round bf16 differently.
    check(&lm, &[5, 9, 2, 40, 7, FIRST_MUSIC + 77], 0.1);
    // A new sequence keeps nothing of the last one.
    lm.start(&prompt, || Ok::<_, String>(())).expect("prefill");
    check(&lm, &prompt, 0.0);
}

#[test]
fn a_stage_draws_only_its_own_tokens() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm();
    lm.start(&[5, 9, 2], || Ok::<_, String>(()))
        .expect("prefill");
    for stage in STAGES {
        let allowed = vocabulary(stage);
        for position in 0..24 {
            let draw = Draw { seed: 3, position };
            let token = lm.sample(stage, &sampling(stage), &[], draw).expect("draw");
            assert!(allowed.contains(&token), "{stage:?}: {token}");
        }
    }
}

/// The penalty window holds the newest tokens as positions in the scores. A
/// token the stage cannot emit keeps its place.
#[test]
fn the_window_is_translated_to_score_positions() {
    let _guard = mlx_test_guard();
    let lm = stage_lm();
    let rule = StageSampling {
        window: 3,
        ..sampling(SongStage::Music)
    };
    let history = [FIRST_MUSIC, FIRST_MUSIC + 5, 3, 52];
    let positions = lm.positions(SongStage::Music, &rule, &history);
    assert_eq!(positions, [7, -1, 1]);
}

/// A tokenizer can have more tokens than the table has rows, and a request's
/// text can name them.
#[test]
fn a_token_without_a_row_is_refused() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm();
    for token in [FIRST_MUSIC + MUSIC_CODES, -1] {
        let error = lm
            .start(&[5, token], || Ok::<_, String>(()))
            .expect_err("no such row");
        assert!(error.contains("outside the model's table"), "{error}");
    }
}

/// A caller can cancel between the pieces of a long prefill, and the sequence
/// can be given back at any time.
#[test]
fn a_long_prefill_asks_before_every_piece() {
    let _guard = mlx_test_guard();
    let mut lm = stage_lm();
    let chunk = mlxcel_core::prefill_plan::prefill_chunk_len();
    let prompt = vec![5; 2 * chunk + 1];
    let mut asked = 0;
    let error = lm.start(&prompt, || {
        asked += 1;
        if asked == 3 {
            return Err("cancelled".to_string());
        }
        Ok(())
    });
    assert_eq!(error, Err("cancelled".to_string()));
    assert_eq!(asked, 3);
    lm.release();
    assert!(lm.state.is_empty() && lm.hidden.is_none());
    lm.start(&[5, 9], || Ok::<_, String>(())).expect("prefill");
}
