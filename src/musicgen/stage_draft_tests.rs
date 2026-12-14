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

//! The law of drafted text, without a model: a target and a drafter that are
//! tables of next-token scores.

use mlxcel_core::from_slice_f32;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;

const SIZE: usize = 5;

/// Scores of the next token after each token.
type Table = [[f32; SIZE]; SIZE];

const TARGET: Table = [
    [1.0, 0.2, -0.4, 0.9, 0.0],
    [0.1, 1.3, 0.8, -0.6, 0.3],
    [-0.2, 0.5, 1.1, 0.4, 0.9],
    [0.7, 0.0, 0.6, 1.2, -0.9],
    [0.3, 0.9, -0.1, 0.2, 1.4],
];

/// Close to [`TARGET`], so that some proposals are right and some are not.
const DRAFTER: Table = [
    [0.4, 0.7, -0.1, 1.0, 0.3],
    [0.6, 0.9, 1.2, -0.2, 0.0],
    [0.2, 0.1, 1.3, 0.9, 0.4],
    [0.9, 0.3, 0.2, 1.1, -0.2],
    [0.0, 1.3, 0.1, 0.5, 1.0],
];

const SAMPLING: StageSampling = StageSampling {
    temperature: 0.9,
    top_k: 4,
    top_p: 0.95,
    penalty: 1.3,
    window: 2,
};

fn row(table: &Table, token: i32) -> &[f32; SIZE] {
    &table[token as usize]
}

/// The proposals of `count` steps after the history, by the production draw.
fn propose(round: &RoundSampling<'_>, rule: DraftRule, count: usize) -> Vec<i32> {
    let mut proposed: Vec<i32> = Vec::new();
    for step in 0..count {
        let newest = *proposed
            .last()
            .unwrap_or_else(|| round.history.last().expect("a history"));
        let scores = row(&DRAFTER, newest);
        proposed.push(match rule {
            DraftRule::Greedy => (0..SIZE)
                .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .expect("a token") as i32,
            DraftRule::Coupled => {
                let arrays: Vec<_> = proposed
                    .iter()
                    .map(|&token| mlxcel_core::from_slice_i32(&[token], &[1, 1]))
                    .collect();
                let before: Vec<&MlxArray> = arrays.iter().filter_map(|a| a.as_ref()).collect();
                let scores = from_slice_f32(scores, &[1, SIZE as i32]);
                let probs = round.distribution(&scores, &before);
                ints(&Pick::new(&probs, round.draw_at(step)).index)[0]
            }
        });
    }
    proposed
}

/// `length` tokens after token 0, by drafted rounds of up to three proposals.
fn write(seed: u64, rule: DraftRule, length: usize, counts: &mut DraftCounts) -> Vec<i32> {
    let mut text = vec![0];
    while text.len() <= length {
        let round = RoundSampling {
            sampling: &SAMPLING,
            history: &text,
            draw: Draw {
                seed,
                position: text.len(),
            },
        };
        let proposed = propose(&round, rule, 3);
        let newest = *text.last().expect("a token");
        let scores: Vec<f32> = std::iter::once(&newest)
            .chain(&proposed)
            .flat_map(|&token| *row(&TARGET, token))
            .collect();
        let positions = || mlxcel_core::from_slice_i32(&proposed, &[1, 3]);
        let draft = RestrictedDraft {
            positions: positions(),
            tokens: positions(),
        };
        let taken = round
            .draw_block(&from_slice_f32(&scores, &[1, 4, SIZE as i32]), &draft)
            .settle(&draft)
            .expect("draws");
        *counts += DraftCounts {
            rounds: 1,
            drafted: 3,
            accepted: taken.len() - 1,
        };
        text.extend(taken);
    }
    text.remove(0);
    text.truncate(length);
    text
}

/// The exact probabilities of the token after `text`, in plain arithmetic:
/// penalty, temperature, the four best, then the shortest head of them that
/// holds 0.95.
fn exact(text: &[i32]) -> [f64; SIZE] {
    let window = &text[text.len().saturating_sub(SAMPLING.window)..];
    let newest = *text.last().expect("a token");
    let mut weights = [0.0; SIZE];
    for (token, weight) in weights.iter_mut().enumerate() {
        let score = f64::from(row(&TARGET, newest)[token]);
        let count = window.iter().filter(|&&held| held == token as i32).count();
        let factor = f64::from(SAMPLING.penalty).powi(count as i32);
        let score = if score < 0.0 {
            score * factor
        } else {
            score / factor
        };
        *weight = (score / f64::from(SAMPLING.temperature)).exp();
    }
    let mut order: Vec<usize> = (0..SIZE).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    order.truncate(SAMPLING.top_k);
    let mass: f64 = order.iter().map(|&token| weights[token]).sum();
    let mut kept = 0.0;
    let mut law = [0.0; SIZE];
    for token in order {
        if kept < f64::from(SAMPLING.top_p) * mass {
            law[token] = weights[token];
            kept += weights[token];
        }
    }
    law.map(|weight| weight / kept)
}

/// Over many seeds, the first two tokens follow the target's exact joint
/// distribution, though the drafter's is another. The test below shows that
/// the text is the same for either way to draft.
#[test]
fn drafted_text_follows_the_target_distribution() {
    let _guard = mlx_test_guard();
    const SEEDS: u64 = 2000;
    let mut seen = [[0.0f64; SIZE]; SIZE];
    let mut counts = DraftCounts::default();
    for seed in 0..SEEDS {
        let text = write(seed, DraftRule::Greedy, 2, &mut counts);
        seen[text[0] as usize][text[1] as usize] += 1.0 / SEEDS as f64;
    }
    let first = exact(&[0]);
    let mut distance = 0.0;
    for (a, row) in seen.iter().enumerate() {
        let second = exact(&[0, a as i32]);
        for (b, seen) in row.iter().enumerate() {
            distance += (seen - first[a] * second[b]).abs() / 2.0;
        }
    }
    println!("total variation {distance:.4}, {counts:?}");
    // Sampling noise alone gives about 0.04 over these cells.
    assert!(distance < 0.06, "{distance}");
    assert!(counts.accepted > 0 && counts.accepted < counts.drafted);
}

/// The same seed gives the same text for both rules and for no proposals at
/// all, and the coupled proposals are right more often.
#[test]
fn the_rule_decides_the_rounds_and_not_the_text() {
    let _guard = mlx_test_guard();
    let [mut greedy, mut coupled] = [DraftCounts::default(); 2];
    for seed in 0..40 {
        let mut plain = vec![0];
        while plain.len() <= 12 {
            let draw = Draw {
                seed,
                position: plain.len(),
            };
            let scores = from_slice_f32(row(&TARGET, plain[plain.len() - 1]), &[1, SIZE as i32]);
            plain.push(SAMPLING.draw(&scores, &plain, draw).expect("draw") as i32);
        }
        assert_eq!(write(seed, DraftRule::Greedy, 12, &mut greedy), plain[1..]);
        assert_eq!(
            write(seed, DraftRule::Coupled, 12, &mut coupled),
            plain[1..]
        );
    }
    let rate = |counts: DraftCounts| counts.accepted as f64 / counts.drafted as f64;
    println!("greedy {:.3}, coupled {:.3}", rate(greedy), rate(coupled));
    assert!(rate(coupled) > rate(greedy));
}

/// Scores that give nothing to draw from are an error when the stage reaches
/// them, and only then: a row after a wrong proposal is not looked at.
#[test]
fn scores_without_a_distribution_are_an_error_where_they_count() {
    let _guard = mlx_test_guard();
    let round = RoundSampling {
        sampling: &SAMPLING,
        history: &[0],
        draw: Draw {
            seed: 1,
            position: 1,
        },
    };
    let mut scores = TARGET[0].to_vec();
    scores.extend([f32::NAN; SIZE]);
    let scores = from_slice_f32(&scores, &[1, 2, SIZE as i32]);
    let settle = |proposal: i32| {
        let position = || mlxcel_core::from_slice_i32(&[proposal], &[1, 1]);
        let draft = RestrictedDraft {
            positions: position(),
            tokens: position(),
        };
        round.draw_block(&scores, &draft).settle(&draft)
    };
    let results: Vec<_> = (0..SIZE as i32).map(settle).collect();
    let errors = results.iter().filter(|result| result.is_err()).count();
    assert_eq!(errors, 1, "{results:?}");
    let taken = results.iter().flatten().next().expect("a wrong proposal");
    assert_eq!(taken.len(), 1);
    assert!(results[taken[0] as usize].is_err());
}
