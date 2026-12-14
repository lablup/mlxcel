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

/// More tokens than the largest `top_k` below keeps.
const SIZE: usize = 120;

/// A setting, and what is added to every score. The penalty divides a score,
/// so it weighs more the higher the scores are.
type Setting = (&'static str, f32, StageSampling);

/// The sampling of ACE-Music's plan, score and music, and one whose window is
/// shorter than a block.
const SETTINGS: [Setting; 4] = [
    ("no penalty", 0.0, setting(1.0, 30, 0.9, 1.0, 0)),
    ("weak penalty", 60.0, setting(0.7, 30, 0.9, 1.005, 100)),
    ("strong penalty", 12.0, setting(1.0, 100, 0.95, 1.2, 50)),
    ("short window", 4.0, setting(0.9, 40, 0.95, 1.3, 2)),
];

const fn setting(
    temperature: f32,
    top_k: usize,
    top_p: f32,
    penalty: f32,
    window: usize,
) -> StageSampling {
    StageSampling {
        temperature,
        top_k,
        top_p,
        penalty,
        window,
    }
}

/// A fixed number in -1..1 for a pair of tokens.
fn noise(a: usize, b: usize, salt: u64) -> f32 {
    let mut bits = (a * SIZE + b) as u64 ^ (salt << 32);
    for _ in 0..2 {
        bits = (bits ^ (bits >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    ((bits >> 40) as f32 / (1u64 << 23) as f32) - 1.0
}

/// The target's scores after `token`: some tokens are likely everywhere, so
/// texts repeat them.
fn target(offset: f32, token: i32) -> Vec<f32> {
    let common = |next: usize| -1.3 * ((next + 1) as f32).ln();
    (0..SIZE)
        .map(|next| offset + common(next) + noise(token as usize, next, 1))
        .collect()
}

/// Close to [`target`], so that some proposals are right and some are not.
fn drafter(offset: f32, token: i32) -> Vec<f32> {
    let mut scores = target(offset, token);
    for (next, score) in scores.iter_mut().enumerate() {
        *score += 0.6 * noise(token as usize, next, 2);
    }
    scores
}

/// The proposals of `count` steps after the history, by the production draw.
fn propose(round: &RoundSampling<'_>, offset: f32, rule: DraftRule, count: usize) -> Vec<i32> {
    let mut proposed: Vec<i32> = Vec::new();
    for step in 0..count {
        let newest = *proposed
            .last()
            .unwrap_or_else(|| round.history.last().expect("a history"));
        let scores = drafter(offset, newest);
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
                let scores = from_slice_f32(&scores, &[1, SIZE as i32]);
                let probs = round.distribution(&scores, &before);
                ints(&Pick::new(&probs, round.draw_at(step)).index).expect("a position")[0]
            }
        });
    }
    proposed
}

/// `length` tokens after token 0, by drafted rounds of four proposals.
fn write(
    (_, offset, sampling): &Setting,
    seed: u64,
    rule: DraftRule,
    length: usize,
    counts: &mut DraftCounts,
) -> Vec<i32> {
    const COUNT: usize = 4;
    let mut text = vec![0];
    while text.len() <= length {
        let round = RoundSampling {
            sampling,
            history: &text,
            draw: Draw {
                seed,
                position: text.len(),
            },
        };
        let proposed = propose(&round, *offset, rule, COUNT);
        let newest = *text.last().expect("a token");
        let scores: Vec<f32> = std::iter::once(&newest)
            .chain(&proposed)
            .flat_map(|&token| target(*offset, token))
            .collect();
        let positions = || mlxcel_core::from_slice_i32(&proposed, &[1, COUNT as i32]);
        let draft = RestrictedDraft {
            positions: positions(),
            tokens: positions(),
        };
        let shape = [1, COUNT as i32 + 1, SIZE as i32];
        let taken = round
            .draw_block(&from_slice_f32(&scores, &shape), &draft)
            .settle(&draft)
            .expect("draws");
        *counts += DraftCounts {
            rounds: 1,
            drafted: COUNT,
            accepted: taken.len() - 1,
        };
        text.extend(taken);
    }
    text.truncate(length + 1);
    text
}

/// The exact probabilities of the token after `text`, in plain arithmetic:
/// penalty, temperature, the `top_k` best, then the shortest head of them
/// that holds `top_p`.
fn exact((_, offset, sampling): &Setting, text: &[i32]) -> Vec<f64> {
    let window = &text[text.len().saturating_sub(sampling.window)..];
    let newest = *text.last().expect("a token");
    let mut weights: Vec<f64> = target(*offset, newest)
        .into_iter()
        .enumerate()
        .map(|(token, score)| {
            let count = window.iter().filter(|&&held| held == token as i32).count();
            let factor = f64::from(sampling.penalty).powi(count as i32);
            let score = f64::from(score);
            let score = if score < 0.0 {
                score * factor
            } else {
                score / factor
            };
            ((score - f64::from(*offset)) / f64::from(sampling.temperature)).exp()
        })
        .collect();
    let mut order: Vec<usize> = (0..SIZE).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    let mass: f64 = order[..sampling.top_k].iter().map(|&at| weights[at]).sum();
    let mut kept = 0.0;
    for (rank, token) in order.into_iter().enumerate() {
        if rank >= sampling.top_k || kept >= f64::from(sampling.top_p) * mass {
            weights[token] = 0.0;
        }
        kept += weights[token];
    }
    weights.iter().map(|weight| weight / kept).collect()
}

/// Every drafted token is drawn from the target's exact distribution given
/// the text before it, at each setting.
///
/// The statistic, for a number `f` that belongs to a token: the sum over the
/// text of `f(token) - E[f]`, over the root of the sum of its variances, with
/// both moments from [`exact`]. It is a standard normal when the law is right.
/// The two numbers are how often the token is among the last four, which a
/// penalty that misses the tokens of the block shifts, and `-ln p`, which a
/// wrong temperature or truncation shifts.
#[test]
fn drafted_text_follows_the_target_distribution() {
    let _guard = mlx_test_guard();
    const LENGTH: usize = 700;
    const BOUND: f64 = 4.0;
    for setting in &SETTINGS {
        let mut sums = [[0.0f64; 2]; 2];
        let mut counts = DraftCounts::default();
        for (seed, rule) in [
            (1, DraftRule::Coupled),
            (2, DraftRule::Coupled),
            (3, DraftRule::Greedy),
        ] {
            let text = write(setting, seed, rule, LENGTH, &mut counts);
            for at in 1..text.len() {
                let law = exact(setting, &text[..at]);
                let drawn = text[at] as usize;
                assert!(law[drawn] > 0.0, "{}: token {at} is cut off", setting.0);
                let recent = &text[at.saturating_sub(4)..at];
                let repeats = |token: usize| {
                    recent.iter().filter(|&&held| held == token as i32).count() as f64
                };
                let surprise = |token: usize| -law[token].ln();
                let numbers: [&dyn Fn(usize) -> f64; 2] = [&repeats, &surprise];
                for (number, sum) in numbers.into_iter().zip(&mut sums) {
                    let mean_of = |power: i32| -> f64 {
                        (0..SIZE)
                            .filter(|&token| law[token] > 0.0)
                            .map(|token| law[token] * number(token).powi(power))
                            .sum()
                    };
                    let mean = mean_of(1);
                    sum[0] += number(drawn) - mean;
                    sum[1] += mean_of(2) - mean * mean;
                }
            }
        }
        let [repeats, surprise] = sums.map(|[sum, variance]| sum / variance.sqrt());
        println!(
            "{}: repeats {repeats:.2}, surprise {surprise:.2}, {counts:?}",
            setting.0
        );
        assert!(repeats.abs() < BOUND, "{}: repeats {repeats}", setting.0);
        assert!(surprise.abs() < BOUND, "{}: surprise {surprise}", setting.0);
        assert!(counts.accepted > 0 && counts.accepted < counts.drafted);
    }
}

/// The same seed gives the same text for both rules and for no proposals at
/// all, and the coupled proposals are right more often.
#[test]
fn the_rule_decides_the_rounds_and_not_the_text() {
    let _guard = mlx_test_guard();
    const LENGTH: usize = 30;
    for setting in &SETTINGS {
        let (name, offset, sampling) = setting;
        let [mut greedy, mut coupled] = [DraftCounts::default(); 2];
        for seed in 0..5 {
            let mut plain = vec![0];
            while plain.len() <= LENGTH {
                let draw = Draw {
                    seed,
                    position: plain.len(),
                };
                let scores = target(*offset, plain[plain.len() - 1]);
                let scores = from_slice_f32(&scores, &[1, SIZE as i32]);
                plain.push(sampling.draw(&scores, &plain, draw).expect("draw") as i32);
            }
            for (rule, counts) in [
                (DraftRule::Greedy, &mut greedy),
                (DraftRule::Coupled, &mut coupled),
            ] {
                let text = write(setting, seed, rule, LENGTH, counts);
                assert_eq!(text, plain, "{name} {rule:?} {seed}");
            }
        }
        let rate = |counts: DraftCounts| counts.accepted as f64 / counts.drafted as f64;
        println!(
            "{name}: greedy {:.3}, coupled {:.3}",
            rate(greedy),
            rate(coupled)
        );
        assert!(rate(coupled) > rate(greedy), "{name}");
    }
}

/// Scores that give nothing to draw from are an error when the stage reaches
/// them, and only then: a row after a wrong proposal is not looked at.
#[test]
fn scores_without_a_distribution_are_an_error_where_they_count() {
    let _guard = mlx_test_guard();
    let round = RoundSampling {
        sampling: &SETTINGS[0].2,
        history: &[0],
        draw: Draw {
            seed: 1,
            position: 1,
        },
    };
    let mut scores = target(0.0, 0);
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
