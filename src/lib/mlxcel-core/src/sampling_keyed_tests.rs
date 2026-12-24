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

//! The keyed draw (#4135): its key derivation, its row independence, its
//! distribution (an exact Gumbel-max sample of `softmax(logits / T)`), the
//! independence of its positions, and its agreement between the per-row chain
//! and the fused batch.

use std::collections::HashSet;

use super::*;
use crate::sampling::{FusedSampleParams, batched_fused_sample_tokens, sample_token_optimized_at};

/// Upper-tail standard normal quantile for p = 1e-6, as in the sibling files.
const CRITICAL_Z: f64 = 4.7534;

const LOGITS: [f32; 8] = [0.0, 0.5, 1.0, -1.0, 2.0, 0.3, -0.5, 1.5];
const TEMPERATURE: f32 = 0.8;

fn seeded(seed: u64) -> SamplingConfig {
    SamplingConfig {
        seed: Some(seed),
        ..SamplingConfig::with_temperature(TEMPERATURE)
    }
}

fn u32_values(arr: &MlxArray) -> Vec<u32> {
    ffi::array_to_raw_bytes(arr)
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn keys_array(draws: &[KeyedDraw]) -> UniquePtr<MlxArray> {
    let words: Vec<u32> = draws.iter().flat_map(|d| d.key_words()).collect();
    ffi::from_slice_u32(&words, &[draws.len() as i32, 2])
}

/// `rows` copies of [`LOGITS`] as `[rows, 8]`.
fn tiled_logits(rows: usize) -> UniquePtr<MlxArray> {
    let data: Vec<f32> = (0..rows).flat_map(|_| LOGITS).collect();
    ffi::from_slice_f32(&data, &[rows as i32, LOGITS.len() as i32])
}

fn tempered_softmax() -> Vec<f64> {
    let scaled: Vec<f64> = LOGITS
        .iter()
        .map(|&l| f64::from(l) / f64::from(TEMPERATURE))
        .collect();
    let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = scaled.iter().map(|s| (s - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    exp.iter().map(|e| e / sum).collect()
}

fn chi_square_upper_critical(df: f64) -> f64 {
    let t = 2.0 / (9.0 * df);
    let x = 1.0 - t + CRITICAL_Z * t.sqrt();
    df * x * x * x
}

/// Chi-square goodness of fit of `counts` against `expected` probabilities.
fn chi_square(counts: &[u64], expected: &[f64]) -> f64 {
    let n: u64 = counts.iter().sum();
    counts
        .iter()
        .zip(expected)
        .map(|(&c, &p)| {
            let e = p * n as f64;
            (c as f64 - e).powi(2) / e
        })
        .sum()
}

#[test]
fn every_position_of_a_seed_gets_its_own_key_and_adjacent_seeds_do_not_collide() {
    let mut seen = HashSet::new();
    for seed in 0..64u64 {
        for position in 0..4096u64 {
            let words = KeyedDraw { seed, position }.key_words();
            assert!(
                seen.insert(words),
                "seed {seed} position {position} repeats key {words:?}"
            );
        }
    }
    let draw = KeyedDraw {
        seed: 7,
        position: 11,
    };
    assert_eq!(
        draw.key_words(),
        draw.key_words(),
        "the key is a pure function"
    );
}

#[test]
fn only_a_seeded_unfiltered_stochastic_row_is_keyed() {
    assert!(KeyedDraw::for_row(&seeded(1), 3).is_some());
    assert_eq!(
        KeyedDraw::for_row(&seeded(1), 3),
        Some(KeyedDraw {
            seed: 1,
            position: 3
        })
    );
    let unseeded = SamplingConfig::with_temperature(TEMPERATURE);
    assert!(KeyedDraw::for_row(&unseeded, 3).is_none(), "no seed");
    let greedy = SamplingConfig {
        seed: Some(1),
        ..SamplingConfig::greedy()
    };
    assert!(KeyedDraw::for_row(&greedy, 3).is_none(), "greedy");
    let filtered = [
        SamplingConfig {
            top_k: 40,
            ..seeded(1)
        },
        SamplingConfig {
            top_k: 1,
            ..seeded(1)
        },
        SamplingConfig {
            top_p: 0.9,
            ..seeded(1)
        },
        SamplingConfig {
            min_p: 0.05,
            ..seeded(1)
        },
        SamplingConfig {
            typical_p: 0.9,
            ..seeded(1)
        },
        SamplingConfig {
            top_n_sigma: 1.0,
            ..seeded(1)
        },
        SamplingConfig {
            xtc_probability: 0.5,
            ..seeded(1)
        },
        SamplingConfig {
            mirostat: 2,
            ..seeded(1)
        },
    ];
    for config in &filtered {
        assert!(
            KeyedDraw::for_row(config, 3).is_none(),
            "a filtered or replaced draw stays unkeyed: {config:?}"
        );
    }
    // Deterministic logit edits before the draw do not disqualify it.
    let penalized = SamplingConfig {
        repetition_penalty: 1.3,
        presence_penalty: 0.2,
        ..seeded(1)
    };
    assert!(KeyedDraw::for_row(&penalized, 3).is_some());
}

#[test]
fn a_rows_words_do_not_depend_on_the_other_keys_of_the_call() {
    let draws: Vec<KeyedDraw> = (0..5)
        .map(|i| KeyedDraw {
            seed: 100 + i,
            position: 40 - i,
        })
        .collect();
    let together = u32_values(&ffi::random_bits_row_keys(&keys_array(&draws), 1000));
    for (r, draw) in draws.iter().enumerate() {
        let alone = u32_values(&ffi::random_bits_row_keys(&keys_array(&[*draw]), 1000));
        assert_eq!(&together[r * 1000..(r + 1) * 1000], &alone[..], "row {r}");
    }
    // Different keys draw different words.
    assert_ne!(&together[..1000], &together[1000..2000]);
}

#[test]
fn a_rows_token_does_not_depend_on_its_batch() {
    let vocab = 64usize;
    let rows = 6usize;
    let data: Vec<f32> = (0..rows * vocab)
        .map(|i| ((i * 37 % 101) as f32) / 40.0)
        .collect();
    let logits = ffi::from_slice_f32(&data, &[rows as i32, vocab as i32]);
    for trial in 0..32u64 {
        let draws: Vec<KeyedDraw> = (0..rows as u64)
            .map(|r| KeyedDraw {
                seed: trial * 31 + r,
                position: 7 + trial,
            })
            .collect();
        let batch = u32_values(&keyed_gumbel_tokens(&logits, 0.9, &keys_array(&draws)));
        for (r, draw) in draws.iter().enumerate() {
            let row = crate::utils::slice_axis(&logits, 0, r as i32, r as i32 + 1);
            let alone = u32_values(&keyed_gumbel_tokens(&row, 0.9, &keys_array(&[*draw])));
            assert_eq!(alone, vec![batch[r]], "trial {trial} row {r}");
        }
    }
}

#[test]
fn the_keyed_draw_samples_the_tempered_softmax_across_seeds() {
    let n = 200_000usize;
    let draws: Vec<KeyedDraw> = (0..n as u64)
        .map(|seed| KeyedDraw { seed, position: 17 })
        .collect();
    let tokens = u32_values(&keyed_gumbel_tokens(
        &tiled_logits(n),
        TEMPERATURE,
        &keys_array(&draws),
    ));
    let mut counts = vec![0u64; LOGITS.len()];
    for t in tokens {
        counts[t as usize] += 1;
    }
    let stat = chi_square(&counts, &tempered_softmax());
    let critical = chi_square_upper_critical((LOGITS.len() - 1) as f64);
    assert!(
        stat < critical,
        "chi-square {stat:.2} >= {critical:.2}, counts {counts:?}"
    );
}

#[test]
fn the_keyed_draw_samples_the_tempered_softmax_across_positions_of_one_seed() {
    let n = 200_000usize;
    let draws: Vec<KeyedDraw> = (0..n as u64)
        .map(|position| KeyedDraw { seed: 42, position })
        .collect();
    let tokens = u32_values(&keyed_gumbel_tokens(
        &tiled_logits(n),
        TEMPERATURE,
        &keys_array(&draws),
    ));
    let mut counts = vec![0u64; LOGITS.len()];
    for t in tokens {
        counts[t as usize] += 1;
    }
    let stat = chi_square(&counts, &tempered_softmax());
    let critical = chi_square_upper_critical((LOGITS.len() - 1) as f64);
    assert!(
        stat < critical,
        "chi-square {stat:.2} >= {critical:.2}, counts {counts:?}"
    );
}

#[test]
fn adjacent_positions_of_one_seed_draw_independently() {
    // The joint histogram of (token at p, token at p + 1) over many seeds
    // must match the product of the marginals: shared or shifted noise across
    // positions would correlate them.
    let seeds = 150_000usize;
    let draws: Vec<KeyedDraw> = (0..seeds as u64)
        .flat_map(|seed| {
            [
                KeyedDraw { seed, position: 9 },
                KeyedDraw { seed, position: 10 },
            ]
        })
        .collect();
    let tokens = u32_values(&keyed_gumbel_tokens(
        &tiled_logits(2 * seeds),
        TEMPERATURE,
        &keys_array(&draws),
    ));
    let v = LOGITS.len();
    let mut joint = vec![0u64; v * v];
    for pair in tokens.chunks_exact(2) {
        joint[pair[0] as usize * v + pair[1] as usize] += 1;
    }
    let p = tempered_softmax();
    let expected: Vec<f64> = (0..v * v).map(|i| p[i / v] * p[i % v]).collect();
    let stat = chi_square(&joint, &expected);
    let critical = chi_square_upper_critical((v * v - 1) as f64);
    assert!(stat < critical, "chi-square {stat:.2} >= {critical:.2}");
}

#[test]
fn the_per_row_chain_and_a_mixed_fused_batch_draw_the_same_keyed_token() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    let vocab = 32usize;
    let data: Vec<f32> = (0..3 * vocab)
        .map(|i| ((i * 13 % 29) as f32) / 9.0)
        .collect();
    let logits = ffi::from_slice_f32(&data, &[3, 1, vocab as i32]);
    let config = seeded(5);
    let params = FusedSampleParams::from_config(&config);
    for position in 0..24usize {
        // Row 0 seeded, row 1 another seed, row 2 unseeded.
        let keyed = [
            KeyedDraw::for_row(&config, position),
            KeyedDraw::for_row(&seeded(6), position + 3),
            None,
        ];
        let batch = u32_values(&batched_fused_sample_tokens(&logits, &params, &[], &keyed));
        let row0 = ffi::slice(&logits, &[0, 0, 0], &[1, 1, vocab as i32]);
        let (alone, _) = sample_token_optimized_at(&row0, &config, &[], position);
        assert_eq!(u32_values(&alone), vec![batch[0]], "position {position}");
        let row1 = ffi::slice(&logits, &[1, 0, 0], &[2, 1, vocab as i32]);
        let (alone, _) = sample_token_optimized_at(&row1, &seeded(6), &[], position + 3);
        assert_eq!(u32_values(&alone), vec![batch[1]], "position {position}");
    }
}

#[test]
fn unkeyed_rows_keep_the_global_key_sequence_draw() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    let vocab = 32usize;
    let data: Vec<f32> = (0..3 * vocab)
        .map(|i| ((i * 7 % 23) as f32) / 8.0)
        .collect();
    let logits = ffi::from_slice_f32(&data, &[3, vocab as i32]);
    let params = FusedSampleParams::from_config(&SamplingConfig::with_temperature(TEMPERATURE));
    for seed in 0..16u64 {
        ffi::random_seed(seed);
        let reference = u32_values(&ffi::fused_sample(&logits, TEMPERATURE, 0, 1.0, 0.0));
        // No keyed row: the dispatch is the fused draw exactly.
        ffi::random_seed(seed);
        let plain = u32_values(&batched_fused_sample_tokens(&logits, &params, &[], &[]));
        assert_eq!(plain, reference, "seed {seed}");
        // A keyed row in the middle leaves the other rows' draw untouched.
        ffi::random_seed(seed);
        let keyed = [
            None,
            Some(KeyedDraw {
                seed: 99,
                position: 4,
            }),
            None,
        ];
        let mixed = u32_values(&batched_fused_sample_tokens(&logits, &params, &[], &keyed));
        assert_eq!(
            (mixed[0], mixed[2]),
            (reference[0], reference[2]),
            "seed {seed}"
        );
    }
}

#[test]
fn a_keyed_verify_block_draws_each_position_as_plain_decode_does() {
    // [2 rows, 3 positions, 8] verify logits with distinct rows (#4154).
    let (rows, width, vocab) = (2usize, 3usize, LOGITS.len());
    let data: Vec<f32> = (0..rows * width)
        .flat_map(|i| LOGITS.iter().map(move |&l| l * (1.0 + i as f32 * 0.3)))
        .collect();
    let logits = ffi::from_slice_f32(&data, &[rows as i32, width as i32, vocab as i32]);
    let bases = [5usize, 11];
    for seed in 0..16u64 {
        let sampler = seeded(seed);
        let block = keyed_block_tokens(&logits, &sampler, &bases).expect("a keyed sampler");
        assert_eq!(block.len(), rows);
        for (r, row_tokens) in block.iter().enumerate() {
            assert_eq!(row_tokens.len(), width);
            for (k, &token) in row_tokens.iter().enumerate() {
                let at = (r * width + k) as i32;
                let one = ffi::reshape(
                    &crate::utils::slice_axis(
                        &ffi::reshape(&logits, &[(rows * width) as i32, vocab as i32]),
                        0,
                        at,
                        at + 1,
                    ),
                    &[1, 1, vocab as i32],
                );
                let (plain, _) = sample_token_optimized_at(&one, &sampler, &[], bases[r] + k);
                ffi::eval(&plain);
                assert_eq!(
                    token,
                    ffi::item_i32(&plain),
                    "seed {seed} row {r} position {k}"
                );
            }
        }
    }
    // Outside the keyed scope the caller keeps its argmax.
    let unseeded = SamplingConfig::with_temperature(TEMPERATURE);
    assert!(keyed_block_tokens(&logits, &unseeded, &bases).is_none());
    let filtered = SamplingConfig {
        top_k: 3,
        ..seeded(1)
    };
    assert!(keyed_block_tokens(&logits, &filtered, &bases).is_none());
    assert!(keyed_block_tokens(&logits, &SamplingConfig::greedy(), &bases).is_none());
}

/// `draws_from_key_sequence` says exactly whether one draw moves MLX's global
/// key sequence, for every option that adds or removes a random number
/// (issue #4356).
#[test]
fn draws_from_key_sequence_matches_what_a_draw_consumes() {
    let _guard = crate::sampling_dispatch::dispatch_test_guard();
    let logits = ffi::from_slice_f32(&LOGITS, &[1, 1, LOGITS.len() as i32]);
    let next_word = || {
        // SAFETY: a null key means the global key sequence.
        let word = unsafe { ffi::random_uniform(0.0, 1.0, &[1], dtype::FLOAT32, std::ptr::null()) };
        ffi::eval(&word);
        ffi::item_f32(&word)
    };
    ffi::random_seed(4356);
    let untouched = next_word();

    let with = |temperature: f32, edit: &dyn Fn(&mut SamplingConfig)| {
        let mut config = SamplingConfig {
            temperature,
            ..seeded(7)
        };
        edit(&mut config);
        config
    };
    // (name, config, whether it draws from the sequence)
    let cases = [
        ("keyed", with(0.8, &|_| {}), false),
        ("unseeded", with(0.8, &|c| c.seed = None), true),
        ("top_k", with(0.8, &|c| c.top_k = 3), true),
        ("top_p", with(0.8, &|c| c.top_p = 0.8), true),
        ("min_p", with(0.8, &|c| c.min_p = 0.05), true),
        ("typical_p", with(0.8, &|c| c.typical_p = 0.9), true),
        ("top_n_sigma", with(0.8, &|c| c.top_n_sigma = 1.0), true),
        ("min_keep", with(0.8, &|c| c.min_keep = 2), true),
        ("dynatemp", with(0.8, &|c| c.dynatemp_range = 0.5), true),
        ("adaptive_p", with(0.8, &|c| c.adaptive_target = 0.5), true),
        ("xtc", with(0.8, &|c| c.xtc_probability = 0.5), true),
        ("mirostat", with(0.8, &|c| c.mirostat = 2), true),
        ("greedy", with(0.0, &|_| {}), false),
        ("greedy, min_keep", with(0.0, &|c| c.min_keep = 2), false),
        (
            "greedy, adaptive_p",
            with(0.0, &|c| c.adaptive_target = 0.5),
            false,
        ),
        (
            "greedy, dynatemp",
            with(0.0, &|c| c.dynatemp_range = 0.5),
            true,
        ),
        ("greedy, xtc", with(0.0, &|c| c.xtc_probability = 0.5), true),
        ("greedy, mirostat", with(0.0, &|c| c.mirostat = 2), false),
        ("top_k 1", with(0.8, &|c| c.top_k = 1), false),
        (
            "top_k 1, min_keep and dynatemp",
            with(0.8, &|c| {
                c.top_k = 1;
                c.min_keep = 2;
                c.dynatemp_range = 0.5;
            }),
            false,
        ),
        (
            "top_k 1, xtc",
            with(0.8, &|c| {
                c.top_k = 1;
                c.xtc_probability = 0.5;
            }),
            true,
        ),
        (
            "top_k 1, mirostat",
            with(0.8, &|c| {
                c.top_k = 1;
                c.mirostat = 2;
            }),
            true,
        ),
    ];
    for (name, config, draws) in cases {
        ffi::random_seed(4356);
        let (token, _) = sample_token_optimized_at(&logits, &config, &[], 5);
        ffi::eval(&token);
        assert_eq!(next_word() != untouched, draws, "{name}: the draw");
        assert_eq!(
            draws_from_key_sequence(&config),
            draws,
            "{name}: the predicate"
        );
    }
}
