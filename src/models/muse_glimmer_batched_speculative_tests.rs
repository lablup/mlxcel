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

//! Muse Glimmer row-window target tests (issues #4132 and #4260) on the synthetic
//! two-layer decoder of `muse_glimmer_speculative_tests` (one sliding layer
//! with a four-row window, one full layer).

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::muse_glimmer::speculative_tests::{SPEC_VOCAB, spec_model};
use crate::models::speculative_exactness::BlockChainExactness;

const WINDOW: usize = 4;

fn ids(rows: &[&[i32]]) -> UniquePtr<MlxArray> {
    let flat: Vec<i32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
    mlxcel_core::from_slice_i32(&flat, &[rows.len() as i32, rows[0].len() as i32])
}

fn row_logits(logits: &MlxArray, row: i32, pos: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::slice(
        logits,
        &[row, pos, 0],
        &[row + 1, pos + 1, SPEC_VOCAB as i32],
    )
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    let diff = mlxcel_core::subtract(a, b);
    mlxcel_core::item_f32(&mlxcel_core::max_all(&mlxcel_core::abs(&diff)))
}

/// Each prompt prefilled alone on caches armed as its B = 1 burst arms them.
pub(in crate::models::muse_glimmer) fn prefill_rows(
    model: &MuseGlimmerTextModel,
    prompts: &[Vec<i32>],
    block_size: usize,
) -> Vec<Vec<MuseCache>> {
    prompts
        .iter()
        .map(|prompt| {
            let mut caches = model.make_speculative_caches();
            model.enable_speculative_buffers(&mut caches, speculative_buffer_size(block_size));
            let out = model.forward_speculative(&ids(&[prompt]), &mut caches, &[], false);
            mlxcel_core::eval(&out.logits);
            caches
        })
        .collect()
}

pub(in crate::models::muse_glimmer) fn as_rows(
    caches: &mut [Vec<MuseCache>],
) -> Vec<&mut [MuseCache]> {
    caches.iter_mut().map(Vec::as_mut_slice).collect()
}

/// One row's own B = 1 burst: armed caches, `[1, L]` prefill, then the given
/// verify blocks with the given accepts, returning every block's logits.
fn solo_burst(
    model: &MuseGlimmerTextModel,
    prompt: &[i32],
    rounds: &[(&[i32], i32)],
) -> Vec<UniquePtr<MlxArray>> {
    let bs = rounds[0].0.len();
    let mut caches = prefill_rows(model, &[prompt.to_vec()], bs).remove(0);
    rounds
        .iter()
        .map(|(block, accepted)| {
            let out = model.forward_speculative(&ids(&[block]), &mut caches, &[], true);
            model.rollback_speculative_cache(&mut caches, *accepted, block.len() as i32);
            out.logits
        })
        .collect()
}

/// Rows of different prompt lengths, one inside the sliding window and one
/// past it, verify two rounds with different accepts in one forward each, and
/// every row reads what its own B = 1 burst reads.
#[test]
fn ragged_rows_verify_like_their_own_bursts() {
    let _guard = mlx_test_guard();
    let model = spec_model(WINDOW);
    let prompts = vec![vec![1, 2, 3], vec![6, 0, 2, 7, 3, 1, 5], vec![4]];
    let round_one: [&[i32]; 3] = [&[7, 0, 5, 2], &[3, 3, 1, 4], &[2, 6, 6, 1]];
    let round_two: [&[i32]; 3] = [&[3, 6, 1, 0], &[2, 5, 7, 6], &[1, 1, 0, 4]];
    let accepted = [1, 3, 0];

    let mut caches = prefill_rows(&model, &prompts, 4);
    let first = model.forward_speculative_rows(&ids(&round_one), &mut as_rows(&mut caches), &[0]);
    assert_eq!(
        mlxcel_core::array_shape(&first.logits),
        vec![3, 4, SPEC_VOCAB as i32]
    );
    assert_eq!(
        mlxcel_core::array_shape(&first.hidden_states[0])[..2],
        [3, 4]
    );
    for (row, &accepted) in caches.iter_mut().zip(&accepted) {
        model.rollback_speculative_cache(row, accepted, 4);
    }
    let second = model.forward_speculative_rows(&ids(&round_two), &mut as_rows(&mut caches), &[]);

    for (r, prompt) in prompts.iter().enumerate() {
        assert_eq!(
            caches[r][0].offset(),
            prompt.len() as i32 + accepted[r] + 5,
            "row {r}"
        );
        let solo = solo_burst(
            &model,
            prompt,
            &[(round_one[r], accepted[r]), (round_two[r], 3)],
        );
        for (round, (window, single)) in [&first.logits, &second.logits]
            .into_iter()
            .zip(&solo)
            .enumerate()
        {
            for pos in 0..4 {
                let diff = max_abs_diff(
                    &row_logits(window, r as i32, pos),
                    &row_logits(single, 0, pos),
                );
                assert!(
                    diff < 1e-4,
                    "row {r} round {round} position {pos} diverged: {diff}"
                );
            }
        }
    }
}

/// The window's classic step, shared or row by row, is each row's own step,
/// and both advance every row's cache by one.
#[test]
fn a_window_classic_step_is_each_rows_own_step() {
    let _guard = mlx_test_guard();
    let model = spec_model(WINDOW);
    let prompts = vec![vec![1, 2, 3], vec![6, 0, 2, 7, 3, 1, 5]];
    let tokens: [&[i32]; 2] = [&[7], &[2]];
    // `reproducible` with no memoized (2, 1) verdict steps row by row; without
    // the requirement the rows share the forward.
    for reproducible in [true, false] {
        let mut caches = prefill_rows(&model, &prompts, 4);
        let out = model.forward_classic_step_rows(
            &ids(&tokens),
            &mut as_rows(&mut caches),
            &[0, 1],
            reproducible,
        );
        assert_eq!(out.hidden_states.len(), 2);
        assert_eq!(mlxcel_core::array_shape(&out.hidden_states[1])[..2], [2, 1]);
        for (r, prompt) in prompts.iter().enumerate() {
            assert_eq!(caches[r][0].offset(), prompt.len() as i32 + 1);
            let solo = solo_burst(&model, prompt, &[(tokens[r], 0)]);
            let diff = max_abs_diff(
                &row_logits(&out.logits, r as i32, 0),
                &row_logits(&solo[0], 0, 0),
            );
            assert!(diff < 1e-4, "row {r} diverged: {diff}");
        }
    }
}

/// A kept logits row must not pin the slab it was cut from: a plain slice
/// keeps the whole parent buffer alive, `owned_copy` keeps only the row and
/// matches it bit for bit.
#[test]
fn owned_copy_releases_the_parent_slab() {
    let _guard = mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let (rows, vocab) = (64i32, 65_536i32);
    let slab_bytes = (rows * vocab) as u64 * 4;
    let make_last = || {
        let values: Vec<f32> = (0..rows * vocab).map(|i| (i % 977) as f32).collect();
        let parent = mlxcel_core::from_slice_f32(&values, &[1, rows, vocab]);
        let last = mlxcel_core::slice(&parent, &[0, rows - 1, 0], &[1, rows, vocab]);
        mlxcel_core::eval(&last);
        last
    };

    // Process-wide active memory also moves with MLX tests that do not take
    // the guard and run in parallel, so one reading can be off by whatever
    // they allocate or free meanwhile. Each attempt measures the two claims
    // over the shortest windows that contain them (building the slice, and
    // dropping the view while the copy lives); the property is
    // deterministic, so it holds when any attempt reads both claims cleanly,
    // while the bit-for-bit copy check runs on every attempt.
    let mut readings = Vec::new();
    for _ in 0..8 {
        let base = mlxcel_core::memory::active_memory();
        let view = make_last();
        let pinned = mlxcel_core::memory::active_memory().saturating_sub(base);
        let copy = owned_copy(&view);
        mlxcel_core::eval(&copy);
        assert_eq!(mlxcel_core::array_shape(&copy), vec![1, 1, vocab]);
        assert_eq!(
            mlxcel_core::array_dtype(&copy),
            mlxcel_core::array_dtype(&view)
        );
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(&copy),
            mlxcel_core::array_to_raw_bytes(&view)
        );
        let before_drop = mlxcel_core::memory::active_memory();
        drop(view);
        let released = before_drop.saturating_sub(mlxcel_core::memory::active_memory());
        drop(copy);
        if pinned >= slab_bytes && released >= slab_bytes * 3 / 4 {
            return;
        }
        readings.push((pinned, released));
    }
    panic!(
        "a slice must pin its {slab_bytes}-byte parent and dropping it must free the parent while the owned row lives; (pinned, freed) bytes per attempt: {readings:?}"
    );
}

/// The window probe runs on the synthetic model, the shared classic step
/// included, and declines to run below two rows or on an empty block.
#[test]
fn batched_probe_runs_on_the_synthetic_model() {
    let _guard = mlx_test_guard();
    let model = spec_model(WINDOW);
    // The gate's draw plan, the past-window draw included, as the B = 1 probe.
    let lengths = draws::prompt_lengths(8, 2, model.probe_long_context());
    assert_eq!(lengths.last(), Some(&draws::past_window(WINDOW)));
    let verdict = model.probe_batched_block_chain_exactness_at(2, 4, &lengths);
    assert!(
        !matches!(verdict, BlockChainExactness::NotRun(_)),
        "{verdict:?}"
    );
    assert!(matches!(
        model.probe_batched_block_chain_exactness_at(1, 4, &[8]),
        BlockChainExactness::NotRun(_)
    ));
    assert!(matches!(
        model.probe_batched_block_chain_exactness_at(2, 0, &[8]),
        BlockChainExactness::NotRun(_)
    ));
    // The classic step the rows share is a width of its own (issue #4260).
    assert!(!matches!(
        model.probe_batched_block_chain_exactness_at(2, 1, &[8]),
        BlockChainExactness::NotRun(_)
    ));
    // A B-row verdict is cached apart from the B = 1 verdict and other row
    // counts.
    assert_ne!(model.batched_probe_key(2, 4), model.batched_probe_key(4, 4));
    assert_ne!(
        model.batched_probe_key(2, 4).num_hidden_layers,
        model.layers.len() as u32
    );
}

#[test]
fn batched_widths_run_from_the_drafter_depth_down_to_two() {
    assert_eq!(widths_for(16, None), vec![4, 3, 2]);
    assert_eq!(widths_for(3, None), vec![3, 2]);
    assert_eq!(widths_for(2, None), vec![2]);
    assert_eq!(widths_for(16, Some(8)), vec![8]);
    assert_eq!(widths_for(6, Some(8)), vec![6]);
}

#[test]
fn batch_switch_parses_both_directions_and_keeps_the_default_otherwise() {
    assert!(!parse_switch(Some("0".into()), true));
    assert!(!parse_switch(Some(" off ".into()), true));
    assert!(parse_switch(Some("1".into()), false));
    assert!(parse_switch(None, true));
    assert!(!parse_switch(Some("maybe".into()), false));
}

/// Bytes of every position of a `[B, L, vocab]` logits slab, row-major.
fn position_bytes(logits: &MlxArray) -> Vec<Vec<u8>> {
    let shape = mlxcel_core::array_shape(logits);
    (0..shape[0])
        .flat_map(|r| (0..shape[1]).map(move |i| (r, i)))
        .map(|(r, i)| {
            let cell = mlxcel_core::slice(logits, &[r, i, 0], &[r + 1, i + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&cell)
        })
        .collect()
}

/// Real-checkpoint survey (issues #4132 and #4172): on the loaded Glimmer
/// target, print, at each (rows, width), the B = 1 block-versus-chain verdict
/// (short draws and the past-window draw), the batched per-row verdict and
/// whether each row of the B-row block equals its own one-row block; then
/// require every width the window can draft at
/// ([`batched_verify_widths`]) to be exact on all three at 2 and 4 rows.
/// `qmv_wide` is set as serving leaves it
/// (`verify_rows_tests::serving_qmv_wide`).
///
/// `MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit cargo test ... -- --ignored`
#[test]
#[ignore = "needs the Muse Glimmer 30B checkpoint and the GPU lock"]
fn real_checkpoint_survey_of_batched_verify_exactness() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MLXCEL_GLIMMER_CHECKPOINT")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    let (model, _) = MuseGlimmerTextModel::load(&path).expect("load the Glimmer checkpoint");
    let qmv_wide = mlxcel_core::qmv_wide_enabled();
    mlxcel_core::set_qmv_wide(
        crate::models::muse_glimmer::verify_rows_tests::serving_qmv_wide(&model),
    );
    let vocab = model.vocab_size;
    let exact_at = |batch: usize| -> Vec<usize> {
        let mut widths = Vec::new();
        for width in widths_for(MUSE_ASSISTANT_INITIAL_BLOCK_SIZE, None) {
            let single_short = model.probe_block_chain_exactness_at(width, &[8, 8]);
            let long = draws::past_window(model.sliding_cache_window as usize);
            let single = model.probe_block_chain_exactness_at(width, &[long]);
            eprintln!(
                "width {width}: B=1 short draws: {} | B=1 {long}-token draw: {}",
                single_short.reason(),
                single.reason()
            );
            let batched = model.probe_batched_block_chain_exactness_at(batch, width, &[8, 8]);
            let prompts: Vec<Vec<i32>> = (0..batch)
                .map(|r| {
                    (0..64)
                        .map(|i| ((i * 7 + r * 131 + 1) % vocab) as i32)
                        .collect()
                })
                .collect();
            let blocks: Vec<Vec<i32>> = (0..batch)
                .map(|r| {
                    (0..width)
                        .map(|i| ((i * 13 + r * 17 + 3) % vocab) as i32)
                        .collect()
                })
                .collect();
            let mut alone = Vec::new();
            for (prompt, block) in prompts.iter().zip(&blocks) {
                let mut caches = prefill_rows(&model, std::slice::from_ref(prompt), 16);
                let out = model.forward_speculative(&ids(&[block]), &mut caches[0], &[], true);
                alone.extend(position_bytes(&out.logits));
            }
            let mut caches = prefill_rows(&model, &prompts, 16);
            let rows: Vec<&[i32]> = blocks.iter().map(Vec::as_slice).collect();
            let out = model.forward_speculative_rows(&ids(&rows), &mut as_rows(&mut caches), &[]);
            let invariant = compare_block_against_chain(&position_bytes(&out.logits), &alone);
            eprintln!(
                "rows {batch} width {width}: B=1 vs chain: {} | batched vs chain: {} | batched \
                 vs one-row blocks: {}",
                single.reason(),
                batched.reason(),
                invariant.reason()
            );
            if single_short.is_equal()
                && single.is_equal()
                && batched.is_equal()
                && invariant.is_equal()
            {
                widths.push(width);
            }
        }
        widths
    };
    let results: Vec<(usize, Vec<usize>)> = [2usize, 4]
        .into_iter()
        .map(|batch| (batch, exact_at(batch)))
        .collect();
    mlxcel_core::set_qmv_wide(qmv_wide);
    let every = widths_for(MUSE_ASSISTANT_INITIAL_BLOCK_SIZE, None);
    for (batch, widths) in results {
        assert_eq!(
            widths, every,
            "every batched width must be exact at {batch} rows on this host"
        );
    }
}
