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

//! The released ACE-Music checkpoint against ACE-Music's own `flash_loop.py`.
//!
//! Both tests are ignored: they read the checkpoint directory from
//! `MLXCEL_ACE_MUSIC_LM_DIR` and a reference file from
//! `MLXCEL_ACE_MUSIC_LM_REFERENCE`, which
//! `generate_ace_music_loop_fixture.py --checkpoint <dir> --output <file>` writes.

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::{WeightMap, load_safetensors};
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::load;
use super::parity_tests::{forward, int_values, step, token_ids};
use super::test_support::{max_error, values};
use crate::models::embedding_test_support::mlx_test_guard;

/// Limits of the short comparison: the mean absolute logit error, the share of
/// positions with the same best token, and how far apart the reference may
/// score the two tokens where they differ (one bf16 step at |x| < 32).
///
/// An M3 Ultra measures 0, every position and 0. The margin is for other GPU
/// generations; a bf16 decay gate and state give 0.025 and 0.95.
const REAL_MEAN_ERROR: f64 = 0.005;
const REAL_ARGMAX_SHARE: f64 = 0.98;
const REAL_ARGMAX_GAP: f32 = 0.125;

/// The checkpoint directory and the reference tensors the ignored tests name.
fn real_checkpoint() -> (std::path::PathBuf, WeightMap) {
    let path = |name: &str| std::path::PathBuf::from(std::env::var(name).expect(name));
    let expected = load_safetensors(path("MLXCEL_ACE_MUSIC_LM_REFERENCE")).expect("reference");
    (path("MLXCEL_ACE_MUSIC_LM_DIR"), expected)
}

/// The released 8-bit checkpoint, teacher-forced over a prompt, a plan and
/// music tokens.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR / _REFERENCE"]
fn real_checkpoint_logits_match_the_reference() {
    let _guard = mlx_test_guard();
    let (dir, expected) = real_checkpoint();
    let tokens = token_ids(&expected);
    for depth in [2, 1, 3] {
        let (model, _) = load(&dir, Some(depth)).expect("load");
        let reference = &expected[&format!("logits_{depth}")];
        let shape = mlxcel_core::array_shape(reference);
        let (positions, vocab) = (shape[0] as usize, shape[1] as usize);
        let mut state = model.make_layer_state().expect("state");
        let logits = step(&model, &mut [&mut state], &tokens);
        let logits = &logits[(tokens.len() - positions) * vocab..];
        let reference = values(reference);

        // Where the two disagree, how far below its own best token the
        // reference scores ours.
        let argmax = |row: &[f32]| {
            (0..vocab)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .expect("a vocabulary")
        };
        let gaps: Vec<f32> = logits
            .chunks_exact(vocab)
            .zip(reference.chunks_exact(vocab))
            .map(|(ours, theirs)| (argmax(ours), argmax(theirs), theirs))
            .filter(|(ours, best, _)| ours != best)
            .map(|(ours, best, row)| row[best] - row[ours])
            .collect();
        let agree = positions - gaps.len();
        let gap = gaps.iter().copied().fold(0.0, f32::max);
        let worst = max_error(logits, &reference);
        let total: f64 = logits
            .iter()
            .zip(&reference)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum();
        let mean = total / logits.len() as f64;
        println!(
            "depth {depth}: {positions} positions, max error {worst}, mean error {mean:.6}, \
             argmax agreement {agree}/{positions}, largest gap at a disagreement {gap}"
        );
        assert!(gap <= REAL_ARGMAX_GAP, "depth {depth}: gap {gap}");
        assert!(mean <= REAL_MEAN_ERROR, "depth {depth}: mean error {mean}");
        assert!(
            agree as f64 >= REAL_ARGMAX_SHARE * positions as f64,
            "depth {depth}: argmax agreement {agree}/{positions}"
        );
    }
}

/// Largest mean total variation between the two next-token distributions over
/// any 1,000 positions of the long sequence. An M3 Ultra measures 0; a bf16
/// decay gate and state reach 0.17.
const REAL_LONG_VARIATION: f32 = 0.01;

/// 6,000 music tokens on the released checkpoint at depth 2, fed in pieces of
/// 512 and scored on the music ids. An error in the recurrent state compounds,
/// so it shows here long before it shows in the short comparison above.
#[test]
#[ignore = "needs the ACE-Music checkpoint and MLXCEL_ACE_MUSIC_LM_DIR / _REFERENCE"]
fn real_checkpoint_follows_the_reference_over_a_long_sequence() {
    const FIRST_MUSIC_ID: i32 = 248_077;
    const PIECE: usize = 512;
    const WINDOW: i32 = 1000;
    let _guard = mlx_test_guard();
    let (dir, expected) = real_checkpoint();
    let tokens = int_values(&expected["long_tokens"]);
    let reference = mlxcel_core::astype(&expected["long_logits"], dtype::FLOAT32);
    let music_ids = mlxcel_core::array_shape(&reference)[1];
    let (model, _) = load(&dir, Some(2)).expect("load");
    let mut state = model.make_layer_state().expect("state");
    let mut logits: Option<UniquePtr<MlxArray>> = None;
    for piece in tokens.chunks(PIECE) {
        let out = forward(&model, &mut [&mut state], piece);
        let length = piece.len() as i32;
        let end = FIRST_MUSIC_ID + music_ids;
        let music = mlxcel_core::slice(&out, &[0, 0, FIRST_MUSIC_ID], &[1, length, end]);
        let music = mlxcel_core::squeeze_axis(&mlxcel_core::astype(&music, dtype::FLOAT32), 0);
        mlxcel_core::eval(&music);
        logits = Some(match logits {
            Some(done) => mlxcel_core::concatenate(&done, &music, 0),
            None => music,
        });
    }
    let logits = logits.expect("tokens");
    let total = tokens.len() as i32;
    let mut worst = 0.0f32;
    for start in (0..total).step_by(WINDOW as usize) {
        let stop = [total.min(start + WINDOW), music_ids];
        let ours = mlxcel_core::slice(&logits, &[start, 0], &stop);
        let theirs = mlxcel_core::slice(&reference, &[start, 0], &stop);
        let gap = mlxcel_core::abs(&mlxcel_core::subtract(
            &mlxcel_core::softmax(&ours, -1),
            &mlxcel_core::softmax(&theirs, -1),
        ));
        let variation = 0.5
            * mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::sum_axis(
                &gap, -1, false,
            )));
        let error = mlxcel_core::abs(&mlxcel_core::subtract(&ours, &theirs));
        let same = mlxcel_core::equal(
            &mlxcel_core::argmax(&ours, -1, false),
            &mlxcel_core::argmax(&theirs, -1, false),
        );
        println!(
            "positions {start}..{}: total variation {variation:.6}, mean error {:.6}, argmax \
             agreement {:.4}",
            stop[0],
            mlxcel_core::item_f32(&mlxcel_core::mean_all(&error)),
            mlxcel_core::item_f32(&mlxcel_core::mean_all(&mlxcel_core::astype(
                &same,
                dtype::FLOAT32
            ))),
        );
        worst = worst.max(variation);
    }
    assert!(worst <= REAL_LONG_VARIATION, "{worst}");
}
