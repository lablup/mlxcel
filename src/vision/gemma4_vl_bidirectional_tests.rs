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

//! Bidirectional attention inside an image on `gemma4` checkpoints that
//! declare `use_bidirectional_attention: "vision"` (issue #4273 item 2).
//!
//! Each test runs a one-layer Gemma 4 VLM through its embeddings prefill with
//! hand-made embeddings, changes one row, and checks which rows' logits move.
//! With a single layer a row's output depends only on the keys it attends, so
//! "row `a` moved after changing row `b`" means "row `a` attends row `b`".
//! The layer rule follows transformers `create_masks_for_vision_model`:
//! sliding layers open the image block, bounded by the sliding window for keys
//! behind the query; full-attention layers stay causal.

use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;

use super::gemma4_per_layer_merge_tests::{IMAGE_TOKEN, build_vl_model_on, cpu_guard, values};
use super::gemma4_vl::Gemma4VLModel;

/// Hidden size and vocabulary of the one-layer fixture.
const HIDDEN: usize = 4;
const VOCAB: usize = 8;
/// `sliding_window` of the one-layer fixture.
const WINDOW: usize = 8;
/// Text ids that are neither image, BOI (0) nor EOI (1) placeholders.
const TEXT_A: i32 = 2;
const TEXT_B: i32 = 3;

fn vl_model(layer_type: &str, mode: Option<&str>) -> Gemma4VLModel {
    build_vl_model_on(
        crate::models::gemma4_tests::build_synthetic_wrapper_with_bidirectional(layer_type, mode),
        false,
    )
}

fn embeds(len: usize, bumped_row: Option<usize>) -> Vec<f32> {
    let mut values: Vec<f32> = (0..len * HIDDEN)
        .map(|i| (i as f32 * 0.61 + 0.3).sin() * 0.8)
        .collect();
    if let Some(row) = bumped_row {
        for value in &mut values[row * HIDDEN..(row + 1) * HIDDEN] {
            *value += 1.5;
        }
    }
    values
}

/// Per-row logits of one embeddings prefill.
fn prefill_rows(model: &Gemma4VLModel, ids: &[i32], embeds: &[f32]) -> Vec<Vec<f32>> {
    let len = ids.len() as i32;
    let input_ids = mlxcel_core::from_slice_i32(ids, &[1, len]);
    let embeds = mlxcel_core::from_slice_f32(embeds, &[1, len, HIDDEN as i32]);
    model.reset_runtime_state();
    let mut caches = model.make_caches();
    let logits =
        values(&model.forward_with_embeddings(&input_ids, Some(&embeds), &mut caches, None));
    assert_eq!(logits.len(), ids.len() * VOCAB);
    logits.chunks(VOCAB).map(<[f32]>::to_vec).collect()
}

/// Rows whose logits change when row `bumped` of the embeddings changes.
fn rows_moved_by(model: &Gemma4VLModel, ids: &[i32], bumped: usize) -> Vec<usize> {
    let base = prefill_rows(model, ids, &embeds(ids.len(), None));
    let bumped_rows = prefill_rows(model, ids, &embeds(ids.len(), Some(bumped)));
    base.iter()
        .zip(&bumped_rows)
        .enumerate()
        .filter(|(_, (a, b))| a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 1e-5))
        .map(|(row, _)| row)
        .collect()
}

/// `text text img img img img text`: positions 2..=5 are one image.
fn one_image_prompt() -> Vec<i32> {
    let mut ids = vec![TEXT_A, TEXT_B];
    ids.extend(std::iter::repeat_n(IMAGE_TOKEN, 4));
    ids.push(TEXT_A);
    ids
}

#[test]
fn sliding_layer_opens_the_image_block() {
    let _guard = cpu_guard();
    let model = vl_model("sliding_attention", Some("vision"));
    let ids = one_image_prompt();
    // Changing the last image row (5) reaches every earlier image row and the
    // text row after the image (causal), but not the text rows before it.
    assert_eq!(rows_moved_by(&model, &ids, 5), vec![2, 3, 4, 5, 6]);
    // A text row stays causal: changing it moves only itself and later rows.
    assert_eq!(rows_moved_by(&model, &ids, 1), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(rows_moved_by(&model, &ids, 6), vec![6]);
}

#[test]
fn full_attention_layer_stays_causal_inside_the_image() {
    let _guard = cpu_guard();
    let model = vl_model("full_attention", Some("vision"));
    let ids = one_image_prompt();
    assert_eq!(rows_moved_by(&model, &ids, 5), vec![5, 6]);
}

#[test]
fn causal_checkpoint_keeps_the_image_causal() {
    let _guard = cpu_guard();
    let model = vl_model("sliding_attention", None);
    let ids = one_image_prompt();
    assert_eq!(rows_moved_by(&model, &ids, 5), vec![5, 6]);
}

#[test]
fn adjacent_images_do_not_attend_each_other_ahead() {
    let _guard = cpu_guard();
    let model = vl_model("sliding_attention", Some("vision"));
    // img img EOI BOI img img: two images back to back, split by their markers.
    let ids = vec![IMAGE_TOKEN, IMAGE_TOKEN, 1, 0, IMAGE_TOKEN, IMAGE_TOKEN];
    // The second image's first row opens to its own block only.
    assert_eq!(rows_moved_by(&model, &ids, 5), vec![4, 5]);
    // The first image is reached causally by every later row.
    assert_eq!(rows_moved_by(&model, &ids, 1), vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn image_block_stays_inside_the_sliding_window() {
    let _guard = cpu_guard();
    let model = vl_model("sliding_attention", Some("vision"));
    // One image of WINDOW + 2 rows. Row 0 reaches every later image row (keys
    // ahead are not bounded), but only rows less than WINDOW behind it see it.
    let ids = vec![IMAGE_TOKEN; WINDOW + 2];
    assert_eq!(
        rows_moved_by(&model, &ids, 0),
        (0..WINDOW).collect::<Vec<_>>()
    );
    assert_eq!(
        rows_moved_by(&model, &ids, WINDOW + 1),
        (0..WINDOW + 2).collect::<Vec<_>>()
    );
}

/// The VLM's embeddings-prefill entry points: the CLI forward, the sampled-row
/// forward, and the scheduler's layer-state forward with and without a
/// sampled row.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Forward,
    LastLogits,
    LayerState,
    LayerStateLast,
}

/// Logits of row `row` of one embeddings prefill through `entry`.
fn row_logits(
    model: &Gemma4VLModel,
    entry: Entry,
    ids: &[i32],
    embeds: &[f32],
    row: usize,
) -> Vec<f32> {
    let len = ids.len() as i32;
    let input_ids = mlxcel_core::from_slice_i32(ids, &[1, len]);
    let embeds = mlxcel_core::from_slice_f32(embeds, &[1, len, HIDDEN as i32]);
    model.reset_runtime_state();
    let (logits, every_row) = match entry {
        Entry::Forward => {
            let mut caches = model.make_caches();
            let logits =
                model.forward_with_embeddings(&input_ids, Some(&embeds), &mut caches, None);
            (logits, true)
        }
        Entry::LastLogits => {
            let mut caches = model.make_caches();
            let logits = model.forward_last_logits_with_embeddings_and_sequence_id(
                &input_ids,
                Some(&embeds),
                None,
                &mut caches,
                None,
                row,
            );
            (logits, false)
        }
        Entry::LayerState | Entry::LayerStateLast => {
            let mut state = model
                .make_layer_state()
                .expect("Gemma 4 runs on layer state");
            let last_pos = matches!(entry, Entry::LayerStateLast).then_some(row);
            let request = LayerStateForward::tokens(&input_ids)
                .with_embeddings(Some(&embeds))
                .with_last_pos(last_pos);
            let logits = model
                .forward_layer_state(&request, &mut [&mut state[..]])
                .expect("layer-state embeddings prefill");
            (logits, last_pos.is_none())
        }
    };
    let logits = values(&logits);
    if every_row {
        assert_eq!(logits.len(), ids.len() * VOCAB);
        logits[row * VOCAB..(row + 1) * VOCAB].to_vec()
    } else {
        assert_eq!(logits.len(), VOCAB);
        logits
    }
}

#[test]
fn every_prefill_entry_point_opens_the_image_block() {
    let _guard = cpu_guard();
    let ids = one_image_prompt();
    let base = embeds(ids.len(), None);
    let bumped = embeds(ids.len(), Some(5));
    let bidirectional = vl_model("sliding_attention", Some("vision"));
    let causal = vl_model("sliding_attention", None);
    for entry in [
        Entry::Forward,
        Entry::LastLogits,
        Entry::LayerState,
        Entry::LayerStateLast,
    ] {
        // Row 2, the first image row, reaches the last image row (5) only
        // through the overlay, so its logits move exactly when the entry point
        // passes the block ids down.
        let row_2_moves = |model: &Gemma4VLModel| {
            let before = row_logits(model, entry, &ids, &base, 2);
            let after = row_logits(model, entry, &ids, &bumped, 2);
            before.iter().zip(&after).any(|(x, y)| (x - y).abs() > 1e-5)
        };
        assert!(
            row_2_moves(&bidirectional),
            "{entry:?} dropped the image block ids"
        );
        assert!(
            !row_2_moves(&causal),
            "{entry:?} opened a causal checkpoint's image"
        );
    }
}
