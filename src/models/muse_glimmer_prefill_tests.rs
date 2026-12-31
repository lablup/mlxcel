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

//! The burst prefill against classic decode's chunked prefill (issue #4308),
//! on the 4-bit decoder with the 30B attention geometry and a 24-row window,
//! whose forwards are byte-stable.

use super::super::speculative_buffer_size;
use super::super::verify_rows_tests::{VOCAB, WINDOW, gqa16_model_in};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;

fn tokens(len: usize) -> Vec<i32> {
    (0..len).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect()
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn rows_bytes(array: &MlxArray, axis: i32, start: i32, end: i32) -> Vec<u8> {
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::contiguous(
        &mlxcel_core::utils::slice_axis(array, axis, start, end),
        false,
    ))
}

/// `(chunk, splits, prompt length)`: one piece, several, a last piece of one
/// row before and after the window fills, a one-row piece in the middle, a
/// prompt that ends exactly on the window, and pieces longer than it.
const PARTITIONS: [(usize, &[usize], usize); 10] = [
    (0, &[], 40),
    (8, &[], 7),
    (8, &[], 17),
    (8, &[], WINDOW),
    (8, &[], WINDOW + 1),
    (8, &[], 3 * WINDOW + 1),
    (8, &[], 3 * WINDOW + 6),
    (8, &[33], 60),
    (WINDOW + 8, &[], 4 * WINDOW),
    (5, &[1, 30], 31),
];

fn ranges(chunk: usize, splits: &[usize], len: usize) -> Vec<Range<usize>> {
    let caps = PrefillCaps {
        supports_chunked_prefill: true,
        ..PrefillCaps::default()
    };
    PrefillPlan::with_prefix(len, 0, PrefillSplits::from_points(splits), chunk, caps).ranges()
}

/// The physical slot classic decode's next one-row write lands on, and its
/// window in chronological order, read off the ring after that write.
fn classic_ring(cache: &MuseCache) -> (i32, Vec<Vec<u8>>) {
    let MuseCache::Rotating(ring, _) = cache else {
        panic!("a sliding layer");
    };
    let state = ring.snapshot_state();
    let slot = state.idx - 1;
    let window = [&ring.keys, &ring.values]
        .map(|plane| {
            let plane = plane.as_ref().expect("filled");
            let mut bytes = Vec::new();
            for age in (0..state.offset.min(state.max_size)).rev() {
                let at = (slot - age).rem_euclid(state.max_size);
                bytes.extend(rows_bytes(plane, 2, at, at + 1));
            }
            bytes
        })
        .to_vec();
    (slot, window)
}

/// The caches a burst prefill leaves are classic decode's after the same
/// pieces, byte for byte: the last row's logits, the full layer's K/V, the
/// next write slot and the content of the sliding ring, and the logits of the
/// steps and the verify block that follow.
#[test]
fn a_planned_prefill_leaves_classic_decodes_state() {
    let _guard = mlx_test_guard();
    // bfloat16 as the checkpoint is; float32 because bfloat16 rounds most
    // changes of a reduction's order away.
    // Only the bfloat16 products give a multi-row block the bits of its steps.
    planned_prefill_matches_classic(&gqa16_model_in(mlxcel_core::dtype::BFLOAT16), true);
    planned_prefill_matches_classic(&gqa16_model_in(mlxcel_core::dtype::FLOAT32), false);
}

fn planned_prefill_matches_classic(model: &MuseGlimmerTextModel, exact_blocks: bool) {
    for (chunk, splits, len) in PARTITIONS {
        let case = format!("chunk {chunk}, splits {splits:?}, {len} tokens");
        let prompt = tokens(len);
        let ranges = ranges(chunk, splits, len);

        let mut classic = model.make_muse_caches();
        let mut classic_logits = None;
        for range in &ranges {
            let piece = ids(&prompt[range.clone()]);
            let row = Some(range.len() - 1);
            let logits = model.forward_rows_with_caches(&piece, None, &mut classic, None, row);
            mlxcel_core::eval(&logits);
            classic_logits = Some(logits);
        }

        let mut burst = model.make_speculative_caches();
        model.enable_speculative_buffers(&mut burst, speculative_buffer_size(4));
        let out = model
            .prefill_speculative_ranges(
                &ids(&prompt),
                &mut burst,
                &[0, 1],
                &ranges,
                None,
                &AtomicBool::new(false),
            )
            .expect("not cancelled");
        assert_eq!(
            mlxcel_core::array_shape(&out.logits),
            [1, 1, VOCAB as i32],
            "{case}"
        );
        assert_eq!(
            mlxcel_core::array_to_raw_bytes(&out.logits),
            mlxcel_core::array_to_raw_bytes(&classic_logits.expect("a piece")),
            "{case}: last row"
        );

        let MuseCache::Rotating(ring, _) = &burst[0] else {
            panic!("a sliding layer");
        };
        assert_eq!(ring.buffer_size, speculative_buffer_size(4), "{case}");
        let cursor = ring.speculative_ring_cursor();

        // One step on each, then a verify block against three steps.
        let steps: Vec<Vec<u8>> = [1, 5, 2, 7]
            .into_iter()
            .enumerate()
            .map(|(i, token)| {
                let logits =
                    model.forward_with_muse_caches(&ids(&[token]), None, &mut classic, None);
                let bytes = mlxcel_core::array_to_raw_bytes(&logits);
                if i > 0 {
                    return bytes;
                }
                let step = model.forward_speculative(&ids(&[token]), &mut burst, &[], true);
                assert_eq!(
                    mlxcel_core::array_to_raw_bytes(&step.logits),
                    bytes,
                    "{case}: first step"
                );
                let (slot, window) = classic_ring(&classic[0]);
                assert_eq!(cursor, Some(slot), "{case}: ring cursor");
                let MuseCache::Rotating(ring, _) = &burst[0] else {
                    panic!("a sliding layer");
                };
                let end = ring.snapshot_state().idx;
                let start = end - (len as i32 + 1).min(WINDOW as i32);
                for (plane, expected) in [&ring.keys, &ring.values].into_iter().zip(&window) {
                    let mut bytes = Vec::new();
                    for at in start..end {
                        bytes.extend(rows_bytes(plane.as_ref().expect("filled"), 2, at, at + 1));
                    }
                    assert_eq!(&bytes, expected, "{case}: ring content");
                }
                let (MuseCache::Standard(a, _), MuseCache::Standard(b, _)) =
                    (&burst[1], &classic[1])
                else {
                    panic!("a full layer");
                };
                assert_eq!(a.offset, b.offset, "{case}");
                for (a, b) in [(&a.keys, &b.keys), (&a.values, &b.values)] {
                    let live = len as i32 + 1;
                    let [a, b] =
                        [a, b].map(|p| rows_bytes(p.as_ref().expect("filled"), 2, 0, live));
                    assert_eq!(a, b, "{case}: full layer");
                }
                bytes
            })
            .collect();
        if !exact_blocks {
            continue;
        }
        let block = model.forward_speculative(&ids(&[5, 2, 7]), &mut burst, &[], true);
        for (i, step) in steps[1..].iter().enumerate() {
            let i = i as i32;
            assert_eq!(&rows_bytes(&block.logits, 1, i, i + 1), step, "{case}: {i}");
        }
    }
}

/// Bounding the captured rows keeps the newest ones, whichever pieces they
/// came from, and changes no bit of them. That the pieces do not change them
/// beyond rounding is
/// `the_drafter_sees_the_same_context_rows_at_the_same_positions`
/// (`server/batch/dflash_prefill_tests.rs`), on a float32 decoder.
#[test]
fn a_bounded_capture_keeps_the_newest_prompt_rows() {
    let _guard = mlx_test_guard();
    let model = gqa16_model_in(mlxcel_core::dtype::BFLOAT16);
    for (len, chunk) in [(7, 8), (29, 8), (33, 8), (50, 8), (50, 0)] {
        let prompt = tokens(len);
        let capture = |window: Option<usize>| {
            let mut caches = model.make_speculative_caches();
            let ranges = ranges(chunk, &[], len);
            model
                .prefill_speculative_ranges(
                    &ids(&prompt),
                    &mut caches,
                    &[0, 1],
                    &ranges,
                    window,
                    &AtomicBool::new(false),
                )
                .expect("not cancelled")
                .hidden_states
        };
        let all = capture(None);
        for window in [1, 10, len, len + 5] {
            let first = (len - window.min(len)) as i32;
            for (got, all) in capture(Some(window)).iter().zip(&all) {
                let case = format!("{len} tokens, chunk {chunk}, window {window}");
                let rows = mlxcel_core::array_shape(got)[1];
                assert_eq!(mlxcel_core::array_shape(all)[1], len as i32, "{case}");
                assert_eq!(rows, len as i32 - first, "{case}");
                assert!(
                    rows_bytes(got, 1, 0, rows) == rows_bytes(all, 1, first, len as i32),
                    "{case}"
                );
            }
        }
    }
}
