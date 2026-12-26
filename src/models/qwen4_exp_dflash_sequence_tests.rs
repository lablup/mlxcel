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

//! The DFlash target over a scheduler sequence's layer state (issue #4421),
//! on the tiny `qwen4_exp` fixture.
//!
//! The reference is the burst-owned target, whose forwards the exactness
//! probe measures: the same prompt, verify block and rollback over
//! [`LayerState`] rows must produce its bytes. The prefill from an adopted
//! prefix is held to the cold prefill cut at the same position, which is the
//! state the prompt cache restores.

use std::sync::atomic::AtomicBool;

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::drafter::dflash::SpeculativeTarget;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::{MlxArray, UniquePtr};

use super::super::Qwen4ExpModel;
use super::super::parity_tests::{fixture, quantized_tiny_model, tiny_model};
use super::{Qwen4ExpDFlashOutput, Qwen4ExpSequenceDFlashTarget};

const TAPS: [usize; 2] = [1, 2];

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn prompt(len: usize) -> Vec<i32> {
    fixture("model")["prompt"]
        .as_array()
        .expect("prompt")
        .iter()
        .take(len)
        .map(|t| t.as_i64().expect("token") as i32)
        .collect()
}

fn bytes(array: &MlxArray) -> Vec<u8> {
    let array = mlxcel_core::contiguous(array, false);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
}

fn wrapped(text_model: Qwen4ExpModel) -> crate::vision::Qwen4ExpVLModel {
    crate::vision::Qwen4ExpVLModel {
        text_model,
        vision_encoder: None,
        text_only_path: None,
        processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
            16, 2, 2, [0.5; 3], [0.5; 3],
        ),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        spatial_merge_size: 2,
    }
}

fn fixtures() -> [(&'static str, crate::vision::Qwen4ExpVLModel); 2] {
    [
        ("dense", wrapped(tiny_model(&fixture("model")))),
        ("packed", wrapped(quantized_tiny_model(&fixture("model")))),
    ]
}

#[allow(clippy::too_many_arguments)]
fn sequence_prefill(
    model: &Qwen4ExpModel,
    seq: SequenceId,
    state: &mut [LayerState],
    tokens: &[i32],
    adopted: usize,
    chunk: usize,
    splits: PrefillSplits,
    window: Option<usize>,
) -> Qwen4ExpDFlashOutput {
    model
        .dflash_prefill_for_sequence(
            &ids(&tokens[adopted..]),
            seq,
            state,
            &TAPS,
            adopted,
            PrefillChunk::from(chunk),
            splits,
            window,
            None,
            &AtomicBool::new(false),
        )
        .expect("not cancelled")
}

fn assert_same(label: &str, got: &Qwen4ExpDFlashOutput, want: &Qwen4ExpDFlashOutput) {
    assert!(
        bytes(&got.logits) == bytes(&want.logits),
        "{label}: logits differ from the burst-owned target's"
    );
    assert_eq!(got.hidden_states.len(), want.hidden_states.len(), "{label}");
    for (tap, (g, w)) in got
        .hidden_states
        .iter()
        .zip(&want.hidden_states)
        .enumerate()
    {
        assert_eq!(
            mlxcel_core::array_shape(g),
            mlxcel_core::array_shape(w),
            "{label}: tap {tap} shape"
        );
        assert!(bytes(g) == bytes(w), "{label}: tap {tap} differs");
    }
}

/// A prefill, a verify block, a rollback and the step after it produce, over
/// the sequence's layer state, the bytes the burst-owned caches produce.
#[test]
fn the_sequence_target_runs_the_forwards_of_the_burst_owned_target() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = prompt(24);
    let head = 14;
    for (index, (label, vlm)) in fixtures().into_iter().enumerate() {
        let model = &vlm.text_model;
        let seq = SequenceId::from_raw(4421 + index as u64);
        let target = Qwen4ExpSequenceDFlashTarget::new(&vlm, seq);
        let mut state = model.make_layer_state().expect("layer state");
        let mut owned = model.make_dflash_caches();

        let pooled = sequence_prefill(
            model,
            seq,
            &mut state,
            &tokens[..head],
            0,
            5,
            PrefillSplits::NONE,
            None,
        );
        let reference = model
            .dflash_prefill(
                &ids(&tokens[..head]),
                &mut owned,
                &TAPS,
                5,
                PrefillSplits::NONE,
                &AtomicBool::new(false),
            )
            .expect("not cancelled");
        assert_same(&format!("{label} prefill"), &pooled, &reference);

        let mut at = head;
        for width in [2usize, 3] {
            let block = ids(&tokens[at..at + width]);
            let pooled = target.verify_forward_with_capture_layers(&block, &mut state, &TAPS);
            let reference = vlm.verify_forward_with_capture_layers(&block, &mut owned, &TAPS);
            assert_same(&format!("{label} verify {width}"), &pooled, &reference);
            // Keep the bonus row only, as a round that accepts no draft does,
            // then decode on from the token classic decode would feed next.
            target.rollback_partial(&mut state, &pooled, 0, width as i32);
            vlm.rollback_partial(&mut owned, &reference, 0, width as i32);
            let step = ids(&tokens[at + 1..at + 2]);
            let pooled = target.classic_step_forward(&step, &mut state, &TAPS, true);
            let reference = vlm.classic_step_forward(&step, &mut owned, &TAPS, true);
            assert_same(
                &format!("{label} step after rollback {width}"),
                &pooled,
                &reference,
            );
            at += 2;
        }
        assert!(target.rolls_back_final_round());
        assert!(target.adapts_over_probed_widths());
    }
}

/// A classic run that ends on a token rolls back the one-row step it had
/// queued past it, keeping no row of it (`accepted == -1`, issue #4421): the
/// state is the one before that step, so the next two steps (the second
/// reads the recurrent state and convolution window the first left) are the
/// ones classic decode runs.
#[test]
fn a_one_row_step_rolls_back_to_the_state_before_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = prompt(20);
    let head = 14;
    for (index, (label, vlm)) in fixtures().into_iter().enumerate() {
        let model = &vlm.text_model;
        let seq = SequenceId::from_raw(4521 + index as u64);
        let target = Qwen4ExpSequenceDFlashTarget::new(&vlm, seq);
        let mut state = model.make_layer_state().expect("layer state");
        let mut owned = model.make_dflash_caches();
        sequence_prefill(
            model,
            seq,
            &mut state,
            &tokens[..head],
            0,
            5,
            PrefillSplits::NONE,
            None,
        );
        model
            .dflash_prefill(
                &ids(&tokens[..head]),
                &mut owned,
                &TAPS,
                5,
                PrefillSplits::NONE,
                &AtomicBool::new(false),
            )
            .expect("not cancelled");

        let queued =
            target.classic_step_forward(&ids(&tokens[head + 3..head + 4]), &mut state, &TAPS, true);
        target.rollback_partial(&mut state, &queued, -1, 1);
        for at in [head, head + 1] {
            let step = ids(&tokens[at..at + 1]);
            let pooled = target.classic_step_forward(&step, &mut state, &TAPS, true);
            let reference = vlm.classic_step_forward(&step, &mut owned, &TAPS, true);
            assert_same(
                &format!("{label} step {at} after a keep-none rollback"),
                &pooled,
                &reference,
            );
        }
    }
}

/// A prefill that starts past an adopted prefix forwards only the suffix and
/// lands on the cold prefill's logits and state: the cold run is cut at the
/// adopted position, as the prompt cache's snapshot boundary cuts it. Its
/// taps are the suffix rows, the newest `window` of them when one is set.
#[test]
fn a_prefill_from_an_adopted_prefix_matches_the_cold_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = prompt(26);
    let (adopted, end) = (11usize, 22usize);
    for (index, (label, vlm)) in fixtures().into_iter().enumerate() {
        let model = &vlm.text_model;
        let cut = PrefillSplits::from(Some(adopted));

        let cold_seq = SequenceId::from_raw(4500 + index as u64);
        let mut cold_state = model.make_layer_state().expect("layer state");
        let cold = sequence_prefill(
            model,
            cold_seq,
            &mut cold_state,
            &tokens[..end],
            0,
            4,
            cut,
            None,
        );

        // The adopted prefix: the same pieces up to the cut, then stop.
        let warm_seq = SequenceId::from_raw(4600 + index as u64);
        let mut warm_state = model.make_layer_state().expect("layer state");
        let _ = sequence_prefill(
            model,
            warm_seq,
            &mut warm_state,
            &tokens[..adopted],
            0,
            4,
            PrefillSplits::NONE,
            None,
        );
        crate::models::prefill_test_support::take_prefill_forwards();
        let warm = sequence_prefill(
            model,
            warm_seq,
            &mut warm_state,
            &tokens[..end],
            adopted,
            4,
            cut,
            None,
        );
        assert_eq!(
            crate::models::prefill_test_support::take_prefill_forwards()
                .iter()
                .sum::<usize>(),
            end - adopted,
            "{label}: only the suffix is forwarded"
        );
        assert!(
            bytes(&warm.logits) == bytes(&cold.logits),
            "{label}: the first-token logits differ from the cold prefill's"
        );
        for (tap, (w, c)) in warm
            .hidden_states
            .iter()
            .zip(&cold.hidden_states)
            .enumerate()
        {
            let shape = mlxcel_core::array_shape(w);
            assert_eq!(shape[1] as usize, end - adopted, "{label}: tap {tap} rows");
            let suffix = mlxcel_core::slice(c, &[0, adopted as i32, 0], &[1, end as i32, shape[2]]);
            assert!(bytes(w) == bytes(&suffix), "{label}: tap {tap} differs");
        }

        // The state after it decodes on as the cold one does.
        let target = Qwen4ExpSequenceDFlashTarget::new(&vlm, warm_seq);
        let cold_target = Qwen4ExpSequenceDFlashTarget::new(&vlm, cold_seq);
        let block = ids(&tokens[end..end + 3]);
        let warm_block = target.verify_forward_with_capture_layers(&block, &mut warm_state, &TAPS);
        let cold_block =
            cold_target.verify_forward_with_capture_layers(&block, &mut cold_state, &TAPS);
        assert_same(
            &format!("{label} verify after the prefix"),
            &warm_block,
            &cold_block,
        );

        // A window keeps the newest rows of the suffix.
        let window_seq = SequenceId::from_raw(4700 + index as u64);
        let mut window_state = model.make_layer_state().expect("layer state");
        let _ = sequence_prefill(
            model,
            window_seq,
            &mut window_state,
            &tokens[..adopted],
            0,
            4,
            PrefillSplits::NONE,
            None,
        );
        let windowed = sequence_prefill(
            model,
            window_seq,
            &mut window_state,
            &tokens[..end],
            adopted,
            4,
            cut,
            Some(3),
        );
        for (tap, (w, c)) in windowed
            .hidden_states
            .iter()
            .zip(&cold.hidden_states)
            .enumerate()
        {
            let shape = mlxcel_core::array_shape(w);
            assert_eq!(shape[1], 3, "{label}: tap {tap} keeps the window");
            let newest = mlxcel_core::slice(c, &[0, end as i32 - 3, 0], &[1, end as i32, shape[2]]);
            assert!(
                bytes(w) == bytes(&newest),
                "{label}: windowed tap {tap} differs"
            );
        }
    }
}

/// The scheduler's prompt-cache capture is taken at its position, on the
/// state the piece ending there left, and a cancel before a piece stops the
/// prefill.
#[test]
fn the_sequence_prefill_takes_the_snapshot_capture_and_honours_a_cancel() {
    use crate::models::mtp_prefill_capture::PrefillCapture;
    use std::cell::RefCell;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let tokens = prompt(18);
    let (label, vlm) = fixtures().into_iter().next().expect("a fixture");
    let model = &vlm.text_model;
    let seq = SequenceId::from_raw(4800);
    let mut state = model.make_layer_state().expect("layer state");
    let taken: RefCell<Vec<(usize, i32)>> = RefCell::new(Vec::new());
    let sink = |end: usize, state: &[LayerState]| {
        let offset = state
            .iter()
            .find_map(|layer| layer.as_kv().map(|kv| kv.offset))
            .unwrap_or(-1);
        taken.borrow_mut().push((end, offset));
    };
    let points = [10usize];
    let capture = PrefillCapture::new(&points, &sink);
    let out = model.dflash_prefill_for_sequence(
        &ids(&tokens),
        seq,
        &mut state,
        &TAPS,
        0,
        PrefillChunk::from(4),
        PrefillSplits::from(Some(10)),
        None,
        Some(&capture),
        &AtomicBool::new(false),
    );
    assert!(out.is_some(), "{label}");
    assert_eq!(
        *taken.borrow(),
        [(10, 10)],
        "{label}: one capture, at the boundary"
    );

    let mut state = model.make_layer_state().expect("layer state");
    let cancelled = model.dflash_prefill_for_sequence(
        &ids(&tokens),
        SequenceId::from_raw(4801),
        &mut state,
        &TAPS,
        0,
        PrefillChunk::from(4),
        PrefillSplits::NONE,
        None,
        None,
        &AtomicBool::new(true),
    );
    assert!(
        cancelled.is_none(),
        "{label}: a cancelled prefill runs no piece"
    );
}

/// While a burst waits for a classic run, the sequence's classic decode
/// steps capture the rows the burst's own classic steps would have captured,
/// and the capture changes nothing of the step: its logits are a plain
/// step's. The capture ends when its rows are taken, and when the sequence
/// is released. Off Metal, as the burst over scheduler-owned state is.
#[test]
fn a_classic_decode_step_captures_the_rows_of_a_parked_burst() {
    use mlxcel_core::cache::LayerStateForward;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // The burst runs over scheduler-owned state off Metal only, and that is
    // where a classic step's rows are a decode step's bytes.
    if mlxcel_core::metal_is_available() {
        return;
    }
    let tokens = prompt(22);
    let head = 15;
    for (index, (label, vlm)) in fixtures().into_iter().enumerate() {
        let model = &vlm.text_model;
        let prefilled = |seq: SequenceId| {
            let mut state = model.make_layer_state().expect("layer state");
            let _ = sequence_prefill(
                model,
                seq,
                &mut state,
                &tokens[..head],
                0,
                5,
                PrefillSplits::NONE,
                None,
            );
            state
        };
        let decode = |seq: SequenceId, state: &mut Vec<LayerState>, token: i32| {
            let input = ids(&[token]);
            let ids = [seq];
            let request = LayerStateForward::tokens(&input).with_seq_ids(Some(&ids));
            model
                .forward_layer_state(&request, &mut [state.as_mut_slice()])
                .expect("a decode step")
        };

        let tapped_seq = SequenceId::from_raw(4900 + index as u64);
        let plain_seq = SequenceId::from_raw(4950 + index as u64);
        let loop_seq = SequenceId::from_raw(5000 + index as u64);
        let (mut tapped, mut plain, mut looped) = (
            prefilled(tapped_seq),
            prefilled(plain_seq),
            prefilled(loop_seq),
        );
        let target = Qwen4ExpSequenceDFlashTarget::new(&vlm, loop_seq);
        assert_eq!(model.decode_tap_rows(tapped_seq), 0);
        model.start_decode_taps(tapped_seq, &TAPS);
        let mut expected = Vec::new();
        for (step, &token) in tokens[head..head + 4].iter().enumerate() {
            let with_taps = decode(tapped_seq, &mut tapped, token);
            let without = decode(plain_seq, &mut plain, token);
            assert!(
                bytes(&with_taps) == bytes(&without),
                "{label} step {step}: the capture changed the step's logits"
            );
            let step_out = target.classic_step_forward(&ids(&[token]), &mut looped, &TAPS, true);
            expected.push(target.concat_hidden_for_drafter(&step_out));
            assert_eq!(model.decode_tap_rows(tapped_seq), step + 1);
            assert_eq!(
                model.decode_tap_rows(plain_seq),
                0,
                "only the parked sequence"
            );
        }
        let rows = model.take_decode_taps(tapped_seq).expect("captured rows");
        let refs: Vec<&MlxArray> = expected.iter().map(|row| &**row).collect();
        let expected = mlxcel_core::concatenate_many(&refs, 1);
        assert_eq!(
            mlxcel_core::array_shape(&rows),
            mlxcel_core::array_shape(&expected),
            "{label}"
        );
        assert!(
            bytes(&rows) == bytes(&expected),
            "{label}: the captured rows differ from the loop's classic steps'"
        );
        // Taken: the next step captures nothing.
        let _ = decode(tapped_seq, &mut tapped, tokens[head + 4]);
        assert_eq!(model.decode_tap_rows(tapped_seq), 0);
        assert!(model.take_decode_taps(tapped_seq).is_none());

        model.start_decode_taps(tapped_seq, &TAPS);
        let _ = decode(tapped_seq, &mut tapped, tokens[head + 5]);
        assert_eq!(model.decode_tap_rows(tapped_seq), 1);
        model.release_sequence_state_by_id(tapped_seq);
        assert_eq!(model.decode_tap_rows(tapped_seq), 0, "{label}: released");
    }
}
