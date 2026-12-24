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

//! A client that leaves during an MTP prefill (issue #4377), on each family's
//! tiny model: a target that prefills in pieces stops before the next one,
//! and one that prefills in a single forward does not start it.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::prefill_plan::PrefillChunk;
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::speculative::mtp::target::MtpTarget;

use super::PrefillCapture;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::prefill_test_support::{
    assert_prefill_stops_between_pieces, cancel_during_prefill_forward, take_prefill_forwards,
};

fn seq() -> SequenceId {
    SequenceId::from_raw(4377)
}

/// Whether `adapter`'s prefill ran to its end.
fn finishes(adapter: &impl MtpTarget, prompt: &[i32], cancel: &AtomicBool) -> bool {
    adapter
        .prefill_and_seed(
            prompt,
            &SamplingConfig::greedy(),
            &[],
            &LogprobsConfig::default(),
            cancel,
        )
        .is_some()
}

/// `run` prefills `prompt` in 4-token pieces over a fresh state. Without a
/// capture every piece reaches the target in one call; with one, a client
/// that leaves before the captured position leaves no copy behind.
fn assert_a_chunked_target_stops<M: LanguageModel>(
    model: &M,
    run: impl for<'a> Fn(
        &'a mut [LayerState],
        PrefillChunk,
        Option<PrefillCapture<'a>>,
        &[i32],
        &AtomicBool,
    ) -> bool,
) {
    let prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
    let prefill = |capture: Option<PrefillCapture<'_>>, cancel: &AtomicBool| {
        let mut state = model.make_layer_state().expect("scheduler-owned state");
        run(&mut state, PrefillChunk::fixed(4), capture, &prompt, cancel)
    };
    assert_prefill_stops_between_pieces(&[4, 4, 3], |cancel| prefill(None, cancel));

    let taken = Cell::new(0);
    let sink = |_: usize, _: &[LayerState]| taken.set(taken.get() + 1);
    let points = [8, prompt.len()];
    for (during, copies) in [(1, 0), (2, 1), (3, 2)] {
        taken.set(0);
        let cancel = Arc::new(AtomicBool::new(false));
        take_prefill_forwards();
        cancel_during_prefill_forward(during, cancel.clone());
        let whole = prefill(Some(PrefillCapture::new(&points, &sink)), &cancel);
        assert_eq!(whole, during == 3, "cancelled during piece {during}");
        assert_eq!(take_prefill_forwards(), [4, 4, 3][..during]);
        assert_eq!(taken.get(), copies, "cancelled during piece {during}");
    }
}

#[test]
fn a_mellum_prefill_stops_between_pieces() {
    use crate::models::mellum_mtp_target::MellumMtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = crate::models::mellum_tests::tiny_random_wrapper();
    assert_a_chunked_target_stops(&model, |state, chunk, capture, prompt, cancel| {
        let adapter = MellumMtpTargetAdapter::for_sequence(&model, Some(state))
            .with_prefill_chunk_size(chunk)
            .with_prefill_capture(capture);
        finishes(&adapter, prompt, cancel)
    });
}

#[test]
fn a_nemotron_h_prefill_stops_between_pieces() {
    use crate::models::nemotron_h_mtp_target::NemotronHMtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = crate::models::nemotron_h::tests::hybrid_mtp_model();
    assert_a_chunked_target_stops(&model, |state, chunk, capture, prompt, cancel| {
        let adapter = NemotronHMtpTargetAdapter::for_sequence(&model, seq(), Some(state))
            .with_prefill_chunk_size(chunk)
            .with_prefill_capture(capture);
        finishes(&adapter, prompt, cancel)
    });
}

#[test]
fn a_qwen35_prefill_stops_between_pieces() {
    use crate::models::qwen3_5_mtp_target::Qwen35MtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = crate::models::qwen3_5_tests::two_layer_model();
    assert_a_chunked_target_stops(&model, |state, chunk, capture, prompt, cancel| {
        let adapter = Qwen35MtpTargetAdapter::for_sequence(&model, seq(), Some(state))
            .with_prefill_chunk_size(chunk)
            .with_prefill_capture(capture);
        finishes(&adapter, prompt, cancel)
    });
}

#[test]
fn a_qwen4_exp_prefill_stops_between_pieces() {
    use crate::models::qwen4_exp::parity_tests;
    use crate::models::qwen4_exp_mtp_target::Qwen4ExpMtpTargetAdapter;
    let _guard = mlx_test_guard();
    let model = parity_tests::tiny_model(&parity_tests::fixture("model"));
    assert_a_chunked_target_stops(&model, |state, chunk, capture, prompt, cancel| {
        let adapter = Qwen4ExpMtpTargetAdapter::for_sequence(&model, seq(), Some(state))
            .with_prefill_chunk_size(chunk)
            .with_prefill_capture(capture);
        let whole = finishes(&adapter, prompt, cancel);
        model.release_sequence_state_by_id(seq());
        whole
    });
}

/// A set flag runs no forward; a clear one runs one over the whole prompt, and
/// a flag set while it runs leaves it whole.
fn assert_a_one_forward_target_checks_once(mut run: impl FnMut(&[i32], &AtomicBool) -> bool) {
    let prompt = [1, 2, 3, 4, 5];
    take_prefill_forwards();
    assert!(!run(&prompt, &AtomicBool::new(true)));
    assert!(take_prefill_forwards().is_empty(), "cancelled before");
    let cancel = Arc::new(AtomicBool::new(false));
    cancel_during_prefill_forward(1, cancel.clone());
    assert!(run(&prompt, &cancel), "cancelled during the forward");
    assert!(cancel.load(Ordering::Relaxed));
    assert_eq!(take_prefill_forwards(), [prompt.len()]);
}

#[test]
fn an_inkling_prefill_does_not_start_for_a_cancelled_request() {
    use crate::models::inkling_mtp_target::InklingMtpTargetAdapter;
    let _guard = mlx_test_guard();
    assert_a_one_forward_target_checks_once(|prompt, cancel| {
        let model = crate::models::inkling::tiny_model();
        let _ = model.make_caches();
        finishes(&InklingMtpTargetAdapter::new(&model, None), prompt, cancel)
    });
}

#[test]
fn a_glm4_moe_lite_prefill_does_not_start_for_a_cancelled_request() {
    use crate::models::glm4_moe_lite_mtp_target::{Glm4MoeLiteMtpTargetAdapter, tests::tiny_model};
    let _guard = mlx_test_guard();
    let model = tiny_model();
    assert_a_one_forward_target_checks_once(|prompt, cancel| {
        finishes(
            &Glm4MoeLiteMtpTargetAdapter::new(&model, None),
            prompt,
            cancel,
        )
    });
}
