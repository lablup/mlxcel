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

//! Scheduler-owned layer state round-trip tests for the SSM and convolution
//! hybrid families migrated in issue #3328 (ADR 0010).

use mlxcel_core::cache::{SequenceId, SequenceStateBackend};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::pooled_model::Pooled;

const SEQ_BASE: u64 = 3_328_000;
const DECODE_STEPS: usize = 16;

fn bytes(array: &MlxArray) -> Vec<u8> {
    let evaluated = mlxcel_core::contiguous(array, false);
    mlxcel_core::eval(&evaluated);
    mlxcel_core::array_to_raw_bytes(&evaluated)
}

fn forward<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    tokens: &[i32],
) -> UniquePtr<MlxArray> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
    mlxcel_core::eval(&logits);
    logits
}

fn prefill_partition<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    tokens: &[i32],
    partition: &[usize],
) {
    assert_eq!(partition.iter().sum::<usize>(), tokens.len());
    model.prepare_sequence_state(seq);
    let mut start = 0;
    for &piece in partition {
        let _ = forward(model, seq, &tokens[start..start + piece]);
        start += piece;
    }
}

fn decode_logits<M: LanguageModel>(
    model: &Pooled<M>,
    seq: SequenceId,
    decode_tokens: &[i32],
) -> Vec<Vec<u8>> {
    decode_tokens
        .iter()
        .map(|&token| bytes(&forward(model, seq, &[token])))
        .collect()
}

/// Prefill `prompt` in `partition`, snapshot via the generic pool path, restore
/// into a fresh pool sequence, and assert 16 single-token decode steps match a
/// cold run prefilled with the same `partition` bit for bit.
fn assert_bit_exact_round_trip<M: LanguageModel>(
    model: &Pooled<M>,
    case: u64,
    expected_family: &str,
    vocab_bound: i32,
) {
    assert_eq!(
        model.sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned,
        "{expected_family}: must report SchedulerOwned"
    );
    assert!(
        model.layer_state_kinds().is_some(),
        "{expected_family}: must declare layer_state_kinds"
    );
    assert_eq!(
        model.layer_state_snapshot_spec().map(|s| s.family),
        Some(expected_family),
        "{expected_family}: snapshot spec family"
    );

    // Bare model must refuse a sequence id on the legacy KVCache-slice entry.
    let bare: &M = model;
    let probe = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        bare.forward_with_sequence_id(&probe, Some(SequenceId::from_raw(SEQ_BASE)), &mut [], None)
    }));
    assert!(
        refused.is_err(),
        "{expected_family}: bare model must refuse SequenceId on legacy forward"
    );

    let partition = [4usize, 3usize];
    let prompt: Vec<i32> = (0..7).map(|i| (i * 3 + 1) % vocab_bound).collect();
    let decode_tokens: Vec<i32> = (0..DECODE_STEPS as i32)
        .map(|i| (i * 5 + 2) % vocab_bound)
        .collect();
    let (source, cold, restored) = (
        SequenceId::from_raw(SEQ_BASE + case * 10 + 1),
        SequenceId::from_raw(SEQ_BASE + case * 10 + 2),
        SequenceId::from_raw(SEQ_BASE + case * 10 + 3),
    );

    prefill_partition(model, source, &prompt, &partition);
    let snapshot = model
        .snapshot_sequence_state(source, prompt.len())
        .unwrap_or_else(|| panic!("{expected_family}: snapshot_sequence_state returned None"));
    assert_eq!(snapshot.family(), expected_family);
    assert_eq!(snapshot.token_len(), prompt.len());

    prefill_partition(model, cold, &prompt, &partition);
    let want = decode_logits(model, cold, &decode_tokens);

    model
        .restore_sequence_state(restored, &snapshot)
        .unwrap_or_else(|err| panic!("{expected_family}: restore failed: {err}"));
    let got = decode_logits(model, restored, &decode_tokens);

    assert_eq!(got.len(), want.len(), "{expected_family}: step count");
    for (step, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            g == w,
            "{expected_family}: decode step {step} logits differ after snapshot restore"
        );
    }
}

#[test]
fn lfm2_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Pooled::new(crate::models::lfm2_tests::speculative_model());
    assert_bit_exact_round_trip(&model, 1, "lfm2", 8);
}

#[test]
fn plamo2_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = crate::models::plamo2_tests::batching_model();
    assert_bit_exact_round_trip(&model, 2, "plamo2", 8);
}

#[test]
fn falcon_h1_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = crate::models::falcon_h1_tests::batching_model();
    assert_bit_exact_round_trip(&model, 3, "falcon_h1", 8);
}

#[test]
fn granitemoehybrid_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Pooled::new(crate::models::granitemoehybrid_tests::batching_model());
    assert_bit_exact_round_trip(&model, 4, "granitemoehybrid", 8);
}

#[test]
fn jamba_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Pooled::new(crate::models::jamba::tests::tiny_model());
    assert_bit_exact_round_trip(&model, 5, "jamba", 8);
}

#[test]
fn nemotron_h_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Pooled::new(crate::models::nemotron_h::tests::batching_model());
    assert_bit_exact_round_trip(&model, 6, "nemotron_h", 8);
}

#[test]
fn inkling_snapshot_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = Pooled::new(crate::models::inkling::tiny_tests::tiny_model());
    assert_bit_exact_round_trip(&model, 7, "inkling", 8);
}
