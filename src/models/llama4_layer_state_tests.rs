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

//! Llama 4 on scheduler-owned layer state (issue #3326).
//!
//! The fixture is the four-layer model of `snapshot_prompt_cache`: layers 0..3
//! are chunked with an 8-token chunk and layer 3 is dense (`Full`). A snapshot
//! taken through the generic prompt-cache path and restored into a fresh pool
//! sequence must decode bit for bit like a cold run prefilled with the same
//! partition.

use super::super::Llama4Wrapper;
use super::snapshot_prompt_cache::{build_raw_wrapper, build_wrapper, ids};
use crate::models::pooled_model::Pooled;
use mlxcel_core::cache::{LayerState, LayerStateKind, SequenceId, SequenceStateBackend};
use mlxcel_core::generate::{LanguageModel, ModelStateSnapshot};
use mlxcel_core::{MlxArray, UniquePtr};

const SEQ_BASE: u64 = 3_326_000;
const DECODE_STEPS: i32 = 16;

fn bytes(array: &MlxArray) -> Vec<u8> {
    let evaluated = mlxcel_core::contiguous(array, false);
    mlxcel_core::eval(&evaluated);
    mlxcel_core::array_to_raw_bytes(&evaluated)
}

fn forward(model: &Pooled<Llama4Wrapper>, seq: SequenceId, tokens: &[i32]) -> UniquePtr<MlxArray> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
    mlxcel_core::eval(&logits);
    logits
}

/// Prefill `tokens` in pieces of the given lengths on a fresh sequence.
fn prefill_partition(
    model: &Pooled<Llama4Wrapper>,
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

/// The logits of [`DECODE_STEPS`] single-token steps after position `from`.
fn decode_logits(model: &Pooled<Llama4Wrapper>, seq: SequenceId, from: i32) -> Vec<Vec<u8>> {
    ids(from..from + DECODE_STEPS)
        .into_iter()
        .map(|token| bytes(&forward(model, seq, &[token])))
        .collect()
}

fn assert_bit_exact(got: &[Vec<u8>], want: &[Vec<u8>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: step count");
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g == w, "{what}: decode step {step} logits differ");
    }
}

#[test]
fn llama4_is_scheduler_owned() {
    let model = build_wrapper();
    assert_eq!(
        model.sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    assert_eq!(
        model.layer_state_kinds(),
        Some(vec![
            LayerStateKind::Chunked { chunk: 8 },
            LayerStateKind::Chunked { chunk: 8 },
            LayerStateKind::Chunked { chunk: 8 },
            LayerStateKind::Full,
        ])
    );
    let state = model.make_layer_state().expect("layer state");
    assert!(matches!(
        state.as_slice(),
        [
            LayerState::Chunked(_),
            LayerState::Chunked(_),
            LayerState::Chunked(_),
            LayerState::Kv(_)
        ]
    ));
    assert!(model.supports_paged_decode_backend());
    assert!(!model.supports_padded_prefill());
    assert!(model.supports_snapshot_reuse());
    assert_eq!(
        model.layer_state_snapshot_spec().map(|spec| spec.family),
        Some("llama4")
    );
}

#[test]
#[should_panic(expected = "Llama 4 state is scheduler-owned")]
fn a_sequence_id_on_the_kv_slice_entry_is_refused() {
    let bare = build_raw_wrapper();
    let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
    let _ =
        bare.forward_with_sequence_id(&input, Some(SequenceId::from_raw(SEQ_BASE)), &mut [], None);
}

#[test]
#[should_panic(expected = "Llama 4 state is scheduler-owned")]
fn a_sequence_id_on_the_batched_kv_slice_entry_is_refused() {
    let bare = build_raw_wrapper();
    let input = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
    let seq_ids = [
        SequenceId::from_raw(SEQ_BASE),
        SequenceId::from_raw(SEQ_BASE + 1),
    ];
    let _ = bare.forward_batched_with_ids(&input, Some(&seq_ids), &mut [&mut [], &mut []], None);
}

/// Prefill `prompt_len` tokens in `partition`, snapshot, restore into a fresh
/// sequence and compare 16 decode steps with a cold run of the same
/// partition.
fn round_trip(case: u64, prompt_len: i32, partition: &[usize]) -> ModelStateSnapshot {
    let model = build_wrapper();
    let prompt = ids(0..prompt_len);
    let (source, cold, restored) = (
        SequenceId::from_raw(SEQ_BASE + case * 10 + 1),
        SequenceId::from_raw(SEQ_BASE + case * 10 + 2),
        SequenceId::from_raw(SEQ_BASE + case * 10 + 3),
    );
    prefill_partition(&model, source, &prompt, partition);
    let snapshot = model
        .snapshot_sequence_state(source, prompt.len())
        .expect("Llama 4 donates a snapshot");
    assert_eq!(snapshot.family(), "llama4");
    assert_eq!(snapshot.token_len(), prompt.len());

    prefill_partition(&model, cold, &prompt, partition);
    let want = decode_logits(&model, cold, prompt_len);

    model
        .restore_sequence_state(restored, &snapshot)
        .expect("restore");
    let got = decode_logits(&model, restored, prompt_len);
    assert_bit_exact(
        &got,
        &want,
        &format!("prompt {prompt_len}, partition {partition:?}"),
    );
    snapshot
}

#[test]
fn an_untrimmed_chunk_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Six tokens under the 8-token chunk: start_position stays 0.
    let snapshot = round_trip(1, 6, &[4, 2]);
    let model = build_wrapper();
    assert!(model.snapshot_truncatable_to(&snapshot, 4));
    assert!(model.state_checkpoint_from_snapshot(&snapshot).is_none());
}

#[test]
fn a_front_trimmed_chunk_round_trips_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Twenty-four tokens in two pieces: the second piece trims the front of
    // the chunked layers, so start_position > 0.
    let snapshot = round_trip(2, 24, &[10, 14]);
    let model = build_wrapper();
    assert!(!model.snapshot_truncatable_to(&snapshot, 12));
    assert!(model.state_checkpoint_from_snapshot(&snapshot).is_none());
    let err = model
        .restore_sequence_state_truncated(SequenceId::from_raw(SEQ_BASE + 29), &snapshot, 12)
        .expect_err("a front-trimmed chunked snapshot must not truncate");
    assert!(err.contains("cannot be truncated"), "{err}");
}

#[test]
fn truncation_flips_across_the_chunk_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = build_wrapper();

    // At the chunk boundary (8 tokens, start_position == 0): truncatable.
    let seq_at = SequenceId::from_raw(SEQ_BASE + 31);
    prefill_partition(&model, seq_at, &ids(0..8), &[4, 4]);
    let snap_at = model.snapshot_sequence_state(seq_at, 8).expect("snapshot");
    assert!(
        model.snapshot_truncatable_to(&snap_at, 4),
        "at chunk_size (start_position == 0) truncation must be offered"
    );

    // Past the chunk boundary (9 + 1 tokens; the second piece runs
    // maybe_trim_front on 9 > 8, moving start_position to 1): declined.
    let seq_past = SequenceId::from_raw(SEQ_BASE + 32);
    prefill_partition(&model, seq_past, &ids(0..10), &[9, 1]);
    let snap_past = model
        .snapshot_sequence_state(seq_past, 10)
        .expect("snapshot");
    assert!(
        !model.snapshot_truncatable_to(&snap_past, 4),
        "once start_position > 0 truncation must be declined"
    );
}

#[test]
fn a_truncation_inside_the_chunk_matches_the_shorter_prefill_bit_exact() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = build_wrapper();
    let prompt = ids(0..6);
    let (source, cold, restored) = (
        SequenceId::from_raw(SEQ_BASE + 41),
        SequenceId::from_raw(SEQ_BASE + 42),
        SequenceId::from_raw(SEQ_BASE + 43),
    );
    prefill_partition(&model, source, &prompt, &[4, 2]);
    let snapshot = model.snapshot_sequence_state(source, 6).expect("snapshot");
    assert!(model.snapshot_truncatable_to(&snapshot, 4));

    prefill_partition(&model, cold, &prompt[..4], &[4]);
    let want = decode_logits(&model, cold, 4);

    model
        .restore_sequence_state_truncated(restored, &snapshot, 4)
        .expect("truncated restore");
    let got = decode_logits(&model, restored, 4);
    assert_bit_exact(&got, &want, "truncated to 4 of 6");
}

/// The tensors of `snapshot` as `(name, shape, dtype, bytes)`.
fn contents(snapshot: &ModelStateSnapshot) -> Vec<(String, Vec<i32>, i32, Vec<u8>)> {
    snapshot
        .tensor_names()
        .map(|name| {
            let tensor = snapshot.tensor(name).expect("named tensor");
            (
                name.to_string(),
                mlxcel_core::array_shape(tensor),
                mlxcel_core::array_dtype(tensor),
                bytes(tensor),
            )
        })
        .collect()
}

#[test]
fn a_snapshot_has_the_tensors_the_model_owned_path_wrote() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // Byte compatibility with the snapshots stored before Llama 4 became
    // scheduler-owned. The reference is that path itself: the same forward
    // over the legacy `Llama4Cache` enum, serialized by
    // `Llama4Cache::snapshot_into`.
    for (case, partition) in [(0u64, &[6usize][..]), (1, &[10, 14][..])] {
        let model = build_wrapper();
        let len: usize = partition.iter().sum();
        let prompt = ids(0..len as i32);
        let seq = SequenceId::from_raw(SEQ_BASE + 50 + case);
        prefill_partition(&model, seq, &prompt, partition);
        for token in ids(len as i32..len as i32 + 3) {
            let _ = forward(&model, seq, &[token]);
        }
        let got = model
            .snapshot_sequence_state(seq, len + 3)
            .expect("snapshot");

        let mut caches = model.model.make_llama4_caches();
        let mut run = |tokens: &[i32]| {
            let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
            let logits = model.model.forward_igqa(&input, &mut caches, None);
            mlxcel_core::eval(&logits);
        };
        let mut start = 0;
        for &piece in partition {
            run(&prompt[start..start + piece]);
            start += piece;
        }
        for token in ids(len as i32..len as i32 + 3) {
            run(&[token]);
        }
        let mut want = ModelStateSnapshot::new("llama4", len + 3);
        for (idx, cache) in caches.iter().enumerate() {
            cache
                .snapshot_into(&mut want, &format!("layer{idx}"))
                .expect("model-owned snapshot");
        }

        assert_eq!(got.family(), want.family());
        assert_eq!(got.token_len(), want.token_len());
        let (got, want) = (contents(&got), contents(&want));
        let name_list = |c: &[(String, Vec<i32>, i32, Vec<u8>)]| -> Vec<String> {
            c.iter().map(|t| t.0.clone()).collect()
        };
        assert_eq!(
            name_list(&got),
            name_list(&want),
            "partition {partition:?}: names"
        );
        // Pin the expected names explicitly on the first chunked layer and the
        // dense layer.
        let names = name_list(&got);
        for expected in [
            "layer0.chunked.keys",
            "layer0.chunked.values",
            "layer0.chunked.chunk_size",
            "layer0.chunked.offset",
            "layer0.chunked.start_position",
            "layer3.standard.keys",
            "layer3.standard.values",
            "layer3.standard.offset",
            "layer3.standard.mode",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "missing expected tensor {expected} in {names:?}"
            );
        }
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.1, w.1, "partition {partition:?}: shape of {}", g.0);
            assert_eq!(g.2, w.2, "partition {partition:?}: dtype of {}", g.0);
            assert!(g.3 == w.3, "partition {partition:?}: contents of {}", g.0);
        }
    }
}
