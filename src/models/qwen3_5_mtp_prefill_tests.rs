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

//! The Qwen 3.5 MTP prefill against classic prefill (issue #4377): run in
//! the classic pieces, it must leave the state bytes and return the
//! first-token logits bytes classic serving gets.

use std::sync::atomic::AtomicBool;

use mlxcel_core::cache::{LayerState, LayerStateForward, SequenceId};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::prefill_plan::{PrefillChunk, PrefillSplits};
use mlxcel_core::{MlxArray, UniquePtr};

use super::Qwen35MtpTargetAdapter;
use crate::models::gemma4_mtp_target::mtp_prefill_ranges;
use crate::models::prefill_test_support::take_projected_rows;
use crate::models::qwen3_5::Qwen35Model;
use crate::server::prompt_cache::state_snapshot::LayerStateCapture;

fn seq() -> SequenceId {
    SequenceId::from_raw(4377)
}

fn bytes(array: &MlxArray) -> Vec<u8> {
    mlxcel_core::eval(array);
    mlxcel_core::array_to_raw_bytes(array)
}

/// What a prefill leaves: the first-token logits and every state tensor by
/// name.
struct Left {
    logits: UniquePtr<MlxArray>,
    state: Vec<(String, Vec<u8>)>,
}

fn left(
    model: &Qwen35Model,
    logits: UniquePtr<MlxArray>,
    state: &[LayerState],
    len: usize,
) -> Left {
    mlxcel_core::eval(&logits);
    let snapshot = LayerStateCapture::new(model, seq())
        .expect("snapshot encoding")
        .snapshot(state, len)
        .expect("a snapshot of the prompt end");
    let mut names: Vec<String> = snapshot.tensor_names().map(str::to_string).collect();
    names.sort();
    let state = names
        .into_iter()
        .map(|name| {
            let tensor = snapshot.tensor(&name).expect("named tensor");
            let data = bytes(tensor);
            (name, data)
        })
        .collect();
    Left { logits, state }
}

/// Classic serving's forward of each piece, evaluated piece by piece.
fn classic(
    model: &Qwen35Model,
    prompt: &[i32],
    chunk: PrefillChunk,
    splits: PrefillSplits,
) -> Left {
    let mut state = model.make_layer_state().expect("scheduler-owned state");
    let mut last = None;
    for range in mtp_prefill_ranges(0, prompt.len(), chunk, splits) {
        let piece = &prompt[range];
        let ids = mlxcel_core::from_slice_i32(piece, &[1, piece.len() as i32]);
        let request = LayerStateForward::tokens(&ids).with_last_pos(Some(piece.len() - 1));
        let logits = model
            .forward_layer_state(&request, &mut [&mut state[..]])
            .expect("a classic prefill piece");
        mlxcel_core::eval(&logits);
        last = Some(logits);
    }
    left(
        model,
        last.expect("at least one piece"),
        &state,
        prompt.len(),
    )
}

fn mtp(model: &Qwen35Model, prompt: &[i32], chunk: PrefillChunk, splits: PrefillSplits) -> Left {
    let mut state = model.make_layer_state().expect("scheduler-owned state");
    let (logits, _) = Qwen35MtpTargetAdapter::for_sequence(model, seq(), Some(&mut state))
        .with_prefill_chunk_size(chunk)
        .with_prefill_boundary(splits)
        .prefill(prompt, &AtomicBool::new(false))
        .expect("the prefill is not cancelled");
    left(model, logits, &state, prompt.len())
}

/// The state tensors whose bytes differ, and the largest difference between
/// the two rows of first-token logits, `None` when their bytes are equal.
fn compare(a: &Left, b: &Left) -> (Vec<String>, Option<f32>) {
    assert_eq!(a.state.len(), b.state.len());
    let differing = a
        .state
        .iter()
        .zip(&b.state)
        .filter(|((name, x), (other, y))| {
            assert_eq!(name, other);
            x != y
        })
        .map(|((name, _), _)| name.clone())
        .collect();
    let logits = (bytes(&a.logits) != bytes(&b.logits)).then(|| {
        let row = |l: &Left| {
            bytes(&mlxcel_core::astype(&l.logits, mlxcel_core::dtype::FLOAT32))
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };
        row(a)
            .iter()
            .zip(row(b))
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    });
    (differing, logits)
}

#[test]
fn a_multi_piece_prefill_leaves_what_classic_prefill_leaves() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = crate::models::qwen3_5_tests::two_layer_model();
    let prompt: Vec<i32> = (0..23).map(|i| (i * 5 + 1) % 8).collect();
    let chunk = PrefillChunk::fixed(5);
    for splits in [PrefillSplits::NONE, PrefillSplits::from(Some(12))] {
        let (state, logits) = compare(
            &mtp(&model, &prompt, chunk, splits),
            &classic(&model, &prompt, chunk, splits),
        );
        assert!(state.is_empty(), "{splits:?}: {state:?}");
        assert_eq!(logits, None, "{splits:?}");
    }
}

/// The head projects the rows classic prefill projects: the last of each
/// piece. The width of that product moves the last bits of a quantized
/// checkpoint's logits, which the unquantized tiny model does not show. The
/// drafter still gets the hidden of every row.
#[test]
fn a_prefill_projects_the_rows_classic_prefill_projects() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = crate::models::qwen3_5_tests::two_layer_model();
    let prompt: Vec<i32> = (0..13).map(|i| (i * 5 + 1) % 8).collect();
    let chunk = PrefillChunk::fixed(5);
    take_projected_rows();
    classic(&model, &prompt, chunk, PrefillSplits::NONE);
    let expected = take_projected_rows();
    assert_eq!(expected, [1, 1, 1]);

    let mut state = model.make_layer_state().expect("scheduler-owned state");
    let (logits, hidden) = Qwen35MtpTargetAdapter::for_sequence(&model, seq(), Some(&mut state))
        .with_prefill_chunk_size(chunk)
        .prefill(&prompt, &AtomicBool::new(false))
        .expect("the prefill is not cancelled");
    assert_eq!(take_projected_rows(), expected);
    assert_eq!(mlxcel_core::array_shape(&logits)[1], 1);
    assert_eq!(mlxcel_core::array_shape(&hidden)[1], 13);
}

/// [`a_multi_piece_prefill_leaves_what_classic_prefill_leaves`] on the
/// checkpoint `MLXCEL_TEST_QWEN35_MTP_TARGET` names, over 5,300 tokens in the
/// serving chunks, with and without a snapshot boundary. It prints one line
/// per comparison and, for reference, how one forward differs.
#[test]
#[ignore = "needs a Qwen 3.5 family checkpoint"]
fn real_checkpoint_multi_piece_prefill_matches_classic_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = std::env::var_os("MLXCEL_TEST_QWEN35_MTP_TARGET")
        .expect("MLXCEL_TEST_QWEN35_MTP_TARGET names the checkpoint");
    let len = 5300;
    let _runtime = crate::initialize_runtime();
    let (loaded, tokenizer) =
        crate::load_model(std::path::Path::new(&dir)).expect("the checkpoint loads");
    let model = match &loaded {
        crate::LoadedModel::Qwen35(m) | crate::LoadedModel::Qwen35Moe(m) => m,
        crate::LoadedModel::Qwen35VLM(m) | crate::LoadedModel::Qwen35MoeVLM(m) => &m.text_model,
        _ => panic!("not a Qwen 3.5 family checkpoint"),
    };
    let text: String = (0..len / 8)
        .map(|i| format!("Entry {i}: the harbour log lists {} crates. ", i * 37 % 101))
        .collect();
    let mut prompt: Vec<i32> = tokenizer
        .encode(&text, true)
        .expect("the prompt tokenizes")
        .into_iter()
        .map(|t| t as i32)
        .collect();
    assert!(prompt.len() >= len, "{} tokens", prompt.len());
    prompt.truncate(len);

    let chunk = PrefillChunk::process_default();
    let mut failed = false;
    for splits in [PrefillSplits::NONE, PrefillSplits::from(Some(len - 700))] {
        let pieces: Vec<usize> = mtp_prefill_ranges(0, len, chunk, splits)
            .iter()
            .map(|range| range.len())
            .collect();
        assert!(pieces.len() > 2, "{pieces:?}");
        let reference = classic(model, &prompt, chunk, splits);
        for (name, chunk) in [("pieces", chunk), ("one forward", PrefillChunk::fixed(0))] {
            let (state, logits) = compare(&mtp(model, &prompt, chunk, splits), &reference);
            eprintln!(
                "QWEN35MTP {name} against classic {pieces:?}: {} of {} state tensors differ, \
                 first-token logits max diff {logits:?}",
                state.len(),
                reference.state.len(),
            );
            failed |= name == "pieces" && (!state.is_empty() || logits.is_some());
        }
    }
    assert!(!failed, "the multi-piece prefill is not classic prefill");
}
