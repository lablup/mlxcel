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

//! Gemma 4 on window-bounded paged sliding storage (issue #3256).
//!
//! Uses the 4-layer KV-shared fixture (`[Sliding(32), Full, None, None]`) on
//! 16-token blocks: sliding layers live in window-bounded paged blocks, full
//! layers live in pool-backed `KVCache`s, and E-series KV-shared layers stay
//! `LayerState::Empty` and allocate zero blocks.

use crate::models::gemma4::Gemma4Wrapper;
use crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper_with_window;
use crate::models::pooled_model::Pooled;
use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::generate::LanguageModel;

const WINDOW: usize = 32;
const BLOCK: usize = 16;
const VOCAB: i32 = 8;
const SEQ_BASE: u64 = 3_256_400;

fn paged() -> Pooled<Gemma4Wrapper> {
    Pooled::with_paged_blocks(build_synthetic_kv_shared_wrapper_with_window(WINDOW), BLOCK)
}

fn ring() -> Pooled<Gemma4Wrapper> {
    Pooled::new(build_synthetic_kv_shared_wrapper_with_window(WINDOW).without_paged_sliding())
}

fn ids(range: std::ops::Range<i32>) -> Vec<i32> {
    range.map(|i| (i % (VOCAB - 1)) + 1).collect()
}

fn to_vec_f32(arr: &mlxcel_core::MlxArray) -> Vec<f32> {
    let f32_arr = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f32_arr);
    let raw = mlxcel_core::array_to_raw_bytes(&f32_arr);
    raw.chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn forward(model: &Pooled<Gemma4Wrapper>, seq: SequenceId, tokens: &[i32]) -> Vec<f32> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let logits = model.forward_with_sequence_id(&input, Some(seq), &mut [], None);
    to_vec_f32(&logits)
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: logit count");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let abs = (g - w).abs();
        assert!(
            abs < 2e-3 || abs / w.abs().max(1.0) < 2e-3,
            "{what}: logit[{i}] paged={g}, ring={w}"
        );
    }
}

/// Live and retired blocks of each paged layer of `seq`.
fn blocks(model: &Pooled<Gemma4Wrapper>, seq: SequenceId) -> Vec<(usize, usize)> {
    let id = model.pool_sequence(seq);
    model.with_pool(|pool| {
        let state = pool.get_paged_state(id).expect("paged sequence");
        state
            .layers
            .iter()
            .map(|layer| (layer.block_ids.len(), layer.retired.len()))
            .collect()
    })
}

#[test]
fn an_fp16_sequence_is_allocated_on_paged_blocks_with_empty_kv_shared_layers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = paged();
    assert!(model.supports_paged_sliding_state());
    assert!(!model.supports_snapshot_reuse());

    let seq = SequenceId::from_raw(SEQ_BASE);
    model.prepare_sequence_state(seq);
    model.with_layer_state(seq, |state| {
        assert!(matches!(
            state,
            [
                LayerState::PagedSliding(_),
                LayerState::Kv(kv),
                LayerState::Empty,
                LayerState::Empty,
            ] if kv.is_paged_backed()
        ));
    });
    let id = model.pool_sequence(seq);
    model.with_pool(|pool| {
        let state = pool.get_paged_state(id).expect("paged sequence");
        assert_eq!(state.layers[0].window, Some(WINDOW));
        assert_eq!(state.layers[1].window, None);
        assert_eq!(state.layers[2].window, None);
        assert_eq!(state.layers[3].window, None);
    });

    // Running prefill + decode allocates nothing on KV-shared layers 2 and 3.
    let _ = forward(&model, seq, &ids(0..40));
    let layer_blocks = blocks(&model, seq);
    assert!(layer_blocks[0].0 > 0);
    assert!(layer_blocks[1].0 > 0);
    assert_eq!(layer_blocks[2], (0, 0));
    assert_eq!(layer_blocks[3], (0, 0));
}

#[test]
fn paged_storage_decodes_like_the_ring_past_the_window() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (paged, ring) = (paged(), ring());
    let seq = SequenceId::from_raw(SEQ_BASE + 1);
    paged.prepare_sequence_state(seq);
    ring.prepare_sequence_state(seq);
    let prompt = ids(0..72);
    for piece in [&prompt[..40], &prompt[40..]] {
        assert_close(
            &forward(&paged, seq, piece),
            &forward(&ring, seq, piece),
            "prefill",
        );
    }
    for (step, token) in ids(72..120).into_iter().enumerate() {
        assert_close(
            &forward(&paged, seq, &[token]),
            &forward(&ring, seq, &[token]),
            &format!("decode step {step}"),
        );
    }
}

#[test]
fn live_sliding_blocks_stay_within_the_window_bound() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = paged();
    let seq = SequenceId::from_raw(SEQ_BASE + 2);
    model.prepare_sequence_state(seq);
    let prompt = ids(0..300);
    for piece in prompt.chunks(64) {
        let _ = forward(&model, seq, piece);
    }
    let bound = WINDOW.div_ceil(BLOCK) + 1;
    for (k, token) in ids(300..340).into_iter().enumerate() {
        let _ = forward(&model, seq, &[token]);
        let layers = blocks(&model, seq);
        let (sliding_live, sliding_retired) = layers[0];
        assert!(
            sliding_live <= bound,
            "{sliding_live} live sliding blocks exceed {bound}"
        );
        assert!(sliding_retired <= mlxcel_core::cache::REWIND_RESERVE_BLOCKS);
        assert_eq!(layers[1], ((301 + k).div_ceil(BLOCK), 0));
        assert_eq!(layers[2], (0, 0));
        assert_eq!(layers[3], (0, 0));
    }
}

#[test]
fn a_batched_paged_decode_matches_each_row_alone() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (batched, single) = (paged(), paged());
    let seqs = [
        SequenceId::from_raw(SEQ_BASE + 10),
        SequenceId::from_raw(SEQ_BASE + 11),
    ];
    let prompts = [ids(0..70), ids(5..53)];
    for (seq, prompt) in seqs.iter().zip(&prompts) {
        for model in [&batched, &single] {
            model.prepare_sequence_state(*seq);
            let _ = forward(model, *seq, prompt);
        }
    }
    for step in 0..24 {
        let tokens = [(step % (VOCAB - 1)) + 1, ((step + 2) % (VOCAB - 1)) + 1];
        let input = mlxcel_core::from_slice_i32(&tokens, &[2, 1]);
        let logits = batched
            .try_forward_batched_with_ids(&input, Some(&seqs), &mut [], None)
            .expect("batched paged decode");
        let rows = to_vec_f32(&logits);
        let half = rows.len() / 2;
        for (row, (seq, token)) in seqs.iter().zip(tokens).enumerate() {
            let alone = forward(&single, *seq, &[token]);
            assert_close(
                &rows[row * half..(row + 1) * half],
                &alone,
                &format!("step {step} row {row}"),
            );
        }
    }
}

#[test]
fn speculative_rollback_rewinds_paged_sliding_layers() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (model, reference) = (paged(), paged());
    let seq = SequenceId::from_raw(SEQ_BASE + 20);
    model.prepare_sequence_state(seq);
    reference.prepare_sequence_state(seq);

    let prompt = ids(0..64);
    let _ = forward(&model, seq, &prompt);
    let _ = forward(&reference, seq, &prompt);

    // Tree gather is declined cleanly on paged sliding sequences.
    model.with_layer_state_mut(seq, |state| {
        assert!(!model.can_gather_speculative_cache(Some(state)));
    });

    // Append 4 speculative tokens, then roll back 3 (accept index 0 -> keep 1).
    let spec_tokens = ids(64..68);
    let _ = forward(&model, seq, &spec_tokens);
    model.with_layer_state_mut(seq, |state| {
        model
            .rollback_speculative_cache(Some(state), &[0], 4)
            .expect("linear speculative rollback on paged sliding");
    });

    // Reference only saw the 1 accepted token.
    let _ = forward(&reference, seq, &[spec_tokens[0]]);

    // Next decode token matches reference after rollback.
    let next = (65 % (VOCAB - 1)) + 1;
    assert_close(
        &forward(&model, seq, &[next]),
        &forward(&reference, seq, &[next]),
        "post-rollback decode",
    );
}
