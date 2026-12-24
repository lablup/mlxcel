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

//! Structural unit tests for the Gemma 4 [`MtpTarget`] adapter
//!
//! These tests pin the adapter's **trait surface** without loading real
//! Gemma 4 weights. The full on-hardware greedy-parity test for the
//! adapter ships in `tests/speculative_parity.rs` and is gated behind
//! `#[ignore]` so CI hosts without the model checkpoints don't red-flag
//! the build.
//!
//! ## What this file pins
//!
//! 1. `Gemma4MtpTargetAdapter::new` constructs cleanly with a `&'a
//!    Gemma4Wrapper` and `Option<SequenceId>`.
//! 2. The adapter is `Send`-able only in the same way `&Gemma4Wrapper`
//!    is — i.e. the lifetime bound is properly threaded.
//! 3. The shared-K/V slicing helper (`slice_shared_kv`) returns the
//!    input vector unchanged when `rejected == 0` (the common
//!    full-accept fast-path).
//!
//! Tests that need to actually call `forward_with_speculative_sinks`
//! require a loaded model and live in `tests/speculative_parity.rs`.

use super::*;

#[test]
fn mtp_rotating_buffer_size_matches_upstream_clamp() {
    assert_eq!(mtp_rotating_buffer_size(1), 32);
    assert_eq!(mtp_rotating_buffer_size(4), 32);
    assert_eq!(mtp_rotating_buffer_size(8), 64);
    assert_eq!(mtp_rotating_buffer_size(16), 128);
    assert_eq!(mtp_rotating_buffer_size(64), 128);
}

#[test]
fn gemma31b_adapter_disables_tree_rounds() {
    let _runtime = crate::initialize_runtime();
    let wrapper = crate::models::gemma4_tests::build_synthetic_wrapper_for_linear_mtp_only();
    let adapter = Gemma4MtpTargetAdapter::fallback_with_block_size(&wrapper, 4);

    assert!(!adapter.tree_round_is_available());
}

#[test]
fn gemma31b_adapter_rejects_branched_tree_before_forward() {
    let _runtime = crate::initialize_runtime();
    let wrapper = crate::models::gemma4_tests::build_synthetic_wrapper_for_linear_mtp_only();
    let adapter = Gemma4MtpTargetAdapter::fallback_with_block_size(&wrapper, 4);
    let mut tree = mlxcel_core::speculative::mtp::tree::DraftTree::root(1);
    tree.push_child(0, 2);
    tree.push_child(0, 3);

    let error = match adapter.verify_forward_tree(
        &tree,
        &SamplingConfig::greedy(),
        &mlxcel_core::sampling::LogprobsConfig::default(),
    ) {
        Err(error) => error,
        Ok(_) => panic!("31B exact verification must reject a branched tree before forwarding"),
    };
    assert_eq!(
        error.reason,
        "Gemma 4 row-wise exact verification requires a linear draft layout"
    );
}

#[test]
fn slice_shared_kv_with_zero_rejected_is_identity() {
    // Build a synthetic 4-tensor shared K/V vector to verify the
    // fast-path. We use the FFI `from_slice_f32` to build small tensors;
    // since `rejected == 0` the slice helper must return them unchanged.
    let _runtime = crate::initialize_runtime();

    let make =
        || mlxcel_core::from_slice_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[1, 2, 2, 2]);
    let tensors: Vec<UniquePtr<MlxArray>> = vec![make(), make(), make(), make()];
    let original_shapes: Vec<Vec<i32>> = tensors
        .iter()
        .map(|t| mlxcel_core::array_shape(t.as_ref().unwrap()))
        .collect();

    let sliced = Gemma4MtpTargetAdapter::slice_shared_kv(tensors, 0);
    assert_eq!(sliced.len(), 4);
    for (i, s) in sliced.iter().enumerate() {
        let shape = mlxcel_core::array_shape(s.as_ref().unwrap());
        assert_eq!(
            shape, original_shapes[i],
            "rejected=0 must return identical shapes; entry {i} drifted"
        );
    }
}

#[test]
fn slice_shared_kv_with_rejected_one_shrinks_kv_axis() {
    // Build a `[1, 2, 4, 2]` synthetic tensor (B=1, num_kv_heads=2,
    // kv_len=4, head_dim=2). `rejected = 1` should produce
    // `[1, 2, 3, 2]`.
    let _runtime = crate::initialize_runtime();

    let make = || {
        // Total cells = 1 (batch) * 2 (heads) * 4 (kv_len) * 2 (head_dim) = 16
        let data: Vec<f32> = (0..16).map(|i| i as f32).collect();
        mlxcel_core::from_slice_f32(&data, &[1, 2, 4, 2])
    };
    let tensors: Vec<UniquePtr<MlxArray>> = vec![make(), make()];
    let sliced = Gemma4MtpTargetAdapter::slice_shared_kv(tensors, 1);
    assert_eq!(sliced.len(), 2);
    for s in &sliced {
        let shape = mlxcel_core::array_shape(s.as_ref().unwrap());
        assert_eq!(
            shape,
            vec![1, 2, 3, 2],
            "rejected=1 must shrink kv_len axis from 4 to 3"
        );
    }
}

#[test]
fn argmax_per_position_returns_one_id_per_position() {
    // `[1, 3, 4]` logits with deterministic per-row argmax:
    //   row 0: max at index 2 -> argmax = 2
    //   row 1: max at index 0 -> argmax = 0
    //   row 2: max at index 3 -> argmax = 3
    let _runtime = crate::initialize_runtime();

    let data: Vec<f32> = vec![
        // row 0
        0.1, 0.2, 0.9, 0.3, // row 1
        0.9, 0.1, 0.2, 0.3, // row 2
        0.1, 0.2, 0.3, 0.9,
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[1, 3, 4]);
    let argmax = Gemma4MtpTargetAdapter::argmax_per_position(logits.as_ref().unwrap());
    assert_eq!(argmax, vec![2, 0, 3]);
}

/// Issue #4169 item 3 (behavior pin): outside the keyed scope a
/// `temperature > 0` request takes the per-position argmax at every verify
/// position, so the continuation after the prefill bonus is the target's
/// greedy stream. Only a seeded, unfiltered request draws keyed (#4154,
/// #4167), at each position's own absolute position.
///
/// `docs/speculative-acceptance.md` states both halves. A change that makes
/// the unseeded or filtered branch sample instead of taking the argmax must
/// fail here, and so must one that drops the keyed draw from the seeded
/// branch.
#[test]
fn verify_tokens_takes_the_argmax_outside_the_keyed_scope() {
    let _runtime = crate::initialize_runtime();
    // Row 0 is a near tie (id 2 at 0.9, id 0 at 0.85) so a sampled draw over
    // this row has a real chance of disagreeing with the argmax; rows 1 and
    // 2 have clear winners.
    let data: Vec<f32> = vec![
        0.85, 0.1, 0.9, 0.2, // row 0 -> id 2
        1.2, 0.3, 0.2, 0.1, // row 1 -> id 0
        0.05, 0.2, 0.4, 0.8, // row 2 -> id 3
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[1, 3, 4]);
    let logits = logits.as_ref().unwrap();
    let argmax = Gemma4MtpTargetAdapter::argmax_per_position(logits);
    assert_eq!(argmax, vec![2, 0, 3]);

    let unseeded = SamplingConfig::with_temperature(1.5);
    assert_eq!(
        Gemma4MtpTargetAdapter::verify_tokens(logits, &unseeded, 7),
        argmax,
        "an unseeded temperature > 0 request takes the argmax at every verify position"
    );

    let filtered = SamplingConfig {
        seed: Some(11),
        top_k: 3,
        ..SamplingConfig::with_temperature(1.5)
    };
    assert_eq!(
        Gemma4MtpTargetAdapter::verify_tokens(logits, &filtered, 7),
        argmax,
        "a seeded request with a truncation filter takes the argmax"
    );

    let seeded = SamplingConfig {
        seed: Some(11),
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingConfig::with_temperature(1.5)
    };
    let keyed = mlxcel_core::sampling_keyed::keyed_block_tokens(logits, &seeded, &[7])
        .expect("a seeded, unfiltered sampler is the keyed scope")
        .pop()
        .expect("one row");
    assert_eq!(
        Gemma4MtpTargetAdapter::verify_tokens(logits, &seeded, 7),
        keyed,
        "a seeded, unfiltered request takes the keyed draw at position 7"
    );

    // The keyed branch must be observably not-argmax, or the two argmax
    // assertions above would pass for a plain-sampling branch too. Row 0's
    // near tie (`temperature = 1.5`) gives the keyed draw a real chance of
    // disagreeing, so some position in this range must.
    let keyed_disagrees = (7..31)
        .any(|position| Gemma4MtpTargetAdapter::verify_tokens(logits, &seeded, position) != argmax);
    assert!(
        keyed_disagrees,
        "the keyed draw disagrees with the argmax somewhere, so the argmax \
         assertions pin a real difference"
    );
}

/// The same pin through the Gemma 4 verify forwards, B = 1 and batched. They
/// choose the token themselves instead of calling `verify_tokens`, which the
/// other MTP targets use.
#[test]
fn gemma4_verify_forwards_take_the_argmax_outside_the_keyed_scope() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;

    let _runtime = crate::initialize_runtime();
    let greedy = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let prompt: Vec<i32> = vec![2, 5, 1, 7, 3, 6];
    let block = vec![4, 1, 6, 2];
    let hot = |seed: Option<u64>, top_k: i32| SamplingConfig {
        seed,
        top_k,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingConfig::with_temperature(4.0)
    };

    // The block's target tokens under `sampler`, over the same prefilled state.
    let alone = |sampler: &SamplingConfig| -> Vec<i32> {
        let wrapper =
            crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");
        let mut state = wrapper.make_layer_state().expect("layer state");
        let seq = SequenceId::from_raw(4_169);
        let adapter = Gemma4MtpTargetAdapter::for_sequence(&wrapper, seq, Some(&mut state), 4);
        adapter
            .prefill_and_seed(&prompt, &greedy, &[], &logprobs, &cancel)
            .expect("the prefill is not cancelled");
        adapter
            .verify_forward(&block, sampler, &logprobs, prompt.len() + 1)
            .target_tokens
    };
    let batched = |sampler: &SamplingConfig| -> Vec<Vec<i32>> {
        let wrapper =
            crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");
        let adapter = Gemma4MtpBatchedTargetAdapter::new(&wrapper, 2);
        adapter
            .prefill_and_seed_batched(&[prompt.clone(), prompt.clone()], &greedy, &[])
            .expect("batched prefill")
            .expect("no row is cancelled");
        adapter
            .verify_forward_batched(
                &[block.clone(), block.clone()],
                sampler,
                &[prompt.len() + 1; 2],
            )
            .expect("batched verify forward")
            .target_tokens_per_row
    };

    let argmax = alone(&greedy);
    let argmax_rows = batched(&greedy);
    for (scope, sampler) in [
        ("unseeded", hot(None, 0)),
        ("seeded with top_k", hot(Some(11), 3)),
    ] {
        assert_eq!(alone(&sampler), argmax, "{scope}");
        assert_eq!(batched(&sampler), argmax_rows, "{scope}, batched");
    }
    assert!(
        (0..8).any(|seed| alone(&hot(Some(seed), 0)) != argmax),
        "a seeded, unfiltered request draws keyed"
    );
    assert!(
        (0..8).any(|seed| batched(&hot(Some(seed), 0)) != argmax_rows),
        "a seeded, unfiltered request draws keyed in a window"
    );
}

/// Issue #518: `prefill_and_seed` with an adopted prompt-cache offset forwards
/// ONLY the suffix and reuses the cached KV for the prefix, producing the
/// SAME first bonus and `kv_offset` as a cold full-prompt prefill.
///
/// This runs on the tiny synthetic Gemma 4 wrapper (1 layer, hidden=4,
/// vocab=8), not a real checkpoint, so it stays a narrow CPU unit test. It is
/// the prefix-caching invariant made concrete for the burst path: the
/// last-position attention reads the same per-position K/V whether the cache
/// was filled by one full forward `[0..len]` or by a prefix forward `[0..off]`
/// followed by the adapter's suffix forward `[off..len]`, so the greedy bonus
/// is bit-identical (no near-tie flakiness — same reduction over the same K/V).
/// The full on-hardware greedy-parity check against a real Gemma 4 checkpoint
/// is the orchestrator's deferred `tests/speculative_parity.rs` lane.
#[test]
fn prefill_and_seed_with_offset_reuses_prefix_and_matches_cold_full_prompt() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;

    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();

    // Full-attention layer so the suffix reuse exercises the unbounded KVCache
    // path (the sliding fixture is equivalent here because the prompt is
    // shorter than the sliding window, but full-attention is unambiguous).
    let wrapper = crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");

    // Vocab is 8, so keep every id in `[0, 8)`.
    let prompt: Vec<i32> = vec![2, 5, 1, 7, 3, 6];
    let offset = 4usize;

    // --- Cold: a fresh slot prefills the whole prompt (offset defaults to 0). ---
    let seq_cold = SequenceId::from_raw(51_810);
    let mut cold_state = wrapper.make_layer_state().expect("layer state");
    let cold_adapter =
        Gemma4MtpTargetAdapter::for_sequence(&wrapper, seq_cold, Some(&mut cold_state), 4);
    let (bonus_cold, seed_cold, _) = cold_adapter
        .prefill_and_seed(
            &prompt,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");

    // --- Adopted: seed `[..offset]` into a fresh slot (mirrors the scheduler's
    // APC snapshot restore), then the offset adapter forwards only the suffix. ---
    let seq_adopt = SequenceId::from_raw(51_811);
    let prefix_arr = mlxcel_core::from_slice_i32(&prompt[..offset], &[1, offset as i32]);
    let mut adopt_state = wrapper.make_layer_state().expect("layer state");
    let _ = wrapper
        .forward_layer_state(
            &mlxcel_core::cache::LayerStateForward::tokens(&prefix_arr),
            &mut [&mut adopt_state],
        )
        .expect("prefix prefill");
    let adopt_adapter =
        Gemma4MtpTargetAdapter::for_sequence(&wrapper, seq_adopt, Some(&mut adopt_state), 4)
            .with_prefill_start_offset(offset);
    let (bonus_adopt, seed_adopt, _) = adopt_adapter
        .prefill_and_seed(
            &prompt,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");

    // The reused-prefix run and the cold run must agree on the first bonus...
    assert_eq!(
        bonus_cold, bonus_adopt,
        "suffix-reuse first bonus must equal the cold full-prompt bonus"
    );
    // ...and both must report `kv_offset == full prompt length` (the cache holds
    // `offset` reused + `len - offset` forwarded == `len` tokens after prefill).
    assert_eq!(
        seed_cold.kv_offset, seed_adopt.kv_offset,
        "kv_offset must match between cold and suffix-reuse prefill"
    );
    assert_eq!(
        seed_adopt.kv_offset,
        prompt.len(),
        "kv_offset must equal the full prompt length even though only the suffix was forwarded"
    );
}

/// #4154 on a real adapter (the tiny synthetic Gemma 4 wrapper): a keyed
/// request's tokens do not depend on the verify width or on whether the drafts
/// were right. Width-1 verify steps give the plain keyed sequence; width-3
/// blocks with correct drafts, and with wrong drafts, must emit the same tokens,
/// since each verify position draws at its own absolute position.
#[test]
fn a_keyed_verify_emits_the_same_tokens_for_every_block_width() {
    use mlxcel_core::cache::SequenceId;
    use mlxcel_core::generate::LanguageModel;

    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig {
        seed: Some(11),
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        ..SamplingConfig::with_temperature(1.5)
    };
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();
    let wrapper = crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");
    let prompt: Vec<i32> = vec![2, 5, 1, 7, 3, 6];
    let steps = 9usize;

    // `drafts(emitted)` proposes the two tokens after the bonus; `None` runs
    // width-1 steps.
    let run = |seq: u64, drafts: &dyn Fn(&[i32]) -> Option<[i32; 2]>| -> Vec<i32> {
        let mut state = wrapper.make_layer_state().expect("layer state");
        let adapter = Gemma4MtpTargetAdapter::for_sequence(
            &wrapper,
            SequenceId::from_raw(seq),
            Some(&mut state),
            4,
        );
        let (bonus, _, _) = adapter
            .prefill_and_seed(
                &prompt,
                &sampler,
                &[],
                &logprobs,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("the prefill is not cancelled");
        let mut emitted = vec![bonus];
        while emitted.len() < steps {
            let mut input = vec![*emitted.last().expect("a bonus")];
            if let Some(d) = drafts(&emitted) {
                input.extend_from_slice(&d);
            }
            let position = prompt.len() + emitted.len();
            let out = adapter.verify_forward(&input, &sampler, &logprobs, position);
            let walk = mlxcel_core::speculative::mtp::speculative_walk(
                &input[1..],
                &out.target_tokens,
                steps - emitted.len(),
            );
            emitted.extend_from_slice(&walk.new_tokens);
            let _ = adapter.verify_finalize(walk.accepted, input.len(), out.captured);
        }
        emitted
    };

    let plain = run(52_001, &|_| None);
    let right = {
        let plain = plain.clone();
        run(52_002, &move |emitted: &[i32]| {
            let n = emitted.len();
            Some([
                plain.get(n).copied().unwrap_or(0),
                plain.get(n + 1).copied().unwrap_or(0),
            ])
        })
    };
    let wrong = {
        let plain = plain.clone();
        run(52_003, &move |emitted: &[i32]| {
            let n = emitted.len();
            Some([
                (plain.get(n).copied().unwrap_or(0) + 1) % 8,
                (plain.get(n + 1).copied().unwrap_or(0) + 1) % 8,
            ])
        })
    };
    assert_eq!(right, plain, "correct drafts");
    assert_eq!(wrong, plain, "wrong drafts");
}

#[test]
fn verify_bias_suppresses_argmax_at_leaking_position_b1() {
    // issue #350: the B = 1 verify step applies `sampler.token_bias` to the
    // logits before `argmax_per_position`. Model the leak with a `[1, 3, 4]`
    // verify block where the placeholder id 2 wins position 0 by raw argmax,
    // then confirm the suppression bias re-routes ONLY that position to the
    // next-best non-suppressed id while the legitimate positions are unchanged.
    let _runtime = crate::initialize_runtime();

    let data: Vec<f32> = vec![
        // pos 0: raw argmax 2 (placeholder), next-best 3
        0.1, 0.2, 0.9, 0.7, // pos 1: legitimate argmax 0
        0.9, 0.1, 0.2, 0.3, // pos 2: legitimate argmax 3
        0.1, 0.2, 0.3, 0.9,
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[1, 3, 4]);

    // Raw argmax leaks the placeholder id 2 at position 0.
    let raw = Gemma4MtpTargetAdapter::argmax_per_position(logits.as_ref().unwrap());
    assert_eq!(raw, vec![2, 0, 3]);

    // Suppress id 2; the biased argmax must pick the next-best id 3 at
    // position 0 while positions 1 and 2 stay put.
    let mut bias = mlxcel_core::sampling::TokenBiasMap::new();
    bias.suppress_tokens(&[2]);
    let biased_logits = mlxcel_core::sampling::apply_token_bias(logits.as_ref().unwrap(), &bias);
    let biased = Gemma4MtpTargetAdapter::argmax_per_position(biased_logits.as_ref().unwrap());
    assert_eq!(
        biased,
        vec![3, 0, 3],
        "suppressing the placeholder id must re-route only the leaking position"
    );
}

#[test]
fn verify_empty_bias_is_identity_b1() {
    // An empty `TokenBiasMap` (every non-multimodal model) must leave the
    // per-position argmax bit-identical to the raw path.
    let _runtime = crate::initialize_runtime();

    let data: Vec<f32> = vec![
        0.1, 0.2, 0.9, 0.3, // pos 0 -> 2
        0.9, 0.1, 0.2, 0.3, // pos 1 -> 0
        0.1, 0.2, 0.3, 0.9, // pos 2 -> 3
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[1, 3, 4]);

    let raw = Gemma4MtpTargetAdapter::argmax_per_position(logits.as_ref().unwrap());
    let empty = mlxcel_core::sampling::TokenBiasMap::new();
    let passthrough = mlxcel_core::sampling::apply_token_bias(logits.as_ref().unwrap(), &empty);
    let biased = Gemma4MtpTargetAdapter::argmax_per_position(passthrough.as_ref().unwrap());
    assert_eq!(
        raw, biased,
        "empty bias must be a no-op over the verify argmax"
    );
}

// ===========================================================================
// Batched MTP target adapter helper tests
//
// These pin the pure-tensor helper methods of `Gemma4MtpBatchedTargetAdapter`
// without loading real Gemma 4 weights. The full on-hardware B = 4
// byte-identical greedy-parity test ships in `tests/speculative_parity.rs`
// gated behind `#[ignore]`.
// ===========================================================================

#[test]
fn batched_rectangular_input_builds_b_by_width_tensor() {
    let _runtime = crate::initialize_runtime();
    // 3 rows, width 4 — a valid rectangular batch.
    let per_row = vec![
        vec![10, 11, 12, 13],
        vec![20, 21, 22, 23],
        vec![30, 31, 32, 33],
    ];
    let (arr, width) =
        Gemma4MtpBatchedTargetAdapter::rectangular_input(&per_row, 3).expect("rectangular");
    assert_eq!(width, 4);
    let shape = mlxcel_core::array_shape(arr.as_ref().unwrap());
    assert_eq!(shape, vec![3, 4], "must build a [B, width] tensor");
}

#[test]
fn batched_rectangular_input_rejects_variable_width_rows() {
    let _runtime = crate::initialize_runtime();
    // Row 1 is shorter — the batched verify forward requires a
    // rectangular input, so this must error.
    // `rectangular_input`'s `Ok` variant carries a `UniquePtr<MlxArray>`
    // (not `Debug`), so we `match` rather than `expect_err`.
    let per_row = vec![vec![10, 11, 12, 13], vec![20, 21], vec![30, 31, 32, 33]];
    let msg = match Gemma4MtpBatchedTargetAdapter::rectangular_input(&per_row, 3) {
        Ok(_) => panic!("variable-width rows must be rejected"),
        Err(e) => format!("{e}"),
    };
    assert!(
        msg.contains("rectangular") || msg.contains("width"),
        "error must explain the rectangular-input requirement, got: {msg}"
    );
}

#[test]
fn batched_rectangular_input_rejects_batch_size_mismatch() {
    let _runtime = crate::initialize_runtime();
    let per_row = vec![vec![10, 11], vec![20, 21]];
    // Adapter expects 3 rows but only 2 supplied.
    let msg = match Gemma4MtpBatchedTargetAdapter::rectangular_input(&per_row, 3) {
        Ok(_) => panic!("batch-size mismatch must be rejected"),
        Err(e) => format!("{e}"),
    };
    assert!(
        msg.contains("3"),
        "error must mention the expected batch size, got: {msg}"
    );
}

#[test]
fn batched_argmax_per_row_returns_b_by_width_ids() {
    let _runtime = crate::initialize_runtime();
    // `[2, 3, 4]` logits. Row 0: argmax per position = [2, 0, 3].
    //                     Row 1: argmax per position = [1, 3, 0].
    let data: Vec<f32> = vec![
        // row 0
        0.1, 0.2, 0.9, 0.3, // pos 0 -> 2
        0.9, 0.1, 0.2, 0.3, // pos 1 -> 0
        0.1, 0.2, 0.3, 0.9, // pos 2 -> 3
        // row 1
        0.1, 0.9, 0.2, 0.3, // pos 0 -> 1
        0.1, 0.2, 0.3, 0.9, // pos 1 -> 3
        0.9, 0.1, 0.2, 0.3, // pos 2 -> 0
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[2, 3, 4]);
    let argmax = Gemma4MtpBatchedTargetAdapter::argmax_per_row(logits.as_ref().unwrap(), 2, 3);
    assert_eq!(argmax, vec![vec![2, 0, 3], vec![1, 3, 0]]);
}

#[test]
fn batched_verify_bias_suppresses_argmax_per_row() {
    // issue #350: the batched verify step applies `sampler.token_bias` to the
    // [B, width, vocab] logits before `argmax_per_row`. Confirm a [1, vocab]
    // suppression mask broadcasts across the [B, width] grid and re-routes only
    // the positions where the suppressed id would otherwise win, in any row.
    let _runtime = crate::initialize_runtime();

    // `[2, 3, 4]`. The placeholder id 2 is the raw winner at row 0 pos 0 and
    // row 1 pos 2; every other position wins on a legitimate id.
    let data: Vec<f32> = vec![
        // row 0
        0.1, 0.2, 0.9, 0.7, // pos 0 -> raw 2, next-best 3
        0.9, 0.1, 0.2, 0.3, // pos 1 -> 0
        0.1, 0.2, 0.3, 0.9, // pos 2 -> 3
        // row 1
        0.1, 0.9, 0.2, 0.3, // pos 0 -> 1
        0.1, 0.2, 0.3, 0.9, // pos 1 -> 3
        0.6, 0.1, 0.9, 0.3, // pos 2 -> raw 2, next-best 0
    ];
    let logits = mlxcel_core::from_slice_f32(&data, &[2, 3, 4]);

    let raw = Gemma4MtpBatchedTargetAdapter::argmax_per_row(logits.as_ref().unwrap(), 2, 3);
    assert_eq!(raw, vec![vec![2, 0, 3], vec![1, 3, 2]]);

    let mut bias = mlxcel_core::sampling::TokenBiasMap::new();
    bias.suppress_tokens(&[2]);
    let biased_logits = mlxcel_core::sampling::apply_token_bias(logits.as_ref().unwrap(), &bias);
    let biased =
        Gemma4MtpBatchedTargetAdapter::argmax_per_row(biased_logits.as_ref().unwrap(), 2, 3);
    assert_eq!(
        biased,
        vec![vec![3, 0, 3], vec![1, 3, 0]],
        "suppressing id 2 must re-route both rows' leaking positions and leave the rest"
    );
}

#[test]
fn batched_slice_shared_kv_zero_rejected_is_identity() {
    let _runtime = crate::initialize_runtime();
    // `[2, 2, 4, 2]` slabs (B=2). rejected = 0 must return unchanged.
    let make = || {
        let data: Vec<f32> = (0..32).map(|i| i as f32).collect();
        mlxcel_core::from_slice_f32(&data, &[2, 2, 4, 2])
    };
    let tensors: Vec<UniquePtr<MlxArray>> = vec![make(), make(), make(), make()];
    let original: Vec<Vec<i32>> = tensors
        .iter()
        .map(|t| mlxcel_core::array_shape(t.as_ref().unwrap()))
        .collect();
    let sliced = Gemma4MtpBatchedTargetAdapter::slice_shared_kv_batched(tensors, 0);
    assert_eq!(sliced.len(), 4);
    for (i, s) in sliced.iter().enumerate() {
        assert_eq!(
            mlxcel_core::array_shape(s.as_ref().unwrap()),
            original[i],
            "rejected=0 must return identical shapes; entry {i} drifted"
        );
    }
}

#[test]
fn batched_slice_shared_kv_rejected_shrinks_kv_axis_keeping_batch() {
    let _runtime = crate::initialize_runtime();
    // `[3, 2, 5, 2]` slabs (B=3, kv_len=5). rejected = 2 -> [3, 2, 3, 2].
    let make = || {
        let data: Vec<f32> = (0..(3 * 2 * 5 * 2)).map(|i| i as f32).collect();
        mlxcel_core::from_slice_f32(&data, &[3, 2, 5, 2])
    };
    let tensors: Vec<UniquePtr<MlxArray>> = vec![make(), make()];
    let sliced = Gemma4MtpBatchedTargetAdapter::slice_shared_kv_batched(tensors, 2);
    for s in &sliced {
        assert_eq!(
            mlxcel_core::array_shape(s.as_ref().unwrap()),
            vec![3, 2, 3, 2],
            "rejected=2 must shrink only the kv_len axis (5 -> 3), batch dim stays 3"
        );
    }
}

#[test]
fn batched_last_position_hidden_slices_to_b_by_one() {
    let _runtime = crate::initialize_runtime();
    // `[2, 4, 3]` hidden -> last-position slice `[2, 1, 3]`.
    let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
    let hidden = mlxcel_core::from_slice_f32(&data, &[2, 4, 3]);
    let last = Gemma4MtpBatchedTargetAdapter::last_position_hidden(hidden.as_ref().unwrap());
    let shape = mlxcel_core::array_shape(last.as_ref().unwrap());
    assert_eq!(
        shape,
        vec![2, 1, 3],
        "must slice [B, T, H] down to [B, 1, H]"
    );
}

#[test]
fn mtp_hidden_at_position_slices_single_position() {
    let _runtime = crate::initialize_runtime();
    // `[1, 4, 3]` hidden -> position 2 slice `[1, 1, 3]`.
    let data: Vec<f32> = (0..(4 * 3)).map(|i| i as f32).collect();
    let hidden = mlxcel_core::from_slice_f32(&data, &[1, 4, 3]);
    let selected = Gemma4MtpTargetAdapter::hidden_at_position(hidden.as_ref().unwrap(), 2);
    let shape = mlxcel_core::array_shape(selected.as_ref().unwrap());
    assert_eq!(
        shape,
        vec![1, 1, 3],
        "B=1 MTP target must pass a singleton-position hidden state to the drafter"
    );
}

#[test]
fn batched_hidden_at_positions_slices_per_row() {
    let _runtime = crate::initialize_runtime();
    // `[2, 4, 3]` hidden with different accepted positions per row
    // must still produce `[2, 1, 3]`.
    let data: Vec<f32> = (0..(2 * 4 * 3)).map(|i| i as f32).collect();
    let hidden = mlxcel_core::from_slice_f32(&data, &[2, 4, 3]);
    let selected = Gemma4MtpBatchedTargetAdapter::hidden_at_positions_batched(
        hidden.as_ref().unwrap(),
        &[1, 3],
    )
    .expect("per-row hidden slice");
    let shape = mlxcel_core::array_shape(selected.as_ref().unwrap());
    assert_eq!(
        shape,
        vec![2, 1, 3],
        "Batched MTP target must select each row's accepted hidden position"
    );
}

#[test]
fn batched_seed_extracts_one_token_per_row_without_penalties() {
    let _runtime = crate::initialize_runtime();
    let logits = mlxcel_core::from_slice_f32(&[0., 1., 2., 1., 3., 0.], &[3, 1, 2]);
    let tokens = mlxcel_core::sampling::sample_seed_rows(
        &logits,
        &SamplingConfig::greedy(),
        &[vec![1], vec![0], vec![0]],
    );
    assert_eq!(tokens, [1, 0, 0]);
}

#[test]
fn batched_capture_layer_ids_is_last_layer_only() {
    // The batched adapter must capture the last decoder layer's pre-norm
    // hidden state only (`None`), matching the B = 1 adapter's
    // `forward_with_speculative_sinks` call shape. A regression here
    // (e.g. someone hard-coding the DFlash `[1, 8, 15, 22, 29]` list)
    // would change `MtpBatchedVerifyOutput::next_hidden`'s feature dim.
    assert!(
        BATCHED_CAPTURE_LAYER_IDS.is_none(),
        "batched MTP adapter must capture the last layer only (None)"
    );
}

// ===========================================================================
// Gemma 4 Unified MTP adapter — structural / trait-surface pins (issue #154)
//
// The Unified adapters are pure delegators to `Gemma4MtpTargetAdapter` /
// `Gemma4MtpBatchedTargetAdapter` over `unified.text_model`, mirroring the VL
// adapters. Constructing a real `Gemma4UnifiedModel` requires the encoder-free
// vision embedder + multimodal embedder + processor, which are out of scope
// for a weights-free unit test, so the full forward-driving greedy-parity
// round-trip ships in `tests/speculative_parity.rs`
// (`greedy_parity_mtp_gemma4_unified_12b`, `#[ignore]`). These pins guarantee
// the delegation types are wired correctly at compile time.
// ===========================================================================

/// The Unified B = 1 adapter must implement [`MtpTarget`] and be usable as a
/// trait object — the burst dispatch drives it via a generic `T: MtpTarget`,
/// and the type must satisfy that bound for any borrowed `&Gemma4UnifiedModel`.
#[test]
fn unified_b1_adapter_implements_mtp_target() {
    // Type-level assertion: a no-op function that only type-checks if the
    // adapter implements `MtpTarget` for an arbitrary borrow lifetime. Never
    // called — it exists purely to fail compilation on a broken impl.
    #[allow(dead_code)]
    fn assert_mtp_target<T: MtpTarget>() {}
    let _ = assert_mtp_target::<Gemma4UnifiedMtpTargetAdapter<'_>>;
}

/// The Unified batched adapter must implement [`MtpTarget`] (including the
/// `*_batched` surface forwarded to the inner batched adapter) and expose the
/// `batch_size` accessor used by diagnostics.
#[test]
fn unified_batched_adapter_implements_mtp_target() {
    #[allow(dead_code)]
    fn assert_mtp_target<T: MtpTarget>() {}
    let _ = assert_mtp_target::<Gemma4UnifiedMtpBatchedTargetAdapter<'_>>;
    // Pin the accessor name/signature the dispatch + tests rely on.
    #[allow(dead_code)]
    fn assert_batch_size_accessor(a: &Gemma4UnifiedMtpBatchedTargetAdapter<'_>) -> usize {
        a.batch_size()
    }
}

// ===========================================================================
// Ragged (variable-length-prompt) batched MTP prefill helpers (issue #161)
//
// These pin the pure left-padding builder and the shifted-frame seed-anchor
// formula without loading real Gemma 4 weights. The on-hardware greedy-parity
// validation of the ragged forward ships behind the orchestrator's real-model
// gate.
// ===========================================================================

/// `left_padded_input` right-aligns each row to `max_prompt_len`, reports the
/// per-row left-padding (`max_len - L_r`) and valid length (`L_r`), and builds
/// a `[B, max_len]` tensor.
#[test]
fn ragged_left_padded_input_right_aligns_rows() {
    let _runtime = crate::initialize_runtime();
    // Rows of length 2, 5, 3 -> max_len = 5.
    let per_row = vec![vec![10, 11], vec![20, 21, 22, 23, 24], vec![30, 31, 32]];
    let prefill =
        Gemma4MtpBatchedTargetAdapter::left_padded_input(&per_row, 3).expect("left-padded");
    assert_eq!(prefill.max_len, 5);
    assert_eq!(prefill.left_padding, vec![3, 0, 2], "lp = max_len - L_r");
    assert_eq!(prefill.valid_len, vec![2, 5, 3], "valid = L_r");
    let shape = mlxcel_core::array_shape(prefill.arr.as_ref().unwrap());
    assert_eq!(shape, vec![3, 5], "must build a [B, max_len] tensor");
}

/// The padded tensor places each row's real tokens at indices `[lp, max_len)`
/// with the leading `lp` columns zeroed (the padding token id).
#[test]
fn ragged_left_padded_input_places_tokens_at_suffix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let per_row = vec![vec![7, 8], vec![1, 2, 3, 4]];
    let prefill =
        Gemma4MtpBatchedTargetAdapter::left_padded_input(&per_row, 2).expect("left-padded");
    assert_eq!(prefill.max_len, 4);
    assert_eq!(prefill.left_padding, vec![2, 0]);

    // Read individual cells of the [2, 4] tensor.
    let cell = |r: i32, c: i32| -> i32 {
        let v = mlxcel_core::slice(prefill.arr.as_ref().unwrap(), &[r, c], &[r + 1, c + 1]);
        let scalar = mlxcel_core::reshape(&v, &[]);
        mlxcel_core::item_i32(&scalar)
    };
    // Row 0 (lp=2): [PAD, PAD, 7, 8].
    assert_eq!(cell(0, 0), 0, "row0 leading pad");
    assert_eq!(cell(0, 1), 0, "row0 leading pad");
    assert_eq!(cell(0, 2), 7, "row0 first real token at index lp=2");
    assert_eq!(cell(0, 3), 8);
    // Row 1 (lp=0): [1, 2, 3, 4].
    assert_eq!(cell(1, 0), 1);
    assert_eq!(cell(1, 3), 4);
}

/// Empty / zero-length rows are rejected.
#[test]
fn ragged_left_padded_input_rejects_empty_row() {
    let _runtime = crate::initialize_runtime();
    let per_row = vec![vec![1, 2], vec![], vec![3]];
    let msg = match Gemma4MtpBatchedTargetAdapter::left_padded_input(&per_row, 3) {
        Ok(_) => panic!("empty row must be rejected"),
        Err(e) => format!("{e}"),
    };
    assert!(
        msg.contains("non-empty"),
        "error must explain the non-empty requirement, got: {msg}"
    );
}

/// Shifted-frame seed-anchor formula: `kv_offset = left_padding + kv_valid_len`,
/// `bonus_position = kv_offset - 1`. This is the load-bearing per-row position
/// derivation that keeps each ragged row in its own RoPE frame.
#[test]
fn ragged_seed_anchors_use_shifted_frame() {
    // Ragged window: max_len = 5, rows of valid length 2, 5, 3 ->
    // left_padding = [3, 0, 2].
    let kv_valid_len = vec![2_usize, 5, 3];
    let left_padding = vec![3_usize, 0, 2];
    let (kv_offset, bonus_position) =
        super::seed_anchors_from_valid_len(&kv_valid_len, &left_padding);
    // Every row's physical/padded offset collapses to max_len = 5 at the seed.
    assert_eq!(
        kv_offset,
        vec![5, 5, 5],
        "kv_offset = lp + valid (== max_len)"
    );
    assert_eq!(bonus_position, vec![4, 4, 4], "bonus = kv_offset - 1");
}

/// Equal-length rows (`left_padding == 0`) reduce to the legacy metadata:
/// `kv_offset == kv_valid_len`, `bonus_position == kv_valid_len - 1`.
#[test]
fn ragged_seed_anchors_equal_length_reduces_to_legacy() {
    let kv_valid_len = vec![7_usize, 7, 7];
    let left_padding = vec![0_usize, 0, 0];
    let (kv_offset, bonus_position) =
        super::seed_anchors_from_valid_len(&kv_valid_len, &left_padding);
    assert_eq!(kv_offset, vec![7, 7, 7]);
    assert_eq!(bonus_position, vec![6, 6, 6]);
}

/// After a verify round, each row advances its logical valid length by its own
/// `accepted + 1` while `left_padding` stays constant — so per-row anchors
/// diverge correctly. Models the `verify_finalize_batched` bookkeeping.
#[test]
fn ragged_seed_anchors_track_per_row_round_advance() {
    // Seed valid lengths (= unpadded prompt lengths) and constant lp.
    let mut kv_valid_len = vec![2_usize, 5, 3];
    let left_padding = vec![3_usize, 0, 2];
    // Round 1 per-row accepts: row0 accepts 0, row1 accepts 3, row2 accepts 1.
    let accepted = [0_usize, 3, 1];
    for (v, a) in kv_valid_len.iter_mut().zip(accepted) {
        *v += a + 1;
    }
    // Logical valid lengths now 3, 9, 5.
    assert_eq!(kv_valid_len, vec![3, 9, 5]);
    let (kv_offset, bonus_position) =
        super::seed_anchors_from_valid_len(&kv_valid_len, &left_padding);
    // Physical/padded offsets: lp + valid.
    assert_eq!(kv_offset, vec![6, 9, 7]);
    assert_eq!(bonus_position, vec![5, 8, 6]);
}

// ===========================================================================
// END-TO-END ragged greedy parity (the real-generation proxy the parity gate
// needs). Drives the *real* `Gemma4MtpBatchedTargetAdapter` — ragged prefill,
// multi-round verify, per-row finalize/rollback, persisted per-row
// `left_padding`/position bookkeeping — against the synthetic 1-layer Gemma 4
// wrapper, and asserts the most-left-padded (shortest) row's GREEDILY GENERATED
// token sequence (including its EOS stop) is byte-identical to that same row run
// alone as B = 1.
//
// This is the unit proxy that the prior logit/mask-level tests missed: it
// actually *generates* multiple tokens through the same prefill->verify->
// finalize loop the round-loop driver uses (driven here target-only, i.e. a
// perfect/full-accept drafter, so no drafter checkpoint is required), so any
// per-row frame/position/EOS-retirement defect that flips the most-padded row's
// argmax or drops its EOS surfaces as a sequence mismatch.
// ===========================================================================

/// Greedily extend `prompt` token-by-token through the *batched* adapter for a
/// single row, stepping the real verify+finalize loop. Returns the emitted
/// sequence (seed bonus first), stopping at the first `eos` token or after
/// `max_new` tokens. The other rows are extended in lockstep but ignored.
///
/// `row` selects which batch row to read; the verify block width is 1 (pure
/// autoregressive greedy), which still drives the real per-row mask /
/// `left_padding` / position bookkeeping every round.
fn batched_greedy_extend_row(
    adapter: &Gemma4MtpBatchedTargetAdapter<'_>,
    seed_bonuses: &[i32],
    row: usize,
    eos: i32,
    max_new: usize,
    sampler: &SamplingConfig,
) -> Vec<i32> {
    let batch = seed_bonuses.len();
    let mut bonus_per_row = seed_bonuses.to_vec();
    let mut emitted = vec![seed_bonuses[row]];
    if emitted[0] == eos {
        return emitted;
    }
    while emitted.len() < max_new {
        // Width-1 verify block per row = [bonus].
        let verify_input: Vec<Vec<i32>> = bonus_per_row.iter().map(|&b| vec![b]).collect();
        let fwd = adapter
            .verify_forward_batched(&verify_input, sampler, &vec![0; verify_input.len()])
            .expect("batched verify forward");
        // Per-row next greedy token (argmax at the single verify position).
        let next_per_row: Vec<i32> = (0..batch)
            .map(|r| fwd.target_tokens_per_row[r][0])
            .collect();
        // accepted = 0 for every row (no draft proposals); finalize advances
        // each row by 1 and rolls back the (zero) speculative tail.
        let _seed = adapter
            .verify_finalize_batched(&vec![0usize; batch], 1, fwd.captured)
            .expect("batched verify finalize");
        let tok = next_per_row[row];
        emitted.push(tok);
        bonus_per_row = next_per_row;
        if tok == eos {
            break;
        }
    }
    emitted
}

/// Standalone B = 1 analogue of [`batched_greedy_extend_row`] driving the
/// single-row adapter's real verify+finalize loop.
fn b1_greedy_extend(
    adapter: &Gemma4MtpTargetAdapter<'_>,
    seed_bonus: i32,
    eos: i32,
    max_new: usize,
    sampler: &SamplingConfig,
    logprobs: &mlxcel_core::sampling::LogprobsConfig,
) -> Vec<i32> {
    let mut bonus = seed_bonus;
    let mut emitted = vec![seed_bonus];
    if emitted[0] == eos {
        return emitted;
    }
    while emitted.len() < max_new {
        let vout = adapter.verify_forward(&[bonus], sampler, logprobs, 0);
        let next = vout.target_tokens[0];
        let _seed = adapter.verify_finalize(0, 1, vout.captured);
        emitted.push(next);
        bonus = next;
        if next == eos {
            break;
        }
    }
    emitted
}

/// Drive the full prefill + multi-round verify + finalize loop for BOTH rows of
/// a large-length-gap ragged batch and the two standalone B = 1 runs, returning
/// `(batched_short, std_short, batched_long, std_long)`. `eos` is the stop
/// token threaded into every walk.
fn run_ragged_vs_b1(
    short_row: &[i32],
    long_row: &[i32],
    eos: i32,
    max_new: usize,
    layer_type: &str,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let sampler = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();
    let build = || crate::models::gemma4_tests::build_synthetic_wrapper_with_layer(layer_type);

    // ---- Standalone B = 1 ground truth ----
    let w_short = build();
    let a_short = Gemma4MtpTargetAdapter::fallback(&w_short);
    let (b_short, _, _) = a_short
        .prefill_and_seed(
            short_row,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    let std_short = b1_greedy_extend(&a_short, b_short, eos, max_new, &sampler, &logprobs);

    let w_long = build();
    let a_long = Gemma4MtpTargetAdapter::fallback(&w_long);
    let (b_long, _, _) = a_long
        .prefill_and_seed(
            long_row,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    let std_long = b1_greedy_extend(&a_long, b_long, eos, max_new, &sampler, &logprobs);

    // ---- Ragged B = 2: short row (cache consumed by its walk) ----
    let w_batch = build();
    let adapter = Gemma4MtpBatchedTargetAdapter::new(&w_batch, 2);
    let (bonuses, _seed) = adapter
        .prefill_and_seed_batched(&[short_row.to_vec(), long_row.to_vec()], &sampler, &[])
        .expect("ragged prefill")
        .expect("no row is cancelled");
    let batched_short = batched_greedy_extend_row(&adapter, &bonuses, 0, eos, max_new, &sampler);

    // Fresh adapter to extend the long row in isolation.
    let w_batch2 = build();
    let adapter2 = Gemma4MtpBatchedTargetAdapter::new(&w_batch2, 2);
    let (bonuses2, _seed2) = adapter2
        .prefill_and_seed_batched(&[short_row.to_vec(), long_row.to_vec()], &sampler, &[])
        .expect("ragged prefill")
        .expect("no row is cancelled");
    let batched_long = batched_greedy_extend_row(&adapter2, &bonuses2, 1, eos, max_new, &sampler);

    (batched_short, std_short, batched_long, std_long)
}

/// End-to-end MULTI-ROUND greedy parity for the most-left-padded row. A 2-row
/// ragged batch with a large length gap must produce, for the SHORT (most-
/// padded) row, a byte-identical multi-token greedy sequence to that short
/// prompt run alone as B = 1. EOS is a sentinel the synthetic model never emits,
/// so both paths run the full `max_new` rounds — this is the path where the
/// documented failure mode ("verify-round perturbation accumulates and flips the
/// most-padded row's greedy argmax") would surface as a sequence mismatch.
#[test]
fn ragged_end_to_end_greedy_parity_most_padded_row_multiround() {
    let _runtime = crate::initialize_runtime();
    for layer_type in ["sliding_attention", "full_attention"] {
        // Large length gap: short row lp = 5, long row lp = 0.
        let short_row: Vec<i32> = vec![2, 3];
        let long_row: Vec<i32> = vec![4, 5, 6, 7, 2, 3, 1];
        let max_new = 10usize;
        // Sentinel EOS the degenerate fixture never produces, forcing
        // full-length multi-round generation in every walk.
        let eos = -1i32;

        let (batched_short, std_short, batched_long, std_long) =
            run_ragged_vs_b1(&short_row, &long_row, eos, max_new, layer_type);

        eprintln!(
            "E2E multiround [{layer_type}] short: standalone={std_short:?} \
             batched={batched_short:?}; long: standalone={std_long:?} batched={batched_long:?}"
        );

        // Both paths must actually GENERATE multiple tokens (not stop at the
        // seed), otherwise the multi-round parity assertion would be vacuous.
        assert!(
            std_short.len() >= 3,
            "[{layer_type}] short-row multi-round walk must generate >= 3 tokens \
             (got {std_short:?})"
        );
        // The load-bearing assertion: the most-left-padded row's multi-round
        // greedy output is byte-identical batched-vs-standalone every step. The
        // `full_attention` iteration is the one that exercises the unbounded
        // KVCache verify-round left-padding mask (where the prompt padding is
        // resident forever).
        assert_eq!(
            batched_short, std_short,
            "[{layer_type}] SHORT (most-left-padded) row multi-round greedy \
             sequence must be byte-identical to its standalone B = 1 run"
        );
        assert_eq!(
            batched_long, std_long,
            "[{layer_type}] LONG (lp == 0) control row multi-round greedy sequence \
             must match standalone"
        );
    }
}

/// End-to-end EOS-STOP parity for the most-left-padded row: when the short row's
/// standalone greedy decode hits EOS early, the batched ragged most-padded row
/// must stop at the SAME position (not run to the cap emitting pad — the exact
/// "empty + full token budget + no EOS" symptom the real 31B gate caught).
///
/// EOS is set to the token the synthetic model greedily emits first, so the
/// short row's standalone decode is a known 1-token sequence ending in EOS; the
/// ragged most-padded row must reproduce that EOS stop rather than continuing.
#[test]
fn ragged_end_to_end_greedy_parity_most_padded_row_hits_eos() {
    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();
    let short_row: Vec<i32> = vec![2, 3];
    let long_row: Vec<i32> = vec![4, 5, 6, 7, 2, 3, 1];
    let max_new = 12usize;

    // The token the model greedily emits first becomes EOS, so the short row's
    // standalone greedy decode terminates on EOS within budget.
    let w_probe = crate::models::gemma4_tests::build_synthetic_wrapper();
    let a_probe = Gemma4MtpTargetAdapter::fallback(&w_probe);
    let (probe_bonus, _, _) = a_probe
        .prefill_and_seed(
            &short_row,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    let eos = probe_bonus;

    let (batched_short, std_short, batched_long, std_long) =
        run_ragged_vs_b1(&short_row, &long_row, eos, max_new, "sliding_attention");

    eprintln!(
        "E2E eos-stop eos={eos} short: standalone={std_short:?} batched={batched_short:?}; \
         long: standalone={std_long:?} batched={batched_long:?}"
    );

    // The short row's standalone greedy decode must terminate on EOS within
    // budget (a "known sequence ending in EOS"), not run to the cap.
    assert!(
        std_short.last() == Some(&eos) && std_short.len() < max_new,
        "short row standalone greedy must end in EOS within budget (got {std_short:?})"
    );
    assert_eq!(
        batched_short, std_short,
        "SHORT (most-left-padded) row must reproduce the standalone EOS stop, not \
         run to the token cap emitting pad"
    );
    assert_eq!(
        batched_long, std_long,
        "LONG (lp == 0) control row must match standalone EOS behaviour"
    );
}

/// Hidden-state contamination probe — the most sensitive signal, immune to the
/// synthetic fixture's degenerate argmax. After the ragged prefill, run several
/// width-1 verify rounds so the shared cache offset grows past the prompt + its
/// padding, then compare the most-left-padded row's captured verify hidden state
/// against the standalone B = 1 run at the same logical step.
///
/// Note on the tolerance: exact bitwise equality is NOT achievable, because
/// left-padding shifts every real token's *absolute* RoPE position by `lp`. RoPE
/// is relative — `rotate(q, p_q) · rotate(k, p_k)` depends only on `p_q - p_k` —
/// so the attention scores are mathematically identical, but the two absolute
/// rotations round differently in fp, leaving a tiny (~1e-3) residual. A padding
/// *contamination* bug, by contrast, makes the most-padded row attend `lp`
/// spurious padding keys and perturbs the hidden by a LARGE amount (pre-fix this
/// probe saw first-byte divergences, i.e. O(1) relative error). The tolerance
/// below is loose enough to pass the unavoidable RoPE rounding yet far tighter
/// than any contamination, so it is a real proxy for the greedy-parity gate.
/// Runs for both attention families — `full_attention` exercises the unbounded
/// KVCache (padding resident forever) and `sliding_attention` the MTP-buffered
/// RotatingKVCache (padding resident until the buffer compacts).
#[test]
fn ragged_most_padded_row_verify_hidden_has_no_padding_contamination() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();

    // Read the most-padded row (row 0) hidden from a verify capture's
    // `VerifyCaptured.tensors[0]` (`[B, width, hidden]`) as f32 values.
    fn row0_hidden_f32(captured: &VerifyCaptured, width: i32, hidden: i32) -> Vec<f32> {
        let h = captured
            .tensors
            .first()
            .expect("verify capture carries hidden at index 0");
        let row0 = mlxcel_core::slice(h.as_ref().unwrap(), &[0, 0, 0], &[1, width, hidden]);
        let row0_f32 = mlxcel_core::astype(&row0, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&row0_f32);
        let bytes = mlxcel_core::array_to_raw_bytes(&row0_f32);
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    for layer_type in ["sliding_attention", "full_attention"] {
        let build = || crate::models::gemma4_tests::build_synthetic_wrapper_with_layer(layer_type);
        let short_row: Vec<i32> = vec![2, 3];
        let long_row: Vec<i32> = vec![4, 5, 6, 7, 2, 3, 1];
        let hidden_dim = 4i32; // synthetic fixture hidden_size.
        // Walk a few rounds so the SWA cache offset grows past `sliding_window`
        // (= 8) while the MTP rollback buffer (`buffer_size = 32`) keeps the
        // prompt padding RESIDENT and uncompacted — the exact regime the
        // ragged path hits on the real 31B and the one the pre-fix mask logic
        // mis-handled. At this depth BOTH defects bite: the full-attention path
        // (unbounded cache, padding resident forever) and the sliding path
        // (buffered cache, `sliding_offset + l > window` yet padding resident).
        let warmup_rounds = 4usize;

        // ---- Standalone B = 1 short row ----
        let w_short = build();
        let a_short = Gemma4MtpTargetAdapter::fallback(&w_short);
        let (mut b_short, _, _) = a_short
            .prefill_and_seed(
                &short_row,
                &sampler,
                &[],
                &logprobs,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("the prefill is not cancelled");
        for _ in 0..warmup_rounds {
            let vout = a_short.verify_forward(&[b_short], &sampler, &logprobs, 0);
            b_short = vout.target_tokens[0];
            let _ = a_short.verify_finalize(0, 1, vout.captured);
        }
        let std_capture = a_short.verify_forward(&[b_short], &sampler, &logprobs, 0);
        let std_h = row0_hidden_f32(&std_capture.captured, 1, hidden_dim);

        // ---- Ragged B = 2, most-padded row (row 0) ----
        let w_batch = build();
        let adapter = Gemma4MtpBatchedTargetAdapter::new(&w_batch, 2);
        let (bonuses, _seed) = adapter
            .prefill_and_seed_batched(&[short_row.clone(), long_row.clone()], &sampler, &[])
            .expect("ragged prefill")
            .expect("no row is cancelled");
        let mut bonus_per_row = bonuses;
        for _ in 0..warmup_rounds {
            let verify_input: Vec<Vec<i32>> = bonus_per_row.iter().map(|&b| vec![b]).collect();
            let fwd = adapter
                .verify_forward_batched(&verify_input, &sampler, &vec![0; verify_input.len()])
                .expect("batched verify forward");
            bonus_per_row = (0..2).map(|r| fwd.target_tokens_per_row[r][0]).collect();
            let _ = adapter
                .verify_finalize_batched(&[0usize, 0usize], 1, fwd.captured)
                .expect("batched verify finalize");
        }
        let verify_input: Vec<Vec<i32>> = bonus_per_row.iter().map(|&b| vec![b]).collect();
        let batched_capture = adapter
            .verify_forward_batched(&verify_input, &sampler, &vec![0; verify_input.len()])
            .expect("batched verify forward");
        let batched_h = row0_hidden_f32(&batched_capture.captured, 1, hidden_dim);

        // Max relative deviation across the hidden vector.
        let max_rel = std_h
            .iter()
            .zip(&batched_h)
            .map(|(&s, &b)| (s - b).abs() / s.abs().max(1e-3))
            .fold(0.0f32, f32::max);
        eprintln!(
            "[{layer_type}] most-padded-row hidden max_rel_dev={max_rel:.6} std={std_h:?} batched={batched_h:?}"
        );
        // Measured on this fixture at `warmup_rounds = 4`: the pure RoPE-rounding
        // residual (fix applied) is ~1.5e-5, while the pre-fix padding
        // contamination is ~1.6e-4 (sliding, buffered) / ~2.8e-4 (full,
        // unbounded) and grows with depth. An 8e-5 ceiling sits cleanly between
        // them, so this assertion FAILS without the verify-round padding mask and
        // PASSES with it — a real unit proxy for the 31B greedy-parity gate.
        assert!(
            max_rel < 8e-5,
            "[{layer_type}] most-left-padded row verify hidden deviates from the \
             standalone B = 1 run by max_rel={max_rel} — far above the ~1.5e-5 RoPE \
             fp-rounding floor, indicating the row attends resident prompt padding \
             (greedy-parity break)"
        );
    }
}

// ===========================================================================
// Issue #203: divergent-round compaction + exact per-row verify masks
// ===========================================================================

/// `Cache::compact_partial_accept_rows` must move each below-base row's
/// accepted window K/V down to the row's logical valid end and zero the
/// vacated region, for both cache kinds, leaving lockstep rows untouched.
#[test]
fn compact_partial_accept_rows_restores_contiguous_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    use crate::models::gemma4::Cache;
    use mlxcel_core::cache::{KVCache, RotatingKVCache};

    // [B=2, H=1, L, D=1] tensors with distinguishable values: row r slot s
    // holds value 100*r + s.
    let make_kv = |start: i32, len: i32| -> UniquePtr<MlxArray> {
        let mut data = Vec::with_capacity(2 * len as usize);
        for r in 0..2 {
            for s in 0..len {
                data.push((100 * r + start + s) as f32);
            }
        }
        mlxcel_core::from_slice_f32(&data, &[2, 1, len, 1])
    };

    let caches: Vec<Cache> = vec![
        Cache::Standard(KVCache::new()),
        Cache::Rotating(RotatingKVCache::new(64)),
    ];
    for mut cache in caches {
        {
            let iface = cache.as_interface();
            // Prefix: positions [0, 4). Window: positions [4, 7).
            let _ = iface.update_and_fetch(make_kv(0, 4), make_kv(0, 4));
            let _ = iface.update_and_fetch(make_kv(4, 3), make_kv(4, 3));
        }
        assert_eq!(cache.offset(), 7);

        // Row 0 is lockstep (ve == o_pre == 4, accepted 2); row 1 carries a
        // two-slot hole (ve = 2, accepted 0). o_post = max(4+3, 2+1) = 7.
        cache
            .compact_partial_accept_rows(&[4, 2], &[2, 0], 3)
            .expect("compaction must succeed");

        let keys = match &cache {
            Cache::Standard(c) => c.keys.as_ref().unwrap(),
            Cache::Rotating(c) => c.keys.as_ref().unwrap(),
        };
        let cell = |r: i32, s: i32| -> f32 {
            mlxcel_core::item_f32(&mlxcel_core::slice(
                keys,
                &[r, 0, s, 0],
                &[r + 1, 1, s + 1, 1],
            ))
        };
        // Row 0 untouched: 0..7 contiguous.
        for s in 0..7 {
            assert_eq!(cell(0, s), s as f32, "row 0 slot {s} must be untouched");
        }
        // Row 1: prefix [0, 2) untouched, accepted window token moved from
        // slot 4 (value 104) to slot 2, vacated [3, 7) zeroed.
        assert_eq!(cell(1, 0), 100.0);
        assert_eq!(cell(1, 1), 101.0);
        assert_eq!(cell(1, 2), 104.0, "accepted window token must move to ve");
        for s in 3..7 {
            assert_eq!(cell(1, s), 0.0, "row 1 slot {s} must be zeroed");
        }
    }
}

/// The adapter-side slab compaction must mirror the cache compaction and
/// crop the slab to `o_post` for the drafter's contiguous-prefix contract.
#[test]
fn compact_shared_kv_batched_compacts_and_crops() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();

    // [B=2, H=1, L=7, D=1]; row r slot s = 100*r + s. o_pre=4 (width 3).
    let mut data = Vec::new();
    for r in 0..2 {
        for s in 0..7 {
            data.push((100 * r + s) as f32);
        }
    }
    let slab = mlxcel_core::from_slice_f32(&data, &[2, 1, 7, 1]);

    // Row 0: ve=4 lockstep, accepted 1 (keeps slots 4..6). Row 1: ve=2,
    // accepted 0 (moves slot 4 -> 2). o_post = max(4+2, 2+1) = 6.
    let out = Gemma4MtpBatchedTargetAdapter::compact_shared_kv_batched(
        vec![slab],
        &[4, 2],
        &[1, 0],
        4,
        6,
    )
    .expect("slab compaction must succeed");
    assert_eq!(out.len(), 1);
    let slab = &out[0];
    assert_eq!(
        mlxcel_core::array_shape(slab.as_ref().unwrap()),
        vec![2, 1, 6, 1],
        "slab must be cropped to o_post"
    );
    let cell = |r: i32, s: i32| -> f32 {
        mlxcel_core::item_f32(&mlxcel_core::slice(
            slab.as_ref().unwrap(),
            &[r, 0, s, 0],
            &[r + 1, 1, s + 1, 1],
        ))
    };
    // Row 0: contiguous 0..6 (zeroing beyond ve+n=6 is outside the crop).
    for s in 0..6 {
        assert_eq!(cell(0, s), s as f32, "row 0 slot {s}");
    }
    // Row 1: [100, 101, 104(moved), 0, 0, 0].
    let expected = [100.0, 101.0, 104.0, 0.0, 0.0, 0.0];
    for (s, &want) in expected.iter().enumerate() {
        assert_eq!(cell(1, s as i32), want, "row 1 slot {s}");
    }
}

/// Overlapping compaction move (`ve + accepted + 1 > o_pre`): the source
/// window range overlaps the destination, which corrupts the move if the
/// source slice is not materialized before `slice_update` (buffer donation).
/// Regression test for the first real-model #203 gate failure signature.
#[test]
fn compact_partial_accept_rows_handles_overlapping_move() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    use crate::models::gemma4::Cache;
    use mlxcel_core::cache::{KVCache, RotatingKVCache};

    let make_kv = |start: i32, len: i32| -> UniquePtr<MlxArray> {
        let mut data = Vec::with_capacity(2 * len as usize);
        for r in 0..2 {
            for s in 0..len {
                data.push((100 * r + start + s) as f32);
            }
        }
        mlxcel_core::from_slice_f32(&data, &[2, 1, len, 1])
    };

    let caches: Vec<Cache> = vec![
        Cache::Standard(KVCache::new()),
        Cache::Rotating(RotatingKVCache::new(64)),
    ];
    for mut cache in caches {
        {
            let iface = cache.as_interface();
            let _ = iface.update_and_fetch(make_kv(0, 4), make_kv(0, 4));
            let _ = iface.update_and_fetch(make_kv(4, 3), make_kv(4, 3));
        }
        // Row 0 lockstep (ve=4, accepted 2); row 1 has a one-slot hole
        // (ve=3) and accepts the full window head (accepted 2, n=3), so the
        // move [4, 7) -> [3, 6) overlaps slots [4, 6).
        cache
            .compact_partial_accept_rows(&[4, 3], &[2, 2], 3)
            .expect("overlapping compaction must succeed");

        let keys = match &cache {
            Cache::Standard(c) => c.keys.as_ref().unwrap(),
            Cache::Rotating(c) => c.keys.as_ref().unwrap(),
        };
        let cell = |r: i32, s: i32| -> f32 {
            mlxcel_core::item_f32(&mlxcel_core::slice(
                keys,
                &[r, 0, s, 0],
                &[r + 1, 1, s + 1, 1],
            ))
        };
        for s in 0..7 {
            assert_eq!(cell(0, s), s as f32, "row 0 slot {s} must be untouched");
        }
        // Row 1: [100, 101, 102, 104, 105, 106, 0]; the overlapping move
        // must read the pre-move values, not its own partial output.
        let expected = [100.0, 101.0, 102.0, 104.0, 105.0, 106.0, 0.0];
        for (s, &want) in expected.iter().enumerate() {
            assert_eq!(
                cell(1, s as i32),
                want,
                "row 1 slot {s}: overlapping move must be alias-safe"
            );
        }
    }
}

/// DECISIVE divergent-geometry parity probe (issue #203): force a divergent
/// accept round on a 2-row equal-length batch, then compare the HOLED row's
/// next verify-round hidden state bitwise against a B = 1 replay of the same
/// token history through the same batched adapter code (batch_size = 1, so
/// kernels and code paths match and only the geometry differs).
///
/// The B = 1 replay's cache is the exact contiguous layout; the holed row
/// carries a stale gap, per-row RoPE offsets, the divergent mask, and the
/// finalize-side compaction. If the #203 machinery is exact, the hidden
/// states (fp32 fixture) must agree to the last bit.
#[test]
fn divergent_round_hidden_matches_b1_replay() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig::greedy();

    for layer_type in ["full_attention", "sliding_attention"] {
        let build = || crate::models::gemma4_tests::build_synthetic_wrapper_with_layer(layer_type);
        let prompt: Vec<i32> = vec![2, 3, 4];
        let drafts = [5_i32, 6];

        // ---- Batched B = 2 with a forced divergent round ----
        let w_batch = build();
        let adapter = Gemma4MtpBatchedTargetAdapter::new(&w_batch, 2);
        let (bonuses, _seed) = adapter
            .prefill_and_seed_batched(&[prompt.clone(), prompt.clone()], &sampler, &[])
            .expect("equal-length batched prefill")
            .expect("no row is cancelled");

        // Round 1 (uniform): width-3 windows [bonus, d0, d1] per row.
        let win1: Vec<Vec<i32>> = bonuses
            .iter()
            .map(|&b| vec![b, drafts[0], drafts[1]])
            .collect();
        let fwd1 = adapter
            .verify_forward_batched(&win1, &sampler, &vec![0; win1.len()])
            .expect("round-1 verify");
        // Row 0's real next bonus (accept 0 -> target argmax at window pos 0);
        // row 1 accepts both drafts (accept 2 -> bonus from window pos 2).
        let t0 = fwd1.target_tokens_per_row[0][0];
        let t1 = fwd1.target_tokens_per_row[1][2];
        let _ = adapter
            .verify_finalize_batched(&[0, 2], 3, fwd1.captured)
            .expect("divergent finalize");

        // Round 2 (divergent geometry: row 0 ve=4 vs o_pre=6).
        let fwd2 = adapter
            .verify_forward_batched(&[vec![t0], vec![t1]], &sampler, &[0, 0])
            .expect("round-2 verify");
        let batched_hidden = &fwd2.captured.tensors[0];
        let shape = mlxcel_core::array_shape(batched_hidden.as_ref().unwrap());
        let hidden_dim = shape[2];
        let batched_row0 = mlxcel_core::slice(
            batched_hidden.as_ref().unwrap(),
            &[0, 0, 0],
            &[1, 1, hidden_dim],
        );

        // ---- B = 1 replay of row 0's exact history through the SAME
        //      batched-adapter code (batch_size = 1: no holes ever) ----
        let w_ref = build();
        let ref_adapter = Gemma4MtpBatchedTargetAdapter::new(&w_ref, 1);
        let (ref_bonuses, _seed) = ref_adapter
            .prefill_and_seed_batched(std::slice::from_ref(&prompt), &sampler, &[])
            .expect("B=1 replay prefill")
            .expect("no row is cancelled");
        assert_eq!(
            ref_bonuses[0], bonuses[0],
            "[{layer_type}] B=1 replay prefill bonus must match the batched row 0 bonus"
        );
        let ref_fwd1 = ref_adapter
            .verify_forward_batched(
                &[vec![ref_bonuses[0], drafts[0], drafts[1]]],
                &sampler,
                &[0],
            )
            .expect("B=1 replay round-1 verify");
        assert_eq!(
            ref_fwd1.target_tokens_per_row[0][0], t0,
            "[{layer_type}] B=1 replay round-1 argmax must match the batched row 0 argmax"
        );
        let _ = ref_adapter
            .verify_finalize_batched(&[0], 3, ref_fwd1.captured)
            .expect("B=1 replay finalize");
        let ref_fwd2 = ref_adapter
            .verify_forward_batched(&[vec![t0]], &sampler, &[0])
            .expect("B=1 replay round-2 verify");
        let ref_hidden = &ref_fwd2.captured.tensors[0];
        let ref_row0 = mlxcel_core::slice(
            ref_hidden.as_ref().unwrap(),
            &[0, 0, 0],
            &[1, 1, hidden_dim],
        );

        // ---- Bitwise comparison (fp32 fixture: exact equality expected) ----
        let to_vec = |arr: &MlxArray| -> Vec<f32> {
            let arr = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
            mlxcel_core::eval(&arr);
            mlxcel_core::array_to_raw_bytes(&arr)
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let got = to_vec(batched_row0.as_ref().unwrap());
        let want = to_vec(ref_row0.as_ref().unwrap());
        let n_diff = got
            .iter()
            .zip(&want)
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        if cfg!(any(feature = "cuda", feature = "rocm")) {
            // On CUDA (and ROCm, one ulp off on gfx1151) the batched and B=1
            // forwards are no longer bitwise
            // identical: since MLX #3704 (rope without copy, pin e9463bb) RoPE
            // preserves the input layout instead of canonicalizing it with a
            // copy, so downstream GEMM/SDPA kernels can see different strides
            // for the batched row than for the B=1 replay and pick different
            // reduction orders. The forwards remain numerically equivalent;
            // assert a tight fp32 tolerance instead of bit equality.
            assert!(
                max_abs <= 2e-3,
                "[{layer_type}] divergent-round hidden for the holed row deviates from \
                 the B=1 replay beyond fp32 reduction-order noise: {n_diff}/{} cells \
                 differ, max_abs={max_abs:e} (got[..4]={:?} want[..4]={:?})",
                got.len(),
                &got[..4.min(got.len())],
                &want[..4.min(want.len())]
            );
        } else {
            assert_eq!(
                n_diff,
                0,
                "[{layer_type}] divergent-round hidden for the holed row deviates from \
                 the B=1 replay: {n_diff}/{} cells differ, max_abs={max_abs:e} \
                 (got[..4]={:?} want[..4]={:?})",
                got.len(),
                &got[..4.min(got.len())],
                &want[..4.min(want.len())]
            );
        }
        // Argmax must agree too (cheap end check).
        assert_eq!(
            fwd2.target_tokens_per_row[0][0], ref_fwd2.target_tokens_per_row[0][0],
            "[{layer_type}] divergent-round argmax must match the B=1 replay"
        );
        eprintln!(
            "[{layer_type}] divergent-round hidden matches B=1 replay \
             (n_diff={n_diff}, max_abs={max_abs:e})"
        );
    }
}

/// `build_divergent_verify_mask` (full-attention family, `window == None`):
/// per-row leading padding `[0, lp)`, history `[lp, ve)`, the stale gap
/// `[ve, offset)`, and the causal window prefix must come out exactly.
#[test]
fn divergent_verify_mask_full_family_blocks_padding_gap_and_future() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    use crate::models::gemma4::build_divergent_verify_mask;

    let mask = build_divergent_verify_mask(2, 6, &[6, 4], &[0, 1], None);
    assert_eq!(mlxcel_core::array_shape(&mask), vec![2, 1, 2, 8]);
    let cell = |b: i32, q: i32, k: i32| -> f32 {
        mlxcel_core::item_f32(&mlxcel_core::slice(
            &mask,
            &[b, 0, q, k],
            &[b + 1, 1, q + 1, k + 1],
        ))
    };
    let visible = |b: i32, q: i32, k: i32| cell(b, q, k) == 0.0;
    for q in 0..2 {
        for k in 0..8 {
            assert_eq!(
                visible(0, q, k),
                k <= 6 + q,
                "row 0 q={q} k={k}: expected plain causal"
            );
        }
    }
    for q in 0..2 {
        for k in 0..8 {
            let expected = match k {
                0 => false,
                1..=3 => true,
                4 | 5 => false,
                _ => (k - 6) <= q,
            };
            assert_eq!(
                visible(1, q, k),
                expected,
                "row 1 q={q} k={k}: divergent mask mismatch"
            );
        }
    }
}

/// Sliding family (`window == Some`): the band must be evaluated at each
/// row's LOGICAL positions, not the shared physical columns.
#[test]
fn divergent_verify_mask_sliding_band_uses_logical_positions() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    use crate::models::gemma4::build_divergent_verify_mask;

    let mask = build_divergent_verify_mask(2, 6, &[6, 4], &[0, 0], Some(4));
    let cell = |b: i32, q: i32, k: i32| -> f32 {
        mlxcel_core::item_f32(&mlxcel_core::slice(
            &mask,
            &[b, 0, q, k],
            &[b + 1, 1, q + 1, k + 1],
        ))
    };
    let visible = |b: i32, q: i32, k: i32| cell(b, q, k) == 0.0;
    let expected_row1_q1 = [false, false, true, true, false, false, true, true];
    for (k, &expected) in expected_row1_q1.iter().enumerate() {
        assert_eq!(
            visible(1, 1, k as i32),
            expected,
            "row 1 q=1 k={k}: sliding band must use logical positions"
        );
    }
    let expected_row0_q1 = [false, false, false, false, true, true, true, true];
    for (k, &expected) in expected_row0_q1.iter().enumerate() {
        assert_eq!(
            visible(0, 1, k as i32),
            expected,
            "row 0 q=1 k={k}: lockstep row must keep the plain windowed mask"
        );
    }
}

// ===========================================================================
// Issue #891 regression: MTP verify path must not panic in trim_mask_to_keys
// ===========================================================================

/// Regression for the #891 DoS: a K >= 2 MTP verify round on a buffered sliding
/// `RotatingKVCache` whose live length has reached the sliding window must NOT
/// panic in `trim_mask_to_keys`.
///
/// The buffered MTP cache (`buffer_size > 0`) returns `sliding_live_len +
/// query_len` uncompacted keys, which exceed the window-capped
/// `create_sliding_window_prefill_mask` axis once the live length reaches the
/// window. Pre-#885 this discarded the too-short mask and fell back to
/// `causal_attention` with the layer window (correct for the chronological
/// buffered layout); #891 turned that discard into a `panic!`, crashing the
/// server worker on this legitimate path.
#[test]
fn mtp_multi_token_verify_at_window_does_not_panic() {
    let _runtime = crate::initialize_runtime();
    let sampler = SamplingConfig::greedy();
    let logprobs = mlxcel_core::sampling::LogprobsConfig::default();
    let w = crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("sliding_attention");
    let a = Gemma4MtpTargetAdapter::fallback(&w);
    let prompt: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 1]; // len 8 == sliding_window
    let (bonus, _seed, _lp) = a
        .prefill_and_seed(
            &prompt,
            &sampler,
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    // K = 2 verify block => query_len == 2 > 1, buffered sliding cache at
    // live_len == window: the too-short mask must be discarded, not a panic.
    let vout = a.verify_forward(&[bonus, 0], &sampler, &logprobs, 0);
    assert_eq!(
        vout.target_tokens.len(),
        2,
        "K=2 verify must yield 2 per-position tokens"
    );
}

#[test]
fn mtp_prefill_chunks_match_classic_last_logits_and_capture_final_seed() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    use mlxcel_core::generate::LanguageModel;
    let _runtime = crate::initialize_runtime();
    for chunk_size in [2, 3, 5] {
        let classic =
            crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");
        let mtp = crate::models::gemma4_tests::build_synthetic_wrapper_with_layer("full_attention");
        let prompt = [2, 5, 1, 7, 3, 6, 4];
        let mut chunks = prompt.chunks(chunk_size).peekable();
        let mut sinks = Gemma4SpeculativeSinks::with_hidden_and_shared_kv();
        while let Some(chunk) = chunks.next() {
            let input = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
            let expected = classic.forward_last_logits(&input, &mut [], None, chunk.len() - 1);
            let capture = chunks.peek().is_none().then_some(&mut sinks);
            let actual = mtp.prefill_mtp_chunk(&input, None, capture);
            assert_eq!(
                mlxcel_core::array_to_raw_bytes(&actual),
                mlxcel_core::array_to_raw_bytes(&expected)
            );
        }
        assert_eq!(mtp.sequence_kv_offset(None), prompt.len() as i32);
        let hidden = sinks.hidden_sink.unwrap().pop().unwrap();
        assert_eq!(
            mlxcel_core::array_shape(&hidden)[1],
            ((prompt.len() - 1) % chunk_size + 1) as i32
        );
        assert!(!sinks.shared_kv_sink.unwrap().is_empty());
    }
}

/// #2160: the row-wise MTP prefill reproduces the classic scheduler's
/// partition: the history-boundary segment in chunks that end on the
/// boundary (#3045), then chunks from the boundary, with no split when the
/// boundary is outside the suffix.
#[test]
fn mtp_prefill_ranges_mirror_classic_history_boundary_split() {
    assert_eq!(mtp_prefill_ranges(0, 40, 512, None), vec![0..40]);
    assert_eq!(
        mtp_prefill_ranges(0, 40, 512, Some(34)),
        vec![0..34, 34..40]
    );
    // The segment is chunked up to the boundary; the suffix chunks start at
    // the boundary.
    assert_eq!(
        mtp_prefill_ranges(0, 1300, 512, Some(700)),
        vec![0..512, 512..700, 700..1212, 1212..1300]
    );
    // An adopted prefix already past the boundary, or a boundary covering the
    // whole prompt, splits nothing.
    assert_eq!(mtp_prefill_ranges(36, 40, 512, Some(34)), vec![36..40]);
    assert_eq!(mtp_prefill_ranges(0, 40, 512, Some(40)), vec![0..40]);
    assert_eq!(
        mtp_prefill_ranges(10, 40, 0, Some(20)),
        vec![10..20, 20..40]
    );
    assert_eq!(
        mtp_prefill_ranges(0, 1100, 512, None),
        vec![0..512, 512..1024, 1024..1100]
    );
}

/// #3052: the mirror takes the classic chunk with its short-tail merge
/// decision, so a prompt whose classic plan folds its stub tail is forwarded
/// in the same pieces here. The hold on PR #3762 was exactly this split: a
/// 2100-token prompt was `[0..2100]` classic and `[0..2048, 2048..2100]` in
/// the burst.
#[test]
fn mtp_prefill_ranges_mirror_the_classic_short_tail_merge() {
    use mlxcel_core::hardware::GpuBackendKind;
    use mlxcel_core::prefill_plan::{DEFAULT_PREFILL_CHUNK, PrefillChunk};
    let merging = PrefillChunk::decide_on(DEFAULT_PREFILL_CHUNK, false, GpuBackendKind::Metal);
    assert_eq!(mtp_prefill_ranges(0, 2100, merging, None), vec![0..2100]);
    assert_eq!(
        mtp_prefill_ranges(0, 4548, merging, None),
        vec![0..2048, 2048..4548]
    );
    // A snapshot boundary still ends its piece, and an adopted prefix moves
    // the grid the tail is measured on.
    assert_eq!(
        mtp_prefill_ranges(0, 5200, merging, Some(2800)),
        vec![0..2048, 2048..2800, 2800..5200]
    );
    assert_eq!(
        mtp_prefill_ranges(100, 4648, merging, None),
        vec![100..2148, 2148..4648]
    );
    // The plain chunk of every other backend and of an explicit size.
    for plain in [
        PrefillChunk::decide_on(DEFAULT_PREFILL_CHUNK, false, GpuBackendKind::Cuda),
        PrefillChunk::decide_on(DEFAULT_PREFILL_CHUNK, true, GpuBackendKind::Metal),
        PrefillChunk::fixed(DEFAULT_PREFILL_CHUNK),
    ] {
        assert_eq!(
            mtp_prefill_ranges(0, 4548, plain, None),
            vec![0..2048, 2048..4096, 4096..4548]
        );
    }
}
