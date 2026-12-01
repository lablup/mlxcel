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

use std::collections::HashSet;

use mlxcel_core::cache::{
    CachePool, PagedKvLayout, SequenceId, SequenceStateBackend, SequenceStateLayout,
};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::layers::KVCache;
use mlxcel_core::{MlxArray, UniquePtr};

pub(crate) fn assert_batched_decode_matches_sequential<M: LanguageModel>(
    model: &M,
    prompts: &[&[i32]],
    next_tokens: &[i32],
    tol: f64,
) {
    validate_rows(prompts, next_tokens);
    let expected = sequential_decode(model, prompts, next_tokens, None);
    let (actual, caches, before) = batched_decode(model, prompts, next_tokens, None);
    assert_rows_close(&actual, &expected, tol);
    assert_cache_advance(model.sequence_state_layout().backend, &caches, &before);
}

pub(crate) fn assert_single_row_batch_is_single_sequence_forward<M: LanguageModel>(
    model: &M,
    prompt: &[i32],
    next_token: i32,
) {
    let expected = sequential_decode(model, &[prompt], &[next_token], None);
    let (actual, caches, before) = batched_decode(model, &[prompt], &[next_token], None);
    assert_rows_close(&actual, &expected, 0.0);
    assert_cache_advance(model.sequence_state_layout().backend, &caches, &before);
}

pub(crate) fn assert_empty_batch_returns_empty_logits<M: LanguageModel>(model: &M) {
    let input = mlxcel_core::from_slice_i32(&[], &[0, 1]);
    let mut caches: Vec<&mut [KVCache]> = Vec::new();
    let logits = model.forward_batched(&input, &mut caches, None);
    assert_eq!(mlxcel_core::array_shape(&logits), vec![0, 1, 1]);
}

#[allow(dead_code)]
pub(crate) fn assert_batched_decode_matches_sequential_with_ids<M: LanguageModel>(
    model: &M,
    prompts: &[&[i32]],
    next_tokens: &[i32],
    tol: f64,
) {
    validate_rows(prompts, next_tokens);
    let expected_ids = sequence_ids(10_000, prompts.len());
    let actual_ids = sequence_ids(20_000, prompts.len());
    let expected = sequential_decode(model, prompts, next_tokens, Some(&expected_ids));
    let (actual, caches, before) = batched_decode(model, prompts, next_tokens, Some(&actual_ids));
    assert_rows_close(&actual, &expected, tol);
    assert_cache_advance(model.sequence_state_layout().backend, &caches, &before);
    release_ids(model, &expected_ids);
    release_ids(model, &actual_ids);
}

#[allow(dead_code)]
pub(crate) fn assert_single_row_batch_is_single_sequence_forward_with_ids<M: LanguageModel>(
    model: &M,
    prompt: &[i32],
    next_token: i32,
) {
    let expected_ids = sequence_ids(30_000, 1);
    let actual_ids = sequence_ids(40_000, 1);
    let expected = sequential_decode(model, &[prompt], &[next_token], Some(&expected_ids));
    let (actual, caches, before) =
        batched_decode(model, &[prompt], &[next_token], Some(&actual_ids));
    assert_rows_close(&actual, &expected, 0.0);
    assert_cache_advance(model.sequence_state_layout().backend, &caches, &before);
    release_ids(model, &expected_ids);
    release_ids(model, &actual_ids);
}

fn validate_rows(prompts: &[&[i32]], next_tokens: &[i32]) {
    assert!(
        prompts.len() >= 2,
        "batched decode comparison needs at least two rows"
    );
    assert_eq!(prompts.len(), next_tokens.len());
    assert!(prompts.iter().all(|prompt| !prompt.is_empty()));
    if prompts.len() > 1 {
        let lengths: HashSet<usize> = prompts.iter().map(|prompt| prompt.len()).collect();
        assert_eq!(
            lengths.len(),
            prompts.len(),
            "prompts must have pairwise distinct lengths"
        );
    }
}

#[allow(dead_code)]
fn sequence_ids(base: u64, rows: usize) -> Vec<SequenceId> {
    (0..rows)
        .map(|row| SequenceId::from_raw(base + row as u64))
        .collect()
}

#[allow(dead_code)]
fn release_ids<M: LanguageModel>(model: &M, ids: &[SequenceId]) {
    for &id in ids {
        model.release_sequence_state_by_id(id);
    }
}

fn prefill<M: LanguageModel>(
    model: &M,
    prompt: &[i32],
    seq_id: Option<SequenceId>,
) -> Vec<KVCache> {
    if let Some(id) = seq_id {
        model.prepare_sequence_state(id);
    }
    let mut caches = model.make_caches();
    let input = mlxcel_core::from_slice_i32(prompt, &[1, prompt.len() as i32]);
    let logits = model.forward_with_sequence_id(&input, seq_id, &mut caches, None);
    mlxcel_core::eval(&logits);
    caches
}

fn sequential_decode<M: LanguageModel>(
    model: &M,
    prompts: &[&[i32]],
    next_tokens: &[i32],
    seq_ids: Option<&[SequenceId]>,
) -> Vec<UniquePtr<MlxArray>> {
    prompts
        .iter()
        .zip(next_tokens)
        .enumerate()
        .map(|(row, (prompt, &token))| {
            let seq_id = seq_ids.map(|ids| ids[row]);
            let mut caches = prefill(model, prompt, seq_id);
            let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
            let logits = model.forward_with_sequence_id(&input, seq_id, &mut caches, None);
            mlxcel_core::eval(&logits);
            logits
        })
        .collect()
}

fn batched_decode<M: LanguageModel>(
    model: &M,
    prompts: &[&[i32]],
    next_tokens: &[i32],
    seq_ids: Option<&[SequenceId]>,
) -> (UniquePtr<MlxArray>, Vec<Vec<KVCache>>, Vec<Vec<i32>>) {
    let mut caches: Vec<Vec<KVCache>> = prompts
        .iter()
        .enumerate()
        .map(|(row, prompt)| prefill(model, prompt, seq_ids.map(|ids| ids[row])))
        .collect();
    let before = caches
        .iter()
        .map(|layers| layers.iter().map(|cache| cache.offset).collect())
        .collect();
    let input = mlxcel_core::from_slice_i32(next_tokens, &[prompts.len() as i32, 1]);
    let logits = {
        let mut rows: Vec<&mut [KVCache]> = caches.iter_mut().map(Vec::as_mut_slice).collect();
        model.forward_batched_with_ids(&input, seq_ids, &mut rows, None)
    };
    mlxcel_core::eval(&logits);
    (logits, caches, before)
}

fn assert_rows_close(actual: &MlxArray, expected: &[UniquePtr<MlxArray>], tol: f64) {
    let shape = mlxcel_core::array_shape(actual);
    assert_eq!(shape.len(), 3);
    assert_eq!(shape[0], expected.len() as i32);
    assert_eq!(shape[1], 1);
    for (row, expected) in expected.iter().enumerate() {
        let actual_row =
            mlxcel_core::slice(actual, &[row as i32, 0, 0], &[row as i32 + 1, 1, shape[2]]);
        let close = mlxcel_core::allclose(&actual_row, expected, tol, tol);
        let actual_values = mlxcel_core::utils::array_to_vec_f32(&actual_row);
        let expected_values = mlxcel_core::utils::array_to_vec_f32(expected);
        let max_abs = actual_values
            .iter()
            .zip(&expected_values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_rel = actual_values
            .iter()
            .zip(&expected_values)
            .map(|(a, b)| (a - b).abs() / b.abs().max(f32::EPSILON))
            .fold(0.0_f32, f32::max);
        assert!(
            mlxcel_core::item_bool(&close),
            "row {row} differs beyond {tol}: max_abs={max_abs}, max_rel={max_rel}"
        );
    }
}

fn assert_cache_advance(
    backend: SequenceStateBackend,
    caches: &[Vec<KVCache>],
    before: &[Vec<i32>],
) {
    // Model-owned families expose compatibility placeholders, not their live
    // state. Their model-specific tests must check internal offsets instead.
    if backend.keeps_state_outside_kv_slice() {
        return;
    }
    for (row, (layers, offsets)) in caches.iter().zip(before).enumerate() {
        for (layer, (cache, &offset)) in layers.iter().zip(offsets).enumerate() {
            assert_eq!(
                cache.offset,
                offset + 1,
                "row {row} layer {layer} did not advance once"
            );
        }
    }
}

/// Exercise isolated and batched decode across different cache wrap/pooling positions.
pub(crate) fn assert_model_owned_multistep<M: LanguageModel>(make: impl Fn() -> M) {
    assert_model_owned_multistep_impl(make, [2, 7, 19], None, true, true);
}

/// Qwen 3.5 retains its established unidentified multi-row fallback while
/// identified rows use native model-owned decode.
pub(crate) fn assert_model_owned_multistep_allowing_no_ids<M: LanguageModel>(
    make: impl Fn() -> M,
    expected_paged_lengths: &[usize],
) {
    assert_model_owned_multistep_impl(make, [2, 7, 19], Some(expected_paged_lengths), false, true);
}

pub(crate) fn assert_model_owned_multistep_with_lengths<M: LanguageModel>(
    make: impl Fn() -> M,
    lengths: [i32; 3],
) {
    assert_model_owned_multistep_impl(make, lengths, None, true, true);
}

/// Hybrid recurrent slots have no growing KV allocation and stay at zero.
pub(crate) fn assert_model_owned_multistep_with_paged_lengths<M: LanguageModel>(
    make: impl Fn() -> M,
    expected_paged_lengths: &[usize],
) {
    assert_model_owned_multistep_impl(make, [2, 7, 19], Some(expected_paged_lengths), true, true);
}

/// Variant for families whose scalar sequence path requires scheduler
/// preparation even at B=1.
pub(crate) fn assert_model_owned_multistep_with_paged_lengths_prepared_b1<M: LanguageModel>(
    make: impl Fn() -> M,
    expected_paged_lengths: &[usize],
) {
    assert_model_owned_multistep_impl(make, [2, 7, 19], Some(expected_paged_lengths), true, false);
}

/// Variant for model-owned families whose identified B=1 path requires the
/// caller to prepare the sequence first rather than creating it lazily.
#[allow(dead_code)]
pub(crate) fn assert_strict_model_owned_multistep_with_paged_lengths<M: LanguageModel>(
    make: impl Fn() -> M,
    expected_paged_lengths: &[usize],
) {
    assert_model_owned_multistep_with_paged_lengths_prepared_b1(make, expected_paged_lengths);
}

/// Exercise all-fresh and mixed initialized recurrent rows, including the
/// native -> identified B=1 -> native transition used by dynamic batches.
pub(crate) fn assert_model_owned_fresh_mixed_and_transition<M: LanguageModel>(
    make: impl Fn() -> M,
) {
    assert_model_owned_fresh_and_mixed(make);
}

fn assert_model_owned_multistep_impl<M: LanguageModel>(
    make: impl Fn() -> M,
    lengths: [i32; 3],
    expected_paged_lengths: Option<&[usize]>,
    require_ids: bool,
    b1_lazy: bool,
) {
    let prompts: Vec<Vec<i32>> = lengths
        .into_iter()
        .map(|n| (0..n).map(|i| i % 7).collect())
        .collect();
    let refs: Vec<&[i32]> = prompts.iter().map(Vec::as_slice).collect();
    let model = make();
    assert!(model.supports_batching());
    assert_eq!(
        model.batched_decode_kind(),
        mlxcel_core::generate::BatchedDecodeKind::Native
    );
    // Model-owned, or scheduler-owned behind the pooled test driver: either
    // way the `KVCache` slice is a placeholder.
    assert!(
        model
            .sequence_state_layout()
            .backend
            .keeps_state_outside_kv_slice()
    );
    assert_model_owned_paged_sync(&model, expected_paged_lengths);
    assert_model_owned_validation_is_atomic(&make, b1_lazy);
    let input = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
    let mut a = model.make_caches();
    let mut b = model.make_caches();
    let no_ids = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        model.forward_batched_with_ids(&input, None, &mut [&mut a, &mut b], None)
    }));
    assert_eq!(
        no_ids.is_err(),
        require_ids,
        "model-owned multi-row sequence-id policy changed"
    );
    assert_batched_decode_matches_sequential_with_ids(&model, &refs, &[2, 3, 4], 1e-5);
    assert_single_row_batch_is_single_sequence_forward_with_ids(&model, &prompts[0], 2);
    assert_empty_batch_returns_empty_logits(&model);
    for batched in [false, true] {
        let model = make();
        let solo: Vec<_> = (0..3).map(|_| make()).collect();
        let ids = sequence_ids(90_000, 3);
        let mut caches: Vec<_> = prompts
            .iter()
            .zip(&ids)
            .map(|(p, id)| prefill(&model, p, Some(*id)))
            .collect();
        let mut solo_caches: Vec<_> = solo
            .iter()
            .zip(&prompts)
            .zip(&ids)
            .map(|((m, p), id)| prefill(m, p, Some(*id)))
            .collect();
        for step in 0..6 {
            // Fallback cache initialization and admission of another sequence must not reset live rows.
            let _ = model.make_caches();
            let newcomer = SequenceId::from_raw(99_000 + step);
            model.prepare_sequence_state(newcomer);
            let input = mlxcel_core::from_slice_i32(&[1, 2], &[1, 2]);
            let _ = model.forward_with_sequence_id(&input, Some(newcomer), &mut [], None);
            model.release_sequence_state_by_id(newcomer);
            let tokens: Vec<_> = (0..3).map(|i| ((step + i) % 7) as i32).collect();
            let expected: Vec<_> = solo
                .iter()
                .zip(&ids)
                .zip(&mut solo_caches)
                .zip(&tokens)
                .map(|(((m, id), c), token)| {
                    let input = mlxcel_core::from_slice_i32(&[*token], &[1, 1]);
                    m.forward_with_sequence_id(&input, Some(*id), c, None)
                })
                .collect();
            if batched {
                let input = mlxcel_core::from_slice_i32(&tokens, &[3, 1]);
                let mut rows: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
                let actual = model.forward_batched_with_ids(&input, Some(&ids), &mut rows, None);
                assert_rows_absolute(
                    &format!("batched multistep step {step}"),
                    &actual,
                    &expected,
                    1e-5,
                );
            } else {
                for row in [2, 0, 1] {
                    let input = mlxcel_core::from_slice_i32(&[tokens[row]], &[1, 1]);
                    let actual = model.forward_with_sequence_id(
                        &input,
                        Some(ids[row]),
                        &mut caches[row],
                        None,
                    );
                    assert_rows_absolute(
                        &format!("solo multistep step {step}"),
                        &actual,
                        &[mlxcel_core::copy(&expected[row])],
                        1e-5,
                    );
                }
            }
        }
        release_ids(&model, &ids);
    }
}

/// Exercise native decoding when every recurrent row is fresh and when only
/// one row has initialized recurrence/attention state. The latter must choose
/// the scalar fallback before any shared layer mutates either row. A B=1 call
/// between native steps also pins native -> scalar -> native transitions.
///
/// Every forward is evaluated before the next reference is built. The
/// recurrent caches are written lazily, so a hand-rolled copy that drops the
/// `eval` calls lets the B=1 transition read its own pending cache write and
/// compare as NaN (issue #2807).
pub(crate) fn assert_model_owned_fresh_and_mixed<M: LanguageModel>(make: impl Fn() -> M) {
    for mixed in [false, true] {
        let batched = make();
        let solo = [make(), make()];
        let ids = [SequenceId::from_raw(82_000), SequenceId::from_raw(82_001)];
        let mut caches: Vec<_> = ids
            .iter()
            .map(|id| {
                batched.prepare_sequence_state(*id);
                batched.make_caches()
            })
            .collect();
        let mut solo_caches: Vec<_> = solo
            .iter()
            .zip(ids)
            .map(|(model, id)| {
                model.prepare_sequence_state(id);
                model.make_caches()
            })
            .collect();
        if mixed {
            let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
            let actual =
                batched.forward_with_sequence_id(&prompt, Some(ids[0]), &mut caches[0], None);
            mlxcel_core::eval(&actual);
            let expected =
                solo[0].forward_with_sequence_id(&prompt, Some(ids[0]), &mut solo_caches[0], None);
            assert_rows_absolute(&format!("mixed={mixed} prompt"), &actual, &[expected], 1e-5);
        }
        for step in 0..3 {
            if step == 1 {
                let token = mlxcel_core::from_slice_i32(&[5], &[1, 1]);
                let actual = batched.forward_batched_with_ids(
                    &token,
                    Some(&ids[..1]),
                    &mut [&mut caches[0]],
                    None,
                );
                mlxcel_core::eval(&actual);
                let expected = solo[0].forward_with_sequence_id(
                    &token,
                    Some(ids[0]),
                    &mut solo_caches[0],
                    None,
                );
                // Strict B=1 routing is checked above on two states of the
                // same model. These transition arms use independently built
                // models and can differ by normal f32 scheduling noise.
                assert_rows_absolute(
                    &format!("mixed={mixed} step {step} transition"),
                    &actual,
                    &[expected],
                    1e-5,
                );
            }
            let tokens = [2 + step, 3 + step];
            let input = mlxcel_core::from_slice_i32(&tokens, &[2, 1]);
            let mut rows: Vec<_> = caches.iter_mut().map(Vec::as_mut_slice).collect();
            let actual = batched.forward_batched_with_ids(&input, Some(&ids), &mut rows, None);
            mlxcel_core::eval(&actual);
            let expected: Vec<_> = solo
                .iter()
                .zip(ids)
                .zip(&mut solo_caches)
                .zip(tokens)
                .map(|(((model, id), cache), token)| {
                    let input = mlxcel_core::from_slice_i32(&[token], &[1, 1]);
                    model.forward_with_sequence_id(&input, Some(id), cache, None)
                })
                .collect();
            assert_rows_absolute(
                &format!("mixed={mixed} step {step}"),
                &actual,
                &expected,
                1e-5,
            );
        }
        release_ids(&batched, &ids);
        for model in &solo {
            release_ids(model, &ids);
        }
    }
}

fn assert_model_owned_paged_sync<M: LanguageModel>(model: &M, expected: Option<&[usize]>) {
    let num_layers = model.sequence_state_layout().num_layers;
    let layout = PagedKvLayout::uniform(num_layers, 4, 128).expect("valid shadow layout");
    let mut pool = CachePool::new(1);
    let seq_id = pool
        .allocate_with_layout(model, Some(SequenceStateLayout::paged_kv_cache(layout)))
        .expect("model-owned sequence must allocate with a paged shadow");
    model.prepare_sequence_state(seq_id);
    let prompt = mlxcel_core::from_slice_i32(&[1, 2, 3], &[1, 3]);
    {
        let caches = pool
            .get_caches_mut(seq_id)
            .expect("allocated sequence has compatibility caches");
        let logits = model.forward_with_sequence_id(&prompt, Some(seq_id), caches, None);
        mlxcel_core::eval(&logits);
    }
    model
        .sync_sequence_storage(seq_id, &mut pool)
        .expect("model-owned lengths must synchronize into paged accounting");
    let lengths: Vec<_> = pool
        .get_paged_state(seq_id)
        .expect("paged shadow exists")
        .layers
        .iter()
        .map(|layer| layer.len)
        .collect();
    assert_eq!(
        lengths,
        expected.map_or_else(|| vec![3; num_layers], <[usize]>::to_vec),
        "model-owned cache growth must be visible to paged memory accounting"
    );
    model.release_sequence_state_by_id(seq_id);
    pool.release(seq_id);
}

fn assert_model_owned_validation_is_atomic<M: LanguageModel>(make: &impl Fn() -> M, b1_lazy: bool) {
    let model = make();

    // B=1 retains each family's scalar sequence preparation contract.
    let lazy_id = SequenceId::from_raw(80_000);
    let mut lazy_cache = model.make_caches();
    let input = mlxcel_core::from_slice_i32(&[1], &[1, 1]);
    let lazy_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let logits =
            model.forward_batched_with_ids(&input, Some(&[lazy_id]), &mut [&mut lazy_cache], None);
        mlxcel_core::eval(&logits);
    }));
    assert_eq!(
        lazy_result.is_ok(),
        b1_lazy,
        "scalar sequence preparation policy changed"
    );
    if !b1_lazy {
        model.prepare_sequence_state(lazy_id);
        let logits =
            model.forward_batched_with_ids(&input, Some(&[lazy_id]), &mut [&mut lazy_cache], None);
        mlxcel_core::eval(&logits);
    }
    model.release_sequence_state_by_id(lazy_id);

    let ids = sequence_ids(81_000, 2);
    let prompts = [vec![1, 2], vec![3, 4, 5]];
    let mut caches: Vec<_> = prompts
        .iter()
        .zip(ids.iter().copied())
        .map(|(prompt, id)| prefill(&model, prompt, Some(id)))
        .collect();
    let references = [make(), make()];
    let mut reference_caches: Vec<_> = references
        .iter()
        .zip(&prompts)
        .zip(ids.iter().copied())
        .map(|((reference, prompt), id)| prefill(reference, prompt, Some(id)))
        .collect();

    let mismatched_rows = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.forward_batched_with_ids(
                &mismatched_rows,
                Some(&ids[..1]),
                &mut [&mut caches[0]],
                None,
            )
        }))
        .is_err(),
        "input/cache row mismatch must fail before forwarding"
    );

    let width_one = mlxcel_core::from_slice_i32(&[1, 2], &[2, 1]);
    let (first, rest) = caches.split_at_mut(1);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.forward_batched_with_ids(
                &width_one,
                Some(&ids[..1]),
                &mut [&mut first[0], &mut rest[0]],
                None,
            )
        }))
        .is_err(),
        "sequence-id/cache row mismatch must fail before forwarding"
    );

    let multi_token = mlxcel_core::from_slice_i32(&[1, 2, 3, 4], &[2, 2]);
    let duplicate = [ids[0], ids[0]];
    let (first, rest) = caches.split_at_mut(1);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.forward_batched_with_ids(
                &multi_token,
                Some(&duplicate),
                &mut [&mut first[0], &mut rest[0]],
                None,
            )
        }))
        .is_err(),
        "duplicate fallback ids must fail before forwarding"
    );

    let missing = [ids[0], SequenceId::from_raw(81_999)];
    let (first, rest) = caches.split_at_mut(1);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            model.forward_batched_with_ids(
                &multi_token,
                Some(&missing),
                &mut [&mut first[0], &mut rest[0]],
                None,
            )
        }))
        .is_err(),
        "missing fallback ids must fail before forwarding"
    );

    // Every rejected call above must leave both live states unchanged.
    for row in 0..2 {
        let input = mlxcel_core::from_slice_i32(&[6 + row as i32], &[1, 1]);
        let actual = model.forward_with_sequence_id(&input, Some(ids[row]), &mut caches[row], None);
        let expected = references[row].forward_with_sequence_id(
            &input,
            Some(ids[row]),
            &mut reference_caches[row],
            None,
        );
        // This comparison proves that rejected calls did not advance either
        // live sequence. The two continuations run on separate model
        // instances, so their floating-point graphs can differ by normal f32
        // scheduling noise under the full parallel test suite. B=1 routing is
        // checked for exact equality separately above; use the same tolerance
        // as the multistep model-owned parity checks for this state-invariance
        // assertion.
        assert_rows_absolute("rejected-call continuation", &actual, &[expected], 1e-5);
    }
    release_ids(&model, &ids);
    for reference in &references {
        release_ids(reference, &ids);
    }
}

fn assert_rows_absolute(
    context: &str,
    actual: &MlxArray,
    expected: &[UniquePtr<MlxArray>],
    tolerance: f32,
) {
    for (row, expected) in expected.iter().enumerate() {
        let actual = mlxcel_core::utils::slice_axis(actual, 0, row as i32, row as i32 + 1);
        let difference = mlxcel_core::subtract(&actual, expected);
        let values = mlxcel_core::utils::array_to_vec_f32(&difference);
        // f32 rounding grows with the logit magnitude, so the bound is
        // `tolerance` per unit of the reference row's largest magnitude once
        // that exceeds 1. B=1 and B=2 forwards take different GEMM kernels and
        // differ by accumulated rounding (about 20 ulps after several layers
        // on ROCm), not by a wrong result.
        let scale = mlxcel_core::utils::array_to_vec_f32(expected)
            .iter()
            .filter(|value| value.is_finite())
            .fold(1.0_f32, |scale, value| scale.max(value.abs()));
        let bound = tolerance * scale;
        // A non-finite element makes `max` skip it, so report it as infinite
        // rather than as a small delta.
        let worst = values.iter().fold(0.0_f32, |worst, value| {
            if value.is_finite() {
                worst.max(value.abs())
            } else {
                f32::INFINITY
            }
        });
        assert!(
            values
                .iter()
                .all(|value| value.is_finite() && value.abs() <= bound),
            "{context} row {row} exceeds tolerance {tolerance} x logit scale {scale:e} = {bound:e}: max |diff| {worst:e}, values {values:?}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "did not advance once")]
    fn scheduler_owned_cache_must_still_advance() {
        assert_cache_advance(
            SequenceStateBackend::DenseKvCache,
            &[vec![KVCache::new()]],
            &[vec![0]],
        );
    }

    #[test]
    fn model_owned_placeholder_need_not_advance() {
        assert_cache_advance(
            SequenceStateBackend::ModelOwned,
            &[vec![KVCache::new()]],
            &[vec![0]],
        );
    }
}
