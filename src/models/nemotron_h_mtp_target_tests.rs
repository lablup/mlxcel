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

//! `NemotronHMtpTargetAdapter` tests (issue #3260): the capture encoding, and
//! the round protocol against the classic greedy chain on a toy hybrid.

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::speculative::mtp::target::MtpTarget;

use super::{NemotronHMtpTargetAdapter, flatten_captured, unflatten_captured};
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::nemotron_h::tests::hybrid_mtp_model;
use crate::models::nemotron_h::{NemotronHModel, NemotronMambaCache, NemotronSpeculativeCapture};

fn greedy() -> SamplingConfig {
    SamplingConfig {
        temperature: 0.0,
        ..SamplingConfig::default()
    }
}

fn scalar(value: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    mlxcel_core::from_slice_f32(&[value], &[1])
}

/// The flattened capture comes back with every state in its (layer, kept
/// length) slot, including the states a fresh sequence does not have yet.
#[test]
fn captured_round_trip_preserves_the_mamba_history() {
    let _guard = mlx_test_guard();
    let state = |conv: Option<f32>, ssm: Option<f32>| NemotronMambaCache {
        conv_state: conv.map(scalar),
        ssm_state: ssm.map(scalar),
    };
    let capture = NemotronSpeculativeCapture {
        block_len: 2,
        mamba: vec![
            vec![
                state(None, None),
                state(Some(1.0), Some(2.0)),
                state(Some(3.0), Some(4.0)),
            ],
            vec![
                state(Some(5.0), None),
                state(Some(6.0), Some(7.0)),
                state(Some(8.0), Some(9.0)),
            ],
        ],
    };
    let captured = flatten_captured(scalar(42.0), capture);
    assert_eq!(
        captured.scalars,
        vec![2, 2, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1]
    );
    assert_eq!(captured.tensors.len(), 1 + 9);

    let (hidden, capture) = unflatten_captured(captured);
    assert_eq!(mlxcel_core::item_f32(&hidden), 42.0);
    assert_eq!(capture.block_len, 2);
    let read = |state: &NemotronMambaCache| {
        (
            state.conv_state.as_ref().map(|a| mlxcel_core::item_f32(a)),
            state.ssm_state.as_ref().map(|a| mlxcel_core::item_f32(a)),
        )
    };
    let history: Vec<Vec<_>> = capture
        .mamba
        .iter()
        .map(|layer| layer.iter().map(read).collect())
        .collect();
    assert_eq!(
        history,
        vec![
            vec![(None, None), (Some(1.0), Some(2.0)), (Some(3.0), Some(4.0))],
            vec![
                (Some(5.0), None),
                (Some(6.0), Some(7.0)),
                (Some(8.0), Some(9.0))
            ],
        ]
    );
}

/// The classic greedy continuation of `prompt`, one decode step at a time.
fn classic_greedy(model: &NemotronHModel, prompt: &[i32], steps: usize) -> Vec<i32> {
    let ids = |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let argmax = |logits: &mlxcel_core::MlxArray| {
        let token = mlxcel_core::argmax_last_axis(logits);
        mlxcel_core::eval(&token);
        mlxcel_core::item_i32(&token)
    };
    let mut caches = NemotronHModel::make_caches(model);
    let mut token =
        argmax(&model.last_logits_with_caches(&ids(prompt), &mut caches, prompt.len() - 1));
    let mut out = vec![token];
    while out.len() < steps {
        token = argmax(&model.forward_with_caches(&ids(&[token]), &mut caches));
        out.push(token);
    }
    out
}

/// Drive the round protocol with drafts that agree with the classic chain
/// for `accept_plan[round]` positions and are wrong after that, and return
/// every emitted token.
fn mtp_tokens(
    adapter: &NemotronHMtpTargetAdapter<'_>,
    prompt: &[i32],
    expected: &[i32],
    accept_plan: &[usize],
    block: usize,
) -> Vec<i32> {
    let logprobs = LogprobsConfig::default();
    let (mut bonus, seed, _) = adapter
        .prefill_and_seed(
            prompt,
            &greedy(),
            &[],
            &logprobs,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    assert_eq!(seed.kv_offset, prompt.len());
    assert_eq!(
        mlxcel_core::array_shape(seed.verify_hidden_full.as_ref().expect("prompt hidden")),
        vec![1, prompt.len() as i32, 8]
    );
    let mut emitted = vec![bonus];
    for &agree in accept_plan {
        let drafts: Vec<i32> = (0..block - 1)
            .map(|i| {
                let truth = expected[emitted.len() + i];
                if i < agree { truth } else { (truth + 1) % 16 }
            })
            .collect();
        let mut verify_input = vec![bonus];
        verify_input.extend(&drafts);
        let out = adapter.verify_forward(&verify_input, &greedy(), &logprobs, 0);
        assert_eq!(out.target_tokens.len(), block);
        let accepted = drafts
            .iter()
            .zip(&out.target_tokens)
            .take_while(|(draft, target)| draft == target)
            .count();
        assert_eq!(
            accepted, agree,
            "the verify walk sees the planned agreement"
        );
        emitted.extend(&drafts[..accepted]);
        bonus = out.target_tokens[accepted];
        emitted.push(bonus);
        let next = adapter.verify_finalize(accepted, block, out.captured);
        assert_eq!(
            next.kv_offset,
            prompt.len() + emitted.len() - 1,
            "the caches hold the prompt and every emitted token but the new bonus"
        );
        assert_eq!(mlxcel_core::array_shape(&next.next_hidden), vec![1, 1, 8]);
    }
    emitted
}

/// Rounds that accept nothing, some, and all of their drafts emit exactly the
/// classic greedy tokens, on the fallback slot (offline CLI) and on
/// pool-owned layer state (server).
#[test]
fn verify_rounds_with_rejections_emit_the_classic_greedy_tokens() {
    let _guard = mlx_test_guard();
    let model = hybrid_mtp_model();
    let prompt = [1, 2, 3, 4];
    let block = 4;
    let accept_plan = [0, 3, 1, 2, 0, 3];
    let total: usize = 1 + accept_plan.iter().map(|a| a + 1).sum::<usize>();
    let expected = classic_greedy(&model, &prompt, total + block);

    model.reset_runtime_state();
    let adapter = NemotronHMtpTargetAdapter::fallback(&model);
    assert_eq!(
        adapter.eos_token_ids(),
        LanguageModel::eos_token_ids(&model)
    );
    let emitted = mtp_tokens(&adapter, &prompt, &expected, &accept_plan, block);
    assert_eq!(emitted, expected[..total], "fallback slot");

    let mut state: Vec<LayerState> = model.make_layer_state().expect("layer state");
    let adapter = NemotronHMtpTargetAdapter::for_sequence(
        &model,
        SequenceId::from_raw(3260),
        Some(&mut state),
    );
    let emitted = mtp_tokens(&adapter, &prompt, &expected, &accept_plan, block);
    assert_eq!(emitted, expected[..total], "pool-owned layer state");

    // An adopted prompt-cache prefix: only the suffix is forwarded, and the
    // seed advertises no full prompt hidden.
    let mut state: Vec<LayerState> = model.make_layer_state().expect("layer state");
    model
        .forward_prefill_with_hidden_for_sequence(
            &prompt[..2],
            Some(&mut state),
            mlxcel_core::prefill_plan::PrefillChunk::process_default(),
        )
        .expect("prefix");
    let adapter = NemotronHMtpTargetAdapter::for_sequence(
        &model,
        SequenceId::from_raw(3261),
        Some(&mut state),
    )
    .with_prefill_start_offset(2);
    let (bonus, seed, _) = adapter
        .prefill_and_seed(
            &prompt,
            &greedy(),
            &[],
            &LogprobsConfig::default(),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("the prefill is not cancelled");
    assert_eq!(bonus, expected[0]);
    assert_eq!(seed.kv_offset, prompt.len());
    assert!(seed.verify_hidden_full.is_none());
}
