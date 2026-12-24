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

//! A three-turn chat served by the B=1 MTP burst stores the snapshots a
//! classic server stores, on every capture family (issue #4337).
//!
//! The first turn has no history boundary, so classic serving stores its
//! prompt-end state (#3040) and no end-of-generation entry. Before #4337 only
//! Qwen3.8-Flash-Next's burst did the same; the Mellum, Nemotron-H and
//! Qwen 3.5 bursts donated the end-of-generation entry that verify and
//! rollback wrote. The #1144 warm-up for turn 2 then restored those rows, the
//! longest stored prefix of turn 2's history, instead of the prompt end
//! classic restores (#4295).
//!
//! Each test runs the same three turns on a classic scheduler and on an MTP
//! scheduler over the same tiny model and compares, per turn, the reply, the
//! cached-token count, and the source the warm-up for the next turn restores.

use super::scheduler_burst_snapshot_tests::{mtp_burst_scheduler, peek_origin, run_mellum_chat};
use super::scheduler_model_owned_cache_tests::{cache_ctx, prompt, test_store};
use super::*;

/// What one turn of [`three_turn_trace`] observed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Turn {
    generated: Vec<i32>,
    cached_tokens: usize,
    /// The stored entry, and the length it matches, that the #1144 warm-up
    /// for the next turn's history restores.
    warmup_source: Option<(SnapshotOrigin, usize)>,
}

/// Serve three chat turns as a server would: turn 1 without a history
/// boundary, each later turn re-rendering the conversation so far as its
/// history, with the #1144 warm-up for that history run between turns.
/// Returns the per-turn observations and whether every turn ran as a burst.
fn three_turn_trace(sched: &mut BatchScheduler, store: &PromptCacheStore) -> (Vec<Turn>, bool) {
    let mut turns = Vec::new();
    let mut all_speculative = true;
    let mut prompt_tokens = prompt(16);
    let mut history: Option<Vec<i32>> = None;
    for _ in 0..3 {
        let result = run_mellum_chat(sched, &prompt_tokens, history.as_deref(), 6);
        all_speculative &= result.speculative.is_some();
        // The next turn's history as `submit_next_turn_warmup` queues it: the
        // conversation re-rendered with the reply, without a generation
        // prompt.
        let mut next_history = prompt_tokens.clone();
        next_history.extend_from_slice(&result.generated_token_ids);
        next_history.push(4);
        let warmup_source = peek_origin(sched, store, &next_history);
        sched.handle_incoming(ModelRequest::PromptCacheWarmup {
            tokens: next_history.clone(),
            ctx: cache_ctx(),
        });
        assert!(sched.can_run_prompt_cache_warmup());
        sched.run_next_prompt_cache_warmup();
        turns.push(Turn {
            generated: result.generated_token_ids,
            cached_tokens: result.cached_tokens,
            warmup_source,
        });
        prompt_tokens = next_history.clone();
        prompt_tokens.extend([3, 2]);
        history = Some(next_history);
    }
    (turns, all_speculative)
}

/// Run [`three_turn_trace`] on a classic and an MTP scheduler built over
/// `model()` and assert they agree on every turn.
fn assert_burst_matches_classic(
    name: &str,
    model: impl Fn() -> LoadedModel,
    drafter: &std::path::Path,
) {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);

    let classic_store = test_store();
    let mut classic = mtp_burst_scheduler(model(), name, Some(classic_store.clone()), None);
    let (classic_turns, classic_speculative) = three_turn_trace(&mut classic, &classic_store);
    assert!(
        !classic_speculative,
        "{name}: the classic reference runs no burst"
    );

    let mtp_store = test_store();
    let mut mtp = mtp_burst_scheduler(model(), name, Some(mtp_store.clone()), Some(drafter));
    let (mtp_turns, mtp_speculative) = three_turn_trace(&mut mtp, &mtp_store);
    assert!(mtp_speculative, "{name}: every turn runs as an MTP burst");

    // Turn 1 has no history boundary: the warm-up restores the prompt end.
    assert_eq!(
        classic_turns[0].warmup_source,
        Some((SnapshotOrigin::Completion, 16)),
        "{name}: classic stores the prompt end of turn 1"
    );
    for (turn, (classic, mtp)) in classic_turns.iter().zip(&mtp_turns).enumerate() {
        assert_eq!(
            mtp,
            classic,
            "{name}: turn {} of the MTP burst stores what classic serving stores",
            turn + 1
        );
    }
}

/// Mellum (#3263) with its bundled MTP head.
#[test]
fn mellum_three_turn_burst_stores_what_classic_stores() {
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::mellum_mtp_drafter::tests::write_target_checkpoint(dir.path(), 1);
    assert_burst_matches_classic(
        "tiny-mellum",
        || LoadedModel::Mellum(crate::models::mellum_tests::tiny_random_wrapper()),
        dir.path(),
    );
}

/// Nemotron-H (#3260) with a split `nemotron_h_mtp` head of the same width.
#[test]
fn nemotron_h_three_turn_burst_stores_what_classic_stores() {
    let dir = tempfile::tempdir().expect("tempdir");
    crate::models::nemotron_h_mtp_drafter::tests::write_split_drafter(dir.path());
    assert_burst_matches_classic(
        "tiny-nemotron-h",
        || LoadedModel::NemotronH(crate::models::nemotron_h::tests::hybrid_mtp_model()),
        dir.path(),
    );
}

/// Qwen 3.5 (#1165) with the bundled `mtp.*` head of a `qwen3_5_text` base
/// checkpoint of the same width.
///
/// Qwen 3.5 MTP engages only on Metal ([`Qwen35Model::mtp_exactness_allows`]:
/// its exactness rests on the Metal chain-parity gated-delta kernel). On any
/// other backend the burst declines to classic decode on every arm, so no
/// burst can store a snapshot there and the gap is absent; the test then
/// checks that the MTP scheduler served the three turns classically and
/// stored what classic stores. The prompt-end capture itself is covered on
/// every backend by `qwen35_prefill_capture_reads_the_prompt_end_state`.
///
/// [`Qwen35Model::mtp_exactness_allows`]: crate::models::qwen3_5::Qwen35Model::mtp_exactness_allows
#[test]
fn qwen35_three_turn_burst_stores_what_classic_stores() {
    let dir = tempfile::tempdir().expect("tempdir");
    write_qwen35_mtp_head(dir.path());
    let model =
        || LoadedModel::Qwen35(crate::models::qwen3_5_tests::two_layer_model_with_vocab(16));
    if mlxcel_core::metal_is_available() {
        assert_burst_matches_classic("tiny-qwen35", model, dir.path());
        return;
    }
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _tail = crate::server::prompt_cache::decoded_tail::override_decoded_tail_for_test(false);
    assert!(!crate::server::batch::speculative_burst::mtp_capable_target(&model(), 2));
    let classic_store = test_store();
    let mut classic =
        mtp_burst_scheduler(model(), "tiny-qwen35", Some(classic_store.clone()), None);
    let (classic_turns, _) = three_turn_trace(&mut classic, &classic_store);
    let mtp_store = test_store();
    let mut mtp = mtp_burst_scheduler(
        model(),
        "tiny-qwen35",
        Some(mtp_store.clone()),
        Some(dir.path()),
    );
    let (mtp_turns, mtp_speculative) = three_turn_trace(&mut mtp, &mtp_store);
    assert!(!mtp_speculative, "Qwen 3.5 MTP declines off Metal");
    assert_eq!(mtp_turns, classic_turns);
}

/// A `qwen3_5_text` base checkpoint holding only its bundled MTP head, at the
/// width of [`crate::models::qwen3_5_tests::two_layer_model_with_vocab`]
/// (hidden 8, vocabulary 16), in the raw Hugging Face `mtp.*` layout the
/// drafter loader sanitizes.
fn write_qwen35_mtp_head(dir: &std::path::Path) {
    use crate::models::embedding_test_support::{Rng, write_f32_safetensors};

    let config = serde_json::json!({
        "model_type": "qwen3_5_text",
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "intermediate_size": 16,
        "vocab_size": 16,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "mtp_num_hidden_layers": 1,
        "tie_word_embeddings": false,
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("config.json");
    let mut rng = Rng::new(4337);
    let tensors: Vec<(String, Vec<i32>, Vec<f32>)> = [
        ("mtp.fc.weight", vec![8, 16]),
        ("mtp.pre_fc_norm_embedding.weight", vec![8]),
        ("mtp.pre_fc_norm_hidden.weight", vec![8]),
        ("mtp.norm.weight", vec![8]),
        ("mtp.layers.0.input_layernorm.weight", vec![8]),
        ("mtp.layers.0.post_attention_layernorm.weight", vec![8]),
        ("mtp.layers.0.self_attn.q_proj.weight", vec![16, 8]),
        ("mtp.layers.0.self_attn.k_proj.weight", vec![4, 8]),
        ("mtp.layers.0.self_attn.v_proj.weight", vec![4, 8]),
        ("mtp.layers.0.self_attn.o_proj.weight", vec![8, 8]),
        ("mtp.layers.0.self_attn.q_norm.weight", vec![4]),
        ("mtp.layers.0.self_attn.k_norm.weight", vec![4]),
        ("mtp.layers.0.mlp.gate_proj.weight", vec![16, 8]),
        ("mtp.layers.0.mlp.up_proj.weight", vec![16, 8]),
        ("mtp.layers.0.mlp.down_proj.weight", vec![8, 16]),
    ]
    .into_iter()
    .map(|(name, shape)| {
        let count = shape.iter().product::<i32>() as usize;
        (name.to_string(), shape, rng.values(count, 0.3))
    })
    .collect();
    write_f32_safetensors(&dir.join("mtp.safetensors"), &tensors);
    let weight_map: serde_json::Map<String, serde_json::Value> = tensors
        .iter()
        .map(|(name, _, _)| (name.clone(), serde_json::json!("mtp.safetensors")))
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::json!({"metadata": {}, "weight_map": weight_map}).to_string(),
    )
    .expect("index");
}
