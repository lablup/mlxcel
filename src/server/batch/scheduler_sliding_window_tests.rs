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

//! Scheduler-level verification for all ten sliding-window families migrated
//! onto scheduler-owned layer state in issue #3325 (ADR 0010):
//! - Paged decode override (`--decode-storage-backend paged`).
//! - Two-turn prompt-cache snapshot hits (`/v1/cache/stats` backing counters).
//! - Padded prefill (#1755 pad-trim gate) matching unpadded prefill.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use mlxcel_core::generate::SamplingConfig;

use super::pad_trim::set_alignment_override_for_test;
use super::*;
use crate::LoadedModel;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::sliding_window_layer_state_tests::{all_families, token_seq};
use crate::server::config::{
    DecodeStorageBackend, PreemptionPolicy, PromptCacheRequestContext, ReasoningBudgetOverride,
};
use crate::server::model_provider::GenerateEvent;
use crate::server::prompt_cache::key::MultimodalDigest;
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

fn options(
    max_tokens: usize,
    prompt_cache_ctx: Option<PromptCacheRequestContext>,
) -> ServerGenerateOptions {
    ServerGenerateOptions {
        n_indent: 0,
        t_max_predict_ms: None,
        reasoning_budget_message: None,
        retention: Default::default(),
        dry_breaker_strings: None,
        logit_bias: Vec::new(),
        logit_bias_texts: Vec::new(),
        post_sampling_probs: false,
        max_tokens,
        sampling: SamplingConfig::greedy(),
        stop_sequences: None,
        ignore_eos: true,
        priority: RequestPriority::Normal,
        lora_scales: None,
        logprobs: Default::default(),
        reasoning_budget: ReasoningBudgetOverride::InheritServerDefault,
        thinking_enter_block_on_start: false,
        thinking_primed_close: None,
        reasoning_control: None,
        prompt_cache_ctx,
        structured: None,
        grammar: None,
        image_soft_tokens: None,
        cache_salt_seed: None,
        video_num_frames: None,
        video_min_frames: None,
        pre_rendered_prompt_tokens: None,
        admission_notification: None,
        count_prompt_only: false,
        model_reasoning_effort: None,
        diffusion: Default::default(),
    }
}

fn make_scheduler(
    model: LoadedModel,
    backend: DecodeStorageBackend,
    prompt_cache: Option<Arc<PromptCacheStore>>,
) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        16,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        backend,
    )
    .with_prompt_cache(prompt_cache);
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

fn drive_one_request(
    sched: &mut BatchScheduler,
    prompt: Vec<i32>,
    max_tokens: usize,
    cache_ctx: Option<PromptCacheRequestContext>,
) -> Vec<i32> {
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt),
        options(max_tokens, cache_ctx),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
        if sched.active_batch.is_empty()
            && sched.prefill_queue.is_empty()
            && sched.chunked_prefill_seq.is_none()
        {
            break;
        }
    }
    loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(GenerateEvent::Token(..))
            | Ok(GenerateEvent::TokenWithLogprobs(..))
            | Ok(GenerateEvent::Prefill(_))
            | Ok(GenerateEvent::Admitted | GenerateEvent::Preview(_)) => {}
            Ok(GenerateEvent::Done(result)) => return result.generated_token_ids,
            Ok(GenerateEvent::RequestMemoryRejected(err)) => {
                panic!("unexpected memory rejection: {err}")
            }
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Err(err) => panic!("generation did not finish: {err}"),
        }
    }
}

#[test]
fn all_ten_families_pass_scheduler_under_paged_decode_override() {
    let _guard = mlx_test_guard();
    for (idx, spec) in all_families().iter().enumerate() {
        let mut sched = make_scheduler((spec.build)(), DecodeStorageBackend::Paged, None);
        let prompt = token_seq(6, spec.vocab, idx);
        let generated = drive_one_request(&mut sched, prompt, 4, None);
        assert_eq!(
            generated.len(),
            4,
            "{}: paged decode override must generate 4 tokens",
            spec.name
        );
    }
}

#[test]
fn all_ten_families_record_snapshot_hits_in_two_turn_scheduler_cache_stats() {
    let _guard = mlx_test_guard();
    // Both prefill forms on every host: the padded one is what M5 and later
    // run by default, and turn 2 resumes it on top of a restored snapshot, so
    // a sliding layer's window-trimmed keys meet the padded prefill there
    // (#3797: Muse Glimmer aborted on a mask sized for the full key axis).
    for aligned in [false, true] {
        set_alignment_override_for_test(Some(aligned));
        two_turn_snapshot_hits_for_all_families(aligned);
    }
    set_alignment_override_for_test(None);
}

fn two_turn_snapshot_hits_for_all_families(aligned: bool) {
    for (idx, spec) in all_families().iter().enumerate() {
        let store = Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
            true,
            1 << 20,
            32,
            Duration::from_secs(600),
            4,
        )));
        let mut sched = make_scheduler(
            (spec.build)(),
            DecodeStorageBackend::Dense,
            Some(Arc::clone(&store)),
        );
        let ctx = PromptCacheRequestContext {
            model_id: format!("tiny-{}", spec.name),
            lora_id: None,
            template_sig: "tpl".to_string(),
            session_key: format!("session-{}", spec.name),
            mm_digest: MultimodalDigest::empty(),
            history_prompt: None,
            history_prefix_tokens: None,
            root_prompt: None,
            root_prefix_tokens: None,
            snapshot_lineage: Default::default(),
            model_reasoning_effort: None,
            cache_salt_seed: None,
        };
        let turn1 = token_seq(8, spec.vocab, idx);
        let out1 = drive_one_request(&mut sched, turn1.clone(), 2, Some(ctx.clone()));
        assert_eq!(
            out1.len(),
            2,
            "{} (aligned {aligned}): turn 1 output",
            spec.name
        );
        assert_eq!(
            store.stats().snapshot_entries,
            1,
            "{} (aligned {aligned}): turn 1 must donate a snapshot",
            spec.name
        );

        let mut turn2 = turn1;
        turn2.extend(token_seq(3, spec.vocab, idx + 20));
        let out2 = drive_one_request(&mut sched, turn2, 2, Some(ctx));
        assert_eq!(
            out2.len(),
            2,
            "{} (aligned {aligned}): turn 2 output",
            spec.name
        );

        let stats = store.stats();
        assert!(
            stats.snapshot_hits >= 1,
            "{} (aligned {aligned}): expected /v1/cache/stats snapshot_hits >= 1 after two-turn conversation, got {:?}",
            spec.name,
            stats
        );
    }
}

fn drive_and_capture_snapshot(
    sched: &mut BatchScheduler,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (mlxcel_core::generate::ModelStateSnapshot, Vec<i32>) {
    let prompt_len = prompt.len();
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt),
        options(max_tokens, None),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let mut snapshot = None;
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        if snapshot.is_none()
            && let Some(seq_id) = sched.active_batch.sequence_ids().first().copied()
        {
            snapshot = crate::server::prompt_cache::state_snapshot::snapshot_sequence_state(
                sched.engine.model(),
                sched.engine.pool(),
                seq_id,
                prompt_len,
            );
        }
        sched.finalize_completed();
        if sched.active_batch.is_empty()
            && sched.prefill_queue.is_empty()
            && sched.chunked_prefill_seq.is_none()
        {
            break;
        }
    }
    let tokens = loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(GenerateEvent::Token(..))
            | Ok(GenerateEvent::TokenWithLogprobs(..))
            | Ok(GenerateEvent::Prefill(_))
            | Ok(GenerateEvent::Admitted | GenerateEvent::Preview(_)) => {}
            Ok(GenerateEvent::Done(result)) => break result.generated_token_ids,
            Ok(GenerateEvent::RequestMemoryRejected(err)) => {
                panic!("unexpected memory rejection: {err}")
            }
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Err(err) => panic!("generation did not finish: {err}"),
        }
    };
    (snapshot.expect("sequence reached decode batch"), tokens)
}

#[test]
fn all_ten_families_match_unpadded_prefill_under_padded_prefill_gate() {
    let _guard = mlx_test_guard();
    for (idx, spec) in all_families().iter().enumerate() {
        let prompt = token_seq(5, spec.vocab, idx + 3);
        let mut sched = make_scheduler((spec.build)(), DecodeStorageBackend::Dense, None);

        set_alignment_override_for_test(Some(false));
        let (snap_unpadded, unpadded_tokens) =
            drive_and_capture_snapshot(&mut sched, prompt.clone(), 4);

        set_alignment_override_for_test(Some(true));
        let (snap_padded, padded_tokens) =
            drive_and_capture_snapshot(&mut sched, prompt.clone(), 4);
        set_alignment_override_for_test(None);

        let names_u: Vec<_> = snap_unpadded.tensor_names().collect();
        let names_p: Vec<_> = snap_padded.tensor_names().collect();
        assert_eq!(
            names_p, names_u,
            "{}: padded snapshot tensor names must match unpadded (#1755)",
            spec.name
        );
        for name in names_u {
            let a = snap_unpadded.tensor(name).expect("unpadded tensor");
            let b = snap_padded.tensor(name).expect("padded tensor");
            let shape_a = mlxcel_core::array_shape(a);
            let shape_b = mlxcel_core::array_shape(b);
            if name.ends_with(".keys") || name.ends_with(".values") {
                // `KVCache` allocates in 256-token chunks and `trim` rewinds
                // `offset` without zeroing dead tail slots past `offset`.
                // Compare the live prefix `[0..live]` against the unpadded run.
                let prefix = name
                    .strip_suffix(".keys")
                    .or_else(|| name.strip_suffix(".values"))
                    .expect("keys/values suffix");
                let offset_name = format!("{prefix}.offset");
                let offset = snap_unpadded
                    .tensor(&offset_name)
                    .map(|t| mlxcel_core::utils::array_to_vec_f32(t)[0] as i32)
                    .unwrap_or(prompt.len() as i32);
                let live = offset.min(shape_a[2]).min(shape_b[2]);
                let ca = mlxcel_core::slice(
                    a,
                    &[0, 0, 0, 0],
                    &[shape_a[0], shape_a[1], live, shape_a[3]],
                );
                let cb = mlxcel_core::slice(
                    b,
                    &[0, 0, 0, 0],
                    &[shape_b[0], shape_b[1], live, shape_b[3]],
                );
                let diff =
                    mlxcel_core::max_all(&mlxcel_core::abs(&mlxcel_core::subtract(&ca, &cb)));
                mlxcel_core::eval(&diff);
                let max_err = mlxcel_core::item_f32(&diff);
                assert!(
                    max_err <= 1e-3,
                    "{} {name}: padded vs unpadded live K/V[0..{live}] max diff {max_err} > 1e-3",
                    spec.name
                );
            } else {
                assert_eq!(shape_b, shape_a, "{} {name}: scalar shape", spec.name);
                let va = mlxcel_core::utils::array_to_vec_f32(a);
                let vb = mlxcel_core::utils::array_to_vec_f32(b);
                assert_eq!(
                    vb, va,
                    "{} {name}: padded vs unpadded scalar metadata mismatch (#1755)",
                    spec.name
                );
            }
        }
        assert_eq!(
            padded_tokens, unpadded_tokens,
            "{}: padded prefill tokens diverged from unpadded prefill",
            spec.name
        );
    }
}
