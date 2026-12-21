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

//! The per-step token budget (issue #3670) driving a real scheduler.
//!
//! `tick_budget_tests` pins the pure planner; this runs it through
//! `BatchScheduler` on a real checkpoint: two short prompts arrive together,
//! then a long prompt and a third short one arrive while those decode. Under a
//! small budget the long prompt is chunked across budgeted steps that also
//! decode, the third prompt is admitted in a budgeted step, every request runs
//! to `max_tokens`, and the dispatch counters move. The same arrival pattern
//! with the budget unset must never plan a budgeted step. Token streams of the
//! two modes are reported, not compared: a different chunking changes the
//! prefill's reduction order, so greedy equality is not a property of the
//! budget (the PR's server smoke compares modes where the prefill shapes
//! match).
//!
//! `#[ignore]`: needs the GPU and a checkpoint. Run with
//! `cargo test --profile test-fast --features cuda --lib scheduler_budget -- --ignored --nocapture --test-threads=1`.
//! The checkpoint comes from `MLXCEL_BUDGET_TEST_MODEL`, else
//! `models/llama-3.2-1b-instruct-4bit`. A missing checkpoint is skipped with a
//! message, and fails instead when `MLXCEL_REQUIRE_MODELS=1`.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use super::*;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, ReasoningBudgetOverride};
use crate::server::model_provider::GenerateEvent;
use crate::server::state::BatchMetrics;
use mlxcel_core::generate::SamplingConfig;

const MAX_TOKENS: usize = 24;
const BUDGET: usize = 96;

fn checkpoint() -> Option<PathBuf> {
    let path = std::env::var("MLXCEL_BUDGET_TEST_MODEL").map_or_else(
        |_| PathBuf::from("models/llama-3.2-1b-instruct-4bit"),
        PathBuf::from,
    );
    if path.join("config.json").exists() {
        return Some(path);
    }
    let reason = format!(
        "no checkpoint at {} (set MLXCEL_BUDGET_TEST_MODEL)",
        path.display()
    );
    if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
        panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
    }
    eprintln!("SKIPPED scheduler_budget: {reason}");
    None
}

fn options() -> ServerGenerateOptions {
    ServerGenerateOptions {
        diffusion: Default::default(),
        n_indent: 0,
        t_max_predict_ms: None,
        reasoning_budget_message: None,
        retention: Default::default(),
        dry_breaker_strings: None,
        logit_bias: Vec::new(),
        logit_bias_texts: Vec::new(),
        post_sampling_probs: false,
        max_tokens: MAX_TOKENS,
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
        prompt_cache_ctx: None,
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
    }
}

fn enqueue(sched: &mut BatchScheduler, prompt: &[i32]) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt.to_vec()),
        options(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    rx
}

/// Run one tick the way the run loop does. Returns `false` once idle.
fn tick(sched: &mut BatchScheduler) -> bool {
    match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.discard_lookahead();
            sched.execute_prefill_action(id);
        }
        BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
        BatchSchedulerAction::BudgetedStep(ids) => sched.execute_budgeted_step(&ids),
        BatchSchedulerAction::Idle => return false,
        other => panic!("unexpected scheduler action {other:?}"),
    }
    sched.finalize_completed();
    true
}

fn tokens_of(rx: &mpsc::Receiver<GenerateEvent>) -> Vec<i32> {
    rx.try_iter()
        .find_map(|event| match event {
            GenerateEvent::Done(result) => Some(result.generated_token_ids),
            GenerateEvent::Error(err) => panic!("generation error: {err}"),
            _ => None,
        })
        .expect("request finished")
}

struct Outcome {
    tokens: Vec<Vec<i32>>,
    budgeted_steps: u64,
    budgeted_mixed_steps: u64,
    budgeted_prefill_tokens: u64,
    forward_lengths: Vec<usize>,
}

fn run_mode(path: &std::path::Path, budget: Option<usize>) -> Outcome {
    let (model, tokenizer) = crate::load_model(path).expect("load checkpoint");
    let encode = |text: &str| -> Vec<i32> {
        tokenizer
            .encode(text, true)
            .expect("tokenize")
            .into_iter()
            .map(|t| t as i32)
            .collect()
    };
    let short_a = encode("List three reasons why the sky looks blue, one per line.");
    let short_b = encode("Name the four seasons of the year in order.");
    let long = encode(
        &"The printing press changed how ideas travelled across Europe, and scholars wrote \
          about it for centuries afterwards. "
            .repeat(12),
    );
    let short_c = encode("Write one sentence about the moon.");
    assert!(
        long.len() > 2 * BUDGET,
        "the long prompt spans several steps"
    );

    let (_tx, rx) = mpsc::channel();
    let observability = Arc::new(BatchObservability::new());
    let mut sched = BatchScheduler::with_config(
        model,
        tokenizer,
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        observability.clone(),
        0,
        false,
        PreemptionPolicy::default(),
        4,
        DecodeStorageBackend::Paged,
    )
    .with_prefill_chunk_policy(mlxcel_core::prefill_plan::PrefillChunkPolicy::resolve(None))
    .with_max_num_batched_tokens(budget);
    install_thread_local_default_stream(sched.generation_stream.as_ref());

    let mut rxs = vec![enqueue(&mut sched, &short_a), enqueue(&mut sched, &short_b)];
    // Let both short prompts start decoding before the long one arrives.
    for _ in 0..4 {
        assert!(tick(&mut sched));
    }
    rxs.push(enqueue(&mut sched, &long));
    rxs.push(enqueue(&mut sched, &short_c));
    for _ in 0..(MAX_TOKENS * 16) {
        if !tick(&mut sched) {
            break;
        }
    }
    let snapshot = observability.snapshot();
    Outcome {
        tokens: rxs.iter().map(tokens_of).collect(),
        budgeted_steps: snapshot.budgeted_steps_processed,
        budgeted_mixed_steps: snapshot.budgeted_mixed_steps,
        budgeted_prefill_tokens: snapshot.budgeted_prefill_tokens,
        forward_lengths: sched.prefill_forward_lengths.clone(),
    }
}

#[test]
#[ignore = "needs a real checkpoint and the GPU"]
fn budgeted_steps_decode_and_prefill_together_on_a_real_model() {
    let Some(path) = checkpoint() else {
        return;
    };
    let _runtime = crate::initialize_runtime();

    let classic = run_mode(&path, None);
    assert_eq!(classic.budgeted_steps, 0, "unset budget never plans a step");
    for (row, tokens) in classic.tokens.iter().enumerate() {
        assert_eq!(tokens.len(), MAX_TOKENS, "classic request {row} finished");
    }

    let budgeted = run_mode(&path, Some(BUDGET));
    for (row, tokens) in budgeted.tokens.iter().enumerate() {
        assert_eq!(tokens.len(), MAX_TOKENS, "budgeted request {row} finished");
    }
    assert!(budgeted.budgeted_steps > 0, "the budget drove the run loop");
    assert!(
        budgeted.budgeted_mixed_steps > 0,
        "some step decoded and prefilled in the same tick"
    );
    assert!(budgeted.budgeted_prefill_tokens > 0);
    // The long prompt arrives while two rows decode, so it is chunked over
    // several pieces and none exceeds what the budget leaves those rows.
    assert!(
        budgeted.forward_lengths.len() >= 2
            && budgeted
                .forward_lengths
                .iter()
                .all(|&len| len <= BUDGET - 2),
        "the long prompt was chunked under the budget: {:?}",
        budgeted.forward_lengths
    );
    eprintln!(
        "classic forwards {:?}; budgeted forwards {:?}; budgeted steps {} (mixed {}), \
         planned prefill tokens {}",
        classic.forward_lengths,
        budgeted.forward_lengths,
        budgeted.budgeted_steps,
        budgeted.budgeted_mixed_steps,
        budgeted.budgeted_prefill_tokens
    );
    for (row, (a, b)) in classic.tokens.iter().zip(&budgeted.tokens).enumerate() {
        let divergence = a.iter().zip(b).position(|(x, y)| x != y);
        eprintln!("request {row}: classic vs budgeted first divergence {divergence:?}");
    }
}
