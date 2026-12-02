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

//! Allocation-free steady decode on a real checkpoint (issue #3667).
//!
//! Four concurrent requests decode on the scheduler's batched path, and
//! [`mlxcel_core::memory::unified_alloc_count`] must not move across 50
//! steady steps: every per-step input (token ids, RoPE offsets, page tables,
//! KV write slots) comes from the persistent step-input buffers, so the step
//! asks the CUDA allocator for no host-visible buffer. Before #3667 each of
//! those was a host-built array and the count grew by dozens per step.
//!
//! `#[ignore]`: needs the GPU and a checkpoint. Run with
//! `cargo test --profile test-fast --features cuda --lib scheduler_step_inputs -- --ignored --nocapture --test-threads=1`.
//! The checkpoint comes from `MLXCEL_STEP_INPUTS_MODEL`, else
//! `models/llama-3.2-1b-instruct-4bit`. A missing checkpoint or a non-CUDA
//! backend is skipped with a message, and fails instead when
//! `MLXCEL_REQUIRE_MODELS=1`. `MLXCEL_STEP_INPUTS_FP8=1` stores the paged pool
//! as FP8 E4M3 (issue #3666), the `--cache-type-k fp8 --cache-type-v fp8` arm.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use super::*;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, ReasoningBudgetOverride};
use crate::server::model_provider::GenerateEvent;
use crate::server::state::BatchMetrics;
use mlxcel_core::generate::SamplingConfig;

const ROWS: usize = 4;
const WARMUP_STEPS: usize = 40;
const MEASURED_STEPS: usize = 50;
const MAX_TOKENS: usize = WARMUP_STEPS + MEASURED_STEPS + 24;

fn skip_or_fail(reason: &str) {
    if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
        panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
    }
    eprintln!("SKIPPED scheduler_step_inputs: {reason}");
}

fn checkpoint() -> Option<PathBuf> {
    let path = std::env::var("MLXCEL_STEP_INPUTS_MODEL").map_or_else(
        |_| PathBuf::from("models/llama-3.2-1b-instruct-4bit"),
        PathBuf::from,
    );
    if path.join("config.json").exists() {
        Some(path)
    } else {
        skip_or_fail(&format!(
            "no checkpoint at {} (set MLXCEL_STEP_INPUTS_MODEL)",
            path.display()
        ));
        None
    }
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

/// Run scheduler actions until `steps` decode ticks have run all [`ROWS`]
/// rows, returning how many did. Prefills and smaller ticks on the way are
/// executed and not counted.
fn run_full_batch_steps(sched: &mut BatchScheduler, steps: usize) -> usize {
    let mut done = 0;
    for _ in 0..(steps * 8 + 64) {
        if done == steps {
            break;
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => {
                let full = ids.len() == ROWS;
                sched.execute_decode_step(&ids);
                done += usize::from(full);
            }
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    done
}

fn encode_prompts(
    tokenizer: &MlxcelTokenizer,
    topics: &[&str],
    filler_words: usize,
) -> Vec<Vec<i32>> {
    topics
        .iter()
        .enumerate()
        .map(|(i, topic)| {
            let filler = vec!["background"; filler_words].join(" ");
            let text = format!("Request {i}. {filler}\nWrite a long essay about {topic}.\n");
            tokenizer
                .encode(&text, true)
                .expect("tokenize")
                .into_iter()
                .map(|t| t as i32)
                .collect()
        })
        .collect()
}

/// Blocks per layer slab, as the server's memory plan installs for this
/// checkpoint at `--parallel 8 --ctx-size 16384`. The pool's own default of 32
/// would split a layer over several slabs and keep it off the fused read.
const SLAB_BLOCKS: usize = 512;

/// A scheduler over the checkpoint with the server's slab size, and one
/// encoded prompt per topic.
/// Tokens of a padded FP8 run that must match the unpadded run (see
/// `padded_matches_unpadded`).
const FP8_PREFIX: usize = 32;

fn fp8_arm() -> bool {
    std::env::var("MLXCEL_STEP_INPUTS_FP8").is_ok_and(|v| v == "1")
}

fn new_scheduler(
    path: &std::path::Path,
    topics: &[&str],
    filler_words: usize,
) -> (BatchScheduler, Vec<Vec<i32>>) {
    let _runtime = crate::initialize_runtime();
    let (model, tokenizer) = crate::load_model(path).expect("load checkpoint");
    let prompts = encode_prompts(&tokenizer, topics, filler_words);
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        model,
        tokenizer,
        Vec::new(),
        rx,
        ROWS,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        DecodeStorageBackend::Auto,
    )
    .with_paged_slab_blocks(Some(vec![SLAB_BLOCKS]));
    let mut sched = if fp8_arm() {
        sched.with_kv_cache_mode(mlxcel_core::cache::KVCacheMode::Fp8E4m3)
    } else {
        sched
    };
    // These tests count the eager step's allocations and its gather or fused
    // read choice (#3667). A decode-graph step always takes the fused read and
    // plans it per page tier (#3668), so it is covered by
    // `scheduler_decode_graphs_tests`, not here.
    sched.decode_graph_mode = mlxcel_core::step_graph::DecodeGraphMode::Off;
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    (sched, prompts)
}

/// `filler_words` pads every prompt: a few words keep the batch below the
/// fused paged read's token floor (the gather path), a few hundred put it
/// above (the fused v2 launch, `fused == Some(true)`). `None` skips the
/// path check, for a checkpoint whose decode path is not the pooled Llama one
/// (Gemma 4: scheduler-owned paged sliding state by default, dense with
/// `MLXCEL_PAGED_SLIDING=0`).
fn run(filler_words: usize, lookahead: bool, fused: Option<bool>) {
    let Some(before_any) = mlxcel_core::memory::unified_alloc_stats() else {
        skip_or_fail("the unified allocation counter exists on the CUDA backend only");
        return;
    };
    let Some(path) = checkpoint() else {
        return;
    };
    let (mut sched, prompts) = new_scheduler(
        &path,
        &["tides", "bridges", "bread", "comets"],
        filler_words,
    );
    sched.lookahead_force_sync = !lookahead;

    let _rxs: Vec<_> = prompts.iter().map(|p| enqueue(&mut sched, p)).collect();
    assert_eq!(
        run_full_batch_steps(&mut sched, WARMUP_STEPS),
        WARMUP_STEPS,
        "the warmup decoded {ROWS} rows per step"
    );
    let paged_before = mlxcel_core::cache::paged_batch_decode_stats();
    let before = mlxcel_core::memory::unified_alloc_stats().expect("CUDA backend");
    let inputs_before = sched
        .step_input_buffers()
        .map(|b| (b.stats(), b.device_address()));
    assert_eq!(
        run_full_batch_steps(&mut sched, MEASURED_STEPS),
        MEASURED_STEPS,
        "the measured window decoded {ROWS} rows per step"
    );
    let after = mlxcel_core::memory::unified_alloc_stats().expect("CUDA backend");
    let paged_after = mlxcel_core::cache::paged_batch_decode_stats();
    eprintln!(
        "filler {filler_words}, lookahead {lookahead}: unified requests {} -> {} (+{}), moves {} -> {} (+{}), \
         driver allocs +{}, since process start {:?}; paged v2 launches +{}, gather fallbacks +{}",
        before.requests,
        after.requests,
        after.requests - before.requests,
        before.moves,
        after.moves,
        after.moves - before.moves,
        after.driver_allocs - before.driver_allocs,
        before_any,
        paged_after.v2_launches - paged_before.v2_launches,
        paged_after.gather_fallbacks - paged_before.gather_fallbacks,
    );
    let v2 = paged_after.v2_launches - paged_before.v2_launches;
    let gathers = paged_after.gather_fallbacks - paged_before.gather_fallbacks;
    match fused {
        Some(true) => assert!(
            v2 > 0 && gathers == 0,
            "the fused paged read served the window"
        ),
        Some(false) => assert!(gathers > 0 && v2 == 0, "the gather path served the window"),
        None => {}
    }
    // With `MLXCEL_STEP_INPUTS=0` the scheduler has no buffers and the count
    // below grows by a couple of hundred per step, as it did before #3667.
    if let (Some((stats_before, address)), Some(buffers)) =
        (inputs_before, sched.step_input_buffers())
    {
        let stats = buffers.stats();
        eprintln!("step inputs before {stats_before:?}\nstep inputs after  {stats:?}");
        assert_eq!(buffers.device_address(), address, "the buffer never moves");
        assert!(stats.steps - stats_before.steps >= MEASURED_STEPS as u64);
        assert!(stats.staged_arrays > stats_before.staged_arrays);
        assert_eq!(stats.rejected, 0, "every step fit the buffer");
        assert_eq!(
            stats.unevaluated, 0,
            "every staged array was read in its own step"
        );
        assert_eq!(
            stats.uploads - stats_before.uploads,
            stats.steps - stats_before.steps,
            "one upload per decode step"
        );
    }
    assert_eq!(
        (after.requests + after.moves) - (before.requests + before.moves),
        0,
        "{MEASURED_STEPS} steady decode steps of a {ROWS}-row batch asked the CUDA allocator for \
         unified buffers"
    );
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn steady_decode_requests_no_unified_buffers_on_the_gather_path() {
    run(8, false, Some(false));
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn steady_decode_requests_no_unified_buffers_on_the_fused_path() {
    run(600, false, Some(true));
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn steady_decode_requests_no_unified_buffers_with_the_lookahead_pipeline() {
    run(600, true, Some(true));
}

/// For a checkpoint named by `MLXCEL_STEP_INPUTS_MODEL` whose decode path is
/// its own (Gemma 4 paged sliding, or dense under `MLXCEL_PAGED_SLIDING=0`).
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn steady_decode_requests_no_unified_buffers_on_the_checkpoints_own_path() {
    run(200, false, None);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn steady_decode_requests_no_unified_buffers_on_the_checkpoints_own_path_with_lookahead() {
    run(200, true, None);
}

/// Tick until the scheduler is idle and return each request's tokens.
fn drain(sched: &mut BatchScheduler, rxs: &[mpsc::Receiver<GenerateEvent>]) -> Vec<Vec<i32>> {
    for _ in 0..(MAX_TOKENS * 8) {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    rxs.iter()
        .map(|rx| {
            rx.try_iter()
                .find_map(|event| match event {
                    GenerateEvent::Done(result) => Some(result.generated_token_ids),
                    GenerateEvent::Error(err) => panic!("generation error: {err}"),
                    _ => None,
                })
                .expect("request finished")
        })
        .collect()
}

/// Three requests decode in the 4-row bucket with one pad row. Their greedy
/// token streams must equal the ones the same scheduler produces with
/// padding off, where the forward runs three rows.
fn padded_matches_unpadded(filler_words: usize, lookahead: bool) {
    if mlxcel_core::memory::unified_alloc_stats().is_none() {
        skip_or_fail("decode padding exists on the CUDA backend only");
        return;
    }
    let Some(path) = checkpoint() else {
        return;
    };
    let (mut sched, prompts) = new_scheduler(&path, &["tides", "bridges", "bread"], filler_words);
    sched.lookahead_force_sync = !lookahead;
    if !sched.decode_padding {
        skip_or_fail("decode padding is switched off (MLXCEL_DECODE_PADDING / MLXCEL_STEP_INPUTS)");
        return;
    }

    let rxs: Vec<_> = prompts.iter().map(|p| enqueue(&mut sched, p)).collect();
    let padded = drain(&mut sched, &rxs);
    let padded_forwards = sched.decode_padded_forwards;
    assert!(
        padded_forwards >= MAX_TOKENS / 2,
        "the three-row steps ran in the four-row bucket ({padded_forwards} padded forwards)"
    );
    assert!(
        sched.decode_pad_rows.is_empty() && sched.engine.pool().active_count() == 0,
        "an idle scheduler holds no pad row"
    );

    sched.decode_padding = false;
    let rxs: Vec<_> = prompts.iter().map(|p| enqueue(&mut sched, p)).collect();
    let unpadded = drain(&mut sched, &rxs);
    assert_eq!(
        sched.decode_padded_forwards, padded_forwards,
        "the second run did not pad"
    );

    for (row, (with_pad, without)) in padded.iter().zip(&unpadded).enumerate() {
        assert_eq!(
            with_pad.len(),
            MAX_TOKENS,
            "request {row} ran to max_tokens"
        );
        // The fused FP8 kernel (#3666) is not batch-shape invariant: with
        // `MLXCEL_STEP_INPUTS=0`, no padding, a request alone and the same
        // request in a batch of three part ways near token 47. So the FP8 arm
        // checks the prefix before that drift; the f16 arm checks every token.
        let keep = if fp8_arm() { FP8_PREFIX } else { MAX_TOKENS };
        assert_eq!(
            with_pad[..keep],
            without[..keep],
            "request {row}: the padded step changed a real row's tokens"
        );
    }
    if let Some(buffers) = sched.step_input_buffers() {
        let stats = buffers.stats();
        assert_eq!(stats.rejected, 0);
        assert_eq!(stats.unevaluated, 0);
    }
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn padded_rows_leave_real_rows_unchanged_on_the_gather_path() {
    padded_matches_unpadded(8, false);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn padded_rows_leave_real_rows_unchanged_on_the_fused_path() {
    padded_matches_unpadded(600, false);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn padded_rows_leave_real_rows_unchanged_with_the_lookahead_pipeline() {
    padded_matches_unpadded(600, true);
}
