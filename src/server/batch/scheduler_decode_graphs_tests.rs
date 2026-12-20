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

//! Decode graphs on a real checkpoint (issue #3668).
//!
//! A decode step that is answered by launching a captured CUDA graph must
//! sample exactly what evaluating the step samples. Three arms run the same
//! requests through one scheduler configuration each:
//!
//! - `verify`: every replayed step is also evaluated and the two token rows
//!   compared, so a value frozen into the graph (a host offset, a slot, a
//!   page count) fails the step it first differs on;
//! - `replay` against `eager`: the same replayable step structure, replayed
//!   in one arm and evaluated in the other, must give identical streams;
//! - `replay` against graphs off: informational, because the off arm keeps
//!   the pre-#3668 structure (gather below the fused floor, a per-step plan),
//!   which rounds differently.
//!
//! Requests have different prompt lengths and generate past several page
//! boundaries and one plan tier boundary, so block tables, slots, the page
//! table and the plan all change under the captured graph.
//!
//! `#[ignore]`: needs the GPU and a checkpoint. Run with
//! `cargo test --profile test-fast --features cuda --lib scheduler_decode_graphs -- --ignored --nocapture --test-threads=1`.
//! The checkpoint comes from `MLXCEL_DECODE_GRAPHS_MODEL`, else
//! `models/llama-3.2-1b-instruct-4bit`. `MLXCEL_DECODE_GRAPHS_FP8=1` stores
//! the paged pool as FP8 E4M3 (issue #3666).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use super::*;
use crate::server::config::{DecodeStorageBackend, PreemptionPolicy, ReasoningBudgetOverride};
use crate::server::model_provider::GenerateEvent;
use crate::server::state::BatchMetrics;
use mlxcel_core::cuda_graph_budget::CudaGraphCommitStats;
use mlxcel_core::engine::DecodeGraphStats;
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::step_graph::DecodeGraphMode;

fn skip_or_fail(reason: &str) {
    if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
        panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
    }
    eprintln!("SKIPPED scheduler_decode_graphs: {reason}");
}

fn checkpoint() -> Option<PathBuf> {
    if !mlxcel_core::step_graph::available() {
        skip_or_fail("decode graphs exist on the CUDA backend only");
        return None;
    }
    let path = std::env::var("MLXCEL_DECODE_GRAPHS_MODEL").map_or_else(
        |_| PathBuf::from("models/llama-3.2-1b-instruct-4bit"),
        PathBuf::from,
    );
    if path.join("config.json").exists() {
        Some(path)
    } else {
        skip_or_fail(&format!(
            "no checkpoint at {} (set MLXCEL_DECODE_GRAPHS_MODEL)",
            path.display()
        ));
        None
    }
}

fn fp8_arm() -> bool {
    std::env::var("MLXCEL_DECODE_GRAPHS_FP8").is_ok_and(|v| v == "1")
}

fn options(max_tokens: usize) -> ServerGenerateOptions {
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

const TOPICS: [&str; 8] = [
    "tides", "bridges", "bread", "comets", "rivers", "clocks", "maps", "glass",
];

/// One prompt per row, each a few tokens longer than the last, so rows cross
/// page boundaries on different steps.
fn prompts(tokenizer: &MlxcelTokenizer, rows: usize, filler_words: usize) -> Vec<Vec<i32>> {
    (0..rows)
        .map(|i| {
            let filler = vec!["background"; filler_words + 3 * (i % 11)].join(" ");
            let topic = TOPICS[i % TOPICS.len()];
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

struct Arm {
    mode: DecodeGraphMode,
    capacity: usize,
    slab_blocks: usize,
    backend: DecodeStorageBackend,
    max_bucket: Option<usize>,
    /// Words of filler in the shortest prompt.
    filler_words: usize,
    /// Run without the lookahead pipeline (`MLXCEL_FORCE_SYNC`).
    force_sync: bool,
    /// Pipelined decode graphs (#3669, `MLXCEL_DECODE_GRAPH_PIPELINE`);
    /// `false` keeps every replay synchronous, as #3668 shipped it.
    pipeline: bool,
    /// Stream routed requests through an output thread (#3669 item 3).
    output_thread: bool,
}

impl Arm {
    fn new(mode: DecodeGraphMode, capacity: usize) -> Self {
        Self {
            mode,
            capacity,
            // Room for every row's blocks in one slab per layer: a second
            // slab takes a layer off the fused read.
            slab_blocks: (capacity * 16).max(512),
            backend: DecodeStorageBackend::Auto,
            max_bucket: None,
            filler_words: 24,
            force_sync: false,
            pipeline: true,
            output_thread: false,
        }
    }
}

fn scheduler(path: &std::path::Path, arm: &Arm) -> BatchScheduler {
    let _runtime = crate::initialize_runtime();
    let (model, tokenizer) = crate::load_model(path).expect("load checkpoint");
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        model,
        tokenizer,
        Vec::new(),
        rx,
        arm.capacity,
        arm.capacity.max(8),
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        arm.backend,
    )
    .with_paged_slab_blocks(Some(vec![arm.slab_blocks]));
    let mut sched = if fp8_arm() {
        sched.with_kv_cache_mode(mlxcel_core::cache::KVCacheMode::Fp8E4m3)
    } else {
        sched
    };
    sched.decode_graph_mode = arm.mode;
    sched.decode_graph_max_bucket = arm.max_bucket;
    sched.decode_graph_pipeline = arm.pipeline;
    if arm.force_sync {
        sched.lookahead_force_sync = true;
    }
    if arm.output_thread {
        sched.output_worker = Some(
            crate::server::batch::output_thread::OutputWorker::spawn(
                Arc::clone(&sched.tokenizer),
                None,
            )
            .expect("spawn the output thread"),
        );
    }
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

fn enqueue(
    sched: &mut BatchScheduler,
    prompt: &[i32],
    options: ServerGenerateOptions,
) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt.to_vec()),
        options,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    rx
}

/// What one arm did.
struct Outcome {
    tokens: Vec<Vec<i32>>,
    stats: Option<DecodeGraphStats>,
    /// Decode ticks that ran every row.
    full_steps: usize,
    /// Graph launches per step over the steps that were replays, as
    /// `(launches, steps)`.
    replay_launches: (u64, u64),
}

/// Run `rows` requests of `max_tokens` tokens to completion.
fn run_arm(
    path: &std::path::Path,
    arm: &Arm,
    rows: usize,
    max_tokens: usize,
    tweak: &dyn Fn(&mut ServerGenerateOptions, &MlxcelTokenizer),
) -> Outcome {
    let mut sched = scheduler(path, arm);
    let prompts = prompts(&sched.tokenizer, rows, arm.filler_words);
    let rxs: Vec<_> = prompts
        .iter()
        .map(|p| {
            let mut options = options(max_tokens);
            tweak(&mut options, &sched.tokenizer);
            enqueue(&mut sched, p, options)
        })
        .collect();
    let mut full_steps = 0;
    let mut replay_launches = (0u64, 0u64);
    for _ in 0..(max_tokens * 8 + 64 * rows) {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.discard_lookahead();
                sched.execute_prefill(id);
            }
            BatchSchedulerAction::Decode(ids) => {
                full_steps += usize::from(ids.len() == rows);
                let replays = sched.decode_graph_stats().map_or(0, |s| s.replays);
                let launches = CudaGraphCommitStats::snapshot().map_or(0, |s| s.graphs_launched);
                sched.execute_decode_step(&ids);
                if sched.decode_graph_stats().map_or(0, |s| s.replays) == replays + 1 {
                    let after = CudaGraphCommitStats::snapshot().map_or(0, |s| s.graphs_launched);
                    replay_launches.0 += after - launches;
                    replay_launches.1 += 1;
                }
            }
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    let tokens = rxs
        .iter()
        .map(|rx| {
            rx.try_iter()
                .find_map(|event| match event {
                    GenerateEvent::Done(result) => Some(result.generated_token_ids),
                    GenerateEvent::Error(err) => panic!("generation error: {err}"),
                    _ => None,
                })
                .expect("request finished")
        })
        .collect();
    if let Some(buffers) = sched.step_input_buffers() {
        let stats = buffers.stats();
        assert_eq!(stats.rejected, 0, "every step fit the step-input buffers");
        assert_eq!(stats.unevaluated, 0, "no staged array was left unread");
    }
    if let Some(err) = sched
        .engine
        .decode_graphs()
        .and_then(|graphs| graphs.last_capture_error())
    {
        eprintln!("last capture error: {err}");
    }
    Outcome {
        tokens,
        stats: sched.decode_graph_stats(),
        full_steps,
        replay_launches,
    }
}

fn plain(_: &mut ServerGenerateOptions, _: &MlxcelTokenizer) {}

/// Replay against evaluation for `rows` requests in a scheduler of
/// `capacity` rows.
fn replay_matches_eager(rows: usize, capacity: usize, max_tokens: usize) {
    replay_matches_eager_with(rows, capacity, max_tokens, 24, &plain);
}

fn replay_matches_eager_with(
    rows: usize,
    capacity: usize,
    max_tokens: usize,
    filler_words: usize,
    plain: &dyn Fn(&mut ServerGenerateOptions, &MlxcelTokenizer),
) {
    let arm = |mode| {
        let mut arm = Arm::new(mode, capacity);
        arm.filler_words = filler_words;
        // Room for the longer prompts' pages in one slab per layer.
        arm.slab_blocks = arm.slab_blocks.max(rows * (filler_words / 16 + 24));
        arm
    };
    let Some(path) = checkpoint() else {
        return;
    };

    let verify = run_arm(
        &path,
        &arm(DecodeGraphMode::Verify),
        rows,
        max_tokens,
        plain,
    );
    let stats = verify.stats.expect("decode graphs are on");
    eprintln!(
        "rows {rows}: verify {stats:?}, {} full steps",
        verify.full_steps
    );
    assert_eq!(stats.verify_mismatches, 0);
    assert_eq!(stats.parameter_mismatches, 0, "{stats:?}");
    if rows > 32 && stats.captures > 0 && stats.graphs == 0 && stats.replays == 0 {
        // The captured graph held more step buffers than the per-engine byte
        // cap allows (a large vocabulary times this many rows), so it was
        // dropped and the bucket runs eagerly from then on, as designed.
        // Every step still evaluated to the same tokens as `Verify` checks.
        eprintln!(
            "SKIPPED replay at {rows} rows: the graph is over the byte cap for this checkpoint \
             (the largest bucket that fits is smaller); verify {stats:?}"
        );
        return;
    }
    assert!(
        stats.replays as usize * 2 > verify.full_steps,
        "most steps were replayed and checked ({stats:?}, {} steps)",
        verify.full_steps
    );

    let replay = run_arm(
        &path,
        &arm(DecodeGraphMode::ReplayAlways),
        rows,
        max_tokens,
        plain,
    );
    let stats = replay.stats.expect("decode graphs are on");
    eprintln!(
        "rows {rows}: replay {stats:?}, {} full steps, {} graph launches over {} replayed steps",
        replay.full_steps, replay.replay_launches.0, replay.replay_launches.1
    );
    assert!(
        stats.replays as usize * 10 >= replay.full_steps * 8,
        "at least 80% of the steps were replayed ({stats:?}, {} steps)",
        replay.full_steps
    );
    assert_eq!(
        replay.replay_launches.0, replay.replay_launches.1,
        "a replayed step is one CUDA graph launch"
    );
    // The replay arm pipelines (#3669); the synchronous replay #3668 shipped
    // must sample the same tokens.
    assert!(
        stats.pipelined_replays * 2 > stats.replays,
        "most replays were pipelined ({stats:?})"
    );
    let mut sync_arm = arm(DecodeGraphMode::ReplayAlways);
    sync_arm.pipeline = false;
    let sync_replay = run_arm(&path, &sync_arm, rows, max_tokens, plain);
    let sync_stats = sync_replay.stats.expect("decode graphs are on");
    assert_eq!(sync_stats.pipelined_replays, 0, "{sync_stats:?}");
    assert_eq!(
        replay.tokens, sync_replay.tokens,
        "pipelined and synchronous replay sample the same tokens"
    );

    let eager = run_arm(
        &path,
        &arm(DecodeGraphMode::Structure),
        rows,
        max_tokens,
        plain,
    );
    assert_eq!(eager.stats.map(|s| (s.replays, s.captures)), Some((0, 0)));
    for (row, (replayed, evaluated)) in replay.tokens.iter().zip(&eager.tokens).enumerate() {
        assert_eq!(
            replayed.len(),
            max_tokens,
            "request {row} ran to max_tokens"
        );
        assert_eq!(
            replayed, evaluated,
            "request {row}: a replayed step sampled another token than its evaluation"
        );
    }
    assert_eq!(verify.tokens, replay.tokens, "verify and replay agree");

    let off = run_arm(&path, &arm(DecodeGraphMode::Off), rows, max_tokens, plain);
    assert!(off.stats.is_none(), "graphs off constructs nothing");
    let same = replay
        .tokens
        .iter()
        .zip(&off.tokens)
        .filter(|(a, b)| a == b)
        .count();
    let prefix: usize = replay
        .tokens
        .iter()
        .zip(&off.tokens)
        .map(|(a, b)| a.iter().zip(b).take_while(|(x, y)| x == y).count())
        .min()
        .unwrap_or(0);
    eprintln!(
        "rows {rows}: replay vs graphs off (pre-#3668 step structure): {same}/{rows} requests \
         identical over {max_tokens} tokens, shortest common prefix {prefix}"
    );
}

/// Long enough to cross the 8-page plan tier (256 tokens at 32 per page).
const LONG: usize = 280;

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn bucket_1_replays_what_it_evaluates() {
    replay_matches_eager(1, 4, LONG);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn bucket_4_replays_what_it_evaluates() {
    replay_matches_eager(4, 4, LONG);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn three_rows_padded_to_bucket_4_replay_what_they_evaluate() {
    replay_matches_eager(3, 8, LONG);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn bucket_8_replays_what_it_evaluates() {
    replay_matches_eager(8, 8, LONG);
}

/// Prompts of about a thousand tokens that generate past 1024: on Gemma 4
/// with paged sliding state the sliding layers' windows fill and start
/// retiring blocks under the captured graph, and on every family the step
/// crosses the 32-page plan tier.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_context_that_crosses_1024_tokens_replays_what_it_evaluates() {
    replay_matches_eager_with(2, 4, 200, 900, &plain);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn bucket_32_replays_what_it_evaluates() {
    replay_matches_eager(32, 32, 120);
}

#[test]
#[ignore = "needs a real checkpoint, the CUDA backend and memory for 256 rows"]
fn bucket_256_replays_what_it_evaluates() {
    replay_matches_eager(256, 256, 72);
}

/// Device addresses of the first and last layer's K and V slabs.
fn slab_addresses(sched: &BatchScheduler) -> Vec<usize> {
    let pool = sched.engine.pool().paged_pool_ref().expect("paged pool");
    let layers = pool.layout().num_layers;
    [0, layers - 1]
        .into_iter()
        .flat_map(|layer| {
            let (k, v) = pool.single_slab_tensors(layer).expect("one slab per layer");
            [
                mlxcel_core::step_graph::array_address(k),
                mlxcel_core::step_graph::array_address(v),
            ]
        })
        .collect()
}

/// Three requests decode and replay, then a fourth is admitted. Returns
/// every request's tokens, the slab addresses before the admission and at
/// the end, and the final counters.
fn admit_between_replays(
    path: &std::path::Path,
    mode: DecodeGraphMode,
) -> (
    Vec<Vec<i32>>,
    Vec<usize>,
    Vec<usize>,
    Option<DecodeGraphStats>,
) {
    const TOKENS: usize = 150;
    let mut sched = scheduler(path, &Arm::new(mode, 8));
    let prompts = prompts(&sched.tokenizer, 4, 24);
    let mut rxs: Vec<_> = prompts[..3]
        .iter()
        .map(|p| enqueue(&mut sched, p, options(TOKENS)))
        .collect();
    let tick = |sched: &mut BatchScheduler| match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.discard_lookahead();
            sched.execute_prefill(id);
            sched.finalize_completed();
            true
        }
        BatchSchedulerAction::Decode(ids) => {
            sched.execute_decode_step(&ids);
            sched.finalize_completed();
            true
        }
        BatchSchedulerAction::Idle => false,
        other => panic!("unexpected scheduler action {other:?}"),
    };
    for _ in 0..40 {
        assert!(
            tick(&mut sched),
            "the first three requests are still decoding"
        );
    }
    let before = slab_addresses(&sched);
    // The new request's prefill writes fresh blocks through `slice_update`,
    // which keeps the slab in place only while the pool is its sole owner.
    rxs.push(enqueue(&mut sched, &prompts[3], options(TOKENS)));
    for _ in 0..(TOKENS * 8) {
        if !tick(&mut sched) {
            break;
        }
    }
    let after = slab_addresses(&sched);
    let tokens = rxs
        .iter()
        .map(|rx| {
            rx.try_iter()
                .find_map(|event| match event {
                    GenerateEvent::Done(result) => Some(result.generated_token_ids),
                    GenerateEvent::Error(err) => panic!("generation error: {err}"),
                    _ => None,
                })
                .expect("request finished")
        })
        .collect();
    (tokens, before, after, sched.decode_graph_stats())
}

/// A captured graph must not co-own a pool slab: the prefill of a request
/// admitted after replays began would then copy every slab (MLX donates a
/// buffer to `slice_update` only from its sole owner), moving it away from
/// the address every graph holds.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_request_admitted_between_replays_leaves_the_pool_slabs_in_place() {
    let Some(path) = checkpoint() else {
        return;
    };
    let (replayed, before, after, stats) =
        admit_between_replays(&path, DecodeGraphMode::ReplayAlways);
    let stats = stats.expect("decode graphs are on");
    eprintln!("admission between replays: {stats:?}, slabs {before:x?} -> {after:x?}");
    assert!(before.iter().all(|&address| address != 0));
    assert_eq!(
        before, after,
        "a pool slab moved after the admission ({stats:?})"
    );
    assert!(
        stats.replays > 150,
        "replays continued in both buckets ({stats:?})"
    );
    assert!(stats.captures <= 6, "no capture churn ({stats:?})");

    let (evaluated, eager_before, eager_after, _) =
        admit_between_replays(&path, DecodeGraphMode::Structure);
    assert_eq!(
        eager_before, eager_after,
        "the eager arm keeps its slabs too"
    );
    assert_eq!(
        replayed, evaluated,
        "replay and evaluation agree across the admission"
    );
}

/// A step outside the eligibility rule never reaches a graph: nothing is
/// captured or replayed, and the requests finish through the eager step.
fn runs_eagerly(arm: Arm, tweak: &dyn Fn(&mut ServerGenerateOptions, &MlxcelTokenizer)) {
    let Some(path) = checkpoint() else {
        return;
    };
    let out = run_arm(&path, &arm, 4, 24, tweak);
    assert!(out.tokens.iter().all(|t| t.len() == 24));
    assert!(out.full_steps >= 20);
    let touched = out
        .stats
        .map_or((0, 0, 0), |s| (s.replays, s.captures, s.misses));
    assert_eq!(
        touched,
        (0, 0, 0),
        "an ineligible step reached the decode graphs"
    );
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_stochastic_draw_runs_eagerly() {
    runs_eagerly(Arm::new(DecodeGraphMode::ReplayAlways, 4), &|o, _| {
        o.sampling.temperature = 0.8;
        o.sampling.top_k = 40;
        o.sampling.top_p = 0.95;
    });
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_penalty_runs_eagerly() {
    runs_eagerly(Arm::new(DecodeGraphMode::ReplayAlways, 4), &|o, _| {
        o.sampling.repetition_penalty = 1.2;
    });
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn logprobs_run_eagerly() {
    runs_eagerly(Arm::new(DecodeGraphMode::ReplayAlways, 4), &|o, _| {
        o.logprobs.enabled = true;
        o.logprobs.top_k = 2;
    });
}

/// A token bias is staged data (the ids and the per-row values), so a biased
/// step replays. Every arm of these tests already carries one: `ignore_eos`
/// biases the end-of-sequence ids. Here two rows add a request `logit_bias`.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_request_logit_bias_replays_what_it_evaluates() {
    replay_matches_eager_with(4, 4, 96, 24, &|o, _| {
        o.logit_bias = vec![(1000, -5.0), (279, -100.0), (264, 3.0)];
    });
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_structured_output_mask_runs_eagerly() {
    runs_eagerly(
        Arm::new(DecodeGraphMode::ReplayAlways, 4),
        &|o, tokenizer| {
            o.ignore_eos = false;
            o.structured = Some(
            crate::server::structured::build_json_schema_constraint(
                tokenizer,
                serde_json::json!({"type": "array", "items": {"type": "integer"}, "minItems": 64}),
            )
            .expect("compile schema"),
        );
        },
    );
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn dense_caches_run_eagerly() {
    let Some(path) = checkpoint() else {
        return;
    };
    let mut arm = Arm::new(DecodeGraphMode::ReplayAlways, 4);
    arm.backend = DecodeStorageBackend::Dense;
    // A family with scheduler-owned sliding layers keeps them in the pool in
    // test builds whatever the storage backend says (`cfg!(test)` forces
    // paged sliding), so its rows are pool-backed and graph eligible. Only a
    // model whose caches are truly dense can show the dense fallback.
    if scheduler(&path, &arm).paged_sliding_family() {
        // Not `skip_or_fail`: the model is present, the test does not apply.
        eprintln!(
            "SKIPPED dense_caches_run_eagerly: {} stores its sliding layers in the pool in test \
             builds, so its rows are not dense; run the dense fallback on a plain-cache family \
             such as Llama",
            path.display()
        );
        return;
    }
    runs_eagerly(arm, &plain);
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_bucket_over_the_cap_runs_eagerly() {
    let mut arm = Arm::new(DecodeGraphMode::ReplayAlways, 4);
    arm.max_bucket = Some(2);
    runs_eagerly(arm, &plain);
}

/// Whether the lookahead pipeline can run a decode tick of this checkpoint:
/// one greedy row after its prefill, asked of the scheduler's own gate.
fn pipeline_can_run(path: &std::path::Path) -> bool {
    let mut sched = scheduler(path, &Arm::new(DecodeGraphMode::Replay, 4));
    let prompt = prompts(&sched.tokenizer, 1, 24).remove(0);
    let _rx = enqueue(&mut sched, &prompt, options(8));
    match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.execute_prefill(id);
            sched.lookahead_params(&[id]).is_some()
        }
        other => panic!("unexpected scheduler action {other:?}"),
    }
}

/// The default mode replays multi-row ticks on the lookahead pipeline
/// (#3669): step n+1's graph is launched before step n's tokens are read, so
/// nearly every replay is a pipelined one. With pipelined graphs off it is
/// #3668's routing: a multi-row tick the pipeline can run stays eager, a
/// single row replays synchronously, and with the pipeline forced off every
/// tick is a synchronous graph tick again.
#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn the_default_mode_pipelines_multi_row_replays() {
    let Some(path) = checkpoint() else {
        return;
    };
    let four = run_arm(&path, &Arm::new(DecodeGraphMode::Replay, 4), 4, 96, &plain);
    let stats = four.stats.expect("decode graphs are on");
    eprintln!("default mode, four rows: {stats:?}");
    assert!(
        (stats.pipelined_replays as usize) * 10 > four.full_steps * 8,
        "four rows replay on the pipeline ({stats:?}, {} steps)",
        four.full_steps
    );
    assert!(stats.captures <= 4, "no capture churn ({stats:?})");
    assert!(four.tokens.iter().all(|t| t.len() == 96));

    let one = run_arm(&path, &Arm::new(DecodeGraphMode::Replay, 4), 1, 96, &plain);
    let stats = one.stats.expect("decode graphs are on");
    eprintln!("default mode, one row: {stats:?}");
    assert!(
        stats.pipelined_replays > 80,
        "a single row replays on the pipeline ({stats:?})"
    );

    let mut unpipelined = Arm::new(DecodeGraphMode::Replay, 4);
    unpipelined.pipeline = false;
    let four = run_arm(&path, &unpipelined, 4, 96, &plain);
    let stats = four.stats.expect("decode graphs are on");
    eprintln!("pipelined graphs off, four rows: {stats:?}");
    assert_eq!(stats.pipelined_replays, 0);
    if pipeline_can_run(&path) {
        assert!(
            (stats.replays as usize) * 10 < four.full_steps,
            "four rows decode through the eager lookahead pipeline ({stats:?}, {} steps)",
            four.full_steps
        );
    } else {
        // A family the eager pipeline cannot unwind (Gemma 4's
        // scheduler-owned state) has nothing to yield to.
        eprintln!("{} cannot run the eager lookahead pipeline", path.display());
        assert!(
            (stats.replays as usize) * 10 > four.full_steps * 8,
            "without the pipeline four rows replay ({stats:?}, {} steps)",
            four.full_steps
        );
    }

    let mut sync = Arm::new(DecodeGraphMode::Replay, 4);
    sync.force_sync = true;
    let four = run_arm(&path, &sync, 4, 96, &plain);
    let stats = four.stats.expect("decode graphs are on");
    assert!(
        stats.replays > 80,
        "without the pipeline four rows replay ({stats:?})"
    );
    assert_eq!(stats.pipelined_replays, 0);
}

#[path = "scheduler_decode_graph_pipeline_tests.rs"]
mod pipeline;

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn graphs_off_constructs_nothing() {
    let Some(path) = checkpoint() else {
        return;
    };
    let out = run_arm(&path, &Arm::new(DecodeGraphMode::Off, 4), 4, 24, &plain);
    assert!(out.stats.is_none());
    assert!(out.tokens.iter().all(|t| t.len() == 24));
}

#[test]
#[ignore = "needs a real checkpoint and the CUDA backend"]
fn a_speculative_dispatch_keeps_the_tick_off_the_graphs() {
    let Some(path) = checkpoint() else {
        return;
    };
    let arm = Arm::new(DecodeGraphMode::ReplayAlways, 4);
    let mut sched = scheduler(&path, &arm);
    let prompts = prompts(&sched.tokenizer, 2, 8);
    let _rxs: Vec<_> = prompts
        .iter()
        .map(|p| enqueue(&mut sched, p, options(16)))
        .collect();
    let mut ids = Vec::new();
    for _ in 0..64 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(step) => {
                sched.execute_decode_step(&step);
                if step.len() == 2 {
                    ids = step;
                    break;
                }
            }
            _ => break,
        }
    }
    assert_eq!(ids.len(), 2, "both requests decode together");
    let decline = sched.decode_graph_decline(&ids);
    assert!(
        decline.is_none(),
        "a plain greedy tick is a graph tick (declined: {decline:?})"
    );
    sched.speculative_dispatch = crate::server::SpeculativeDispatch::Mtp {
        draft_model_path: PathBuf::from("unused"),
        block_size: 4,
        block_size_source: crate::cli::draft_block_policy::BlockSizeSource::Override,
        user_requested_explicit_kind: true,
    };
    assert!(
        sched.decode_graph_tick(&ids).is_err(),
        "an MTP dispatch drives its own decode loop"
    );
}
