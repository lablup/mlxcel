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

//! Idle sleep must not leave an MLX stream behind per wake (issue #4357).
//!
//! With `--sleep-idle-seconds` the model worker frees the model when idle and
//! loads it again on the next request, on one thread that lives as long as the
//! server. MLX keeps every stream a thread resolves until the thread exits, and
//! on ROCm each stream owns a HIP stream and an OS thread, so a stream per wake
//! grew the process without bound.
//!
//! The test runs in process because no route reports the encoder counters. The
//! stream counts are checked on ROCm only; the replies and the memory released
//! by each sleep are checked on every backend. It skips when the
//! `qwen3-0.6b-4bit` checkpoint is absent.
//!
//! ```sh
//! RUST_LOG=mlxcel::server=info cargo test --features rocm \
//!     --test server_idle_sleep_stream_reuse -- --test-threads=1 --nocapture
//! ```

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{apply_server_mlx_cache_defaults, repo_model_dir};
use mlxcel::server::batch::{BatchObservability, RequestPriority};
use mlxcel::server::{BatchMetrics, ModelProvider, ServerConfig, ServerGenerateOptions};
use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use mlxcel_core::rocm_encoders::encoder_stats;

const MODEL: &str = "qwen3-0.6b-4bit";
/// Wakes after the first load.
const WAKES: usize = 6;
const SLEEP_DEADLINE: Duration = Duration::from_secs(60);

/// What the process held at one point of a cycle.
#[derive(Debug)]
struct Sample {
    live_encoders: u64,
    os_threads: usize,
    active_bytes: u64,
    cache_bytes: u64,
}

impl Sample {
    fn take() -> Self {
        let memory = mlxcel_core::memory::snapshot();
        Self {
            live_encoders: encoder_stats().live(),
            os_threads: std::fs::read_dir("/proc/self/task")
                .map(Iterator::count)
                .unwrap_or(0),
            active_bytes: memory.active_bytes,
            cache_bytes: memory.cache_bytes,
        }
    }
}

fn greedy_options() -> ServerGenerateOptions {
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
        max_tokens: 24,
        sampling: mlxcel::SamplingConfig::greedy(),
        stop_sequences: None,
        ignore_eos: false,
        lora_scales: None,
        priority: RequestPriority::Normal,
        logprobs: Default::default(),
        reasoning_budget: Default::default(),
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

fn wait_for_sleep(provider: &ModelProvider) {
    let deadline = Instant::now() + SLEEP_DEADLINE;
    while !provider.is_sleeping() {
        assert!(
            Instant::now() < deadline,
            "the worker never entered idle sleep within {SLEEP_DEADLINE:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn idle_sleep_wakes_reuse_one_stream() {
    let model_dir = repo_model_dir(MODEL);
    if !model_dir.exists() {
        eprintln!("skipping: {} not found", model_dir.display());
        return;
    }
    // Shows the worker's own sleep lines when `RUST_LOG` asks for them.
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .try_init();
    apply_server_mlx_cache_defaults();

    let config = ServerConfig {
        sleep_idle_seconds: 1,
        ..Default::default()
    };
    let provider = ModelProvider::new_with_server_config(
        model_dir,
        None,
        &config,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
    )
    .expect("spawn the model worker");

    // Cycle 0 is the first load; every later one starts with a wake.
    let mut replies = Vec::new();
    let mut awake = Vec::new();
    let mut asleep = Vec::new();
    for cycle in 0..=WAKES {
        let reply = provider
            .generate("The capital of France is".to_string(), greedy_options())
            .expect("generation succeeds");
        assert!(
            reply.completion_tokens > 0,
            "cycle {cycle} generated nothing"
        );
        replies.push(reply.text);
        awake.push(Sample::take());
        wait_for_sleep(&provider);
        asleep.push(Sample::take());
        eprintln!("cycle {cycle}: awake {:?}", awake[cycle]);
        eprintln!("cycle {cycle}: asleep {:?}", asleep[cycle]);
    }
    provider
        .shutdown_and_wait(Duration::from_secs(10))
        .expect("the sleeping worker exits");

    for (cycle, reply) in replies.iter().enumerate() {
        assert_eq!(reply, &replies[0], "cycle {cycle} replied differently");
    }

    // Cycle 1 is the first wake; nothing may grow after it.
    let first = &asleep[1];
    for (cycle, sample) in asleep.iter().enumerate().skip(2) {
        assert!(
            sample.active_bytes <= first.active_bytes && sample.cache_bytes <= first.cache_bytes,
            "cycle {cycle} kept more memory asleep: {first:?} -> {sample:?}"
        );
    }
    if gpu_backend_kind() != GpuBackendKind::Rocm {
        eprintln!("stream counts not checked: not running on a ROCm device");
        return;
    }
    for samples in [&awake, &asleep] {
        let first = &samples[1];
        assert!(first.live_encoders > 0, "{first:?}");
        // The thread count comes from `/proc`, so it stays 0 on other systems.
        if cfg!(target_os = "linux") {
            assert!(first.os_threads > 0, "{first:?}");
        }
        for (cycle, sample) in samples.iter().enumerate().skip(2) {
            assert_eq!(
                (sample.live_encoders, sample.os_threads),
                (first.live_encoders, first.os_threads),
                "(encoders, OS threads) changed between wake 1 and wake {cycle}"
            );
        }
    }
}
