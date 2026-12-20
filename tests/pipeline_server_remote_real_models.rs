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

mod common;

use std::net::TcpListener;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{repo_model_dir, test_cluster_auth};
use mlxcel::SamplingConfig;
use mlxcel::distributed::TransportBackend;
use mlxcel::distributed::pipeline::{
    RemotePipelineRuntimeConfig, RemoteStageServiceConfig, RemoteStageServiceHandle,
    StageAssignment, resolve_in_process_pipeline_num_layers,
};
use mlxcel::server::batch::{BatchObservability, RequestPriority};
use mlxcel::server::{
    BatchMetrics, ModelProvider, PipelineParallelRuntimeConfig, ServerConfig,
    ServerGenerateOptions, WORKER_EXIT_TIMEOUT,
};

fn reserve_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().expect("local addr").port();
    drop(listener);
    port
}

fn wait_for_loaded(provider: &ModelProvider) {
    let deadline = Instant::now() + Duration::from_secs(90);
    while Instant::now() < deadline {
        if provider.is_loaded() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!("model provider did not finish loading within 90s");
}

fn two_stage_assignments(num_layers: usize, split: usize) -> [StageAssignment; 2] {
    [
        StageAssignment {
            stage_index: 0,
            device_id: "stage-0".to_string(),
            layer_range: 0..split,
            has_embedding: true,
            has_lm_head: false,
            estimated_memory_bytes: 0,
        },
        StageAssignment {
            stage_index: 1,
            device_id: "stage-1".to_string(),
            layer_range: split..num_layers,
            has_embedding: false,
            has_lm_head: true,
            estimated_memory_bytes: 0,
        },
    ]
}

fn assert_remote_coordinator_matches_dense_baseline(
    model_name: &str,
    prompt: &str,
    split_override: Option<usize>,
) {
    let model_dir = repo_model_dir(model_name);
    if !model_dir.exists() {
        eprintln!(
            "Skipping test: model directory not found at {}",
            model_dir.display()
        );
        return;
    }

    let num_layers = resolve_in_process_pipeline_num_layers(&model_dir).unwrap();
    let assignments = two_stage_assignments(num_layers, split_override.unwrap_or(num_layers / 2));

    let auth = test_cluster_auth();
    let coordinator_addr = format!("127.0.0.1:{}", reserve_port());
    let stage0_addr = format!("127.0.0.1:{}", reserve_port());
    let stage1_addr = format!("127.0.0.1:{}", reserve_port());

    let stage1 = RemoteStageServiceHandle::spawn(RemoteStageServiceConfig {
        model_dir: model_dir.clone(),
        bind_address: stage1_addr.clone(),
        transport_backend: TransportBackend::Tcp,
        stage_assignment: assignments[1].clone(),
        num_stages: 2,
        coordinator_peer: coordinator_addr.clone(),
        upstream_peer: Some(stage0_addr.clone()),
        downstream_peer: None,
        auth: Arc::clone(&auth),
    })
    .unwrap();
    let stage0 = RemoteStageServiceHandle::spawn(RemoteStageServiceConfig {
        model_dir: model_dir.clone(),
        bind_address: stage0_addr.clone(),
        transport_backend: TransportBackend::Tcp,
        stage_assignment: assignments[0].clone(),
        num_stages: 2,
        coordinator_peer: coordinator_addr.clone(),
        upstream_peer: None,
        downstream_peer: Some(stage1_addr.clone()),
        auth: Arc::clone(&auth),
    })
    .unwrap();

    let dense_provider = ModelProvider::new_with_server_config(
        model_dir.clone(),
        None,
        &ServerConfig::default(),
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
    )
    .unwrap();
    let remote_provider = ModelProvider::new_with_server_config(
        model_dir.clone(),
        None,
        &ServerConfig {
            pipeline_parallel_runtime: Some(PipelineParallelRuntimeConfig::RemoteCoordinator(
                RemotePipelineRuntimeConfig {
                    stage_peers: vec![stage0_addr.clone(), stage1_addr.clone()],
                    transport_backend: TransportBackend::Tcp,
                    bind_address: coordinator_addr,
                    stage_timeout: Duration::from_secs(30),
                    auth,
                    vocab_size: None,
                },
            )),
            ..ServerConfig::default()
        },
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
    )
    .unwrap();

    wait_for_loaded(&dense_provider);
    wait_for_loaded(&remote_provider);

    let options = ServerGenerateOptions {
        diffusion: Default::default(),
        n_indent: 0,
        t_max_predict_ms: None,
        reasoning_budget_message: None,
        retention: Default::default(),
        dry_breaker_strings: None,
        logit_bias: Vec::new(),
        logit_bias_texts: Vec::new(),
        post_sampling_probs: false,
        max_tokens: 8,
        sampling: SamplingConfig::greedy(),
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
    };

    let dense = dense_provider
        .generate(prompt.to_string(), options.clone())
        .unwrap();
    let remote = remote_provider
        .generate(prompt.to_string(), options)
        .unwrap();

    // Join both model workers before the stage services and before this
    // function returns: dropping a provider only asks its worker to exit, and
    // a test process that reaches `exit()` while the worker still frees the
    // model aborts on the CPU backend (#2738). The coordinator goes first so
    // its last stage round-trips complete while the stages are still up.
    remote_provider
        .shutdown_and_wait(WORKER_EXIT_TIMEOUT)
        .expect("remote coordinator worker must exit");
    dense_provider
        .shutdown_and_wait(WORKER_EXIT_TIMEOUT)
        .expect("dense worker must exit");
    drop(remote_provider);
    drop(dense_provider);
    stage0.shutdown().unwrap();
    stage1.shutdown().unwrap();

    assert_eq!(dense.text, remote.text);
    assert_eq!(dense.completion_tokens, remote.completion_tokens);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_llama_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("llama-3.2-1b-instruct-4bit", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_gpt_oss_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("gpt-oss-20b-mxfp4-q4", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_gemma3_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("gemma-3-1b-it-4bit", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_gemma4_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("gemma-4-e2b-it-4bit", "Hello", Some(13));
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_qwen3_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("qwen3-0.6b-4bit", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_qwen35_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("qwen3.5-0.8b-4bit", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_glm4_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("glm-4.7-flash-4bit", "Hello", None);
}

#[test]
#[ignore = "requires local model weights and TCP-bound remote stage services"]
fn pipeline_server_remote_coordinator_glm_moe_dsa_matches_dense_baseline() {
    assert_remote_coordinator_matches_dense_baseline("glm5-4bit", "Hello", None);
}
