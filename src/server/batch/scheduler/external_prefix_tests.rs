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

//! The external prefix tier through the real scheduler (issue #3699).
//!
//! A "process" here is one scheduler with its own empty prompt cache and its
//! own worker over the shared directory; dropping it and building another is
//! the restart. The model is a tiny dense Llama with float16 weights, so its
//! paged pool holds the 16-bit KV the v1 codec stores.
//!
//! `external_prefix_fault_tests` covers cancellation, deadlines, corruption,
//! quota and capacity on the same harness.

use super::super::external_prefix_restore::attachable_tokens;
use super::super::scheduler_model_owned_cache_tests::options;
use super::*;
use crate::LoadedModel;
use crate::distributed::external_prefix::identity::DTYPE_FLOAT16;
use crate::distributed::external_prefix::metrics::{FallbackReason, RestoreFrontiers};
use crate::server::config::PreemptionPolicy;
use crate::server::model_provider::GenerationResult;
use crate::server::prompt_cache::PromptCacheConfig;
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::streams::install_thread_local_default_stream;
use mlxcel_core::weights::WeightMap;
use std::path::Path;

pub(super) const VOCAB: usize = 48;
const HIDDEN: usize = 16;
const LAYERS: usize = 2;
/// One chunk is two pool blocks.
pub(super) const CHUNK: usize = 64;
/// Declared before any comparison: float16 KV restored bit for bit, with the
/// suffix forwarded alone instead of inside one whole-prompt pass, may move a
/// log-probability by this much. Greedy tokens must be identical.
const LOGPROB_TOLERANCE: f32 = 5e-2;
const WAIT: Duration = Duration::from_secs(60);

/// A dense two-layer Llama with deterministic non-trivial float16 weights.
pub(super) fn tiny_f16_llama() -> crate::models::Llama3Model {
    let args: crate::models::llama3::ModelArgs = serde_json::from_value(serde_json::json!({
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCAB,
        "rope_theta": 10000.0,
        "attention_bias": false,
        "tie_word_embeddings": false,
    }))
    .expect("tiny llama args");
    // A fixed linear congruential stream, so every process builds the same
    // weights and the cold and restored runs are comparable.
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut tensor = |shape: &[i32], scale: f32| {
        let n: i32 = shape.iter().product();
        let values: Vec<f32> = (0..n)
            .map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
            })
            .collect();
        mlxcel_core::astype(&mlxcel_core::from_slice_f32(&values, shape), DTYPE_FLOAT16)
    };
    let ones = |n: usize| {
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&vec![1.0; n], &[n as i32]),
            DTYPE_FLOAT16,
        )
    };
    let h = HIDDEN as i32;
    let v = VOCAB as i32;
    let mut w = WeightMap::new();
    w.insert("model.embed_tokens.weight".into(), tensor(&[v, h], 2.0));
    w.insert("lm_head.weight".into(), tensor(&[v, h], 2.0));
    w.insert("model.norm.weight".into(), ones(HIDDEN));
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        for (name, shape) in [
            ("self_attn.q_proj.weight", [16, h]),
            ("self_attn.k_proj.weight", [16, h]),
            ("self_attn.v_proj.weight", [16, h]),
            ("self_attn.o_proj.weight", [h, 16]),
            ("mlp.gate_proj.weight", [32, h]),
            ("mlp.up_proj.weight", [32, h]),
            ("mlp.down_proj.weight", [h, 32]),
        ] {
            w.insert(format!("{p}.{name}"), tensor(&shape, 1.0));
        }
        w.insert(format!("{p}.input_layernorm.weight"), ones(HIDDEN));
        w.insert(format!("{p}.post_attention_layernorm.weight"), ones(HIDDEN));
    }
    crate::models::Llama3Model::from_weights(&w, &args).expect("tiny llama builds")
}

/// A scheduler shaped like the default batching server, with an empty
/// prompt cache and no external tier.
pub(super) fn local_scheduler() -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    // APC on, as the serve binaries default it, so a local hit may stop at a
    // block boundary inside a stored entry.
    let store = Arc::new(PromptCacheStore::with_config(
        PromptCacheConfig::new(true, 1 << 24, 32, Duration::from_secs(600), 4).with_apc(
            crate::server::prompt_cache::ApcConfig {
                enabled: true,
                block_size: DEFAULT_PAGED_BLOCK_SIZE,
                ..Default::default()
            },
        ),
    ));
    let sched = BatchScheduler::with_config(
        LoadedModel::Llama(tiny_f16_llama()),
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        4,
        8,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        DecodeStorageBackend::Paged,
    )
    .with_prompt_cache(Some(store));
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

pub(super) fn tier_config(dir: &Path) -> ExternalPrefixConfig {
    ExternalPrefixConfig {
        chunk_tokens: CHUNK,
        quota_bytes: 64 << 20,
        // Generous: a test that wants the deadline to fire sets its own.
        restore_timeout: WAIT,
        ..ExternalPrefixConfig::new(dir.to_path_buf())
    }
}

pub(super) fn identity(namespace: &str) -> ModelIdentity {
    ModelIdentity {
        namespace: namespace.as_bytes().to_vec(),
        weights_revision: b"sha256:tiny-f16-llama".to_vec(),
        tokenizer_revision: b"sha256:stub".to_vec(),
        template_revision: b"template:none".to_vec(),
        adapter_revision: b"base".to_vec(),
        position_regime: b"checkpoint".to_vec(),
    }
}

/// One serving process over the filesystem tier in `dir`.
pub(super) fn process(dir: &Path) -> BatchScheduler {
    process_with(tier_config(dir), identity("ns"))
}

pub(super) fn process_with(
    config: ExternalPrefixConfig,
    identity: ModelIdentity,
) -> BatchScheduler {
    let sched = local_scheduler();
    let geometry = sched
        .external_prefix_geometry()
        .expect("the tiny llama is in scope");
    assert_eq!(geometry.dtype, DTYPE_FLOAT16, "the fixture pool is float16");
    let metrics = Arc::clone(&sched.batch_metrics.external_prefix);
    let runtime =
        ExternalPrefixRuntime::open(config, identity, geometry, metrics).expect("tier opens");
    sched.with_external_prefix(Some(runtime))
}

pub(super) fn runtime(sched: &BatchScheduler) -> Arc<ExternalPrefixRuntime> {
    Arc::clone(&sched.external_prefix.as_ref().expect("tier on").runtime)
}

/// `n` tokens that never repeat a block, starting from `salt`.
pub(super) fn tokens(n: usize, salt: usize) -> Vec<i32> {
    (0..n)
        .map(|i| ((i * 7 + i / 5 + salt * 11) % VOCAB) as i32)
        .collect()
}

/// Two prompts sharing exactly `shared` tokens, with distinct suffixes.
pub(super) fn prompt_pair(shared: usize) -> (Vec<i32>, Vec<i32>) {
    let base = tokens(shared, 1);
    let mut writer = base.clone();
    writer.extend(tokens(10, 2));
    let mut reader = base;
    reader.extend(tokens(13, 3));
    // The suffixes differ at their first token, so the shared prefix is
    // exactly `shared` tokens.
    assert_ne!(writer[shared], reader[shared]);
    (writer, reader)
}

pub(super) fn submit(
    sched: &mut BatchScheduler,
    prompt: &[i32],
    max_tokens: usize,
) -> (mpsc::Receiver<GenerateEvent>, Arc<AtomicBool>) {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.max_tokens = max_tokens;
    opts.ignore_eos = true;
    opts.logprobs = LogprobsConfig {
        enabled: true,
        top_k: 5,
        ..Default::default()
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::clone(&cancelled),
        true,
    );
    (rx, cancelled)
}

/// One turn of the run loop, the way `run` orders it.
pub(super) fn tick(sched: &mut BatchScheduler) {
    sched.poll_external_prefix();
    match sched.decide_action() {
        BatchSchedulerAction::Prefill(id) => {
            sched.prepare_admission();
            sched.execute_prefill_action(id);
        }
        BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
        BatchSchedulerAction::Idle => {
            if sched.external_prefix_parked() > 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        other => panic!("unexpected scheduler action {other:?}"),
    }
    sched.finalize_completed();
}

pub(super) fn idle(sched: &BatchScheduler) -> bool {
    sched.active_batch.is_empty()
        && sched.prefill_queue.is_empty()
        && sched.external_prefix_parked() == 0
}

/// Drive the scheduler until `rx` reports the request's end.
pub(super) fn finish(
    sched: &mut BatchScheduler,
    rx: &mpsc::Receiver<GenerateEvent>,
) -> Result<GenerationResult, String> {
    let deadline = Instant::now() + WAIT;
    // Per-step log-probabilities arrive on the token events.
    let mut steps = Vec::new();
    loop {
        tick(sched);
        while let Ok(event) = rx.try_recv() {
            match event {
                GenerateEvent::TokenWithLogprobs(_, _, step) => steps.push(step),
                GenerateEvent::Done(mut result) => {
                    if result.logprobs.is_none() {
                        result.logprobs = Some(steps);
                    }
                    return Ok(result);
                }
                GenerateEvent::Error(err) => return Err(err),
                _ => {}
            }
        }
        assert!(Instant::now() < deadline, "the request never finished");
    }
}

pub(super) fn run(
    sched: &mut BatchScheduler,
    prompt: &[i32],
    max_tokens: usize,
) -> GenerationResult {
    let (rx, _) = submit(sched, prompt, max_tokens);
    finish(sched, &rx).expect("the request succeeds")
}

/// Wait until the worker has committed or dropped every queued publication.
pub(super) fn settle(sched: &BatchScheduler) {
    assert!(runtime(sched).worker.drain(WAIT), "publications settle");
}

pub(super) fn published(sched: &BatchScheduler) -> u64 {
    runtime(sched)
        .metrics
        .chunks_published_total
        .load(Ordering::Relaxed)
}

pub(super) fn loaded(counter: &std::sync::atomic::AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

/// Pins, reservations, staging and queues are all back where they started.
pub(super) fn assert_baseline(sched: &mut BatchScheduler) {
    settle(sched);
    let runtime = runtime(sched);
    assert_eq!(sched.external_prefix_parked(), 0, "no parked restore");
    assert_eq!(sched.external_prefix_reserved_blocks(), 0, "no reservation");
    assert_eq!(runtime.worker.staging().used(), 0, "staging is empty");
    assert_eq!(loaded(&runtime.metrics.source_pins), 0, "no source pin");
    assert_eq!(runtime.worker.pending_writes(), 0);
    // Dropping every local entry returns every pool block: nothing the tier
    // pinned is left behind.
    if let Some(store) = sched.prompt_cache.clone() {
        store.clear();
    }
    sched.drain_store_paged_releases();
    let live = sched
        .engine
        .pool()
        .paged_pool_ref()
        .map_or(0, |pool| pool.live_block_count());
    assert_eq!(live, 0, "every pool block is free again");
}

/// Greedy tokens identical, top log-probabilities within the tolerance.
pub(super) fn assert_parity(cold: &GenerationResult, warm: &GenerationResult) {
    assert_eq!(
        cold.generated_token_ids, warm.generated_token_ids,
        "greedy output differs from the cold control"
    );
    let (cold, warm) = (
        cold.logprobs.as_ref().expect("cold logprobs"),
        warm.logprobs.as_ref().expect("warm logprobs"),
    );
    assert_eq!(cold.len(), warm.len());
    assert!(!cold.is_empty(), "the comparison has steps to compare");
    for (step, (c, w)) in cold.iter().zip(warm).enumerate() {
        assert_eq!(c.token_id, w.token_id, "step {step}");
        assert!(
            (c.logprob - w.logprob).abs() <= LOGPROB_TOLERANCE,
            "step {step}: logprob {} vs {}",
            c.logprob,
            w.logprob
        );
        for ((ct, cl), (wt, wl)) in c.top_alternatives.iter().zip(&w.top_alternatives) {
            assert_eq!(ct, wt, "step {step}: top tokens reorder");
            assert!(
                (cl - wl).abs() <= LOGPROB_TOLERANCE,
                "step {step}: top logprob {cl} vs {wl}"
            );
        }
    }
}

/// The cold control: the same prompt on a process without the tier.
pub(super) fn cold(prompt: &[i32], max_tokens: usize) -> (GenerationResult, usize) {
    let mut sched = local_scheduler();
    let result = run(&mut sched, prompt, max_tokens);
    assert_eq!(result.cached_tokens, 0);
    (result, sched.prefill_forward_lengths.iter().sum())
}

#[test]
fn a_restarted_process_restores_two_chunks_and_matches_the_cold_control() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);

    // Process A publishes both full chunks and exits after the commit.
    {
        let mut a = process(dir.path());
        let first = run(&mut a, &writer_prompt, 4);
        assert_eq!(first.cached_tokens, 0, "the writer starts cold");
        settle(&a);
        assert_eq!(
            published(&a),
            2,
            "two full chunks, the partial tail stays local"
        );
        assert_baseline(&mut a);
    }

    // Process B: empty local cache, same directory, model, namespace, layout.
    let mut b = process(dir.path());
    let warm = run(&mut b, &reader_prompt, 8);
    let n = reader_prompt.len();
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(
        metrics.last_frontiers(),
        RestoreFrontiers {
            manifest: 2 * CHUNK,
            verified: 2 * CHUNK,
            attached: 2 * CHUNK,
            local_hit: 0,
            suffix: n - 2 * CHUNK,
        }
    );
    assert_eq!(loaded(&metrics.restores_total), 1);
    assert_eq!(loaded(&metrics.tokens_adopted_total), (2 * CHUNK) as u64);
    assert_eq!(loaded(&metrics.suffix_tokens_total), (n - 2 * CHUNK) as u64);
    assert_eq!(loaded(&metrics.local_hit_tokens_total), 0);
    assert_eq!(
        warm.cached_tokens,
        2 * CHUNK,
        "the request reports the reuse"
    );
    // The prefill really ran the suffix only.
    assert_eq!(
        b.prefill_forward_lengths.iter().sum::<usize>(),
        n - 2 * CHUNK
    );

    let (control, control_prefill) = cold(&reader_prompt, 8);
    assert_eq!(control_prefill, n, "the cold control prefills every token");
    assert_parity(&control, &warm);
    assert_baseline(&mut b);
}

#[test]
fn an_exact_prompt_hit_still_recomputes_the_final_token() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let block = DEFAULT_PAGED_BLOCK_SIZE;
    // The prompt is exactly two chunks: the store covers every token.
    let prompt = tokens(2 * CHUNK, 1);
    {
        let mut a = process(dir.path());
        run(&mut a, &prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 2);
    }
    let mut b = process(dir.path());
    let warm = run(&mut b, &prompt, 8);
    // `whole_prompt_reuse_cap` leaves the last token for prefill and the pool
    // attaches whole blocks, so the attach stops one block short.
    let attached = 2 * CHUNK - block;
    assert_eq!(attachable_tokens(2 * CHUNK, prompt.len(), block), attached);
    let last = runtime(&b).metrics.last_frontiers();
    assert_eq!((last.manifest, last.verified), (2 * CHUNK, 2 * CHUNK));
    assert_eq!((last.attached, last.suffix), (attached, block));
    assert_eq!(warm.cached_tokens, attached);
    assert_eq!(b.prefill_forward_lengths.iter().sum::<usize>(), block);
    let (control, _) = cold(&prompt, 8);
    assert_parity(&control, &warm);

    // One token past the stored prefix: everything stored is attached and
    // prefill forwards exactly that token.
    let mut longer = prompt.clone();
    longer.push(5);
    let mut c = process(dir.path());
    let warm = run(&mut c, &longer, 8);
    assert_eq!(warm.cached_tokens, 2 * CHUNK);
    assert_eq!(c.prefill_forward_lengths.iter().sum::<usize>(), 1);
    let (control, _) = cold(&longer, 8);
    assert_parity(&control, &warm);
    assert_baseline(&mut c);
}

#[test]
fn the_local_hit_is_kept_and_only_additional_coverage_is_fetched() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 2);
    }
    let mut b = process(dir.path());
    let metrics = runtime(&b).metrics.clone();
    // Warm B's local cache with the first chunk only (a prompt that shares
    // one chunk and then diverges).
    let mut one_chunk = reader_prompt[..CHUNK].to_vec();
    one_chunk.extend(tokens(9, 4));
    run(&mut b, &one_chunk, 2);
    let read_before = loaded(&metrics.bytes_read_total);
    let restores_before = loaded(&metrics.restores_total);

    // The reader prompt hits the local chunk; the store extends it by one.
    let warm = run(&mut b, &reader_prompt, 8);
    let last = metrics.last_frontiers();
    assert_eq!(last.local_hit, CHUNK, "the verified local boundary is kept");
    assert_eq!(last.attached, 2 * CHUNK);
    assert_eq!(loaded(&metrics.restores_total), restores_before + 1);
    let one_chunk_bytes = runtime(&b).layout.layers as u64
        * (4 * CHUNK * runtime(&b).layout.kv_heads as usize * runtime(&b).layout.head_dim as usize)
            as u64;
    assert_eq!(
        loaded(&metrics.bytes_read_total) - read_before,
        one_chunk_bytes,
        "only the chunk past the local hit is read"
    );
    assert_eq!(warm.cached_tokens, 2 * CHUNK);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &warm);

    // Now the local cache covers the whole stored prefix: the store is not
    // even asked.
    let lookups = loaded(&metrics.lookups_total);
    let again = run(&mut b, &reader_prompt, 8);
    assert_eq!(loaded(&metrics.lookups_total), lookups);
    assert!(again.cached_tokens >= 2 * CHUNK);
    assert_parity(&control, &again);
    assert_baseline(&mut b);
}

#[test]
fn a_wrong_namespace_or_revision_misses_and_prefills_cold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
    }
    let (control, _) = cold(&reader_prompt, 4);
    let other_weights = ModelIdentity {
        weights_revision: b"sha256:another".to_vec(),
        ..identity("ns")
    };
    for foreign in [identity("other-tenant"), other_weights] {
        let mut b = process_with(tier_config(dir.path()), foreign);
        let result = run(&mut b, &reader_prompt, 4);
        let metrics = runtime(&b).metrics.clone();
        assert_eq!(result.cached_tokens, 0);
        assert_eq!(loaded(&metrics.restores_total), 0);
        assert_eq!(metrics.fallbacks(FallbackReason::Miss), 1);
        assert_eq!(metrics.last_frontiers().manifest, 0);
        assert_parity(&control, &result);
        assert_baseline(&mut b);
    }
}

#[test]
fn the_tier_refuses_models_outside_its_scope() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // A model-owned family routed through the paged backend for accounting.
    let sched = super::super::scheduler_model_owned_cache_tests::scheduler(
        super::super::scheduler_model_owned_cache_tests::test_store(),
    );
    assert!(sched.external_prefix_geometry().is_err());
    // The tiny float16 llama is in scope.
    let sched = local_scheduler();
    assert!(sched.external_prefix_geometry().is_ok());
}

#[test]
fn a_scheduler_without_the_tier_never_parks_or_publishes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (writer_prompt, _) = prompt_pair(2 * CHUNK);
    let mut sched = local_scheduler();
    assert!(sched.external_prefix.is_none());
    let (rx, _) = submit(&mut sched, &writer_prompt, 4);
    assert_eq!(sched.external_prefix_parked(), 0);
    assert_eq!(sched.prefill_queue.len(), 1, "queued at once, as before");
    finish(&mut sched, &rx).unwrap();
    let metrics = &sched.batch_metrics.external_prefix;
    assert!(!metrics.is_enabled());
    assert!(metrics.render_prometheus().is_empty());
    assert_eq!(loaded(&metrics.lookups_total), 0);
    assert_eq!(loaded(&metrics.chunks_published_total), 0);
}

#[path = "external_prefix_fault_tests.rs"]
mod fault_tests;
