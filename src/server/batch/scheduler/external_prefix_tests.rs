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

/// KV written under a precision selection has its own key, and a server
/// without one keeps the key it always had (issue #4593).
#[test]
fn a_precision_selection_separates_stored_kv_and_its_absence_changes_no_key() {
    let none = BTreeMap::new();
    for regime in ["checkpoint", "rope-override:linear"] {
        assert_eq!(super::numeric_regime(regime.into(), &none, None), regime);
        let a = super::numeric_regime(regime.into(), &none, Some("a"));
        assert_eq!(a, format!("{regime};precision:a"));
        assert_ne!(a, super::numeric_regime(regime.into(), &none, Some("b")));
    }
}

/// Settings that select the arithmetic separate stored KV too (issue #4620).
#[test]
fn numeric_settings_separate_stored_kv() {
    use mlxcel_core::autotune::precision::PRECISION_SETTINGS;
    let key = |settings: &[(&str, &str)]| {
        let settings = settings
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect();
        super::numeric_regime("checkpoint".into(), &settings, None)
    };
    let mut keys = vec![
        key(&[]),
        key(&[("MLXCEL_FP4_MODE", "w4a16")]),
        key(&[("MLXCEL_FP4_MODE", "w4a4")]),
        // One value that looks like two settings is not two settings.
        key(&[("A", "1\";B=\"2")]),
        key(&[("A", "1"), ("B", "2")]),
    ];
    for name in PRECISION_SETTINGS {
        keys.push(key(&[(name, "1")]));
    }
    let distinct: std::collections::BTreeSet<_> = keys.iter().collect();
    assert_eq!(distinct.len(), keys.len());
}

#[path = "external_prefix_fault_tests.rs"]
mod fault_tests;
#[path = "external_prefix_restore_tests.rs"]
mod restore_tests;
#[path = "external_prefix_store_fault_tests.rs"]
mod store_fault_tests;

/// The `--no-batch` worker's scheduler: one slot, dense storage and an
/// unbounded queue. The pool must not wrap to a capacity of zero (#4619).
#[test]
fn an_unbounded_queue_leaves_the_pool_room_for_a_request() {
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        LoadedModel::Llama(tiny_f16_llama()),
        MlxcelTokenizer::stub(),
        Vec::new(),
        rx,
        1,
        usize::MAX,
        Arc::new(BatchMetrics::new()),
        Arc::new(BatchObservability::new()),
        0,
        false,
        PreemptionPolicy::default(),
        1,
        DecodeStorageBackend::Dense,
    );
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    let first = submit(&mut sched, &tokens(5, 1), 3).0;
    let second = submit(&mut sched, &tokens(6, 2), 3).0;
    for rx in [first, second] {
        let result = finish(&mut sched, &rx).expect("the request succeeds");
        assert_eq!(result.completion_tokens, 3);
    }
}
