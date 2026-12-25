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

//! Model-owned families under the paged decode backend and the prompt cache
//! (issue #1346).
//!
//! Gemma 3 is the smallest real family with the shape that caused the defect:
//! natural sequence-state backend `ModelOwned`, `make_caches()` empty, but
//! `supports_batching()` and `supports_paged_decode_backend()` both true, so
//! `--decode-storage-backend paged` allocates it on the paged backend for
//! shadow block-table accounting. These tests use the real `Gemma3Wrapper`
//! rather than a stub precisely because the interesting fact is the
//! DISAGREEMENT between the model's own layout and the one it was allocated
//! on, and a stub could be written to agree.

use super::*;
use mlxcel_core::cache::{SequenceStateBackend, SequenceStateLayout};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::weights::WeightMap;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use crate::LoadedModel;
use crate::models::gemma3::ModelArgs as Gemma3ModelArgs;
use crate::models::{Gemma3Model, Gemma3Wrapper};
use crate::server::config::{
    DecodeStorageBackend, PreemptionPolicy, PromptCacheRequestContext, ReasoningBudgetOverride,
};
use crate::server::model_provider::GenerateEvent;
use crate::server::prompt_cache::{PromptCacheConfig, PromptCacheStore, key::MultimodalDigest};
use crate::server::state::BatchMetrics;
use crate::tokenizer::MlxcelTokenizer;

const HIDDEN: i32 = 4;
const VOCAB: i32 = 8;
const INTERMEDIATE: i32 = 8;
const HEAD_DIM: i32 = 2;
pub(super) const EOS_ID: i32 = 7;

fn tensor(shape: &[i32], value: f32) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let len = shape.iter().product::<i32>() as usize;
    mlxcel_core::from_slice_f32(&vec![value; len], shape)
}

fn put(weights: &mut WeightMap, key: &str, shape: &[i32], value: f32) {
    weights.insert(key.to_string(), tensor(shape, value));
}

pub(super) fn tiny_gemma3_args() -> Gemma3ModelArgs {
    Gemma3ModelArgs {
        model_type: "gemma3_text".to_string(),
        hidden_size: HIDDEN as usize,
        num_hidden_layers: 1,
        intermediate_size: INTERMEDIATE as usize,
        num_attention_heads: 2,
        head_dim: HEAD_DIM as usize,
        rms_norm_eps: 1e-6,
        vocab_size: VOCAB as usize,
        num_key_value_heads: 1,
        rope_theta: 10_000.0,
        rope_local_base_freq: 10_000.0,
        query_pre_attn_scalar: 2.0,
        sliding_window: 8,
        sliding_window_pattern: 1,
        max_position_embeddings: 4096,
        rope_scaling: None,
        quantization: None,
    }
}

pub(super) fn tiny_gemma3_weights() -> WeightMap {
    let mut w: WeightMap = WeightMap::new();
    put(&mut w, "model.embed_tokens.weight", &[VOCAB, HIDDEN], 0.05);
    put(
        &mut w,
        "model.layers.0.self_attn.q_proj.weight",
        &[2 * HEAD_DIM, HIDDEN],
        0.10,
    );
    put(
        &mut w,
        "model.layers.0.self_attn.k_proj.weight",
        &[HEAD_DIM, HIDDEN],
        0.20,
    );
    put(
        &mut w,
        "model.layers.0.self_attn.v_proj.weight",
        &[HEAD_DIM, HIDDEN],
        0.30,
    );
    put(
        &mut w,
        "model.layers.0.self_attn.o_proj.weight",
        &[HIDDEN, 2 * HEAD_DIM],
        0.15,
    );
    put(
        &mut w,
        "model.layers.0.self_attn.q_norm.weight",
        &[HEAD_DIM],
        1.0,
    );
    put(
        &mut w,
        "model.layers.0.self_attn.k_norm.weight",
        &[HEAD_DIM],
        1.0,
    );
    put(
        &mut w,
        "model.layers.0.mlp.gate_proj.weight",
        &[INTERMEDIATE, HIDDEN],
        0.10,
    );
    put(
        &mut w,
        "model.layers.0.mlp.up_proj.weight",
        &[INTERMEDIATE, HIDDEN],
        0.20,
    );
    put(
        &mut w,
        "model.layers.0.mlp.down_proj.weight",
        &[HIDDEN, INTERMEDIATE],
        0.05,
    );
    for norm in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.pre_feedforward_layernorm.weight",
        "model.layers.0.post_feedforward_layernorm.weight",
        "model.norm.weight",
    ] {
        put(&mut w, norm, &[HIDDEN], 1.0);
    }
    put(&mut w, "lm_head.weight", &[VOCAB, HIDDEN], 0.10);
    w
}

pub(super) fn tiny_gemma3() -> Gemma3Wrapper {
    let args = tiny_gemma3_args();
    let weights = tiny_gemma3_weights();
    // Ring storage: these tests pin the snapshot path, which paged sliding
    // storage (issue #3256) replaces for FP16 sequences.
    Gemma3Wrapper::new(Gemma3Model::from_weights(&weights, &args).expect("tiny gemma3 loads"))
        .without_paged_sliding()
}

pub(super) fn test_store() -> Arc<PromptCacheStore> {
    Arc::new(PromptCacheStore::with_config(PromptCacheConfig::new(
        true,
        1 << 20,
        32,
        Duration::from_secs(600),
        4,
    )))
}

/// A scheduler shaped like the default server: batching on, paged decode
/// storage, prompt cache installed.
pub(super) fn scheduler(store: Arc<PromptCacheStore>) -> BatchScheduler {
    scheduler_with_model(tiny_gemma3(), store)
}

/// [`scheduler`] around a caller-built Gemma 3 (for example one whose only
/// layer is a sliding one).
pub(super) fn scheduler_with_model(
    model: Gemma3Wrapper,
    store: Arc<PromptCacheStore>,
) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        LoadedModel::Gemma3(model),
        MlxcelTokenizer::stub(),
        vec![EOS_ID],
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

pub(super) fn cache_ctx() -> PromptCacheRequestContext {
    PromptCacheRequestContext {
        model_id: "tiny-gemma3".to_string(),
        lora_id: None,
        template_sig: "tpl-sig-v1".to_string(),
        session_key: "session-1".to_string(),
        mm_digest: MultimodalDigest::empty(),
        history_prompt: None,
        history_prefix_tokens: None,
        root_prompt: None,
        root_prefix_tokens: None,
        snapshot_lineage: Default::default(),
        model_reasoning_effort: None,
        cache_salt_seed: None,
    }
}

pub(super) fn options() -> ServerGenerateOptions {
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
        max_tokens: 1,
        sampling: SamplingConfig::greedy(),
        stop_sequences: None,
        ignore_eos: false,
        priority: RequestPriority::Normal,
        lora_scales: None,
        logprobs: Default::default(),
        reasoning_budget: ReasoningBudgetOverride::InheritServerDefault,
        thinking_enter_block_on_start: false,
        thinking_primed_close: None,
        reasoning_control: None,
        prompt_cache_ctx: Some(cache_ctx()),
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

pub(super) fn enqueue(
    sched: &mut BatchScheduler,
    prompt_tokens: Vec<i32>,
) -> mpsc::Receiver<GenerateEvent> {
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(prompt_tokens),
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

pub(super) fn run_to_completion(
    sched: &mut BatchScheduler,
    rx: &mpsc::Receiver<GenerateEvent>,
) -> crate::server::model_provider::GenerationResult {
    for _ in 0..8 {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => break,
            other => panic!("unexpected scheduler action {other:?}"),
        }
        if sched.active_batch.is_empty() && sched.prefill_queue.is_empty() {
            break;
        }
    }
    loop {
        match rx.recv_timeout(Duration::from_secs(5)) {
            Ok(GenerateEvent::Token(_, _))
            | Ok(GenerateEvent::TokenWithLogprobs(_, _, _))
            | Ok(GenerateEvent::Prefill(_)) => {}
            Ok(GenerateEvent::Admitted) => {}
            Ok(GenerateEvent::RequestMemoryRejected(error)) => {
                panic!("unexpected memory rejection: {error}")
            }
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Err(err) => panic!("generation did not finish: {err}"),
        }
    }
}

/// Tokens the tiny model can actually embed (`vocab_size == 8`).
pub(super) fn prompt(n: usize) -> Vec<i32> {
    (0..n).map(|i| (i % 6) as i32).collect()
}

#[test]
fn ignore_eos_suppresses_gemma3_end_of_turn_until_length() {
    const END_OF_TURN: usize = 106;
    const NEXT_BEST: usize = 3;
    const MAX_TOKENS: usize = 8;

    let mut args = tiny_gemma3_args();
    args.vocab_size = END_OF_TURN + 1;
    let shape = [args.vocab_size as i32, HIDDEN];
    let mut weights = tiny_gemma3_weights();
    put(&mut weights, "model.embed_tokens.weight", &shape, 0.05);
    // All hidden activations are positive. Give 106 the unique largest
    // logit and a normal token the runner-up, without a request logit bias.
    let mut head = vec![0.0; args.vocab_size * args.hidden_size];
    for (id, value) in [(END_OF_TURN, 2.0), (NEXT_BEST, 1.0)] {
        let start = id * args.hidden_size;
        head[start..start + args.hidden_size].fill(value);
    }
    weights.insert(
        "lm_head.weight".into(),
        mlxcel_core::from_slice_f32(&head, &shape),
    );
    let model = Gemma3Wrapper::new(Gemma3Model::from_weights(&weights, &args).unwrap());
    let mut sched = scheduler_with_model(model, test_store());
    let mut run = |ignore_eos| {
        let mut opts = options();
        opts.prompt_cache_ctx = None;
        opts.max_tokens = MAX_TOKENS;
        opts.ignore_eos = ignore_eos;
        let (tx, rx) = mpsc::channel();
        sched.enqueue_request(
            "prompt".into(),
            Some(vec![2]),
            opts,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            tx,
            Arc::new(AtomicBool::new(false)),
            true,
        );
        finish_turn(&mut sched, &rx)
    };

    let stopped = run(false);
    assert_eq!(stopped.finish_reason, "stop");
    assert!(stopped.generated_token_ids.is_empty());

    let continued = run(true);
    assert_eq!(continued.finish_reason, "length");
    assert_eq!(
        continued.generated_token_ids,
        [NEXT_BEST as i32; MAX_TOKENS]
    );
}

/// The predicate the #1346 gate keys on has to be the model's own layout: the
/// allocated backend is exactly the thing that lies, and the layout override
/// is a server-config artifact that never consults the model.
#[test]
fn paged_override_does_not_change_the_scheduler_owned_natural_backend() {
    let mut sched = scheduler(test_store());

    assert_eq!(
        sched.engine.model().sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned,
        "Gemma 3 keeps its K/V in the pool entry's layer state (issue #3254)"
    );
    assert!(matches!(
        sched.sequence_state_layout_override(),
        Some(SequenceStateLayout {
            backend: SequenceStateBackend::PagedKvCache,
            ..
        })
    ));

    let seq_id = sched
        .allocate_sequence_state()
        .expect("paged allocation succeeds");
    let set = sched.engine.pool().get(seq_id).expect("sequence is active");
    assert_eq!(
        set.backend,
        SequenceStateBackend::PagedKvCache,
        "the ALLOCATED backend claims paged; this is what the old gate read"
    );
    assert!(
        set.caches.is_empty(),
        "yet the sequence carries no per-layer K/V: the block table is shadow accounting"
    );
    assert_eq!(
        set.layer_state().map(<[_]>::len),
        Some(sched.engine.model().num_layers()),
        "the real state is the layer state, present whatever backend was allocated"
    );
}

/// End to end through the scheduler: a model-owned family completes a request
/// without ever putting a detached K/V set in the store, and the next request
/// extending the same conversation never consults the K/V bucket.
///
/// The assertions read the K/V counters (`entries`, `inserts`, `lookups`)
/// rather than the store's combined `len()`, because Gemma 3 answers
/// `supports_snapshot_reuse()` since #1335 and donates an exact-prefix
/// snapshot. That donation is a copy of the model's own caches, which is a
/// different object from the pool's shadow block table and is exactly what
/// #1346 wanted a model-owned family to use instead. `len()` counts both
/// buckets, so it can no longer tell the two apart.
///
/// One assertion is gone rather than moved: `prompt_cache_reject_model_owned_state`
/// counts the donate-side decline, and Gemma 3 now returns on the snapshot
/// branch before it. That counter belongs to model-owned families without
/// snapshot reuse, which this file has no model for. The guarantee it guarded
/// is still asserted here directly, as an empty K/V bucket.
#[test]
fn model_owned_paged_family_never_donates_or_adopts_kv() {
    let store = test_store();
    let mut sched = scheduler(store.clone());

    let first = prompt(40);
    let rx = enqueue(&mut sched, first.clone());
    run_to_completion(&mut sched, &rx);

    let stats = store.stats();
    // `PromptCacheStats::entries` is the COMBINED live count, so the K/V bucket
    // is the difference. `inserts` counts only K/V inserts (snapshots have
    // their own `snapshot_inserts`), which is the cleaner of the two signals.
    assert_eq!(
        stats.entries - stats.snapshot_entries,
        0,
        "a shadow paged sequence must never reach the K/V bucket"
    );
    assert_eq!(stats.inserts, 0, "no detached K/V set was donated");
    assert_eq!(
        stats.snapshot_entries, 1,
        "the donation Gemma 3 does make is a model-state snapshot (#1335)"
    );

    // Turn 2: same conversation, four more tokens. Before #1346 this adopted
    // the shadow block table and skipped prefill for the first 40 tokens with
    // no K/V behind it. The prefix is skipped again now, but through the
    // snapshot restore, so the state the skip claims actually exists.
    let mut second = first.clone();
    second.extend([1, 2, 3, 4]);
    let _rx2 = enqueue(&mut sched, second.clone());

    let queued = sched
        .prefill_queue
        .dequeue()
        .expect("the second request is queued for prefill");
    assert!(
        queued.prefill_start_offset >= first.len(),
        "the snapshot restore covers at least the shared 40-token prefix, got {}",
        queued.prefill_start_offset
    );
    assert_eq!(queued.already_cached_tokens, queued.prefill_start_offset);
    assert_eq!(queued.prompt_tokens.len(), second.len());
    assert_eq!(
        store.stats().snapshot_hits,
        1,
        "the skip came from the snapshot bucket"
    );

    // The adopt gate specifically, which the assertions above do not reach.
    // `lookups` only advances inside `finalize_miss`, so a zero here is the
    // difference between "returned before the K/V store lookup" and "looked,
    // missed, and moved on". That distinction is the whole point of the second
    // gate: it is what refuses a shadow entry that reached the store by some
    // other route, such as a store populated before #1346 landed.
    assert_eq!(
        store.stats().lookups,
        0,
        "the adopt gate must return before the K/V store lookup, not after a guaranteed miss"
    );
}

/// The `require_whole_entry` gate, on the snapshot branch specifically
/// (adcecb3b, a review finding on #1335 before that fix landed).
///
/// `try_adopt_cached_prefix` is exercised directly rather than through
/// `enqueue`, because driving `require_whole_entry == true` through the
/// normal admission path needs an actual multimodal request; the gate itself
/// only reads the flag it is handed; this fixture's single global-attention
/// layer is always truncatable (#1145), which is what makes a partial
/// snapshot match reachable here without a VLM checkpoint.
#[test]
fn snapshot_partial_match_declines_under_require_whole_entry() {
    let store = test_store();
    let mut sched = scheduler(store.clone());

    let first = prompt(40);
    let rx = enqueue(&mut sched, first.clone());
    run_to_completion(&mut sched, &rx);
    assert_eq!(
        store.stats().snapshot_entries,
        1,
        "turn 1 must donate a snapshot for turn 2 to diverge from"
    );

    // Turn 2 diverges from the stored entry at token 20: tokens 0..20 match,
    // then the conversation takes a different turn. The store still reports
    // a Hit at matched_len == 20, because the model agrees it can truncate
    // there; whether the caller MAY adopt that partial match is exactly what
    // `require_whole_entry` decides.
    let mut second = first[..20].to_vec();
    second.push(5);
    second.extend([1, 2, 3, 4]);
    let ctx = cache_ctx();

    let declined = sched.try_adopt_cached_prefix(&ctx, &second, true).adopted();
    assert!(
        declined.is_none(),
        "a partial snapshot match must decline when require_whole_entry is set"
    );

    // Same lookup, gate off: the partial match the line above declined does
    // adopt, confirming the decline came from the gate and not from some
    // other miss (e.g. a bad key or a below-minimum prefix).
    let adopted = sched
        .try_adopt_cached_prefix(&ctx, &second, false)
        .adopted()
        .expect("without the gate the same partial match must adopt");
    assert_eq!(adopted.1, 20, "adopted at the 20-token common prefix");
}

// ── a warm-up keeps the boundary snapshot it extends (issue #3467) ──────────

/// History length of [`turn`]; the prompt adds a four-token generation prompt.
pub(super) const TURN_BOUNDARY: usize = 36;
/// Tokens a [`enqueue_turn`] request decodes.
pub(super) const TURN_MAX_TOKENS: usize = 3;

/// The chat turn the warm-up tests replay: 36 history tokens and a
/// four-token generation prompt.
pub(super) fn turn() -> Vec<i32> {
    prompt(TURN_BOUNDARY + 4)
}

/// A chat turn of `tokens` whose history boundary is `tokens[..boundary]`, as
/// the server builds it. The fixture samples EOS straight away, so the turn
/// ignores EOS and decodes [`TURN_MAX_TOKENS`] greedy tokens.
pub(super) fn enqueue_turn(
    sched: &mut BatchScheduler,
    tokens: &[i32],
    boundary: usize,
) -> mpsc::Receiver<GenerateEvent> {
    let mut ctx = cache_ctx();
    ctx.history_prefix_tokens = Some(tokens[..boundary].to_vec());
    let mut opts = options();
    opts.prompt_cache_ctx = Some(ctx);
    opts.max_tokens = TURN_MAX_TOKENS;
    opts.ignore_eos = true;
    let (tx, rx) = mpsc::channel();
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens.to_vec()),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    rx
}

/// Drive the scheduler until `rx` reports the turn done. Unlike
/// [`run_to_completion`] this keeps stepping through multi-token decode and
/// runs the completion pass that donates a decode-finished sequence.
pub(super) fn finish_turn(
    sched: &mut BatchScheduler,
    rx: &mpsc::Receiver<GenerateEvent>,
) -> crate::server::model_provider::GenerationResult {
    for _ in 0..64 {
        match rx.try_recv() {
            Ok(GenerateEvent::Done(result)) => return result,
            Ok(GenerateEvent::Error(err)) => panic!("unexpected generation error: {err}"),
            Ok(_) | Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => panic!("response channel closed"),
        }
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => sched.execute_prefill(id),
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
    }
    panic!("the turn did not finish");
}

/// The queued request's sequence and how many prompt tokens it adopted.
pub(super) fn queued(sched: &BatchScheduler) -> (SequenceId, usize) {
    let seq = sched.prefill_queue.peek().expect("the request is queued");
    (seq.seq_id, seq.prefill_start_offset)
}

/// Queue a warm-up for `target` in the turn's cache bucket, run it, and
/// require that it restored a base snapshot and stored its target.
pub(super) fn run_warmup(sched: &mut BatchScheduler, target: &[i32]) {
    let run = sched
        .batch_observability
        .snapshot()
        .prompt_cache_warmups_run;
    sched.enqueue_prompt_cache_warmup(target.to_vec(), cache_ctx());
    sched.run_next_prompt_cache_warmup();
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_warmups_run,
        run + 1,
        "the warm-up restored a base snapshot and stored its target"
    );
}

/// Forward `tokens` for `seq_id` as one unpadded piece and return the
/// logits at its last position.
fn piece_logits(sched: &mut BatchScheduler, seq_id: SequenceId, tokens: &[i32]) -> Vec<u8> {
    let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
    let outcome = sched
        .engine
        .prefill(&PrefillStep {
            seq_id,
            input: &input,
            embeddings: None,
            mask: None,
            last_pos: tokens.len() - 1,
            trim_excess: 0,
            eval: true,
        })
        .expect("the piece forwards");
    outcome.eval.expect("the logits evaluate");
    mlxcel_core::array_to_raw_bytes(&outcome.logits)
}

/// The logits of `tokens[boundary..]` after a cold prefill of
/// `tokens[..boundary]`, on a scheduler of its own: the partition a cold
/// request forwards (history, then the rest). Call it before building the
/// scheduler under test, which installs its own default stream.
pub(super) fn cold_suffix_logits(model: Gemma3Wrapper, tokens: &[i32], boundary: usize) -> Vec<u8> {
    let mut sched = scheduler_with_model(model, test_store());
    let seq_id = sched
        .allocate_sequence_state()
        .expect("a sequence for the cold run");
    let _ = piece_logits(&mut sched, seq_id, &tokens[..boundary]);
    let logits = piece_logits(&mut sched, seq_id, &tokens[boundary..]);
    sched.release_sequence_caches(seq_id);
    logits
}

/// The same logits from the state the scheduler restored into the queued
/// request `queued`, copied to a probe sequence so the request itself is
/// left untouched.
pub(super) fn restored_suffix_logits(
    sched: &mut BatchScheduler,
    queued: SequenceId,
    tokens: &[i32],
    boundary: usize,
) -> Vec<u8> {
    use crate::server::prompt_cache::state_snapshot;
    let state = state_snapshot::snapshot_sequence_state(
        sched.engine.model(),
        sched.engine.pool(),
        queued,
        boundary,
    )
    .expect("the adopted sequence holds the restored prefix");
    let probe = sched
        .allocate_sequence_state()
        .expect("a probe sequence for the restored state");
    let (model, pool) = sched.engine.parts_mut();
    state_snapshot::restore_sequence_state(model, pool, probe, &state)
        .expect("the probe takes the restored state");
    let logits = piece_logits(sched, probe, &tokens[boundary..]);
    sched.release_sequence_caches(probe);
    logits
}

/// Builds a warm-up target (the next turn's history prefix) from a turn's
/// prompt, its history boundary, and its reply.
pub(super) type WarmTarget = fn(&[i32], usize, &[i32]) -> Vec<i32>;

/// A turn, its background warm-up, then the identical turn again (a retry or
/// regenerate): the retry must restore the turn's history-boundary snapshot.
/// The warm-up stores the next turn's history prefix as a `Boundary` entry,
/// and before #3467 that insert superseded the boundary snapshot it had
/// restored from, the only stored vector that is a prefix of the retried
/// prompt.
///
/// Returns the store, the scheduler, and the reply.
pub(super) fn retry_after_warmup_restores_the_boundary(
    model: fn() -> Gemma3Wrapper,
    warm_target: WarmTarget,
) -> (Arc<PromptCacheStore>, BatchScheduler, Vec<i32>) {
    let tokens = turn();
    let cold_logits = cold_suffix_logits(model(), &tokens, TURN_BOUNDARY);
    let store = test_store();
    let mut sched = scheduler_with_model(model(), store.clone());

    let rx = enqueue_turn(&mut sched, &tokens, TURN_BOUNDARY);
    assert_eq!(queued(&sched).1, 0, "a cold store restores nothing");
    let cold = finish_turn(&mut sched, &rx).generated_token_ids;
    assert_eq!(cold.len(), TURN_MAX_TOKENS);
    assert!(
        store.stats().snapshot_entries >= 1,
        "the turn stores its history-boundary snapshot"
    );

    let target = warm_target(&tokens, TURN_BOUNDARY, &cold);
    assert!(
        target.len() > TURN_BOUNDARY && target[..TURN_BOUNDARY] == tokens[..TURN_BOUNDARY],
        "the warm-up target extends the history boundary"
    );
    assert!(
        !tokens.starts_with(&target),
        "the warm-up target is not itself a prefix of the retried prompt"
    );
    run_warmup(&mut sched, &target);
    assert_eq!(
        store.stats().snapshot_hits,
        0,
        "a warm-up lookup is not a request hit"
    );

    let rx = enqueue_turn(&mut sched, &tokens, TURN_BOUNDARY);
    let (seq_id, start) = queued(&sched);
    assert_eq!(
        (store.stats().snapshot_hits, start),
        (1, TURN_BOUNDARY),
        "the retried turn restores its history-boundary snapshot; only the generation prompt is prefilled"
    );
    assert_eq!(
        restored_suffix_logits(&mut sched, seq_id, &tokens, TURN_BOUNDARY),
        cold_logits,
        "the restored state gives the cold split prefill's logits bit for bit"
    );
    assert_eq!(
        finish_turn(&mut sched, &rx).generated_token_ids,
        cold,
        "and the same greedy tokens"
    );
    (store, sched, cold)
}

/// The warm-up target of the issue's sequence: the history boundary, then the
/// reply's token ids.
pub(super) fn history_then_reply(tokens: &[i32], boundary: usize, reply: &[i32]) -> Vec<i32> {
    let mut target = tokens[..boundary].to_vec();
    target.extend_from_slice(reply);
    target
}

/// The issue's sequence on the plain fixture. Its one global-attention layer
/// accepts a truncating restore (#1145), so before the fix the retry here
/// still adopted 36 tokens: the warmed entry cut back to its common prefix
/// with the prompt, which is the history boundary. What the fix changes on
/// this fixture is that the boundary snapshot itself is still stored, hence
/// the entry count. A model that cannot truncate prefilled from cold instead
/// (`scheduler_warmup_boundary_tests`, and the Raon variant of this test).
#[test]
fn a_retried_turn_restores_the_boundary_snapshot_its_warmup_extended() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let (store, _sched, _) =
        retry_after_warmup_restores_the_boundary(tiny_gemma3, history_then_reply);
    assert_eq!(
        store.stats().snapshot_entries,
        2,
        "the boundary snapshot and the warmed next-turn prefix"
    );
}

fn scheduler_for_loaded(model: LoadedModel, store: Arc<PromptCacheStore>) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        model,
        MlxcelTokenizer::stub(),
        vec![EOS_ID],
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

fn assert_paged_override_completes_and_reuses_snapshot(model: LoadedModel) {
    let store = test_store();
    let mut sched = scheduler_for_loaded(model, store.clone());
    let prompt = vec![1, 2, 3, 4, 5, 6];
    let rx1 = enqueue_turn(&mut sched, &prompt, 4);
    let out1 = finish_turn(&mut sched, &rx1);
    assert!(!out1.generated_token_ids.is_empty());
    assert!(
        store.stats().snapshot_entries >= 1,
        "first turn must donate a snapshot under paged decode override"
    );

    let rx2 = enqueue_turn(&mut sched, &prompt, 4);
    let out2 = finish_turn(&mut sched, &rx2);
    assert_eq!(
        out2.generated_token_ids, out1.generated_token_ids,
        "reused snapshot under paged decode override must decode identically"
    );
    assert!(
        store.stats().snapshot_hits >= 1,
        "second turn must hit the donated snapshot under paged decode override"
    );
}

#[test]
fn gemma4_scheduler_under_paged_decode_override_completes_and_reuses_snapshot() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_paged_override_completes_and_reuses_snapshot(LoadedModel::Gemma4(
        crate::models::gemma4_tests::build_synthetic_kv_shared_wrapper().without_paged_sliding(),
    ));
}

#[test]
fn afmoe_scheduler_under_paged_decode_override_completes_and_reuses_snapshot() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    assert_paged_override_completes_and_reuses_snapshot(LoadedModel::Afmoe(
        crate::models::afmoe::tests::build_tiny_afmoe(),
    ));
}

/// Issue #3326: Llama 4 under `--decode-storage-backend paged` keeps its
/// natural backend as `SchedulerOwned`, carries its chunked + full
/// `LayerState` vector beside the paged shadow block table, completes a
/// request, donates a snapshot, and reuses it on a follow-up request.
#[test]
fn llama4_runs_under_paged_decode_override_with_scheduler_owned_state() {
    let store = test_store();
    let (_tx, rx) = mpsc::channel();
    let mut sched = BatchScheduler::with_config(
        LoadedModel::Llama4(crate::models::llama4::synthetic_llama4_wrapper()),
        MlxcelTokenizer::stub(),
        vec![200_001],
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
    .with_prompt_cache(Some(store.clone()));
    install_thread_local_default_stream(sched.generation_stream.as_ref());

    assert_eq!(
        sched.engine.model().sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    assert!(matches!(
        sched.sequence_state_layout_override(),
        Some(SequenceStateLayout {
            backend: SequenceStateBackend::PagedKvCache,
            ..
        })
    ));

    let probe_seq = sched
        .allocate_sequence_state()
        .expect("paged override allocation succeeds for Llama 4");
    {
        let set = sched
            .engine
            .pool()
            .get(probe_seq)
            .expect("sequence is active");
        assert_eq!(set.backend, SequenceStateBackend::PagedKvCache);
        assert!(set.caches.is_empty());
        assert_eq!(set.layer_state().map(<[_]>::len), Some(4));
    }
    sched.engine.pool_mut().release(probe_seq);

    let first = prompt(12);
    let rx1 = enqueue(&mut sched, first.clone());
    run_to_completion(&mut sched, &rx1);

    let stats = store.stats();
    assert_eq!(stats.inserts, 0, "no detached K/V set was donated");
    assert_eq!(
        stats.snapshot_entries, 1,
        "Llama 4 donates a scheduler-owned snapshot"
    );

    let mut second = first;
    second.extend([1, 2, 3, 4]);
    let rx2 = enqueue(&mut sched, second);
    run_to_completion(&mut sched, &rx2);
    assert!(
        store.stats().snapshot_hits >= 1,
        "follow-up turn must hit the donated Llama 4 snapshot"
    );
}

fn paged_scheduler_for(loaded: LoadedModel) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        loaded,
        MlxcelTokenizer::stub(),
        vec![999],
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
    );
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

#[test]
fn deepseek_v4_scheduler_runs_under_paged_override() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = crate::models::deepseek_v4::deepseek_v4_tests::tiny_deepseek_v4_model();
    let mut sched = paged_scheduler_for(LoadedModel::DeepSeekV4(model));
    assert_eq!(
        sched.engine.model().sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    let seq_id = sched
        .allocate_sequence_state()
        .expect("allocation under --decode-storage-backend paged succeeds");
    assert_eq!(
        sched.engine.pool().layer_state(seq_id).map(<[_]>::len),
        Some(sched.engine.model().num_layers())
    );
    sched.engine.pool_mut().release(seq_id);

    let rx = enqueue(&mut sched, prompt(10));
    let result = run_to_completion(&mut sched, &rx);
    assert_eq!(result.generated_token_ids.len(), 1);
}

#[test]
fn iquestloopcoder_scheduler_runs_under_paged_override() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let wrapper = crate::models::iquestloopcoder_tests::tiny_iquestloopcoder_wrapper();
    let mut sched = paged_scheduler_for(LoadedModel::IQuestLoopCoder(wrapper));
    assert_eq!(
        sched.engine.model().sequence_state_layout().backend,
        SequenceStateBackend::SchedulerOwned
    );
    let seq_id = sched
        .allocate_sequence_state()
        .expect("allocation under --decode-storage-backend paged succeeds");
    assert_eq!(
        sched.engine.pool().layer_state(seq_id).map(<[_]>::len),
        Some(sched.engine.model().num_layers())
    );
    sched.engine.pool_mut().release(seq_id);

    let rx = enqueue(&mut sched, prompt(6));
    let result = run_to_completion(&mut sched, &rx);
    assert_eq!(result.generated_token_ids.len(), 1);
}

// ── GLM-5 Next: model-owned state without snapshot reuse (issue #3881) ──────

/// The tiny `glm5_next` VLM from the shared fixture checkpoint
/// (`tests/fixtures/glm5_next/`): KDA and HyperConnection state lives outside
/// the KV cache and the family does not override `supports_snapshot_reuse`.
fn glm5_next_fixture_vlm() -> crate::vision::Glm5NextVLModel {
    use crate::models::Glm5NextModel;
    use crate::models::glm5_next::Glm5NextTextConfig;
    use crate::models::glm5_next::sanitize::sanitize_weights;
    use crate::vision::encoders::glm5_next::{Glm5NextVisionConfig, Glm5NextVisionEncoder};
    use crate::vision::glm5_next::Glm5NextMediaTokenIds;

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next");
    let text = std::fs::read_to_string(dir.join("config.json")).expect("config.json");
    let cfg: serde_json::Value = serde_json::from_str(&text).expect("parse config.json");
    let text_config =
        Glm5NextTextConfig::from_value(cfg["text_config"].clone()).expect("text_config");
    let (group_size, bits) = text_config.group_size_and_bits();
    let mut vision_config: Glm5NextVisionConfig =
        serde_json::from_value(cfg["vision_config"].clone()).expect("vision_config");
    vision_config.quant_group_size = group_size;
    vision_config.quant_bits = bits;
    let raw = mlxcel_core::weights::load_safetensors(dir.join("model.safetensors"))
        .expect("model.safetensors");
    let weights =
        sanitize_weights(raw, &text_config, vision_config.in_channels as i32).expect("sanitize");
    let id = |key: &str| cfg[key].as_i64().expect("token id") as i32;

    crate::vision::Glm5NextVLModel {
        text: Glm5NextModel::from_weights(&weights, &text_config).expect("text stack"),
        vision: Glm5NextVisionEncoder::from_weights(&weights, &vision_config, "visual")
            .expect("vision tower"),
        processor: Default::default(),
        tokens: Glm5NextMediaTokenIds {
            image: id("image_token_id"),
            video: id("video_token_id"),
            image_start: id("image_start_token_id"),
            image_end: id("image_end_token_id"),
            video_start: id("video_start_token_id"),
            video_end: id("video_end_token_id"),
        },
    }
}

/// A scheduler with GLM-5 Next loaded on the paged decode backend, optionally
/// with a prompt cache installed.
fn glm5_next_scheduler(store: Option<Arc<PromptCacheStore>>) -> BatchScheduler {
    let (_tx, rx) = mpsc::channel();
    let sched = BatchScheduler::with_config(
        LoadedModel::Glm5NextVLM(glm5_next_fixture_vlm()),
        MlxcelTokenizer::stub_all_byte_fallback(),
        vec![EOS_ID],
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
    .with_prompt_cache(store);
    install_thread_local_default_stream(sched.generation_stream.as_ref());
    sched
}

/// Sorted `(token id, logprob)` pairs of one streamed step.
fn sorted_step(payload: mlxcel_core::sampling::TokenLogprobData) -> Vec<(i32, f32)> {
    let mut pairs = payload.top_alternatives;
    pairs.sort_by_key(|&(id, _)| id);
    pairs
}

/// Run one greedy request to completion, returning its result and the
/// per-step logprob tables. Drives the scheduler tick by tick so the
/// `TokenWithLogprobs` events can be collected before `Done`.
fn run_glm5_next_request(
    sched: &mut BatchScheduler,
    tokens: Vec<i32>,
) -> (
    crate::server::model_provider::GenerationResult,
    Vec<Vec<(i32, f32)>>,
) {
    let (tx, rx) = mpsc::channel();
    let mut opts = options();
    opts.max_tokens = 2;
    opts.ignore_eos = true;
    opts.logprobs = mlxcel_core::sampling::LogprobsConfig {
        enabled: true,
        top_k: 64,
        ..Default::default()
    };
    sched.enqueue_request(
        "prompt".to_string(),
        Some(tokens),
        opts,
        Vec::new(),
        Vec::new(),
        Vec::new(),
        tx,
        Arc::new(AtomicBool::new(false)),
        true,
    );
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    let mut steps = Vec::new();
    loop {
        match sched.decide_action() {
            BatchSchedulerAction::Prefill(id) => {
                sched.prepare_admission();
                sched.execute_prefill_action(id);
            }
            BatchSchedulerAction::Decode(ids) => sched.execute_decode_step(&ids),
            BatchSchedulerAction::Idle => {}
            other => panic!("unexpected scheduler action {other:?}"),
        }
        sched.finalize_completed();
        while let Ok(event) = rx.try_recv() {
            match event {
                GenerateEvent::TokenWithLogprobs(_, _, payload) => steps.push(sorted_step(payload)),
                GenerateEvent::Done(result) => return (result, steps),
                GenerateEvent::Error(err) => panic!("generation failed: {err}"),
                _ => {}
            }
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the request never finished"
        );
    }
}

/// Largest per-entry difference between two step-logprob tables, asserting
/// both tables describe the same tokens in the same order.
fn max_logprob_step_diff(a: &[Vec<(i32, f32)>], b: &[Vec<(i32, f32)>]) -> f32 {
    assert_eq!(a.len(), b.len(), "step count mismatch");
    let mut max_diff = 0.0f32;
    for (step_a, step_b) in a.iter().zip(b) {
        assert_eq!(step_a.len(), step_b.len(), "vocab logprob count mismatch");
        for (&(id_a, lp_a), &(id_b, lp_b)) in step_a.iter().zip(step_b) {
            assert_eq!(id_a, id_b, "token id mismatch");
            max_diff = max_diff.max((lp_a - lp_b).abs());
        }
    }
    max_diff
}

/// Issue #3881: GLM-5 Next keeps KDA and HyperConnection state outside the
/// KV cache and does not override `supports_snapshot_reuse`, so a second
/// request sharing a prefix must be declined with `ModelOwnedState` and answer
/// exactly like a cold run.
///
/// Fails if the decline is removed: the reject counter stays at zero and the
/// shared prefix would be reused without the state it depends on.
#[test]
fn glm5_next_shared_prefix_declines_with_model_owned_state_and_matches_cold_logits() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _runtime = crate::initialize_runtime();
    let store = test_store();

    // Precondition: the family has no snapshot reuse and its state is
    // scheduler-owned (it cannot be restored from a KV snapshot).
    let model = glm5_next_fixture_vlm();
    assert!(
        !LanguageModel::supports_snapshot_reuse(&model),
        "GLM-5 Next must not claim snapshot reuse"
    );
    assert_eq!(
        LanguageModel::sequence_state_layout(&model).backend,
        SequenceStateBackend::SchedulerOwned,
        "GLM-5 Next state is scheduler-owned"
    );

    let shared = [3, 9, 14, 22, 31, 40, 5, 17, 28, 36, 11, 44];
    let mut first_prompt = shared.to_vec();
    first_prompt.extend([2, 6, 13, 19]);
    let mut second_prompt = shared.to_vec();
    second_prompt.extend([8, 16, 23, 37]);

    let mut sched = glm5_next_scheduler(Some(store.clone()));
    let (first, _) = run_glm5_next_request(&mut sched, first_prompt);
    assert!(
        !first.generated_token_ids.is_empty(),
        "the first request must generate a token"
    );
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_model_owned_state,
        1,
        "a finished GLM-5 Next request must record the ModelOwnedState decline"
    );
    let stats = store.stats();
    assert_eq!(stats.entries, 0, "no prompt-cache entry may be stored");
    assert_eq!(
        stats.snapshot_entries, 0,
        "no model-state snapshot may be stored either"
    );
    assert_eq!(stats.inserts, 0, "no detached K/V set was donated");

    // Turn 2 shares the prefix: it is declined again and must not reuse it.
    let (second, second_logprobs) = run_glm5_next_request(&mut sched, second_prompt.clone());
    assert_eq!(
        second.cached_tokens, 0,
        "the shared prefix must not be reused on a model without snapshot reuse"
    );
    assert_eq!(
        sched
            .batch_observability
            .snapshot()
            .prompt_cache_reject_model_owned_state,
        2,
        "the second request declines again"
    );
    assert_eq!(store.stats().entries, 0, "still nothing stored");

    // The same prompt on a cold scheduler (no prompt cache at all) must
    // produce identical tokens and logits.
    let mut cold = glm5_next_scheduler(None);
    let (cold_result, cold_logprobs) = run_glm5_next_request(&mut cold, second_prompt);
    assert_eq!(second.generated_token_ids, cold_result.generated_token_ids);
    assert!(!second_logprobs.is_empty(), "logprobs must have streamed");
    let diff = max_logprob_step_diff(&second_logprobs, &cold_logprobs);
    assert!(
        diff < 2e-3,
        "a declined GLM-5 Next request must match the cold run, max diff {diff}"
    );
}
