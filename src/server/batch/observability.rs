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

//! Batch observability metrics for continuous batching.
//!
//! [`BatchObservability`] extends the existing [`super::super::state::BatchMetrics`]
//! with detailed counters for prefill, decode, and cache utilization. All fields
//! are atomic for lock-free reads from HTTP handlers and writes from the single
//! scheduler thread.
//!
//! The scheduler updates these counters at key lifecycle points (prefill start,
//! decode step, sequence completion) and HTTP handlers read them from `/health`
//! and `/metrics` endpoints without locking.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use mlxcel_core::cache::{PagedBatchDecodeStats, PagedCacheStats};
use serde::Serialize;

use super::mtp_policy::MtpPolicySnapshot;
use crate::server::prompt_cache::metrics::{PromptCacheRejectCounters, PromptCacheRejectReason};

/// Returns whether `MLXCEL_APC_TRACE=1` opt-in prompt-cache trace logging is
/// enabled (issue #774). Read exactly once via [`OnceLock`] so the store /
/// adopt / reject hot paths pay a single relaxed load per event rather than
/// an environment-variable lookup.
pub fn apc_trace_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("MLXCEL_APC_TRACE").ok().as_deref() == Some("1"))
}

/// Inclusive upper bounds for the per-request time-to-first-token histogram,
/// in milliseconds. Chosen to span sub-100ms short-prompt TTFT through the
/// multi-second range that long-prompt prefill produces (epic #623 #624).
const TTFT_MS_BUCKETS: [f64; 12] = [
    5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0,
];

/// Inclusive upper bounds for the per-request decode-rate histogram, in
/// tokens/second. Covers the range from heavily-batched large-model decode up
/// through small-model single-request rates on accelerated hardware.
const DECODE_TOK_S_BUCKETS: [f64; 12] = [
    1.0, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0, 300.0, 500.0, 1000.0,
];

/// Fixed-bucket cumulative histogram for per-request telemetry.
///
/// Prometheus histogram semantics: each observation lands in the first bucket
/// whose inclusive upper bound is `>= value`, otherwise the implicit `+Inf`
/// bucket. Bucket counts are stored non-cumulatively and made cumulative at
/// snapshot time. [`observe`](Self::observe) runs exactly once per request
/// completion (never per token), so the compare-exchange loop used to
/// accumulate the floating-point `_sum` is negligible overhead.
pub struct RequestHistogram {
    bounds: &'static [f64],
    counts: Vec<AtomicU64>,
    sum_bits: AtomicU64,
    count: AtomicU64,
}

impl RequestHistogram {
    fn new(bounds: &'static [f64]) -> Self {
        let counts = bounds.iter().map(|_| AtomicU64::new(0)).collect();
        Self {
            bounds,
            counts,
            sum_bits: AtomicU64::new(0.0_f64.to_bits()),
            count: AtomicU64::new(0),
        }
    }

    /// Record a single observation. Non-finite or negative values are clamped
    /// to `0.0` so a stray timing can never corrupt the running sum.
    pub fn observe(&self, value: f64) {
        let value = if value.is_finite() && value > 0.0 {
            value
        } else {
            0.0
        };
        self.count.fetch_add(1, Ordering::Relaxed);

        // Accumulate the f64 sum via a compare-exchange loop so the result is
        // correct regardless of writer count. Only reached once per request.
        let mut cur = self.sum_bits.load(Ordering::Relaxed);
        loop {
            let next = f64::from_bits(cur) + value;
            match self.sum_bits.compare_exchange_weak(
                cur,
                next.to_bits(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        for (i, &bound) in self.bounds.iter().enumerate() {
            if value <= bound {
                self.counts[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        // Value exceeds every finite bound; it belongs to the +Inf bucket only,
        // which the snapshot derives from the total `count`.
    }

    /// Snapshot with cumulative bucket counts (Prometheus `le` semantics).
    pub fn snapshot(&self) -> HistogramSnapshot {
        let mut cumulative = 0u64;
        let buckets = self
            .bounds
            .iter()
            .enumerate()
            .map(|(i, &bound)| {
                cumulative += self.counts[i].load(Ordering::Relaxed);
                (bound, cumulative)
            })
            .collect();
        HistogramSnapshot {
            buckets,
            sum: f64::from_bits(self.sum_bits.load(Ordering::Relaxed)),
            count: self.count.load(Ordering::Relaxed),
        }
    }
}

/// Serializable snapshot of a [`RequestHistogram`].
///
/// `buckets` holds `(inclusive_upper_bound, cumulative_count)` pairs for the
/// finite buckets; the `+Inf` bucket equals `count`. `sum` is the running total
/// of observed values.
#[derive(Debug, Clone)]
pub struct HistogramSnapshot {
    pub buckets: Vec<(f64, u64)>,
    pub sum: f64,
    pub count: u64,
}

/// Detailed observability counters for the batch scheduler.
///
/// These complement the coarser [`BatchMetrics`] already tracked in
/// `server/state.rs`. All operations use `Ordering::Relaxed` because
/// exactness is not required for monitoring -- slight staleness is
/// acceptable and avoids unnecessary memory barriers on the hot path.
pub struct BatchObservability {
    /// Last scheduler progress (or arrival of the first request) on the
    /// monotonic [`stall_clock_ms`] scale, zero while idle (#3633).
    pub(crate) last_step_ms: AtomicU64,
    /// Progress timestamp for which a probe already logged a stall.
    last_logged_stall: AtomicU64,
    // -- Counters (monotonically increasing) --
    /// Total sequences that entered the prefill stage.
    pub sequences_started: AtomicU64,
    /// Total sequences that completed generation (stop or length).
    pub sequences_completed: AtomicU64,
    /// Cumulative prompt tokens processed across all prefills.
    pub total_prefill_tokens: AtomicU64,
    /// Cumulative decode tokens generated across all sequences.
    pub total_decode_tokens: AtomicU64,
    /// Number of prefill chunks processed (chunked prefill only).
    pub prefill_chunks_processed: AtomicU64,
    /// Background prompt-cache warm-ups that ran to completion (issue #1144).
    pub prompt_cache_warmups_run: AtomicU64,
    /// Queued warm-ups dropped or declined before storing anything (#1144).
    pub prompt_cache_warmups_skipped: AtomicU64,
    /// Number of decode steps executed (one per tick per batch).
    pub decode_steps_processed: AtomicU64,
    /// Number of mixed prefill/decode ticks executed (issue #908 prototype).
    /// One increment per tick that advanced the decode batch **and** a parked
    /// chunked prefill together. Stays at zero unless `MLXCEL_MIXED_STEP` is
    /// set, which is what makes this counter the dispatch proof: a mixed-step
    /// benchmark whose delta is zero measured the default tick policy.
    pub mixed_steps_processed: AtomicU64,
    /// Number of fairness grants handed to a parked chunked prefill
    /// (issue #1011). One increment per tick where the grant counter reached
    /// `--prefill-grant-interval` and the tick was given to the parked prompt
    /// instead of to the decode batch it was competing with. This is the
    /// dispatch proof for the fairness policy the way `mixed_steps_processed`
    /// is for the #908 prototype: it can only move when the grant actually
    /// fires, so a benchmark whose delta is zero measured a server with the
    /// grant disabled (or one where no prefill was ever contended) rather than
    /// the shipped policy.
    pub prefill_grants_processed: AtomicU64,
    /// Budgeted steps executed (issue #3670, `--max-num-batched-tokens`). One
    /// increment per tick the token-budget planner ran; zero unless the budget
    /// is set, which makes it the dispatch proof for the budget.
    pub budgeted_steps_processed: AtomicU64,
    /// Prompt tokens the planned prefill pieces of those steps ran: a piece
    /// shortened to free KV blocks or an admission that was deferred counts
    /// what it forwarded, not what was planned.
    pub budgeted_prefill_tokens: AtomicU64,
    /// Budgeted steps that ran decode rows and at least one prefill piece in
    /// the same tick (a planned piece that did not run does not count).
    pub budgeted_mixed_steps: AtomicU64,
    /// Number of decode steps served by the lookahead async_eval pipeline
    /// (issue #632). One increment per steady pipelined tick where the batch
    /// committed a token from a prebuilt (async-scheduled) forward instead of
    /// running synchronously. Ticks that fall back to the synchronous path
    /// (admission, stop, preemption, ineligible sampling, `MLXCEL_FORCE_SYNC`)
    /// do not increment this, so the ratio against `decode_steps_processed`
    /// reports how often lookahead actually engaged.
    pub decode_lookahead_steps: AtomicU64,

    /// Decode forwards padded to a bucket size (issue #3667): the pooled CUDA
    /// path ran pad rows beside the real ones. Zero off CUDA, with
    /// `MLXCEL_DECODE_PADDING=0`, and for batches already at a bucket size.
    pub decode_padded_steps: AtomicU64,
    /// Decode graphs (issue #3668): steps answered by a captured CUDA graph,
    /// steps captured, graphs held and the bytes their buffers keep.
    pub decode_graph_replays: AtomicU64,
    pub decode_graph_captures: AtomicU64,
    pub decode_graphs: AtomicU64,
    pub decode_graph_bytes: AtomicU64,
    pub decode_graph_pipelined_replays: AtomicU64,
    /// Admissions joined to the pipelined decode loop (issue #3669): a
    /// decode tick committed the kept lookahead's step to the old rows and
    /// primed the next step over the joined batch.
    pub decode_lookahead_admission_joins: AtomicU64,
    /// Admissions that discarded a stored graph lookahead because the
    /// join was disabled or preemption was pending (#3669).
    pub decode_lookahead_admission_teardowns: AtomicU64,
    /// Routed requests whose detach reply timed out.
    pub output_thread_detach_timeouts: AtomicU64,

    // -- llama-server b10621 metric families (issue #1440) --
    /// Prompt tokens actually forwarded through prefill, excluding tokens
    /// satisfied by the prompt cache (b10621 `prompt_tokens_total`).
    pub llama_prompt_tokens_processed: AtomicU64,
    /// Prompt tokens satisfied by the prompt cache
    /// (b10621 `prompt_tokens_cached_total`).
    pub llama_prompt_tokens_cached: AtomicU64,
    /// Cumulative prompt-processing time in microseconds
    /// (b10621 `prompt_seconds_total`).
    pub llama_prompt_us_total: AtomicU64,
    /// Tokens generated across all requests (b10621 `tokens_predicted_total`).
    pub llama_predicted_tokens: AtomicU64,
    /// Cumulative generation time in microseconds
    /// (b10621 `tokens_predicted_seconds_total`).
    pub llama_predicted_us_total: AtomicU64,
    /// Non-empty decode steps: the mlxcel analogue of one `llama_decode()`
    /// call (b10621 `n_decode_total`). Excludes the zero-sized guard steps
    /// `decode_steps_processed` also counts.
    pub llama_decode_calls: AtomicU64,
    /// Sum of batch sizes over non-empty decode steps
    /// (numerator of b10621 `n_busy_slots_per_decode`).
    pub llama_busy_slots_total: AtomicU64,
    /// Largest observed prompt+generation sequence length
    /// (b10621 `n_tokens_max`).
    pub llama_n_tokens_max: AtomicU64,

    // -- Gauges (point-in-time values set by the scheduler) --
    /// Number of sequences currently in the active decode batch.
    pub current_batch_size: AtomicUsize,
    /// Number of requests waiting in the prefill queue.
    pub current_queue_depth: AtomicUsize,
    /// Number of active cache entries in the pool.
    pub cache_pool_active: AtomicUsize,
    /// Estimated memory bytes held by active KV caches.
    pub cache_pool_bytes: AtomicU64,
    /// Paged decode block size in tokens.
    pub cache_pool_paged_block_size: AtomicUsize,
    /// Total blocks currently known to the paged allocator.
    pub cache_pool_paged_blocks_allocated: AtomicU64,
    /// Blocks currently in live use by active sequences.
    pub cache_pool_paged_blocks_live: AtomicU64,
    /// Reusable blocks currently on the free list.
    pub cache_pool_paged_blocks_free: AtomicU64,
    /// Reserved bytes across active paged sequences.
    pub cache_pool_paged_bytes_reserved: AtomicU64,
    /// Visible bytes currently in use across active paged sequences.
    pub cache_pool_paged_bytes_in_use: AtomicU64,
    /// Slabs the paged pool appended past the startup plan's one per layer
    /// (issue #4314).
    pub cache_pool_paged_appended_slabs: AtomicU64,
    /// Bytes of those slabs, part of `cache_pool_paged_bytes_reserved`.
    pub cache_pool_paged_appended_slab_bytes: AtomicU64,
    /// Configured paged KV block-budget cap (epic #116 #122). `0` means
    /// unbounded (no `--kv-cache-budget` set) — the acquirable headroom under
    /// a cap is `budget - blocks_live`.
    pub cache_pool_paged_block_budget: AtomicU64,
    /// Times paged decode was requested but fell back to dense.
    pub decode_storage_fallbacks: AtomicU64,
    /// Sliding-window paged blocks that left their window and stay pinned
    /// for prompt-cache reuse, on live sequences and stored entries (#3256).
    pub sliding_retired_blocks: AtomicU64,
    /// Real bytes of [`Self::sliding_retired_blocks`].
    pub sliding_retired_bytes: AtomicU64,

    // -- paged decode kernel dispatch (issues #899, #903) --
    /// Layer decode steps served by the fused paged v2 kernel, cascade
    /// included.
    pub paged_decode_v2_launches: AtomicU64,
    /// Layer decode steps served by the gather-then-SDPA fallback inside the
    /// whole-batch path.
    pub paged_decode_gather_fallbacks: AtomicU64,
    /// Layer decode steps served by the two-level cascade decomposition
    /// (issue #903). A subset of `paged_decode_v2_launches`.
    pub cascade_launches: AtomicU64,
    /// Cumulative KV tokens hoisted into a shared-span launch. Against
    /// `cascade_launches` this is the mean shared-span length, which is the
    /// scheduler-visible answer to "how much prefix is actually being shared".
    pub cascade_shared_tokens: AtomicU64,
    /// Cumulative member count across cascade launches. Against
    /// `cascade_launches` this is the mean subgroup size.
    pub cascade_member_seqs: AtomicU64,
    /// Cascade launches that failed and fell back to the flat v2 launch.
    /// Non-zero means a planned decomposition is silently not running.
    pub cascade_failures: AtomicU64,

    // -- prompt-prefix cache --
    /// Cumulative count of successful prompt-cache adoptions (hits).
    pub prompt_cache_hits: AtomicU64,
    /// Cumulative count of prompt tokens that bypassed prefill because they
    /// were already present in the adopted detached KV cache.
    pub prompt_cache_hit_tokens: AtomicU64,
    /// Cumulative count of sequences that donated their cache back to the
    /// store on healthy completion.
    pub prompt_cache_inserts: AtomicU64,
    /// Cumulative count of donate-back attempts rejected by the store
    /// (e.g. `InsertError::OversizedEntry`, `InsertError::Disabled`,
    /// `InsertError::PrefixTooShort`).
    pub prompt_cache_insert_rejects: AtomicU64,
    /// Per-reason breakdown of prompt-cache reject/decline events across
    /// both the donate-back (insert) path and the adopt path (issue #774).
    /// A superset of `prompt_cache_insert_rejects`: it additionally covers
    /// adopt-path declines (mode mismatch, empty set, layout constraints,
    /// block-boundary flooring) that never call `store.insert`/
    /// `insert_snapshot` at all, so never touch that older counter.
    pub prompt_cache_reject_reasons: PromptCacheRejectCounters,

    // -- per-request latency/throughput histograms (epic #623 #624) --
    /// Per-request time-to-first-token (prefill latency), in milliseconds.
    /// Recorded once per completed request in `finalize_completed`.
    pub request_ttft_ms: RequestHistogram,
    /// Per-request decode throughput, in tokens/second. Recorded once per
    /// completed request as `decode_window_tokens / generation_only_ms`
    /// through `mlxcel_core::generate::decode_tok_per_sec`, so it counts only
    /// tokens produced inside the decode window (issue #2938).
    pub request_decode_tok_s: RequestHistogram,

    // -- host audio preprocessing (issue #873) --
    pub audio_source_duration_micros: AtomicU64,
    pub audio_source_samples: AtomicU64,
    pub audio_normalized_samples: AtomicU64,
    pub audio_feature_frames: AtomicU64,
    pub audio_effective_tokens: AtomicU64,
    pub audio_effective_prefill_tokens: AtomicU64,
    pub audio_preprocess_latency_micros: AtomicU64,
    pub audio_preprocess_rejections: AtomicU64,
    pub audio_reject_queue_full: AtomicU64,
    pub audio_reject_memory_limit: AtomicU64,
    pub audio_reject_worker_unavailable: AtomicU64,
    pub audio_reject_overflow: AtomicU64,
    pub audio_reject_waveform: AtomicU64,
    pub audio_reject_feature: AtomicU64,
    pub audio_reject_feature_panic: AtomicU64,
    pub audio_reject_context_limit: AtomicU64,
    pub audio_preprocess_cancelled: AtomicU64,
    pub audio_preprocess_queued_bytes: AtomicUsize,
    pub audio_preprocess_inflight_host_bytes: AtomicUsize,

    // -- adaptive B=1 MTP policy (issue #1257) --
    /// Latest state the worker published for the adaptive MTP policy, or
    /// `None` until it publishes one.
    ///
    /// Behind a light [`Mutex`] rather than atomics because the value carries
    /// the pairing key's three strings. That is affordable here: the worker
    /// writes it once at startup and then at most once per profiled B=1 burst,
    /// never per decode step and never at all once the verdict settles. The
    /// alternative, letting the HTTP handler reach into the scheduler's
    /// `MtpPolicy` directly, would put a lock on the decode path for a
    /// diagnostic endpoint's benefit; `MtpPolicy` is single-threaded by design
    /// and stays that way.
    mtp_policy: Mutex<Option<MtpPolicySnapshot>>,
}

impl Default for BatchObservability {
    fn default() -> Self {
        Self::new()
    }
}

/// Offset added to the stall clock so a reading is never the idle sentinel
/// `0`, and so a test can backdate a step by storing a small value.
const STALL_CLOCK_BASE_MS: u64 = 1 << 32;

/// Milliseconds on a process-local monotonic clock for the `/health` stall
/// probe (#3633). `Instant` never moves backward or jumps with NTP or manual
/// wall-clock changes, so a clock adjustment cannot fake or hide a stall.
fn stall_clock_ms() -> u64 {
    static ANCHOR: OnceLock<std::time::Instant> = OnceLock::new();
    let elapsed = ANCHOR.get_or_init(std::time::Instant::now).elapsed();
    STALL_CLOCK_BASE_MS.saturating_add(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX))
}

impl BatchObservability {
    /// Arm the probe before starting the first request, which may itself hang.
    /// Additional arrivals must not extend the deadline for existing work.
    pub(crate) fn scheduler_has_work(&self) {
        if self.last_step_ms.load(Ordering::Relaxed) == 0 {
            self.record_scheduler_step();
        }
    }

    pub(crate) fn record_scheduler_step(&self) {
        self.last_step_ms.store(stall_clock_ms(), Ordering::Relaxed);
    }

    pub(crate) fn scheduler_idle(&self) {
        self.last_step_ms.store(0, Ordering::Relaxed);
    }

    pub(crate) fn is_stalled(&self, timeout_seconds: u64) -> bool {
        if timeout_seconds == 0 {
            return false;
        }
        let last = self.last_step_ms.load(Ordering::Relaxed);
        let elapsed_ms = stall_clock_ms().saturating_sub(last);
        if last == 0 || elapsed_ms <= timeout_seconds.saturating_mul(1000) {
            return false;
        }
        if self.last_logged_stall.fetch_max(last, Ordering::Relaxed) < last {
            tracing::error!(elapsed_ms, timeout_seconds, "Engine stalled");
        }
        true
    }

    /// Create a zeroed observability instance.
    pub fn new() -> Self {
        Self {
            last_step_ms: AtomicU64::new(0),
            last_logged_stall: AtomicU64::new(0),
            sequences_started: AtomicU64::new(0),
            sequences_completed: AtomicU64::new(0),
            total_prefill_tokens: AtomicU64::new(0),
            total_decode_tokens: AtomicU64::new(0),
            prefill_chunks_processed: AtomicU64::new(0),
            prompt_cache_warmups_run: AtomicU64::new(0),
            prompt_cache_warmups_skipped: AtomicU64::new(0),
            decode_steps_processed: AtomicU64::new(0),
            mixed_steps_processed: AtomicU64::new(0),
            prefill_grants_processed: AtomicU64::new(0),
            budgeted_steps_processed: AtomicU64::new(0),
            budgeted_prefill_tokens: AtomicU64::new(0),
            budgeted_mixed_steps: AtomicU64::new(0),
            decode_lookahead_steps: AtomicU64::new(0),
            decode_padded_steps: AtomicU64::new(0),
            decode_graph_replays: AtomicU64::new(0),
            decode_graph_captures: AtomicU64::new(0),
            decode_graphs: AtomicU64::new(0),
            decode_graph_bytes: AtomicU64::new(0),
            decode_graph_pipelined_replays: AtomicU64::new(0),
            decode_lookahead_admission_joins: AtomicU64::new(0),
            decode_lookahead_admission_teardowns: AtomicU64::new(0),
            output_thread_detach_timeouts: AtomicU64::new(0),
            llama_prompt_tokens_processed: AtomicU64::new(0),
            llama_prompt_tokens_cached: AtomicU64::new(0),
            llama_prompt_us_total: AtomicU64::new(0),
            llama_predicted_tokens: AtomicU64::new(0),
            llama_predicted_us_total: AtomicU64::new(0),
            llama_decode_calls: AtomicU64::new(0),
            llama_busy_slots_total: AtomicU64::new(0),
            llama_n_tokens_max: AtomicU64::new(0),
            current_batch_size: AtomicUsize::new(0),
            current_queue_depth: AtomicUsize::new(0),
            cache_pool_active: AtomicUsize::new(0),
            cache_pool_bytes: AtomicU64::new(0),
            cache_pool_paged_block_size: AtomicUsize::new(0),
            cache_pool_paged_blocks_allocated: AtomicU64::new(0),
            cache_pool_paged_blocks_live: AtomicU64::new(0),
            cache_pool_paged_blocks_free: AtomicU64::new(0),
            cache_pool_paged_bytes_reserved: AtomicU64::new(0),
            cache_pool_paged_bytes_in_use: AtomicU64::new(0),
            cache_pool_paged_appended_slabs: AtomicU64::new(0),
            cache_pool_paged_appended_slab_bytes: AtomicU64::new(0),
            cache_pool_paged_block_budget: AtomicU64::new(0),
            decode_storage_fallbacks: AtomicU64::new(0),
            sliding_retired_blocks: AtomicU64::new(0),
            sliding_retired_bytes: AtomicU64::new(0),
            paged_decode_v2_launches: AtomicU64::new(0),
            paged_decode_gather_fallbacks: AtomicU64::new(0),
            cascade_launches: AtomicU64::new(0),
            cascade_shared_tokens: AtomicU64::new(0),
            cascade_member_seqs: AtomicU64::new(0),
            cascade_failures: AtomicU64::new(0),
            prompt_cache_hits: AtomicU64::new(0),
            prompt_cache_hit_tokens: AtomicU64::new(0),
            prompt_cache_inserts: AtomicU64::new(0),
            prompt_cache_insert_rejects: AtomicU64::new(0),
            prompt_cache_reject_reasons: PromptCacheRejectCounters::new(),
            request_ttft_ms: RequestHistogram::new(&TTFT_MS_BUCKETS),
            request_decode_tok_s: RequestHistogram::new(&DECODE_TOK_S_BUCKETS),
            audio_source_duration_micros: AtomicU64::new(0),
            audio_source_samples: AtomicU64::new(0),
            audio_normalized_samples: AtomicU64::new(0),
            audio_feature_frames: AtomicU64::new(0),
            audio_effective_tokens: AtomicU64::new(0),
            audio_effective_prefill_tokens: AtomicU64::new(0),
            audio_preprocess_latency_micros: AtomicU64::new(0),
            audio_preprocess_rejections: AtomicU64::new(0),
            audio_reject_queue_full: AtomicU64::new(0),
            audio_reject_memory_limit: AtomicU64::new(0),
            audio_reject_worker_unavailable: AtomicU64::new(0),
            audio_reject_overflow: AtomicU64::new(0),
            audio_reject_waveform: AtomicU64::new(0),
            audio_reject_feature: AtomicU64::new(0),
            audio_reject_feature_panic: AtomicU64::new(0),
            audio_reject_context_limit: AtomicU64::new(0),
            audio_preprocess_cancelled: AtomicU64::new(0),
            audio_preprocess_queued_bytes: AtomicUsize::new(0),
            audio_preprocess_inflight_host_bytes: AtomicUsize::new(0),
            mtp_policy: Mutex::new(None),
        }
    }

    /// Publish the adaptive MTP policy's current state (issue #1257).
    ///
    /// Called from the worker thread at the points where the policy can have
    /// changed: once when the scheduler attaches (or declines to attach) a
    /// policy, and after each profiled B=1 burst until the verdict settles.
    /// A poisoned lock is ignored rather than propagated: a stale diagnostic
    /// reading must never take the decode loop down.
    pub fn set_mtp_policy(&self, snapshot: MtpPolicySnapshot) {
        if let Ok(mut guard) = self.mtp_policy.lock() {
            *guard = Some(snapshot);
        }
    }

    /// The last published adaptive MTP policy state, or `None` when no worker
    /// has published one yet.
    #[must_use]
    pub fn mtp_policy_snapshot(&self) -> Option<MtpPolicySnapshot> {
        self.mtp_policy.lock().ok().and_then(|g| g.clone())
    }

    // -- Counter increments (called by the scheduler thread) --

    /// Record that a sequence has started prefill.
    pub fn record_prefill_start(&self, prompt_len: usize) {
        self.sequences_started.fetch_add(1, Ordering::Relaxed);
        self.total_prefill_tokens
            .fetch_add(prompt_len as u64, Ordering::Relaxed);
    }

    /// Record that a background prompt-cache warm-up ran to completion
    /// (issue #1144).
    ///
    /// Together with [`Self::record_prompt_cache_warmup_skip`] this is the
    /// attribution counter for the warm-up arm: it can only move when a warm-up
    /// actually restored an ancestor snapshot, prefilled the delta, and stored
    /// the result, so a benchmark comparing warm-up on against warm-up off can
    /// prove the two arms differ instead of reporting noise.
    ///
    /// Used by: `BatchScheduler::run_next_prompt_cache_warmup`
    pub fn record_prompt_cache_warmup_run(&self) {
        self.prompt_cache_warmups_run
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record that a queued warm-up was dropped or declined before storing
    /// anything (issue #1144): queue overflow, no ancestor snapshot to extend,
    /// already warm, or any failure along the way.
    ///
    /// Used by: `BatchScheduler::{enqueue_prompt_cache_warmup,
    /// run_next_prompt_cache_warmup}`
    pub fn record_prompt_cache_warmup_skip(&self) {
        self.prompt_cache_warmups_skipped
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record that a chunked prefill chunk was processed.
    pub fn record_prefill_chunk(&self) {
        self.prefill_chunks_processed
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record that one mixed prefill/decode tick was executed (issue #908).
    pub fn record_mixed_step(&self) {
        self.mixed_steps_processed.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that one fairness grant advanced a parked chunked prefill that
    /// was competing with a live decode batch (issue #1011).
    pub fn record_prefill_grant(&self) {
        self.prefill_grants_processed
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one budgeted step (issue #3670): the `prefill_tokens` its
    /// prefill pieces ran, and whether it ran decode rows and prefill in the
    /// same tick.
    pub fn record_budgeted_step(&self, prefill_tokens: usize, mixed: bool) {
        self.budgeted_steps_processed
            .fetch_add(1, Ordering::Relaxed);
        self.budgeted_prefill_tokens
            .fetch_add(prefill_tokens as u64, Ordering::Relaxed);
        if mixed {
            self.budgeted_mixed_steps.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record that one decode step was executed for a batch of the given size.
    pub fn record_decode_step(&self, batch_size: usize) {
        self.decode_steps_processed.fetch_add(1, Ordering::Relaxed);
        self.total_decode_tokens
            .fetch_add(batch_size as u64, Ordering::Relaxed);
        // b10621's `n_decode_total` counts real `llama_decode()` calls; the
        // zero-sized guard step above never dispatches a forward, so it is
        // excluded from the llama family while `decode_steps_processed`
        // keeps its historical meaning.
        if batch_size > 0 {
            self.llama_decode_calls.fetch_add(1, Ordering::Relaxed);
            self.llama_busy_slots_total
                .fetch_add(batch_size as u64, Ordering::Relaxed);
        }
    }

    /// Record that one decode step was served by the lookahead async_eval
    /// pipeline (issue #632). Called once per steady pipelined tick.
    pub fn record_lookahead_step(&self) {
        self.decode_lookahead_steps.fetch_add(1, Ordering::Relaxed);
    }

    /// Record one admission joined to the pipelined decode loop (#3669).
    pub fn record_admission_join(&self) {
        self.decode_lookahead_admission_joins
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one admission that tore a stored graph lookahead down (#3669).
    pub fn record_admission_teardown(&self) {
        self.decode_lookahead_admission_teardowns
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record one decode forward that ran with pad rows (issue #3667).
    pub fn record_padded_step(&self) {
        self.decode_padded_steps.fetch_add(1, Ordering::Relaxed);
    }

    /// Publish the engine's decode-graph counters (issue #3668): the totals
    /// of replayed and captured steps, the graphs held and their bytes.
    pub fn record_decode_graphs(&self, replays: u64, captures: u64, graphs: u64, bytes: u64) {
        self.decode_graph_replays.store(replays, Ordering::Relaxed);
        self.decode_graph_captures
            .store(captures, Ordering::Relaxed);
        self.decode_graphs.store(graphs, Ordering::Relaxed);
        self.decode_graph_bytes.store(bytes, Ordering::Relaxed);
    }

    /// Publish how many of the replayed decode steps were launched before
    /// the previous step's tokens were read (issue #3669).
    pub fn record_decode_graph_pipelined_replays(&self, replays: u64) {
        self.decode_graph_pipelined_replays
            .store(replays, Ordering::Relaxed);
    }

    /// Record that a sequence has completed generation.
    pub fn record_sequence_completed(&self) {
        self.sequences_completed.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that requested paged decode fell back to dense execution.
    pub fn record_decode_storage_fallback(&self) {
        self.decode_storage_fallbacks
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a successful prompt-cache hit.
    ///
    /// `matched_tokens` is the number of leading tokens covered by the
    /// adopted detached KV cache — exactly the count subtracted from the
    /// sequence's prefill workload.
    pub fn record_prompt_cache_hit(&self, matched_tokens: usize) {
        self.prompt_cache_hits.fetch_add(1, Ordering::Relaxed);
        self.prompt_cache_hit_tokens
            .fetch_add(matched_tokens as u64, Ordering::Relaxed);
    }

    /// Record a successful donate-back insert into the prompt cache store.
    pub fn record_prompt_cache_insert(&self) {
        self.prompt_cache_inserts.fetch_add(1, Ordering::Relaxed);
    }

    /// Record that a donate-back attempt was rejected by the store
    /// (oversized entry, feature disabled, prefix too short, …).
    pub fn record_prompt_cache_insert_reject(&self) {
        self.prompt_cache_insert_rejects
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record a prompt-cache reject/decline with its specific reason
    /// (issue #774). Called from both `donate_finished_sequence_cache` and
    /// `try_adopt_cached_prefix` in the scheduler at every real decline site.
    ///
    /// `seq_id` is `None` for adopt-path declines that occur before a
    /// sequence id has been allocated (the common case: most adopt declines
    /// happen before `allocate_sequence_state`/`cache_pool.adopt*` runs); it
    /// is `Some` for donate-path declines (a finished sequence always
    /// carries one) and the handful of adopt declines that occur after a
    /// sequence id was already allocated (the snapshot-restore-failure
    /// path). `context_len` is the matched-prefix length for adopt declines,
    /// or the donated token count for donate declines.
    ///
    /// Also emits a `tracing::info!` one-liner when `MLXCEL_APC_TRACE=1` is
    /// set (see [`apc_trace_enabled`]) so reject events are greppable
    /// without needing metrics scraping.
    pub fn record_prompt_cache_reject(
        &self,
        reason: PromptCacheRejectReason,
        seq_id: Option<u64>,
        context_len: usize,
    ) {
        self.record_prompt_cache_reject_detailed(reason, seq_id, context_len, None);
    }

    /// [`Self::record_prompt_cache_reject`] plus the stored entry's token
    /// length, for decline sites that have one specific stored entry in view
    /// (issue #1147). `entry_len` lands in the `last_reject` snapshot and is
    /// surfaced as `last_reject_entry_len` on `/v1/cache/stats`; the counters
    /// themselves are unchanged.
    pub fn record_prompt_cache_reject_detailed(
        &self,
        reason: PromptCacheRejectReason,
        seq_id: Option<u64>,
        context_len: usize,
        entry_len: Option<usize>,
    ) {
        self.prompt_cache_reject_reasons
            .record_detailed(reason, seq_id, context_len, entry_len);
        if apc_trace_enabled() {
            tracing::info!(
                apc_event = "reject",
                reason = reason.as_str(),
                seq_id = ?seq_id,
                context_len,
                entry_len = ?entry_len,
                "prompt-cache reject"
            );
        }
    }

    /// Record per-request completion telemetry: time-to-first-token and the
    /// observed decode rate. Called exactly once per finished sequence from the
    /// scheduler thread (never per token), so the cost is negligible.
    ///
    /// `generation_only_ms` and `decode_window_tokens` follow the
    /// [`GenerationResult`](crate::server::model_provider::GenerationResult)
    /// contract: the window duration and the tokens produced inside it. The
    /// decode rate is `decode_window_tokens / generation_only_ms`, computed by
    /// `mlxcel_core::generate::decode_tok_per_sec`, the rule `docs/benchmarks.md`
    /// "How decode tok/s is counted" sets for every decode tok/s figure. For
    /// the batch scheduler the first token comes out of prefill, so a request
    /// of N tokens contributes N-1 window tokens (issue #2938).
    ///
    /// Requests that produced no completion tokens are ignored: TTFT is
    /// undefined without a first token and a zero-length generation has no
    /// decode rate. The decode-rate observation is also skipped when the
    /// producer has no isolated decode window (`decode_window_tokens: None`,
    /// the encoder-decoder workers whose timing is whole wall time), when the
    /// window holds no tokens (a single-token completion), and when the
    /// window rounded to 0ms, where a rate is not measurable.
    ///
    /// The llama-server counters keep upstream's inputs: every completion
    /// token over `generation_only_ms`, as b10621's `n_decoded` and
    /// `t_token_generation` accumulate them.
    pub fn record_request_completion(
        &self,
        prompt_tokens: usize,
        cached_tokens: usize,
        prompt_eval_ms: u64,
        generation_only_ms: u64,
        completion_tokens: usize,
        decode_window_tokens: Option<usize>,
    ) {
        // llama-server b10621 metric families (#1440): per-request
        // accumulation matching upstream's `metrics.on_prompt_eval` /
        // `metrics.on_prediction`, recorded even for a request that produced
        // no completion tokens (upstream still counts its prompt).
        self.llama_prompt_tokens_processed.fetch_add(
            prompt_tokens.saturating_sub(cached_tokens) as u64,
            Ordering::Relaxed,
        );
        self.llama_prompt_tokens_cached
            .fetch_add(cached_tokens as u64, Ordering::Relaxed);
        self.llama_prompt_us_total
            .fetch_add(prompt_eval_ms * 1000, Ordering::Relaxed);
        self.llama_predicted_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        self.llama_predicted_us_total
            .fetch_add(generation_only_ms * 1000, Ordering::Relaxed);
        self.llama_n_tokens_max.fetch_max(
            (prompt_tokens + completion_tokens) as u64,
            Ordering::Relaxed,
        );
        if completion_tokens == 0 {
            return;
        }
        self.request_ttft_ms.observe(prompt_eval_ms as f64);
        if let Some(window_tokens) = decode_window_tokens
            && window_tokens > 0
            && generation_only_ms > 0
        {
            let decode_tok_s =
                mlxcel_core::generate::decode_tok_per_sec(window_tokens, generation_only_ms as f64);
            self.request_decode_tok_s.observe(decode_tok_s);
        }
    }

    /// Snapshot of the per-request TTFT histogram for the `/metrics` endpoint.
    pub fn ttft_ms_snapshot(&self) -> HistogramSnapshot {
        self.request_ttft_ms.snapshot()
    }

    /// Snapshot of the per-request decode-rate histogram for `/metrics`.
    pub fn decode_tok_s_snapshot(&self) -> HistogramSnapshot {
        self.request_decode_tok_s.snapshot()
    }

    pub(crate) fn record_audio_waveforms(&self, waveforms: &crate::audio::AudioWaveformBatch) {
        self.audio_source_duration_micros
            .fetch_add(waveforms.total_source_duration_micros, Ordering::Relaxed);
        self.audio_source_samples
            .fetch_add(waveforms.total_source_samples as u64, Ordering::Relaxed);
        self.audio_normalized_samples
            .fetch_add(waveforms.total_samples as u64, Ordering::Relaxed);
        self.audio_feature_frames
            .fetch_add(waveforms.estimated_frames as u64, Ordering::Relaxed);
        self.audio_effective_tokens
            .fetch_add(waveforms.effective_audio_tokens as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_audio_effective_prefill(&self, sequence_len: usize) {
        self.audio_effective_prefill_tokens
            .fetch_add(sequence_len as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_audio_preprocess_latency(&self, elapsed_micros: u64) {
        self.audio_preprocess_latency_micros
            .fetch_add(elapsed_micros, Ordering::Relaxed);
    }

    pub(crate) fn record_audio_waveform_rejection(&self) {
        self.audio_preprocess_rejections
            .fetch_add(1, Ordering::Relaxed);
        self.audio_reject_waveform.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_audio_feature_rejection(&self) {
        self.audio_preprocess_rejections
            .fetch_add(1, Ordering::Relaxed);
        self.audio_reject_feature.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_audio_cancelled(&self) {
        self.audio_preprocess_cancelled
            .fetch_add(1, Ordering::Relaxed);
    }

    // -- Gauge updates (called by the scheduler thread) --

    /// Update the point-in-time gauge values.
    pub fn update_gauges(
        &self,
        batch_size: usize,
        queue_depth: usize,
        cache_active: usize,
        cache_bytes: u64,
        paged_block_size: usize,
        paged_stats: Option<PagedCacheStats>,
        paged_block_budget: u64,
    ) {
        self.current_batch_size.store(batch_size, Ordering::Relaxed);
        self.current_queue_depth
            .store(queue_depth, Ordering::Relaxed);
        self.cache_pool_active
            .store(cache_active, Ordering::Relaxed);
        self.cache_pool_bytes.store(cache_bytes, Ordering::Relaxed);

        let stats = paged_stats.unwrap_or_default();
        self.cache_pool_paged_block_size
            .store(paged_block_size, Ordering::Relaxed);
        self.cache_pool_paged_blocks_allocated
            .store(stats.allocated_blocks as u64, Ordering::Relaxed);
        self.cache_pool_paged_blocks_live
            .store(stats.live_blocks as u64, Ordering::Relaxed);
        self.cache_pool_paged_blocks_free
            .store(stats.free_blocks as u64, Ordering::Relaxed);
        self.cache_pool_paged_bytes_reserved
            .store(stats.bytes_reserved as u64, Ordering::Relaxed);
        self.cache_pool_paged_bytes_in_use
            .store(stats.bytes_in_use as u64, Ordering::Relaxed);
        self.cache_pool_paged_appended_slabs
            .store(stats.appended_slabs as u64, Ordering::Relaxed);
        self.cache_pool_paged_appended_slab_bytes
            .store(stats.appended_slab_bytes as u64, Ordering::Relaxed);
        self.cache_pool_paged_block_budget
            .store(paged_block_budget, Ordering::Relaxed);
    }

    /// Mirror the core's paged-decode dispatch counters into the scheduler's
    /// observability (issues #899, #903).
    ///
    /// The counters live in `mlxcel-core` because that is where the decision is
    /// made, and they are process-wide monotonic sums, so this is a copy rather
    /// than an accumulation. Copying them here is what puts "which attention
    /// kernel is this server actually running, and is the shared prefix being
    /// hoisted" into `/health` and `/metrics` without a profiler.
    /// Publish the retired sliding-window footprint (issue #3256).
    pub fn update_sliding_retired_gauges(&self, blocks: u64, bytes: u64) {
        self.sliding_retired_blocks.store(blocks, Ordering::Relaxed);
        self.sliding_retired_bytes.store(bytes, Ordering::Relaxed);
    }

    pub fn update_paged_decode_gauges(&self, stats: PagedBatchDecodeStats) {
        self.paged_decode_v2_launches
            .store(stats.v2_launches, Ordering::Relaxed);
        self.paged_decode_gather_fallbacks
            .store(stats.gather_fallbacks, Ordering::Relaxed);
        self.cascade_launches
            .store(stats.cascade_launches, Ordering::Relaxed);
        self.cascade_shared_tokens
            .store(stats.cascade_shared_tokens, Ordering::Relaxed);
        self.cascade_member_seqs
            .store(stats.cascade_member_seqs, Ordering::Relaxed);
        self.cascade_failures
            .store(stats.cascade_failures, Ordering::Relaxed);
    }

    // -- Snapshot for HTTP handlers --

    /// Create a serializable snapshot of the current observability state.
    pub fn snapshot(&self) -> ObservabilitySnapshot {
        ObservabilitySnapshot {
            sequences_started: self.sequences_started.load(Ordering::Relaxed),
            sequences_completed: self.sequences_completed.load(Ordering::Relaxed),
            total_prefill_tokens: self.total_prefill_tokens.load(Ordering::Relaxed),
            total_decode_tokens: self.total_decode_tokens.load(Ordering::Relaxed),
            prefill_chunks_processed: self.prefill_chunks_processed.load(Ordering::Relaxed),
            prompt_cache_warmups_run: self.prompt_cache_warmups_run.load(Ordering::Relaxed),
            prompt_cache_warmups_skipped: self.prompt_cache_warmups_skipped.load(Ordering::Relaxed),
            decode_steps_processed: self.decode_steps_processed.load(Ordering::Relaxed),
            mixed_steps_processed: self.mixed_steps_processed.load(Ordering::Relaxed),
            prefill_grants_processed: self.prefill_grants_processed.load(Ordering::Relaxed),
            budgeted_steps_processed: self.budgeted_steps_processed.load(Ordering::Relaxed),
            budgeted_prefill_tokens: self.budgeted_prefill_tokens.load(Ordering::Relaxed),
            budgeted_mixed_steps: self.budgeted_mixed_steps.load(Ordering::Relaxed),
            decode_lookahead_steps: self.decode_lookahead_steps.load(Ordering::Relaxed),
            decode_padded_steps: self.decode_padded_steps.load(Ordering::Relaxed),
            decode_graph_replays: self.decode_graph_replays.load(Ordering::Relaxed),
            decode_graph_captures: self.decode_graph_captures.load(Ordering::Relaxed),
            decode_graphs: self.decode_graphs.load(Ordering::Relaxed),
            decode_graph_bytes: self.decode_graph_bytes.load(Ordering::Relaxed),
            decode_graph_pipelined_replays: self
                .decode_graph_pipelined_replays
                .load(Ordering::Relaxed),
            decode_lookahead_admission_joins: self
                .decode_lookahead_admission_joins
                .load(Ordering::Relaxed),
            output_thread_detach_timeouts: self
                .output_thread_detach_timeouts
                .load(Ordering::Relaxed),
            decode_lookahead_admission_teardowns: self
                .decode_lookahead_admission_teardowns
                .load(Ordering::Relaxed),
            current_batch_size: self.current_batch_size.load(Ordering::Relaxed),
            current_queue_depth: self.current_queue_depth.load(Ordering::Relaxed),
            cache_pool_active: self.cache_pool_active.load(Ordering::Relaxed),
            cache_pool_bytes: self.cache_pool_bytes.load(Ordering::Relaxed),
            cache_pool_paged_block_size: self.cache_pool_paged_block_size.load(Ordering::Relaxed),
            cache_pool_paged_blocks_allocated: self
                .cache_pool_paged_blocks_allocated
                .load(Ordering::Relaxed),
            cache_pool_paged_blocks_live: self.cache_pool_paged_blocks_live.load(Ordering::Relaxed),
            cache_pool_paged_blocks_free: self.cache_pool_paged_blocks_free.load(Ordering::Relaxed),
            cache_pool_paged_bytes_reserved: self
                .cache_pool_paged_bytes_reserved
                .load(Ordering::Relaxed),
            cache_pool_paged_bytes_in_use: self
                .cache_pool_paged_bytes_in_use
                .load(Ordering::Relaxed),
            cache_pool_paged_appended_slabs: self
                .cache_pool_paged_appended_slabs
                .load(Ordering::Relaxed),
            cache_pool_paged_appended_slab_bytes: self
                .cache_pool_paged_appended_slab_bytes
                .load(Ordering::Relaxed),
            cache_pool_paged_block_budget: self
                .cache_pool_paged_block_budget
                .load(Ordering::Relaxed),
            decode_storage_fallbacks: self.decode_storage_fallbacks.load(Ordering::Relaxed),
            sliding_retired_blocks: self.sliding_retired_blocks.load(Ordering::Relaxed),
            sliding_retired_bytes: self.sliding_retired_bytes.load(Ordering::Relaxed),
            paged_decode_v2_launches: self.paged_decode_v2_launches.load(Ordering::Relaxed),
            paged_decode_gather_fallbacks: self
                .paged_decode_gather_fallbacks
                .load(Ordering::Relaxed),
            cascade_launches: self.cascade_launches.load(Ordering::Relaxed),
            cascade_shared_tokens: self.cascade_shared_tokens.load(Ordering::Relaxed),
            cascade_member_seqs: self.cascade_member_seqs.load(Ordering::Relaxed),
            cascade_failures: self.cascade_failures.load(Ordering::Relaxed),
            audio_source_duration_micros: self.audio_source_duration_micros.load(Ordering::Relaxed),
            audio_source_samples: self.audio_source_samples.load(Ordering::Relaxed),
            audio_normalized_samples: self.audio_normalized_samples.load(Ordering::Relaxed),
            audio_feature_frames: self.audio_feature_frames.load(Ordering::Relaxed),
            audio_effective_tokens: self.audio_effective_tokens.load(Ordering::Relaxed),
            audio_effective_prefill_tokens: self
                .audio_effective_prefill_tokens
                .load(Ordering::Relaxed),
            audio_preprocess_latency_micros: self
                .audio_preprocess_latency_micros
                .load(Ordering::Relaxed),
            audio_preprocess_rejections: self.audio_preprocess_rejections.load(Ordering::Relaxed),
            audio_reject_queue_full: self.audio_reject_queue_full.load(Ordering::Relaxed),
            audio_reject_memory_limit: self.audio_reject_memory_limit.load(Ordering::Relaxed),
            audio_reject_worker_unavailable: self
                .audio_reject_worker_unavailable
                .load(Ordering::Relaxed),
            audio_reject_overflow: self.audio_reject_overflow.load(Ordering::Relaxed),
            audio_reject_waveform: self.audio_reject_waveform.load(Ordering::Relaxed),
            audio_reject_feature: self.audio_reject_feature.load(Ordering::Relaxed),
            audio_reject_feature_panic: self.audio_reject_feature_panic.load(Ordering::Relaxed),
            audio_reject_context_limit: self.audio_reject_context_limit.load(Ordering::Relaxed),
            audio_preprocess_cancelled: self.audio_preprocess_cancelled.load(Ordering::Relaxed),
            audio_preprocess_queued_bytes: self
                .audio_preprocess_queued_bytes
                .load(Ordering::Relaxed),
            audio_preprocess_inflight_host_bytes: self
                .audio_preprocess_inflight_host_bytes
                .load(Ordering::Relaxed),
            prompt_cache_hits: self.prompt_cache_hits.load(Ordering::Relaxed),
            prompt_cache_hit_tokens: self.prompt_cache_hit_tokens.load(Ordering::Relaxed),
            prompt_cache_inserts: self.prompt_cache_inserts.load(Ordering::Relaxed),
            prompt_cache_insert_rejects: self.prompt_cache_insert_rejects.load(Ordering::Relaxed),
            prompt_cache_reject_oversized: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::Oversized),
            prompt_cache_reject_disabled: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::Disabled),
            prompt_cache_reject_prefix_too_short: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::PrefixTooShort),
            prompt_cache_reject_mode_mismatch: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::ModeMismatch),
            prompt_cache_reject_kv_mode_mismatch: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::KvModeMismatch),
            prompt_cache_reject_empty_set: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::EmptySet),
            prompt_cache_reject_layout_constraints: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::LayoutConstraints),
            prompt_cache_reject_block_boundary_floor: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::BlockBoundaryFloor),
            prompt_cache_reject_snapshot_diverged: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::SnapshotDiverged),
            prompt_cache_reject_model_owned_state: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::ModelOwnedState),
            prompt_cache_reject_memory_reserve: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::MemoryReserve),
            prompt_cache_reject_kv_mode_not_snapshotable: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::KvModeNotSnapshotable),
            prompt_cache_reject_sliding_window_evicted: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::SlidingWindowEvicted),
            prompt_cache_reject_state_offset_mismatch: self
                .prompt_cache_reject_reasons
                .count(PromptCacheRejectReason::StateOffsetMismatch),
            mtp_policy: self.mtp_policy_snapshot(),
            prompt_cache_last_reject: self.prompt_cache_reject_reasons.last().map(|r| {
                PromptCacheLastRejectSnapshot {
                    reason: r.reason,
                    seq_id: r.seq_id,
                    context_len: r.context_len as u64,
                    entry_len: r.entry_len.map(|len| len as u64),
                    at_unix_ms: r.at_unix_ms,
                }
            }),
        }
    }
}

/// Serializable point-in-time snapshot of batch observability metrics.
///
/// Returned by [`BatchObservability::snapshot()`] and included in the
/// `/health` endpoint response when the batch scheduler is active.
#[derive(Debug, Clone, Serialize)]
pub struct ObservabilitySnapshot {
    pub sequences_started: u64,
    pub sequences_completed: u64,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub prefill_chunks_processed: u64,
    /// Background prompt-cache warm-ups that ran to completion (issue #1144).
    pub prompt_cache_warmups_run: u64,
    /// Queued warm-ups dropped or declined before storing anything (#1144).
    pub prompt_cache_warmups_skipped: u64,
    pub decode_steps_processed: u64,
    /// Mixed prefill/decode ticks (issue #908 prototype); zero unless
    /// `MLXCEL_MIXED_STEP` is set.
    pub mixed_steps_processed: u64,
    /// Fairness grants handed to a parked chunked prefill (issue #1011); zero
    /// when `--prefill-grant-interval 0` disables the policy, or when no
    /// chunked prefill ever competed with a live decode batch.
    pub prefill_grants_processed: u64,
    /// Budgeted steps (issue #3670); zero unless `--max-num-batched-tokens`
    /// is set.
    pub budgeted_steps_processed: u64,
    /// Prompt tokens the budgeted steps' prefill pieces ran (issue #3670).
    pub budgeted_prefill_tokens: u64,
    /// Budgeted steps that decoded and prefilled in the same tick (#3670).
    pub budgeted_mixed_steps: u64,
    /// Decode steps served by the lookahead async_eval pipeline (issue #632).
    pub decode_lookahead_steps: u64,
    /// Decode forwards padded to a bucket size (issue #3667).
    pub decode_padded_steps: u64,
    pub decode_graph_replays: u64,
    pub decode_graph_captures: u64,
    pub decode_graphs: u64,
    pub decode_graph_bytes: u64,
    pub decode_graph_pipelined_replays: u64,
    /// Admissions joined to the pipelined decode loop (issue #3669).
    pub decode_lookahead_admission_joins: u64,
    /// Admissions that discarded a stored graph lookahead because the
    /// join was disabled or preemption was pending (#3669).
    pub decode_lookahead_admission_teardowns: u64,
    /// Routed requests whose detach reply timed out.
    pub output_thread_detach_timeouts: u64,
    pub current_batch_size: usize,
    pub current_queue_depth: usize,
    pub cache_pool_active: usize,
    pub cache_pool_bytes: u64,
    pub cache_pool_paged_block_size: usize,
    pub cache_pool_paged_blocks_allocated: u64,
    pub cache_pool_paged_blocks_live: u64,
    pub cache_pool_paged_blocks_free: u64,
    pub cache_pool_paged_bytes_reserved: u64,
    pub cache_pool_paged_bytes_in_use: u64,
    pub cache_pool_paged_appended_slabs: u64,
    pub cache_pool_paged_appended_slab_bytes: u64,
    pub cache_pool_paged_block_budget: u64,
    pub decode_storage_fallbacks: u64,
    /// Retired sliding-window blocks pinned for reuse (issue #3256).
    pub sliding_retired_blocks: u64,
    /// Real bytes of the retired sliding-window blocks (issue #3256).
    pub sliding_retired_bytes: u64,
    /// Layer decode steps served by the fused paged v2 kernel (issue #899),
    /// cascade included.
    pub paged_decode_v2_launches: u64,
    /// Layer decode steps served by the gather-then-SDPA fallback.
    pub paged_decode_gather_fallbacks: u64,
    /// Layer decode steps served by the cascade decomposition (issue #903).
    pub cascade_launches: u64,
    /// Cumulative shared-span tokens; over `cascade_launches` this is the mean
    /// shared-span length.
    pub cascade_shared_tokens: u64,
    /// Cumulative member count; over `cascade_launches` this is the mean
    /// subgroup size.
    pub cascade_member_seqs: u64,
    /// Planned cascade launches that fell back to flat v2.
    pub cascade_failures: u64,
    pub audio_source_duration_micros: u64,
    pub audio_source_samples: u64,
    pub audio_normalized_samples: u64,
    pub audio_feature_frames: u64,
    pub audio_effective_tokens: u64,
    pub audio_effective_prefill_tokens: u64,
    pub audio_preprocess_latency_micros: u64,
    pub audio_preprocess_rejections: u64,
    pub audio_reject_queue_full: u64,
    pub audio_reject_memory_limit: u64,
    pub audio_reject_worker_unavailable: u64,
    pub audio_reject_overflow: u64,
    pub audio_reject_waveform: u64,
    pub audio_reject_feature: u64,
    pub audio_reject_feature_panic: u64,
    pub audio_reject_context_limit: u64,
    pub audio_preprocess_cancelled: u64,
    pub audio_preprocess_queued_bytes: usize,
    pub audio_preprocess_inflight_host_bytes: usize,
    /// successful prompt-cache adoptions.
    pub prompt_cache_hits: u64,
    /// tokens skipped due to cache hits (Σ
    /// matched-prefix lengths across all hits).
    pub prompt_cache_hit_tokens: u64,
    /// successful donate-back inserts.
    pub prompt_cache_inserts: u64,
    /// rejected donate-back inserts (oversized
    /// entry, store disabled, prefix too short, …).
    pub prompt_cache_insert_rejects: u64,
    /// Per-reason prompt-cache reject/decline counts (issue #774). See
    /// [`PromptCacheRejectReason`] for what each reason covers; this is a
    /// superset of `prompt_cache_insert_rejects` that also counts adopt-path
    /// declines.
    pub prompt_cache_reject_oversized: u64,
    pub prompt_cache_reject_disabled: u64,
    pub prompt_cache_reject_prefix_too_short: u64,
    pub prompt_cache_reject_mode_mismatch: u64,
    pub prompt_cache_reject_kv_mode_mismatch: u64,
    pub prompt_cache_reject_empty_set: u64,
    pub prompt_cache_reject_layout_constraints: u64,
    pub prompt_cache_reject_block_boundary_floor: u64,
    /// Structural snapshot-divergence declines (issue #1147): a same-session
    /// snapshot candidate existed but was not a prefix of the request. A
    /// non-zero value here alongside `snapshot_hits = 0` is the signature of
    /// the multi-turn miss class epic #1148 covers, and separates it from a
    /// genuinely cold store.
    pub prompt_cache_reject_snapshot_diverged: u64,
    /// Donate-path declines for a model-owned family (issue #1346): the model
    /// keeps its K/V in its own `ModelOwnedSequenceState`, so the paged
    /// sequence it was allocated is shadow accounting with no K/V behind it.
    /// A non-zero value here with `prompt_cache_inserts` at zero is the
    /// expected steady state for Gemma 3 and Llama 4 under
    /// `--decode-storage-backend paged`, and it is what makes that decline
    /// visible instead of silent.
    pub prompt_cache_reject_model_owned_state: u64,
    /// Snapshots and state checkpoints the macOS memory guardrail declined
    /// because storing them would take the host below its memory reserve
    /// (issue #3146). A non-zero value with `prompt_cache_inserts` at zero
    /// means the host, not the request, kept the store empty.
    pub prompt_cache_reject_memory_reserve: u64,
    /// Snapshot donations declined because a layer of the model stores a KV
    /// mode a model-state snapshot cannot carry (`Turbo4Delegated` or
    /// `Turbo3Asym` on a full-attention layer, issue #3250). A non-zero value
    /// means prefix reuse is off for this model under its KV cache mode.
    pub prompt_cache_reject_kv_mode_not_snapshotable: u64,
    /// Paged sliding-window matches declined because the sliding blocks the
    /// adoption point needed were already evicted (issue #3256).
    pub prompt_cache_reject_sliding_window_evicted: u64,
    /// Speculative burst donations declined because the state's offset did
    /// not describe a prefix of the prompt plus its committed tail (issue
    /// #3794).
    pub prompt_cache_reject_state_offset_mismatch: u64,
    /// Most recent prompt-cache reject/decline event, if any has happened
    /// yet.
    pub prompt_cache_last_reject: Option<PromptCacheLastRejectSnapshot>,
    /// Last published state of the adaptive B=1 MTP policy (issue #1257), or
    /// `None` when no worker has published one. The dedicated
    /// `GET /v1/internal/mtp-policy` endpoint is the supported read interface;
    /// this field carries the same value into `/health` for operators who are
    /// already polling it.
    pub mtp_policy: Option<MtpPolicySnapshot>,
}

/// Serializable snapshot of [`crate::server::prompt_cache::PromptCacheLastReject`]
/// for the `/v1/cache/stats` JSON body and the `/health` observability
/// snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PromptCacheLastRejectSnapshot {
    pub reason: &'static str,
    pub seq_id: Option<u64>,
    pub context_len: u64,
    /// Token length of the stored entry the decline was about, when the
    /// decline site had one specific entry in view. `None` for every reason
    /// except `snapshot_diverged` today; there it is the stored snapshot's
    /// length, so `context_len` / `entry_len` reads as "agreed on N of M
    /// stored tokens".
    pub entry_len: Option<u64>,
    pub at_unix_ms: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stall probe runs on a monotonic scale that never reads as the idle
    /// sentinel, and arrivals keep the deadline of the oldest pending work.
    #[test]
    fn stall_probe_uses_a_monotonic_deadline_that_arrivals_do_not_extend() {
        let obs = BatchObservability::new();
        let first = stall_clock_ms();
        assert!(first >= STALL_CLOCK_BASE_MS);
        assert!(stall_clock_ms() >= first);

        assert!(!obs.is_stalled(1), "idle is never stalled");
        obs.scheduler_has_work();
        assert!(!obs.is_stalled(1), "fresh work is within the deadline");

        let overdue = stall_clock_ms() - 5_000;
        obs.last_step_ms.store(overdue, Ordering::Relaxed);
        obs.scheduler_has_work();
        assert_eq!(obs.last_step_ms.load(Ordering::Relaxed), overdue);
        assert!(obs.is_stalled(1));
        assert!(!obs.is_stalled(10), "a longer timeout is not yet exceeded");
        assert!(!obs.is_stalled(0), "zero disables the probe");

        obs.record_scheduler_step();
        assert!(!obs.is_stalled(1), "a step restores readiness");
        obs.last_step_ms.store(overdue, Ordering::Relaxed);
        obs.scheduler_idle();
        assert!(!obs.is_stalled(1), "going idle restores readiness");
    }

    #[test]
    fn new_observability_starts_zeroed() {
        let obs = BatchObservability::new();
        let snap = obs.snapshot();
        assert_eq!(snap.sequences_started, 0);
        assert_eq!(snap.sequences_completed, 0);
        assert_eq!(snap.total_prefill_tokens, 0);
        assert_eq!(snap.total_decode_tokens, 0);
        assert_eq!(snap.prefill_chunks_processed, 0);
        assert_eq!(snap.decode_steps_processed, 0);
        assert_eq!(snap.decode_lookahead_steps, 0);
        assert_eq!(snap.current_batch_size, 0);
        assert_eq!(snap.current_queue_depth, 0);
        assert_eq!(snap.cache_pool_active, 0);
        assert_eq!(snap.cache_pool_bytes, 0);
        assert_eq!(snap.cache_pool_paged_block_size, 0);
        assert_eq!(snap.cache_pool_paged_blocks_allocated, 0);
        assert_eq!(snap.cache_pool_paged_blocks_live, 0);
        assert_eq!(snap.cache_pool_paged_blocks_free, 0);
        assert_eq!(snap.cache_pool_paged_bytes_reserved, 0);
        assert_eq!(snap.cache_pool_paged_bytes_in_use, 0);
        assert_eq!(snap.decode_storage_fallbacks, 0);
        assert_eq!(snap.prompt_cache_hits, 0);
        assert_eq!(snap.prompt_cache_hit_tokens, 0);
        assert_eq!(snap.prompt_cache_inserts, 0);
        assert_eq!(snap.prompt_cache_insert_rejects, 0);
        assert_eq!(
            snap.mtp_policy, None,
            "no worker has published a policy state on a fresh instance"
        );
    }

    /// The publish/read seam issue #1257 relies on: the worker thread writes
    /// the policy state here and the HTTP handler reads it back, so
    /// `MtpPolicy` itself never has to be shared or locked.
    #[test]
    fn mtp_policy_publishes_and_reads_back() {
        use super::super::mtp_policy::{
            MtpPolicySnapshot, MtpPolicyStatus, MtpPolicyUnavailableReason, Verdict,
        };

        let obs = BatchObservability::new();
        assert_eq!(obs.mtp_policy_snapshot(), None);

        obs.set_mtp_policy(MtpPolicySnapshot::unavailable(
            MtpPolicyUnavailableReason::WorkerNotReady,
            None,
        ));
        let published = obs.mtp_policy_snapshot().expect("published");
        assert_eq!(published.status, MtpPolicyStatus::Unavailable);

        // A later publish replaces the earlier one: the endpoint reports the
        // current state, never a history.
        let settled = MtpPolicySnapshot {
            status: MtpPolicyStatus::Settled,
            reason: None,
            decline_detail: None,
            target: Some("t".to_string()),
            drafter: Some("d".to_string()),
            hardware: Some("M5-16c".to_string()),
            block_size: Some(4),
            mtp_enabled: Some(true),
            verdict: Some(Verdict::Enable),
            acceptance_rate: Some(0.62),
            samples: 4,
            samples_required: 4,
        };
        obs.set_mtp_policy(settled.clone());
        assert_eq!(obs.mtp_policy_snapshot(), Some(settled.clone()));
        assert_eq!(
            obs.snapshot().mtp_policy,
            Some(settled),
            "the full observability snapshot carries the same value"
        );
    }

    #[test]
    fn record_prefill_increments_counters() {
        let obs = BatchObservability::new();
        obs.record_prefill_start(128);
        obs.record_prefill_start(256);
        let snap = obs.snapshot();
        assert_eq!(snap.sequences_started, 2);
        assert_eq!(snap.total_prefill_tokens, 384);
    }

    #[test]
    fn record_decode_step_increments_counters() {
        let obs = BatchObservability::new();
        obs.record_decode_step(4);
        obs.record_decode_step(3);
        let snap = obs.snapshot();
        assert_eq!(snap.decode_steps_processed, 2);
        assert_eq!(snap.total_decode_tokens, 7);
    }

    #[test]
    fn record_completion_increments_counter() {
        let obs = BatchObservability::new();
        obs.record_sequence_completed();
        obs.record_sequence_completed();
        obs.record_sequence_completed();
        assert_eq!(obs.snapshot().sequences_completed, 3);
    }

    #[test]
    fn update_gauges_sets_values() {
        let obs = BatchObservability::new();
        obs.update_gauges(
            4,
            10,
            8,
            1024 * 1024,
            32,
            Some(PagedCacheStats {
                allocated_blocks: 16,
                live_blocks: 12,
                free_blocks: 4,
                bytes_reserved: 8192,
                bytes_in_use: 6144,
                appended_slabs: 2,
                appended_slab_bytes: 1024,
            }),
            64,
        );
        let snap = obs.snapshot();
        assert_eq!(snap.current_batch_size, 4);
        assert_eq!(snap.current_queue_depth, 10);
        assert_eq!(snap.cache_pool_active, 8);
        assert_eq!(snap.cache_pool_bytes, 1024 * 1024);
        assert_eq!(snap.cache_pool_paged_block_size, 32);
        assert_eq!(snap.cache_pool_paged_blocks_allocated, 16);
        assert_eq!(snap.cache_pool_paged_blocks_live, 12);
        assert_eq!(snap.cache_pool_paged_blocks_free, 4);
        assert_eq!(snap.cache_pool_paged_bytes_reserved, 8192);
        assert_eq!(snap.cache_pool_paged_bytes_in_use, 6144);
        assert_eq!(snap.cache_pool_paged_appended_slabs, 2);
        assert_eq!(snap.cache_pool_paged_appended_slab_bytes, 1024);
        assert_eq!(snap.cache_pool_paged_block_budget, 64);
    }

    #[test]
    fn record_request_completion_populates_histograms() {
        let obs = BatchObservability::new();
        // 200ms TTFT, 101 tokens: the first came out of prefill, so the
        // 1000ms window holds 100 -> 100 tok/s.
        obs.record_request_completion(108, 0, 200, 1000, 101, Some(100));
        // 40ms TTFT, 21 tokens, 20 of them in the 500ms window -> 40 tok/s.
        obs.record_request_completion(28, 0, 40, 500, 21, Some(20));

        let ttft = obs.ttft_ms_snapshot();
        assert_eq!(ttft.count, 2);
        assert!((ttft.sum - 240.0).abs() < 1e-6);
        // le=50 bucket (index 3) should include only the 40ms observation.
        assert_eq!(ttft.buckets[3].0, 50.0);
        assert_eq!(ttft.buckets[3].1, 1);
        // le=250 bucket (index 5) should include both observations.
        assert_eq!(ttft.buckets[5].0, 250.0);
        assert_eq!(ttft.buckets[5].1, 2);

        let decode = obs.decode_tok_s_snapshot();
        assert_eq!(decode.count, 2);
        assert!((decode.sum - 140.0).abs() < 1e-6);
        // le=50 bucket (index 4) includes only the 40 tok/s observation.
        assert_eq!(decode.buckets[4].0, 50.0);
        assert_eq!(decode.buckets[4].1, 1);
        // le=100 bucket (index 6) includes both observations.
        assert_eq!(decode.buckets[6].0, 100.0);
        assert_eq!(decode.buckets[6].1, 2);
    }

    #[test]
    fn record_request_completion_skips_zero_token_requests() {
        let obs = BatchObservability::new();
        // Zero completion tokens: neither histogram should record anything.
        obs.record_request_completion(8, 0, 500, 0, 0, Some(0));
        assert_eq!(obs.ttft_ms_snapshot().count, 0);
        assert_eq!(obs.decode_tok_s_snapshot().count, 0);

        // One token with a 0ms decode phase: TTFT records, decode rate skips.
        obs.record_request_completion(9, 0, 120, 0, 1, Some(0));
        assert_eq!(obs.ttft_ms_snapshot().count, 1);
        assert_eq!(obs.decode_tok_s_snapshot().count, 0);

        // One token with a nonzero tail (the EOS step after the prefill
        // token): the window holds no tokens, so no 0 tok/s observation.
        obs.record_request_completion(9, 0, 120, 15, 1, Some(0));
        assert_eq!(obs.ttft_ms_snapshot().count, 2);
        assert_eq!(obs.decode_tok_s_snapshot().count, 0);
    }

    /// A prefill-seeded request of N tokens is rated over its N-1 window
    /// tokens (issue #2938), the rule `decode_tok_per_sec` encodes, not over
    /// all N as the histogram did before.
    #[test]
    fn decode_rate_counts_only_window_tokens_for_a_prefill_seeded_request() {
        let obs = BatchObservability::new();
        // 128 tokens, 127 decoded inside a 1270ms window -> exactly 100 tok/s.
        obs.record_request_completion(16, 0, 50, 1270, 128, Some(127));
        let decode = obs.decode_tok_s_snapshot();
        assert_eq!(decode.count, 1);
        assert!(
            (decode.sum - 100.0).abs() < 1e-9,
            "expected 100 tok/s, got {}",
            decode.sum
        );
        assert!(
            (decode.sum - mlxcel_core::generate::decode_tok_per_sec(127, 1270.0)).abs() < 1e-12
        );
    }

    /// A producer with no isolated decode window (Florence-2,
    /// Nemotron-Parse: whole wall time, encoder included) is skipped by the
    /// decode histogram, while TTFT and the llama-server counters still see
    /// the request.
    #[test]
    fn decode_rate_skips_a_request_without_a_decode_window() {
        let obs = BatchObservability::new();
        obs.record_request_completion(600, 0, 0, 900, 30, None);
        assert_eq!(obs.decode_tok_s_snapshot().count, 0);
        assert_eq!(obs.ttft_ms_snapshot().count, 1);
        assert_eq!(obs.llama_predicted_tokens.load(Ordering::Relaxed), 30);
        assert_eq!(
            obs.llama_predicted_us_total.load(Ordering::Relaxed),
            900_000
        );
    }

    #[test]
    fn histogram_counts_plus_inf_observations() {
        let obs = BatchObservability::new();
        // 40000ms exceeds the largest finite TTFT bound (30000ms).
        obs.record_request_completion(18, 0, 40_000, 1000, 10, Some(9));
        let ttft = obs.ttft_ms_snapshot();
        assert_eq!(ttft.count, 1);
        // No finite bucket captured the observation; the +Inf bucket (== count)
        // still accounts for it.
        assert_eq!(ttft.buckets.last().unwrap().1, 0);
    }

    #[test]
    fn snapshot_is_serializable() {
        let obs = BatchObservability::new();
        obs.record_prefill_start(100);
        obs.record_decode_step(2);
        obs.record_decode_storage_fallback();
        let snap = obs.snapshot();
        let json = serde_json::to_string(&snap).unwrap();
        assert!(json.contains("\"sequences_started\":1"));
        assert!(json.contains("\"total_decode_tokens\":2"));
        assert!(json.contains("\"decode_storage_fallbacks\":1"));
    }

    // -- Prompt-cache reject-reason breakdown (issue #774) --

    #[test]
    fn reject_reasons_start_zeroed_with_no_last_reject() {
        let obs = BatchObservability::new();
        let snap = obs.snapshot();
        assert_eq!(snap.prompt_cache_reject_oversized, 0);
        assert_eq!(snap.prompt_cache_reject_disabled, 0);
        assert_eq!(snap.prompt_cache_reject_prefix_too_short, 0);
        assert_eq!(snap.prompt_cache_reject_mode_mismatch, 0);
        assert_eq!(snap.prompt_cache_reject_kv_mode_mismatch, 0);
        assert_eq!(snap.prompt_cache_reject_empty_set, 0);
        assert_eq!(snap.prompt_cache_reject_layout_constraints, 0);
        assert_eq!(snap.prompt_cache_reject_block_boundary_floor, 0);
        assert_eq!(snap.prompt_cache_reject_snapshot_diverged, 0);
        assert!(snap.prompt_cache_last_reject.is_none());
    }

    #[test]
    fn record_prompt_cache_reject_increments_only_its_own_reason() {
        let obs = BatchObservability::new();
        obs.record_prompt_cache_reject(PromptCacheRejectReason::ModeMismatch, None, 12);
        obs.record_prompt_cache_reject(PromptCacheRejectReason::ModeMismatch, Some(7), 34);
        obs.record_prompt_cache_reject(PromptCacheRejectReason::BlockBoundaryFloor, Some(9), 56);

        let snap = obs.snapshot();
        assert_eq!(snap.prompt_cache_reject_mode_mismatch, 2);
        assert_eq!(snap.prompt_cache_reject_block_boundary_floor, 1);
        // Every other reason stays at zero: the counters are independent.
        assert_eq!(snap.prompt_cache_reject_oversized, 0);
        assert_eq!(snap.prompt_cache_reject_disabled, 0);
        assert_eq!(snap.prompt_cache_reject_prefix_too_short, 0);
        assert_eq!(snap.prompt_cache_reject_kv_mode_mismatch, 0);
        assert_eq!(snap.prompt_cache_reject_empty_set, 0);
        assert_eq!(snap.prompt_cache_reject_layout_constraints, 0);
        assert_eq!(snap.prompt_cache_reject_snapshot_diverged, 0);
    }

    #[test]
    fn snapshot_divergence_reject_carries_both_lengths() {
        // Issue #1147: the divergence reject is only useful if it says how
        // far the stored entry and the request agreed AND how long the stored
        // entry was. A bare counter would leave an operator back where the
        // epic started, detokenizing by hand.
        let obs = BatchObservability::new();
        obs.record_prompt_cache_reject_detailed(
            PromptCacheRejectReason::SnapshotDiverged,
            None,
            90,
            Some(139),
        );

        let snap = obs.snapshot();
        assert_eq!(snap.prompt_cache_reject_snapshot_diverged, 1);
        let last = snap
            .prompt_cache_last_reject
            .expect("a reject has been recorded");
        assert_eq!(last.reason, "snapshot_diverged");
        assert_eq!(last.context_len, 90, "common prefix length");
        assert_eq!(last.entry_len, Some(139), "stored entry length");
    }

    #[test]
    fn rejects_without_a_stored_entry_leave_entry_len_unset() {
        let obs = BatchObservability::new();
        obs.record_prompt_cache_reject(PromptCacheRejectReason::LayoutConstraints, Some(4), 64);
        let last = obs
            .snapshot()
            .prompt_cache_last_reject
            .expect("a reject has been recorded");
        assert_eq!(last.entry_len, None);
    }

    #[test]
    fn record_prompt_cache_reject_updates_last_reject_snapshot() {
        let obs = BatchObservability::new();
        obs.record_prompt_cache_reject(PromptCacheRejectReason::EmptySet, Some(1), 10);
        obs.record_prompt_cache_reject(PromptCacheRejectReason::Oversized, Some(2), 20);

        // `last_reject` always reflects the most recent event, regardless of
        // which reason it was.
        let last = obs
            .snapshot()
            .prompt_cache_last_reject
            .expect("a reject has been recorded");
        assert_eq!(last.reason, "oversized");
        assert_eq!(last.seq_id, Some(2));
        assert_eq!(last.context_len, 20);
    }

    #[test]
    fn snapshot_serializes_reject_reason_fields() {
        let obs = BatchObservability::new();
        obs.record_prompt_cache_reject(PromptCacheRejectReason::LayoutConstraints, Some(5), 99);
        let json = serde_json::to_string(&obs.snapshot()).unwrap();
        assert!(json.contains("\"prompt_cache_reject_layout_constraints\":1"));
        assert!(json.contains("\"reason\":\"layout_constraints\""));
        assert!(json.contains("\"seq_id\":5"));
        assert!(json.contains("\"context_len\":99"));
    }
}

/// Process-wide speculative-decoding counters (issue #1440).
///
/// b10621's three `spec_decode_*` Prometheus counters accumulate in its
/// server metrics object. mlxcel's speculative work happens deep inside the
/// burst and slice drivers, which have no path to the per-server
/// [`BatchObservability`]; a process hosts exactly one serving worker, so
/// process statics carry the same information without threading a handle
/// through every driver. Fed by the DFlash burst driver and the MTP
/// tick-slice rounds; the opt-in B>1 batched burst drivers
/// (`MLXCEL_ENABLE_MTP_BATCH`) are noted on the manifest entry.
pub mod spec_counters {
    use std::sync::atomic::{AtomicU64, Ordering};

    static DRAFT_TOKENS: AtomicU64 = AtomicU64::new(0);
    static ACCEPTED_TOKENS: AtomicU64 = AtomicU64::new(0);
    static VERIFY_STEPS: AtomicU64 = AtomicU64::new(0);

    /// Record `proposed` draft tokens offered, `accepted` of them kept, over
    /// `rounds` verification steps.
    pub fn record(proposed: usize, accepted: usize, rounds: usize) {
        DRAFT_TOKENS.fetch_add(proposed as u64, Ordering::Relaxed);
        ACCEPTED_TOKENS.fetch_add(accepted as u64, Ordering::Relaxed);
        VERIFY_STEPS.fetch_add(rounds as u64, Ordering::Relaxed);
    }

    /// `(draft_tokens, accepted_tokens, verify_steps)` totals.
    pub fn snapshot() -> (u64, u64, u64) {
        (
            DRAFT_TOKENS.load(Ordering::Relaxed),
            ACCEPTED_TOKENS.load(Ordering::Relaxed),
            VERIFY_STEPS.load(Ordering::Relaxed),
        )
    }
}
