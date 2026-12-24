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

//! Prompt-cache observability endpoints.
//!
//! - `GET /v1/cache/stats` — returns a snapshot of the current cache state
//!   (entries, byte footprint, hit/miss counters, APC config).
//! - `POST /v1/cache/reset` — clears every live entry. The store stays alive,
//!   only its contents are dropped, so subsequent inserts work normally.
//!
//! Both endpoints work whether or not the cache is actually enabled — when
//! the store is `None` they return a stable "disabled" payload so monitoring
//! clients can poll without conditional logic.

use axum::{Json, extract::State};
use serde::{Deserialize, Serialize};

use crate::server::AppState;
use crate::server::batch::ObservabilitySnapshot;

/// Paged KV block-pool view for the cache-stats body (epic #116 #122 c).
///
/// Sourced from the batch observability snapshot so the HTTP body mirrors the
/// Prometheus `mlxcel_cache_pool_paged_*` gauges. Defaults to all-zero (the
/// "no paged pool" state), which lets route-level tests build a response
/// without standing up a worker / scheduler.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PagedBlockStats {
    pub block_size: usize,
    pub blocks_allocated: u64,
    pub blocks_live: u64,
    pub blocks_free: u64,
    pub bytes_reserved: u64,
    pub bytes_in_use: u64,
    pub appended_slabs: u64,
    pub appended_slab_bytes: u64,
    pub block_budget: u64,
    pub sliding_retired_blocks: u64,
    pub sliding_retired_bytes: u64,
}

impl PagedBlockStats {
    /// Project the paged block-pool gauges out of a batch observability
    /// snapshot.
    pub(crate) fn from_observability(snap: &ObservabilitySnapshot) -> Self {
        Self {
            block_size: snap.cache_pool_paged_block_size,
            blocks_allocated: snap.cache_pool_paged_blocks_allocated,
            blocks_live: snap.cache_pool_paged_blocks_live,
            blocks_free: snap.cache_pool_paged_blocks_free,
            bytes_reserved: snap.cache_pool_paged_bytes_reserved,
            bytes_in_use: snap.cache_pool_paged_bytes_in_use,
            appended_slabs: snap.cache_pool_paged_appended_slabs,
            appended_slab_bytes: snap.cache_pool_paged_appended_slab_bytes,
            block_budget: snap.cache_pool_paged_block_budget,
            sliding_retired_blocks: snap.sliding_retired_blocks,
            sliding_retired_bytes: snap.sliding_retired_bytes,
        }
    }
}

/// Prompt-cache reject/decline breakdown for the cache-stats body
/// (issue #774).
///
/// Sourced from the batch observability snapshot rather than the store's own
/// counters (like [`PagedBlockStats`]), because it covers BOTH the
/// donate-back (insert) path and the adopt path -- the store's own
/// `rejections_oversized` only ever sees the former.
#[derive(Debug, Clone, Default)]
pub(crate) struct RejectReasonStats {
    pub oversized: u64,
    pub disabled: u64,
    pub prefix_too_short: u64,
    pub mode_mismatch: u64,
    pub kv_mode_mismatch: u64,
    pub empty_set: u64,
    pub layout_constraints: u64,
    pub block_boundary_floor: u64,
    pub snapshot_diverged: u64,
    pub model_owned_state: u64,
    pub kv_mode_not_snapshotable: u64,
    pub sliding_window_evicted: u64,
    pub state_offset_mismatch: u64,
    pub last_reason: Option<String>,
    pub last_seq_id: Option<u64>,
    pub last_context_len: Option<u64>,
    pub last_entry_len: Option<u64>,
    pub last_at_unix_ms: Option<u64>,
}

impl RejectReasonStats {
    /// Project the per-reason reject counters and last-reject snapshot out
    /// of a batch observability snapshot.
    pub(crate) fn from_observability(snap: &ObservabilitySnapshot) -> Self {
        let last = snap.prompt_cache_last_reject.as_ref();
        Self {
            oversized: snap.prompt_cache_reject_oversized,
            disabled: snap.prompt_cache_reject_disabled,
            prefix_too_short: snap.prompt_cache_reject_prefix_too_short,
            mode_mismatch: snap.prompt_cache_reject_mode_mismatch,
            kv_mode_mismatch: snap.prompt_cache_reject_kv_mode_mismatch,
            empty_set: snap.prompt_cache_reject_empty_set,
            layout_constraints: snap.prompt_cache_reject_layout_constraints,
            block_boundary_floor: snap.prompt_cache_reject_block_boundary_floor,
            snapshot_diverged: snap.prompt_cache_reject_snapshot_diverged,
            model_owned_state: snap.prompt_cache_reject_model_owned_state,
            kv_mode_not_snapshotable: snap.prompt_cache_reject_kv_mode_not_snapshotable,
            sliding_window_evicted: snap.prompt_cache_reject_sliding_window_evicted,
            state_offset_mismatch: snap.prompt_cache_reject_state_offset_mismatch,
            last_reason: last.map(|r| r.reason.to_string()),
            last_seq_id: last.and_then(|r| r.seq_id),
            last_context_len: last.map(|r| r.context_len),
            last_entry_len: last.and_then(|r| r.entry_len),
            last_at_unix_ms: last.map(|r| r.at_unix_ms),
        }
    }
}

/// Snapshot of cache state returned by `GET /v1/cache/stats`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheStatsResponse {
    /// Whether the prompt-prefix cache is enabled at all.
    pub enabled: bool,
    /// Whether APC (block-granularity hash chains) is active.
    pub apc_enabled: bool,
    /// APC block size in tokens. Always reported even when APC is off so the
    /// configured value is visible.
    pub block_size: usize,
    /// APC hash algorithm string (`"sha256"` or `"blake3"`).
    pub hash: String,
    /// Effective server KV cache mode after model allowlist/fallback resolution.
    pub kv_cache_mode_effective: String,
    /// Live entries in the store.
    pub entries: usize,
    /// Total bytes consumed by live entries.
    pub bytes: usize,
    /// Configured byte capacity ceiling.
    pub capacity_bytes: usize,
    /// Configured maximum-entries ceiling.
    pub max_entries: usize,
    /// Lifetime hits.
    pub hits: u64,
    /// Lifetime lookups (hits + misses).
    pub lookups: u64,
    /// Hit rate as a fraction in `[0, 1]`. Returned as `0.0` when no lookups
    /// have happened yet, so clients never need to handle division-by-zero.
    pub hit_rate: f64,
    /// Lifetime successful inserts.
    pub inserts: u64,
    /// Lifetime LRU evictions.
    pub evictions_lru: u64,
    /// Lifetime TTL evictions.
    pub evictions_ttl: u64,
    /// Lifetime rejections of oversized inserts.
    pub rejections_oversized: u64,
    /// Total APC block hashes stored across every entry. Always `0` when
    /// APC is disabled or when no entries carry a chain.
    pub total_blocks_stored: usize,
    /// Number of distinct APC block hashes across all entries — a measure
    /// of dedup potential. `total_blocks_stored - unique_block_hashes`
    /// approximates the count of cross-entry block reuse opportunities.
    /// Always `0` when APC is disabled.
    pub unique_block_hashes: usize,
    /// Number of entries that carry a populated APC block-hash chain.
    /// Always `0` when APC is disabled.
    pub apc_active_entries: usize,
    /// Live exact-prefix recurrent/model-owned snapshot entries.
    pub snapshot_entries: usize,
    /// Bytes consumed by live snapshot entries.
    pub snapshot_bytes: usize,
    /// Average bytes per live snapshot entry. This is `0` when there are no
    /// live snapshots; otherwise it is `snapshot_bytes / snapshot_entries`.
    pub snapshot_bytes_per_entry: usize,
    /// Configured snapshot byte capacity.
    pub snapshot_capacity_bytes: usize,
    /// Configured maximum snapshot entries.
    pub snapshot_max_entries: usize,
    /// Lifetime snapshot hits.
    pub snapshot_hits: u64,
    /// Lifetime snapshot lookups.
    pub snapshot_lookups: u64,
    /// Snapshot hit rate as a fraction in `[0, 1]`.
    pub snapshot_hit_rate: f64,
    /// Lifetime successful snapshot inserts.
    pub snapshot_inserts: u64,
    /// Background prompt-cache warm-ups that ran to completion (issue #1144).
    ///
    /// The attribution counter for the warm-up arm: it can only move when a
    /// warm-up actually restored an ancestor snapshot, prefilled the re-rendered
    /// reply, and stored the extended snapshot.
    pub snapshot_warmups_run: u64,
    /// Queued warm-ups dropped or declined before storing anything (#1144):
    /// queue overflow, no ancestor to extend, already warm, or any failure.
    pub snapshot_warmups_skipped: u64,
    /// Lifetime snapshot LRU evictions.
    pub snapshot_evictions_lru: u64,
    /// Lifetime snapshot TTL evictions.
    pub snapshot_evictions_ttl: u64,
    /// Lifetime snapshots dropped because a longer snapshot from the same
    /// session superseded them. A multi-turn conversation advances this once
    /// per turn while `snapshot_entries` stays flat; that pairing is what
    /// distinguishes healthy chain collapse from budget thrash.
    pub snapshot_supersedes: u64,
    /// Lifetime snapshot LRU evictions from the same session chain as the
    /// insert being admitted. This is the cache-stats signal for capacity too
    /// small to retain a live multi-turn chain.
    pub snapshot_self_evictions: u64,
    /// Lifetime snapshot insert rejections due to size.
    pub snapshot_rejections_oversized: u64,
    /// Live turn-boundary state checkpoints (issue #3047): the recurrent state
    /// of a hybrid model at earlier history boundaries, rebuilt over the
    /// conversation's newest snapshot when a request edits an earlier turn.
    pub state_checkpoint_entries: usize,
    /// Bytes consumed by live state checkpoints.
    pub state_checkpoint_bytes: usize,
    /// Configured state checkpoint byte capacity; `0` when they are off.
    pub state_checkpoint_capacity_bytes: usize,
    /// Lifetime state checkpoint inserts.
    pub state_checkpoint_inserts: u64,
    /// Lifetime snapshot hits served by rebuilding a state checkpoint. Also
    /// counted in `snapshot_hits`.
    pub state_checkpoint_hits: u64,
    /// Lifetime state checkpoints evicted by their LRU or TTL, or dropped
    /// because their conversation holds no snapshot that can rebuild them.
    pub state_checkpoint_evictions: u64,

    // ── Paged KV block pool (epic #116 #122 c) ───────────────────────────────
    // Sourced from the batch observability gauges (not the prompt-cache store),
    // so these are meaningful even when the prompt cache is disabled. They
    // mirror the `mlxcel_cache_pool_paged_*` Prometheus gauges.
    /// Paged decode block size in tokens. `0` when paged decode is inactive
    /// for this worker (dense backend), so a `0` cleanly marks "no paged pool".
    pub paged_block_size: usize,
    /// Paged KV blocks tracked by the allocator (rows minted into the pool).
    pub paged_blocks_allocated: u64,
    /// Paged KV blocks currently held by live sequences.
    pub paged_blocks_live: u64,
    /// Paged KV blocks freed and retained on the pool's free list for reuse.
    pub paged_blocks_free: u64,
    /// Reserved bytes across active paged sequences.
    pub paged_bytes_reserved: u64,
    /// Visible bytes currently in use across active paged sequences.
    pub paged_bytes_in_use: u64,
    /// Slabs appended past the one per layer the startup plan sized (issue
    /// #4314). Fused decode declines a layer that has one.
    pub paged_appended_slabs: u64,
    /// Bytes of those slabs, already part of `paged_bytes_reserved`.
    pub paged_appended_slab_bytes: u64,
    /// Configured paged KV block-budget cap (`--kv-cache-budget`). `0` means
    /// unbounded; otherwise the admission gate holds `paged_blocks_live` at or
    /// below this, so `paged_block_budget - paged_blocks_live` is the
    /// acquirable headroom before eviction / preemption kicks in.
    pub paged_block_budget: u64,
    /// Sliding-window paged blocks that left their window and stay pinned for
    /// prompt-cache reuse, on live sequences and stored entries (issue
    /// #3256). They count against the prompt-cache byte budget.
    pub sliding_retired_blocks: u64,
    /// Real bytes of `sliding_retired_blocks`.
    pub sliding_retired_bytes: u64,

    // ── Prompt-cache reject-reason breakdown (issue #774) ────────────────────
    // Sourced from the batch observability gauges (not the prompt-cache
    // store), so -- like the paged block-pool fields above -- these are
    // populated even when the prompt cache is disabled. They cover BOTH the
    // donate-back (insert) path and the adopt path; `rejections_oversized`
    // above only ever sees the former.
    /// Single-entry-too-large declines (donate-back only).
    pub reject_oversized: u64,
    /// Store-disabled declines (donate-back only).
    pub reject_disabled: u64,
    /// Below-`min_prefix_tokens` declines, from either path.
    pub reject_prefix_too_short: u64,
    /// Cross-backend or whole-entry-policy declines (adopt path only).
    pub reject_mode_mismatch: u64,
    /// Per-layer KV cache mode mismatch declines (dense adopt path only).
    pub reject_kv_mode_mismatch: u64,
    /// Nothing-to-cache declines, from either path.
    pub reject_empty_set: u64,
    /// Pool-level operation failures (paged clone/trim, dense truncate,
    /// snapshot restore, or the final adopt call).
    pub reject_layout_constraints: u64,
    /// Paged pool block-size floor pushed the adoptable/donatable length
    /// below `min_prefix_tokens` (adopt path only).
    pub reject_block_boundary_floor: u64,
    /// Structural snapshot-divergence declines (issue #1147, adopt path
    /// only): a snapshot candidate existed in the request's own session
    /// bucket but its stored token vector is not a prefix of the request, so
    /// the exact-prefix snapshot path could not adopt it. This is what
    /// separates the multi-turn miss of epic #1148 from an empty store: with
    /// `snapshot_lookups` advancing and `snapshot_hits` at zero, a non-zero
    /// count here means the entry was there and structurally unusable, while
    /// a zero count means there was nothing to reuse. `last_reject_context_len`
    /// and `last_reject_entry_len` carry the geometry of the most recent one.
    pub reject_snapshot_diverged: u64,
    /// Donate-path declines for a model-owned family (issue #1346, donate path
    /// only): the model keeps its per-sequence K/V inside its own
    /// `ModelOwnedSequenceState`, so the paged sequence the scheduler
    /// allocated for it is shadow block-table accounting with no K/V behind
    /// it and cannot be donated as a reusable KV entry. Gemma 3 and Llama 4
    /// under `--decode-storage-backend paged` sit here permanently: expect
    /// this counter to advance once per completed request while `inserts` and
    /// `hits` stay at zero. Families that opt into recurrent-state snapshots
    /// (`supports_snapshot_reuse()`) are checked first and keep donating, so
    /// they never appear here.
    ///
    /// Two consequences for anyone reading this endpoint alongside `/metrics`.
    /// `lookups` deliberately stays at zero for these families, because the
    /// adopt gate returns before the store lookup rather than performing one
    /// that could only miss, and the Prometheus
    /// `mlxcel_prompt_cache_misses_total` counter stays at zero with it: the
    /// caller records a dense miss only when a dense lookup ran (#3294), so
    /// both surfaces agree that no dense lookup happened. And because the
    /// decline fires on every healthy completion for these families, the
    /// `last_reject_*` fields stay pinned to `model_owned_state` and will mask
    /// an earlier, more interesting decline such as `oversized`; the per-reason
    /// counters above stay separable, so use those rather than `last_reject_*`
    /// when diagnosing a model-owned family.
    pub reject_model_owned_state: u64,
    /// Count of snapshot donations declined because a layer of the model
    /// stores a KV mode a model-state snapshot cannot carry: `Turbo4Delegated`
    /// or `Turbo3Asym` on a full-attention layer (issue #3250).
    ///
    /// A non-zero value means prefix reuse is off for this model under its
    /// `kv_cache_mode_effective`: no snapshot is ever stored, so
    /// `snapshot_inserts` stays at zero and every request prefills cold. The
    /// server also logs one warning at startup that names the mode. Serving
    /// with `--cache-type-k fp16 --cache-type-v fp16`, or with a mode a
    /// snapshot carries (`int8`, `fp16+turbo4`, `turbo4`), turns reuse back on.
    pub reject_kv_mode_not_snapshotable: u64,
    /// Paged sliding-window matches declined because no block boundary at or
    /// past the minimum prefix still held every sliding block its window
    /// needs (issue #3256, adopt path only).
    pub reject_sliding_window_evicted: u64,
    /// Speculative burst donations declined because the state's offset did
    /// not describe a prefix of the prompt plus its committed tail (issue
    /// #3794, donate path only).
    pub reject_state_offset_mismatch: u64,
    /// Reason label of the most recent reject/decline event, if any has
    /// happened yet.
    pub last_reject_reason: Option<String>,
    /// Sequence id of the most recent reject, when one was available at the
    /// decline site (see [`crate::server::prompt_cache::PromptCacheLastReject`]).
    pub last_reject_seq_id: Option<u64>,
    /// Matched-prefix length (adopt) or donated token count (donate) at the
    /// time of the most recent reject. For `snapshot_diverged` this is the
    /// longest common prefix between the stored entry and the request.
    pub last_reject_context_len: Option<u64>,
    /// Token length of the stored entry involved in the most recent reject,
    /// when the decline site had one specific entry in view. Populated for
    /// `snapshot_diverged` (the stored snapshot's length) and `null` for the
    /// other reasons.
    pub last_reject_entry_len: Option<u64>,
    /// Unix epoch milliseconds of the most recent reject.
    pub last_reject_at_unix_ms: Option<u64>,
}

/// Response for `POST /v1/cache/reset`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheResetResponse {
    /// Whether the call cleared anything. `true` even when the store was
    /// already empty so monitoring clients always see a successful response.
    pub cleared: bool,
    /// Bytes freed by the reset.
    pub freed_bytes: usize,
    /// Entry count that was dropped.
    pub freed_entries: usize,
}

/// `GET /v1/cache/stats` — return a snapshot of cache statistics.
///
/// The body is a [`CacheStatsResponse`]. A server with the external prefix
/// tier configured (issue #3699) adds one `external_prefix` object; without
/// the tier the body is exactly the struct.
pub async fn cache_stats(State(state): State<AppState>) -> Json<serde_json::Value> {
    let obs_snapshot = state.batch_observability.snapshot();
    let paged = PagedBlockStats::from_observability(&obs_snapshot);
    let reject = RejectReasonStats::from_observability(&obs_snapshot);
    let warmups = WarmupStats::from_observability(&obs_snapshot);
    let response = build_stats_response(
        state.prompt_cache.as_deref(),
        &state.config.prompt_cache,
        paged,
        reject,
        warmups,
        cache_stats_effective_kv_mode(&state.config),
    );
    let mut body = serde_json::to_value(response).unwrap_or_default();
    if let (Some(external), Some(object)) = (
        state.batch_metrics.external_prefix.to_json(),
        body.as_object_mut(),
    ) {
        object.insert("external_prefix".to_string(), external);
    }
    Json(body)
}

pub(crate) fn cache_stats_effective_kv_mode(config: &crate::server::ServerConfig) -> String {
    if config.batch_kv_quant.is_enabled() {
        config.batch_kv_quant.base_mode().to_string()
    } else {
        config.kv_cache_mode.to_string()
    }
}

/// `POST /v1/cache/reset` — drop every live cache entry.
///
/// Idempotent: calling on an empty or disabled cache returns a successful
/// response with `freed_bytes = 0, freed_entries = 0`.
pub async fn cache_reset(State(state): State<AppState>) -> Json<CacheResetResponse> {
    Json(build_reset_response(state.prompt_cache.as_deref()))
}

/// Pure helper: build a [`CacheStatsResponse`] from a prompt-cache store and
/// its configuration. Extracted so route-level integration tests can drive
/// the handler logic without constructing a full [`AppState`] (which would
/// require loading a real model).
/// Warm-up counters lifted out of the batch observability snapshot
/// (issue #1144), mirroring [`PagedBlockStats`] and [`RejectReasonStats`] so
/// `build_stats_response` keeps taking plain values rather than the whole
/// observability handle.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WarmupStats {
    pub(crate) run: u64,
    pub(crate) skipped: u64,
}

impl WarmupStats {
    pub(crate) fn from_observability(snap: &ObservabilitySnapshot) -> Self {
        Self {
            run: snap.prompt_cache_warmups_run,
            skipped: snap.prompt_cache_warmups_skipped,
        }
    }
}

pub(crate) fn build_stats_response(
    store: Option<&crate::server::prompt_cache::PromptCacheStore>,
    cfg: &crate::server::prompt_cache::PromptCacheConfig,
    paged: PagedBlockStats,
    reject: RejectReasonStats,
    warmups: WarmupStats,
    kv_cache_mode_effective: String,
) -> CacheStatsResponse {
    let apc = &cfg.apc;
    match store {
        Some(s) => {
            let stats = s.stats();
            let apc_stats = s.apc_stats();
            let hit_rate = if stats.lookups > 0 {
                stats.hits as f64 / stats.lookups as f64
            } else {
                0.0
            };
            let snapshot_hit_rate = if stats.snapshot_lookups > 0 {
                stats.snapshot_hits as f64 / stats.snapshot_lookups as f64
            } else {
                0.0
            };
            let snapshot_bytes_per_entry = stats
                .snapshot_bytes
                .checked_div(stats.snapshot_entries)
                .unwrap_or(0);
            CacheStatsResponse {
                enabled: cfg.is_enabled(),
                apc_enabled: cfg.apc_enabled(),
                block_size: apc.block_size,
                hash: apc.hash.to_string(),
                kv_cache_mode_effective: kv_cache_mode_effective.clone(),
                entries: stats.entries,
                bytes: stats.bytes,
                capacity_bytes: cfg.capacity_bytes,
                max_entries: cfg.max_entries,
                hits: stats.hits,
                lookups: stats.lookups,
                hit_rate,
                inserts: stats.inserts,
                evictions_lru: stats.evictions_lru,
                evictions_ttl: stats.evictions_ttl,
                rejections_oversized: stats.rejections_oversized,
                total_blocks_stored: apc_stats.total_blocks_stored,
                unique_block_hashes: apc_stats.unique_block_hashes,
                apc_active_entries: apc_stats.apc_active_entries,
                snapshot_entries: stats.snapshot_entries,
                snapshot_bytes: stats.snapshot_bytes,
                snapshot_bytes_per_entry,
                snapshot_capacity_bytes: cfg.snapshot_capacity_bytes,
                snapshot_max_entries: cfg.snapshot_max_entries,
                snapshot_hits: stats.snapshot_hits,
                snapshot_lookups: stats.snapshot_lookups,
                snapshot_hit_rate,
                snapshot_inserts: stats.snapshot_inserts,
                snapshot_warmups_run: warmups.run,
                snapshot_warmups_skipped: warmups.skipped,
                snapshot_evictions_lru: stats.snapshot_evictions_lru,
                snapshot_evictions_ttl: stats.snapshot_evictions_ttl,
                snapshot_supersedes: stats.snapshot_supersedes,
                snapshot_self_evictions: stats.snapshot_self_evictions,
                snapshot_rejections_oversized: stats.snapshot_rejections_oversized,
                state_checkpoint_entries: stats.state_checkpoint_entries,
                state_checkpoint_bytes: stats.state_checkpoint_bytes,
                state_checkpoint_capacity_bytes: cfg.state_checkpoint_capacity_bytes,
                state_checkpoint_inserts: stats.state_checkpoint_inserts,
                state_checkpoint_hits: stats.state_checkpoint_hits,
                state_checkpoint_evictions: stats.state_checkpoint_evictions,
                // Paged block-pool gauges are store-independent.
                paged_block_size: paged.block_size,
                paged_blocks_allocated: paged.blocks_allocated,
                paged_blocks_live: paged.blocks_live,
                paged_blocks_free: paged.blocks_free,
                paged_bytes_reserved: paged.bytes_reserved,
                paged_bytes_in_use: paged.bytes_in_use,
                paged_appended_slabs: paged.appended_slabs,
                paged_appended_slab_bytes: paged.appended_slab_bytes,
                paged_block_budget: paged.block_budget,
                sliding_retired_blocks: paged.sliding_retired_blocks,
                sliding_retired_bytes: paged.sliding_retired_bytes,
                // Reject-reason breakdown is store-independent (issue #774).
                reject_oversized: reject.oversized,
                reject_disabled: reject.disabled,
                reject_prefix_too_short: reject.prefix_too_short,
                reject_mode_mismatch: reject.mode_mismatch,
                reject_kv_mode_mismatch: reject.kv_mode_mismatch,
                reject_empty_set: reject.empty_set,
                reject_layout_constraints: reject.layout_constraints,
                reject_block_boundary_floor: reject.block_boundary_floor,
                reject_snapshot_diverged: reject.snapshot_diverged,
                reject_model_owned_state: reject.model_owned_state,
                reject_kv_mode_not_snapshotable: reject.kv_mode_not_snapshotable,
                reject_sliding_window_evicted: reject.sliding_window_evicted,
                reject_state_offset_mismatch: reject.state_offset_mismatch,
                last_reject_reason: reject.last_reason,
                last_reject_seq_id: reject.last_seq_id,
                last_reject_context_len: reject.last_context_len,
                last_reject_entry_len: reject.last_entry_len,
                last_reject_at_unix_ms: reject.last_at_unix_ms,
            }
        }
        None => CacheStatsResponse {
            enabled: false,
            apc_enabled: false,
            block_size: apc.block_size,
            hash: apc.hash.to_string(),
            kv_cache_mode_effective,
            entries: 0,
            bytes: 0,
            capacity_bytes: cfg.capacity_bytes,
            max_entries: cfg.max_entries,
            hits: 0,
            lookups: 0,
            hit_rate: 0.0,
            inserts: 0,
            evictions_lru: 0,
            evictions_ttl: 0,
            rejections_oversized: 0,
            total_blocks_stored: 0,
            unique_block_hashes: 0,
            apc_active_entries: 0,
            snapshot_entries: 0,
            snapshot_bytes: 0,
            snapshot_bytes_per_entry: 0,
            snapshot_capacity_bytes: cfg.snapshot_capacity_bytes,
            snapshot_max_entries: cfg.snapshot_max_entries,
            snapshot_hits: 0,
            snapshot_warmups_run: warmups.run,
            snapshot_warmups_skipped: warmups.skipped,
            snapshot_lookups: 0,
            snapshot_hit_rate: 0.0,
            snapshot_inserts: 0,
            snapshot_evictions_lru: 0,
            snapshot_evictions_ttl: 0,
            snapshot_supersedes: 0,
            snapshot_self_evictions: 0,
            snapshot_rejections_oversized: 0,
            state_checkpoint_entries: 0,
            state_checkpoint_bytes: 0,
            state_checkpoint_capacity_bytes: 0,
            state_checkpoint_inserts: 0,
            state_checkpoint_hits: 0,
            state_checkpoint_evictions: 0,
            // Paged decode can run with the prompt cache disabled, so these
            // still reflect the live pool even on the `None` branch.
            paged_block_size: paged.block_size,
            paged_blocks_allocated: paged.blocks_allocated,
            paged_blocks_live: paged.blocks_live,
            paged_blocks_free: paged.blocks_free,
            paged_bytes_reserved: paged.bytes_reserved,
            paged_bytes_in_use: paged.bytes_in_use,
            paged_appended_slabs: paged.appended_slabs,
            paged_appended_slab_bytes: paged.appended_slab_bytes,
            paged_block_budget: paged.block_budget,
            sliding_retired_blocks: paged.sliding_retired_blocks,
            sliding_retired_bytes: paged.sliding_retired_bytes,
            // Reject events can still occur while the prompt cache is
            // disabled (e.g. `InsertError::Disabled` on an in-flight donate
            // racing a runtime disable), so these mirror the `Some` branch.
            reject_oversized: reject.oversized,
            reject_disabled: reject.disabled,
            reject_prefix_too_short: reject.prefix_too_short,
            reject_mode_mismatch: reject.mode_mismatch,
            reject_kv_mode_mismatch: reject.kv_mode_mismatch,
            reject_empty_set: reject.empty_set,
            reject_layout_constraints: reject.layout_constraints,
            reject_block_boundary_floor: reject.block_boundary_floor,
            reject_snapshot_diverged: reject.snapshot_diverged,
            reject_model_owned_state: reject.model_owned_state,
            reject_kv_mode_not_snapshotable: reject.kv_mode_not_snapshotable,
            reject_sliding_window_evicted: reject.sliding_window_evicted,
            reject_state_offset_mismatch: reject.state_offset_mismatch,
            last_reject_reason: reject.last_reason,
            last_reject_seq_id: reject.last_seq_id,
            last_reject_context_len: reject.last_context_len,
            last_reject_entry_len: reject.last_entry_len,
            last_reject_at_unix_ms: reject.last_at_unix_ms,
        },
    }
}

/// Pure helper: build a [`CacheResetResponse`] by clearing the store.
pub(crate) fn build_reset_response(
    store: Option<&crate::server::prompt_cache::PromptCacheStore>,
) -> CacheResetResponse {
    match store {
        Some(s) => {
            let snapshot = s.stats();
            s.clear();
            CacheResetResponse {
                cleared: true,
                freed_bytes: snapshot.bytes,
                freed_entries: snapshot.entries,
            }
        }
        None => CacheResetResponse {
            cleared: true,
            freed_bytes: 0,
            freed_entries: 0,
        },
    }
}

#[cfg(test)]
#[path = "cache_tests.rs"]
mod tests;
