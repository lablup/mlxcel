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

//! Shared LRU store for detached KV caches.
//!
//! This module provides [`PromptCacheStore`], the cross-request
//! prompt-prefix cache. The store is thread-safe via a single
//! `Arc<RwLock<Inner>>`: concurrent lookups take a read lock and match
//! prefixes, while inserts/evictions take an exclusive write lock.
//!
//! The two-tier longest-prefix matcher lives in
//! [`super::lookup`]; this module wires the matcher into the store's
//! locking + metrics discipline. See that module and
//! [`super::trie`] for the lookup algorithm and data structure choice.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use mlxcel_core::cache::{DetachedPagedCacheSet, PagedBlockId};
use mlxcel_core::generate::ModelStateSnapshot;

use super::apc_lookup::{ApcStoreStats, apc_consistent_prefix_len, apc_whole_entry_prefix_len};
use super::block_hash::{ApcBlockHash, BlockHashChain};
use super::entry::{
    CacheEntry, DetachedKvSet, DetachedKvSetHolder, ModelSnapshotEntry, SnapshotOrigin,
};
use super::key::{PromptCacheKey, PromptCacheKeyDigest};
use super::metrics::{NoopPromptCacheMetrics, PromptCacheMetrics, PromptCacheRejectReason};
use super::policy::{PromptCacheConfig, PromptCacheStats};
use super::trie::RadixTrie;
pub(super) use super::types::SessionlessBucketKey;
use super::types::{BucketKey, InsertError};

const MAX_SNAPSHOT_SELF_EVICTION_WARN_KEYS: usize = 4096;

/// Internal entry bookkeeping.
pub(super) struct EntrySlot {
    pub(super) entry: Arc<CacheEntry>,
    /// Current resident byte count of this entry inside `Inner::total_bytes`.
    /// Starts at `entry.size_bytes` and decreases when individual retired
    /// sliding blocks are evicted under budget pressure (issue #3256).
    resident_bytes: usize,
    /// Bucket identity for prefix-matching fallback paths. The digest is
    /// recoverable via the HashMap key, so we only keep the bucket key here.
    pub(super) bucket: BucketKey,
    /// Session-agnostic bucket, used to locate the radix trie on evict /
    /// replace paths without re-deriving from strings.
    sessionless: SessionlessBucketKey,
}

pub(super) struct SnapshotSlot {
    pub(super) entry: Arc<ModelSnapshotEntry>,
    pub(super) bucket: BucketKey,
    sessionless: SessionlessBucketKey,
}

/// Geometry of a structural snapshot miss (issue #1147).
///
/// Emitted when the request's own session bucket held a snapshot candidate
/// whose stored token vector is not a prefix of the request. The two lengths
/// are what makes the miss diagnosable without token-level detokenization:
/// `common_prefix_len` is how far the stored vector and the request agreed,
/// `stored_len` is how long the stored vector actually is, and the difference
/// between them is the divergent tail that the exact-prefix path cannot use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotDivergence {
    /// Longest common token prefix between the stored entry and the request.
    pub common_prefix_len: usize,
    /// Token count of the stored entry.
    pub stored_len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SnapshotSelfEvictionKey {
    sessionless: SessionlessBucketKey,
    session_key: Option<String>,
}

struct SnapshotInsertProbe {
    entry_bytes: usize,
    tokens_len: usize,
    origin: SnapshotOrigin,
    key: SnapshotSelfEvictionKey,
}

struct SnapshotEviction {
    entry_bytes: usize,
    tokens_len: usize,
    sessionless: SessionlessBucketKey,
    session_key: Option<String>,
    origin: SnapshotOrigin,
}

/// Result of a snapshot lookup, with the miss reason preserved.
///
/// [`PromptCacheStore::lookup_snapshot_prefix`] collapses this to
/// `Option<..>`; callers that report metrics should use
/// [`PromptCacheStore::lookup_snapshot_outcome`] so a structural divergence
/// is distinguishable from a genuinely cold store.
#[derive(Debug, Clone)]
pub enum SnapshotLookupOutcome {
    /// A stored snapshot is an exact prefix of the request and was adopted.
    Hit {
        entry: Arc<ModelSnapshotEntry>,
        /// Token count the restored snapshot covers.
        matched_len: usize,
    },
    /// No whole snapshot reaches as far as a turn-boundary state checkpoint
    /// that is a prefix of the request (issue #3047). The caller restores the
    /// checkpoint's recurrent state over `donor`, a longer whole snapshot of
    /// the same conversation whose rows over the checkpoint's tokens were
    /// computed by the same sequences, cut back to `matched_len`.
    CheckpointHit {
        checkpoint: Arc<ModelSnapshotEntry>,
        donor: Arc<ModelSnapshotEntry>,
        /// Token count the rebuilt state covers: the checkpoint's length.
        matched_len: usize,
    },
    /// A same-session candidate existed but diverged from the request.
    Diverged(SnapshotDivergence),
    /// No candidate in this request's session bucket at all: an empty store,
    /// a different model/template/session bucket, or a disabled cache.
    NoCandidate,
}

struct Inner {
    config: PromptCacheConfig,
    // Primary map: digest -> entry.
    entries: HashMap<PromptCacheKeyDigest, EntrySlot>,
    // Per-(model, lora, template) radix trie. Each trie stores digests
    // indexed by their stored-entry token prefix; lookups walk the trie
    // to find the longest token-prefix match in `O(L)` where `L` is the
    // matched depth. Cross-session reuse is handled at candidate-scoring
    // time inside `lookup_longest_prefix`.
    tries: HashMap<SessionlessBucketKey, RadixTrie>,
    // Exact-prefix recurrent/model-owned snapshots. These are deliberately
    // separate from `entries`/`tries`: SSM state cannot be truncated or shared
    // by radix blocks, so lookup scans whole stored prefixes only.
    snapshots: HashMap<PromptCacheKeyDigest, SnapshotSlot>,
    total_bytes: usize,
    snapshot_bytes: usize,
    inserts: u64,
    rejections_oversized: u64,
    lookups: u64,
    hits: u64,
    evictions_lru: u64,
    evictions_ttl: u64,
    snapshot_inserts: u64,
    snapshot_rejections_oversized: u64,
    snapshot_lookups: u64,
    snapshot_hits: u64,
    snapshot_evictions_lru: u64,
    snapshot_evictions_ttl: u64,
    /// Snapshots removed by the session-chain supersede rule in
    /// [`PromptCacheStore::insert_snapshot`]. Deliberately separate from
    /// `snapshot_evictions_lru`: a supersede is a deterministic, in-session
    /// replacement, not capacity pressure, so folding the two together would
    /// make eviction counters unreadable for capacity tuning (issue #1146).
    snapshot_supersedes: u64,
    /// LRU evictions that hit the same session chain as the snapshot insert
    /// currently being admitted. This is the runtime signature of
    /// snapshot-capacity thrash: the store accepted the entry but could not keep
    /// the live chain resident.
    snapshot_self_evictions: u64,
    /// Session chains already warned for self-eviction. Kept separate from the
    /// counter so operators get one actionable WARN per affected session while
    /// statistics still count every event.
    warned_snapshot_self_evictions: HashSet<SnapshotSelfEvictionKey>,
    /// Per session, the snapshot its latest turn restored from. With
    /// [`PromptCacheConfig::keep_previous_turn`] on, the session-chain
    /// supersede rule skips this entry, so an edit of the last turn still finds
    /// the point where that turn started (#3035). Unused when the switch is off.
    restore_sources: HashMap<SnapshotSelfEvictionKey, PromptCacheKeyDigest>,
    /// Turn-boundary state checkpoints (issue #3047): recurrent state only,
    /// rebuilt over a longer whole snapshot at lookup. Separate from
    /// `snapshots` with their own byte budget and LRU, so a conversation's
    /// whole snapshots never compete with its checkpoints for room.
    state_checkpoints: HashMap<PromptCacheKeyDigest, SnapshotSlot>,
    state_checkpoint_bytes: usize,
    state_checkpoint_inserts: u64,
    state_checkpoint_hits: u64,
    state_checkpoint_evictions: u64,
    /// Paged detached sets that an eviction or rejection path removed from
    /// the store but could not release: returning a paged set's pool block
    /// pins requires a `CachePool` handle, which the store does not hold.
    /// The scheduler drains this (`drain_pending_paged_releases`) and routes
    /// each set through `CachePool::release_detached_paged`. Held as the
    /// Send/Sync [`DetachedKvSetHolder`] so `Inner` stays `Send + Sync`.
    pending_paged_releases: Vec<DetachedKvSetHolder>,
    /// Individual retired sliding blocks evicted from stored paged entries
    /// under byte-budget pressure (issue #3256). Drained by the scheduler via
    /// `drain_pending_paged_block_releases` into
    /// `CachePool::release_detached_block_ids`.
    pending_paged_block_releases: Vec<PagedBlockId>,
    /// Every checkpoint the orphan sweep asked for a donor, so tests can see
    /// that a sweep stays inside the conversation it was run for.
    #[cfg(test)]
    orphan_probes: Vec<PromptCacheKeyDigest>,
}

impl Inner {
    fn new(config: PromptCacheConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
            tries: HashMap::new(),
            snapshots: HashMap::new(),
            total_bytes: 0,
            snapshot_bytes: 0,
            inserts: 0,
            rejections_oversized: 0,
            lookups: 0,
            hits: 0,
            evictions_lru: 0,
            evictions_ttl: 0,
            snapshot_inserts: 0,
            snapshot_rejections_oversized: 0,
            snapshot_lookups: 0,
            snapshot_hits: 0,
            snapshot_evictions_lru: 0,
            snapshot_evictions_ttl: 0,
            snapshot_supersedes: 0,
            snapshot_self_evictions: 0,
            warned_snapshot_self_evictions: HashSet::new(),
            restore_sources: HashMap::new(),
            state_checkpoints: HashMap::new(),
            state_checkpoint_bytes: 0,
            state_checkpoint_inserts: 0,
            state_checkpoint_hits: 0,
            state_checkpoint_evictions: 0,
            pending_paged_releases: Vec::new(),
            pending_paged_block_releases: Vec::new(),
            #[cfg(test)]
            orphan_probes: Vec::new(),
        }
    }

    /// Extract `entry`'s detached set and, when it is a **paged** set holding
    /// pool block pins, stash it on [`Inner::pending_paged_releases`] for the
    /// scheduler to return to the pool. The store cannot release pins itself
    /// (no `CachePool` handle), and a paged set's `Drop` only warns. A dense
    /// set frees its MLX buffers when it drops here, so it is not queued.
    /// Idempotent for already-drained (adopted) shells — `take_detached`
    /// yields `None` and nothing is queued.
    fn stash_paged_pins_for_release(&mut self, entry: &CacheEntry) {
        if let Some(set) = entry.take_detached()
            && matches!(set, DetachedKvSet::Paged(_))
        {
            self.pending_paged_releases
                .push(DetachedKvSetHolder::new(set));
        }
    }

    fn stats(&self) -> PromptCacheStats {
        PromptCacheStats {
            entries: self.entries.len() + self.snapshots.len() + self.state_checkpoints.len(),
            bytes: self.total_bytes + self.snapshot_bytes + self.state_checkpoint_bytes,
            inserts: self.inserts,
            rejections_oversized: self.rejections_oversized,
            lookups: self.lookups,
            hits: self.hits,
            evictions_lru: self.evictions_lru,
            evictions_ttl: self.evictions_ttl,
            snapshot_entries: self.snapshots.len(),
            snapshot_bytes: self.snapshot_bytes,
            snapshot_inserts: self.snapshot_inserts,
            snapshot_rejections_oversized: self.snapshot_rejections_oversized,
            snapshot_lookups: self.snapshot_lookups,
            snapshot_hits: self.snapshot_hits,
            snapshot_evictions_lru: self.snapshot_evictions_lru,
            snapshot_evictions_ttl: self.snapshot_evictions_ttl,
            snapshot_supersedes: self.snapshot_supersedes,
            snapshot_self_evictions: self.snapshot_self_evictions,
            state_checkpoint_entries: self.state_checkpoints.len(),
            state_checkpoint_bytes: self.state_checkpoint_bytes,
            state_checkpoint_inserts: self.state_checkpoint_inserts,
            state_checkpoint_hits: self.state_checkpoint_hits,
            state_checkpoint_evictions: self.state_checkpoint_evictions,
        }
    }

    fn remove_entry(
        &mut self,
        digest: &PromptCacheKeyDigest,
    ) -> Option<(BucketKey, Arc<CacheEntry>)> {
        let slot = self.entries.remove(digest)?;
        self.total_bytes = self.total_bytes.saturating_sub(slot.resident_bytes);

        // Return any un-adopted paged block pins this entry holds to the
        // release queue before it drops (its `Drop` only warns). Covers every
        // eviction path that funnels through here: LRU, TTL, drained-shell
        // sweep, and idempotent-replacement removal.
        self.stash_paged_pins_for_release(&slot.entry);

        let trie_empty = if let Some(trie) = self.tries.get_mut(&slot.sessionless) {
            trie.remove(&slot.entry.tokens, *digest);
            trie.len() == 0
        } else {
            false
        };
        if trie_empty {
            self.tries.remove(&slot.sessionless);
        }
        Some((slot.bucket, slot.entry))
    }

    /// Remove a snapshot, then drop the state checkpoints of its conversation
    /// that it was the last possible donor for (issue #3058), so an orphan
    /// does not hold its bytes until the next checkpoint insert.
    fn remove_snapshot(
        &mut self,
        digest: &PromptCacheKeyDigest,
    ) -> Option<(BucketKey, Arc<ModelSnapshotEntry>)> {
        let sessionless = self.snapshots.get(digest)?.sessionless.clone();
        let (bucket, entry) = self.remove_snapshot_unswept(digest)?;
        self.drop_orphan_state_checkpoints(&sessionless, bucket.session_key.as_deref());
        Some((bucket, entry))
    }

    /// [`Self::remove_snapshot`] without the orphan sweep, for a caller that
    /// is about to store a replacement in the same conversation and sweeps
    /// once that replacement is in: sweeping in between would drop every
    /// checkpoint whose only donor is being replaced by a longer one.
    fn remove_snapshot_unswept(
        &mut self,
        digest: &PromptCacheKeyDigest,
    ) -> Option<(BucketKey, Arc<ModelSnapshotEntry>)> {
        let slot = self.snapshots.remove(digest)?;
        self.snapshot_bytes = self.snapshot_bytes.saturating_sub(slot.entry.size_bytes);
        if !self.restore_sources.is_empty() {
            let session = SnapshotSelfEvictionKey {
                sessionless: slot.sessionless.clone(),
                session_key: slot.bucket.session_key.clone(),
            };
            if self.restore_sources.get(&session) == Some(digest) {
                self.restore_sources.remove(&session);
            }
        }
        Some((slot.bucket, slot.entry))
    }

    /// Sweep every entry that has been idle for longer than `config.ttl`.
    /// Returns `(bytes_freed, evicted_count)`.
    fn sweep_ttl(&mut self, now: Instant) -> (usize, usize) {
        if self.config.ttl.is_zero() || self.entries.is_empty() {
            return (0, 0);
        }
        let ttl = self.config.ttl;
        let stale: Vec<PromptCacheKeyDigest> = self
            .entries
            .iter()
            .filter(|(_, slot)| now.duration_since(slot.entry.last_used()) >= ttl)
            .map(|(d, _)| *d)
            .collect();
        let mut bytes = 0;
        for digest in &stale {
            if let Some((_, entry)) = self.remove_entry(digest) {
                bytes += entry.size_bytes;
            }
        }
        let count = stale.len();
        self.evictions_ttl = self.evictions_ttl.saturating_add(count as u64);
        (bytes, count)
    }

    fn sweep_snapshot_ttl(&mut self, now: Instant) -> (usize, usize) {
        if self.config.snapshot_ttl.is_zero() || self.snapshots.is_empty() {
            return (0, 0);
        }
        let ttl = self.config.snapshot_ttl;
        let stale: Vec<PromptCacheKeyDigest> = self
            .snapshots
            .iter()
            .filter(|(_, slot)| now.duration_since(slot.entry.last_used()) >= ttl)
            .map(|(d, _)| *d)
            .collect();
        let mut bytes = 0;
        for digest in &stale {
            if let Some((_, entry)) = self.remove_snapshot(digest) {
                bytes += entry.size_bytes;
            }
        }
        let count = stale.len();
        self.snapshot_evictions_ttl = self.snapshot_evictions_ttl.saturating_add(count as u64);
        (bytes, count)
    }

    /// Remove entries whose detached cache was already consumed by an adopt
    /// path. The store keeps lookup results as `Arc<CacheEntry>`, so the
    /// scheduler drains the detached payload after the store lock is released.
    /// Sweeping these drained shells on the next store touch keeps byte-budget
    /// accounting and trie candidates aligned with reusable cache state.
    fn sweep_drained(&mut self) -> (usize, usize) {
        if self.entries.is_empty() {
            return (0, 0);
        }
        let drained: Vec<PromptCacheKeyDigest> = self
            .entries
            .iter()
            .filter(|(_, slot)| !slot.entry.has_detached())
            .map(|(digest, _)| *digest)
            .collect();
        let mut bytes = 0;
        for digest in &drained {
            if let Some((_, entry)) = self.remove_entry(digest) {
                bytes += entry.size_bytes;
            }
        }
        (bytes, drained.len())
    }

    /// Evict the single oldest entry. Returns the number of bytes freed, or
    /// `0` if the store is empty.
    fn evict_oldest(&mut self) -> usize {
        // The digest bytes make the key a TOTAL order: `entries` iterates in
        // `HashMap` order, which `RandomState` randomizes per instance, and
        // without this tie-break component two entries sharing `last_used`
        // would resolve to whichever one hash order placed first.
        let oldest = self
            .entries
            .iter()
            .min_by_key(|(digest, slot)| (slot.entry.last_used(), *digest.as_bytes()))
            .map(|(d, _)| *d);
        match oldest {
            Some(digest) => {
                let before = self.total_bytes;
                let removed = self.remove_entry(&digest).is_some();
                let freed = before.saturating_sub(self.total_bytes);
                if removed {
                    self.evictions_lru = self.evictions_lru.saturating_add(1);
                }
                freed
            }
            None => 0,
        }
    }

    /// Evict retired sliding blocks from the stored paged entries, oldest
    /// (LRU) entry first and each entry's oldest block first, until the store
    /// holds at most `budget` bytes or nothing eligible is left; returns the
    /// bytes freed (issue #3256).
    ///
    /// When `unanchored_only` is `true`, only retired blocks outside every
    /// anchor window are eligible so anchor hit points stay intact under
    /// budget pressure.
    ///
    /// The entries are ordered once per call and each entry sheds its blocks
    /// in one batch. Evicting a block does not touch `last_used`, so this
    /// frees the same blocks, in the same order, as one call per block did;
    /// that version cost a 4096-token Gemma 4 donation 65 to 230 ms (each
    /// block filtered the set's whole retained list) while the GPU waited.
    fn evict_retired_blocks(&mut self, unanchored_only: bool, budget: usize) -> usize {
        let mut order: Vec<(Instant, [u8; 32], PromptCacheKeyDigest)> = self
            .entries
            .iter()
            .map(|(digest, slot)| (slot.entry.last_used(), *digest.as_bytes(), *digest))
            .collect();
        order.sort_by_key(|(last_used, bytes, _)| (*last_used, *bytes));

        let mut total_freed = 0;
        for (_, _, digest) in order {
            if self.total_bytes <= budget {
                break;
            }
            let Some(slot) = self.entries.get_mut(&digest) else {
                continue;
            };
            let want = self.total_bytes - budget;
            // Every evicted block's pins go to the release queue, accounted
            // or not.
            let mut freed_nothing = false;
            for (block_id, freed) in slot.entry.evict_retired_blocks(unanchored_only, want) {
                let actual_freed = freed.min(slot.resident_bytes);
                slot.resident_bytes = slot.resident_bytes.saturating_sub(actual_freed);
                self.total_bytes = self.total_bytes.saturating_sub(actual_freed);
                self.pending_paged_block_releases.push(block_id);
                total_freed += actual_freed;
                freed_nothing |= actual_freed == 0;
            }
            if freed_nothing {
                // A block that frees nothing ends the pass, as it ended the
                // one-block call: the caller moves to its next tier.
                break;
            }
        }
        total_freed
    }

    fn evict_oldest_snapshot(&mut self) -> Option<SnapshotEviction> {
        // The digest bytes make the key a TOTAL order: `snapshots` iterates
        // in `HashMap` order, which `RandomState` randomizes per instance,
        // and without this tie-break component two entries sharing
        // `last_used` would resolve to whichever one hash order placed first.
        //
        // System-prompt roots (#2885 Part B) are passed over while they hold
        // at most half of the snapshot budget and anything else is left to
        // evict: a root is shared by every chat that opens with that system
        // block, so it is worth more than any one conversation's entry. Past
        // half the budget they compete under plain LRU, which bounds how much
        // of the store a churn of distinct system prompts can pin.
        let root_bytes: usize = self
            .snapshots
            .values()
            .filter(|slot| slot.entry.origin == SnapshotOrigin::SystemRoot)
            .map(|slot| slot.entry.size_bytes)
            .sum();
        let protect_roots = root_bytes.saturating_mul(2) <= self.config.snapshot_capacity_bytes
            && self
                .snapshots
                .values()
                .any(|slot| slot.entry.origin != SnapshotOrigin::SystemRoot);
        let oldest = self
            .snapshots
            .iter()
            .filter(|(_, slot)| !protect_roots || slot.entry.origin != SnapshotOrigin::SystemRoot)
            .min_by_key(|(digest, slot)| (slot.entry.last_used(), *digest.as_bytes()))
            .map(|(d, _)| *d);
        match oldest {
            Some(digest) => match self.remove_snapshot(&digest) {
                Some((bucket, entry)) => {
                    self.snapshot_evictions_lru = self.snapshot_evictions_lru.saturating_add(1);
                    Some(SnapshotEviction {
                        entry_bytes: entry.size_bytes,
                        tokens_len: entry.tokens.len(),
                        sessionless: SessionlessBucketKey {
                            model_id: bucket.model_id.clone(),
                            lora_id: bucket.lora_id.clone(),
                            template_sig: bucket.template_sig.clone(),
                            mm_digest: bucket.mm_digest,
                            rope_regime: bucket.rope_regime,
                            cache_salt_seed: bucket.cache_salt_seed,
                        },
                        session_key: bucket.session_key,
                        origin: entry.origin,
                    })
                }
                None => None,
            },
            None => None,
        }
    }

    fn record_snapshot_self_eviction_if_needed(
        &mut self,
        probe: Option<&SnapshotInsertProbe>,
        evicted: &SnapshotEviction,
    ) {
        let Some(probe) = probe else {
            return;
        };
        if evicted.sessionless != probe.key.sessionless
            || evicted.session_key != probe.key.session_key
        {
            return;
        }

        self.snapshot_self_evictions = self.snapshot_self_evictions.saturating_add(1);
        // Keep warning bookkeeping bounded even if untrusted clients generate
        // many distinct session keys while the store is underprovisioned. The
        // public counter above remains exact; only duplicate suppression is
        // capped.
        if self.warned_snapshot_self_evictions.contains(&probe.key)
            || self.warned_snapshot_self_evictions.len() >= MAX_SNAPSHOT_SELF_EVICTION_WARN_KEYS
        {
            return;
        }
        self.warned_snapshot_self_evictions
            .insert(probe.key.clone());
        tracing::warn!(
            inserted_snapshot_bytes = probe.entry_bytes,
            evicted_snapshot_bytes = evicted.entry_bytes,
            inserted_tokens = probe.tokens_len,
            evicted_tokens = evicted.tokens_len,
            snapshot_capacity_bytes = self.config.snapshot_capacity_bytes,
            snapshot_max_entries = self.config.snapshot_max_entries,
            inserted_snapshot_origin = ?probe.origin,
            evicted_snapshot_origin = ?evicted.origin,
            model_id = %probe.key.sessionless.model_id,
            template_sig = %probe.key.sessionless.template_sig,
            session_key = probe.key.session_key.as_deref().unwrap_or("<none>"),
            "prompt-cache snapshot capacity self-evicted a live session chain; raise MLXCEL_PROMPT_CACHE_SNAPSHOT_CAPACITY_BYTES or use a model-aware default"
        );
    }

    /// Enforce both caps: max_entries, then capacity_bytes. Returns the
    /// number of bytes freed.
    fn enforce_caps(&mut self, metrics: &dyn PromptCacheMetrics) -> usize {
        let mut freed = 0;
        while self.entries.len() > self.config.max_entries {
            let n = self.evict_oldest();
            if n == 0 {
                break;
            }
            metrics.record_evict_lru(n);
            freed += n;
        }
        while self.total_bytes > self.config.capacity_bytes {
            // Tier 1: shed unanchored retired sliding blocks first (oldest
            // entry first) so every entry's anchors stay intact.
            let retired_freed = self.evict_retired_blocks(true, self.config.capacity_bytes);
            if retired_freed > 0 {
                freed += retired_freed;
                continue;
            }
            // Tier 2: when multiple entries are resident, evict stale whole
            // entries (LRU) before stripping anchored retired blocks from the
            // remaining active entry.
            if self.entries.len() > 1 {
                let n = self.evict_oldest();
                if n > 0 {
                    metrics.record_evict_lru(n);
                    freed += n;
                    continue;
                }
            }
            // Tier 3: only a single entry remains and still exceeds budget —
            // shed anchored retired blocks (tail-window blocks stay protected)
            // before falling back to evicting the last entry.
            let anchored_freed = self.evict_retired_blocks(false, self.config.capacity_bytes);
            if anchored_freed > 0 {
                freed += anchored_freed;
                continue;
            }
            let n = self.evict_oldest();
            if n == 0 {
                break;
            }
            metrics.record_evict_lru(n);
            freed += n;
        }
        freed
    }

    fn enforce_snapshot_caps(
        &mut self,
        metrics: &dyn PromptCacheMetrics,
        probe: Option<&SnapshotInsertProbe>,
    ) -> usize {
        let mut freed = 0;
        while self.snapshots.len() > self.config.snapshot_max_entries {
            let Some(evicted) = self.evict_oldest_snapshot() else {
                break;
            };
            metrics.record_snapshot_evict_lru(evicted.entry_bytes);
            freed += evicted.entry_bytes;
            self.record_snapshot_self_eviction_if_needed(probe, &evicted);
        }
        while self.snapshot_bytes > self.config.snapshot_capacity_bytes {
            let Some(evicted) = self.evict_oldest_snapshot() else {
                break;
            };
            metrics.record_snapshot_evict_lru(evicted.entry_bytes);
            freed += evicted.entry_bytes;
            self.record_snapshot_self_eviction_if_needed(probe, &evicted);
        }
        freed
    }
}

/// Shared LRU store for detached KV caches.
///
/// Construct once via [`PromptCacheStore::new`] / [`PromptCacheStore::with_config`]
/// and share via `Arc<PromptCacheStore>`. All methods take `&self`; internal
/// mutation goes through an `RwLock`.
pub struct PromptCacheStore {
    inner: RwLock<Inner>,
    metrics: Arc<dyn PromptCacheMetrics>,
}

impl PromptCacheStore {
    /// Build a store with the default configuration.
    pub fn new() -> Self {
        Self::with_config(PromptCacheConfig::default())
    }

    /// Build a store with a caller-supplied configuration.
    pub fn with_config(config: PromptCacheConfig) -> Self {
        Self {
            inner: RwLock::new(Inner::new(config)),
            metrics: Arc::new(NoopPromptCacheMetrics),
        }
    }

    /// Build a store with a caller-supplied configuration and metrics
    /// implementor. uses this entry point to hand in the
    /// Prometheus / `BatchMetrics` bridge.
    pub fn with_metrics(config: PromptCacheConfig, metrics: Arc<dyn PromptCacheMetrics>) -> Self {
        Self {
            inner: RwLock::new(Inner::new(config)),
            metrics,
        }
    }

    /// Convenience: wrap in an `Arc` for sharing across threads and
    /// subsystems.
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// The external prefix tier this store was configured with (issue
    /// #3699), `None` when the cache is purely local.
    pub fn external_prefix_config(
        &self,
    ) -> Option<crate::distributed::external_prefix::config::ExternalPrefixConfig> {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.config.external_prefix.clone())
    }

    /// Whether the store will accept inserts. When `false`, `insert` short
    /// circuits to [`InsertError::Disabled`] and lookups immediately return
    /// `None`.
    pub fn is_enabled(&self) -> bool {
        self.inner
            .read()
            .map(|g| g.config.is_enabled())
            .unwrap_or(false)
    }

    /// Number of entries currently stored: KV entries, whole snapshots, and
    /// turn-boundary state checkpoints.
    pub fn len(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.entries.len() + g.snapshots.len() + g.state_checkpoints.len())
            .unwrap_or(0)
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Current cumulative byte footprint of all entries, state checkpoints
    /// included (issue #3058).
    pub fn bytes(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.total_bytes + g.snapshot_bytes + g.state_checkpoint_bytes)
            .unwrap_or(0)
    }

    /// Capacity in bytes as configured. Does not change at runtime.
    pub fn capacity_bytes(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.config.capacity_bytes)
            .unwrap_or(0)
    }

    /// Snapshot byte budget as configured.
    pub fn snapshot_capacity_bytes(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.config.snapshot_capacity_bytes)
            .unwrap_or(0)
    }

    /// How many bytes inserting a snapshot of `entry_bytes` would add to the
    /// store's resident total: the part LRU eviction cannot pay for because
    /// the store has room to grow into. A store at its budget replaces
    /// entries and does not grow.
    pub fn snapshot_growth_bytes(&self, entry_bytes: usize) -> usize {
        self.inner.read().map_or(0, |g| {
            entry_bytes.min(
                g.config
                    .snapshot_capacity_bytes
                    .saturating_sub(g.snapshot_bytes),
            )
        })
    }

    /// Maximum entry count as configured.
    pub fn max_entries(&self) -> usize {
        self.inner.read().map(|g| g.config.max_entries).unwrap_or(0)
    }

    /// Minimum prefix length (in tokens) an entry must reach to be insertable.
    ///
    /// Mirrors the [`PromptCacheConfig::min_prefix_tokens`] gate that
    /// [`PromptCacheStore::insert`] enforces. Callers that must avoid taking
    /// non-droppable resources (e.g. paged block pins) before an insert that
    /// would be rejected can pre-screen against this value.
    pub fn min_prefix_tokens(&self) -> usize {
        self.inner
            .read()
            .map(|g| g.config.min_prefix_tokens)
            .unwrap_or(0)
    }

    /// Fold `f` over every stored paged KV set (issue #3256: the scheduler
    /// sums the retired sliding blocks they pin for `/v1/cache/stats`).
    pub fn fold_paged_sets<T>(
        &self,
        init: T,
        mut f: impl FnMut(T, &DetachedPagedCacheSet) -> T,
    ) -> T {
        let Ok(guard) = self.inner.read() else {
            return init;
        };
        let mut acc = Some(init);
        for slot in guard.entries.values() {
            slot.entry.with_detached(|set| {
                if let DetachedKvSet::Paged(paged) = set {
                    acc = acc.take().map(|a| f(a, paged));
                }
            });
        }
        acc.expect("the accumulator is put back after every entry")
    }

    /// Whether any paged detached sets are waiting to have their pool block
    /// pins released. Cheap read-lock check the scheduler uses to skip the
    /// write-locked drain on the common (empty) path.
    pub fn has_pending_paged_releases(&self) -> bool {
        self.inner
            .read()
            .map(|g| {
                !g.pending_paged_releases.is_empty() || !g.pending_paged_block_releases.is_empty()
            })
            .unwrap_or(false)
    }

    /// Drain individual retired sliding blocks evicted from stored paged
    /// entries under byte-budget pressure (issue #3256). The scheduler returns
    /// each id's two pins via `CachePool::release_detached_block_ids`.
    pub fn drain_pending_paged_block_releases(&self) -> Vec<PagedBlockId> {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        std::mem::take(&mut guard.pending_paged_block_releases)
    }

    /// Drain the paged detached sets that eviction / rejection paths removed
    /// from the store but could not release (the store holds no `CachePool`
    /// handle). The caller — the scheduler, which owns the pool — must return
    /// each set's pins via `CachePool::release_detached_paged`. Dense sets are
    /// freed on drop and never queued, so every element is a paged set.
    ///
    /// The returned `DetachedPagedCacheSet` is not `Send`; call this on the
    /// thread that owns the `CachePool` (the model worker) and release the
    /// pins before yielding it.
    pub fn drain_pending_paged_releases(&self) -> Vec<DetachedPagedCacheSet> {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut out = Vec::with_capacity(guard.pending_paged_releases.len());
        for mut holder in guard.pending_paged_releases.drain(..) {
            if let Some(DetachedKvSet::Paged(paged)) = holder.take() {
                out.push(paged);
            }
        }
        out
    }

    /// Snapshot of the store's internal counters. Safe to call concurrently
    /// with inserts/lookups; values are captured under the read lock.
    pub fn stats(&self) -> PromptCacheStats {
        self.inner.read().map(|g| g.stats()).unwrap_or_default()
    }

    /// Snapshot of APC-specific aggregate statistics across all live
    /// entries.
    ///
    /// Walks every entry under the read lock and reports:
    ///
    /// - `total_blocks_stored` — sum of per-entry APC chain lengths.
    /// - `unique_block_hashes` — number of distinct block hashes across
    ///   all entries (deduplication potential metric).
    /// - `apc_active_entries` — number of entries that actually carry an
    ///   APC chain. When APC is disabled at the store level, this is
    ///   always `0` because `insert` does not populate the chain.
    ///
    /// The walk is `O(N * B)` in entry count `N` and average chain length
    /// `B`, so the call is meant for periodic monitoring rather than the
    /// per-request hot path.
    pub fn apc_stats(&self) -> ApcStoreStats {
        let guard = match self.inner.read() {
            Ok(g) => g,
            Err(_) => return ApcStoreStats::default(),
        };
        if !guard.config.apc_enabled() {
            return ApcStoreStats::default();
        }
        let mut total_blocks_stored = 0usize;
        let mut apc_active_entries = 0usize;
        // Collecting into a HashSet preserves the dedup-potential metric:
        // identical block hashes from different entries collapse to a
        // single set member.
        let mut unique: std::collections::HashSet<ApcBlockHash> = std::collections::HashSet::new();
        for slot in guard.entries.values() {
            if let Some(hashes) = slot.entry.apc_block_hashes() {
                apc_active_entries += 1;
                total_blocks_stored += hashes.len();
                unique.extend(hashes.iter().copied());
            }
        }
        ApcStoreStats {
            total_blocks_stored,
            unique_block_hashes: unique.len(),
            apc_active_entries,
        }
    }

    /// Insert an entry. Evicts older entries as needed to satisfy the
    /// entry-count and byte-budget caps. Returns [`InsertError`] if the
    /// store is disabled or if the single entry is too large to ever fit.
    ///
    /// When Automatic Prefix Caching (APC) is enabled on this
    /// store, the entry's APC block-hash chain is computed during insert
    /// from the entry's tokens, the configured block size, the configured
    /// hash algo, and the request's `MultimodalDigest` (carried by `key`).
    /// The chain is attached to the entry before it lands in the store so
    /// subsequent lookups can verify block-level prefix consistency. When
    /// APC is disabled, no extra work is performed and the entry's
    /// `apc_block_hashes` field stays `None`.
    pub fn insert(&self, key: &PromptCacheKey<'_>, entry: CacheEntry) -> Result<(), InsertError> {
        let digest = key.digest();
        let entry_bytes = entry.size_bytes;
        let bucket = BucketKey::from_key(key);
        let sessionless = SessionlessBucketKey::from_key(key);

        let mut guard = self.inner.write().expect("prompt cache inner lock");

        // Every decline path drops the by-value `entry`. For a paged entry that
        // would leak its pool block pins (its `Drop` only warns), so stash them
        // for the scheduler to release before returning the error.
        if !guard.config.is_enabled() {
            guard.stash_paged_pins_for_release(&entry);
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject(PromptCacheRejectReason::Disabled, entry_bytes);
            return Err(InsertError::Disabled);
        }
        if key.effective_prefix_len() < guard.config.min_prefix_tokens {
            guard.stash_paged_pins_for_release(&entry);
            let got = key.effective_prefix_len();
            let min_required = guard.config.min_prefix_tokens;
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject(PromptCacheRejectReason::PrefixTooShort, entry_bytes);
            return Err(InsertError::PrefixTooShort { got, min_required });
        }
        let mut entry = entry;
        let mut entry_bytes = entry_bytes;
        // Unanchored retired blocks first, then anchored ones: the order the
        // one-block-at-a-time loop took, one batch per kind.
        'shed: for unanchored_only in [true, false] {
            if entry_bytes <= guard.config.capacity_bytes {
                break;
            }
            let want = entry_bytes - guard.config.capacity_bytes;
            for (block_id, freed) in entry.evict_retired_blocks(unanchored_only, want) {
                guard.pending_paged_block_releases.push(block_id);
                entry_bytes = entry_bytes.saturating_sub(freed);
                entry.size_bytes = entry_bytes;
                if freed == 0 {
                    break 'shed;
                }
            }
        }
        if entry_bytes > guard.config.capacity_bytes {
            guard.rejections_oversized = guard.rejections_oversized.saturating_add(1);
            guard.stash_paged_pins_for_release(&entry);
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject_oversized(entry_bytes);
            metrics.record_reject(PromptCacheRejectReason::Oversized, entry_bytes);
            return Err(InsertError::OversizedEntry {
                entry_bytes,
                capacity_bytes: self
                    .inner
                    .read()
                    .map(|g| g.config.capacity_bytes)
                    .unwrap_or(0),
            });
        }

        // Replace an existing entry under the same digest (idempotent insert
        // semantics for repeated prefill of the same prompt).
        if let Some((_, _)) = guard.remove_entry(&digest) {
            // Treat replacement as an LRU eviction for accounting purposes.
            guard.evictions_lru = guard.evictions_lru.saturating_add(1);
        }

        // APC integration: when APC is on, fold the block-hash
        // chain into the entry. The chain is computed against the entry's
        // own token prefix and the request's mm_digest (carried by `key`),
        // so two entries with identical tokens but different multimodal
        // payloads — should they ever land in the same bucket — diverge on
        // every block hash and lookup-time block verification will reject
        // the cross-payload candidate.
        // The chain is seeded with the key's `cache_salt` seed (ZERO when
        // unsalted, issue #4106), so the stored hashes match only a lookup
        // under the same salt.
        let entry = if guard.config.apc_enabled() {
            let chain = BlockHashChain::compute_seeded(
                &entry.tokens,
                guard.config.apc.block_size,
                guard.config.apc.hash,
                key.mm_digest.as_bytes(),
                key.apc_seed(),
            );
            entry.with_apc_block_hashes(chain.hashes)
        } else {
            entry
        };

        // Speculatively account for the new bytes, then evict as needed.
        guard.total_bytes = guard.total_bytes.saturating_add(entry_bytes);
        let tokens_for_trie = entry.tokens.clone();
        let slot = EntrySlot {
            entry: Arc::new(entry),
            resident_bytes: entry_bytes,
            bucket,
            sessionless: sessionless.clone(),
        };
        guard.entries.insert(digest, slot);
        guard
            .tries
            .entry(sessionless)
            .or_default()
            .insert(&tokens_for_trie, digest);
        guard.inserts = guard.inserts.saturating_add(1);

        let metrics = Arc::clone(&self.metrics);
        metrics.record_insert(entry_bytes);

        // Enforce caps. This may evict freshly inserted entries if they are
        // already beyond capacity, which is intentional — we never exceed
        // the configured budget.
        guard.enforce_caps(metrics.as_ref());
        Ok(())
    }

    /// Insert an exact-prefix recurrent/model-owned state snapshot.
    ///
    /// Snapshot entries are keyed by the same request identity dimensions as
    /// detached KV entries, but they live in a separate bucket with independent
    /// LRU / TTL limits. Lookups only restore whole stored prefixes; no radix
    /// truncation or APC block adoption is attempted for recurrent state.
    ///
    /// A successful insert also supersedes every shorter snapshot from the
    /// same session whose token vector is a strict prefix of this one, so a
    /// multi-turn conversation keeps exactly one resident snapshot instead of
    /// one per turn. Superseded entries are counted in
    /// [`PromptCacheStats::snapshot_supersedes`], not in the LRU eviction
    /// counter.
    pub fn insert_snapshot(
        &self,
        key: &PromptCacheKey<'_>,
        entry: ModelSnapshotEntry,
    ) -> Result<(), InsertError> {
        self.insert_snapshot_preserving(key, entry, None)
    }

    /// [`Self::insert_snapshot`] for an entry computed by restoring the
    /// stored snapshot `preserve` and extending it (issue #3467).
    ///
    /// The session-chain supersede then leaves one shorter entry of the new
    /// entry's chain in place: the longest one whose token vector is a prefix
    /// of `preserve`'s, which is `preserve` itself when it belongs to that
    /// chain. Every other shorter entry is superseded as usual, and so is the
    /// kept one by the next longer insert that passes `None`.
    ///
    /// A background warm-up restores a conversation's longest snapshot and
    /// stores the next turn's history prefix as a `Boundary` entry. Without
    /// the exemption that insert removed the turn's own history-boundary
    /// snapshot, the only entry a retry of the same turn can restore, so the
    /// retry prefilled from cold. The kept entry is chosen by token prefix and
    /// not by identity because the warm-up's restore source can be the
    /// turn's `Completion` entry, which is in another chain (a chat turn,
    /// classic or speculative, stores one only with
    /// `MLXCEL_PROMPT_CACHE_DECODED_TAIL` on since #3040 and #3934, and it is
    /// the longest stored prefix of the warm-up target when the history render
    /// extends the sampled reply): the boundary snapshot to keep is then the
    /// one that entry extends.
    ///
    /// `None` is [`Self::insert_snapshot`]. A `preserve` whose tokens cover no
    /// stored entry of the chain exempts nothing, and neither does any
    /// `preserve` on an insert that supersedes nothing in the first place (a
    /// session-less key, a `Checkpoint` entry).
    ///
    /// Used by: `BatchScheduler::insert_model_state_snapshot`
    pub fn insert_snapshot_preserving(
        &self,
        key: &PromptCacheKey<'_>,
        entry: ModelSnapshotEntry,
        preserve: Option<&Arc<ModelSnapshotEntry>>,
    ) -> Result<(), InsertError> {
        let digest = key.digest();
        let entry_bytes = entry.size_bytes;
        let bucket = BucketKey::from_key(key);
        let sessionless = SessionlessBucketKey::from_key(key);
        let probe = SnapshotInsertProbe {
            entry_bytes,
            tokens_len: entry.tokens.len(),
            origin: entry.origin,
            key: SnapshotSelfEvictionKey {
                sessionless: sessionless.clone(),
                session_key: bucket.session_key.clone(),
            },
        };

        let mut guard = self.inner.write().expect("prompt cache inner lock");
        if !guard.config.is_enabled() {
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject(PromptCacheRejectReason::Disabled, entry_bytes);
            return Err(InsertError::Disabled);
        }
        if key.effective_prefix_len() < guard.config.min_prefix_tokens {
            let got = key.effective_prefix_len();
            let min_required = guard.config.min_prefix_tokens;
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject(PromptCacheRejectReason::PrefixTooShort, entry_bytes);
            return Err(InsertError::PrefixTooShort { got, min_required });
        }
        if entry_bytes > guard.config.snapshot_capacity_bytes {
            guard.snapshot_rejections_oversized =
                guard.snapshot_rejections_oversized.saturating_add(1);
            let metrics = Arc::clone(&self.metrics);
            drop(guard);
            metrics.record_reject_oversized(entry_bytes);
            metrics.record_reject(PromptCacheRejectReason::Oversized, entry_bytes);
            return Err(InsertError::OversizedEntry {
                entry_bytes,
                capacity_bytes: self
                    .inner
                    .read()
                    .map(|g| g.config.snapshot_capacity_bytes)
                    .unwrap_or(0),
            });
        }

        // Session-chain supersede. A conversation stores one snapshot per turn
        // and each turn's token vector extends the previous turn's, so without
        // this the store holds the whole chain and lets LRU pick a victim under
        // byte pressure, which can just as easily drop the entry being inserted
        // as the one it replaces. Remove the shorter same-session ancestors
        // explicitly instead.
        //
        // This runs *before* the new entry's bytes are accounted for, so
        // `enforce_snapshot_caps` below sees the freed bytes and can admit an
        // extension that would not have fit on top of its own ancestor.
        //
        // The rule is deliberately narrow: same sessionless bucket, same
        // non-`None` `session_key`, and the stored vector must be a strict
        // prefix of the incoming one. A `None` session carries no conversation
        // identity to chain on, and two different sessions never touch each
        // other. "Session" here is the resolved key, not the caller: a request
        // that sets neither `prompt_cache_key` nor `user` lands on
        // `ANONYMOUS_SESSION_SENTINEL`, so all such callers share one bucket
        // here exactly as they already do in `lookup_longest_prefix`. That
        // sharing needs one caller's whole stored vector, prompt plus its
        // generated tail, to be a strict prefix of another's, which in practice
        // only holds for a genuine continuation of the same transcript.
        // The one case this gives up is a mid-conversation fork (an
        // edited or regenerated earlier turn), where the dropped ancestor would
        // still have matched; that costs one re-prefill and is the price of
        // keeping a conversation's steady-state footprint at one entry.
        //
        // The rule is also scoped to one producer (issue #1143). A conversation
        // now stores two snapshots per turn: the history-boundary vector
        // captured during prefill, and the completion vector donated at finish.
        // The boundary vector is always a strict prefix of its own turn's
        // completion vector, so an unscoped rule would supersede it away the
        // moment the turn finished, and the boundary vector is precisely the
        // one that can match the next turn (the completion vector's tail is the
        // generation-prompt scaffold and a sampled, non-canonical tokenization
        // of the reply). Chaining per producer keeps both intact while still
        // bounding each chain to one entry: turn N+1's boundary supersedes turn
        // N's boundary, and likewise for completions.
        //
        // Periodic checkpoints (#2885 Part B) are exempt: a conversation keeps
        // its 16K, 32K, ... checkpoints side by side, since the shallower one
        // is exactly what a request that edits history between them resumes
        // from. Their number is bounded by the byte budget's LRU instead.
        //
        // With `keep_previous_turn` on (#3035), the snapshot this session's
        // latest turn restored from is exempt as well. Turn N restores from
        // turn N-1's snapshot, and turn N's own insert would supersede it,
        // leaving a request that replaces turn N's user message nothing closer
        // than the system-prompt root (turn N's boundary ends after the edited
        // message). The exemption moves with the next restore, so the chain
        // holds at most one extra entry.
        let kept_restore_source = guard
            .config
            .keep_previous_turn
            .then(|| {
                guard.restore_sources.get(&SnapshotSelfEvictionKey {
                    sessionless: sessionless.clone(),
                    session_key: bucket.session_key.clone(),
                })
            })
            .flatten()
            .copied();
        if let Some(session_key) = key
            .session_key
            .filter(|_| entry.origin != SnapshotOrigin::Checkpoint)
        {
            let new_tokens = entry.tokens.as_slice();
            let new_origin = entry.origin;
            let mut superseded: Vec<PromptCacheKeyDigest> = guard
                .snapshots
                .iter()
                .filter(|(_, slot)| {
                    slot.sessionless == sessionless
                        && slot.bucket.session_key.as_deref() == Some(session_key)
                        && slot.entry.origin == new_origin
                        && slot.entry.tokens.len() < new_tokens.len()
                        && new_tokens.starts_with(slot.entry.tokens.as_slice())
                })
                .map(|(digest, _)| *digest)
                .collect();
            // An insert that extends a restored snapshot keeps the newest
            // entry of its chain that the restore point covers (issue #3467):
            // see `insert_snapshot_preserving`. It is picked among all of the
            // chain's shorter entries, the kept restore source included, so
            // the two exemptions name the same entry when they can and do not
            // keep one each. Only those entries are compared, once each, so
            // this adds one prefix test per chain member and nothing to an
            // insert that passes `None`.
            let kept_restored = preserve.and_then(|restored| {
                superseded
                    .iter()
                    .filter_map(|digest| {
                        let stored = guard.snapshots.get(digest)?.entry.tokens.as_slice();
                        restored
                            .tokens
                            .starts_with(stored)
                            .then_some((stored.len(), *digest))
                    })
                    .max_by_key(|(len, _)| *len)
                    .map(|(_, digest)| digest)
            });
            superseded.retain(|digest| {
                Some(*digest) != kept_restore_source && Some(*digest) != kept_restored
            });
            for superseded_digest in &superseded {
                guard.remove_snapshot_unswept(superseded_digest);
            }
            guard.snapshot_supersedes = guard
                .snapshot_supersedes
                .saturating_add(superseded.len() as u64);
        }

        if guard.remove_snapshot_unswept(&digest).is_some() {
            guard.snapshot_evictions_lru = guard.snapshot_evictions_lru.saturating_add(1);
        }

        guard.snapshot_bytes = guard.snapshot_bytes.saturating_add(entry_bytes);
        let session_key = bucket.session_key.clone();
        guard.snapshots.insert(
            digest,
            SnapshotSlot {
                entry: Arc::new(entry),
                bucket,
                sessionless: sessionless.clone(),
            },
        );
        guard.snapshot_inserts = guard.snapshot_inserts.saturating_add(1);
        // The supersede and replacement removals above skipped the orphan
        // sweep so the new entry could take over as donor; sweep now.
        guard.drop_orphan_state_checkpoints(&sessionless, session_key.as_deref());

        let metrics = Arc::clone(&self.metrics);
        metrics.record_snapshot_insert(entry_bytes);
        guard.enforce_snapshot_caps(metrics.as_ref(), Some(&probe));
        Ok(())
    }

    /// Find the best cached entry whose stored token prefix forms the
    /// longest common prefix of `tokens` and is reusable under `key`.
    ///
    /// Search is two-tier:
    ///
    /// 1. **Exact-session tier.** Filter candidates whose `session_key`
    ///    matches `key.session_key`. If any clear the
    ///    [`PromptCacheConfig::min_prefix_tokens`] threshold, return the
    ///    longest match; ties resolved by most-recently-used.
    /// 2. **Cross-session tier.** Fall back to candidates with a different
    ///    `session_key` (or `None`), still under the same
    ///    `(model, lora, template)` bucket. Same threshold, MRU tie-break.
    ///
    /// The cross-session tier only wins if its best match is **strictly
    /// longer** than the exact-session tier's best match — otherwise the
    /// exact-session match is preferred, matching the tie-break rule
    /// "same `session_key` first".
    ///
    /// Underlying lookup uses the per-`(model, lora, template)` radix
    /// trie from [`super::trie::RadixTrie`]: `O(L)` in the matched depth.
    ///
    /// When Automatic Prefix Caching (APC) is enabled, the
    /// candidate selected by the trie / scan tier is additionally
    /// verified against the request's APC block-hash chain. The chain is
    /// computed from the request's tokens with the same block size, hash
    /// algo, and `extra_hash` (the request's `MultimodalDigest`) used at
    /// insert time. For each full block in the candidate's matched
    /// prefix, the candidate's stored block hash must equal the request's
    /// block hash; otherwise the matched length is truncated to the last
    /// consistent block boundary. If after truncation the matched length
    /// drops below `min_prefix_tokens`, the lookup is reported as a miss.
    /// This gives APC its core safety property: a candidate cannot be
    /// adopted unless every covered block hashes identically on both
    /// sides (text *and* multimodal content). When APC is disabled the
    /// fast path is unchanged and no block hashes are touched.
    pub fn lookup_longest_prefix(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
    ) -> Option<(Arc<CacheEntry>, usize)> {
        // Fast path: TTL sweep under a read-then-upgrade pattern would need
        // the write lock anyway. Do the sweep under the write lock so we
        // never hand out expired entries.
        {
            let now = Instant::now();
            let mut guard = self.inner.write().expect("prompt cache inner lock");
            if !guard.config.is_enabled() {
                return None;
            }
            let _ = guard.sweep_drained();
            let (freed, count) = guard.sweep_ttl(now);
            if let Some(per_entry) = freed.checked_div(count) {
                let metrics = Arc::clone(&self.metrics);
                for _ in 0..count {
                    metrics.record_evict_ttl(per_entry);
                }
            }
        }

        let sessionless = SessionlessBucketKey::from_key(key);
        let best = {
            let guard = self.inner.read().expect("prompt cache inner lock");
            let min_len = guard.config.min_prefix_tokens;
            // when APC is on, the trie / scan tiers may surface
            // candidates whose stored prefix is **not** fully contained in
            // the request. The block-hash discriminator below clamps the
            // resulting `matched` value to the last block boundary where
            // the chains agree. When APC is off, retain the legacy
            // whole-prefix-contained check inside both tiers so the
            // earlier hot path is bit-exact.
            let apc_partial_allowed = guard.config.apc_enabled();
            let trie = match guard.tries.get(&sessionless) {
                Some(t) => t,
                None => {
                    drop(guard);
                    return self.finalize_miss();
                }
            };
            super::lookup::select_best(trie, key, tokens, min_len, apc_partial_allowed, |d| {
                guard.entries.get(d)
            })
            .or_else(|| {
                select_best_by_scan(
                    &guard,
                    &sessionless,
                    key,
                    tokens,
                    min_len,
                    apc_partial_allowed,
                )
            })
        };

        // Increment lookup counters under the write lock so statistics stay
        // accurate even under concurrent readers. The hot path is the miss
        // case, which only writes a single atomic.
        let (entry, matched_len) = {
            let mut guard = self.inner.write().expect("prompt cache inner lock");
            guard.lookups = guard.lookups.saturating_add(1);
            match best {
                Some(winner) => {
                    // Snapshot every value we need from the entry slot up
                    // front so we can drop the immutable borrow of
                    // `guard.entries` before mutating `guard.hits`. The APC
                    // block-hash clone only happens when APC is actually
                    // enabled, keeping the disabled path allocation-free.
                    let apc_on = guard.config.apc_enabled();
                    let block_size = guard.config.apc.block_size;
                    let hash_algo = guard.config.apc.hash;
                    let min_prefix = guard.config.min_prefix_tokens;
                    let (entry_arc, entry_apc_hashes) = match guard.entries.get(&winner.digest) {
                        Some(s) => {
                            let hashes = if apc_on {
                                s.entry.apc_block_hashes().map(|h| h.to_vec())
                            } else {
                                None
                            };
                            (Arc::clone(&s.entry), hashes)
                        }
                        None => {
                            drop(guard);
                            let metrics = Arc::clone(&self.metrics);
                            metrics.record_lookup(false, 0);
                            return None;
                        }
                    };

                    // APC block-hash verification. When APC is on AND the
                    // candidate has a stored chain, recompute the request's
                    // chain on-demand and clamp `matched_len` to the last
                    // block boundary where both chains agree. This is the
                    // load-bearing safety property of APC: identical token
                    // prefixes with different multimodal payloads diverge
                    // on every block, so even if a candidate slipped
                    // through bucket isolation it cannot be adopted across
                    // payloads.
                    // When `apc_on` is true but `entry_apc_hashes` is `None`
                    // the entry was written before APC was enabled on this
                    // store (e.g. the store was reconfigured at runtime, or
                    // the entry was inserted by a code path that predates
                    // APC). This is not an invariant violation — it is a
                    // normal "old-format entry in a new-APC store" case.
                    // Falling through to `winner.matched` is safe: we cannot
                    // perform block-hash verification without a stored chain,
                    // so we treat the entry as if APC were off and accept the
                    // trie-reported match depth at face value. The entry will
                    // be replaced by an APC-aware version after the next
                    // insert on this key.
                    //
                    // The floor to a block boundary would leave a
                    // non-aligned entry one partial block short of a
                    // whole-entry match, which multimodal requests require
                    // (#124), so a verified partial tail block lifts the
                    // match to the entry's full length (issue #3909).
                    let apc_matched = if apc_on && let Some(hashes) = entry_apc_hashes.as_deref() {
                        let floored = apc_consistent_prefix_len(
                            tokens,
                            hashes,
                            block_size,
                            hash_algo,
                            key.mm_digest.as_bytes(),
                            key.apc_seed(),
                            winner.matched,
                        );
                        apc_whole_entry_prefix_len(
                            tokens,
                            entry_arc.tokens.len(),
                            hashes,
                            block_size,
                            hash_algo,
                            key.mm_digest.as_bytes(),
                            key.apc_seed(),
                            winner.matched,
                            floored,
                        )
                    } else {
                        winner.matched
                    };

                    if apc_matched < min_prefix {
                        // The block-hash check truncated past the minimum
                        // useful prefix. Treat as a miss so the caller does
                        // not adopt a partial cache for fewer tokens than
                        // the configured threshold.
                        drop(guard);
                        let metrics = Arc::clone(&self.metrics);
                        metrics.record_lookup(false, 0);
                        return None;
                    }

                    guard.hits = guard.hits.saturating_add(1);
                    entry_arc.touch();
                    (Some(entry_arc), apc_matched)
                }
                None => (None, 0),
            }
        };

        let metrics = Arc::clone(&self.metrics);
        match &entry {
            Some(_) => metrics.record_lookup(true, matched_len),
            None => metrics.record_lookup(false, 0),
        }
        entry.map(|e| (e, matched_len))
    }

    /// Find the longest exact stored snapshot prefix for `tokens`.
    ///
    /// Unlike [`Self::lookup_longest_prefix`], this path does not surface
    /// partial/radix/APC candidates. A snapshot is reusable only when its whole
    /// token vector is a prefix of the incoming request and the session bucket
    /// matches exactly. That preserves the recurrent-state invariant: a full
    /// SSM / linear-attention state cannot be truncated to an arbitrary earlier
    /// token boundary.
    ///
    /// Thin wrapper over [`Self::lookup_snapshot_outcome`] for callers that
    /// only care about the hit and cannot truncate. Callers that also want the
    /// structural-miss diagnosis (issue #1147) or partial adoption at the
    /// longest common prefix (issue #1145) should use the outcome form.
    pub fn lookup_snapshot_prefix(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
    ) -> Option<(Arc<ModelSnapshotEntry>, usize)> {
        Self::exact_snapshot_hit(self.snapshot_lookup(key, tokens, |_, _| false, false, true))
    }

    /// [`Self::lookup_snapshot_prefix`] without counting the lookup.
    ///
    /// For background warm-ups (issue #3294), which look up their base
    /// snapshot on no request's behalf. Selection is identical: the entry is
    /// still touched and recorded as the session's restore source, so a
    /// warm-up orders and protects snapshots exactly as a counted lookup
    /// does. Only `snapshot_lookups`, `snapshot_hits`, and the metrics sink's
    /// `record_snapshot_lookup` are skipped, so neither `/v1/cache/stats` nor
    /// `/metrics` reports a warm-up as a request lookup. Warm-ups have their
    /// own `snapshot_warmups_run` / `snapshot_warmups_skipped` counters.
    pub fn peek_snapshot_prefix(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
    ) -> Option<(Arc<ModelSnapshotEntry>, usize)> {
        Self::exact_snapshot_hit(self.snapshot_lookup(key, tokens, |_, _| false, false, false))
    }

    fn exact_snapshot_hit(
        outcome: SnapshotLookupOutcome,
    ) -> Option<(Arc<ModelSnapshotEntry>, usize)> {
        match outcome {
            SnapshotLookupOutcome::Hit { entry, matched_len } => Some((entry, matched_len)),
            SnapshotLookupOutcome::CheckpointHit { .. }
            | SnapshotLookupOutcome::Diverged(_)
            | SnapshotLookupOutcome::NoCandidate => None,
        }
    }

    /// [`Self::lookup_snapshot_prefix`] with the miss reason attached.
    ///
    /// Distinguishing the two miss shapes is the whole point (issue #1147):
    /// an empty store and a store holding an entry that diverges from the
    /// request on a chat-template artifact both used to return a bare `None`,
    /// so a structural multi-turn miss looked exactly like a cold cache in
    /// `/v1/cache/stats`. When a candidate does exist in the request's own
    /// session bucket but is not a prefix of the request, this reports the
    /// divergence geometry so the caller can classify the reject.
    ///
    /// The divergence report is scoped to same-bucket candidates only, so a
    /// cold store, a different model/template bucket, and a different session
    /// all still report [`SnapshotLookupOutcome::NoCandidate`]. When several
    /// candidates diverge, the one with the longest common prefix is reported
    /// (ties broken by recency), matching the hit path's preference order.
    ///
    /// `can_truncate(snapshot, target_len)` is the model's answer to "can this
    /// stored state be restored covering only its first `target_len` tokens"
    /// (issue #1145). When it agrees for the best diverging candidate and the
    /// common prefix clears `min_prefix_tokens`, the lookup adopts at that
    /// prefix and reports a `Hit` whose `matched_len` is shorter than the
    /// stored entry, which is how the caller knows to use the truncating
    /// restore. Passing `|_, _| false` keeps the exact-prefix behavior, which
    /// is what every family whose recurrent state cannot be rewound must do.
    /// An exact-prefix candidate always wins over a truncating one.
    ///
    /// When no whole snapshot reaches as far, a turn-boundary state checkpoint
    /// that is a prefix of the request and has a donor (a longer whole
    /// snapshot of the same conversation with the same lineage over the
    /// checkpoint's tokens) is reported as
    /// [`SnapshotLookupOutcome::CheckpointHit`] (issue #3047). That outcome is
    /// not counted as a lookup until the caller rebuilt the state and calls
    /// [`Self::record_state_checkpoint_hit`]; when the rebuild fails, the
    /// caller discards the checkpoint with [`Self::discard_state_checkpoint`]
    /// and looks again with [`Self::lookup_snapshot_outcome_without_checkpoints`],
    /// which counts itself (issue #3058).
    pub fn lookup_snapshot_outcome<F>(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
        can_truncate: F,
    ) -> SnapshotLookupOutcome
    where
        F: Fn(&ModelStateSnapshot, usize) -> bool,
    {
        self.snapshot_lookup(key, tokens, can_truncate, true, true)
    }

    /// [`Self::lookup_snapshot_outcome`] without turn-boundary state
    /// checkpoints: never a [`SnapshotLookupOutcome::CheckpointHit`]. The
    /// scheduler retries with this when rebuilding a checkpoint failed, so
    /// the request adopts the best shorter whole snapshot instead of starting
    /// cold (issue #3058).
    pub fn lookup_snapshot_outcome_without_checkpoints<F>(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
        can_truncate: F,
    ) -> SnapshotLookupOutcome
    where
        F: Fn(&ModelStateSnapshot, usize) -> bool,
    {
        self.snapshot_lookup(key, tokens, can_truncate, false, true)
    }

    /// `count == false` is [`Self::peek_snapshot_prefix`]: the same selection,
    /// touch, and restore-source bookkeeping, without the lookup and hit
    /// counters or the metrics sink.
    fn snapshot_lookup<F>(
        &self,
        key: &PromptCacheKey<'_>,
        tokens: &[i32],
        can_truncate: F,
        allow_checkpoints: bool,
        count: bool,
    ) -> SnapshotLookupOutcome
    where
        F: Fn(&ModelStateSnapshot, usize) -> bool,
    {
        {
            let now = Instant::now();
            let mut guard = self.inner.write().expect("prompt cache inner lock");
            if !guard.config.is_enabled() {
                return SnapshotLookupOutcome::NoCandidate;
            }
            let (freed, evicted) = guard.sweep_snapshot_ttl(now);
            if let Some(per_entry) = freed.checked_div(evicted) {
                let metrics = Arc::clone(&self.metrics);
                for _ in 0..evicted {
                    metrics.record_snapshot_evict_ttl(per_entry);
                }
            }
            guard.sweep_state_checkpoint_ttl(now);
        }

        let sessionless = SessionlessBucketKey::from_key(key);
        let (best, diverged) = {
            let guard = self.inner.read().expect("prompt cache inner lock");
            let min_len = guard.config.min_prefix_tokens;
            let mut best: Option<(PromptCacheKeyDigest, usize, Instant)> = None;
            let mut diverged: Option<(PromptCacheKeyDigest, SnapshotDivergence, Instant)> = None;
            for (digest, slot) in &guard.snapshots {
                if slot.sessionless != sessionless {
                    continue;
                }
                let same_session = match (&slot.bucket.session_key, key.session_key) {
                    (Some(a), Some(b)) => a.as_str() == b,
                    (None, None) => true,
                    _ => false,
                };
                if !same_session {
                    continue;
                }
                let len = slot.entry.tokens.len();
                let last_used = slot.entry.last_used();
                let is_prefix =
                    len <= tokens.len() && slot.entry.tokens.as_slice() == &tokens[..len];
                if !is_prefix {
                    // Same bucket, same session, but the stored vector is not
                    // a prefix of this request. Record how far the two agreed
                    // so the caller can report a classified reject instead of
                    // an indistinguishable miss.
                    let report = SnapshotDivergence {
                        common_prefix_len: common_prefix_len(slot.entry.tokens.as_slice(), tokens),
                        stored_len: len,
                    };
                    let replace = match &diverged {
                        None => true,
                        Some((_, existing, existing_used)) => {
                            report.common_prefix_len > existing.common_prefix_len
                                || (report.common_prefix_len == existing.common_prefix_len
                                    && last_used > *existing_used)
                        }
                    };
                    if replace {
                        diverged = Some((*digest, report, last_used));
                    }
                    continue;
                }
                if len < min_len {
                    continue;
                }
                let replace = match best {
                    None => true,
                    Some((_, best_len, best_used)) => {
                        len > best_len || (len == best_len && last_used > best_used)
                    }
                };
                if replace {
                    best = Some((*digest, len, last_used));
                }
            }
            (best, diverged.map(|(digest, report, _)| (digest, report)))
        };

        // No exact-prefix candidate, but a diverging one may still be usable:
        // a rotating-attention model can restore its state truncated to the
        // longest common prefix as long as no sliding layer has wrapped there
        // (issue #1145). `can_truncate` is the model's own answer, so families
        // whose recurrent state cannot be rewound (GatedDeltaNet, Mamba and
        // the SSM hybrids) decline here and keep exact-prefix semantics.
        let partial = match (best.is_none(), &diverged) {
            (true, Some((digest, report))) => {
                let guard = self.inner.read().expect("prompt cache inner lock");
                let min_len = guard.config.min_prefix_tokens;
                if report.common_prefix_len < min_len {
                    None
                } else {
                    guard.snapshots.get(digest).and_then(|slot| {
                        let usable = slot.entry.with_snapshot(|snapshot| {
                            can_truncate(snapshot, report.common_prefix_len)
                        });
                        usable.then_some((*digest, report.common_prefix_len))
                    })
                }
            }
            _ => None,
        };

        // A turn-boundary state checkpoint that reaches further than any
        // whole snapshot (issue #3047): typically a request that edits an
        // earlier turn, whose whole snapshot was superseded by later turns.
        let reach = best
            .map(|(_, len, _)| len)
            .or(partial.map(|(_, len)| len))
            .unwrap_or(0);
        if allow_checkpoints {
            let checkpoint = {
                let guard = self.inner.read().expect("prompt cache inner lock");
                guard.best_state_checkpoint(&sessionless, key.session_key, tokens, reach)
            };
            if let Some((checkpoint, donor, matched_len)) = checkpoint {
                let guard = self.inner.read().expect("prompt cache inner lock");
                let found = guard
                    .state_checkpoints
                    .get(&checkpoint)
                    .map(|slot| Arc::clone(&slot.entry))
                    .zip(
                        guard
                            .snapshots
                            .get(&donor)
                            .map(|slot| Arc::clone(&slot.entry)),
                    );
                // Both entries can have been evicted between the read and
                // this write lock; the lookup then goes on as if neither
                // existed.
                // The lookup is not counted yet: the rebuild can still fail,
                // and the caller then looks again without checkpoints. The
                // caller counts it with `record_state_checkpoint_hit` once the
                // rebuild succeeds (issue #3058).
                if let Some((checkpoint, donor)) = found {
                    checkpoint.touch();
                    donor.touch();
                    drop(guard);
                    return SnapshotLookupOutcome::CheckpointHit {
                        checkpoint,
                        donor,
                        matched_len,
                    };
                }
            }
        }

        let (entry, matched_len) = {
            let mut guard = self.inner.write().expect("prompt cache inner lock");
            if count {
                guard.snapshot_lookups = guard.snapshot_lookups.saturating_add(1);
            }
            match best.map(|(d, m, _)| (d, m)).or(partial) {
                Some((digest, matched)) => {
                    let entry = match guard.snapshots.get(&digest) {
                        Some(slot) => Arc::clone(&slot.entry),
                        None => {
                            drop(guard);
                            if count {
                                let metrics = Arc::clone(&self.metrics);
                                metrics.record_snapshot_lookup(false, 0);
                            }
                            return SnapshotLookupOutcome::NoCandidate;
                        }
                    };
                    if count {
                        guard.snapshot_hits = guard.snapshot_hits.saturating_add(1);
                    }
                    entry.touch();
                    if guard.config.keep_previous_turn && key.session_key.is_some() {
                        guard.restore_sources.insert(
                            SnapshotSelfEvictionKey {
                                sessionless: sessionless.clone(),
                                session_key: key.session_key.map(str::to_owned),
                            },
                            digest,
                        );
                    }
                    (Some(entry), matched)
                }
                None => (None, 0),
            }
        };

        if count {
            let metrics = Arc::clone(&self.metrics);
            match &entry {
                Some(_) => metrics.record_snapshot_lookup(true, matched_len),
                None => metrics.record_snapshot_lookup(false, 0),
            }
        }
        match entry {
            Some(entry) => SnapshotLookupOutcome::Hit { entry, matched_len },
            None => match diverged {
                Some((_, report)) => SnapshotLookupOutcome::Diverged(report),
                None => SnapshotLookupOutcome::NoCandidate,
            },
        }
    }

    /// Account a lookup miss and return `None`. Factored out so the
    /// two-tier fast-path `return` sites don't duplicate the metric /
    /// counter bookkeeping.
    fn finalize_miss(&self) -> Option<(Arc<CacheEntry>, usize)> {
        {
            let mut guard = self.inner.write().expect("prompt cache inner lock");
            guard.lookups = guard.lookups.saturating_add(1);
        }
        let metrics = Arc::clone(&self.metrics);
        metrics.record_lookup(false, 0);
        None
    }

    /// Force a sweep. Returns the total bytes freed.
    pub fn evict_if_needed(&self) -> usize {
        let mut guard = self.inner.write().expect("prompt cache inner lock");
        if !guard.config.is_enabled() {
            return 0;
        }
        let (drained_freed, _) = guard.sweep_drained();
        let now = Instant::now();
        let (ttl_freed, ttl_count) = guard.sweep_ttl(now);
        if let Some(per_entry) = ttl_freed.checked_div(ttl_count) {
            let metrics = Arc::clone(&self.metrics);
            for _ in 0..ttl_count {
                metrics.record_evict_ttl(per_entry);
            }
        }
        let metrics = Arc::clone(&self.metrics);
        let cap_freed = guard.enforce_caps(metrics.as_ref());
        let now = Instant::now();
        let (snapshot_ttl_freed, snapshot_ttl_count) = guard.sweep_snapshot_ttl(now);
        if let Some(per_entry) = snapshot_ttl_freed.checked_div(snapshot_ttl_count) {
            let metrics = Arc::clone(&self.metrics);
            for _ in 0..snapshot_ttl_count {
                metrics.record_snapshot_evict_ttl(per_entry);
            }
        }
        let metrics = Arc::clone(&self.metrics);
        let snapshot_cap_freed = guard.enforce_snapshot_caps(metrics.as_ref(), None);
        let checkpoint_freed = guard.sweep_state_checkpoint_ttl(Instant::now());
        drained_freed
            + ttl_freed
            + cap_freed
            + snapshot_ttl_freed
            + snapshot_cap_freed
            + checkpoint_freed
    }

    /// Evict the single least-recently-used entry on demand, returning the
    /// bytes it freed (0 when the store is empty or disabled).
    ///
    /// Unlike [`Self::evict_if_needed`] (which only acts when a cap / TTL is
    /// exceeded), this unconditionally drops the oldest entry. The scheduler
    /// uses it to reclaim paged pool blocks under block-budget pressure: the
    /// evicted entry's paged pins are routed to the pending-release queue
    /// (drainable via [`Self::drain_pending_paged_releases`]), so the caller
    /// frees the underlying blocks by releasing them. Returns 0 to signal
    /// "nothing left to evict" so the caller can stop.
    pub fn evict_one_lru(&self) -> usize {
        let mut guard = match self.inner.write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.evict_oldest()
    }

    /// Drop every entry. Primarily for tests and shutdown paths.
    pub fn clear(&self) {
        let mut guard = self.inner.write().expect("prompt cache inner lock");
        // A paged entry owns block pins that its Drop implementation cannot
        // return without the scheduler's CachePool. Route every live entry
        // through the same pending-release queue used by eviction before the
        // map drops its Arcs (#1431 post-merge idle-sleep audit).
        let entries = std::mem::take(&mut guard.entries);
        for slot in entries.into_values() {
            guard.stash_paged_pins_for_release(&slot.entry);
        }
        guard.tries.clear();
        guard.snapshots.clear();
        guard.restore_sources.clear();
        guard.state_checkpoints.clear();
        guard.total_bytes = 0;
        guard.snapshot_bytes = 0;
        guard.state_checkpoint_bytes = 0;
    }
}

fn better_candidate(a: &super::lookup::BestCandidate, b: &super::lookup::BestCandidate) -> bool {
    if a.matched != b.matched {
        return a.matched > b.matched;
    }
    a.last_used > b.last_used
}

/// Scan-tier fallback for `lookup_longest_prefix`. Called when the trie
/// lookup yields no candidate for the given sessionless bucket key.
///
/// **Per-entry cost note (APC on):** when `apc_partial_allowed` is `true`
/// each entry in the bucket is scored by `common_prefix_len`, an O(min(a,b))
/// comparison. For stores with many entries per bucket and long prompts this
/// is linear in both dimensions. The primary trie path (O(prompt_len)) should
/// handle the common case; this scan path is the cold fallback for entries
/// that share a bucket key but were not indexed under a matching trie prefix.
fn select_best_by_scan(
    guard: &Inner,
    sessionless: &SessionlessBucketKey,
    key: &PromptCacheKey<'_>,
    tokens: &[i32],
    min_len: usize,
    apc_partial_allowed: bool,
) -> Option<super::lookup::BestCandidate> {
    let caller_session = key.session_key;
    let mut best_same_session: Option<super::lookup::BestCandidate> = None;
    let mut best_other_session: Option<super::lookup::BestCandidate> = None;

    for (digest, slot) in &guard.entries {
        if &slot.sessionless != sessionless || !slot.entry.has_detached() {
            continue;
        }
        let token_len = slot.entry.tokens.len();
        if token_len < min_len {
            continue;
        }
        // Compute the longest common prefix between the request tokens
        // and the entry's stored tokens. When APC partial adoption is
        // enabled we surface candidates whose stored prefix
        // diverges inside the request — the caller will clamp the
        // matched length to a block boundary via the APC discriminator
        // before adopting. With APC off, the legacy "stored prefix must
        // be fully contained in request" gate is preserved bit-exactly.
        let partial_allowed = apc_partial_allowed || slot.entry.allows_partial_prefix_match();
        if !partial_allowed {
            if token_len > tokens.len() {
                continue;
            }
            if slot.entry.tokens.as_slice() != &tokens[..token_len] {
                continue;
            }
        }
        let common = if partial_allowed {
            common_prefix_len(slot.entry.tokens.as_slice(), tokens)
        } else {
            token_len
        };
        if common < min_len {
            continue;
        }

        let same_session = match (&slot.bucket.session_key, caller_session) {
            (Some(a), Some(b)) => a.as_str() == b,
            (None, None) => true,
            _ => false,
        };
        let candidate = super::lookup::BestCandidate {
            digest: *digest,
            matched: common,
            last_used: slot.entry.last_used(),
        };
        let bucket = if same_session {
            &mut best_same_session
        } else {
            &mut best_other_session
        };
        match bucket {
            None => *bucket = Some(candidate),
            Some(existing) => {
                if better_candidate(&candidate, existing) {
                    *existing = candidate;
                }
            }
        }
    }

    match (best_same_session, best_other_session) {
        (Some(s), Some(o)) if o.matched > s.matched => Some(o),
        (Some(s), _) => Some(s),
        (None, Some(o)) => Some(o),
        (None, None) => None,
    }
}

/// Length of the longest common token prefix between `a` and `b`.
///
/// Used by: [`select_best_by_scan`] (APC partial-adoption scan path, so a
/// candidate whose stored prefix diverges inside the request still surfaces
/// with its actual common-prefix length, ready for the block-hash
/// discriminator to clamp) and
/// [`PromptCacheStore::lookup_snapshot_outcome`] (issue #1147, to report how
/// far a diverging snapshot candidate agreed with the request).
fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

impl Default for PromptCacheStore {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for PromptCacheStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("PromptCacheStore")
            .field("stats", &stats)
            .finish()
    }
}

#[path = "state_checkpoints.rs"]
mod state_checkpoints;

#[cfg(test)]
#[path = "store_tests.rs"]
mod tests;
