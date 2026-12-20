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

//! Store-level isolation under `cache_salt` (issue #4106).
//!
//! Each reuse channel the store offers is checked with APC on and off, since
//! with APC off (or on an entry without a chain) only bucket identity keeps a
//! salted entry away from other callers: same salt hits, a different salt or
//! no salt misses, and an unsalted lookup never reaches a salted entry. Hits
//! and misses are read from the store's metrics.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use super::block_hash::ApcHashAlgo;
use super::cache_salt::{CacheSalt, CacheSaltSeed};
use super::entry::{CacheEntry, ModelSnapshotEntry, SnapshotOrigin};
use super::key::{MultimodalDigest, PromptCacheKey};
use super::metrics::AtomicPromptCacheMetrics;
use super::policy::{ApcConfig, PromptCacheConfig};
use super::store::PromptCacheStore;

const HOUR: Duration = Duration::from_secs(3600);

fn config(apc: bool) -> PromptCacheConfig {
    let base =
        PromptCacheConfig::new(true, 1 << 20, 64, HOUR, 4).with_snapshot_limits(1 << 20, 64, HOUR);
    if apc {
        base.with_apc(ApcConfig {
            enabled: true,
            block_size: 16,
            num_blocks: None,
            hash: ApcHashAlgo::Sha256,
        })
    } else {
        base
    }
}

fn store(apc: bool) -> (PromptCacheStore, Arc<AtomicPromptCacheMetrics>) {
    let metrics = AtomicPromptCacheMetrics::shared();
    (
        PromptCacheStore::with_metrics(config(apc), metrics.clone()),
        metrics,
    )
}

fn seed(salt: &str) -> Option<CacheSaltSeed> {
    CacheSalt::parse(salt).unwrap().map(|s| s.seed())
}

fn key<'a>(session: &'a str, salt: Option<CacheSaltSeed>, tokens: &'a [i32]) -> PromptCacheKey<'a> {
    PromptCacheKey::new_full(
        "m",
        None,
        "tpl",
        Some(session),
        MultimodalDigest::empty(),
        tokens,
    )
    .with_cache_salt_seed(salt)
}

fn prompt() -> Vec<i32> {
    (0..64).collect()
}

/// Insert one dense entry for `prompt()` under `salt`, then report for each
/// probe salt whether a lookup of the same prompt hits, and the hit counter.
fn dense_probe(
    apc: bool,
    stored: Option<CacheSaltSeed>,
    probes: &[Option<CacheSaltSeed>],
) -> (Vec<bool>, u64) {
    let (store, metrics) = store(apc);
    let tokens = prompt();
    // The donor runs under another session, so a hit has to come through the
    // cross-session fallback, the widest channel the store offers.
    store
        .insert(
            &key("donor", stored, &tokens),
            CacheEntry::new_for_test(tokens.clone(), 64),
        )
        .expect("insert");
    let hits = probes
        .iter()
        .map(|probe| {
            store
                .lookup_longest_prefix(&key("caller", *probe, &tokens), &tokens)
                .is_some()
        })
        .collect();
    (hits, metrics.hits.load(Ordering::Relaxed))
}

#[test]
fn dense_lookup_hits_only_under_the_same_salt() {
    for apc in [true, false] {
        let (hits, counted) =
            dense_probe(apc, seed("org-a"), &[seed("org-a"), seed("org-b"), None]);
        assert_eq!(hits, [true, false, false], "apc={apc}");
        assert_eq!(counted, 1, "apc={apc}");
    }
}

#[test]
fn unsalted_lookups_keep_sharing_unsalted_entries() {
    for apc in [true, false] {
        let (hits, counted) = dense_probe(apc, None, &[None, seed("org-a")]);
        assert_eq!(hits, [true, false], "apc={apc}");
        assert_eq!(counted, 1, "apc={apc}");
    }
}

#[test]
fn salted_insert_does_not_replace_the_unsalted_entry() {
    let (store, _) = store(true);
    let tokens = prompt();
    store
        .insert(
            &key("s", None, &tokens),
            CacheEntry::new_for_test(tokens.clone(), 64),
        )
        .expect("unsalted insert");
    store
        .insert(
            &key("s", seed("org-a"), &tokens),
            CacheEntry::new_for_test(tokens.clone(), 64),
        )
        .expect("salted insert");
    assert_eq!(
        store.len(),
        2,
        "same tokens under two salts are two buckets"
    );
    assert!(
        store
            .lookup_longest_prefix(&key("s", None, &tokens), &tokens)
            .is_some()
    );
}

#[test]
fn snapshot_lookup_hits_only_under_the_same_salt() {
    for apc in [true, false] {
        let (store, metrics) = store(apc);
        let tokens = prompt();
        let entry = ModelSnapshotEntry::new_for_test(tokens.clone(), "fam", 1)
            .with_origin(SnapshotOrigin::Boundary);
        store
            .insert_snapshot(&key("s", seed("org-a"), &tokens), entry)
            .expect("snapshot insert");
        // The next turn of the same session extends the stored prefix, so
        // only the salt separates the probes.
        let mut next = tokens.clone();
        next.extend(9000..9008);
        let probe = |salt: Option<CacheSaltSeed>| {
            store
                .lookup_snapshot_prefix(&key("s", salt, &next), &next)
                .is_some()
        };
        assert!(probe(seed("org-a")), "apc={apc}");
        assert!(!probe(seed("org-b")), "apc={apc}");
        assert!(!probe(None), "apc={apc}");
        assert_eq!(
            metrics.snapshot_hits.load(Ordering::Relaxed),
            1,
            "apc={apc}"
        );
    }
}
