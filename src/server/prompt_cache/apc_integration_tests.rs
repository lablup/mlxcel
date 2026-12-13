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

//! End-to-end integration tests for Automatic Prefix Caching (APC).
//!
//! These tests cover behavioural properties spanning multiple modules:
//!
//! - The block-hash chain diverges as soon as the multimodal digest changes,
//!   so a request with the same prompt tokens but a different image cannot
//!   accidentally adopt KV blocks that were saved for a different image.
//! - The chain remains stable across runs and across hash-algorithm choices
//!   for the same input.
//! - Hybrid-SSM detection composes correctly with the APC feature gate.

use std::time::Duration;

use crate::server::prompt_cache::block_hash::{ApcHashAlgo, BlockHashChain};
use crate::server::prompt_cache::entry::CacheEntry;
use crate::server::prompt_cache::hybrid_ssm::detect_hybrid_ssm;
use crate::server::prompt_cache::key::{
    MultimodalDigest, PromptCacheKey, multimodal_digest, multimodal_digest_from_vecs,
};
use crate::server::prompt_cache::policy::{ApcConfig, PromptCacheConfig};
use crate::server::prompt_cache::store::PromptCacheStore;
use crate::server::routes::cache::build_stats_response;

/// Smoke convenience: build a `PromptCacheKey` with the given tokens and
/// multimodal digest. We anchor the rest of the dimensions (model, lora,
/// template, session) so the *only* difference between the two keys we
/// compare is the multimodal payload — exactly the regression we want to
/// guard against.
fn key_with<'a>(tokens: &'a [i32], mm: MultimodalDigest) -> (PromptCacheKey<'a>, MultimodalDigest) {
    let k = PromptCacheKey::new_full("model-x", None, "tpl-x", None, mm, tokens);
    (k, mm)
}

#[test]
fn apc_chains_for_same_tokens_different_images_share_no_block() {
    // Realistic shape: the operator sends two requests with identical token
    // prompts but two different images. The KV cache for request A must not
    // be reused for request B.
    let tokens: Vec<i32> = (0..64).collect();

    let img_a: Vec<Vec<u8>> = vec![b"PNG-bytes-A-content".to_vec()];
    let img_b: Vec<Vec<u8>> = vec![b"PNG-bytes-B-content".to_vec()];

    let mm_a = multimodal_digest_from_vecs(&img_a, &[]);
    let mm_b = multimodal_digest_from_vecs(&img_b, &[]);
    assert_ne!(
        mm_a, mm_b,
        "different image bytes must yield distinct digests"
    );

    let (key_a, _) = key_with(&tokens, mm_a);
    let (key_b, _) = key_with(&tokens, mm_b);
    // Whole-prefix bucket digests must also differ (this is the existing bucket-level guarantee).
    assert_ne!(key_a.digest(), key_b.digest());

    // Block-hash chain divergence: every single block must differ.
    let chain_a = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm_a);
    let chain_b = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm_b);
    assert_eq!(chain_a.len(), chain_b.len());
    assert!(chain_a.len() >= 4);
    for (i, (a, b)) in chain_a.hashes.iter().zip(chain_b.hashes.iter()).enumerate() {
        assert_ne!(
            a, b,
            "block {i} must differ across requests with different images"
        );
    }
}

#[test]
fn apc_chains_match_for_same_tokens_same_image_across_runs() {
    // The reuse story: identical request -> identical chain, so the second
    // request can adopt the cached blocks. This is the inverse of the
    // collision-avoidance test above.
    let tokens: Vec<i32> = (0..64).collect();
    let img: Vec<Vec<u8>> = vec![b"identical-image".to_vec()];
    let mm = multimodal_digest_from_vecs(&img, &[]);

    let chain_run1 = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm);
    let chain_run2 = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm);

    assert_eq!(chain_run1.hashes, chain_run2.hashes);
}

#[test]
fn apc_chain_shares_prefix_when_only_late_tokens_differ() {
    // Two requests with the same image and the same first 32 tokens but
    // diverging tail tokens should share the first two block hashes (block
    // size 16) and only diverge on block 2.
    let mut toks_a: Vec<i32> = (0..64).collect();
    let mut toks_b = toks_a.clone();
    toks_b[40] = 9999; // mutate a token in block index 2

    let img: Vec<Vec<u8>> = vec![b"image".to_vec()];
    let mm = multimodal_digest_from_vecs(&img, &[]);

    let chain_a = BlockHashChain::compute_with_mm(&toks_a, 16, ApcHashAlgo::Sha256, &mm);
    let chain_b = BlockHashChain::compute_with_mm(&toks_b, 16, ApcHashAlgo::Sha256, &mm);

    assert_eq!(chain_a.hashes[0], chain_b.hashes[0]);
    assert_eq!(chain_a.hashes[1], chain_b.hashes[1]);
    assert_ne!(chain_a.hashes[2], chain_b.hashes[2]);
    assert_ne!(chain_a.hashes[3], chain_b.hashes[3]);

    // Mutate the original to keep the variable used.
    toks_a[40] = 0;
    let _ = toks_a; // silence unused-mut lint
}

#[test]
fn apc_audio_payloads_isolate_chain_like_images() {
    // Audio is the second multimodal channel. Same tokens, different audio
    // bytes must yield different chains, mirroring the image case.
    let tokens: Vec<i32> = (0..32).collect();
    let mm_a = multimodal_digest(&[], &[b"audio-A"]);
    let mm_b = multimodal_digest(&[], &[b"audio-B"]);

    let chain_a = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm_a);
    let chain_b = BlockHashChain::compute_with_mm(&tokens, 16, ApcHashAlgo::Sha256, &mm_b);
    for (i, (a, b)) in chain_a.hashes.iter().zip(chain_b.hashes.iter()).enumerate() {
        assert_ne!(a, b, "block {i} must differ across distinct audio payloads");
    }
}

#[test]
fn hybrid_ssm_detection_composes_with_apc_gate() {
    // Sanity check that the hybrid-SSM detection produces the values we
    // expect when integrated with APC config decisions.
    use serde_json::json;

    // jamba => hybrid hit, APC must be auto-disabled.
    let cfg = json!({"model_type": "jamba"});
    assert!(detect_hybrid_ssm(&cfg).is_some());

    // qwen3 (non-hybrid) => no hit, APC stays at operator-requested state.
    let cfg = json!({"model_type": "qwen3"});
    assert!(detect_hybrid_ssm(&cfg).is_none());

    // VLM with text_config.model_type=mamba2 (a hybrid wrapped inside a
    // VLM config) => hit on the nested path.
    let cfg = json!({
        "model_type": "internvl",
        "text_config": {"model_type": "mamba2"},
    });
    assert!(detect_hybrid_ssm(&cfg).is_some());
}

// ---------------------------------------------------------------------------
// End-to-end PromptCacheStore integration with APC enabled.
//
// These tests exercise the full data path the reviewer flagged as missing:
//
//   PromptCacheStore::insert  ->  block-hash chain attached to entry
//   PromptCacheStore::lookup_longest_prefix  ->  block-hash discriminator
//   /v1/cache/stats           ->  apc_active_entries / total_blocks_stored
//
// We use CacheEntry::new_for_test (zero-tensor detached set) so we don't need
// to load a real model — the store's accounting and lookup mechanics don't
// depend on the underlying tensors.
// ---------------------------------------------------------------------------

const BLOCK: usize = 16;
const APC_ON_MIN_PREFIX: usize = 4;

fn apc_on_config() -> PromptCacheConfig {
    let apc = ApcConfig {
        enabled: true,
        block_size: BLOCK,
        num_blocks: None,
        hash: ApcHashAlgo::Sha256,
    };
    PromptCacheConfig::new(
        true,
        1 << 20,
        32,
        Duration::from_secs(3600),
        APC_ON_MIN_PREFIX,
    )
    .with_apc(apc)
}

fn apc_off_config() -> PromptCacheConfig {
    PromptCacheConfig::new(
        true,
        1 << 20,
        32,
        Duration::from_secs(3600),
        APC_ON_MIN_PREFIX,
    )
}

// Regression: a request that is a STRICT PREFIX of (shorter than) a
// longer stored entry. Donate-back stores `[prompt + generated]`, so a later
// request carrying only `[prompt]` is shorter than every stored entry. mlx-serve
// reuses the shared prefix (95%+); mlxcel was observed returning cached=0 even
// for a byte-identical resent prompt. The matching logic is fully harness-side,
// so this must be unit-reproducible with no model.
#[test]
fn apc_on_partial_hits_when_request_is_strict_prefix_of_longer_entry() {
    let store = PromptCacheStore::with_config(apc_on_config());

    // Stored entry = prompt(48 tokens) + generated tail(16 tokens) = 64 tokens.
    let prompt: Vec<i32> = (0..48).collect();
    let mut stored = prompt.clone();
    stored.extend(1000..1016);
    let mm = multimodal_digest_from_vecs(&[], &[]);

    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, mm, &stored),
            CacheEntry::new_for_test(stored.clone(), 1024),
        )
        .expect("insert stored entry");

    // Later request is just the prompt (shorter, an exact prefix of `stored`).
    let req_key = PromptCacheKey::new_full("model", None, "tpl", None, mm, &prompt);
    let hit = store.lookup_longest_prefix(&req_key, &prompt);

    let (_, matched) = hit.expect(
        "APC on: a request that is a strict prefix of a longer stored entry must \
         partial-match the shared prefix (regression: returned cached=0)",
    );
    // prompt is 48 tokens = 3 full 16-token blocks; all three match `stored`.
    assert_eq!(
        matched, 48,
        "expected the full 48-token shared prefix to be reused"
    );
}

#[test]
fn apc_off_misses_when_request_is_strict_prefix_of_longer_entry() {
    // Documents the legacy whole-entry-contained gate: with APC OFF the same
    // shape returns no match, because the stored entry is longer than the
    // request. This is the behavior APC is supposed to rescue.
    let store = PromptCacheStore::with_config(apc_off_config());

    let prompt: Vec<i32> = (0..48).collect();
    let mut stored = prompt.clone();
    stored.extend(1000..1016);
    let mm = multimodal_digest_from_vecs(&[], &[]);

    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, mm, &stored),
            CacheEntry::new_for_test(stored.clone(), 1024),
        )
        .expect("insert stored entry");

    let req_key = PromptCacheKey::new_full("model", None, "tpl", None, mm, &prompt);
    assert!(
        store.lookup_longest_prefix(&req_key, &prompt).is_none(),
        "APC off: a shorter request cannot whole-entry-match a longer stored entry"
    );
}

#[test]
fn apc_stores_independent_entries_for_same_tokens_different_images() {
    // The headline regression: two requests with identical tokens but
    // different image bytes must end up as two independent entries with
    // distinct block-hash chains. Lookup-time discrimination then lands
    // each request on its own entry.
    let cfg = apc_on_config();
    let store = PromptCacheStore::with_config(cfg.clone());

    let tokens: Vec<i32> = (0..32).collect();
    let img_a: Vec<Vec<u8>> = vec![b"PNG-bytes-A".to_vec()];
    let img_b: Vec<Vec<u8>> = vec![b"PNG-bytes-B".to_vec()];
    let mm_a = multimodal_digest_from_vecs(&img_a, &[]);
    let mm_b = multimodal_digest_from_vecs(&img_b, &[]);
    assert_ne!(mm_a, mm_b);

    let key_a = PromptCacheKey::new_full("model", None, "tpl", None, mm_a, &tokens);
    let key_b = PromptCacheKey::new_full("model", None, "tpl", None, mm_b, &tokens);

    let entry_a = CacheEntry::new_for_test(tokens.clone(), 1024);
    let entry_b = CacheEntry::new_for_test(tokens.clone(), 1024);
    store.insert(&key_a, entry_a).expect("insert A");
    store.insert(&key_b, entry_b).expect("insert B");

    // Two distinct entries.
    assert_eq!(store.len(), 2, "different mm_digests -> two entries");

    // Bucket digests differ (mm_digest is part of PromptCacheKey::digest()).
    assert_ne!(key_a.digest(), key_b.digest());

    // Lookup with T1+I1 hits the I1 entry.
    let (hit_a, matched_a) = store
        .lookup_longest_prefix(&key_a, &tokens)
        .expect("lookup A hits");
    assert_eq!(matched_a, tokens.len());
    assert_eq!(hit_a.tokens, tokens);
    let chain_a = hit_a
        .apc_block_hashes()
        .expect("APC chain attached on insert");
    let expected_chain_a =
        BlockHashChain::compute_with_mm(&tokens, BLOCK, ApcHashAlgo::Sha256, &mm_a);
    assert_eq!(chain_a, expected_chain_a.hashes.as_slice());

    // Lookup with T1+I2 hits the I2 entry, NOT the I1 entry.
    let (hit_b, matched_b) = store
        .lookup_longest_prefix(&key_b, &tokens)
        .expect("lookup B hits");
    assert_eq!(matched_b, tokens.len());
    let chain_b = hit_b
        .apc_block_hashes()
        .expect("APC chain attached on insert");
    let expected_chain_b =
        BlockHashChain::compute_with_mm(&tokens, BLOCK, ApcHashAlgo::Sha256, &mm_b);
    assert_eq!(chain_b, expected_chain_b.hashes.as_slice());

    // Cross-check: chains differ across the two entries.
    assert_ne!(chain_a, chain_b);
}

#[test]
fn apc_stats_reflect_block_chain_after_inserts() {
    // /v1/cache/stats must report apc_active_entries: 2 and
    // total_blocks_stored: 2 * num_blocks = 4 after two 32-token entries
    // are inserted with APC on.
    let cfg = apc_on_config();
    let store = PromptCacheStore::with_config(cfg.clone());

    let tokens: Vec<i32> = (0..32).collect();
    let img_a: Vec<Vec<u8>> = vec![b"image-A".to_vec()];
    let img_b: Vec<Vec<u8>> = vec![b"image-B".to_vec()];
    let mm_a = multimodal_digest_from_vecs(&img_a, &[]);
    let mm_b = multimodal_digest_from_vecs(&img_b, &[]);

    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, mm_a, &tokens),
            CacheEntry::new_for_test(tokens.clone(), 1024),
        )
        .expect("insert A");
    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, mm_b, &tokens),
            CacheEntry::new_for_test(tokens.clone(), 1024),
        )
        .expect("insert B");

    let resp = build_stats_response(
        Some(&store),
        &cfg,
        crate::server::routes::cache::PagedBlockStats::default(),
        crate::server::routes::cache::RejectReasonStats::default(),
        crate::server::routes::cache::WarmupStats::default(),
        "fp16".to_string(),
    );
    assert!(resp.enabled);
    assert!(resp.apc_enabled);
    assert_eq!(resp.entries, 2);
    assert_eq!(resp.apc_active_entries, 2);
    // Each entry covers 32 tokens at block_size=16 -> 2 blocks per entry.
    assert_eq!(resp.total_blocks_stored, 4);
    // The two entries diverge from the very first block (mm_digest folds in)
    // so all four block hashes are distinct.
    assert_eq!(resp.unique_block_hashes, 4);
}

#[test]
fn apc_disabled_flow_still_works_but_apc_active_entries_is_zero() {
    // Same insert + lookup flow but with APC disabled. The whole-prefix
    // mm_digest path must still keep the two entries independent and the
    // stats endpoint must report 0 APC-related counters.
    let cfg = apc_off_config();
    let store = PromptCacheStore::with_config(cfg.clone());

    let tokens: Vec<i32> = (0..32).collect();
    let img_a: Vec<Vec<u8>> = vec![b"image-A".to_vec()];
    let img_b: Vec<Vec<u8>> = vec![b"image-B".to_vec()];
    let mm_a = multimodal_digest_from_vecs(&img_a, &[]);
    let mm_b = multimodal_digest_from_vecs(&img_b, &[]);
    let key_a = PromptCacheKey::new_full("model", None, "tpl", None, mm_a, &tokens);
    let key_b = PromptCacheKey::new_full("model", None, "tpl", None, mm_b, &tokens);

    store
        .insert(&key_a, CacheEntry::new_for_test(tokens.clone(), 1024))
        .expect("insert A");
    store
        .insert(&key_b, CacheEntry::new_for_test(tokens.clone(), 1024))
        .expect("insert B");

    // Same isolation guarantee from the existing whole-prefix mm_digest
    // path: two entries, each lookup hits its own entry, no APC chain.
    assert_eq!(store.len(), 2);
    let (hit_a, _) = store
        .lookup_longest_prefix(&key_a, &tokens)
        .expect("lookup A hits");
    assert!(hit_a.apc_block_hashes().is_none(), "APC off -> no chain");
    let (hit_b, _) = store
        .lookup_longest_prefix(&key_b, &tokens)
        .expect("lookup B hits");
    assert!(hit_b.apc_block_hashes().is_none(), "APC off -> no chain");

    let resp = build_stats_response(
        Some(&store),
        &cfg,
        crate::server::routes::cache::PagedBlockStats::default(),
        crate::server::routes::cache::RejectReasonStats::default(),
        crate::server::routes::cache::WarmupStats::default(),
        "fp16".to_string(),
    );
    assert!(resp.enabled);
    assert!(!resp.apc_enabled);
    assert_eq!(resp.entries, 2);
    assert_eq!(resp.apc_active_entries, 0);
    assert_eq!(resp.total_blocks_stored, 0);
    assert_eq!(resp.unique_block_hashes, 0);
}

#[test]
fn apc_chain_is_recomputable_from_entry_tokens_and_request_mm_digest() {
    // Round-trip property: after a successful insert with APC on, the
    // recovered chain on the entry must equal a fresh chain computed from
    // the entry's tokens and the request's mm_digest. This is what the
    // lookup-time discriminator relies on for safety.
    let cfg = apc_on_config();
    let store = PromptCacheStore::with_config(cfg);
    let tokens: Vec<i32> = (0..48).collect();
    let img: Vec<Vec<u8>> = vec![b"only-image".to_vec()];
    let mm = multimodal_digest_from_vecs(&img, &[]);
    let key = PromptCacheKey::new_full("model", None, "tpl", None, mm, &tokens);

    store
        .insert(&key, CacheEntry::new_for_test(tokens.clone(), 1024))
        .expect("insert");

    let (hit, _) = store.lookup_longest_prefix(&key, &tokens).expect("hit");
    let stored = hit.apc_block_hashes().expect("APC chain stored");
    let recomputed = BlockHashChain::compute_with_mm(&tokens, BLOCK, ApcHashAlgo::Sha256, &mm);
    assert_eq!(stored, recomputed.hashes.as_slice());
    // 48 tokens / 16 = 3 full blocks; chain length matches.
    assert_eq!(stored.len(), 3);
}

/// #3341 turns APC off for Qwen3.5, Granite 4.0-H, Falcon-H1 and PLaMo 2.
/// Their recurrent state is restored through whole snapshots and #3047
/// turn-boundary checkpoints, so those must not depend on the APC flag: the
/// same history yields the same checkpoint hit with APC on and off.
#[test]
fn state_checkpoints_do_not_depend_on_apc() {
    use crate::server::prompt_cache::entry::{ModelSnapshotEntry, SnapshotOrigin};
    use crate::server::prompt_cache::lineage::SnapshotLineage;
    use crate::server::prompt_cache::store::SnapshotLookupOutcome;

    let run = |apc_on: bool| {
        let config = PromptCacheConfig::new(true, 1 << 20, 64, Duration::from_secs(3600), 4)
            .with_snapshot_limits(1 << 20, 64, Duration::from_secs(3600))
            .with_state_checkpoint_capacity_bytes(1 << 20)
            .with_apc(ApcConfig {
                enabled: apc_on,
                block_size: 4,
                ..ApcConfig::default()
            });
        assert_eq!(config.apc_enabled(), apc_on);
        let store = PromptCacheStore::with_config(config);
        fn key(t: &[i32]) -> PromptCacheKey<'_> {
            PromptCacheKey::new_full("m", None, "tpl", Some("s"), MultimodalDigest::empty(), t)
        }
        let mut lineage = SnapshotLineage::default();
        for turn in 1..=4usize {
            let tokens: Vec<i32> = (0..(10 * turn) as i32).collect();
            lineage = lineage.extended(10 * turn, turn as u64);
            let entry = |bytes| {
                ModelSnapshotEntry::new_for_test(tokens.clone(), "qwen3_5", bytes)
                    .with_origin(SnapshotOrigin::Boundary)
                    .with_lineage(lineage.clone())
            };
            store.insert_snapshot(&key(&tokens), entry(10_000)).unwrap();
            store
                .insert_state_checkpoint(&key(&tokens), entry(100))
                .unwrap();
        }
        // Edit the history after turn 2: only its checkpoint can serve.
        let mut edited: Vec<i32> = (0..45).collect();
        edited[22..].iter_mut().for_each(|t| *t += 1000);
        match store.lookup_snapshot_outcome(&key(&edited), &edited, |_, _| false) {
            SnapshotLookupOutcome::CheckpointHit { matched_len, .. } => matched_len,
            other => panic!("apc {apc_on}: expected a checkpoint hit, got {other:?}"),
        }
    };
    assert_eq!(run(false), 20);
    assert_eq!(run(true), run(false));
}

// Issue #3909: a stored entry whose length is not a multiple of the APC block
// size must still match in full when the request extends it, because the
// stored chain's partial tail block can be verified like any other block.
// Before the fix the match floored to 32 of 35, and the multimodal
// whole-entry rule (#124) then declined every such entry.
#[test]
fn apc_whole_entry_match_covers_non_aligned_entry_tail() {
    let store = PromptCacheStore::with_config(apc_on_config());
    let mm = multimodal_digest_from_vecs(&[], &[]);

    let stored: Vec<i32> = (0..35).collect();
    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, mm, &stored),
            CacheEntry::new_for_test(stored.clone(), 1024),
        )
        .expect("insert stored entry");

    let mut extends = stored.clone();
    extends.extend(500..505);
    assert_eq!(extends.len(), 40);
    let key = PromptCacheKey::new_full("model", None, "tpl", None, mm, &extends);
    let (entry, matched) = store
        .lookup_longest_prefix(&key, &extends)
        .expect("a request extending the entry must hit");
    assert_eq!(entry.tokens.len(), 35);
    assert_eq!(
        matched, 35,
        "the verified partial tail block must lift the match to the whole entry"
    );

    // Last entry token differs: the tail block diverges, so the match stays
    // floored at the last agreeing full block.
    let mut diverges = extends.clone();
    diverges[34] = 9_999;
    let key = PromptCacheKey::new_full("model", None, "tpl", None, mm, &diverges);
    let (_, matched) = store
        .lookup_longest_prefix(&key, &diverges)
        .expect("the shared full blocks still hit");
    assert_eq!(
        matched, 32,
        "a diverging tail keeps the block-floored match"
    );
}

// Issue #3909: the tail block hash folds in the multimodal digest, so a
// request with the same tokens but a different image cannot borrow the
// whole-entry extension (it misses at the bucket level or at block 0).
#[test]
fn apc_whole_entry_tail_check_respects_multimodal_digest() {
    let store = PromptCacheStore::with_config(apc_on_config());
    let image_a = multimodal_digest(&[b"image-a"], &[]);
    let image_b = multimodal_digest(&[b"image-b"], &[]);

    let stored: Vec<i32> = (0..35).collect();
    store
        .insert(
            &PromptCacheKey::new_full("model", None, "tpl", None, image_a, &stored),
            CacheEntry::new_for_test(stored.clone(), 1024),
        )
        .expect("insert stored entry");

    let mut request = stored.clone();
    request.extend(500..505);
    let key_a = PromptCacheKey::new_full("model", None, "tpl", None, image_a, &request);
    let (_, matched) = store
        .lookup_longest_prefix(&key_a, &request)
        .expect("same image hits");
    assert_eq!(matched, 35);

    let key_b = PromptCacheKey::new_full("model", None, "tpl", None, image_b, &request);
    let matched_b = store
        .lookup_longest_prefix(&key_b, &request)
        .map(|(_, m)| m)
        .unwrap_or(0);
    assert_eq!(matched_b, 0, "a different image must not match any block");
}
