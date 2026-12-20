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

//! Automatic Prefix Caching (APC) — request-path helpers used by
//! [`super::store::PromptCacheStore`].
//!
//! The store delegates two pieces of APC-specific logic here so its main file
//! stays focused on locking + LRU bookkeeping:
//!
//! - [`apc_consistent_prefix_len`]: at lookup time, recompute the request's
//!   block-hash chain on the fly and clamp the matched-prefix length to the
//!   last block boundary where both the request and the candidate entry's
//!   stored chain agree. This is the core safety property of APC — a
//!   candidate is never adopted past a divergence.
//! - [`ApcStoreStats`]: a small struct carrying the three aggregate counters
//!   the `/v1/cache/stats` route surfaces (total blocks, unique blocks,
//!   active entries).
//!
//! Both helpers are no-ops when the store has APC disabled — they are only
//! invoked from the APC-on branch in `lookup_longest_prefix` and `apc_stats`.

use super::block_hash::{ApcBlockHash, ApcHashAlgo, BlockHashChain, hash_block};

/// Compute the number of leading tokens of the request that agree with the
/// candidate entry's stored block-hash chain at block granularity.
///
/// The function recomputes the request's block hashes for the first
/// `floor(matched_len / block_size)` blocks using the same `block_size`,
/// `algo`, and `extra_hash` that produced the candidate's chain. Because the
/// chain is constructed as a Merkle-DAG (each block's hash feeds the next as
/// `parent`), a divergence at block `k` invalidates every block from `k`
/// onward — so the function returns `k * block_size`, the last block boundary
/// where both chains agreed.
///
/// The return value is always a multiple of `block_size`, never a
/// pass-through of the raw input `matched_len`, even when every covered
/// block agrees: the result is `consistent_blocks * block_size`, where
/// `consistent_blocks` is capped by the blocks covered by `matched_len`
/// (`floor(matched_len / block_size)`), by the candidate chain's length,
/// and by the request's own recomputed chain length. An already
/// block-aligned `matched_len` comes back numerically equal only because
/// the arithmetic lines up, not because it was preserved. Any tokens past
/// the last agreeing block boundary are dropped, including a
/// non-block-aligned tail of `matched_len`. This flooring is deliberate and
/// should not be "fixed" to pass `matched_len` through unchanged.
///
/// `matched_len` smaller than `block_size` short-circuits to `0` because no
/// full block can be verified without `block_size` tokens of agreement.
///
/// `seed` is the request's first-block parent ([`ApcBlockHash::ZERO`] when
/// unsalted, the `cache_salt` seed otherwise, issue #4106), so a candidate
/// chained under another seed disagrees from block 0.
pub(super) fn apc_consistent_prefix_len(
    request_tokens: &[i32],
    candidate_hashes: &[ApcBlockHash],
    block_size: usize,
    algo: ApcHashAlgo,
    extra_hash: &[u8; 32],
    seed: ApcBlockHash,
    matched_len: usize,
) -> usize {
    if block_size == 0 || matched_len < block_size {
        // No full block of agreement to verify — be conservative and report
        // zero matched tokens. The caller will treat this as a miss.
        return 0;
    }
    let coverable_blocks = matched_len / block_size;
    if coverable_blocks == 0 {
        return 0;
    }
    let coverable_blocks = coverable_blocks.min(candidate_hashes.len());
    if coverable_blocks == 0 {
        return 0;
    }
    let cap_tokens = (coverable_blocks * block_size).min(request_tokens.len());
    let request_chain = BlockHashChain::compute_seeded(
        &request_tokens[..cap_tokens],
        block_size,
        algo,
        extra_hash,
        seed,
    );

    let upper = coverable_blocks.min(request_chain.hashes.len());
    let consistent_blocks = request_chain
        .hashes
        .iter()
        .zip(candidate_hashes.iter())
        .take(upper)
        .take_while(|(req, cand)| req == cand)
        .count();
    consistent_blocks * block_size
}

/// Extend a block-floored APC match to the whole candidate entry when the
/// entry's partial tail block also agrees (issue #3909).
///
/// [`apc_consistent_prefix_len`] floors to a block boundary, so an entry
/// whose length is not a multiple of `block_size` can never be matched in
/// full, and callers that only accept whole-entry matches (multimodal
/// requests, #124) always decline it. The stored chain already hashes the
/// partial tail block, so the tail can be verified the same way as a full
/// block: hash the request's `tokens[full_blocks * block_size..entry_len]`
/// with the last full block's hash as parent and compare it with the
/// entry's last hash.
///
/// Returns `entry_len` when all of these hold, otherwise `floored`
/// unchanged:
/// - `entry_len` is not block-aligned (an aligned entry is already covered
///   by `floored`);
/// - the trie match (`trie_matched`) covers the whole entry and the request
///   holds at least `entry_len` tokens;
/// - `floored` equals the entry's full-block length, i.e. every full block
///   agreed;
/// - the candidate chain has exactly one hash per (full or partial) block of
///   the entry, so its last hash is the tail block's;
/// - the recomputed tail hash equals that last hash.
///
/// An entry shorter than one block has no full block to inherit from, so its
/// tail block's parent is `seed` itself, as it was when the chain was built.
#[allow(clippy::too_many_arguments)]
pub(super) fn apc_whole_entry_prefix_len(
    request_tokens: &[i32],
    entry_len: usize,
    candidate_hashes: &[ApcBlockHash],
    block_size: usize,
    algo: ApcHashAlgo,
    extra_hash: &[u8; 32],
    seed: ApcBlockHash,
    trie_matched: usize,
    floored: usize,
) -> usize {
    if block_size == 0
        || entry_len.is_multiple_of(block_size)
        || trie_matched < entry_len
        || request_tokens.len() < entry_len
    {
        return floored;
    }
    let full_blocks = entry_len / block_size;
    if floored != full_blocks * block_size || candidate_hashes.len() != full_blocks + 1 {
        return floored;
    }
    let parent = match full_blocks.checked_sub(1) {
        Some(last_full) => candidate_hashes[last_full],
        None => seed,
    };
    let tail = hash_block(
        algo,
        parent.as_bytes(),
        &request_tokens[full_blocks * block_size..entry_len],
        extra_hash,
    );
    if tail == candidate_hashes[full_blocks] {
        entry_len
    } else {
        floored
    }
}

/// Aggregate APC-specific statistics gathered by walking every live entry.
///
/// Returned as a flat triple so callers (notably the `/v1/cache/stats`
/// handler) can consume it without reaching into the store's internal
/// types. When APC is disabled or no entries carry a chain, every field is
/// zero — operators can rely on a stable zero-payload shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ApcStoreStats {
    /// Total number of block hashes recorded across all entries that have an
    /// APC chain. Effectively `sum(entry.apc_block_hashes.len())` over
    /// APC-active entries.
    pub total_blocks_stored: usize,
    /// Number of distinct `ApcBlockHash` values across all entries — a
    /// measure of dedup potential. `total_blocks_stored - unique_block_hashes`
    /// approximates the count of cross-entry block reuse opportunities.
    pub unique_block_hashes: usize,
    /// Number of entries that carry a populated APC block-hash chain. When
    /// APC is disabled at the store level, this is `0`.
    pub apc_active_entries: usize,
}

#[cfg(test)]
#[path = "apc_lookup_tests.rs"]
mod tests;
