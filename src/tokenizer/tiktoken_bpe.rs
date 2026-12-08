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

//! Rank-based byte-pair merging for the tiktoken backend.
//!
//! The merge order is the one tiktoken defines: start from single bytes, then
//! repeatedly merge the adjacent pair whose concatenation has the lowest rank,
//! the leftmost such pair on a tie, until no adjacent concatenation is in the
//! vocabulary. Parts that are not vocabulary entries at the end are dropped.
//!
//! The previous implementation rescanned every adjacent pair per merge and
//! allocated a fresh `Vec` per pair, which is quadratic in the byte length of
//! one pre-tokenized piece. Qwen4 pre-tokenizes with no chunk bound (as the
//! reference does), so one long run of punctuation or emoji in a chat message
//! is a single piece and used to pin a CPU for minutes to hours. This version
//! keeps a doubly linked list of part boundaries and a min-heap of candidate
//! pairs keyed by `(rank, left start offset)`, so it performs the same merges
//! in the same order in `O(n log n)` hash lookups. Offsets are `u32` for any
//! piece under 4 GiB, so a heap entry is 12 bytes rather than 24 and the
//! transient memory of a long piece is roughly halved.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// BPE-encode one pre-tokenized piece against `encoder` (bytes to rank).
///
/// Used by: HunYuan, Kimi K3, Qwen4 (every `TiktokenTokenizer` family, via
/// `TiktokenTokenizer::bpe_encode`).
///
/// Offsets are `u32` for every piece shorter than 4 GiB and `usize` above
/// that (see [`bpe_merge_with`]); both run the same algorithm.
///
/// Parts are identified by their start byte offset. `next[s]` is the start of
/// the part after the one starting at `s` (or `n` for the last part), and
/// `prev[s]` the start of the part before it. A heap entry
/// `(rank, left, right_end)` names the pair spanning `piece[left..right_end]`;
/// it is stale once the part at `left` was absorbed into its left neighbour or
/// either part of the pair grew, which the pop checks by requiring that `left`
/// is still a part start and that the part after it still ends at
/// `right_end`. Because byte offsets order parts left to right, the smallest
/// valid `(rank, left)` is exactly the leftmost minimum-rank pair the linear
/// scan picks.
pub(super) fn bpe_merge(encoder: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Vec<u32> {
    // `u32` offsets need `n` itself and the `prev` sentinel `u32::MAX` to be
    // distinct representable values, so the strict bound keeps `u32::MAX`
    // free. Pieces that large (4 GiB) fall back to `usize` offsets.
    if piece.len() < u32::MAX as usize {
        bpe_merge_with::<u32>(encoder, piece)
    } else {
        bpe_merge_with::<usize>(encoder, piece)
    }
}

/// A part-boundary byte offset inside one piece. `NONE` is the "no previous
/// part" sentinel and never a valid offset.
trait Offset: Copy + Ord {
    const NONE: Self;
    fn from_usize(value: usize) -> Self;
    fn to_usize(self) -> usize;
}

impl Offset for u32 {
    const NONE: Self = u32::MAX;
    #[inline]
    fn from_usize(value: usize) -> Self {
        // Callers only instantiate `u32` when `n < u32::MAX`, and every offset
        // is at most `n`.
        debug_assert!(value < u32::MAX as usize);
        value as u32
    }
    #[inline]
    fn to_usize(self) -> usize {
        self as usize
    }
}

impl Offset for usize {
    const NONE: Self = usize::MAX;
    #[inline]
    fn from_usize(value: usize) -> Self {
        value
    }
    #[inline]
    fn to_usize(self) -> usize {
        self
    }
}

/// One candidate pair: `(rank, left start, right end)`. With `u32` offsets
/// this is 12 bytes, half of the `usize` layout, which bounds the transient
/// memory of a long piece (the heap holds up to about `3n` entries).
type HeapEntry<O> = Reverse<(u32, O, O)>;

/// The merge itself, generic over the offset width. One copy of the
/// algorithm serves both [`Offset`] instances.
fn bpe_merge_with<O: Offset>(encoder: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Vec<u32> {
    let n = piece.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return encoder.get(piece).map(|&id| vec![id]).unwrap_or_default();
    }

    // `u32::MAX` never wins the reference scan (it compares with a strict
    // `<` against an initial `u32::MAX`), so it is treated as "not mergeable".
    let rank_of = |a: usize, b: usize| -> Option<u32> {
        encoder
            .get(&piece[a..b])
            .copied()
            .filter(|&rank| rank != u32::MAX)
    };
    let at = O::from_usize;

    let mut next: Vec<O> = (1..=n).map(at).collect();
    let mut prev: Vec<O> = std::iter::once(O::NONE).chain((0..n - 1).map(at)).collect();
    let mut alive = vec![true; n];

    let mut heap: BinaryHeap<HeapEntry<O>> = BinaryHeap::with_capacity(n);
    for left in 0..n - 1 {
        if let Some(rank) = rank_of(left, left + 2) {
            heap.push(Reverse((rank, at(left), at(left + 2))));
        }
    }

    while let Some(Reverse((_, left, right_end))) = heap.pop() {
        let (left, right_end) = (left.to_usize(), right_end.to_usize());
        if !alive[left] {
            continue;
        }
        let right = next[left].to_usize();
        if right >= n || next[right].to_usize() != right_end {
            continue;
        }

        // Merge `right` into `left`.
        alive[right] = false;
        next[left] = at(right_end);
        if right_end < n {
            prev[right_end] = at(left);
        }

        // The merged part forms new pairs with both neighbours.
        let before = prev[left];
        if before != O::NONE
            && let Some(rank) = rank_of(before.to_usize(), right_end)
        {
            heap.push(Reverse((rank, before, at(right_end))));
        }
        if right_end < n {
            let after_end = next[right_end];
            if let Some(rank) = rank_of(left, after_end.to_usize()) {
                heap.push(Reverse((rank, at(left), after_end)));
            }
        }
    }

    let mut ids = Vec::new();
    let mut start = 0;
    while start < n {
        let end = next[start].to_usize();
        if let Some(&id) = encoder.get(&piece[start..end]) {
            ids.push(id);
        }
        start = end;
    }
    ids
}

/// The original quadratic merge loop, kept as the differential oracle for
/// [`bpe_merge`].
#[cfg(test)]
pub(super) fn bpe_merge_oracle(encoder: &HashMap<Vec<u8>, u32>, piece: &[u8]) -> Vec<u32> {
    if piece.is_empty() {
        return vec![];
    }
    if piece.len() == 1 {
        return encoder.get(piece).map(|&id| vec![id]).unwrap_or_default();
    }
    let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
    loop {
        if parts.len() < 2 {
            break;
        }
        let mut min_rank = u32::MAX;
        let mut min_idx = usize::MAX;
        for i in 0..parts.len() - 1 {
            let mut merged = parts[i].clone();
            merged.extend_from_slice(&parts[i + 1]);
            if let Some(&rank) = encoder.get(&merged)
                && rank < min_rank
            {
                min_rank = rank;
                min_idx = i;
            }
        }
        if min_idx == usize::MAX {
            break;
        }
        let mut merged = parts[min_idx].clone();
        merged.extend_from_slice(&parts[min_idx + 1]);
        parts[min_idx] = merged;
        parts.remove(min_idx + 1);
    }
    parts
        .iter()
        .filter_map(|p| encoder.get(p.as_slice()).copied())
        .collect()
}

#[cfg(test)]
#[path = "tiktoken_bpe_tests.rs"]
mod tests;
