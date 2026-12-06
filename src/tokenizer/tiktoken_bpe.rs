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
//! in the same order in `O(n log n)` hash lookups.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// A part start offset in `bpe_merge`'s heap, narrow enough that a heap entry
/// stays 12 bytes instead of 24.
///
/// The heap holds up to about three entries per part, so on a long piece the
/// 24-byte `usize` form is the dominant allocation. `u32` covers every piece
/// shorter than `u32::MAX`, which is every piece in practice; `usize` remains
/// for the pieces that are not.
trait Offset: Copy + Ord {
    fn from_usize(value: usize) -> Self;
    fn to_usize(self) -> usize;
}

impl Offset for u32 {
    fn from_usize(value: usize) -> Self {
        // Callers select this instance only when `n < u32::MAX as usize`, so
        // every offset fits.
        value as u32
    }

    fn to_usize(self) -> usize {
        self as usize
    }
}

impl Offset for usize {
    fn from_usize(value: usize) -> Self {
        value
    }

    fn to_usize(self) -> usize {
        self
    }
}

/// One pending pair: rank plus the start offsets of both parts.
type HeapEntry<O> = Reverse<(u32, O, O)>;

/// BPE-encode one pre-tokenized piece against `encoder` (bytes to rank).
///
/// Used by: HunYuan, Kimi K3, Qwen4 (every `TiktokenTokenizer` family, via
/// `TiktokenTokenizer::bpe_encode`).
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
    // Offsets are stored as `u32` whenever the piece is short enough that
    // `u32::MAX` can stay free as the `prev` sentinel.
    if piece.len() < u32::MAX as usize {
        bpe_merge_with::<u32>(encoder, piece)
    } else {
        bpe_merge_with::<usize>(encoder, piece)
    }
}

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

    let mut next: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
    let mut alive = vec![true; n];

    let mut heap: BinaryHeap<HeapEntry<O>> = BinaryHeap::with_capacity(n);
    for left in 0..n - 1 {
        if let Some(rank) = rank_of(left, left + 2) {
            heap.push(Reverse((
                rank,
                O::from_usize(left),
                O::from_usize(left + 2),
            )));
        }
    }

    while let Some(Reverse((_, left, right_end))) = heap.pop() {
        let (left, right_end) = (left.to_usize(), right_end.to_usize());
        if !alive[left] {
            continue;
        }
        let right = next[left];
        if right >= n || next[right] != right_end {
            continue;
        }

        // Merge `right` into `left`.
        alive[right] = false;
        next[left] = right_end;
        if right_end < n {
            prev[right_end] = left;
        }

        // The merged part forms new pairs with both neighbours.
        let before = prev[left];
        if before != usize::MAX
            && let Some(rank) = rank_of(before, right_end)
        {
            heap.push(Reverse((
                rank,
                O::from_usize(before),
                O::from_usize(right_end),
            )));
        }
        if right_end < n {
            let after_end = next[right_end];
            if let Some(rank) = rank_of(left, after_end) {
                heap.push(Reverse((
                    rank,
                    O::from_usize(left),
                    O::from_usize(after_end),
                )));
            }
        }
    }

    let mut ids = Vec::new();
    let mut start = 0;
    while start < n {
        let end = next[start];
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
