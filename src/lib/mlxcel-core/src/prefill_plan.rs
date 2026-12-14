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

//! One description of how a prompt is prefilled (ADR 0007, issue #2170).
//!
//! The CLI generator and the server scheduler used to decide chunking, tile
//! padding and the trailing pad trim each on their own, with different
//! defaults. A [`PrefillPlan`] now makes every one of those decisions once,
//! from the prompt geometry and the model's capabilities, and the prefill
//! sites only execute its pieces: build the (padded) input for a piece, run
//! the forward, trim the pad positions the piece says it wrote. Both front
//! ends therefore partition the same input the same way, and a prompt-cache
//! hit that adopts a prefix ending on one of the plan's split points forwards
//! exactly the pieces a cold prefill of the same prompt would have forwarded
//! after that point.
//!
//! The partition, in order:
//!
//! 1. The adopted prefix `[0..adopted)` is never forwarded.
//! 2. Each snapshot boundary strictly inside the remaining span (a
//!    [`PrefillSplits`]: the history boundary, a chat prompt's rendering
//!    without its generation prompt, and optionally the system-prompt root
//!    and the periodic checkpoints before it) ends an unpadded piece: the
//!    snapshot the prompt cache stores there must describe exactly the keyed
//!    tokens, and several snapshot families cannot rewind pad positions out
//!    of their recurrent state. When chunking applies, the segment before a
//!    boundary is itself cut into unpadded pieces of at most `chunk` tokens,
//!    so a long chat prompt keeps the chunked prefill's peak (#3045). The
//!    Gemma 4 MTP burst mirrors this partition through
//!    [`PrefillPlan::ranges`].
//! 3. What remains is cut into pieces of at most `chunk` tokens, starting at
//!    the last boundary (or at the adopted offset), when chunking applies: a
//!    non-zero chunk, a model that supports a multi-call prefill, token input
//!    rather than pre-merged embeddings, and more remaining tokens than one
//!    chunk. Otherwise the remainder is one piece. Under a [`PrefillChunk`]
//!    that merges its short tail (the adaptive default on Metal, #3052), a
//!    trailing piece under half a chunk is not cut off: it stays part of the
//!    piece before it, so 4548 tokens are `2048 + 2500` and not
//!    `2048 + 2048 + 452`. Snapshot segments (2) are never rebalanced.
//! 4. A piece is padded to the Neural Accelerator tile when alignment is on,
//!    the model supports padded prefill, and the input can be padded (tokens
//!    always; embedding input only where the executor extends the embedding
//!    rows). A piece ending at a snapshot boundary is never padded.
//!
//! The direct engine uses [`prefill_chunk_len`]. The server uses
//! [`PrefillChunkPolicy`]: the larger default while no other sequence is
//! decoding and a smaller chunk while a decode batch is live. An explicit
//! `--prefill-chunk-size` or `MLXCEL_PREFILL_CHUNK` pins both states, and a
//! pinned size keeps the plain split. Every site takes its chunk as a
//! [`PrefillChunk`], which carries the merge decision next to the size, so
//! the speculative mirrors of the classic partition cannot diverge from it.

use std::ops::Range;

use crate::utils::align_to_na_tile;

/// Default prefill chunk for every path, matching upstream mlx-lm/mlx-vlm's
/// `DEFAULT_PREFILL_STEP_SIZE` (issue #674) and the ADR 0007 "Prefill chunk"
/// row: TTFT at an 8192-token prompt was 8 to 29 percent higher at 512 on
/// both paths and both measured models.
pub const DEFAULT_PREFILL_CHUNK: usize = 2048;

/// Prefill chunk used while at least one other sequence is decoding.
///
/// PR #2226 measured this value at less than half the live-stream ITL p95 of
/// 2048 while admitting an 8192-token prompt. The larger default remains the
/// faster time-to-first-token choice when no decode stream needs protection.
pub const CONTENDED_PREFILL_CHUNK: usize = 512;

/// Server prefill chunk sizes for idle and decode-contended scheduler ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillChunkPolicy {
    /// Chunk used when no other sequence is decoding.
    pub alone: usize,
    /// Chunk used while at least one other sequence is decoding.
    pub contended: usize,
}

impl PrefillChunkPolicy {
    /// Resolve an explicit override or the adaptive server defaults.
    #[must_use]
    pub fn resolve(explicit: Option<usize>) -> Self {
        match explicit {
            Some(chunk) => Self {
                alone: chunk,
                contended: chunk,
            },
            None => Self {
                alone: DEFAULT_PREFILL_CHUNK,
                contended: CONTENDED_PREFILL_CHUNK,
            },
        }
    }

    /// Select the chunk for the scheduler's current decode state.
    #[must_use]
    pub fn chunk(&self, others_decoding: bool) -> usize {
        if others_decoding {
            self.contended
        } else {
            self.alone
        }
    }

    /// Whether this is the adaptive policy rather than an explicit size.
    ///
    /// [`Self::resolve`] gives an explicit `--prefill-chunk-size` or
    /// `MLXCEL_PREFILL_CHUNK` the same value in both states, the default
    /// value included, and the adaptive defaults differ.
    #[must_use]
    pub fn is_adaptive(&self) -> bool {
        self.alone != self.contended
    }

    /// The planned chunk for the scheduler's current decode state on
    /// `backend`: [`Self::chunk`] with the short-tail merge decided by
    /// [`PrefillChunk::decide_on`]. An explicit size never merges.
    #[must_use]
    pub fn planned_chunk(
        &self,
        others_decoding: bool,
        backend: crate::hardware::GpuBackendKind,
    ) -> PrefillChunk {
        PrefillChunk::decide_on(self.chunk(others_decoding), !self.is_adaptive(), backend)
    }

    /// [`Self::chunk`] for a prefill with `remaining` tokens still to
    /// forward. While others decode, a span no longer than one and a half
    /// contended chunks takes the alone chunk instead: cutting it would leave
    /// a tail under half a chunk, which saves the live rows almost nothing
    /// but parks the sequence for a grant interval of decode ticks before
    /// that tail runs. A 526-token prompt admitted next to seven decoding
    /// rows went 512 + 14 and trailed its wave by about 130 ms on B200,
    /// which kept every later wave split 7 + 1 (Gemma 4 report, Step 65).
    #[must_use]
    pub fn chunk_for_span(&self, others_decoding: bool, remaining: usize) -> usize {
        let chunk = self.chunk(others_decoding);
        if others_decoding && chunk > 0 && remaining <= chunk + chunk / 2 {
            self.alone.max(chunk)
        } else {
            chunk
        }
    }

    /// [`Self::planned_chunk`] sized by [`Self::chunk_for_span`]: the span
    /// rule picks the length and [`PrefillChunk::decide_on`] the short-tail
    /// merge, so a span that runs at the alone chunk merges exactly as an
    /// idle tick's plan would.
    #[must_use]
    pub fn planned_chunk_for_span(
        &self,
        others_decoding: bool,
        remaining: usize,
        backend: crate::hardware::GpuBackendKind,
    ) -> PrefillChunk {
        PrefillChunk::decide_on(
            self.chunk_for_span(others_decoding, remaining),
            !self.is_adaptive(),
            backend,
        )
    }
}

/// The share of a chunk a trailing piece must fill to stay a piece of its
/// own: a tail under `1 / TAIL_MERGE_MIN_DENOMINATOR` of the chunk folds into
/// the piece before it, which caps a piece at one and a half chunks.
const TAIL_MERGE_MIN_DENOMINATOR: usize = 2;

/// The piece size of one prefill plan, together with the decision whether a
/// short trailing piece folds into the piece before it (#3052).
///
/// Every site that partitions a prompt takes this instead of a bare token
/// count, so the classic scheduler, the direct engine and the speculative
/// mirrors that must rebuild classic decode's KV bit for bit (#2160, #2170,
/// #2190) cannot disagree on the merge: the decision is made once, by
/// [`PrefillChunk::decide_on`], and travels with the size.
///
/// A bare `usize` converts into a chunk that never merges, which is the
/// partition of a pinned size and of every caller that predates the merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrefillChunk {
    len: usize,
    merge_short_tail: bool,
}

impl PrefillChunk {
    /// A chunk of `len` tokens whose plan keeps the plain split (`0` disables
    /// chunking): an operator's size, a token-budget piece, a test's pin.
    #[must_use]
    pub const fn fixed(len: usize) -> Self {
        Self {
            len,
            merge_short_tail: false,
        }
    }

    /// The one rule for the short-tail merge.
    ///
    /// The merge exists for Metal attention: the 2048-row chunks of a prefill
    /// fuse, but a call with few query rows falls back (under 1024 rows for
    /// Gemma 4's head_dim 512 on both GPU generations), so the 452-token stub
    /// of a 4548-token prompt pays the fallback on the way to the first token
    /// (#3052 item 1). It is therefore on only when all of these hold:
    ///
    /// - the backend is Metal. On CUDA (GB10) the merged 2500-token piece
    ///   measured 4.8 percent slower TTFT on Gemma 4 12B at 4548 tokens, and
    ///   ROCm has no measurement, so both keep the plain split;
    /// - the size is not `explicit`: `--prefill-chunk-size` and
    ///   `MLXCEL_PREFILL_CHUNK` pin the operator's shape, also when the value
    ///   equals the default;
    /// - the size is [`DEFAULT_PREFILL_CHUNK`]. The decode-contended chunk
    ///   bounds the stall of live streams and is never grown.
    #[must_use]
    pub fn decide_on(len: usize, explicit: bool, backend: crate::hardware::GpuBackendKind) -> Self {
        Self {
            len,
            merge_short_tail: !explicit
                && len == DEFAULT_PREFILL_CHUNK
                && backend == crate::hardware::GpuBackendKind::Metal,
        }
    }

    /// [`Self::decide_on`] for the backend this process runs on.
    #[must_use]
    pub fn decide(len: usize, explicit: bool) -> Self {
        Self::decide_on(len, explicit, crate::hardware::gpu_backend_kind())
    }

    /// The chunk of a path that follows the process policy
    /// ([`prefill_chunk_len`]): the direct engine, the offline speculative
    /// drivers and the adapters' defaults. `MLXCEL_PREFILL_CHUNK` is the
    /// explicit size here.
    #[must_use]
    pub fn process_default() -> Self {
        Self::decide(prefill_chunk_len(), prefill_chunk_override().is_some())
    }

    /// Piece size in tokens; `0` disables chunking.
    #[must_use]
    pub const fn len(self) -> usize {
        self.len
    }

    /// Whether the size is `0`, which disables chunking.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Whether a trailing piece shorter than half a chunk folds into the
    /// piece before it.
    #[must_use]
    pub const fn merges_short_tail(self) -> bool {
        self.merge_short_tail
    }

    /// The longest piece a plan under this chunk forwards: the size itself,
    /// or one token short of one and a half sizes when the tail merges. `0`
    /// stays `0` (no chunking, so no bound).
    #[must_use]
    pub const fn max_piece_len(self) -> usize {
        if self.merge_short_tail && self.len > 0 {
            self.len + self.len.div_ceil(TAIL_MERGE_MIN_DENOMINATOR) - 1
        } else {
            self.len
        }
    }
}

impl From<usize> for PrefillChunk {
    fn from(len: usize) -> Self {
        Self::fixed(len)
    }
}

/// The chunk policy: `MLXCEL_PREFILL_CHUNK` (tokens, `0` forces a single-pass
/// prefill), else [`DEFAULT_PREFILL_CHUNK`]. Read once per process.
///
/// When a prompt is longer than one chunk it is fed through the model in
/// consecutive multi-token forwards that continue from the KV caches, so the
/// lazy graph and its transients never span the whole prompt, sliding-window
/// caches rotate between chunks, and per-chunk scores, masks and logits stay
/// chunk-sized (issue #672). Models that cannot run a multi-call prefill opt
/// out through `LanguageModel::supports_chunked_prefill`.
///
/// Used by: the engine's raw-completion client, the server startup
/// default for `--prefill-chunk-size`, the Gemma 4 MTP prefill, the ACE-Music
/// song stages and the engine benchmark.
pub fn prefill_chunk_len() -> usize {
    prefill_chunk_override().unwrap_or(DEFAULT_PREFILL_CHUNK)
}

/// Explicit `MLXCEL_PREFILL_CHUNK` override, read once per process.
///
/// `0` is a valid override that disables chunking. An unset or invalid value
/// returns `None`; invalid text emits the same warning as before.
pub fn prefill_chunk_override() -> Option<usize> {
    static CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *CHUNK
        .get_or_init(|| parse_prefill_chunk(std::env::var("MLXCEL_PREFILL_CHUNK").ok().as_deref()))
}

/// Parse an `MLXCEL_PREFILL_CHUNK` value. Unset and invalid values are not
/// overrides; invalid text logs one warning naming the variable and value.
fn parse_prefill_chunk(value: Option<&str>) -> Option<usize> {
    let raw = value?;
    match raw.trim().parse::<usize>() {
        Ok(chunk) => Some(chunk),
        Err(_) => {
            tracing::warn!(
                "MLXCEL_PREFILL_CHUNK={raw:?} is not a non-negative integer; using the default of {DEFAULT_PREFILL_CHUNK} tokens"
            );
            None
        }
    }
}

/// `MLXCEL_FORCE_PADDED_PREFILL_MASK` makes a padded piece carry an explicit
/// padding mask even for a model that opted into the maskless form.
#[inline]
fn force_padded_prefill_array_mask() -> bool {
    std::env::var_os("MLXCEL_FORCE_PADDED_PREFILL_MASK").is_some()
}

/// What the prefill feeds the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PrefillInput {
    /// Token ids. Every policy applies.
    #[default]
    Tokens,
    /// Pre-merged input embeddings (a VLM prefill). Consumed whole by
    /// `forward_with_embeddings`, so never chunked; padded only when the
    /// executor can extend the embedding rows to the padded length (the CLI's
    /// `pad_embeddings`; the scheduler forwards them as they are and cannot).
    Embeddings {
        /// Whether the executor pads the embedding rows along with the ids.
        executor_pads: bool,
    },
}

/// The model and site capabilities a plan is built from.
///
/// Built from a `LanguageModel` with [`PrefillCaps::for_model`]; the site
/// adds the input kind with [`PrefillCaps::with_input`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrefillCaps {
    /// `LanguageModel::supports_chunked_prefill`.
    pub supports_chunked_prefill: bool,
    /// `LanguageModel::supports_padded_prefill`.
    pub supports_padded_prefill: bool,
    /// `LanguageModel::supports_maskless_padded_prefill`.
    pub supports_maskless_padded_prefill: bool,
    /// Tile alignment is on (`prefill_tile_alignment_enabled`, or the
    /// scheduler's per-thread test override).
    pub align_prefill: bool,
    /// Token ids or pre-merged embeddings.
    pub input: PrefillInput,
}

impl PrefillCaps {
    /// Capabilities of `model` for a token-id prefill under `align_prefill`.
    pub fn for_model<M: crate::generate::LanguageModel + ?Sized>(
        model: &M,
        align_prefill: bool,
    ) -> Self {
        Self {
            supports_chunked_prefill: model.supports_chunked_prefill(),
            supports_padded_prefill: model.supports_padded_prefill(),
            supports_maskless_padded_prefill: model.supports_maskless_padded_prefill(),
            align_prefill,
            input: PrefillInput::Tokens,
        }
    }

    /// The same capabilities for `input`.
    #[must_use]
    pub fn with_input(mut self, input: PrefillInput) -> Self {
        self.input = input;
        self
    }

    /// Whether the forward takes pre-merged embeddings.
    #[must_use]
    pub fn is_embedding_input(&self) -> bool {
        matches!(self.input, PrefillInput::Embeddings { .. })
    }

    /// Whether a piece of this prefill may be padded at all.
    fn can_pad(&self) -> bool {
        self.align_prefill
            && self.supports_padded_prefill
            && match self.input {
                PrefillInput::Tokens => true,
                PrefillInput::Embeddings { executor_pads } => executor_pads,
            }
    }
}

/// One forward of a prefill: the prompt positions it covers and the length
/// the input is extended to (`padded_len >= range.len()`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrefillPiece {
    /// Absolute prompt positions `[start, end)` this piece forwards.
    pub range: Range<usize>,
    /// Input length after tile padding; equal to `range.len()` when the piece
    /// is not padded.
    pub padded_len: usize,
}

impl PrefillPiece {
    /// Real tokens in this piece.
    #[must_use]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether the piece covers no position (never produced by a plan).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Pad positions appended after the real tokens.
    #[must_use]
    pub fn pad_excess(&self) -> usize {
        self.padded_len - self.range.len()
    }

    /// Whether the input is extended past the real tokens.
    #[must_use]
    pub fn is_padded(&self) -> bool {
        self.padded_len > self.range.len()
    }

    /// The trim the KV state needs once this piece has run: the pad positions
    /// it wrote, or `None` when it wrote none.
    #[must_use]
    pub fn trim_after(&self) -> Option<usize> {
        (self.padded_len > self.range.len()).then(|| self.pad_excess())
    }

    /// Index of the last real token within this piece's input.
    #[must_use]
    pub fn last_real_pos(&self) -> usize {
        self.range.len().saturating_sub(1)
    }
}

/// Maximum number of snapshot boundaries one plan splits at: the
/// system-prompt root, the history boundary and up to fourteen periodic
/// checkpoints (#2885 Part B).
pub const MAX_SPLITS: usize = 16;

/// The snapshot boundaries a prefill is split at, ascending and distinct.
///
/// The prompt cache stores a model-state snapshot at each of them, so each
/// one ends an unpadded piece (see the module docs). A chat request carries
/// the history boundary (#1143) and, when their switches are on, the
/// system-prompt root and the periodic checkpoints before it (#2885 Part B). `Option<usize>` converts into a single-boundary set, which
/// keeps every caller that only knows the history boundary unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PrefillSplits {
    points: [usize; MAX_SPLITS],
    len: usize,
}

impl PrefillSplits {
    /// No boundary.
    pub const NONE: Self = Self {
        points: [0; MAX_SPLITS],
        len: 0,
    };

    /// Build from any boundaries: sorted, deduplicated, and capped at the
    /// first [`MAX_SPLITS`] (the deepest ones are dropped, which only costs a
    /// snapshot, never correctness).
    #[must_use]
    pub fn from_points(points: &[usize]) -> Self {
        let mut sorted: Vec<usize> = points.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut out = Self::NONE;
        for p in sorted.into_iter().take(MAX_SPLITS) {
            out.points[out.len] = p;
            out.len += 1;
        }
        out
    }

    /// The boundaries, ascending.
    #[must_use]
    pub fn as_slice(&self) -> &[usize] {
        &self.points[..self.len]
    }

    /// Whether there is no boundary.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The deepest boundary (the history boundary when one is present).
    #[must_use]
    pub fn last(&self) -> Option<usize> {
        self.as_slice().last().copied()
    }

    /// Whether `pos` is one of the boundaries.
    #[must_use]
    pub fn contains(&self, pos: usize) -> bool {
        self.as_slice().contains(&pos)
    }

    /// The first boundary strictly after `pos`.
    #[must_use]
    pub fn next_after(&self, pos: usize) -> Option<usize> {
        self.as_slice().iter().copied().find(|&b| b > pos)
    }

    fn retain(self, keep: impl Fn(usize) -> bool) -> Self {
        let mut out = Self::NONE;
        for &p in self.as_slice() {
            if keep(p) {
                out.points[out.len] = p;
                out.len += 1;
            }
        }
        out
    }
}

impl From<Option<usize>> for PrefillSplits {
    fn from(boundary: Option<usize>) -> Self {
        match boundary {
            Some(b) => Self::from_points(&[b]),
            None => Self::NONE,
        }
    }
}

impl From<&[usize]> for PrefillSplits {
    fn from(points: &[usize]) -> Self {
        Self::from_points(points)
    }
}

impl<const N: usize> From<[usize; N]> for PrefillSplits {
    fn from(points: [usize; N]) -> Self {
        Self::from_points(&points)
    }
}

/// The partition of one prompt's prefill. See the module docs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrefillPlan {
    prompt_len: usize,
    adopted: usize,
    splits: PrefillSplits,
    chunk: Option<usize>,
    pad_mask: bool,
    pieces: Vec<PrefillPiece>,
}

impl PrefillPlan {
    /// Plan a cold prefill of `prompt_len` tokens with `chunk` (`0` disables
    /// chunking) under `caps`.
    #[must_use]
    pub fn new(prompt_len: usize, chunk: impl Into<PrefillChunk>, caps: PrefillCaps) -> Self {
        Self::with_prefix(prompt_len, 0, None, chunk, caps)
    }

    /// Plan a prefill whose first `adopted` tokens are already in the KV
    /// state (a prompt-cache hit) and whose snapshot boundaries, those inside
    /// the remaining span, split it.
    #[must_use]
    pub fn with_prefix(
        prompt_len: usize,
        adopted: usize,
        splits: impl Into<PrefillSplits>,
        chunk: impl Into<PrefillChunk>,
        caps: PrefillCaps,
    ) -> Self {
        let planned = chunk.into();
        let merge = planned.merges_short_tail();
        let (start, splits, can_pad, pad_mask) =
            plan_metadata(prompt_len, adopted, splits.into(), caps);
        let remaining = prompt_len - start;
        let chunk = eligible_chunk(planned.len(), caps).filter(|chunk| remaining > *chunk);
        let mut pieces = Vec::new();
        let mut cursor = start;
        for &boundary in splits.as_slice() {
            append_segment_pieces(&mut pieces, cursor, boundary, chunk);
            cursor = boundary;
        }
        let step = chunk.unwrap_or(remaining.max(1));
        append_pieces(&mut pieces, cursor, prompt_len, step, can_pad, merge);

        Self {
            prompt_len,
            adopted: start,
            splits,
            chunk,
            pad_mask,
            pieces,
        }
    }

    /// Rebuild a prefill plan at `cursor`, allowing the chunk to change
    /// between scheduler ticks without requiring the cursor to be a split
    /// point of the new partition.
    ///
    /// The initial call (`cursor <= adopted`) is exactly [`Self::with_prefix`].
    /// A continuation retains that plan's adopted-prefix and snapshot-boundary
    /// metadata, then partitions only `[cursor, prompt_len)`: boundaries after
    /// the cursor still end pieces, the segment up to each is chunked from
    /// where it starts (the cursor for the first), and the rest is chunked
    /// from the last boundary.
    #[must_use]
    pub fn resume_at(
        prompt_len: usize,
        adopted: usize,
        splits: impl Into<PrefillSplits>,
        cursor: usize,
        chunk: impl Into<PrefillChunk>,
        caps: PrefillCaps,
    ) -> Self {
        let planned = chunk.into();
        let merge = planned.merges_short_tail();
        let (adopted, splits, can_pad, pad_mask) =
            plan_metadata(prompt_len, adopted, splits.into(), caps);
        if cursor <= adopted {
            return Self::with_prefix(prompt_len, adopted, splits, planned, caps);
        }

        debug_assert!(cursor <= prompt_len);
        let cursor = cursor.min(prompt_len);
        let chunk = eligible_chunk(planned.len(), caps);
        let mut pieces = Vec::new();
        let mut at = cursor;
        for &boundary in splits.as_slice().iter().filter(|&&b| b > cursor) {
            append_segment_pieces(&mut pieces, at, boundary, chunk);
            at = boundary;
        }
        let step = chunk.unwrap_or((prompt_len - at).max(1));
        append_pieces(&mut pieces, at, prompt_len, step, can_pad, merge);
        Self {
            prompt_len,
            adopted,
            splits,
            chunk,
            pad_mask,
            pieces,
        }
    }

    /// Prompt length the plan covers, adopted prefix included.
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.prompt_len
    }

    /// Leading tokens supplied by the KV state before the first piece.
    #[must_use]
    pub fn adopted(&self) -> usize {
        self.adopted
    }

    /// The deepest snapshot boundary the plan splits at (the history
    /// boundary), when one applies.
    #[must_use]
    pub fn boundary(&self) -> Option<usize> {
        self.splits.last()
    }

    /// Every snapshot boundary the plan splits at, ascending.
    #[must_use]
    pub fn splits(&self) -> PrefillSplits {
        self.splits
    }

    /// The chunk the remainder is cut into, when chunking applies.
    #[must_use]
    pub fn chunk(&self) -> Option<usize> {
        self.chunk
    }

    /// Tokens the pieces forward in total.
    #[must_use]
    pub fn forwarded_len(&self) -> usize {
        self.prompt_len - self.adopted
    }

    /// The ordered pieces. Empty only when nothing remains to forward.
    #[must_use]
    pub fn pieces(&self) -> &[PrefillPiece] {
        &self.pieces
    }

    /// The pieces' prompt ranges, in order.
    #[must_use]
    pub fn ranges(&self) -> Vec<Range<usize>> {
        self.pieces.iter().map(|p| p.range.clone()).collect()
    }

    /// Whether the whole remainder is one forward.
    #[must_use]
    pub fn is_single_pass(&self) -> bool {
        self.pieces.len() == 1
    }

    /// The piece whose first position is `cursor`, for a scheduler that runs
    /// one piece per tick and keeps the cursor on the sequence.
    #[must_use]
    pub fn piece_starting_at(&self, cursor: usize) -> Option<&PrefillPiece> {
        self.pieces.iter().find(|p| p.range.start == cursor)
    }

    /// Compute only the piece that would start at the cursor in
    /// Self::resume_at.
    ///
    /// This is the allocation-free form for capacity and reservation checks
    /// that need the next piece's padding but do not execute the full suffix.
    /// It follows the same initial-plan, continuation, boundary and padding
    /// rules as Self::resume_at.
    #[must_use]
    pub fn next_piece_at(
        prompt_len: usize,
        adopted: usize,
        splits: impl Into<PrefillSplits>,
        cursor: usize,
        chunk: impl Into<PrefillChunk>,
        caps: PrefillCaps,
    ) -> Option<PrefillPiece> {
        let planned = chunk.into();
        let merge = planned.merges_short_tail();
        let chunk = planned.len();
        let (adopted, splits, can_pad) = plan_geometry(prompt_len, adopted, splits.into(), caps);
        if cursor < adopted || cursor >= prompt_len {
            return None;
        }
        // The initial plan filters the chunk against everything after the
        // adopted prefix, a continuation does not (see `with_prefix` and
        // `resume_at`).
        let chunk = if cursor == adopted {
            eligible_chunk(chunk, caps).filter(|chunk| prompt_len - adopted > *chunk)
        } else {
            eligible_chunk(chunk, caps)
        };
        if let Some(boundary) = splits.next_after(cursor) {
            return Some(segment_piece(cursor, boundary, chunk));
        }
        let remaining = prompt_len - cursor;
        let step = chunk.unwrap_or(remaining.max(1));
        piece_from_cursor(cursor, prompt_len, step, can_pad, merge)
    }

    /// Whether `piece` is the last one.
    #[must_use]
    pub fn is_terminal(&self, piece: &PrefillPiece) -> bool {
        piece.range.end >= self.prompt_len
    }

    /// Whether `piece` ends at a snapshot boundary, where the prompt cache
    /// snapshots the model state before the next piece runs.
    #[must_use]
    pub fn ends_at_boundary(&self, piece: &PrefillPiece) -> bool {
        self.splits.contains(piece.range.end)
    }

    /// Whether a padded piece needs an explicit padding mask (the model did
    /// not opt into the maskless form, or the mask is forced by env).
    #[must_use]
    pub fn pad_mask_required(&self) -> bool {
        self.pad_mask
    }

    /// The trim the KV state needs after the last piece, or `None` when it
    /// is not padded. Single-pass executors trim once, here.
    #[must_use]
    pub fn trim_after(&self) -> Option<usize> {
        self.pieces.last().and_then(PrefillPiece::trim_after)
    }

    /// The prompt positions at which this plan starts a piece (the adopted
    /// offset included). A prompt-cache hit whose adopted prefix ends on one
    /// of a cold plan's split points forwards the same pieces as that plan
    /// from there on, and so computes the same KV and the same logits.
    #[must_use]
    pub fn split_points(&self) -> Vec<usize> {
        self.pieces.iter().map(|p| p.range.start).collect()
    }

    /// Whether this plan (a prompt-cache hit) forwards exactly the pieces of
    /// `cold` (the same prompt prefilled from scratch) after its adopted
    /// prefix: the condition under which the hit reproduces the miss bit for
    /// bit. False whenever the adopted prefix ends inside one of the cold
    /// plan's pieces.
    #[must_use]
    pub fn reproduces(&self, cold: &PrefillPlan) -> bool {
        if self.prompt_len != cold.prompt_len {
            return false;
        }
        let tail: Vec<&PrefillPiece> = cold
            .pieces
            .iter()
            .filter(|p| p.range.start >= self.adopted)
            .collect();
        tail.len() == self.pieces.len() && tail.iter().zip(&self.pieces).all(|(a, b)| *a == b)
    }
}

fn plan_metadata(
    prompt_len: usize,
    adopted: usize,
    splits: PrefillSplits,
    caps: PrefillCaps,
) -> (usize, PrefillSplits, bool, bool) {
    let (adopted, splits, can_pad) = plan_geometry(prompt_len, adopted, splits, caps);
    let pad_mask = !caps.supports_maskless_padded_prefill || force_padded_prefill_array_mask();
    (adopted, splits, can_pad, pad_mask)
}

fn plan_geometry(
    prompt_len: usize,
    adopted: usize,
    splits: PrefillSplits,
    caps: PrefillCaps,
) -> (usize, PrefillSplits, bool) {
    let adopted = adopted.min(prompt_len);
    // Embedding input is consumed whole and never split, so a snapshot
    // boundary does not apply to it: honoring one would cut the embedding
    // rows into two forwards and advance a cursor the executor does not keep.
    let splits = if caps.is_embedding_input() {
        PrefillSplits::NONE
    } else {
        splits.retain(|boundary| boundary > adopted && boundary < prompt_len)
    };
    let can_pad = caps.can_pad();
    (adopted, splits, can_pad)
}

fn eligible_chunk(chunk: usize, caps: PrefillCaps) -> Option<usize> {
    (chunk > 0 && caps.supports_chunked_prefill && !caps.is_embedding_input()).then_some(chunk)
}

/// The first piece of the snapshot segment `[cursor, boundary)`: at most
/// `chunk` tokens when chunking applies, the whole segment otherwise, and
/// never padded.
fn segment_piece(cursor: usize, boundary: usize, chunk: Option<usize>) -> PrefillPiece {
    let end = chunk.map_or(boundary, |chunk| cursor.saturating_add(chunk).min(boundary));
    PrefillPiece {
        range: cursor..end,
        padded_len: end - cursor,
    }
}

/// Cut the snapshot segment `[cursor, boundary)` into unpadded pieces of at
/// most `chunk` tokens, the last one ending on the boundary (#3045).
///
/// A segment used to be one forward whatever the chunk, so a chat prompt
/// whose history boundary sits a few tokens before its end prefilled almost
/// the whole prompt in one pass on the server and peaked at the single-pass
/// level. Only the boundary itself must end a piece: the snapshot stored
/// there describes exactly the keyed tokens either way, and the pieces after
/// it, which a prompt-cache hit replays, are unchanged.
fn append_segment_pieces(
    pieces: &mut Vec<PrefillPiece>,
    mut cursor: usize,
    boundary: usize,
    chunk: Option<usize>,
) {
    while cursor < boundary {
        let piece = segment_piece(cursor, boundary, chunk);
        cursor = piece.range.end;
        pieces.push(piece);
    }
}

/// The piece of the trailing run that starts at `cursor`: `step` tokens, or
/// everything left when less remains.
///
/// With `merge_short_tail`, a remainder that would split into one full step
/// and a tail under half a step is one piece instead, so
/// `[0..2048, 2048..4096, 4096..4548]` becomes `[0..2048, 2048..4548]`
/// (#3052). The rule looks only at what is left after `cursor`, so a plan
/// rebuilt at any of its own split points ([`PrefillPlan::resume_at`]) and the
/// single-piece form ([`PrefillPlan::next_piece_at`]) reach the same piece.
/// Only this trailing run merges: the segments before a snapshot boundary
/// are cut by [`segment_piece`] and keep ending on the boundary.
fn piece_from_cursor(
    cursor: usize,
    prompt_len: usize,
    step: usize,
    can_pad: bool,
    merge_short_tail: bool,
) -> Option<PrefillPiece> {
    if cursor >= prompt_len {
        return None;
    }
    let remaining = prompt_len - cursor;
    let folds_tail = merge_short_tail
        && remaining > step
        && remaining - step < step.div_ceil(TAIL_MERGE_MIN_DENOMINATOR);
    let end = if folds_tail {
        prompt_len
    } else {
        cursor.saturating_add(step).min(prompt_len)
    };
    let len = end - cursor;
    Some(PrefillPiece {
        range: cursor..end,
        padded_len: if can_pad { align_to_na_tile(len) } else { len },
    })
}

fn append_pieces(
    pieces: &mut Vec<PrefillPiece>,
    mut cursor: usize,
    prompt_len: usize,
    step: usize,
    can_pad: bool,
    merge_short_tail: bool,
) {
    while let Some(piece) = piece_from_cursor(cursor, prompt_len, step, can_pad, merge_short_tail) {
        cursor = piece.range.end;
        pieces.push(piece);
    }
}

#[cfg(test)]
#[path = "prefill_plan_tests.rs"]
mod tests;
