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

//! Scheduler-owned per-layer sequence state (issue #3254, ADR 0010).
//!
//! A family that reports [`LanguageModel::layer_state_kinds`] no longer keeps
//! a per-sequence cache map inside its wrapper. The pool builds one
//! [`LayerState`] per layer from the family's [`LayerStateKind`] table, keeps
//! it in the sequence's [`SequenceCacheSet`], and hands it to the model's
//! forward. Save, restore, truncation, pad trim and decode rewind are then
//! written once over `[LayerState]` instead of once per family.
//!
//! The storage behind a kind is a property of this module: [`LayerState::new`]
//! is the only place that maps `Sliding` to a [`RotatingKVCache`], so a later
//! storage change (window-bounded paged blocks) stays local to this file and
//! the snapshot encoders that read the variant.
//!
//! [`LanguageModel::layer_state_kinds`]: crate::generate::LanguageModel::layer_state_kinds
//! [`SequenceCacheSet`]: super::SequenceCacheSet

use cxx::UniquePtr;

use std::cell::RefCell;
use std::rc::Rc;

use super::paged_sliding::PagedSlidingKVCache;
use super::step_rows::OwnWriteMarker;
use super::{
    ChunkedKVCache, KVCache, KVCacheMode, KvAttention, PagedBlockPool, PagedSequenceState,
    RotatingKVCache, flush_decode_undo_rows, paged_batch_decode_attention,
};
use crate::ffi::{self, MlxArray};

/// What one layer keeps per sequence.
///
/// A family reports one kind per layer with the same predicate its forward
/// uses, so storage reporting ([`Self::stored_mode`]), allocation
/// ([`LayerState::new`]) and the snapshot policy all read one table.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum LayerStateKind {
    /// Full attention: a [`KVCache`] built with the injected mode.
    Full,
    /// Sliding-window attention over `window` positions.
    Sliding { window: i32 },
    /// Chunked attention with `chunk`-position chunks, stored FP16 whatever
    /// the injected mode is.
    Chunked { chunk: i32 },
    /// Recurrent, convolution or linear-attention state: a summary of every
    /// token consumed, not per-token rows.
    Recurrent,
    /// Full attention KV paired with recurrent or convolution state in the
    /// same layer (Falcon-H1, Inkling).
    FullAndRecurrent,
    /// Multiple storages owned together under one layer index, in a fixed
    /// family-defined order (for example a rotating local KV plus pooling
    /// caches in DeepSeek V4 or a full KV plus a sliding KV in IQuest-Coder
    /// Loop; issue #3329, ADR 0010).
    Composite(Vec<LayerStateKind>),
    /// Nothing (a KV-shared layer or a skipped attention block).
    None,
}

impl LayerStateKind {
    /// `Sliding { window }`, for call sites that map a window to a kind.
    pub const fn sliding(window: i32) -> Self {
        Self::Sliding { window }
    }

    /// `Composite(parts)`, for call sites that group multiple storages under
    /// one layer index.
    pub fn composite(parts: impl Into<Vec<LayerStateKind>>) -> Self {
        Self::Composite(parts.into())
    }

    /// The KV mode a layer of this kind stores when `mode` is injected, or
    /// `None` for a layer that holds no attention KV.
    pub fn stored_mode(&self, mode: KVCacheMode) -> Option<KVCacheMode> {
        match self {
            Self::Full | Self::FullAndRecurrent => Some(mode),
            Self::Sliding { window } => Some(RotatingKVCache::stored_mode(*window, mode)),
            Self::Chunked { .. } => Some(KVCacheMode::Fp16),
            Self::Recurrent | Self::None => None,
            Self::Composite(parts) => parts.iter().find_map(|part| part.stored_mode(mode)),
        }
    }

    /// The mode to build this layer's cache with.
    ///
    /// A `Turbo4Asym` sliding layer whose window is not a positive multiple of
    /// the Turbo block size falls back to FP16, because
    /// [`RotatingKVCache::new_with_mode`] panics for it. Every other mode
    /// passes through unchanged: the rotating cache already stores FP16 for
    /// them and keeps the label it was given. Snapshots and `can_truncate_to`
    /// read the stored mode, not that label (issue #3250).
    pub fn build_mode(&self, mode: KVCacheMode) -> KVCacheMode {
        match self {
            Self::Sliding { window }
                if matches!(mode, KVCacheMode::Turbo4Asym)
                    && !matches!(
                        RotatingKVCache::stored_mode(*window, mode),
                        KVCacheMode::Turbo4Asym
                    ) =>
            {
                KVCacheMode::Fp16
            }
            _ => mode,
        }
    }
}

/// Named tensors of one recurrent layer: recurrent and convolution state and
/// any family-specific tensors.
///
/// Slots keep their insertion order, which is the order a snapshot stores
/// them in. `offset` is the number of tokens the state has consumed.
#[derive(Default)]
pub struct RecurrentState {
    tensors: Vec<(&'static str, Option<UniquePtr<MlxArray>>)>,
    /// Non-snapshot scratch tensors kept across steps for the same sequence
    /// (for example Inkling's verify-block convolution windows used by
    /// speculative rewind). Not emitted by [`Self::slots`] or [`Self::names`].
    transient: Vec<(&'static str, Option<UniquePtr<MlxArray>>)>,
    /// In-place write proofs of step-grown slots ([`StepRows`]), keyed by
    /// slot name. Second handles to slot tensors, so neither snapshot state
    /// nor counted by [`Self::nbytes`].
    ///
    /// [`StepRows`]: super::step_rows::StepRows
    markers: Vec<(&'static str, OwnWriteMarker)>,
    pub offset: i32,
    /// Optional host-side per-row token contexts (e.g. Qwen4-Exp PLE n-gram
    /// history). `None` for layers that do not carry host-side token contexts.
    pub token_contexts: Option<Vec<Vec<i64>>>,
}

impl RecurrentState {
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty state with `names` declared in snapshot order.
    pub fn with_slots(names: &[&'static str]) -> Self {
        Self {
            tensors: names.iter().map(|name| (*name, None)).collect(),
            transient: Vec::new(),
            markers: Vec::new(),
            offset: 0,
            token_contexts: None,
        }
    }

    /// An empty state with `names` declared in snapshot order and host-side
    /// token contexts enabled.
    pub fn with_slots_and_contexts(names: &[&'static str]) -> Self {
        Self {
            tensors: names.iter().map(|name| (*name, None)).collect(),
            transient: Vec::new(),
            markers: Vec::new(),
            offset: 0,
            token_contexts: Some(Vec::new()),
        }
    }

    /// Borrow a non-snapshot transient tensor stored under `name`.
    pub fn get_transient(&self, name: &str) -> Option<&MlxArray> {
        self.transient
            .iter()
            .find(|(slot, _)| *slot == name)
            .and_then(|(_, tensor)| tensor.as_deref())
    }

    /// Move a non-snapshot transient tensor out, leaving its slot empty.
    pub fn take_transient(&mut self, name: &str) -> Option<UniquePtr<MlxArray>> {
        self.transient
            .iter_mut()
            .find(|(slot, _)| *slot == name)
            .and_then(|(_, tensor)| tensor.take())
    }

    /// Store a non-snapshot transient tensor under `name`.
    pub fn put_transient(&mut self, name: &'static str, tensor: Option<UniquePtr<MlxArray>>) {
        match self.transient.iter_mut().find(|(slot, _)| *slot == name) {
            Some((_, slot)) => *slot = tensor,
            None if tensor.is_some() => self.transient.push((name, tensor)),
            None => {}
        }
    }

    /// Move the in-place write proof of slot `name` out.
    pub fn take_marker(&mut self, name: &str) -> Option<OwnWriteMarker> {
        let idx = self.markers.iter().position(|(slot, _)| *slot == name)?;
        Some(self.markers.swap_remove(idx).1)
    }

    /// Store the in-place write proof of slot `name`, or drop it for `None`.
    pub fn put_marker(&mut self, name: &'static str, marker: Option<OwnWriteMarker>) {
        self.markers.retain(|(slot, _)| *slot != name);
        if let Some(marker) = marker {
            self.markers.push((name, marker));
        }
    }

    /// Borrow the tensor stored under `name`.
    pub fn get(&self, name: &str) -> Option<&MlxArray> {
        self.tensors
            .iter()
            .find(|(slot, _)| *slot == name)
            .and_then(|(_, tensor)| tensor.as_deref())
    }

    /// Move the tensor stored under `name` out, leaving its slot empty.
    pub fn take(&mut self, name: &str) -> Option<UniquePtr<MlxArray>> {
        self.tensors
            .iter_mut()
            .find(|(slot, _)| *slot == name)
            .and_then(|(_, tensor)| tensor.take())
    }

    /// Store `tensor` under `name`, keeping the slot's position when it
    /// already exists and appending it otherwise. Drops the slot's in-place
    /// write proof: it no longer describes the stored tensor, and keeping it
    /// would hold the replaced buffer alive (re-attach one with
    /// [`Self::put_marker`]).
    pub fn put(&mut self, name: &'static str, tensor: Option<UniquePtr<MlxArray>>) {
        if !self.markers.is_empty() {
            self.markers.retain(|(slot, _)| *slot != name);
        }
        match self.tensors.iter_mut().find(|(slot, _)| *slot == name) {
            Some((_, slot)) => *slot = tensor,
            None => self.tensors.push((name, tensor)),
        }
    }

    /// Every slot in snapshot order, empty ones included.
    pub fn slots(&self) -> impl Iterator<Item = (&'static str, Option<&MlxArray>)> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor.as_deref()))
    }

    /// Slot names in snapshot order.
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.tensors.iter().map(|(name, _)| *name)
    }

    /// Drop every tensor and reset the offset, keeping the declared slots.
    pub fn clear(&mut self) {
        for (_, tensor) in &mut self.tensors {
            *tensor = None;
        }
        self.transient.clear();
        self.markers.clear();
        self.offset = 0;
        if let Some(contexts) = &mut self.token_contexts {
            contexts.clear();
        }
    }

    /// Bytes held by the stored tensors.
    pub fn nbytes(&self) -> usize {
        self.tensors
            .iter()
            .chain(self.transient.iter())
            .filter_map(|(_, tensor)| tensor.as_deref())
            .map(ffi::array_nbytes)
            .sum()
    }
}

/// One layer's per-sequence state, owned by the scheduler's pool entry.
///
/// Attention goes through [`KvAttention`] by matching to the inner cache
/// (ADR 0008, ADR 0009), so the storage behind a layer picks its kernel.
pub enum LayerState {
    /// A full-attention layer: a dense [`KVCache`], or a pool-backed one on a
    /// paged sliding sequence (issue #3256).
    Kv(KVCache),
    /// Full-attention KV cache paired with per-layer auxiliary tensors (for
    /// example Qwen4-Exp's QSA sparse-attention index).
    KvWithAux {
        kv: KVCache,
        aux: RecurrentState,
    },
    Rotating(RotatingKVCache),
    /// A sliding layer stored as window-bounded paged blocks (issue #3256).
    PagedSliding(PagedSlidingKVCache),
    Chunked(ChunkedKVCache),
    Recurrent(RecurrentState),
    KvAndRecurrent {
        kv: KVCache,
        recurrent: RecurrentState,
    },
    /// Multiple storages owned together under one layer index (issue #3329,
    /// ADR 0010).
    Composite(Vec<LayerState>),
    Empty,
}

impl LayerState {
    /// The fresh state of a layer of `kind` under the injected `mode`.
    pub fn new(kind: &LayerStateKind, mode: KVCacheMode) -> Self {
        match kind {
            LayerStateKind::Full => Self::Kv(KVCache::new_with_mode(mode)),
            LayerStateKind::Sliding { window } => Self::Rotating(RotatingKVCache::new_with_mode(
                *window,
                kind.build_mode(mode),
            )),
            LayerStateKind::Chunked { chunk } => Self::Chunked(ChunkedKVCache::new(*chunk)),
            LayerStateKind::Recurrent => Self::Recurrent(RecurrentState::new()),
            LayerStateKind::FullAndRecurrent => Self::KvAndRecurrent {
                kv: KVCache::new_with_mode(mode),
                recurrent: RecurrentState::new(),
            },
            LayerStateKind::Composite(parts) => {
                Self::Composite(parts.iter().map(|part| Self::new(part, mode)).collect())
            }
            LayerStateKind::None => Self::Empty,
        }
    }

    fn set_decode_undo_depth(&mut self, depth: usize) {
        match self {
            Self::Rotating(rotating) => rotating.set_decode_undo_depth(depth),
            Self::Composite(parts) => {
                for part in parts {
                    part.set_decode_undo_depth(depth);
                }
            }
            _ => {}
        }
    }

    /// Fresh state for every layer of `kinds`. `modes[i]` is layer `i`'s
    /// injected mode; a missing table or a short one falls back to FP16.
    ///
    /// With `decode_undo_depth > 0` every sliding layer logs that many of its
    /// newest single-token writes, so a decode lookahead teardown can restore
    /// a wrapped window (issue #2159).
    pub fn for_kinds(
        kinds: &[LayerStateKind],
        modes: Option<&[KVCacheMode]>,
        decode_undo_depth: usize,
    ) -> Vec<Self> {
        kinds
            .iter()
            .enumerate()
            .map(|(layer_idx, kind)| {
                let mode = modes
                    .and_then(|modes| modes.get(layer_idx).copied())
                    .unwrap_or(KVCacheMode::Fp16);
                let mut state = Self::new(kind, mode);
                if decode_undo_depth > 0 {
                    state.set_decode_undo_depth(decode_undo_depth);
                }
                state
            })
            .collect()
    }

    /// The pool-backed state of a paged sliding sequence (issue #3256):
    /// every `Full` layer a pool-backed [`KVCache`], every `Sliding` layer a
    /// [`PagedSlidingKVCache`] over the same sequence state, and `None`
    /// layers empty. `state`'s sliding layers must carry their windows.
    ///
    /// # Errors
    ///
    /// A kind other than `Full`, `Sliding` or `None`: chunked and recurrent
    /// layers have no paged storage.
    pub fn pool_backed(
        kinds: &[LayerStateKind],
        pool: &Rc<RefCell<PagedBlockPool>>,
        state: &Rc<RefCell<PagedSequenceState>>,
    ) -> Result<Vec<Self>, String> {
        kinds
            .iter()
            .enumerate()
            .map(|(layer_idx, kind)| match kind {
                LayerStateKind::Full => Ok(Self::Kv(KVCache::new_paged(
                    pool.clone(),
                    state.clone(),
                    layer_idx,
                ))),
                LayerStateKind::Sliding { window } => Ok(Self::PagedSliding(
                    PagedSlidingKVCache::new(pool.clone(), state.clone(), layer_idx, *window),
                )),
                LayerStateKind::None => Ok(Self::Empty),
                other => Err(format!(
                    "layer {layer_idx}: a {other:?} layer has no paged storage"
                )),
            })
            .collect()
    }

    /// Whether this layer reads and writes the shared paged pool.
    pub fn is_pool_backed(&self) -> bool {
        match self {
            Self::Kv(cache) => cache.is_paged_backed(),
            Self::PagedSliding(_) => true,
            _ => false,
        }
    }

    /// Set a pool-backed layer's RoPE offset after its block table was
    /// installed by an adopt (issue #3256). A no-op for any other layer.
    pub fn set_pool_offset(&mut self, offset: i32) {
        match self {
            Self::Kv(cache) if cache.is_paged_backed() => cache.offset = offset,
            Self::PagedSliding(cache) => cache.kv_mut().offset = offset,
            _ => {}
        }
    }

    /// Whether this state is the storage [`Self::new`] builds for `kind`.
    pub fn matches_kind(&self, kind: &LayerStateKind) -> bool {
        match (self, kind) {
            (Self::Kv(_), LayerStateKind::Full)
            | (Self::KvWithAux { .. }, LayerStateKind::Full)
            | (Self::Recurrent(_), LayerStateKind::Recurrent)
            | (Self::KvAndRecurrent { .. }, LayerStateKind::FullAndRecurrent)
            | (Self::Empty, LayerStateKind::None) => true,
            (Self::Rotating(cache), LayerStateKind::Sliding { window }) => {
                cache.max_size == *window
            }
            (Self::PagedSliding(cache), LayerStateKind::Sliding { window }) => {
                cache.window() == *window
            }
            (Self::Chunked(cache), LayerStateKind::Chunked { chunk }) => cache.chunk_size == *chunk,
            (Self::Composite(states), LayerStateKind::Composite(kinds)) => {
                states.len() == kinds.len()
                    && states
                        .iter()
                        .zip(kinds)
                        .all(|(state, kind)| state.matches_kind(kind))
            }
            _ => false,
        }
    }

    /// Short name of the storage variant, for error messages.
    pub const fn storage_name(&self) -> &'static str {
        match self {
            Self::Kv(_) => "full",
            Self::KvWithAux { .. } => "full+aux",
            Self::Rotating(_) => "sliding",
            Self::PagedSliding(_) => "paged sliding",
            Self::Chunked(_) => "chunked",
            Self::Recurrent(_) => "recurrent",
            Self::KvAndRecurrent { .. } => "full+recurrent",
            Self::Composite(_) => "composite",
            Self::Empty => "empty",
        }
    }

    /// Tokens this layer has consumed (the RoPE position of the next token).
    pub fn offset(&self) -> i32 {
        match self {
            Self::Kv(cache) | Self::KvWithAux { kv: cache, .. } => cache.offset,
            Self::Rotating(cache) => cache.offset,
            Self::PagedSliding(cache) => cache.offset(),
            Self::Chunked(cache) => cache.offset,
            Self::Recurrent(state) => state.offset,
            Self::KvAndRecurrent { kv, recurrent } => kv.offset.max(recurrent.offset),
            Self::Composite(parts) => parts.iter().map(Self::offset).max().unwrap_or(0),
            Self::Empty => 0,
        }
    }

    /// Keys the next decode step attends: the live length of a full layer,
    /// the visible window of a sliding one, and zero for a layer with no
    /// attention KV, so paged shadow accounting reserves no blocks for it.
    pub fn visible_len(&self) -> usize {
        match self {
            Self::Kv(cache)
            | Self::KvWithAux { kv: cache, .. }
            | Self::KvAndRecurrent { kv: cache, .. } => cache.seq_len().max(0) as usize,
            Self::Rotating(cache) => cache.visible_len().max(0) as usize,
            Self::PagedSliding(cache) => cache.visible_len(),
            Self::Chunked(cache) => (cache.offset - cache.get_start_position()).max(0) as usize,
            Self::Composite(parts) => parts.iter().map(Self::visible_len).max().unwrap_or(0),
            Self::Recurrent(_) | Self::Empty => 0,
        }
    }

    /// Bytes held by this layer.
    pub fn nbytes(&self) -> usize {
        let pair = |keys: &Option<UniquePtr<MlxArray>>, values: &Option<UniquePtr<MlxArray>>| {
            keys.as_deref().map_or(0, ffi::array_nbytes)
                + values.as_deref().map_or(0, ffi::array_nbytes)
        };
        match self {
            Self::Kv(cache) => cache.nbytes(),
            Self::KvWithAux { kv, aux } => kv.nbytes() + aux.nbytes(),
            Self::Rotating(cache) => pair(&cache.keys, &cache.values),
            Self::PagedSliding(cache) => cache.nbytes(),
            Self::Chunked(cache) => pair(&cache.keys, &cache.values),
            Self::Recurrent(state) => state.nbytes(),
            Self::KvAndRecurrent { kv, recurrent } => kv.nbytes() + recurrent.nbytes(),
            Self::Composite(parts) => parts.iter().map(Self::nbytes).sum(),
            Self::Empty => 0,
        }
    }

    /// Whether every storage in this layer can drop trailing pad positions or
    /// decode appends. Checked before mutating a [`Self::Composite`] so a
    /// refusal leaves earlier parts untouched.
    fn supports_rewind(&self) -> Result<(), &'static str> {
        match self {
            Self::Kv(_) | Self::Rotating(_) | Self::PagedSliding(_) | Self::Empty => Ok(()),
            Self::KvWithAux { .. }
            | Self::Chunked(_)
            | Self::Recurrent(_)
            | Self::KvAndRecurrent { .. } => Err(self.storage_name()),
            Self::Composite(parts) => {
                for part in parts {
                    part.supports_rewind()?;
                }
                Ok(())
            }
        }
    }

    /// Drop the trailing `excess` positions a tile-aligned padded prefill
    /// wrote, leaving the state an unpadded prefill of the same tokens would
    /// have left (issue #1755).
    ///
    /// # Errors
    ///
    /// A recurrent layer absorbed the pad positions and a chunked layer needs
    /// a chunk-boundary rewind; neither can drop them. Families that hold
    /// such a layer decline padded prefill.
    pub fn rewind_padded_prefill(&mut self, excess: i32) -> Result<(), String> {
        match self {
            Self::Kv(cache) => {
                let trimmed = cache.trim(excess);
                if trimmed == excess {
                    Ok(())
                } else {
                    Err(format!(
                        "standard cache dropped {trimmed} of {excess} pad positions"
                    ))
                }
            }
            Self::Rotating(cache) => cache.rewind_padded_prefill(excess),
            Self::PagedSliding(cache) => match cache.rewind(excess)? {
                trimmed if trimmed == excess => Ok(()),
                trimmed => Err(format!(
                    "paged sliding layer dropped {trimmed} of {excess} pad positions"
                )),
            },
            Self::Empty => Ok(()),
            Self::Composite(parts) => {
                for part in parts.iter() {
                    if let Err(name) = part.supports_rewind() {
                        return Err(format!("a {name} layer cannot drop {excess} pad positions"));
                    }
                }
                for part in parts.iter_mut() {
                    part.rewind_padded_prefill(excess)?;
                }
                Ok(())
            }
            Self::KvWithAux { .. }
            | Self::Chunked(_)
            | Self::Recurrent(_)
            | Self::KvAndRecurrent { .. } => Err(format!(
                "a {} layer cannot drop {excess} pad positions",
                self.storage_name()
            )),
        }
    }

    /// Unwind the last `n` single-token decode appends (issue #2159). A full
    /// layer's cursor trim is exact, and a sliding layer restores the rows
    /// its undo log kept.
    ///
    /// # Errors
    ///
    /// A recurrent or chunked layer cannot be rewound, and a sliding layer
    /// fails when its undo log does not cover `n` writes.
    pub fn rewind_decode_appends(&mut self, n: i32) -> Result<(), String> {
        match self {
            Self::Kv(cache) => {
                let offset = cache.offset;
                let trimmed = cache.trim(n);
                if trimmed == n {
                    Ok(())
                } else {
                    Err(format!(
                        "global decode rewind of {n}: trimmed {trimmed} (offset was {offset})"
                    ))
                }
            }
            Self::Rotating(cache) => cache.rewind_decode_writes(n),
            Self::PagedSliding(cache) => match cache.rewind(n)? {
                trimmed if trimmed == n => Ok(()),
                trimmed => Err(format!(
                    "paged sliding decode rewind of {n}: trimmed {trimmed}"
                )),
            },
            Self::Empty => Ok(()),
            Self::Composite(parts) => {
                for part in parts.iter() {
                    if let Err(name) = part.supports_rewind() {
                        return Err(format!("a {name} layer cannot rewind {n} decode appends"));
                    }
                }
                for part in parts.iter_mut() {
                    part.rewind_decode_appends(n)?;
                }
                Ok(())
            }
            Self::KvWithAux { .. }
            | Self::Chunked(_)
            | Self::Recurrent(_)
            | Self::KvAndRecurrent { .. } => Err(format!(
                "a {} layer cannot rewind {n} decode appends",
                self.storage_name()
            )),
        }
    }

    fn collect_rotating_mut<'a>(&'a mut self, out: &mut Vec<&'a mut RotatingKVCache>) {
        match self {
            Self::Rotating(rotating) => out.push(rotating),
            Self::Composite(parts) => {
                for part in parts {
                    part.collect_rotating_mut(out);
                }
            }
            _ => {}
        }
    }

    /// Schedule the pending undo-row copies of every sliding layer in
    /// `layers` (see [`flush_decode_undo_rows`]). No MLX call when nothing is
    /// pending, which is always the case without an undo log.
    pub fn flush_decode_undo<'a>(layers: impl IntoIterator<Item = &'a mut LayerState>) {
        let mut rotating = Vec::new();
        for layer in layers {
            layer.collect_rotating_mut(&mut rotating);
        }
        flush_decode_undo_rows(rotating);
    }

    pub fn as_kv(&self) -> Option<&KVCache> {
        match self {
            Self::Kv(cache) | Self::KvWithAux { kv: cache, .. } => Some(cache),
            _ => None,
        }
    }

    pub fn as_kv_mut(&mut self) -> Option<&mut KVCache> {
        match self {
            Self::Kv(cache) | Self::KvWithAux { kv: cache, .. } => Some(cache),
            _ => None,
        }
    }

    pub fn as_kv_with_aux(&self) -> Option<(&KVCache, &RecurrentState)> {
        match self {
            Self::KvWithAux { kv, aux } => Some((kv, aux)),
            _ => None,
        }
    }

    pub fn as_kv_with_aux_mut(&mut self) -> Option<(&mut KVCache, &mut RecurrentState)> {
        match self {
            Self::KvWithAux { kv, aux } => Some((kv, aux)),
            _ => None,
        }
    }

    pub fn as_rotating(&self) -> Option<&RotatingKVCache> {
        match self {
            Self::Rotating(cache) => Some(cache),
            _ => None,
        }
    }

    pub fn as_rotating_mut(&mut self) -> Option<&mut RotatingKVCache> {
        match self {
            Self::Rotating(cache) => Some(cache),
            _ => None,
        }
    }

    pub fn as_chunked(&self) -> Option<&ChunkedKVCache> {
        match self {
            Self::Chunked(cache) => Some(cache),
            _ => None,
        }
    }

    pub fn as_chunked_mut(&mut self) -> Option<&mut ChunkedKVCache> {
        match self {
            Self::Chunked(cache) => Some(cache),
            _ => None,
        }
    }

    pub fn as_recurrent(&self) -> Option<&RecurrentState> {
        match self {
            Self::Recurrent(state) => Some(state),
            _ => None,
        }
    }

    pub fn as_recurrent_mut(&mut self) -> Option<&mut RecurrentState> {
        match self {
            Self::Recurrent(state) => Some(state),
            _ => None,
        }
    }

    pub fn as_composite(&self) -> Option<&[LayerState]> {
        match self {
            Self::Composite(parts) => Some(parts),
            _ => None,
        }
    }

    pub fn as_composite_mut(&mut self) -> Option<&mut [LayerState]> {
        match self {
            Self::Composite(parts) => Some(parts),
            _ => None,
        }
    }
}

/// Attention through the storage behind the layer (ADR 0008, #2172). A layer
/// with no attention KV is never attended; reaching one here means the
/// family's forward and its [`LayerStateKind`] table disagree.
impl KvAttention for LayerState {
    fn attend(
        &mut self,
        q: &MlxArray,
        new_keys: UniquePtr<MlxArray>,
        new_values: UniquePtr<MlxArray>,
        scale: f32,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        match self {
            // A lone pool-backed decode step gathers the window and runs the
            // dense SDPA (issue #3256); several rows take the whole-batch
            // launch in [`LayerState::attend_batched`].
            Self::Kv(cache) if cache.is_paged_backed() => {
                cache.attend_gathered(q, new_keys, new_values, scale, mask)
            }
            Self::Kv(cache)
            | Self::KvWithAux { kv: cache, .. }
            | Self::KvAndRecurrent { kv: cache, .. } => {
                KVCache::attend(cache, q, new_keys, new_values, scale, mask)
            }
            Self::Rotating(cache) => {
                RotatingKVCache::attend(cache, q, new_keys, new_values, scale, mask)
            }
            Self::PagedSliding(cache) => cache.attend(q, new_keys, new_values, scale, mask),
            Self::Chunked(cache) => {
                KvAttention::attend(cache, q, new_keys, new_values, scale, mask)
            }
            Self::Recurrent(_) | Self::Composite(_) | Self::Empty => panic!(
                "attention over a {} layer: the forward and layer_state_kinds() disagree",
                self.storage_name()
            ),
        }
    }
}

impl LayerState {
    /// One layer of a batched decode step over `rows`, one layer state per
    /// sequence. Pool-backed rows of one paged sequence family take the
    /// whole-batch paged launch (the CSR kernel, with each sliding row's
    /// window as its first page offset, issue #3256); every other batch runs
    /// row by row through [`KvAttention::attend`].
    ///
    /// `q` is `[B, Hq, 1, D]` and `keys` / `values` `[B, Hkv, 1, D]`.
    pub fn attend_batched(
        q: &MlxArray,
        keys: &MlxArray,
        values: &MlxArray,
        rows: &mut [&mut LayerState],
        scale: f32,
    ) -> UniquePtr<MlxArray> {
        // A decode-graph step (issue #3668) sends a single row through the
        // pooled entry too, so its write slot and page table are staged data.
        if (rows.len() > 1 || crate::step_graph::structure_active())
            && rows.iter().all(|row| row.is_pool_backed())
        {
            let mut caches: Vec<&mut KVCache> = rows
                .iter_mut()
                .filter_map(|row| match &mut **row {
                    Self::Kv(cache) => Some(cache),
                    Self::PagedSliding(cache) => Some(cache.kv_mut()),
                    _ => None,
                })
                .collect();
            if let Some(out) =
                paged_batch_decode_attention(q, keys, values, &mut caches, scale, 0.0)
            {
                return out;
            }
        }
        super::attend_batched_rows(q, keys, values, rows, scale, None)
    }
}

impl LayerState {
    /// Append `keys` / `values` (`[1, H, L, D]`) to this layer's attention
    /// storage and return the key / value window attention reads, as the
    /// storage's own `update_and_fetch` does. `None` for a layer that holds no
    /// attention KV (recurrent, composite, empty).
    pub fn update_and_fetch(
        &mut self,
        keys: UniquePtr<MlxArray>,
        values: UniquePtr<MlxArray>,
    ) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        match self {
            Self::Kv(cache)
            | Self::KvWithAux { kv: cache, .. }
            | Self::KvAndRecurrent { kv: cache, .. } => Some(cache.update_and_fetch(keys, values)),
            Self::Rotating(cache) => Some(cache.update_and_fetch(keys, values)),
            Self::PagedSliding(cache) => Some(cache.update_and_fetch(keys, values)),
            Self::Chunked(cache) => Some(cache.update_and_fetch(keys, values)),
            Self::Recurrent(_) | Self::Composite(_) | Self::Empty => None,
        }
    }

    /// The pool-backed [`KVCache`] this layer writes its K/V through, for the
    /// batched cohort write ([`KVCache::update_and_fetch_paged_rows`]).
    fn pool_kv_mut(&mut self) -> Option<&mut KVCache> {
        let kv = match self {
            Self::Kv(kv) | Self::KvWithAux { kv, .. } => kv,
            Self::PagedSliding(cache) => cache.kv_mut(),
            _ => return None,
        };
        kv.paged_backing.is_some().then_some(kv)
    }

    /// Whether `rows` (one layer of several sequences) can take a batched
    /// prefill write through [`Self::update_and_fetch_rows`]: every row holds
    /// the same storage with no tokens yet, so each returns a window of the
    /// same shape and the windows stack on the batch axis.
    pub fn rows_are_cold_and_alike(rows: &[&LayerState]) -> bool {
        let Some(first) = rows.first() else {
            return false;
        };
        rows.iter().all(|row| {
            row.storage_name() == first.storage_name()
                && row.offset() == 0
                && row.visible_len() == 0
        })
    }

    /// One layer's write of a batched prefill: row `r` of `keys` / `values`
    /// (`[B, H, L, D]`) goes to `rows[r]`, and the windows the rows return
    /// are stacked back into `[B, H, L', D]` for one attention launch over
    /// the cohort. The rows must satisfy [`Self::rows_are_cold_and_alike`];
    /// a family that checked it before its forward gets windows of one shape.
    /// `None` when the layer holds no attention KV.
    ///
    /// Used by: Gemma 4 batched prefill (`gemma4_batched.rs`).
    pub fn update_and_fetch_rows(
        rows: &mut [&mut LayerState],
        keys: &MlxArray,
        values: &MlxArray,
    ) -> Option<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)> {
        if rows.len() > 1
            && let Some(mut caches) = rows
                .iter_mut()
                .map(|row| row.pool_kv_mut())
                .collect::<Option<Vec<&mut KVCache>>>()
            && let Some(fetched) = KVCache::update_and_fetch_paged_rows(&mut caches, keys, values)
        {
            return Some(fetched);
        }
        let mut fetched_k = Vec::with_capacity(rows.len());
        let mut fetched_v = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter_mut().enumerate() {
            let r = r as i32;
            let k = ffi::slice(keys, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX]);
            let v = ffi::slice(
                values,
                &[r, 0, 0, 0],
                &[r + 1, i32::MAX, i32::MAX, i32::MAX],
            );
            let (k, v) = row.update_and_fetch(k, v)?;
            fetched_k.push(k);
            fetched_v.push(v);
        }
        if let (Some(k0), Some(v0)) = (fetched_k.first(), fetched_v.first()) {
            let (ks, vs) = (ffi::array_shape(k0), ffi::array_shape(v0));
            assert!(
                fetched_k.iter().all(|k| ffi::array_shape(k) == ks)
                    && fetched_v.iter().all(|v| ffi::array_shape(v) == vs),
                "batched prefill: rows returned windows of different shapes; \
                 the caller must check LayerState::rows_are_cold_and_alike"
            );
        }
        if fetched_k.len() == 1 {
            return Some((fetched_k.remove(0), fetched_v.remove(0)));
        }
        let k_refs: Vec<&MlxArray> = fetched_k.iter().map(|k| k.as_ref().unwrap()).collect();
        let v_refs: Vec<&MlxArray> = fetched_v.iter().map(|v| v.as_ref().unwrap()).collect();
        Some((
            crate::concatenate_many(&k_refs, 0),
            crate::concatenate_many(&v_refs, 0),
        ))
    }
}

#[cfg(test)]
#[path = "layer_state_tests.rs"]
mod tests;
