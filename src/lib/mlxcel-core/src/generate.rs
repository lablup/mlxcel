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

//! Token generation utilities for mlxcel-core models
//!
//! This module provides the generation loop and sampling functions
//! for text generation with mlxcel-core models.
//!
//! Key optimizations matching Python mlx-lm:
//! - Dedicated generation stream for pipelined execution
//! - Lookahead pipelining: compute token n+1 while returning token n
//! - Optimized decode loops for standard and embedding-prefill paths
//! - Shared sampling policy delegated to `crate::sampling`
//! - Shared decode setup delegated to `crate::generation_policy`

use crate::cache::{CachePool, KVCacheMode, SequenceId};
use crate::ffi;
use crate::ffi::MlxArray;
use crate::hardware;
use crate::layers::KVCache;
use crate::loop_detection::LoopDetectionConfig;
use crate::sampling::TokenBiasMap;
use cxx::UniquePtr;
#[cfg(test)]
use std::marker::PhantomData;

/// How a model processes a multi-row decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchedDecodeKind {
    Native,
    PerRowFallback,
}

/// Preserve the exact single-row graph while routing multi-row work to a native implementation.
pub fn route_batched_decode<M: LanguageModel + ?Sized>(
    model: &M,
    input_ids: &MlxArray,
    batch_caches: &mut [&mut [KVCache]],
    batched: impl FnOnce(&mut [&mut [KVCache]]) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    match batch_caches.len() {
        0 => ffi::zeros(&[0, 1, 1], crate::dtype::FLOAT32),
        1 => model.forward(input_ids, batch_caches[0], None),
        _ => batched(batch_caches),
    }
}

/// Sequence-aware counterpart of [`route_batched_decode`].
///
/// Used by: Qwen2VLModel, Qwen3VLModel, Qwen3VLMoeModel, CohereCompassTextModel,
/// Glm4vTextModel, Glm4vMoeTextModel, HunyuanVlTextModel, Ernie45MoeVlTextModel,
/// PaddleOcrTextModel, MllamaVLModel.
pub fn route_batched_decode_with_ids<M: LanguageModel + ?Sized>(
    model: &M,
    input_ids: &MlxArray,
    seq_ids: Option<&[SequenceId]>,
    batch_caches: &mut [&mut [KVCache]],
    batched: impl FnOnce(&mut [&mut [KVCache]]) -> UniquePtr<MlxArray>,
) -> UniquePtr<MlxArray> {
    match batch_caches.len() {
        0 => ffi::zeros(&[0, 1, 1], crate::dtype::FLOAT32),
        1 => model.forward_with_sequence_id(
            input_ids,
            seq_ids.and_then(|ids| ids.first().copied()),
            batch_caches[0],
            None,
        ),
        _ => batched(batch_caches),
    }
}

/// One named tensor captured from a model-owned recurrent sequence state.
///
/// The prompt-cache snapshot path stores these tensors outside the model and
/// later asks the same model family to restore them into a fresh sequence id.
/// The names are intentionally model-defined: the core runtime only provides a
/// small typed container and byte accounting, while each model validates the
/// fields it understands during restore.
pub struct ModelStateTensor {
    name: String,
    array: UniquePtr<MlxArray>,
}

impl ModelStateTensor {
    /// Capture `array` under `name` through `ffi::copy`. The copy is lazy
    /// and, once evaluated, shares `array`'s buffer rather than duplicating
    /// it. Rows inside the captured window stay unchanged because a later
    /// `slice_update` of `array` copies instead of writing in place while
    /// this copy still references `array` or its buffer (#2052); the in-place
    /// decode write (`inplace_slice_write`) only fills rows past the window.
    pub fn new(name: impl Into<String>, array: &MlxArray) -> Self {
        Self {
            name: name.into(),
            array: ffi::copy(array),
        }
    }

    /// Field name chosen by the model snapshot implementation.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Borrow the captured tensor.
    pub fn array(&self) -> &MlxArray {
        self.array
            .as_ref()
            .expect("model-state snapshot tensor must not be null")
    }

    /// Byte footprint of this captured tensor.
    pub fn nbytes(&self) -> usize {
        ffi::array_nbytes(self.array())
    }
}

/// Inert copy of a model-owned recurrent/cache state at an exact token prefix.
///
/// This is deliberately separate from detached KV-cache entries: recurrent
/// SSM / linear-attention families cannot safely share arbitrary KV blocks, so
/// the server parks a full-state snapshot and restores copies only on an exact
/// stored-prefix hit.
pub struct ModelStateSnapshot {
    family: String,
    token_len: usize,
    tensors: Vec<ModelStateTensor>,
}

impl ModelStateSnapshot {
    /// Build an empty snapshot for `family` at `token_len` tokens.
    pub fn new(family: impl Into<String>, token_len: usize) -> Self {
        Self {
            family: family.into(),
            token_len,
            tensors: Vec::new(),
        }
    }

    /// Model-family tag used to reject accidental cross-family restores.
    pub fn family(&self) -> &str {
        &self.family
    }

    /// Number of tokens represented by this exact-prefix state.
    pub fn token_len(&self) -> usize {
        self.token_len
    }

    /// Append a named tensor copy.
    pub fn push_tensor(&mut self, name: impl Into<String>, array: &MlxArray) {
        self.tensors.push(ModelStateTensor::new(name, array));
    }

    /// Borrow the named tensor if present.
    pub fn tensor(&self, name: &str) -> Option<&MlxArray> {
        self.tensors
            .iter()
            .find(|t| t.name() == name)
            .map(ModelStateTensor::array)
    }

    /// Names of the captured tensors, in capture order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(ModelStateTensor::name)
    }

    /// Whether no tensor payload was captured.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Sum of all captured tensor byte footprints.
    pub fn nbytes(&self) -> usize {
        self.tensors.iter().map(ModelStateTensor::nbytes).sum()
    }

    /// A snapshot of the same family and length holding only the tensors
    /// whose name `keep` accepts (issue #3047).
    ///
    /// Each kept tensor is captured through [`ModelStateTensor::new`], so it
    /// shares the source tensor's buffer instead of duplicating it, and the
    /// tensors left out are not referenced at all: once the source snapshot is
    /// dropped, their memory goes with it.
    ///
    /// Used by: the hybrid families' turn-boundary state checkpoints.
    pub fn subset(&self, keep: impl Fn(&str) -> bool) -> Self {
        let mut subset = Self::new(self.family.clone(), self.token_len);
        for tensor in self.tensors.iter().filter(|t| keep(t.name())) {
            subset.push_tensor(tensor.name(), tensor.array());
        }
        subset
    }
}

/// Whether prefill should be padded to the 32-token Neural Accelerator tile.
///
/// True on M5+ hardware with a Neural Accelerator driven by the running macOS.
/// Two debugging overrides apply, checked in this order:
///
/// - `MLXCEL_NO_PADDED_PREFILL` (presence) disables tile alignment.
/// - `MLXCEL_FORCE_PADDED_PREFILL` (presence) enables it on any hardware, so
///   the padded prefill and its cache trim can be exercised on hosts without a
///   Neural Accelerator (issue #1755). Padding is pure overhead off M5.
///
/// Only the prefill padding decision follows these overrides; speculative
/// verification alignment and the M5 numerical workarounds keep reading the
/// hardware directly.
///
/// Used by: the CLI prefill paths in this module and the server batch
/// scheduler's prefill sites.
#[inline]
pub fn prefill_tile_alignment_enabled() -> bool {
    #[cfg(test)]
    if let Some(pinned) = TILE_ALIGNMENT_OVERRIDE.with(std::cell::Cell::get) {
        return pinned;
    }
    if std::env::var_os("MLXCEL_NO_PADDED_PREFILL").is_some() {
        return false;
    }
    if std::env::var_os("MLXCEL_FORCE_PADDED_PREFILL").is_some() {
        return true;
    }
    let hw = hardware::get_hardware();
    hw.has_neural_accelerator && hw.macos_supports_na
}

#[cfg(test)]
thread_local! {
    /// Per-thread override set by [`pin_tile_alignment`]; `None` defers to the
    /// debugging overrides and the hardware probe.
    static TILE_ALIGNMENT_OVERRIDE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// A per-thread test override for [`prefill_tile_alignment_enabled`].
///
/// The override is per-thread (mirroring `lang_bias_counters::scoped_override`)
/// rather than a process-environment guard: reading the environment
/// concurrently with a mutation is undefined behavior, and engine construction
/// probes the alignment decision on many threads of the default parallel test
/// runner. Guards nest; each drop restores what it replaced.
///
/// Test-only (`#[cfg(test)]`, like the scheduler's
/// `pad_trim::set_alignment_override_for_test`): production decides the
/// padding through the environment and the hardware probe only.
///
/// Not `Send`: the override lives in a thread-local, so the guard must be
/// dropped on the thread that created it.
#[cfg(test)]
#[must_use = "the override is undone as soon as the guard is dropped"]
pub(crate) struct TileAlignmentOverride {
    previous: Option<bool>,
    _not_send: PhantomData<*const ()>,
}

#[cfg(test)]
impl Drop for TileAlignmentOverride {
    fn drop(&mut self) {
        TILE_ALIGNMENT_OVERRIDE.with(|cell| cell.set(self.previous));
    }
}

/// Pin [`prefill_tile_alignment_enabled`] on or off for the calling thread
/// until the returned guard is dropped, without touching the process
/// environment.
///
/// Used by: the `mlxcel-core` engine tests that assert unpadded prefill
/// behavior (lablup/mlxcel#2473).
#[cfg(test)]
pub(crate) fn pin_tile_alignment(enabled: bool) -> TileAlignmentOverride {
    let previous = TILE_ALIGNMENT_OVERRIDE.with(|cell| cell.replace(Some(enabled)));
    TileAlignmentOverride {
        previous,
        _not_send: PhantomData,
    }
}

/// Pad an embeddings tensor from `[batch, actual_len, hidden]` to
/// `[batch, padded_len, hidden]` by appending zero rows.
///
/// Used by the VLM tile-alignment path to match the padded token sequence.
pub(crate) fn pad_embeddings(embeds: &MlxArray, padded_len: usize) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(embeds);
    let batch = shape[0];
    let actual_seq = shape[1] as usize;
    let hidden = shape[2];
    if padded_len <= actual_seq {
        return ffi::slice(embeds, &[0, 0, 0], &[batch, actual_seq as i32, hidden]);
    }
    let pad_rows = (padded_len - actual_seq) as i32;
    let dtype = ffi::array_dtype(embeds);
    let padding = ffi::zeros(&[batch, pad_rows, hidden], dtype);
    crate::concatenate(embeds, &padding, 1)
}

/// Extract the logits at a specific sequence position, returning shape
/// `[batch, 1, vocab]` to remain compatible with `slice_last_logits`.
///
/// `logits` has shape `[batch, seq_len, vocab]`. Slices out position `pos`
/// along the sequence axis (keeping the dimension as size 1) so that the
/// caller can still pass the result to `sample_token_optimized`, which
/// internally calls `slice_last_logits` expecting `[batch, seq_len, vocab]`.
///
/// Used after a padded prefill to obtain the prediction for the last *real*
/// token position rather than the last padding position. Works on any
/// `[batch, seq_len, width]` tensor, so a model's `forward_last_logits`
/// override also uses it to slice the hidden state before its LM head.
///
/// Used by: the `forward_last_logits*` defaults, Llama3Model::last_logits,
/// Gemma4Model::logits_at, every `LanguageModel::last_row_logits`
/// implementation, [`select_rows`]
pub fn logits_at_position(logits: &MlxArray, pos: usize) -> UniquePtr<MlxArray> {
    let shape = ffi::array_shape(logits);
    let batch = shape[0];
    let vocab = shape[2];
    // Slice [batch, pos:pos+1, vocab]  →  shape [batch, 1, vocab].
    ffi::slice(logits, &[0, pos as i32, 0], &[batch, pos as i32 + 1, vocab])
}

/// The rows of a `[batch, seq_len, hidden]` hidden state a forward goes on to
/// project: all of them for `None`, row `row` alone (as `[batch, 1, hidden]`)
/// for `Some(row)`.
///
/// A model's forward calls this once, right before its final norm and LM
/// head, so one body serves both the full forward (`None`) and its
/// [`LanguageModel::last_row_logits`] hook (`Some(last_pos)`). Everything
/// after the call must act on each position independently.
///
/// Used by: every `LanguageModel::last_row_logits` implementation that
/// threads the row through its forward
pub fn select_row(hidden: UniquePtr<MlxArray>, row: Option<usize>) -> UniquePtr<MlxArray> {
    select_rows(hidden, RowSelection::from(row))
}

/// The positions of a `[batch, seq_len, hidden]` hidden state that a forward
/// projects through its LM head; see [`select_rows`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSelection<'a> {
    /// Every position: decode, scoring and verify forwards.
    All,
    /// One position, the same in every batch row.
    Same(usize),
    /// One position per batch row: row `r` keeps `positions[r]`.
    PerRow(&'a [usize]),
}

impl RowSelection<'_> {
    /// The one position every batch row keeps, or `None` when the rows keep
    /// every position or different ones.
    pub fn shared(self) -> Option<usize> {
        match self {
            Self::All => None,
            Self::Same(pos) => Some(pos),
            Self::PerRow(positions) => {
                let (first, rest) = positions.split_first()?;
                rest.iter().all(|pos| pos == first).then_some(*first)
            }
        }
    }

    /// The position batch row `row` keeps, for a forward that runs a batch
    /// row by row; `None` keeps every position.
    pub fn for_row(self, row: usize) -> Option<usize> {
        match self {
            Self::All => None,
            Self::Same(pos) => Some(pos),
            Self::PerRow(positions) => Some(positions[row]),
        }
    }
}

impl From<Option<usize>> for RowSelection<'_> {
    fn from(row: Option<usize>) -> Self {
        row.map_or(Self::All, Self::Same)
    }
}

/// The positions of a `[batch, seq_len, hidden]` hidden state a batched
/// forward goes on to project: `[batch, seq_len, hidden]` unchanged for
/// [`RowSelection::All`], `[batch, 1, hidden]` otherwise. `PerRow` positions
/// that are all equal take the single slice of `Same`.
///
/// A server cohort prefill samples one position per row. Selecting it before
/// the LM head skips a `[batch, seq_len, vocab]` tensor of which the
/// scheduler would read `batch` rows. As with [`select_row`], everything after
/// the call must act on each position independently.
///
/// Panics when `PerRow` does not hold one position per batch row.
///
/// Used by: [`select_row`], `Engine::prefill_cohort`, the batched forwards of
/// Llama3Model (HeliumModel), Qwen3Model, ArceeModel, Inkling2Model,
/// Qwen35Model and Gemma4Model
pub fn select_rows(hidden: UniquePtr<MlxArray>, rows: RowSelection<'_>) -> UniquePtr<MlxArray> {
    if let Some(pos) = rows.shared() {
        if let RowSelection::PerRow(positions) = rows {
            assert_one_position_per_row(&hidden, positions);
        }
        return logits_at_position(&hidden, pos);
    }
    let RowSelection::PerRow(positions) = rows else {
        return hidden;
    };
    assert_one_position_per_row(&hidden, positions);
    let width = ffi::array_shape(&hidden)[2];
    let kept: Vec<UniquePtr<MlxArray>> = positions
        .iter()
        .enumerate()
        .map(|(row, &pos)| {
            let (row, pos) = (row as i32, pos as i32);
            ffi::slice(&hidden, &[row, pos, 0], &[row + 1, pos + 1, width])
        })
        .collect();
    let refs: Vec<&MlxArray> = kept.iter().map(|row| &**row).collect();
    crate::concatenate_many(&refs, 0)
}

fn assert_one_position_per_row(hidden: &MlxArray, positions: &[usize]) {
    let batch = ffi::array_shape(hidden)[0];
    assert_eq!(
        positions.len(),
        batch as usize,
        "select_rows needs one position per batch row"
    );
}

/// [`LanguageModel::last_row_logits`] for a wrapper whose single-sequence
/// forwards are plain delegations to `inner`'s trait methods: the row comes
/// from `inner`'s own last-logits entry points, so the wrapper inherits
/// whatever last-row projection `inner` has (its hook or its overrides).
///
/// Only correct when the wrapper's `forward_with_sequence_id` and
/// `forward_with_embeddings_and_sequence_id` add nothing to `inner`'s. A
/// wrapper that prepares positions, injects features or post-processes the
/// logits implements the hook itself.
///
/// Used by: VLM and audio/omni wrappers around a text `LanguageModel`
/// (`src/vision/`, `src/audio/lfm3_audio/`, `src/models/lfm3_omni_language.rs`)
pub fn last_row_logits_from<M: LanguageModel + ?Sized>(
    inner: &M,
    input_ids: &MlxArray,
    input_embeddings: Option<&MlxArray>,
    seq_id: Option<SequenceId>,
    caches: &mut [KVCache],
    mask: Option<&MlxArray>,
    last_pos: usize,
) -> UniquePtr<MlxArray> {
    match input_embeddings {
        Some(embeddings) => inner.forward_last_logits_with_embeddings_and_sequence_id(
            input_ids,
            Some(embeddings),
            seq_id,
            caches,
            mask,
            last_pos,
        ),
        None => {
            inner.forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
        }
    }
}

pub use crate::prefill_plan::{DEFAULT_PREFILL_CHUNK, prefill_chunk_len};

/// Per-layer KV cache modes for `n_layers` caches under the nominal `mode`,
/// with the Boundary-V upgrade (`MLXCEL_KV_BOUNDARY_V_LAYERS`) applied.
///
/// Used by: the engine's raw-completion client (`engine::DirectEngine`)
pub(crate) fn resolve_kv_cache_layer_modes(mode: KVCacheMode, n_layers: usize) -> Vec<KVCacheMode> {
    let requested = crate::cache::turbo::boundary_v_layers_from_env();
    crate::cache::turbo::resolve_layer_modes(mode, n_layers, requested)
}

/// Trait for language models that can be used for generation
pub trait LanguageModel {
    /// Forward pass through the model
    /// Returns logits of shape [batch, seq_len, vocab_size]
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray>;

    /// Create KV caches for all layers
    fn make_caches(&self) -> Vec<KVCache>;

    /// Inject a resolved per-layer KV cache mode table for model-owned caches.
    ///
    /// Most dense models keep caches in the generator-provided slice and use
    /// the default no-op. Hybrid / sliding / VLM families that own attention
    /// caches internally override this and build those caches from the same
    /// resolved table used for dense external caches.
    fn set_kv_cache_layer_modes(&self, _modes: Vec<KVCacheMode>) {}

    /// Return the currently injected model-owned KV cache mode table, if any.
    fn kv_cache_layer_modes(&self) -> Option<Vec<KVCacheMode>> {
        None
    }

    /// Return the per-layer mode each model-owned cache actually stores, with
    /// `None` for a layer that holds no KV cache at all (a linear-attention,
    /// recurrent, SSM or convolution layer, or a skipped attention block).
    ///
    /// The default is [`Self::kv_cache_layer_modes`] with every entry
    /// stored. Families override it where that is not true: a sliding-window
    /// `RotatingKVCache` stores FP16 for every mode but an aligned
    /// `Turbo4Asym` (see `RotatingKVCache::stored_mode`, issue #2783), a
    /// cache that ignores the mode stores FP16, and a model-owned family
    /// with no mode table reports its real storage instead of `None`, so
    /// per-layer reports count only the layers that really store the
    /// requested mode (issue #2790). A wrapper must forward it.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<KVCacheMode>>> {
        self.kv_cache_layer_modes()
            .map(|modes| modes.into_iter().map(Some).collect())
    }

    /// Get the number of layers
    fn num_layers(&self) -> usize;

    /// Get the EOS token IDs for this model
    fn eos_token_ids(&self) -> Vec<i32>;

    /// Token ids this model must never emit as generated text output.
    ///
    /// Multimodal models reserve placeholder ids (audio / image / video span
    /// markers, e.g. Gemma 4 Unified's `audio_token_id`, `image_token_id`,
    /// `boi_token_id`, ...) purely for INPUT alignment. If one becomes the
    /// argmax at a near-tie decode step it corrupts the text stream
    /// (issue #350). Generation paths mask these to `f32::NEG_INFINITY` in
    /// the per-step [`crate::sampling::TokenBiasMap`] so they can never be
    /// sampled.
    ///
    /// The default is empty: non-multimodal models have nothing to suppress
    /// and pay zero cost (the bias map stays empty and `apply_token_bias`
    /// short-circuits). Only families with reserved output-illegal ids
    /// override this, and they must return ONLY those placeholder ids, never
    /// real EOS or normal text ids.
    ///
    /// Used by: CLI `generate` (`run_generation_mode`) and the server batch
    /// scheduler, which merge the returned ids into the effective
    /// `TokenBiasMap` (via [`crate::sampling::TokenBiasMap::suppress_tokens`])
    /// at generator / scheduler construction.
    fn output_suppressed_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }

    /// Whether this model supports a cache-level chunked prefill: feeding the
    /// prompt through several consecutive multi-token `forward` calls that
    /// continue from the KV caches, instead of one single-pass call.
    ///
    /// Defaults to true: continuing a multi-token forward from cache state is
    /// the same contract the decode loop, multi-token verify, and the server
    /// scheduler's `prefill_chunk_size` path already rely on. Override to
    /// false for models that stash one-shot prompt state on the model which
    /// only the FIRST forward consumes (e.g. multimodal prefills that `take()`
    /// per-layer inputs or a prompt-shaped attention-mask captured at
    /// `prepare_prompt` time), mirroring mlx-vlm's `chunked_prefill_policy`
    /// opt-out (issue #674).
    fn supports_chunked_prefill(&self) -> bool {
        true
    }

    /// Forward pass for a single-sequence prefill whose caller only needs the
    /// logits of one position (`last_pos`, 0-based within this call's
    /// sequence). Returns `[batch, 1, vocab]`.
    ///
    /// The default computes the full `[batch, seq_len, vocab]` logits via
    /// [`Self::forward`] and slices out `last_pos`, which is
    /// behavior-identical to what the prefill call sites previously did
    /// inline. Models with a large vocabulary should override this to project
    /// only the `last_pos` hidden row through the LM head: for a 262k-vocab
    /// gemma-4 at a 32k-token prefill, the full logits tensor is ~17 GiB in
    /// f16 plus a same-size `final_logit_softcapping` copy, none of which is
    /// needed to sample the first generated token (issue #672).
    ///
    /// Used by: the engine's prefill (`Engine::prefill`, through the
    /// sequence-id variants), which every single-sequence decode runs.
    /// Verify/speculative/logprobs paths keep calling [`Self::forward`] for
    /// full per-position logits.
    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(logits) = self.last_row_logits(input_ids, None, None, caches, mask, last_pos) {
            return logits;
        }
        let logits = self.forward(input_ids, caches, mask);
        logits_at_position(&logits, last_pos)
    }

    /// Opt-in hook behind the three `forward_last_logits*` defaults: run the
    /// single-sequence forward up to the final hidden states, slice row
    /// `last_pos`, and project only that row through the final norm, the LM
    /// head and any logit softcap, scale or bias. Returns `[batch, 1, vocab]`.
    ///
    /// A model implements this once instead of overriding the three entry
    /// points. The contract mirrors the forwards the defaults would have run:
    ///
    /// - `input_embeddings == None` must be the forward
    ///   [`Self::forward_with_sequence_id`] runs for `seq_id` (which is
    ///   [`Self::forward`] when `seq_id` is `None`).
    /// - `input_embeddings == Some(_)` must be the forward
    ///   [`Self::forward_with_embeddings_and_sequence_id`] runs.
    /// - Everything applied after the slice must act on each position
    ///   independently, so the row equals the full forward's row.
    /// - To decline a combination (for example a model with no embeddings
    ///   path), return `None` before touching `caches` or any model-owned
    ///   state; the caller then runs the full forward and slices.
    ///
    /// The default declines, which keeps the full-logits behavior. At a 262K
    /// vocabulary the full tensor is about 1 GB per 2048-token prefill piece
    /// and tens of GB in a single pass, none of it sampled (issue #3070).
    ///
    /// Used by: the `forward_last_logits`,
    /// `forward_last_logits_with_sequence_id` and
    /// `forward_last_logits_with_embeddings_and_sequence_id` defaults, and VLM
    /// wrappers that forward it to their text model.
    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        let _ = (input_ids, input_embeddings, seq_id, caches, mask, last_pos);
        None
    }

    /// Forward with pre-computed embeddings (for VLM prefill)
    /// Used by: VisionLanguageModel (Gemma3 VLM)
    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Default: ignore embeddings, use standard forward
        let _ = input_embeddings;
        self.forward(input_ids, caches, mask)
    }

    /// Get embeddings for token IDs (needed by VisionModule for merging)
    /// Used by: VisionModule::get_input_embeddings
    fn embed_tokens(&self, _input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        None // default: not supported
    }

    /// The merged embeddings of a multimodal prompt followed by the text
    /// tokens generated after it, to encode sequence `seq_id` again from its
    /// start (#4381). `prompt` is `[1, T, hidden]`, as the prefill took it.
    ///
    /// A model that keys per-request state on the embeddings array overrides
    /// this to carry that state over to the new array.
    ///
    /// Used by: the RoPE table re-encode of `DirectEngine` and
    /// `BatchScheduler`.
    fn extend_prompt_embeddings(
        &self,
        _seq_id: Option<SequenceId>,
        prompt: &MlxArray,
        generated: &[i32],
    ) -> Option<UniquePtr<MlxArray>> {
        if generated.is_empty() {
            return Some(crate::copy(prompt));
        }
        let ids = crate::from_slice_i32(generated, &[1, generated.len() as i32]);
        let tail = self.embed_tokens(&ids)?;
        let tail = crate::astype(&tail, crate::array_dtype(prompt));
        Some(crate::utils::concatenate(prompt, &tail, 1))
    }

    /// Hand out a shared-buffer handle to this model's input embedding
    /// table for speculative drafters that lazy-bind it.
    ///
    /// Unlike [`Self::embed_tokens`] (which applies the embedding to a
    /// given id tensor), this returns the embedding *module* itself so a
    /// drafter can use it both as an embedding lookup and as a tied LM
    /// head (`UnifiedEmbedding::as_linear`). The returned
    /// [`UnifiedEmbedding`] shares the underlying MLX buffers with the
    /// target (lazy-array share via `UnifiedEmbedding::clone_shared` — no
    /// element copy) and stays valid for the lifetime of the speculative
    /// session.
    ///
    /// The default returns `None`; only targets that can pair with a
    /// lazy-bind drafter override it. Concretely, the upstream
    /// `z-lab/Qwen3.5-4B-DFlash` checkpoint omits `embed_tokens.weight`
    /// and the Rust DFlash drafter resolves it here during
    /// [`crate::drafter::Drafter::bind`].
    ///
    /// Used by: DFlash drafter lazy-bind path; Gemma 4 MTP assistant
    /// binding; Qwen 3.5 target family; Gemma 4 target family
    fn embed_tokens_module(&self) -> Option<crate::layers::UnifiedEmbedding> {
        None // default: not supported
    }

    /// Number of residual streams this model carries before its final mixer
    /// (`hc_count` on `qwen4_exp`); `None` for a family without them.
    ///
    /// Used by: the `qwen4_exp_mtp` drafter's `validate_target_compat`.
    fn residual_stream_count(&self) -> Option<usize> {
        None
    }

    /// Whether this single-stream target feeds a DFlash2 drafter of the
    /// one-row-per-tap layout each tap layer's residual output, and expects
    /// the drafter to run its whole trained block every round (Muse Glimmer
    /// with its `DFlash2DraftModel` drafters, issue #4133, as muse-inference
    /// runs them). `false` keeps that layout to `qwen4_exp` targets, whose
    /// mixer collapses the streams first, so a plain target of the same
    /// widths cannot admit a drafter trained on another family.
    ///
    /// Used by: the Raon DFlash2 drafter's `validate_target_compat` and `bind`.
    fn feeds_dflash2_layer_outputs(&self) -> bool {
        false
    }

    /// Hand out a shared-buffer handle to this model's output projection
    /// when the projection is untied from the input embedding table.
    ///
    /// Some DFlash checkpoints (for example `z-lab/Qwen3.5-27B-DFlash`)
    /// omit both `embed_tokens.weight` and `lm_head.weight`; upstream Python
    /// binds both modules from the target at runtime, falling back to
    /// `embed_tokens.as_linear` only when the target has no explicit head.
    /// The default returns `None` so tied-embedding models keep using the
    /// embedding table path.
    ///
    /// Used by: DFlash drafter lazy-bind path for untied Qwen 3.5 targets.
    fn lm_head_module(&self) -> Option<crate::layers::UnifiedLinear> {
        None // default: tied or unsupported
    }

    /// Hand out the target's final RMSNorm to a native MTP drafter.
    fn final_norm_module(&self) -> Option<crate::layers::RMSNorm> {
        None
    }

    /// The embedding, `embed_norm`, LM head and shape an Inkling 2 target
    /// lends its bundled DSpark drafter (issue #3374). `None` for every other
    /// family, which the drafter's bind refuses by name.
    ///
    /// Used by: `drafter::inkling2_dspark::Inkling2DsparkDraftModel` (bind and
    /// `validate_target_compat`); implemented by Inkling 2 and its VL wrapper.
    fn inkling2_dspark_binding(
        &self,
    ) -> Option<crate::drafter::inkling2_dspark::Inkling2DsparkBinding> {
        None
    }

    /// The token table, LM head and shape a DeepSeek-V4.1 DSpark drafter binds
    /// to (issue #3262). `None` for every other family, which the drafter's
    /// `bind` refuses by name.
    ///
    /// Used by: `mlxcel::models::deepseek_v41_dspark::DeepseekV41DsparkDrafter`
    /// (bind and `validate_target_compat`); implemented by DeepSeek-V4.1 and
    /// its VL wrapper.
    fn deepseek_v41_dspark_binding(&self) -> Option<crate::drafter::DeepseekV41DsparkBinding> {
        None
    }

    /// Called once after prefill completes and before decode starts.
    /// Used by models that need to adjust internal state between phases.
    ///
    /// Only an embedding (VLM) prefill runs it, and only after that
    /// prefill's logits are evaluated, so an override may replace weight
    /// arrays the prefill graph referenced (#2177). No family overrides it at
    /// this commit; `LoadedModel`, `VisionModel` and the `&M` blanket impl
    /// delegate to the wrapped model.
    ///
    /// Used by: `Engine::prefill`, its only caller.
    fn after_prefill(&self) {}

    /// Drop the trailing `excess` pad positions a padded prefill piece wrote
    /// into this model's own state (issues #1755, #2170).
    ///
    /// `seq` selects the state: `None` is the fallback single-sequence slot
    /// the CLI generate paths and the speculative verify use, `Some(seq_id)`
    /// is the per-sequence state of a scheduler sequence. The batch scheduler
    /// calls this after every padded prefill piece whenever the model's own
    /// [`Self::sequence_state_layout`] is
    /// [`crate::cache::SequenceStateBackend::ModelOwned`], because the
    /// `CachePool` entry of such a sequence holds no per-layer `KVCache` for
    /// its own trim to reach. On return the addressed state must be what an
    /// unpadded prefill of the same tokens would have left: every layer's
    /// `offset` equal to the real token count, and no pad K/V left anywhere a
    /// later step can read. Recurrent state that absorbed the pad positions
    /// cannot be rewound; the families that keep such state decline padding
    /// through [`Self::supports_padded_prefill`] and reset it here.
    ///
    /// The default keeps no model-owned state: the fallback slot has nothing
    /// to trim, a non-batching model's internal state is the one sequence the
    /// scheduler runs (nothing to trim either), and a batching model keeps one
    /// state per `SequenceId` the default cannot address, so `Some` returns
    /// `Err` there; a model-owned family that keeps
    /// [`Self::supports_padded_prefill`] `true` must override this. The
    /// scheduler aborts the request on `Err` rather than decode from a
    /// desynchronized offset; the CLI logs it.
    ///
    /// Not a decode rewind: [`Self::rewind_decode_appends`] unwinds the
    /// scheduler's speculative single-token appends exactly and stays separate.
    ///
    /// Used by: `Engine::prefill` / `Engine::score` (a padded plan piece's
    /// `trim_excess`), the speculative verify padding, and the server
    /// scheduler's `trim_padded_prefill`.
    fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
        match seq {
            Some(seq_id) if self.supports_batching() => Err(format!(
                "model-owned sequence {seq_id} cannot drop {excess} pad positions: the model \
                 does not implement trim_state"
            )),
            _ => Ok(()),
        }
    }

    /// Whether [`Self::rewind_decode_appends`] can unwind the speculative
    /// single-token appends of the batch scheduler's decode lookahead from
    /// this model's own per-sequence state (issue #2159).
    ///
    /// The scheduler pipelines decode for a family whose
    /// [`Self::sequence_state_layout`] is model-owned, or whose
    /// [`Self::kv_cache_captures_sequence_state`] is `false`, only when this
    /// is `true`; every other such family stays on synchronous decode.
    /// `true` promises that a rewind of up to
    /// [`crate::cache::DECODE_LOOKAHEAD_MAX_SPECULATIVE_APPENDS`] appends is
    /// exact for every layer, including a sliding window that has wrapped.
    ///
    /// Used by: server batch scheduler `lookahead_params`.
    fn supports_decode_lookahead_rewind(&self) -> bool {
        false
    }

    /// Whether [`Self::rewind_decode_appends`] can unwind the rejected tail
    /// of a speculative verify block ([`crate::engine::Engine::verify`]
    /// followed by `Engine::unwind_appends`) from this model's own
    /// per-sequence state, for a family whose state the pool trim cannot reach
    /// (a model-owned layout, or [`Self::kv_cache_captures_sequence_state`]
    /// `false`).
    ///
    /// Defaults to `false`, and is deliberately independent of
    /// [`Self::supports_decode_lookahead_rewind`]: the lookahead rewinds whole
    /// single-token forwards, while a verify block rejects positions inside
    /// one multi-token forward, so a family that logs one entry per forward
    /// (Baichuan) or per overwritten row (Gemma 3) cannot unwind a block
    /// through the same hook. A model answers `true` only when its rewind
    /// can stop anywhere inside a block: `qwen4_exp` captures the rewind state
    /// for the forwards the engine marks speculative
    /// ([`crate::cache::speculative_append_active`]) and replays its
    /// GatedDeltaNet and PLE state over the accepted prefix (issue #2880).
    ///
    /// Used by: `prompt_lookup_unsupported_reason`,
    /// `Engine::verify_rounds_unsupported`.
    fn supports_speculative_verify_rewind(&self) -> bool {
        false
    }

    /// Whether the scheduler's KV cache slice holds this model's whole
    /// per-token sequence state, so trimming or detaching that slice is the
    /// whole story for the sequence.
    ///
    /// `true`, the default, for a pure transformer and for a model-owned
    /// family (its own `sequence_state_layout()` gates already apply). A
    /// dense family that keeps additional model-owned per-token state next to
    /// its KV caches returns `false`: Baichuan-M1's K/V convolution state is
    /// the case this exists for (#2567). Such a family pipelines decode only
    /// when it also implements [`Self::supports_decode_lookahead_rewind`] and
    /// [`Self::rewind_decode_appends`], which [`crate::engine::Engine`] then
    /// calls on every lookahead teardown; the server's whole-prefix prompt
    /// cache and its disaggregated KV handoff decline it, because a restored
    /// KV prefix would arrive without that state.
    ///
    /// Used by: `Engine::can_unwind_lookahead`, `Engine::unwind_appends`,
    /// server prompt-cache adopt/donate and `handoff_supported`.
    fn kv_cache_captures_sequence_state(&self) -> bool {
        true
    }

    /// Unwind the last `n` single-token decode appends from the model-owned
    /// state of scheduler sequence `seq_id`, leaving every layer as it was
    /// before them (issue #2159).
    ///
    /// Called on every decode lookahead teardown for a model that reports
    /// [`Self::supports_decode_lookahead_rewind`]. `Err` means the state may
    /// no longer match the sequence's tokens; the scheduler fails the request
    /// rather than decode or donate from it. The default refuses.
    ///
    /// Used by: server batch scheduler `apply_lookahead_trim`.
    fn rewind_decode_appends(&self, seq_id: SequenceId, n: i32) -> Result<(), String> {
        Err(format!(
            "model-owned sequence {seq_id} cannot rewind {n} decode appends: the model does \
             not implement rewind_decode_appends"
        ))
    }

    /// Reset model-owned fallback runtime state before a fresh single-row
    /// run that carries no `SequenceId`.
    ///
    /// Most models store all request-local state in the `KVCache` slice the
    /// engine's pool owns, so the default is a no-op. Models that keep a
    /// fallback cache slot on `&self` (for a bare `forward` without a
    /// `SequenceId`, as some tests and benchmarks run) override this to clear
    /// that slot without touching the per-sequence maps the engine resets
    /// through [`Self::prepare_sequence_state`] and
    /// [`Self::release_sequence_state_by_id`] on open and close (#2176).
    fn reset_runtime_state(&self) {}

    /// Release any model-owned sequence state associated with the provided
    /// external cache slice before the scheduler drops that cache set.
    ///
    /// Used by: Qwen3.5 mixed-cache map cleanup, server batch scheduler
    fn release_sequence_state(&self, _caches: &mut [KVCache]) {}

    /// Prepare model-owned/runtime sequence state before the scheduler starts
    /// using this `SequenceId`.
    fn prepare_sequence_state(&self, _seq_id: SequenceId) {}

    /// Fallible [`Self::prepare_sequence_state`]: the hook
    /// [`crate::engine::Engine::open`] calls. The default runs the
    /// infallible hook and succeeds, which is right for every model that
    /// keeps its state in process. A model whose preparation can be refused
    /// by another party (the remote pipeline coordinator, whose stages may
    /// decline a `PrepareSequence`) overrides this so the refusal fails only
    /// that sequence: the engine releases what it allocated and returns an
    /// `EngineError::Prepare`, and the scheduler answers the request with the
    /// error instead of the model worker aborting (#2714, #2727).
    fn try_prepare_sequence_state(&self, seq_id: SequenceId) -> Result<(), String> {
        self.prepare_sequence_state(seq_id);
        Ok(())
    }

    /// Release model-owned/runtime sequence state by its scheduler `SequenceId`.
    fn release_sequence_state_by_id(&self, _seq_id: SequenceId) {}

    /// Set the reasoning effort a sequence's forward runs at, for a model
    /// whose weights steer by it (Raon-1 mini's `reasoning_effort_steering`,
    /// #3435). `seq_id == None` sets the model default that every sequence
    /// without its own setting uses; `level == None` selects the config's
    /// default level. The effort changes hidden states, not the prompt, so
    /// the caller keys any prefix reuse by it as well.
    ///
    /// Models that do not steer ignore it, which is the default.
    ///
    /// # Errors
    /// Returns a client-facing message when the level is not one this model
    /// accepts; the caller fails that request before prefill.
    fn set_sequence_reasoning_effort(
        &self,
        _seq_id: Option<SequenceId>,
        _level: Option<&str>,
    ) -> Result<(), String> {
        Ok(())
    }

    /// The level `seq_id` set through [`Self::set_sequence_reasoning_effort`],
    /// so a caller that moves a request to a new id (preemption) can carry it
    /// over. `None` for models that do not steer and for a sequence at the
    /// model default.
    fn sequence_reasoning_effort(&self, _seq_id: SequenceId) -> Option<String> {
        None
    }

    /// Which RoPE frequency table a prompt of `total_prompt_len` tokens will be
    /// rotated with, when this model chooses one from the sequence length.
    ///
    /// `None`, the default, means every position uses the same table, so any
    /// cached prefix of this model is reusable by any request. A model that
    /// switches tables returns a small opaque tag: two requests that get the
    /// same tag agree on every position's rotation, and two that do not must
    /// never share KV.
    ///
    /// Phi-3 / Phi-4 LongRoPE is the case this exists for. It rotates with
    /// `short_factor` while the sequence fits in
    /// `original_max_position_embeddings` and with `long_factor` above it, so a
    /// prefix that one request encoded under the short table is not valid input
    /// for a longer request that will read it under the long table, and the
    /// reverse holds too. Restoring across that boundary leaves one KV cache
    /// holding keys built from two tables, which reads as fluent-looking
    /// repetition rather than as an error.
    ///
    /// The tag is an identity, not an ordering: callers may only compare tags
    /// for equality. It is derived from the length of the whole prompt, which is
    /// what selects the table (see [`crate::prefill_span`]), so a caller must
    /// pass the request's full prompt length and not the length of the prefix it
    /// is trying to reuse.
    ///
    /// Used by: the server prompt cache, which folds the tag into its bucket
    /// identity so a lookup only ever matches entries stored under the same tag.
    fn rope_table_regime(&self, total_prompt_len: usize) -> Option<u8> {
        self.rope_table_threshold()
            .map(|threshold| u8::from(total_prompt_len > threshold))
    }

    /// The longest sequence this model rotates with its first RoPE table,
    /// when it switches to another one above that length. `None`, the
    /// default, means one table serves every length.
    ///
    /// A wrapper around a text model must delegate this: every driver that
    /// decodes reads it to re-encode a sequence whose generation grows past
    /// the threshold ([`crate::engine::rope_reencode`]), and
    /// [`Self::rope_table_regime`] is derived from it.
    fn rope_table_threshold(&self) -> Option<usize> {
        None
    }

    /// Whether this model can donate and restore exact-prefix model-owned
    /// state snapshots for cross-request prompt-cache reuse.
    fn supports_snapshot_reuse(&self) -> bool {
        false
    }

    /// Capture an exact-prefix snapshot for a scheduler-owned sequence.
    ///
    /// Models that return `true` from [`Self::supports_snapshot_reuse`] should
    /// override this and return a full copy of the recurrent/model-owned state
    /// for `seq_id`. The default keeps all existing families on the legacy
    /// dense/paged KV-cache donation path.
    fn snapshot_sequence_state(
        &self,
        _seq_id: SequenceId,
        _token_len: usize,
    ) -> Option<ModelStateSnapshot> {
        None
    }

    /// Restore a previously captured exact-prefix snapshot into `seq_id`.
    fn restore_sequence_state(
        &self,
        _seq_id: SequenceId,
        _snapshot: &ModelStateSnapshot,
    ) -> Result<(), String> {
        Err("model does not support exact-prefix state snapshots".to_string())
    }

    /// Whether `snapshot` can be restored covering only its first
    /// `target_len` tokens instead of all of them (issue #1145).
    ///
    /// This is the model's own answer, not something the prompt-cache store
    /// may infer from a family name: only the model knows how its per-layer
    /// state is laid out and whether dropping a tail is mechanically sound.
    /// The default is `false`, so a family opts in explicitly. That default
    /// is the safe one for the recurrent families (GatedDeltaNet, Mamba and
    /// the SSM hybrids), whose state is a fixed-size summary of every token
    /// consumed and cannot be rewound to an earlier boundary at all.
    ///
    /// Implementors must answer for the state actually stored in `snapshot`,
    /// per layer, at this specific `target_len`. A blanket `true` would let
    /// the caller install a corrupt cache.
    fn snapshot_truncatable_to(&self, _snapshot: &ModelStateSnapshot, _target_len: usize) -> bool {
        false
    }

    /// Restore `snapshot` into `seq_id` covering only its first `target_len`
    /// tokens.
    ///
    /// Callers must have had [`Self::snapshot_truncatable_to`] agree for the
    /// same snapshot and length first. Implementors should still re-check
    /// rather than trust the caller, and return `Err` instead of installing a
    /// partially truncated state.
    fn restore_sequence_state_truncated(
        &self,
        _seq_id: SequenceId,
        _snapshot: &ModelStateSnapshot,
        _target_len: usize,
    ) -> Result<(), String> {
        Err("model does not support truncated state snapshot restore".to_string())
    }

    /// The turn-boundary state checkpoint of `snapshot` (issue #3047): the
    /// part of the state that cannot be rebuilt from a longer snapshot of the
    /// same conversation, or `None` when this model does not split its state.
    ///
    /// A hybrid model's attention KV and per-token index rows for a prefix
    /// are the leading rows of the same tensors in any longer snapshot whose
    /// rows were computed by the same prefill, so they need not be stored
    /// again at every turn. Its recurrent and convolution state is a summary
    /// of every token consumed and cannot be rewound, so that part is what
    /// the checkpoint keeps. The default is `None`, which keeps a family on
    /// whole snapshots only.
    fn state_checkpoint_from_snapshot(
        &self,
        _snapshot: &ModelStateSnapshot,
    ) -> Option<ModelStateSnapshot> {
        None
    }

    /// Restore into `seq_id` the state for `checkpoint.token_len()` tokens,
    /// built from a checkpoint made by [`Self::state_checkpoint_from_snapshot`]
    /// and a longer whole snapshot `donor` of the same conversation (issue
    /// #3047): the donor's attention state truncated to the checkpoint's
    /// length, and the checkpoint's recurrent state.
    ///
    /// The caller guarantees that the donor's first `checkpoint.token_len()`
    /// tokens are the checkpoint's tokens and that both were produced by the
    /// same prefill computation over them. Implementors validate everything
    /// they can see (family, lengths, layer layout) and return `Err` instead
    /// of installing a partial state.
    fn restore_sequence_state_from_checkpoint(
        &self,
        _seq_id: SequenceId,
        _checkpoint: &ModelStateSnapshot,
        _donor: &ModelStateSnapshot,
    ) -> Result<(), String> {
        Err("model does not support turn-boundary state checkpoints".to_string())
    }

    /// What each layer keeps per sequence, for a family whose state the
    /// scheduler owns (issue #3254, ADR 0010).
    ///
    /// `Some` moves the family's per-sequence state out of its wrapper: the
    /// pool builds one [`crate::cache::LayerState`] per layer
    /// ([`Self::make_layer_state`]), keeps it in the sequence's
    /// [`crate::cache::SequenceCacheSet`] and hands it to
    /// [`Self::forward_layer_state`], and the prompt cache snapshots, restores
    /// and truncates it without per-family code. The table has one entry per
    /// layer, and storage reporting ([`Self::kv_cache_storage_modes`]) derives
    /// from the same entries.
    ///
    /// `None`, the default, keeps the family on its current path: dense or
    /// paged `KVCache` rows, or state inside the model.
    ///
    /// Used by: the default [`Self::sequence_state_layout`] and
    /// [`Self::make_layer_state`], and the server prompt cache.
    fn layer_state_kinds(&self) -> Option<Vec<crate::cache::LayerStateKind>> {
        None
    }

    /// Fresh per-layer state for one sequence of a scheduler-owned family.
    ///
    /// The default builds it from [`Self::layer_state_kinds`] and the modes
    /// [`Self::kv_cache_layer_modes`] holds at the time of the call, and gives
    /// every sliding layer a decode undo log when the family reports
    /// [`Self::supports_decode_lookahead_rewind`]. A family overrides it to
    /// declare recurrent tensor slots or to reuse its own cache builder.
    ///
    /// Used by: `CachePool::allocate_with_layout` and the prompt cache's
    /// snapshot restore, which fills a fresh vector before installing it.
    fn make_layer_state(&self) -> Option<Vec<crate::cache::LayerState>> {
        let kinds = self.layer_state_kinds()?;
        let modes = self.kv_cache_layer_modes();
        let undo_depth = if self.supports_decode_lookahead_rewind() {
            crate::cache::DECODE_LOOKAHEAD_MAX_SPECULATIVE_APPENDS
        } else {
            0
        };
        Some(crate::cache::LayerState::for_kinds(
            &kinds,
            modes.as_deref(),
            undo_depth,
        ))
    }

    /// The snapshot vocabulary of a scheduler-owned family: the family tag and
    /// the tensor names its per-layer state is stored under. `None` for a
    /// family that does not donate snapshots.
    ///
    /// Used by: the server prompt cache's generic snapshot code.
    fn layer_state_snapshot_spec(&self) -> Option<crate::cache::LayerStateSnapshotSpec> {
        None
    }

    /// Per-layer token lengths mirrored into the paged shadow state for a
    /// scheduler-owned sequence.
    ///
    /// The default reports [`crate::cache::LayerState::visible_len`] for each
    /// layer. A family whose non-KV state grows with absolute position (for
    /// example DeepSeek V4's pooling caches) overrides this to report the
    /// monotonic token offset instead.
    fn layer_state_paged_lengths(&self, layers: &[crate::cache::LayerState]) -> Vec<usize> {
        layers
            .iter()
            .map(crate::cache::LayerState::visible_len)
            .collect()
    }

    /// The forward of a scheduler-owned family over the per-layer state the
    /// pool holds: `rows[i]` is the state of row `i` of `request.input_ids`.
    ///
    /// One row is a single-sequence forward (a prefill piece or a decode
    /// step) and honours `request.last_pos`; several rows are a batched decode
    /// step or a batched prefill cohort. The forward leaves every row's state
    /// advanced by the tokens it consumed and schedules any pending decode
    /// undo rows before returning. `Err` promises that no row was advanced,
    /// or that the rows are discarded with the request.
    ///
    /// Used by: `Engine::step`, the engine's prefill and verify entries, and
    /// the scheduler's planned prefill, for every sequence whose pool entry
    /// holds layer state.
    fn forward_layer_state(
        &self,
        _request: &crate::cache::LayerStateForward<'_>,
        _rows: &mut [&mut [crate::cache::LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        Err("model does not run on scheduler-owned layer state".to_string())
    }

    /// Whether sequence `seq_id` is eligible to donate a prompt-cache snapshot
    /// on the generic scheduler-owned path. Defaults to `true`; a family that
    /// declines snapshots while per-sequence side state (e.g. image/video
    /// MRoPE positions) is present overrides this to return `false`.
    fn can_snapshot_sequence(&self, _seq_id: crate::cache::SequenceId) -> bool {
        true
    }

    /// Notification that scheduler-owned layer state for `seq_id` was just
    /// replaced from a prompt-cache snapshot or checkpoint. Families that keep
    /// per-sequence side state bound to the previous forward (such as a
    /// speculative rollback log) clear it here.
    fn on_layer_state_restored(&self, _seq_id: crate::cache::SequenceId) {}

    /// Rewind the last `n` appended positions of scheduler-owned `layers` for
    /// `seq_id`.
    ///
    /// By default this delegates to [`Self::rewind_layer_state_decode_appends`].
    /// Families whose speculative rewind needs per-sequence side state keyed by
    /// `seq_id` (such as Qwen4-Exp's rollback log) override this hook; families
    /// whose rewind operates solely on `layers` (such as Inkling) override
    /// [`Self::rewind_layer_state_decode_appends`].
    fn rewind_layer_state(
        &self,
        _seq_id: crate::cache::SequenceId,
        layers: &mut [crate::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        self.rewind_layer_state_decode_appends(layers, n)
    }

    /// Unwind the last `n` decode or speculative-verify appends over a
    /// sequence's scheduler-owned layer state.
    ///
    /// The default rewinds each layer via [`crate::cache::LayerState::rewind_decode_appends`].
    /// Families with custom verify-block rewind over paired KV + recurrent
    /// state (such as Inkling) override this hook.
    ///
    /// Used by: [`Self::rewind_layer_state`], `Engine::unwind_appends`,
    /// `Pooled::rewind_decode_appends`.
    fn rewind_layer_state_decode_appends(
        &self,
        layers: &mut [crate::cache::LayerState],
        n: i32,
    ) -> Result<(), String> {
        if n <= 0 {
            return Ok(());
        }
        for (layer_idx, layer) in layers.iter_mut().enumerate() {
            layer
                .rewind_decode_appends(n)
                .map_err(|err| format!("layer {layer_idx}: {err}"))?;
        }
        Ok(())
    }

    /// Whether a scheduler-owned sequence of this family is stored as
    /// window-bounded paged blocks (issue #3256): every `Full` layer a
    /// pool-backed `KVCache`, every `Sliding` layer a
    /// [`crate::cache::PagedSlidingKVCache`], in the pool's shared block pool.
    ///
    /// `true` only for a family whose forward runs on those layer variants,
    /// and only while every layer stores FP16 (Int8 and Turbo sequences are
    /// never pool-backed). The pool then allocates the sequence on the paged
    /// backend whatever the decode storage setting says, since one sequence
    /// has one backend.
    ///
    /// Used by: `CachePool::allocate_with_layout`.
    fn supports_paged_sliding_state(&self) -> bool {
        false
    }

    /// Per-layer paged KV geometry for the startup memory plan (issue #3664).
    ///
    /// `None` (the default) keeps the uniform sizing every family had before:
    /// one per-block cost derived from the architecture's marginal KV rate and
    /// one slab size for all layers. A family whose layers differ (sliding
    /// windows, per-layer head counts or head dimensions) returns one entry
    /// per layer so the planner sizes each layer's slab and the block budget
    /// from the real footprint. A wrapper must forward it.
    ///
    /// Used by: `mlxcel` server startup (`memory_estimate` slab sizing and
    /// the CUDA memory plan).
    fn paged_layer_geometry(&self) -> Option<Vec<crate::cache::PagedLayerGeometry>> {
        None
    }

    /// Describe how one sequence's runtime state should be allocated.
    ///
    /// A family that reports [`Self::layer_state_kinds`] is scheduler-owned.
    /// Otherwise the default follows the `supports_batching()` split: dense
    /// external KV caches for a batching model, model-owned state for one
    /// that cannot batch.
    ///
    /// Used by: `CachePool::allocate()`
    fn sequence_state_layout(&self) -> crate::cache::SequenceStateLayout {
        let num_layers = self.num_layers();
        if self.layer_state_kinds().is_some() {
            return crate::cache::SequenceStateLayout::scheduler_owned(num_layers);
        }
        if self.supports_batching() {
            crate::cache::SequenceStateLayout::dense_kv_cache(num_layers)
        } else {
            crate::cache::SequenceStateLayout::model_owned(num_layers)
        }
    }

    /// Whether this model supports tile-aligned padded prefill on M5+ hardware.
    ///
    /// Pure transformer models whose K/V lives in the external `KVCache` slice
    /// return `true` (the default) because padding tokens only reach that
    /// slice, which the caller trims afterwards.
    ///
    /// That reasoning does not hold for a family whose
    /// [`Self::sequence_state_layout`] is model-owned: the scheduler's
    /// `CachePool` entry for such a sequence holds no `KVCache`, so its trim
    /// reaches nothing and the pad positions stay in the model's own caches.
    /// A model-owned family may answer `true` only if it also implements
    /// [`Self::trim_state`] (server with `Some`, CLI fallback with `None`)
    /// (CLI) so that both rewind its own state; otherwise it must answer
    /// `false` (issue #1755).
    ///
    /// Hybrid SSM models (NemotronH, Jamba, Mamba, etc.) return `false`
    /// because padding tokens corrupt the internal recurrent state (conv /
    /// SSM state) in a way that cannot be safely trimmed, and the resulting
    /// NaN/inf values can corrupt the Metal GPU state.
    fn supports_padded_prefill(&self) -> bool {
        true
    }

    /// Whether tile-aligned padded prefill can safely use the model's implicit
    /// causal attention path without building an explicit array mask.
    ///
    /// This is only valid for standard causal transformer prefill where:
    /// - padding tokens are appended after the real prompt
    /// - outputs from padded positions are discarded
    /// - external/internal caches are trimmed back to the real prompt length
    ///
    /// Hybrid/recurrent models and models with custom prefill mask semantics
    /// should keep returning `false`.
    fn supports_maskless_padded_prefill(&self) -> bool {
        false
    }

    /// Whether this model supports batched decode for continuous batching.
    ///
    /// Standard transformer models return `true` (the default) because their
    /// state lives entirely in the external `KVCache` slice. SSM and hybrid
    /// models may also return `true` when their recurrent state is keyed by
    /// sequence id and their batched forward preserves row isolation.
    ///
    /// Used by: CachePool (to reject unsupported models), server scheduler
    fn supports_batching(&self) -> bool {
        true
    }

    /// Whether multi-row decode shares model weights in one forward graph.
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::PerRowFallback
    }

    /// Whether the server batch scheduler may use the paged decode backend
    /// for this model family.
    ///
    /// This is stricter than `supports_batching()`: a model can participate in
    /// batched decode while still opting out of paged decode until its
    /// attention path, cache semantics, and operational validation are ready.
    fn supports_paged_decode_backend(&self) -> bool {
        false
    }

    /// Whether this model supports full-sequence batched prefill.
    ///
    /// This is stricter than decode batching. A model may support
    /// `forward_batched()` for `[B, 1]` decode while not supporting
    /// `[B, T]` prompt prefill with shared graph execution.
    ///
    /// The default is `false` so server prefill keeps using the standard
    /// single-sequence path unless a model explicitly opts in with a
    /// true full-prompt batched implementation.
    ///
    /// Used by: BatchScheduler batched prefill gate
    fn supports_batched_prefill(&self) -> bool {
        false
    }

    /// Whether the batched-prefill planner may right-pad a cohort of
    /// different prompt lengths to one length.
    ///
    /// Defaults to [`Self::supports_padded_prefill`]. A scheduler-owned
    /// family whose layer state rewinds the pad positions
    /// (`LayerState::rewind_padded_prefill`) can answer `true` here while
    /// keeping single-prompt tile padding, which also reads
    /// `supports_padded_prefill`, off.
    ///
    /// Used by: BatchScheduler cohort planning and `run_padded_batched_prefill`.
    fn supports_padded_cohort_prefill(&self) -> bool {
        self.supports_padded_prefill()
    }

    /// Single-sequence forward with optional scheduler sequence identity.
    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let _ = seq_id;
        self.forward(input_ids, caches, mask)
    }

    /// Fallible [`Self::forward_with_sequence_id`]: the forward the engine
    /// runs for a single-row decode step, a verify pass and a scoring pass.
    ///
    /// The default runs the infallible forward and succeeds, which is right
    /// for every model that computes in process: its failures are MLX
    /// throws, caught at the eval. A model whose forward runs somewhere else
    /// and can fail there (the remote pipeline coordinator, whose stage may
    /// answer with an error or time out) overrides this and returns the
    /// failure as a client-safe message; the engine turns it into
    /// `EngineError::Forward` and the scheduler fails only that request
    /// (#2727). An `Err` promises that the sequence's state was not
    /// advanced, or was discarded with the request, so the caller has
    /// nothing to unwind.
    fn try_forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        Ok(self.forward_with_sequence_id(input_ids, seq_id, caches, mask))
    }

    /// Sequence-aware counterpart of [`Self::forward_last_logits`].
    ///
    /// Server prefills need model-owned state keyed by `seq_id`, but only the
    /// last real row is sampled. The default preserves the prior behavior by
    /// forwarding the whole sequence and slicing; large-vocabulary recurrent
    /// models can override it to slice hidden states before the LM head.
    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(logits) = self.last_row_logits(input_ids, None, seq_id, caches, mask, last_pos)
        {
            return logits;
        }
        let logits = self.forward_with_sequence_id(input_ids, seq_id, caches, mask);
        logits_at_position(&logits, last_pos)
    }

    /// Fallible [`Self::forward_last_logits_with_sequence_id`], the prefill
    /// forward the engine runs; see [`Self::try_forward_with_sequence_id`]
    /// for the contract (#2727). The default wraps the infallible hook.
    fn try_forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Result<UniquePtr<MlxArray>, String> {
        Ok(self.forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos))
    }

    /// Embedding-prefill forward with optional scheduler sequence identity.
    fn forward_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let _ = seq_id;
        self.forward_with_embeddings(input_ids, input_embeddings, caches, mask)
    }

    /// Embedding-prefill counterpart of
    /// [`Self::forward_last_logits_with_sequence_id`].
    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        // The hook's `None` embeddings mean the text forward, which is not
        // what this entry runs when a caller passes no embeddings.
        if input_embeddings.is_some()
            && let Some(logits) =
                self.last_row_logits(input_ids, input_embeddings, seq_id, caches, mask, last_pos)
        {
            return logits;
        }
        let logits = self.forward_with_embeddings_and_sequence_id(
            input_ids,
            input_embeddings,
            seq_id,
            caches,
            mask,
        );
        logits_at_position(&logits, last_pos)
    }

    /// Synchronize model-owned sequence storage into the runtime backend state.
    fn sync_sequence_storage(
        &self,
        seq_id: SequenceId,
        cache_pool: &mut CachePool,
    ) -> Result<(), String> {
        cache_pool.sync_paged_state_with_dense(seq_id)
    }

    /// Batched forward with the scheduler's sequence identities.
    ///
    /// `seq_ids[i]` names the sequence whose per-model state row `i` uses; a
    /// family whose per-sequence state lives inside the model (Llama 4,
    /// Gemma 4, Muse Glimmer, the VLM wrappers) overrides this so
    /// each row resolves its own state. A scheduler-owned family (Gemma 3,
    /// Qwen 3.5) is forwarded through [`Self::forward_layer_state`] instead. The default ignores the ids and runs
    /// `forward_batched`. Storage is a property of each row's cache
    /// (`KVCache::attend`, ADR 0008), so there is no per-step storage hint:
    /// the `DecodeBatchContext` argument this entry used to take was removed
    /// in #2172 once no family read it.
    ///
    /// Used by: `Engine::step` and `Engine::prefill_cohort` for every batch of
    /// more than one row.
    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let _ = seq_ids;
        self.forward_batched(input_ids, batch_caches, mask)
    }

    /// Fallible [`Self::forward_batched_with_ids`], the forward the engine
    /// runs for a decode step or a prefill cohort of more than one row; see
    /// [`Self::try_forward_with_sequence_id`] for the contract (#2727). An
    /// `Err` fails every row of the batch. The default wraps the infallible
    /// hook.
    fn try_forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> Result<UniquePtr<MlxArray>, String> {
        Ok(self.forward_batched_with_ids(input_ids, seq_ids, batch_caches, mask))
    }

    /// [`Self::try_forward_batched_with_ids`] for a prefill cohort that samples
    /// one position per row: `[B, 1, vocab]` logits, row `r` at
    /// `positions[r]`.
    ///
    /// A cohort samples one position per row, so a family that implements
    /// this skips the LM head over every other prompt position (at a 128k
    /// vocabulary, 16384 padded tokens are 3.9 GiB of logits). The body is
    /// the family's batched forward with
    /// [`RowSelection::PerRow`] handed to [`select_rows`] before the LM head;
    /// a wrapper forwards the call to its inner model.
    ///
    /// `None`, the default, declines, and the engine then runs
    /// [`Self::try_forward_batched_with_ids`] and selects the positions from
    /// its logits. An implementation must decline before it changes any
    /// cache, because the same rows are forwarded again. `Some(Err)` fails
    /// every row of the cohort. `positions` holds one entry per row, each
    /// inside the input.
    ///
    /// A scheduler-owned family does not need it: its positions arrive in
    /// [`crate::cache::LayerStateForward::row_last_pos`].
    ///
    /// Used by: `Engine::prefill_cohort`.
    fn forward_batched_last_rows(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: &[usize],
    ) -> Option<Result<UniquePtr<MlxArray>, String>> {
        let _ = (input_ids, seq_ids, batch_caches, mask, positions);
        None
    }

    /// Batched decode: process B sequences in one forward pass.
    ///
    /// `input_ids` has shape `[B, 1]` where B is the batch size (one new
    /// token per active sequence). `batch_caches[i]` is the per-layer KV
    /// cache slice for the i-th sequence.
    ///
    /// Returns logits of shape `[B, 1, vocab_size]`.
    ///
    /// The default implementation falls back to a loop that calls
    /// `forward()` once per sequence and stacks the results. Models that
    /// override this (e.g. Llama3) batch the compute-bound layers
    /// (embedding, norm, FFN) and only run attention per-sequence, which
    /// amortizes weight-loading bandwidth across the batch.
    ///
    /// Used by: BatchScheduler (server continuous batching)
    #[allow(clippy::needless_range_loop)]
    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let b = batch_caches.len();
        if b == 0 {
            return ffi::zeros(&[0, 1, 1], crate::dtype::FLOAT32);
        }
        if b == 1 {
            // Fast path: single sequence, no slicing/stacking overhead
            let logits = self.forward(input_ids, batch_caches[0], None);
            return logits;
        }

        // Default fallback: loop over batch dimension, calling forward()
        // once per sequence and concatenating the results into [B, 1, vocab].
        // Each forward() returns [1, 1, vocab]; concatenate along axis 0
        // yields [B, 1, vocab].
        let token_0 = ffi::slice(input_ids, &[0, 0], &[1, 1]);
        let mut result = self.forward(&token_0, batch_caches[0], None);
        for i in 1..b {
            let token_i = ffi::slice(input_ids, &[i as i32, 0], &[i as i32 + 1, 1]);
            let logits_i = self.forward(&token_i, batch_caches[i], None);
            result = crate::concatenate(&result, &logits_i, 0);
        }
        result
    }
}

/// The `dry_penalty_last_n` sentinel meaning "scan the entire token
/// history". b10621 reconciliation (#1436): `0` now DISABLES the DRY stage
/// (upstream's sentinel), so the old mlxcel "0 = full history" form moved to
/// this explicit value. The CLI and OpenAI-shaped surfaces spell it `-1`.
pub const DRY_FULL_HISTORY: usize = usize::MAX;

/// Sampling configuration
#[derive(Debug, Clone)]
pub struct SamplingConfig {
    /// Temperature for sampling (1.0 = no change)
    pub temperature: f32,
    /// Top-k sampling (0 = disabled)
    pub top_k: i32,
    /// Top-p (nucleus) sampling (1.0 = disabled)
    pub top_p: f32,
    /// Min-p sampling threshold (0.0 = disabled)
    /// Removes tokens with probability < min_p * max_probability
    pub min_p: f32,
    /// Random seed for reproducibility (None = random)
    pub seed: Option<u64>,
    /// Repetition penalty (1.0 = disabled)
    pub repetition_penalty: f32,
    /// DRY multiplier (0.0 = disabled)
    pub dry_multiplier: f32,
    /// DRY exponential base (default: 1.75)
    pub dry_base: f32,
    /// DRY minimum match length before penalty applies (default: 2)
    pub dry_allowed_length: usize,
    /// DRY lookback window. b10621 semantics (#1436): `0` DISABLES the DRY
    /// stage entirely, [`DRY_FULL_HISTORY`] scans the whole history (the
    /// explicit successor of the pre-#1436 `0`), and any other value is the
    /// number of recent tokens scanned.
    pub dry_penalty_last_n: usize,
    /// Token IDs that break DRY matching (e.g., newlines, punctuation)
    pub dry_sequence_breakers: Vec<i32>,
    /// OpenAI-style frequency penalty: subtract penalty * count(token) from logits (0.0 = disabled)
    pub frequency_penalty: f32,
    /// OpenAI-style presence penalty: subtract penalty if token appeared at all (0.0 = disabled)
    pub presence_penalty: f32,
    /// Additional stop token IDs (from generation_config.json or API request)
    /// Merged with model's built-in eos_token_ids during generation
    pub stop_token_ids: Vec<i32>,
    /// Per-token additive logit bias applied before all history-based penalties.
    /// Empty (default) is a zero-overhead no-op that preserves bit-exact baseline.
    pub token_bias: TokenBiasMap,
    /// N-gram tail repetition / loop detection. Disabled by default (all zero),
    /// a zero-overhead no-op that preserves the bit-exact baseline for every
    /// model that does not opt in (mirrors `token_bias` / `stop_token_ids`).
    /// When enabled, the decode loops end generation early once the raw
    /// generated stream collapses into a short repeated pattern.
    pub loop_detection: LoopDetectionConfig,
    /// XTC (Exclude Top Choices) per-step probability (0.0 = disabled, the
    /// default). With this probability, each sampling step applies the XTC
    /// filter (see [`crate::sampling::apply_xtc_filter`]); otherwise the step
    /// samples normally. `0.0` is a zero-overhead no-op that preserves the
    /// bit-exact baseline: the gate is skipped entirely rather than drawing
    /// (and thereby consuming) a random sample.
    pub xtc_probability: f32,
    /// XTC probability threshold: among the tokens whose probability exceeds
    /// this value, the filter removes all but the single least-probable one.
    /// Valid range `0.0..=0.5` (enforced at the request layer). Unused while
    /// `xtc_probability == 0.0`.
    pub xtc_threshold: f32,
    /// Token ids the XTC filter must never remove, even when selected by its
    /// removal rule: the tokenizer's newline token id(s) plus every id in the
    /// merged end-of-sequence set. Resolved once per request at enqueue time
    /// (empty by default, and unused while `xtc_probability == 0.0`).
    pub xtc_special_token_ids: Vec<i32>,
    /// Top-n-sigma logit filter (`0.0` = disabled, the default). Keeps only
    /// the tokens whose raw logit lies within `top_n_sigma` standard
    /// deviations of the row maximum (`logit >= max - n * std`, statistics
    /// over the finite entries of the vocabulary row) and masks the rest to
    /// `-inf`. Thresholds logits rather than probabilities, so it is
    /// invariant to temperature and to any per-row additive shift. `0.0` is a
    /// zero-overhead no-op that preserves the bit-exact baseline; the greedy
    /// path (`temperature == 0.0 || top_k == 1`) skips the filter entirely.
    /// See [`crate::sampling::apply_row_filters`].
    pub top_n_sigma: f32,
    /// Hyperparameter-free p-less truncation (`false` = disabled, the
    /// default). Keeps every token whose probability is at least the
    /// collision probability `L = sum_v p(v)^2` of the temperature-scaled
    /// distribution and masks the rest to `-inf`. The argmax always
    /// survives (`L <= p_max`). Runs after `top_n_sigma` and before
    /// `typical_p`; the greedy path skips it. See
    /// [`crate::sampling::apply_row_filters`].
    pub p_less: bool,
    /// Locally typical sampling (`1.0` = disabled, the default). Keeps the
    /// tokens whose surprisal `-log p` is closest to the row entropy,
    /// accumulating probability mass in that typicality order until it
    /// reaches `typical_p`, and masks the rest to `-inf`. Unlike top-p the
    /// argmax can be dropped, which is why the greedy path
    /// (`temperature == 0.0 || top_k == 1`) skips the filter entirely.
    /// Valid enabled range `(0.0, 1.0)`; `1.0` is a zero-overhead no-op that
    /// preserves the bit-exact baseline. See
    /// [`crate::sampling::apply_row_filters`].
    pub typical_p: f32,
    /// Repetition / frequency / presence penalty lookback window, b10621's
    /// `repeat_last_n` (#1436). `-1` (the default) scans the entire token
    /// history, preserving mlxcel's pre-#1436 behavior; `0` DISABLES the
    /// three history penalties entirely (they become inert whatever their
    /// values, and the config stays fused-batch eligible); `N > 0` penalizes
    /// over only the last `N` generated tokens, matching b10621's windowed
    /// penalty ring buffer. DRY has its own window (`dry_penalty_last_n`).
    pub penalty_last_n: i32,
    /// Leading visual embeddings in the expanded prompt. They have KV positions
    /// but no text token in the reference model's sampling history.
    pub visual_prefix_len: usize,
    /// Mirostat mode, b10621's `--mirostat` (#1485): `0` disables (the
    /// default), `1` selects Mirostat, `2` selects Mirostat 2.0. A non-zero
    /// value REPLACES the whole sampler chain, exactly as b10621's
    /// `common_sampler_init` does: penalties, DRY, and every truncation
    /// filter (top-k / top-p / min-p / typical / top-n-sigma / XTC) are
    /// skipped, and the step becomes token-bias -> temperature ->
    /// mirostat-select. Requires per-sequence state (the surprise target
    /// `mu`), so a mirostat config never joins the fused batch path.
    pub mirostat: i32,
    /// Mirostat target entropy tau (b10621 default `5.0`). Unused while
    /// `mirostat == 0`.
    pub mirostat_tau: f32,
    /// Mirostat learning rate eta (b10621 default `0.1`). Unused while
    /// `mirostat == 0`.
    pub mirostat_eta: f32,
    /// Dynamic-temperature half range, b10621's `--dynatemp-range` (#1485):
    /// `0.0` disables (the default). When positive, the temperature stage
    /// scales by an entropy-dependent temperature in
    /// `[max(0, temperature - range), temperature + range]` instead of the
    /// fixed `temperature`, computed per step over the candidates that
    /// survive the preceding filters (b10621's `llama_sampler_temp_ext`).
    /// Data-dependent, so the row runs the Rust extended chain rather than
    /// the fused C++ chain. NOTE: a positive range makes even a
    /// `temperature == 0.0` config stochastic, exactly as it does upstream;
    /// see [`SamplingConfig::is_greedy_path`].
    pub dynatemp_range: f32,
    /// Dynamic-temperature exponent (b10621 default `1.0`): how the
    /// normalized candidate entropy maps into the range. Unused while
    /// `dynatemp_range <= 0.0`.
    pub dynatemp_exponent: f32,
    /// Adaptive-p target probability, b10621's `--adaptive-target` (#1485):
    /// negative disables (the default `-1.0`). Enabled ONLY when the request
    /// also names the `adaptive_p` stage in its sampler list (b10621
    /// activates the sampler solely through `params.samplers`), which the
    /// resolution layer expresses by leaving this field negative otherwise.
    /// When enabled the final draw is replaced by b10621's adaptive-p
    /// transform over the post-chain distribution, with a per-sequence EMA
    /// state, so such a config never joins the fused batch path.
    pub adaptive_target: f32,
    /// Adaptive-p EMA decay (b10621 default `0.90`, valid `0.0..=0.99`);
    /// history approximates `1 / (1 - decay)` tokens. Unused while
    /// `adaptive_target < 0.0`.
    pub adaptive_decay: f32,
    /// b10621's `min_keep` (#1485): when `>= 2`, the top-p / min-p /
    /// typical-p truncations each keep at least this many candidates (in
    /// their own keep order), and XTC skips its removal entirely when it
    /// would leave fewer survivors. `0` and `1` are no-ops (every filter
    /// already keeps at least one token). A `min_keep >= 2` row runs the
    /// Rust extended chain, because the C++ fused filters have no floor
    /// parameter.
    pub min_keep: usize,
    /// DRY restart-sequence heads derived from b10621's breaker STRINGS
    /// (#1485): maps a head token id to the list of tail token sequences
    /// that, together with the head, spell out a breaker string
    /// (`get_overlapping_token_sequences` in upstream
    /// `src/llama-sampler.cpp`). A head with an empty tail (the common case:
    /// the token's decoded text contains the breaker string outright) breaks
    /// DRY matching at its position on its own; a head with a non-empty tail
    /// breaks only when the following window tokens spell the tail. Derived
    /// once per breaker set (server startup for the CLI default set, enqueue
    /// time for per-request sets) because the derivation needs the
    /// vocabulary. The legacy `dry_sequence_breakers` id list keeps its
    /// exact-token semantics alongside for the mlxcel-native surfaces.
    pub dry_breaker_heads: std::sync::Arc<std::collections::HashMap<i32, Vec<Vec<i32>>>>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            repetition_penalty: 1.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: DRY_FULL_HISTORY,
            dry_sequence_breakers: Vec::new(),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            stop_token_ids: Vec::new(),
            token_bias: TokenBiasMap::default(),
            loop_detection: LoopDetectionConfig::default(),
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            xtc_special_token_ids: Vec::new(),
            top_n_sigma: 0.0,
            p_less: false,
            typical_p: 1.0,
            penalty_last_n: -1,
            visual_prefix_len: 0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            min_keep: 0,
            dry_breaker_heads: std::sync::Arc::new(std::collections::HashMap::new()),
        }
    }
}

impl SamplingConfig {
    /// Create greedy sampling config (temperature 0)
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: None,
            repetition_penalty: 1.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: DRY_FULL_HISTORY,
            dry_sequence_breakers: Vec::new(),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            stop_token_ids: Vec::new(),
            token_bias: TokenBiasMap::default(),
            loop_detection: LoopDetectionConfig::default(),
            xtc_probability: 0.0,
            xtc_threshold: 0.1,
            xtc_special_token_ids: Vec::new(),
            top_n_sigma: 0.0,
            p_less: false,
            typical_p: 1.0,
            penalty_last_n: -1,
            visual_prefix_len: 0,
            mirostat: 0,
            mirostat_tau: 5.0,
            mirostat_eta: 0.1,
            dynatemp_range: 0.0,
            dynatemp_exponent: 1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            min_keep: 0,
            dry_breaker_heads: std::sync::Arc::new(std::collections::HashMap::new()),
        }
    }

    /// Create config with specific temperature
    pub fn with_temperature(temp: f32) -> Self {
        Self {
            temperature: temp,
            ..Default::default()
        }
    }

    /// The top-n-sigma value the sampler will actually apply: `0.0`
    /// (disabled) when the config is greedy (`temperature == 0.0 ||
    /// top_k == 1`), or when the raw field is non-positive or non-finite
    /// (which covers the b10621 `-1.0` "disabled" sentinel). Batch-uniformity
    /// gates ([`crate::sampling::FusedSampleParams::from_config`], the
    /// speculative-window `sampling_config_eq`) compare THIS value rather
    /// than the raw field, so two rows whose sampled outputs are necessarily
    /// identical (e.g. greedy rows differing only in an inert `top_n_sigma`)
    /// are not needlessly split off the fused batch, pipelined-lookahead, or
    /// batched-speculative paths.
    pub fn effective_top_n_sigma(&self) -> f32 {
        if self.is_greedy_path() || self.effective_mirostat() != 0 {
            return 0.0;
        }
        if self.top_n_sigma > 0.0 && self.top_n_sigma.is_finite() {
            self.top_n_sigma
        } else {
            0.0
        }
    }

    /// Whether p-less truncation will actually run: `false` when the config
    /// is greedy or mirostat replaces the chain. Batch-uniformity gates
    /// compare THIS value so inert differences do not split a batch.
    pub fn effective_p_less(&self) -> bool {
        self.p_less && !self.is_greedy_path() && self.effective_mirostat() == 0
    }

    /// The typical-p value the sampler will actually apply: `1.0` (disabled)
    /// when the config is greedy (`temperature == 0.0 || top_k == 1`), or
    /// when the raw field is outside the enabled range `(0.0, 1.0)` or
    /// non-finite. Batch-uniformity gates compare THIS value, mirroring
    /// [`SamplingConfig::effective_top_n_sigma`], so rows whose sampled
    /// outputs are necessarily identical stay on the shared fused paths.
    pub fn effective_typical_p(&self) -> f32 {
        if self.is_greedy_path() || self.effective_mirostat() != 0 {
            return 1.0;
        }
        if self.typical_p.is_finite() && self.typical_p > 0.0 && self.typical_p < 1.0 {
            self.typical_p
        } else {
            1.0
        }
    }

    /// Whether the sampler resolves to the deterministic argmax path.
    ///
    /// This is the pre-#1485 `temperature == 0.0 || top_k == 1` check, with
    /// one refinement from b10621's `llama_sampler_temp_ext`: a positive
    /// `dynatemp_range` re-widens a `temperature == 0.0` config into a
    /// stochastic one (the dynamic temperature lands in
    /// `[max(0, temp - range), temp + range]`), so only `top_k == 1` stays
    /// unconditionally greedy. Every greedy fold (`effective_*`, fused-batch
    /// gates, filter skips) routes through this so the definition cannot
    /// drift between call sites.
    pub fn is_greedy_path(&self) -> bool {
        self.top_k == 1
            || (self.temperature == 0.0
                && !(self.dynatemp_range > 0.0 && self.dynatemp_range.is_finite()))
    }

    /// The mirostat mode the sampler will actually run: `1` or `2` when the
    /// raw field selects a version, else `0` (disabled). Values outside
    /// `{0, 1, 2}` are refused at the request/CLI layers (where b10621 would
    /// abort the process in `common_sampler_init`); the fold here is the
    /// defense-in-depth mirror so an unvalidated caller degrades to the
    /// disabled chain instead of an undefined mode.
    pub fn effective_mirostat(&self) -> i32 {
        if self.mirostat == 1 || self.mirostat == 2 {
            self.mirostat
        } else {
            0
        }
    }

    /// The dynamic-temperature half range the sampler will actually apply:
    /// `0.0` (disabled) unless the raw field is positive and finite. A
    /// `top_k == 1` config folds to disabled (one candidate leaves no
    /// entropy to map), but `temperature == 0.0` does NOT: b10621's
    /// `temp_ext` applies the dynamic range regardless of the base
    /// temperature. Mirostat replaces the whole chain, so it folds this
    /// stage off too.
    pub fn effective_dynatemp_range(&self) -> f32 {
        if self.top_k == 1 || self.effective_mirostat() != 0 {
            return 0.0;
        }
        if self.dynatemp_range > 0.0 && self.dynatemp_range.is_finite() {
            self.dynatemp_range
        } else {
            0.0
        }
    }

    /// The `min_keep` floor the sampler will actually apply: `0` (inert)
    /// unless the raw field is `>= 2` on a non-greedy, non-mirostat config.
    /// `0` and `1` are inert because every truncation filter already keeps
    /// at least one candidate, and the greedy path keeps exactly the argmax
    /// whatever the floor, so folding them keeps such rows on the fused
    /// batch path.
    pub fn effective_min_keep(&self) -> usize {
        if self.is_greedy_path() || self.effective_mirostat() != 0 || self.min_keep < 2 {
            0
        } else {
            self.min_keep
        }
    }

    /// The adaptive-p target the sampler will actually use: `-1.0`
    /// (disabled) unless the raw field is a finite non-negative value on a
    /// non-greedy, non-mirostat config (b10621 clamps the enabled value into
    /// `[0, 1]` at apply time; the resolution layers enforce the domain).
    /// Greedy folds to disabled because a single-candidate draw is the same
    /// token with or without the transform, which keeps such rows on the
    /// fused batch path.
    pub fn effective_adaptive_target(&self) -> f32 {
        if self.is_greedy_path() || self.effective_mirostat() != 0 {
            return -1.0;
        }
        if self.adaptive_target.is_finite() && self.adaptive_target >= 0.0 {
            self.adaptive_target.min(1.0)
        } else {
            -1.0
        }
    }

    /// Whether this config runs the Rust extended sampler chain
    /// ([`crate::sampling`]'s `apply_extended_chain`) instead of the fused
    /// C++ chain: any of dynamic temperature, a `min_keep` floor, or
    /// adaptive-p requires arithmetic the C++ chain has no parameters for.
    /// Mirostat is NOT part of this: it bypasses the chain entirely on its
    /// own path.
    pub fn needs_extended_chain(&self) -> bool {
        self.effective_mirostat() == 0
            && (self.effective_dynatemp_range() > 0.0
                || self.effective_min_keep() >= 2
                || self.effective_adaptive_target() >= 0.0)
    }

    /// Whether the sampler carries mutable per-sequence feedback state
    /// across steps: mirostat's surprise target `mu`, or adaptive-p's EMA.
    /// Such a config must be sampled through
    /// [`crate::sampling::sample_token_optimized_with_state`] so the state
    /// persists, and can never join the fused batch path.
    pub fn needs_sampler_feedback_state(&self) -> bool {
        self.effective_mirostat() != 0 || self.effective_adaptive_target() >= 0.0
    }

    /// Check if any penalty-based sampling is enabled.
    ///
    /// A `penalty_last_n` of `0` makes the repetition / frequency / presence
    /// stage inert regardless of the penalty values, and a
    /// `dry_penalty_last_n` of `0` disables DRY the same way (b10621's
    /// sentinels, #1436), so neither counts as needing history then. This is
    /// what lets a request that zeroes its windows stay on the fused batch
    /// path.
    pub fn needs_token_history(&self) -> bool {
        // Mirostat replaces the whole chain (b10621's common_sampler_init):
        // penalties and DRY never run, so their configuration cannot make
        // the row need history.
        if self.effective_mirostat() != 0 {
            return false;
        }
        let penalties_active = self.penalty_last_n != 0
            && (self.repetition_penalty != 1.0
                || self.frequency_penalty != 0.0
                || self.presence_penalty != 0.0);
        let dry_active = self.dry_multiplier > 0.0 && self.dry_penalty_last_n != 0;
        penalties_active || dry_active
    }
}

/// Generation statistics
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    /// Number of prompt tokens processed
    pub prompt_tokens: usize,
    /// Number of tokens generated
    pub generated_tokens: usize,
    /// Time to process the prompt (prefill) in milliseconds
    pub prefill_time_ms: f64,
    /// Time to generate tokens (decode) in milliseconds
    pub decode_time_ms: f64,
    /// Prefill throughput: prompt tokens per second
    pub prefill_tok_per_sec: f64,
    /// Decode throughput: tokens produced inside the decode window per
    /// second of that window. See [`decode_tok_per_sec`] for why a path
    /// whose first token comes out of prefill counts `generated_tokens - 1`.
    pub decode_tok_per_sec: f64,
}

/// Decode throughput over a timed decode window, in tokens per second.
///
/// `window_tokens` counts only the tokens produced inside the window that
/// `decode_ms` measures. A path whose first token comes out of prefill (it is
/// sampled and evaluated before the decode timer starts) passes
/// `generated_tokens - 1`: its window holds N-1 forward steps, and putting
/// the prefill token in the numerator as well overstates the rate by
/// N/(N-1), 0.79% at N = 128. A path that produces every token inside the
/// window passes N.
///
/// This is the rule llama-server's `predicted_per_second` follows (see
/// `src/server/types/native_completion.rs`). mlx-lm's and mlx-vlm's
/// `generation_tps` start their clock after the first token but count all N
/// tokens ([mlx-lm](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py)
/// `stream_generate`), so they read N/(N-1) higher than this for the same run;
/// `scripts/bench_mlxlm.py` converts them before comparing.
///
/// Returns 0.0 for an empty or zero-length window instead of dividing by zero.
pub fn decode_tok_per_sec(window_tokens: usize, decode_ms: f64) -> f64 {
    if window_tokens > 0 && decode_ms > 0.0 {
        window_tokens as f64 / (decode_ms / 1000.0)
    } else {
        0.0
    }
}

impl GenerationStats {
    /// Print formatted stats
    pub fn print(&self) {
        println!("  Prompt tokens:    {}", self.prompt_tokens);
        println!("  Generated tokens: {}", self.generated_tokens);
        println!(
            "  Prefill:          {:.2} ms ({:.2} tok/s)",
            self.prefill_time_ms, self.prefill_tok_per_sec
        );
        println!(
            "  Decode:           {:.2} ms ({:.2} tok/s)",
            self.decode_time_ms, self.decode_tok_per_sec
        );
    }
}

/// Named phases of the pre-first-token path, in nanoseconds.
///
/// The decode-loop profiling covers only the decode loop, so before issue
/// #1545 the entire pre-first-token phase was one opaque number: the
/// `Prefill:` line of `--profile`. On a CUDA host that number is not mostly
/// prefill arithmetic. It also carries the lazy materialization of every
/// weight (MLX loads safetensors as unevaluated `Load` arrays, so the host
/// read and the host-to-device copy are charged to the first `eval`), the
/// first load of every JIT module, and the first instantiation of every CUDA
/// graph the forward pass needs.
///
/// The split these fields draw is between work MLX does on the host while the
/// device is idle and the single blocking `eval` that does everything else.
/// `build` is pure graph construction: MLX is lazy, so `forward_last_logits`
/// returns without touching the device. `eval` is where the weights, the
/// modules, the graphs and the kernels all land. A large `build` points at
/// host-side op-recording overhead; a large `eval` points at the device, the
/// PCIe link, or the CUDA graph machinery, and separating those two is what
/// `docs/benchmark_results/versions/v0.7.0.md#volta-ttft-fixed-cost-2026-09-01` needed.
///
/// `setup_ns` sits *outside* the reported prefill time, because the generator
/// resets its caches before the prefill clock starts. Every other field sits
/// inside it, and [`TtftPhases::format_line`] prints the residual so a reader
/// can see that they account for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TtftPhases {
    /// Generator reset, KV-cache construction, KV-mode application and stream
    /// install. Measured outside the reported prefill time.
    pub setup_ns: u128,
    /// Lazy construction of the prefill forward graph. Host only: no kernel
    /// runs and no weight is materialized here.
    pub build_ns: u128,
    /// Lazy construction of the sampler graph for the first token.
    pub sample_ns: u128,
    /// The one blocking `eval` that materializes the first token, and with it
    /// every weight, JIT module and CUDA graph the forward pass reaches.
    pub eval_ns: u128,
    /// Fixed post-eval work before the decode loop starts.
    pub post_ns: u128,
    /// Checkpoint tensors the `eval` phase had to read and upload, with the
    /// host staging and copy back-pressure legs split (#1564). `None` on a
    /// build without the CUDA upload counters. Under the default eager
    /// weight materialization this reads `weights=0` on a text-only first
    /// token; a nonzero count is weight I/O charged to the first token.
    pub weights: Option<crate::weight_materialize::WeightTransferStats>,
}

impl TtftPhases {
    /// Sum of the phases that sit inside the reported prefill time.
    ///
    /// `setup_ns` is excluded: it is measured before the prefill clock starts.
    #[must_use]
    pub fn in_prefill_ns(&self) -> u128 {
        self.build_ns + self.sample_ns + self.eval_ns + self.post_ns
    }

    /// Sum of every phase, including the setup that precedes prefill.
    #[must_use]
    pub fn total_ns(&self) -> u128 {
        self.setup_ns + self.in_prefill_ns()
    }

    /// One `[TTFT]` diagnostic line.
    ///
    /// `prefill_ns` is the wall clock `--profile` reports as `Prefill:`. The
    /// trailing `residual` is that number minus [`Self::in_prefill_ns`], so a
    /// reader can confirm the named phases account for the total instead of
    /// taking it on trust. It is a saturating subtraction: the phases are
    /// nested inside the prefill clock, so a negative residual would mean the
    /// timers disagree, and reporting `0.00` there is preferable to wrapping.
    #[must_use]
    pub fn format_line(&self, prompt_tokens: usize, prefill_ns: u128) -> String {
        let ms = |ns: u128| ns as f64 / 1e6;
        let mut line = format!(
            "[TTFT] prompt={prompt_tokens} tok setup={:.2}ms build={:.2}ms sample={:.2}ms eval={:.2}ms post={:.2}ms | prefill={:.2}ms residual={:.2}ms",
            ms(self.setup_ns),
            ms(self.build_ns),
            ms(self.sample_ns),
            ms(self.eval_ns),
            ms(self.post_ns),
            ms(prefill_ns),
            ms(prefill_ns.saturating_sub(self.in_prefill_ns())),
        );
        if let Some(weights) = &self.weights {
            line.push_str(" | eval ");
            line.push_str(&weights.format_fields());
        }
        line
    }
}

/// Whether `MLXCEL_PROFILE_TTFT` asked for the pre-first-token breakdown.
///
/// Read once per process: the phases are timed on the first-token path, which
/// runs once per generation, but a server calls it per request and an
/// environment read per request is pointless.
#[must_use]
pub fn ttft_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MLXCEL_PROFILE_TTFT").is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::KVCache;
    use crate::prefill_plan::{PrefillCaps, PrefillPlan};

    /// Minimal model stub for testing forward_batched default implementation.
    /// Produces logits that are just the input token ID broadcast to a small
    /// vocab, so results are deterministic and verifiable.
    struct StubModel;

    impl LanguageModel for StubModel {
        fn forward(
            &self,
            input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            // Return logits where the token ID position has the highest value.
            // Input shape: [1, 1], output shape: [1, 1, 4] (vocab=4)
            ffi::eval(input_ids);
            let tok = ffi::item_i32(input_ids);
            let mut logits = vec![0.0f32; 4];
            if tok >= 0 && (tok as usize) < 4 {
                logits[tok as usize] = 10.0;
            }
            ffi::from_slice_f32(&logits, &[1, 1, 4])
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![99]
        }
    }

    /// Multi-position stub: logits value encodes the sequence position, so a
    /// slicing bug in `forward_last_logits` is directly visible.
    struct SeqStubModel;

    impl LanguageModel for SeqStubModel {
        fn forward(
            &self,
            input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            // Input [1, L] -> logits [1, L, 4] with row i filled with i as f32.
            let seq_len = ffi::array_shape(input_ids)[1] as usize;
            let mut logits = Vec::with_capacity(seq_len * 4);
            for i in 0..seq_len {
                logits.extend_from_slice(&[i as f32; 4]);
            }
            ffi::from_slice_f32(&logits, &[1, seq_len as i32, 4])
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![99]
        }
    }

    /// Stateful stub: accumulates every token it has seen (its "KV cache")
    /// and returns logits whose value is the running total, so a chunked
    /// prefill that dropped or re-fed tokens would produce a different final
    /// value than a single pass.
    /// A model that records what [`crate::prefill_span`] reported inside each
    /// forward, so a driver's announcement can be observed from where a real
    /// model would read it.
    /// Every chunk of a chunked prefill sees the whole prompt's length, and the
    /// announcement is gone once the prefill returns.
    ///
    /// A model that selects a RoPE frequency table from the prompt length reads
    /// exactly this (Phi-3 / Phi-4 LongRoPE, #1358). Per chunk it would rotate
    /// the head of a threshold-crossing prompt with one table and the tail with
    /// another, into one KV cache.
    /// The trait default opts in; an overriding model opts out.
    #[test]
    fn supports_chunked_prefill_default_and_override() {
        struct OptOutModel;
        impl LanguageModel for OptOutModel {
            fn forward(
                &self,
                _input_ids: &MlxArray,
                _caches: &mut [KVCache],
                _mask: Option<&MlxArray>,
            ) -> UniquePtr<MlxArray> {
                ffi::from_slice_f32(&[0.0; 4], &[1, 1, 4])
            }
            fn make_caches(&self) -> Vec<KVCache> {
                vec![KVCache::new()]
            }
            fn num_layers(&self) -> usize {
                1
            }
            fn eos_token_ids(&self) -> Vec<i32> {
                vec![99]
            }
            fn supports_chunked_prefill(&self) -> bool {
                false
            }
        }

        assert!(StubModel.supports_chunked_prefill());
        assert!(!OptOutModel.supports_chunked_prefill());
    }

    /// Chunked prefill must feed every prompt token exactly once, in order,
    /// and return the same final-position logits as a single pass, for every
    /// partition the plan can produce (chunks, a history boundary, both).
    /// The default `forward_last_logits` must equal forward + slice at the
    /// requested position, with shape `[batch, 1, vocab]`.
    #[test]
    fn forward_last_logits_default_matches_forward_slice() {
        let model = SeqStubModel;
        let input = ffi::from_slice_i32(&[5, 6, 7, 8], &[1, 4]);

        for pos in [0usize, 2, 3] {
            let mut caches = model.make_caches();
            let last = model.forward_last_logits(&input, &mut caches, None, pos);
            assert_eq!(ffi::array_shape(&last).as_slice(), &[1, 1, 4]);
            let first = ffi::slice(&last, &[0, 0, 0], &[1, 1, 1]);
            ffi::eval(&first);
            assert_eq!(ffi::item_f32(&first), pos as f32, "wrong row at pos {pos}");
        }
    }

    /// A model that implements only the `last_row_logits` hook: its row is
    /// filled with `100 + pos`, while its full forward answers `pos`, so each
    /// entry point shows which of the two it ran.
    struct HookedStubModel;

    impl LanguageModel for HookedStubModel {
        fn forward(
            &self,
            input_ids: &MlxArray,
            caches: &mut [KVCache],
            mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            SeqStubModel.forward(input_ids, caches, mask)
        }

        fn last_row_logits(
            &self,
            _input_ids: &MlxArray,
            _input_embeddings: Option<&MlxArray>,
            _seq_id: Option<SequenceId>,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
            last_pos: usize,
        ) -> Option<UniquePtr<MlxArray>> {
            Some(ffi::from_slice_f32(
                &[100.0 + last_pos as f32; 4],
                &[1, 1, 4],
            ))
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![99]
        }
    }

    /// Every `forward_last_logits*` default takes the model's last-row
    /// projection when the hook offers one (#3070). The embeddings entry
    /// called without embeddings keeps the full forward, because the hook
    /// reads `None` embeddings as the text forward.
    #[test]
    fn forward_last_logits_defaults_use_the_last_row_hook() {
        let model = HookedStubModel;
        let input = ffi::from_slice_i32(&[5, 6, 7, 8], &[1, 4]);
        let embeds = ffi::zeros(&[1, 4, 2], crate::dtype::FLOAT32);
        let seq = SequenceId::from_raw(307_000);
        let first = |logits: &MlxArray| {
            assert_eq!(ffi::array_shape(logits).as_slice(), &[1, 1, 4]);
            let first = ffi::slice(logits, &[0, 0, 0], &[1, 1, 1]);
            ffi::eval(&first);
            ffi::item_f32(&first)
        };

        let mut caches = model.make_caches();
        let text = model.forward_last_logits(&input, &mut caches, None, 2);
        assert_eq!(first(&text), 102.0);
        let by_id =
            model.forward_last_logits_with_sequence_id(&input, Some(seq), &mut caches, None, 3);
        assert_eq!(first(&by_id), 103.0);
        let fallible = model
            .try_forward_last_logits_with_sequence_id(&input, Some(seq), &mut caches, None, 1)
            .expect("the default wraps the infallible hook");
        assert_eq!(first(&fallible), 101.0);
        let embedded = model.forward_last_logits_with_embeddings_and_sequence_id(
            &input,
            Some(&embeds),
            Some(seq),
            &mut caches,
            None,
            2,
        );
        assert_eq!(first(&embedded), 102.0);
        let no_embeddings = model.forward_last_logits_with_embeddings_and_sequence_id(
            &input,
            None,
            Some(seq),
            &mut caches,
            None,
            2,
        );
        assert_eq!(first(&no_embeddings), 2.0);
        // The same hook is reachable through a borrowed model.
        let by_ref = <&HookedStubModel as LanguageModel>::forward_last_logits(
            &&model,
            &input,
            &mut caches,
            None,
            0,
        );
        assert_eq!(first(&by_ref), 100.0);
    }

    #[test]
    fn forward_batched_default_matches_sequential() {
        let model = StubModel;

        // Sequential: forward each token independently
        let mut caches_0 = model.make_caches();
        let mut caches_1 = model.make_caches();

        let input_0 = ffi::from_slice_i32(&[1], &[1, 1]);
        let input_1 = ffi::from_slice_i32(&[2], &[1, 1]);

        let logits_0 = model.forward(&input_0, &mut caches_0, None);
        let logits_1 = model.forward(&input_1, &mut caches_1, None);

        ffi::eval(&logits_0);
        ffi::eval(&logits_1);

        // Batched: forward_batched with [2, 1] input
        let mut batch_caches_0 = model.make_caches();
        let mut batch_caches_1 = model.make_caches();
        let mut batch_caches: Vec<&mut [KVCache]> = vec![&mut batch_caches_0, &mut batch_caches_1];

        let batched_input = ffi::from_slice_i32(&[1, 2], &[2, 1]);
        let batched_logits = model.forward_batched(&batched_input, &mut batch_caches, None);
        ffi::eval(&batched_logits);

        // Verify shapes
        assert_eq!(ffi::array_shape(&batched_logits), vec![2, 1, 4]);
        assert_eq!(ffi::array_shape(&logits_0), vec![1, 1, 4]);
        assert_eq!(ffi::array_shape(&logits_1), vec![1, 1, 4]);

        // Verify content matches: slice batched results and compare
        let batch_seq0 = ffi::slice(&batched_logits, &[0, 0, 0], &[1, 1, 4]);
        let batch_seq1 = ffi::slice(&batched_logits, &[1, 0, 0], &[2, 1, 4]);

        ffi::eval(&batch_seq0);
        ffi::eval(&batch_seq1);

        // Token 1 should have highest logit at position 1
        // Token 2 should have highest logit at position 2
        let seq0_logits = ffi::reshape(&batch_seq0, &[4]);
        let seq1_logits = ffi::reshape(&batch_seq1, &[4]);
        ffi::eval(&seq0_logits);
        ffi::eval(&seq1_logits);

        assert_eq!(ffi::item_i32(&ffi::argmax_last_axis(&seq0_logits)), 1);
        assert_eq!(ffi::item_i32(&ffi::argmax_last_axis(&seq1_logits)), 2);
    }

    #[test]
    fn forward_batched_single_sequence_no_overhead() {
        let model = StubModel;

        let mut caches = model.make_caches();
        let mut batch_caches: Vec<&mut [KVCache]> = vec![&mut caches];

        let input = ffi::from_slice_i32(&[3], &[1, 1]);
        let logits = model.forward_batched(&input, &mut batch_caches, None);
        ffi::eval(&logits);

        assert_eq!(ffi::array_shape(&logits), vec![1, 1, 4]);

        // Token 3 should have highest logit at position 3
        let flat = ffi::reshape(&logits, &[4]);
        ffi::eval(&flat);
        assert_eq!(ffi::item_i32(&ffi::argmax_last_axis(&flat)), 3);
    }

    /// Stub model that does NOT support batching (like SSM models).
    struct NonBatchModel;

    impl LanguageModel for NonBatchModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1, 1, 4], crate::dtype::FLOAT32)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn supports_batching(&self) -> bool {
            false
        }
    }

    struct FullBatchPrefillModel;

    impl LanguageModel for FullBatchPrefillModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1, 1, 4], crate::dtype::FLOAT32)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn supports_batched_prefill(&self) -> bool {
            true
        }
    }

    struct MasklessPaddedPrefillModel;

    impl LanguageModel for MasklessPaddedPrefillModel {
        fn forward(
            &self,
            _input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::zeros(&[1, 1, 4], crate::dtype::FLOAT32)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![0]
        }

        fn supports_maskless_padded_prefill(&self) -> bool {
            true
        }
    }

    #[test]
    fn non_batching_model_uses_default_loop_fallback() {
        let model = NonBatchModel;
        assert!(!model.supports_batching());

        // forward_batched still works via the default loop fallback
        let mut caches = model.make_caches();
        let mut batch_caches: Vec<&mut [KVCache]> = vec![&mut caches];

        let input = ffi::from_slice_i32(&[0], &[1, 1]);
        let logits = model.forward_batched(&input, &mut batch_caches, None);
        ffi::eval(&logits);

        assert_eq!(ffi::array_shape(&logits), vec![1, 1, 4]);
    }

    /// A `[3, 4, 2]` hidden state whose value names its row and position.
    fn numbered_hidden() -> UniquePtr<MlxArray> {
        let values: Vec<f32> = (0..3)
            .flat_map(|row| {
                (0..4).flat_map(move |pos| [0.0, 0.5].map(|c| (row * 10 + pos) as f32 + c))
            })
            .collect();
        ffi::from_slice_f32(&values, &[3, 4, 2])
    }

    fn selected(rows: RowSelection<'_>) -> (Vec<i32>, Vec<f32>) {
        let out = select_rows(numbered_hidden(), rows);
        (
            ffi::array_shape(&out),
            crate::utils::array_to_vec_f32(&crate::contiguous(&out, false)),
        )
    }

    #[test]
    fn select_rows_keeps_all_one_or_each_rows_position() {
        let (shape, values) = selected(RowSelection::All);
        assert_eq!((shape, values.len()), (vec![3, 4, 2], 24));
        let same = (vec![3, 1, 2], vec![2.0, 2.5, 12.0, 12.5, 22.0, 22.5]);
        assert_eq!(selected(RowSelection::Same(2)), same);
        assert_eq!(selected(RowSelection::PerRow(&[2, 2, 2])), same);
        assert_eq!(
            selected(RowSelection::PerRow(&[3, 0, 1])),
            (vec![3, 1, 2], vec![3.0, 3.5, 10.0, 10.5, 21.0, 21.5])
        );
        // The single-request selector is the first two variants.
        assert_eq!(RowSelection::from(None), RowSelection::All);
        assert_eq!(RowSelection::from(Some(2)), RowSelection::Same(2));
    }

    #[test]
    #[should_panic(expected = "one position per batch row")]
    fn select_rows_rejects_equal_positions_for_another_batch() {
        let _ = select_rows(numbered_hidden(), RowSelection::PerRow(&[2, 2]));
    }

    #[test]
    fn row_selection_names_the_shared_and_the_per_row_position() {
        assert_eq!(RowSelection::All.shared(), None);
        assert_eq!(RowSelection::Same(3).shared(), Some(3));
        assert_eq!(RowSelection::PerRow(&[3, 3]).shared(), Some(3));
        assert_eq!(RowSelection::PerRow(&[3, 1]).shared(), None);
        assert_eq!(RowSelection::PerRow(&[]).shared(), None);
        assert_eq!(RowSelection::All.for_row(1), None);
        assert_eq!(RowSelection::Same(3).for_row(1), Some(3));
        assert_eq!(RowSelection::PerRow(&[3, 1]).for_row(1), Some(1));
    }

    #[test]
    fn supports_batched_prefill_defaults_false() {
        let model = StubModel;
        assert!(!model.supports_batched_prefill());
    }

    #[test]
    fn supports_batched_prefill_can_opt_in() {
        let model = FullBatchPrefillModel;
        assert!(model.supports_batched_prefill());
    }

    #[test]
    fn supports_maskless_padded_prefill_defaults_false() {
        let model = StubModel;
        assert!(!model.supports_maskless_padded_prefill());
    }

    #[test]
    fn supports_maskless_padded_prefill_can_opt_in() {
        let model = MasklessPaddedPrefillModel;
        assert!(model.supports_maskless_padded_prefill());
    }

    /// A padded piece's input for a model that opted into maskless padded
    /// prefill carries no mask array; the default keeps it.
    fn padded_piece_mask<M: LanguageModel>(model: &M) -> bool {
        let tokens = [1, 2, 3];
        let caps = PrefillCaps {
            align_prefill: true,
            ..PrefillCaps::for_model(model, true)
        };
        let plan = PrefillPlan::new(tokens.len(), 0, caps);
        let piece = &plan.pieces()[0];
        assert!(piece.is_padded(), "the aligned plan pads a 3-token piece");
        let (_input, mask) = crate::engine::piece_input(&plan, piece, &tokens, 0);
        mask.is_some()
    }

    #[test]
    fn padded_prefill_can_skip_array_mask_for_opted_in_models() {
        assert!(!padded_piece_mask(&MasklessPaddedPrefillModel));
    }

    #[test]
    fn padded_prefill_keeps_array_mask_by_default() {
        assert!(padded_piece_mask(&StubModel));
    }

    // -- SamplingConfig::needs_token_history (incremental history optimization) --

    #[test]
    fn needs_token_history_false_for_default_config() {
        // Default config: all penalties disabled, should not need history.
        let cfg = SamplingConfig::default();
        assert!(!cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_false_for_greedy_config() {
        let cfg = SamplingConfig::greedy();
        assert!(!cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_repetition_penalty_enabled() {
        let cfg = SamplingConfig {
            repetition_penalty: 1.2,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_false_when_repetition_penalty_is_one() {
        // Exactly 1.0 means "no penalty" (identity multiplication).
        let cfg = SamplingConfig {
            repetition_penalty: 1.0,
            ..Default::default()
        };
        assert!(!cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_dry_multiplier_positive() {
        let cfg = SamplingConfig {
            dry_multiplier: 0.5,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_false_when_dry_multiplier_zero() {
        let cfg = SamplingConfig {
            dry_multiplier: 0.0,
            ..Default::default()
        };
        assert!(!cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_frequency_penalty_nonzero() {
        let cfg = SamplingConfig {
            frequency_penalty: 0.1,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_frequency_penalty_negative() {
        // Negative frequency penalty is valid (encourages repetition).
        let cfg = SamplingConfig {
            frequency_penalty: -0.1,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_presence_penalty_nonzero() {
        let cfg = SamplingConfig {
            presence_penalty: 0.2,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    #[test]
    fn needs_token_history_true_when_multiple_penalties_enabled() {
        let cfg = SamplingConfig {
            repetition_penalty: 1.1,
            dry_multiplier: 0.3,
            frequency_penalty: 0.05,
            ..Default::default()
        };
        assert!(cfg.needs_token_history());
    }

    // -- Cache clearing cadence (backend-aware, #627) --

    /// The decode loops gate the periodic clear through
    /// `memory::should_clear_cache_at`. Verify the contract the loops rely on:
    /// it fires on multiples of the interval, never on token 0, and honors a
    /// longer cadence.
    #[test]
    fn periodic_clear_gate_respects_interval() {
        use crate::memory::should_clear_cache_at;
        assert!(should_clear_cache_at(256, 256));
        assert!(should_clear_cache_at(512, 256));
        assert!(!should_clear_cache_at(0, 256));
        assert!(!should_clear_cache_at(255, 256));
        assert!(should_clear_cache_at(4096, 4096));
        assert!(!should_clear_cache_at(256, 4096));
    }

    /// Interval 0 is the CUDA default: the periodic clear never fires, so the
    /// buffer cache stays resident for CUDA-graph reuse.
    #[test]
    fn periodic_clear_disabled_when_interval_zero() {
        use crate::memory::should_clear_cache_at;
        for n in [0_usize, 1, 256, 512, 4096, 100_000] {
            assert!(!should_clear_cache_at(n, 0));
        }
    }

    // -- SamplingConfig construction helpers --

    #[test]
    fn sampling_config_with_temperature_only_changes_temperature() {
        let cfg = SamplingConfig::with_temperature(0.7);
        assert_eq!(cfg.temperature, 0.7);
        assert_eq!(cfg.top_k, 0);
        assert_eq!(cfg.top_p, 1.0);
        assert_eq!(cfg.repetition_penalty, 1.0);
        assert_eq!(cfg.dry_multiplier, 0.0);
        assert_eq!(cfg.frequency_penalty, 0.0);
        assert_eq!(cfg.presence_penalty, 0.0);
        assert!(!cfg.needs_token_history());
    }

    #[test]
    fn greedy_config_has_zero_temperature_and_no_history_needed() {
        let cfg = SamplingConfig::greedy();
        assert_eq!(cfg.temperature, 0.0);
        assert_eq!(cfg.top_k, 1);
        assert!(!cfg.needs_token_history());
    }

    // -- trim_state default implementation --

    /// The default `LanguageModel::trim_state` keeps no state: the fallback
    /// slot accepts any excess as a no-op, and a scheduler sequence of a
    /// batching model is refused because the default cannot address it.
    #[test]
    fn trim_state_default_is_noop_for_fallback_and_refuses_batched_sequences() {
        let model = StubModel;
        // Should not fail for positive, zero, or negative excess.
        assert_eq!(model.trim_state(None, 8), Ok(()));
        assert_eq!(model.trim_state(None, 0), Ok(()));
        assert_eq!(model.trim_state(None, -1), Ok(()));
        assert!(model.supports_batching());
        let err = model
            .trim_state(Some(SequenceId::from_raw(7)), 8)
            .expect_err("a batching model's per-sequence state is unaddressed by default");
        assert!(err.contains("seq-7"), "{err}");

        // A non-batching model's internal state is the one scheduler
        // sequence, so `Some` is accepted there.
        assert_eq!(
            NonBatchModel.trim_state(Some(SequenceId::from_raw(7)), 8),
            Ok(())
        );
    }

    /// A model that overrides trim_state records each call so we can verify
    /// the generation machinery actually invokes the method.
    struct TrackingTrimModel {
        trim_call_count: std::cell::Cell<usize>,
        last_excess: std::cell::Cell<i32>,
        last_seq: std::cell::Cell<Option<SequenceId>>,
    }

    impl TrackingTrimModel {
        fn new() -> Self {
            Self {
                trim_call_count: std::cell::Cell::new(0),
                last_excess: std::cell::Cell::new(0),
                last_seq: std::cell::Cell::new(None),
            }
        }
    }

    impl LanguageModel for TrackingTrimModel {
        fn forward(
            &self,
            input_ids: &MlxArray,
            _caches: &mut [KVCache],
            _mask: Option<&MlxArray>,
        ) -> UniquePtr<MlxArray> {
            ffi::eval(input_ids);
            ffi::zeros(&[1, 1, 4], crate::dtype::FLOAT32)
        }

        fn make_caches(&self) -> Vec<KVCache> {
            vec![KVCache::new()]
        }

        fn num_layers(&self) -> usize {
            1
        }

        fn eos_token_ids(&self) -> Vec<i32> {
            vec![99]
        }

        fn trim_state(&self, seq: Option<SequenceId>, excess: i32) -> Result<(), String> {
            self.trim_call_count.set(self.trim_call_count.get() + 1);
            self.last_excess.set(excess);
            self.last_seq.set(seq);
            Ok(())
        }
    }

    #[test]
    fn trim_state_override_receives_the_target_and_excess() {
        let model = TrackingTrimModel::new();
        assert_eq!(model.trim_call_count.get(), 0);

        // The CLI's call pattern: fallback slot, excess = padded - actual.
        assert_eq!(model.trim_state(None, 16), Ok(()));
        assert_eq!(model.trim_call_count.get(), 1);
        assert_eq!(model.last_excess.get(), 16);
        assert_eq!(model.last_seq.get(), None);

        // The scheduler's: one sequence.
        let seq = SequenceId::from_raw(3);
        assert_eq!(model.trim_state(Some(seq), 32), Ok(()));
        assert_eq!(model.trim_call_count.get(), 2);
        assert_eq!(model.last_excess.get(), 32);
        assert_eq!(model.last_seq.get(), Some(seq));
    }
}

#[cfg(test)]
#[path = "generate_history_tests.rs"]
mod history_tests;

#[cfg(test)]
#[path = "generate_finish_tests.rs"]
mod finish_tests;

#[cfg(test)]
#[path = "generate_rate_tests.rs"]
mod rate_tests;
