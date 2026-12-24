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

//! MTP target adapter for Gemma 4.
//!
//! Glue layer that wires the binary-side
//! [`crate::models::gemma4::Gemma4Wrapper`] (and its VLM variant
//! [`crate::vision::Gemma4VLModel`]) to the
//! [`mlxcel_core::speculative::mtp::target::MtpTarget`] trait defined in
//! `mlxcel-core`. The trait sits between the round-loop
//! driver [`mlxcel_core::speculative::mtp::MtpGenerator`] and the concrete
//! Gemma 4 wrapper so the driver can stay in the core crate without
//! pulling in `mlxcel`-binary types.
//!
//! ## Why a separate adapter struct?
//!
//! The trait methods need to address a **specific per-sequence cache
//! slot** on the wrapper (the scheduler allocates a [`SequenceId`] per
//! request and routes through
//! [`Gemma4Wrapper::sequence_state`](crate::models::gemma4::Gemma4Wrapper)).
//! The trait itself takes `&self` only — it has no `seq_id` parameter —
//! so we pair the wrapper reference with the sequence id in an adapter
//! struct ([`Gemma4MtpTargetAdapter`]). The round-loop driver holds the
//! adapter by value and the adapter delegates each call to the matching
//! `forward_with_speculative_sinks` /
//! `rollback_speculative_cache` hook with the captured `seq_id`.
//!
//! ## Scope
//!
//! This adapter implements the B = 1 trait methods (`prefill_and_seed`,
//! `verify_forward`, `verify_finalize`, `embed_token`, `num_layers`,
//! `eos_token_ids`). [`Gemma4MtpBatchedTargetAdapter`] implements the
//! B > 1 batched surface for continuous batching.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::{LayerState, SequenceId};
use mlxcel_core::drafter::DrafterError;
use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::sampling::sample_token_optimized_at;
use mlxcel_core::speculative::mtp::target::{
    MtpBatchedVerifyForwardOutput, MtpBatchedVerifyOutput, MtpTarget, MtpVerifyOutput,
    VerifyCaptured, VerifyForwardOutput, every_row_cancelled,
};
use mlxcel_core::{MlxArray, UniquePtr};

use crate::models::gemma4::{Cache, Gemma4SpeculativeSinks, Gemma4Wrapper, first_cache_offset};

#[path = "gemma4_mtp_target_rows.rs"]
mod rows;

/// Materialize an integer argmax tensor into host token ids with one
/// contiguous copy.
///
/// Used by: Gemma 4 MTP B=1/B>1 verify argmax extraction. Mirrors the
/// DFlash bulk materializer but stays local to the Gemma 4 adapter to
/// avoid exporting a speculative-internal helper as public API.
fn materialize_argmax_i32_vec(argmax: &MlxArray, expected_len: usize) -> Vec<i32> {
    let itemsize = mlxcel_core::array_itemsize(argmax);
    let bytes = mlxcel_core::array_to_raw_bytes(argmax);
    match itemsize {
        4 => bytes
            .chunks_exact(4)
            .take(expected_len)
            .map(|chunk| i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect(),
        8 => bytes
            .chunks_exact(8)
            .take(expected_len)
            .map(|chunk| {
                i64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]) as i32
            })
            .collect(),
        _ => {
            let flat = mlxcel_core::reshape(argmax, &[expected_len as i32]);
            let mut out = Vec::with_capacity(expected_len);
            for i in 0..expected_len {
                let cell = mlxcel_core::slice(&flat, &[i as i32], &[(i + 1) as i32]);
                let scalar = mlxcel_core::reshape(&cell, &[]);
                out.push(mlxcel_core::item_i32(&scalar));
            }
            out
        }
    }
}

/// Latest upstream Gemma 4 MTP anchors the drafter's frozen query/RoPE
/// position to the last valid target-cache token, while passing the full
/// valid cache length separately for masks.
fn mtp_draft_position(kv_valid_len: usize) -> usize {
    kv_valid_len.saturating_sub(1)
}

/// Derive the per-row `(kv_offset, bonus_position)` anchors for a batched MTP
/// seed/finalize from each row's logical `kv_valid_len` and constant
/// `left_padding`, using the shifted-frame formula that keeps both the
/// equal-length and ragged (left-padded) paths byte-identical to standalone
/// B = 1 runs:
///
/// - `kv_offset[r] = left_padding[r] + kv_valid_len[r]` — the physical/padded
///   absolute offset, i.e. the drafter's RoPE frame for row `r`. The shared
///   K/V is baked at padded positions `[left_padding[r], kv_offset[r])`, so the
///   drafter's query must rotate in the same `+left_padding[r]` shifted frame.
/// - `bonus_position[r] = kv_offset[r] - 1` — the row's frozen bonus anchor
///   (the last valid token's padded position).
///
/// For equal-length rows (`left_padding[r] == 0`) this reduces to
/// `kv_offset == kv_valid_len` and `bonus_position == kv_valid_len - 1`,
/// exactly the legacy equal-length metadata.
fn seed_anchors_from_valid_len(
    kv_valid_len: &[usize],
    left_padding: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let kv_offset_per_row: Vec<usize> = kv_valid_len
        .iter()
        .zip(left_padding)
        .map(|(&valid, &lp)| lp + valid)
        .collect();
    let bonus_position_per_row: Vec<usize> = kv_offset_per_row
        .iter()
        .map(|&offset| mtp_draft_position(offset))
        .collect();
    (kv_offset_per_row, bonus_position_per_row)
}

/// Output of [`Gemma4MtpBatchedTargetAdapter::left_padded_input`].
///
/// Carries the left-padded `[B, max_len]` prefill tensor plus the per-row
/// padding bookkeeping the ragged prefill seed needs:
/// - `max_len`: padded prompt width (= `max(prompt_len)` across the window).
/// - `left_padding[r]`: leading padding columns for row `r` (`max_len - L_r`).
/// - `valid_len[r]`: row `r`'s real prompt length `L_r`.
struct LeftPaddedPrefill {
    arr: UniquePtr<MlxArray>,
    max_len: usize,
    left_padding: Vec<usize>,
    valid_len: Vec<usize>,
}

/// Upstream mlx-vlm buffers Gemma 4 MTP rotating target caches by
/// `max(32, min(128, max(configured, requested) * 8))` tokens. The Rust
/// adapter receives the effective requested block size from the server-side
/// dispatch; the 32-token floor covers the current configured K=4 assistants.
pub(crate) fn mtp_rotating_buffer_size(requested_block_size: usize) -> i32 {
    let requested = requested_block_size.max(1);
    (requested * 8).clamp(32, 128) as i32
}

/// MTP target adapter binding a [`Gemma4Wrapper`] to a specific
/// per-sequence cache slot.
///
/// Constructed by the server-scheduler dispatch hook at the start of a
/// speculative request (after prefill) and consumed by
/// [`mlxcel_core::speculative::mtp::MtpGenerator::generate`] over the
/// course of the round loop. The adapter does NOT own the wrapper — it
/// only borrows it for the lifetime of the round-loop driver, which is
/// strictly within a single decode tick on the worker thread.
/// Where a [`Gemma4MtpTargetAdapter`]'s per-layer state lives (issue #3324).
enum StateSource<'a> {
    /// The wrapper's id-less fallback slot (offline CLI / single-row tests).
    Fallback,
    /// One scheduler sequence's layer state, borrowed from the pool for the
    /// life of the adapter. In a `RefCell` because `MtpTarget` is `&self`-only.
    Pool(RefCell<&'a mut [LayerState]>),
    /// A scheduler sequence the pool held no layer state for.
    Missing(SequenceId),
}

pub struct Gemma4MtpTargetAdapter<'a> {
    /// Borrowed target wrapper.
    wrapper: &'a Gemma4Wrapper,
    /// Where the sequence's caches live (issue #3324).
    state: StateSource<'a>,
    /// Buffered rotating-cache slack for MTP verify append + rollback.
    rotating_buffer_size: i32,
    /// Adopted prompt-cache prefix length (issue #518). When `> 0`,
    /// `prefill_and_seed` forwards only `prompt_tokens[prefill_start_offset..]`
    /// and reuses the KV already resident in the sequence's layer state for
    /// `[..prefill_start_offset]`. The slot is populated by the scheduler's APC
    /// snapshot restore (`restore_sequence_state`) BEFORE the burst runs, and
    /// the same pool `LayerState` vector is borrowed into this adapter — so no
    /// double-prefill of the cached tokens occurs and RoPE positions continue
    /// from the cache's restored `offset`. `0` (the default) preserves the cold
    /// full-prompt prefill byte-for-byte.
    prefill_start_offset: usize,
    /// Serving prefill geometry; zero keeps a single prompt forward.
    prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk,
    /// Snapshot boundaries the classic scheduler splits its prefill at (the
    /// history boundary of issue #1143, plus the system-prompt root of #2885
    /// when enabled); see [`mtp_prefill_ranges`].
    prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits,
}

/// Token ranges the row-wise MTP prefill forwards, in order.
///
/// Classic serving does not prefill a chat prompt in one forward when the
/// prompt cache is on: its `PrefillPlan` first forwards `[start..boundary]`
/// in `prefill_chunk_size` chunks ending on the boundary, then the suffix
/// runs in chunks from the boundary. These are that plan's ranges. KV built from a different
/// partition differs in the last bit, so a verify that is byte-exact per
/// block still drifts from classic decode once a flipped key matters (#2160,
/// measured on one of three 256-token chat prompts per pair before this).
/// `chunk_size == 0` means one forward for whatever follows the boundary.
pub(crate) fn mtp_prefill_ranges(
    start: usize,
    len: usize,
    chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    boundary: impl Into<mlxcel_core::prefill_plan::PrefillSplits>,
) -> Vec<std::ops::Range<usize>> {
    // The classic partition itself (#2170): token input, chunkable, no tile
    // padding (the row-wise forwards pad nothing).
    let caps = mlxcel_core::prefill_plan::PrefillCaps {
        supports_chunked_prefill: true,
        supports_padded_prefill: false,
        supports_maskless_padded_prefill: false,
        align_prefill: false,
        input: mlxcel_core::prefill_plan::PrefillInput::Tokens,
    };
    mlxcel_core::prefill_plan::PrefillPlan::with_prefix(len, start, boundary, chunk_size, caps)
        .ranges()
}

impl<'a> Gemma4MtpTargetAdapter<'a> {
    /// Shared body of the linear and tree verify paths.
    ///
    /// `mask` is `None` for a linear block, where the model builds its own
    /// causal mask, and `Some(tree_mask)` for a draft tree, whose topology no
    /// causal mask can express (issue #1204). Everything after the forward is
    /// identical, so the two paths differ by this argument and nothing else.
    fn verify_forward_with_mask(
        &self,
        verify_input: &[i32],
        mask: Option<&mlxcel_core::MlxArray>,
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: Option<usize>,
    ) -> VerifyForwardOutput {
        self.verify_forward_with_mask_and_positions(
            verify_input,
            mask,
            None,
            sampler,
            logprobs_config,
            draw_position,
        )
    }

    /// [`Self::verify_forward_with_mask`] with per-node RoPE positions.
    ///
    /// `tree_positions` are node depths relative to the cache offset. `None`
    /// means the block's positions are the span itself, which is what the
    /// chain path wants and what a linear tree resolves to (issue #1204).
    ///
    /// `draw_position` is the chain's [`MtpTarget::verify_forward`] draw
    /// position. A tree passes `None` and keeps the argmax: the round loop
    /// never drafts a tree for a keyed request (#4154).
    fn verify_forward_with_mask_and_positions(
        &self,
        verify_input: &[i32],
        mask: Option<&mlxcel_core::MlxArray>,
        tree_positions: Option<Vec<i32>>,
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: Option<usize>,
    ) -> VerifyForwardOutput {
        // Sink-aware forward over `[bonus, draft_0, …, draft_{K-2}]`.
        let verify_arr = mlxcel_core::from_slice_i32(verify_input, &[1, verify_input.len() as i32]);
        let mut sinks = Gemma4SpeculativeSinks::with_hidden_and_shared_kv();
        sinks.tree_positions = tree_positions;
        sinks.mtp_verify = true;
        // One forward returns the full `[1, K, vocab]` verify logits: the LM
        // head projects all K positions in one batched call, and the argmax
        // walk reads them after one eval. The projection deliberately does
        // not early-stop at the first draft mismatch: the head is
        // weight-read-bound, so projecting fewer positions saves almost
        // nothing (measured on #1179, where a hidden-first "deferred" split
        // of this call was also retired for adding a bridge crossing without
        // deferring any work).
        let raw_logits = self.with_state(|state| {
            self.wrapper.forward_with_speculative_sinks(
                &verify_arr,
                None,
                None,
                mask,
                state,
                None,
                Some(&mut sinks),
                None,
            )
        });
        // issue #350: mask the model's output-illegal placeholder ids on the
        // verify logits BEFORE the per-position argmax AND the logprob
        // extraction, so a suppressed id can never win a near-tie verify
        // position (the leak) and the emitted token plus its logprob stay
        // consistent. The bias is the model's suppressed-id set, forwarded
        // from the server `enqueue_request` through `MtpGenerator` into
        // `sampler`. An empty map (every non-multimodal model) short-circuits
        // here to the raw logits, so the baseline stays bit-exact.
        let logits = if sampler.token_bias.is_empty() {
            raw_logits
        } else {
            mlxcel_core::sampling::apply_token_bias(&raw_logits, &sampler.token_bias)
        };

        // Greedy-parity gate: pull the per-position argmax tokens from
        // the verify logits. At temperature == 0 this is byte-identical
        // to the drafter-less target's own argmax extension. A seeded,
        // unfiltered sampler takes the keyed draw at each position instead
        // (#4154); any other sampler keeps the argmax.
        let target_tokens = draw_position
            .and_then(|position| Self::keyed_verify_tokens(&logits, sampler, position))
            .unwrap_or_else(|| {
                let ids = Self::argmax_per_position(&logits);
                Self::log_top_two_gaps(&logits, &ids);
                ids
            });

        // Per-position log-probability data, aligned 1:1 with
        // `target_tokens`. `None` (zero-overhead) when logprobs are
        // disabled; the round loop forwards the entries for accepted
        // positions on to `finalize_burst_success`.
        let target_logprobs = Self::per_position_logprobs(&logits, &target_tokens, logprobs_config);

        // Capture the hidden + pre-slice shared K/V for the finalize step.
        let hidden_sink = sinks
            .hidden_sink
            .expect("with_hidden_and_shared_kv installs the hidden sink");
        let hidden_full = hidden_sink
            .into_iter()
            .next_back()
            .expect("hidden sink must carry at least one entry");

        let shared_kv_map = sinks
            .shared_kv_sink
            .expect("with_hidden_and_shared_kv installs the shared K/V sink");
        let mut captured_tensors: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(5);
        captured_tensors.push(hidden_full);
        if let Some((k_full, v_full)) = shared_kv_map.get("full_attention") {
            captured_tensors.push(mlxcel_core::copy(k_full.as_ref().unwrap()));
            captured_tensors.push(mlxcel_core::copy(v_full.as_ref().unwrap()));
        }
        if let Some((k_swa, v_swa)) = shared_kv_map.get("sliding_attention") {
            captured_tensors.push(mlxcel_core::copy(k_swa.as_ref().unwrap()));
            captured_tensors.push(mlxcel_core::copy(v_swa.as_ref().unwrap()));
        }

        VerifyForwardOutput {
            target_tokens,
            target_logprobs,
            captured: VerifyCaptured {
                tensors: captured_tensors,
                // No per-step scalar metadata used today; the per-row
                // batched path will populate these with kv_offset_pre /
                // bonus_position_pre.
                scalars: Vec::new(),
            },
        }
    }

    /// Construct an adapter that routes every trait call through the
    /// per-sequence cache slot at `seq_id`.
    ///
    /// Construct an adapter over the wrapper's internal fallback slot (offline
    /// CLI / single-row tests), using the default block size of 4.
    pub fn fallback(wrapper: &'a Gemma4Wrapper) -> Self {
        Self::fallback_with_block_size(wrapper, 4)
    }

    /// Construct an adapter over the wrapper's internal fallback slot with the
    /// requested MTP block size.
    pub fn fallback_with_block_size(wrapper: &'a Gemma4Wrapper, block_size: usize) -> Self {
        Self {
            wrapper,
            state: StateSource::Fallback,
            rotating_buffer_size: mtp_rotating_buffer_size(block_size),
            prefill_start_offset: 0,
            prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk::process_default(),
            prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits::NONE,
        }
    }

    /// Construct an adapter over scheduler sequence `seq_id`, whose layer
    /// state the caller borrows from the pool (`CachePool::layer_state_mut`).
    ///
    /// A sequence with no layer state is kept as such and refused at the first
    /// call. It never falls back to the shared slot: that would run one
    /// request on another's state.
    pub fn for_sequence(
        wrapper: &'a Gemma4Wrapper,
        seq_id: SequenceId,
        state: Option<&'a mut [LayerState]>,
        block_size: usize,
    ) -> Self {
        Self {
            wrapper,
            state: match state {
                Some(state) => StateSource::Pool(RefCell::new(state)),
                None => StateSource::Missing(seq_id),
            },
            rotating_buffer_size: mtp_rotating_buffer_size(block_size),
            prefill_start_offset: 0,
            prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk::process_default(),
            prefill_boundary: mlxcel_core::prefill_plan::PrefillSplits::NONE,
        }
    }

    /// Run `f` over the sequence's layer state, or `None` for the fallback
    /// slot.
    fn with_state<R>(&self, f: impl FnOnce(Option<&mut [LayerState]>) -> R) -> R {
        match &self.state {
            StateSource::Pool(state) => f(Some(&mut **state.borrow_mut())),
            StateSource::Fallback => f(None),
            StateSource::Missing(seq_id) => {
                panic!("Gemma 4 MTP target: sequence {seq_id} holds no scheduler-owned layer state")
            }
        }
    }

    /// Split the row-wise prefill at the chat history boundary the classic
    /// scheduler would split at, so both build the prompt KV from the same
    /// partition. Ignored outside the row-wise (linear singleton) prefill.
    #[must_use]
    pub fn with_prefill_boundary(
        mut self,
        boundary: impl Into<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.prefill_boundary = boundary.into();
        self
    }

    /// Match the scheduler's classic prefill geometry on corrected 31B/12B
    /// target. Other Gemma variants retain their existing prefill path.
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.prefill_chunk_size = chunk_size.into();
        self
    }

    /// Set the adopted prompt-cache prefix length (issue #518).
    ///
    /// When `prefill_start_offset > 0`, the next `prefill_and_seed` forwards
    /// only the suffix `prompt_tokens[prefill_start_offset..]` and reuses the
    /// cached KV for `[..prefill_start_offset]` already resident in the
    /// per-sequence cache slot (restored by the scheduler's APC snapshot
    /// adoption before the burst runs). The default of `0` keeps the cold
    /// full-prompt prefill unchanged, so non-adopting callers (CLI, benches,
    /// existing tests) never need to call this.
    #[must_use]
    pub fn with_prefill_start_offset(mut self, prefill_start_offset: usize) -> Self {
        self.prefill_start_offset = prefill_start_offset;
        self
    }

    /// Slice a `[B, T, H]` hidden tensor down to one position,
    /// preserving the singleton sequence axis (`[B, 1, H]`).
    ///
    /// MTP drafters consume the target hidden state aligned to the last
    /// emitted token, not the full prompt / verify block. During prefill
    /// this is the final prompt position; during verify it is the
    /// `accepted` position selected by the speculative walk.
    pub(crate) fn hidden_at_position(
        hidden_full: &MlxArray,
        position: usize,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden_full);
        debug_assert_eq!(shape.len(), 3, "hidden must be 3-D [B, T, H]");
        let seq_len = shape[1].max(1);
        let pos = (position as i32).min(seq_len - 1);
        mlxcel_core::slice(hidden_full, &[0, pos, 0], &[shape[0], pos + 1, shape[2]])
    }

    /// Slice the final position of a `[B, T, H]` hidden tensor to
    /// `[B, 1, H]`.
    pub(crate) fn last_position_hidden(hidden_full: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden_full);
        debug_assert_eq!(shape.len(), 3, "hidden must be 3-D [B, T, H]");
        let last = shape[1].saturating_sub(1) as usize;
        Self::hidden_at_position(hidden_full, last)
    }

    /// Slice one hidden position and apply the Gemma 4 final norm before
    /// handing it to the assistant drafter.
    ///
    /// Mirrors upstream `speculative_draft_hidden()`; the hidden captured by
    /// `Gemma4SpeculativeSinks` is pre-final-norm, while the MTP assistant
    /// consumes the normalized target hidden stream.
    fn draft_hidden_at_position(
        &self,
        hidden_full: &MlxArray,
        position: usize,
    ) -> UniquePtr<MlxArray> {
        let hidden = Self::hidden_at_position(hidden_full, position);
        self.wrapper
            .speculative_draft_hidden(hidden.as_ref().unwrap())
    }

    /// Final-position variant of [`Self::draft_hidden_at_position`].
    fn last_position_draft_hidden(&self, hidden_full: &MlxArray) -> UniquePtr<MlxArray> {
        let hidden = Self::last_position_hidden(hidden_full);
        self.wrapper
            .speculative_draft_hidden(hidden.as_ref().unwrap())
    }

    /// Slice the captured shared K/V tensors along the seq-len axis by
    /// `rejected = block_size - accepted - 1` so the post-rollback K/V
    /// matches the trimmed cache.
    ///
    /// Mirrors the upstream Python sequence:
    ///
    /// ```python
    /// rejected = block_size - (accepted + 1)
    /// for k, kv in verify_out.shared_kv_states.items():
    ///     K, V = kv
    ///     next_shared_kv[k] = (K[..., :K.shape[-2] - rejected, :], ...)
    /// ```
    ///
    /// `tensors` is the slab vector captured by [`Self::verify_forward`]
    /// (`[k_full, v_full, k_swa, v_swa]` ordering). `rejected == 0`
    /// short-circuits and returns the unchanged tensors so the
    /// full-accept case pays zero overhead.
    pub(crate) fn slice_shared_kv(
        tensors: Vec<UniquePtr<MlxArray>>,
        rejected: usize,
    ) -> Vec<UniquePtr<MlxArray>> {
        if rejected == 0 {
            return tensors;
        }
        tensors
            .into_iter()
            .map(|ptr| {
                let array = ptr.as_ref().expect("shared K/V slab must be non-null");
                let shape = mlxcel_core::array_shape(array);
                // Shape is `[B, num_kv_heads, kv_len, head_dim]`. We
                // crop along axis 2 (kv_len) by `rejected` tokens.
                debug_assert!(
                    shape.len() == 4,
                    "shared K/V slab must be 4-D, got shape {:?}",
                    shape
                );
                let kv_len = shape[2];
                let new_kv_len = kv_len - rejected as i32;
                debug_assert!(
                    new_kv_len >= 0,
                    "slice_shared_kv: rejected ({rejected}) exceeds kv_len ({kv_len})",
                );
                // mlxcel_core::slice takes &[start_0, start_1, ...] and
                // &[stop_0, stop_1, ...] for every axis.
                let starts: Vec<i32> = vec![0, 0, 0, 0];
                let stops: Vec<i32> = vec![shape[0], shape[1], new_kv_len, shape[3]];
                mlxcel_core::slice(array, &starts, &stops)
            })
            .collect()
    }

    /// Keep the captured shared K/V history plus the verify block's `kept`
    /// slots, dropping the rest.
    ///
    /// The tree counterpart of [`Self::slice_shared_kv`]. That one crops
    /// `rejected` entries off the end, which is correct exactly when the
    /// accept set is a prefix of the block. A tree's accepted path is
    /// scattered, so the block region has to be selected and closed up while
    /// the history in front of it is left alone.
    ///
    /// `kept` are block offsets, which equal the accepted nodes' indices
    /// because the block was appended in the tree's topological order. Because
    /// they are strictly increasing and inside `[0, block_size)`, a full-length
    /// selection is the identity and returns the slabs untouched, matching
    /// `slice_shared_kv`'s `rejected == 0` fast path.
    pub(crate) fn gather_shared_kv(
        tensors: Vec<UniquePtr<MlxArray>>,
        block_size: usize,
        kept: &[i32],
    ) -> Vec<UniquePtr<MlxArray>> {
        if kept.len() == block_size {
            return tensors;
        }
        let index = mlxcel_core::from_slice_i32(kept, &[kept.len() as i32]);
        tensors
            .into_iter()
            .map(|ptr| {
                let array = ptr.as_ref().expect("shared K/V slab must be non-null");
                let shape = mlxcel_core::array_shape(array);
                debug_assert!(
                    shape.len() == 4,
                    "shared K/V slab must be 4-D, got shape {:?}",
                    shape
                );
                let kv_len = shape[2];
                let block_start = kv_len - block_size as i32;
                debug_assert!(
                    block_start >= 0,
                    "gather_shared_kv: block_size ({block_size}) exceeds kv_len ({kv_len})",
                );
                let block = mlxcel_core::slice(
                    array,
                    &[0, 0, block_start, 0],
                    &[shape[0], shape[1], kv_len, shape[3]],
                );
                let picked = mlxcel_core::take(&block, &index, 2);
                if block_start == 0 {
                    // No history in front of the block; concatenating an empty
                    // head would be a no-op with an extra graph node.
                    return picked;
                }
                let head = mlxcel_core::slice(
                    array,
                    &[0, 0, 0, 0],
                    &[shape[0], shape[1], block_start, shape[3]],
                );
                mlxcel_core::concatenate(&head, &picked, 2)
            })
            .collect()
    }

    /// Diagnostic: report the top-two logit gap at every verify position.
    ///
    /// The exactness contract only breaks when a kernel difference flips an
    /// argmax, and a flip needs the top two logits to sit inside that
    /// difference. So the question "can we keep the fast kernel and stay
    /// exact" reduces to two distributions: how far apart the top two usually
    /// are, and how far the kernels move a logit. This prints the first;
    /// running it under both kernel selections and diffing gives the second
    /// (issue #1188).
    ///
    /// Gated on `MLXCEL_MTP_GAP_LOG` and off otherwise, because it costs a
    /// `topk` and a host read per verify position.
    fn log_top_two_gaps(logits: &MlxArray, ids: &[i32]) {
        if std::env::var("MLXCEL_MTP_GAP_LOG").is_err() {
            return;
        }
        let top2 = mlxcel_core::topk(logits, 2, -1);
        let as_f32 = mlxcel_core::astype(&top2, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&as_f32);
        let bytes = mlxcel_core::array_to_raw_bytes(&as_f32);
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for (position, id) in ids.iter().enumerate() {
            let a = vals.get(position * 2).copied().unwrap_or(0.0);
            let b = vals.get(position * 2 + 1).copied().unwrap_or(0.0);
            let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
            // Machine-readable on purpose: this is analysed offline against a
            // second run under the other kernel.
            eprintln!("MTPGAP\t{position}\t{id}\t{hi:.6}\t{lo:.6}\t{:.6}", hi - lo);
        }
    }

    /// The target tokens of a `[1, K, vocab]` verify block (after token
    /// bias), position `i` standing for absolute position
    /// `draw_position + i`: the keyed draws there for a seeded, unfiltered
    /// sampler ([`mlxcel_core::sampling_keyed::keyed_block_tokens`], #4154),
    /// otherwise the per-position argmax, unchanged. Every MTP target's
    /// linear verify calls this, so a keyed request is keyed at every verify
    /// position on every family.
    pub(crate) fn verify_tokens(
        logits: &MlxArray,
        sampler: &SamplingConfig,
        draw_position: usize,
    ) -> Vec<i32> {
        Self::keyed_verify_tokens(logits, sampler, draw_position)
            .unwrap_or_else(|| Self::argmax_per_position(logits))
    }

    /// The keyed half of [`Self::verify_tokens`]: `None` outside the keyed
    /// scope.
    fn keyed_verify_tokens(
        logits: &MlxArray,
        sampler: &SamplingConfig,
        draw_position: usize,
    ) -> Option<Vec<i32>> {
        mlxcel_core::sampling_keyed::keyed_block_tokens(logits, sampler, &[draw_position])
            .and_then(|mut rows| rows.pop())
    }

    pub(crate) fn argmax_per_position(logits: &MlxArray) -> Vec<i32> {
        let shape = mlxcel_core::array_shape(logits);
        debug_assert!(shape.len() == 3, "expected [1, block_size, vocab] logits");
        let block_size = shape[1];

        // `argmax_last_axis` reduces over the trailing axis, producing
        // `[1, block_size]`.
        let argmax = mlxcel_core::argmax_last_axis(logits);
        mlxcel_core::eval(&argmax);

        // Materialize all positions with one host copy. Re-entering MLX
        // once per scalar made the real-model MTP path sync on every
        // verify position, which dominated the small K=4 verify loop.
        materialize_argmax_i32_vec(&argmax, block_size as usize)
    }

    /// Compute per-position [`mlxcel_core::sampling::TokenLogprobData`]
    /// for a `[1, block_size, vocab]` verify-logits tensor, one entry
    /// per position aligned 1:1 with `target_tokens`.
    ///
    /// The verify forward is greedy-only today (`temperature == 0`,
    /// pure argmax — see [`Self::argmax_per_position`]), so the
    /// per-position logits ARE the penalty-adjusted logits the classic
    /// decode path would feed `compute_logprobs`: no temperature
    /// scaling, no history-dependent penalty applied during verify.
    /// That makes the resulting logprobs byte-identical to the classic
    /// path's decode-token logprobs for greedy sampling.
    ///
    /// Returns `None` when `logprobs_config.enabled` is false (the
    /// zero-overhead path — no slicing, no log-softmax).
    pub(crate) fn per_position_logprobs(
        logits: &MlxArray,
        target_tokens: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    ) -> Option<Vec<mlxcel_core::sampling::TokenLogprobData>> {
        if !logprobs_config.enabled {
            return None;
        }
        let shape = mlxcel_core::array_shape(logits);
        debug_assert!(shape.len() == 3, "expected [1, block_size, vocab] logits");
        let vocab = shape[2];
        let mut out: Vec<mlxcel_core::sampling::TokenLogprobData> =
            Vec::with_capacity(target_tokens.len());
        for (pos, &tok) in target_tokens.iter().enumerate() {
            // Slice position `pos` to a `[1, vocab]` tensor — the shape
            // `compute_logprobs` expects.
            let pos_i32 = pos as i32;
            let pos_logits_3d =
                mlxcel_core::slice(logits, &[0, pos_i32, 0], &[1, pos_i32 + 1, vocab]);
            let pos_logits = mlxcel_core::reshape(&pos_logits_3d, &[1, vocab]);
            // `compute_logprobs` returns `Some` here because
            // `logprobs_config.enabled` is true (checked above); the
            // `unwrap_or` is a defensive fallback that should never
            // fire.
            let lp = mlxcel_core::sampling::compute_logprobs(&pos_logits, tok, logprobs_config)
                .unwrap_or(mlxcel_core::sampling::TokenLogprobData {
                    token_id: tok,
                    logprob: 0.0,
                    top_alternatives: Vec::new(),
                });
            out.push(lp);
        }
        Some(out)
    }
}

impl<'a> MtpTarget for Gemma4MtpTargetAdapter<'a> {
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        // Suffix-only prefill for an adopted prompt-cache prefix (issue #518).
        // When `prefill_start_offset > 0` the sequence's layer state already
        // holds the KV for `prompt_tokens[..offset]` (the scheduler's APC
        // snapshot restore populated the same pool `LayerState` vector this
        // adapter borrows), so forwarding the whole prompt
        // would double-prefill and corrupt the cache. We forward only the
        // suffix; the cache's restored `offset` drives RoPE so the suffix
        // tokens rotate at their true absolute positions. `offset == 0` (cold)
        // takes the whole prompt, byte-identical to the pre-#518 path. A
        // degenerate `offset >= prompt_len` is guarded upstream in
        // `run_mtp_burst` (declined to classic), so `saturating` here is purely
        // defensive and never trims the last prompt position in practice.
        let offset = self.prefill_start_offset.min(prompt_tokens.len());
        let forward_tokens = &prompt_tokens[offset..];
        let mut sinks = Gemma4SpeculativeSinks::with_hidden_and_shared_kv();
        let logits = if self.wrapper.mtp_requires_linear_singleton() {
            // Verify parity assumes equal prefix state. M=6449 prefill and
            // thirteen M<=512 scheduler chunks do not produce identical KV,
            // and neither does a chat prompt prefilled without the classic
            // history-boundary split.
            let ranges = mtp_prefill_ranges(
                offset,
                prompt_tokens.len(),
                self.prefill_chunk_size,
                self.prefill_boundary,
            );
            let mut chunks = ranges
                .into_iter()
                .map(|range| &prompt_tokens[range])
                .peekable();
            let mut last = None;
            while let Some(chunk) = chunks.next() {
                // The client can leave while a piece runs (issue #4377).
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                #[cfg(test)]
                crate::models::prefill_test_support::record_prefill_forward(chunk.len());
                let input = mlxcel_core::from_slice_i32(chunk, &[1, chunk.len() as i32]);
                let capture = chunks.peek().is_none().then_some(&mut sinks);
                let logits =
                    self.with_state(|state| self.wrapper.prefill_mtp_chunk(&input, state, capture));
                mlxcel_core::eval(&logits);
                last = Some(logits);
            }
            last.expect("MTP prefill requires an uncached suffix")
        } else {
            // One forward, which a client that leaves cannot stop.
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            #[cfg(test)]
            crate::models::prefill_test_support::record_prefill_forward(forward_tokens.len());
            let prompt_arr =
                mlxcel_core::from_slice_i32(forward_tokens, &[1, forward_tokens.len() as i32]);
            self.with_state(|state| {
                self.wrapper.forward_with_speculative_sinks(
                    &prompt_arr,
                    None,
                    None,
                    None,
                    state,
                    None,
                    Some(&mut sinks),
                    None,
                )
            })
        };
        self.with_state(|state| {
            self.wrapper
                .enable_mtp_rotating_cache_buffer(state, self.rotating_buffer_size)
        });

        // Sample the first bonus from the last-position logits.
        // `token_history` carries the history-dependent-penalty context
        // (repetition / frequency / presence / DRY) so the first bonus
        // is byte-identical to the classic decode path's first token
        // `sample_token_optimized` returns
        // `(token_arr, adjusted_logits)`; `adjusted_logits` is the
        // penalty-adjusted `[1, vocab]` slice the bonus was sampled
        // from, and feeds `compute_logprobs` so the first-bonus logprob
        // is byte-identical to the classic path's first-token logprob
        // Drawn at the prompt length, the position plain decode draws its first
        // token at, so a seeded, unfiltered request takes the keyed draw (#4154).
        let (token_arr, adjusted_logits) =
            sample_token_optimized_at(&logits, sampler, token_history, prompt_tokens.len());
        mlxcel_core::eval(&token_arr);
        let first_bonus = mlxcel_core::item_i32(&token_arr);
        let first_bonus_lp =
            mlxcel_core::sampling::compute_logprobs(&adjusted_logits, first_bonus, logprobs_config);

        // Build the seed MtpVerifyOutput from the captured sinks.
        // `hidden_full` is the last entry in the hidden-sink (since we
        // didn't pass `capture_layer_ids`, the sink has exactly one
        // entry: the last decoder layer's pre-norm hidden state for the
        // full prompt). The drafter consumes only the final prompt
        // position, so slice `[1, prompt_len, H]` to `[1, 1, H]`.
        let hidden_sink = sinks
            .hidden_sink
            .expect("with_hidden_and_shared_kv installs the hidden sink");
        let hidden_full = hidden_sink
            .into_iter()
            .next_back()
            .expect("hidden sink must carry at least one entry after a forward pass");
        let next_hidden = self.last_position_draft_hidden(hidden_full.as_ref().unwrap());

        // Materialize the shared K/V vector in the canonical
        // `[k_full, v_full, k_swa, v_swa]` order. The wrapper's
        // `shared_kv_sink` is a HashMap keyed by attention kind name.
        let shared_kv_map = sinks
            .shared_kv_sink
            .expect("with_hidden_and_shared_kv installs the shared K/V sink");
        let mut next_shared_kv: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(4);
        if let Some((k_full, v_full)) = shared_kv_map.get("full_attention") {
            next_shared_kv.push(mlxcel_core::copy(k_full.as_ref().unwrap()));
            next_shared_kv.push(mlxcel_core::copy(v_full.as_ref().unwrap()));
        }
        if let Some((k_swa, v_swa)) = shared_kv_map.get("sliding_attention") {
            next_shared_kv.push(mlxcel_core::copy(k_swa.as_ref().unwrap()));
            next_shared_kv.push(mlxcel_core::copy(v_swa.as_ref().unwrap()));
        }

        // After prefill the cache holds `prompt_tokens.len()` entries;
        // the bonus token is NOT yet in the cache (it will be the first
        // slot of the first round's verify input). `kv_offset` therefore
        // equals `prompt_tokens.len()`, while the drafter's RoPE/query
        // anchor is the last valid cache token (`kv_offset - 1`) per the
        // latest upstream reference.
        let kv_offset = prompt_tokens.len();
        let bonus_position = mtp_draft_position(kv_offset);

        let seed = MtpVerifyOutput {
            next_hidden,
            next_shared_kv,
            kv_offset,
            bonus_position,
            // The Gemma 4 assistant drafter is stateless per round; no
            // full-block hidden is advertised, so the round loop skips the
            // stateful-drafter history hooks.
            verify_hidden_full: None,
        };
        Some((first_bonus, seed, first_bonus_lp))
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        // Build a `[1, 1]` input_ids tensor and route through the
        // wrapper's `input_embeddings` accessor (which forwards to the
        // text model's `embed_tokens.forward(...)`).
        let input_ids = mlxcel_core::from_slice_i32(&[token_id], &[1, 1]);
        // `Gemma4Wrapper::input_embeddings` is `pub(crate)`, so we go
        // through the `LanguageModel::embed_tokens` trait method
        // (returns `Option<UniquePtr<MlxArray>>` for the LM contract;
        // Gemma 4 always returns `Some` because it owns its embedding
        // table).
        <Gemma4Wrapper as mlxcel_core::generate::LanguageModel>::embed_tokens(
            self.wrapper,
            &input_ids,
        )
        .expect("Gemma4Wrapper exposes its embed_tokens table")
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.verify_forward_with_mask(
            verify_input,
            None,
            sampler,
            logprobs_config,
            Some(draw_position),
        )
    }

    /// Verify a draft tree in one forward.
    ///
    /// Gemma 4 can do this because it has no recurrent state: the tree mask
    /// makes siblings invisible to each other and every layer is attention,
    /// so one flattened forward over the nodes is exact (issue #1204). A
    /// hybrid target cannot, which is why the trait default refuses and why
    /// Qwen 3.5 overrides it to say so.
    ///
    /// The mask is sized against the cache the next forward will read, taken
    /// from `sequence_kv_offset` rather than threaded down from the round
    /// loop, so there is one source for the offset instead of two that can
    /// drift apart.
    fn verify_forward_tree(
        &self,
        tree: &mlxcel_core::speculative::mtp::tree::DraftTree,
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    ) -> Result<VerifyForwardOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported>
    {
        if self.wrapper.mtp_requires_linear_singleton()
            && tree
                .depths()
                .iter()
                .enumerate()
                .any(|(index, depth)| *depth != index as i32)
        {
            return Err(
                mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported {
                    reason: "Gemma 4 row-wise exact verification requires a linear draft layout",
                },
            );
        }
        let offset = self
            .with_state(|state| self.wrapper.sequence_kv_offset(state))
            .max(0) as usize;
        let nodes = tree.len();
        // MLX additive masks are f32 with 0 to attend; the blocking value is
        // a large negative rather than -inf so an all-masked row cannot turn
        // into NaN through the softmax.
        let flat = tree.additive_mask_with_history(offset, -1.0e9);
        let mask = mlxcel_core::from_slice_f32(&flat, &[nodes as i32, (offset + nodes) as i32]);
        // The mask says what each node can see; the depths say where it sits.
        // A tree needs both, and the second one is what a flattened block
        // silently gets wrong as soon as it stops being a chain.
        Ok(self.verify_forward_with_mask_and_positions(
            tree.tokens(),
            Some(&mask),
            Some(tree.depths()),
            sampler,
            logprobs_config,
            None,
        ))
    }

    /// Gemma 4 can round-trip a tree whenever every cache of this sequence can
    /// still address its verify block as a contiguous tail.
    ///
    /// The verify half is always available: the tree mask solves it and every
    /// layer here is attention. The rollback half is not, because the
    /// sliding-window layers hold a rotating cache and a wrapped ring has no
    /// contiguous tail to select from. So this reads cache state rather than
    /// returning a constant, and the round loop has to ask each round.
    fn tree_round_is_available(&self) -> bool {
        !self.wrapper.mtp_requires_linear_singleton()
            && self.with_state(|state| self.wrapper.can_gather_speculative_cache(state))
    }

    /// Roll the target cache back to a draft tree's accepted **path**.
    ///
    /// [`Self::verify_finalize`] trims `block_size - accepted - 1` entries off
    /// the tail, which is right exactly when the accept set is a prefix. The
    /// tree's is a path, so the survivors are scattered through the block and
    /// the rollback selects them and closes the gap instead (issue #1204).
    ///
    /// `path` is the walk's node indices from the root through the last
    /// accepted node. They double as block offsets, because the verify block
    /// was appended in the tree's topological order, and `path[0]` is the root
    /// the target already committed to, so it is always kept.
    ///
    /// For a linear tree the path is `[0, 1, ..., accepted]`, the selection is
    /// a prefix, and every step below reduces to the linear one: the gather
    /// equals a `trim`, the shared-K/V gather equals the tail slice, and the
    /// hidden is read at the same position. That is the equivalence to test
    /// first when the round loop is wired.
    ///
    /// The capability check is a guard, not the contract. It is here so a
    /// wrapped sliding-window ring produces a named refusal rather than a
    /// silently wrong window, but by this point the block is already on the
    /// cache and a refusal is not recoverable. The round loop is what has to
    /// ask `can_gather_speculative_cache` before it drafts a tree.
    fn verify_finalize_tree(
        &self,
        path: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported> {
        use mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported;

        if path.is_empty() {
            return Err(TreeVerifyUnsupported {
                reason: "an accepted path always contains the root, so an empty one is a bug",
            });
        }
        if !self.with_state(|state| self.wrapper.can_gather_speculative_cache(state)) {
            return Err(TreeVerifyUnsupported {
                reason: "a Gemma 4 sliding-window ring has wrapped, so its verify block is no \
                         longer a contiguous tail that a path selection can address",
            });
        }

        let mut tensors = captured.tensors;
        if tensors.is_empty() {
            return Err(TreeVerifyUnsupported {
                reason: "VerifyCaptured must carry at least the hidden tensor at index 0",
            });
        }
        let hidden_full = tensors.remove(0);

        // The drafter's next hidden comes from the last accepted node. For a
        // tree that is a node index rather than an accept count; the two
        // coincide on a linear tree, which is the equivalence.
        let last_accepted = *path.last().expect("checked non-empty above");
        let next_hidden =
            self.draft_hidden_at_position(hidden_full.as_ref().unwrap(), last_accepted);

        let kept: Vec<i32> = path.iter().map(|&node| node as i32).collect();
        if self
            .with_state(|state| {
                self.wrapper
                    .gather_speculative_cache(state, block_size as i32, &kept)
            })
            .is_err()
        {
            return Err(TreeVerifyUnsupported {
                reason: "the Gemma 4 target cache refused the accepted path selection",
            });
        }

        let next_shared_kv = Self::gather_shared_kv(tensors, block_size, &kept);

        // Same rebind as the linear finalize: the absolute post-rollback cache
        // offset, read from the wrapper rather than derived from the accept
        // count, so the drafter's RoPE anchor cannot drift.
        let kv_offset = self
            .with_state(|state| {
                self.wrapper
                    .speculative_cache_offset(state, "full_attention")
            })
            .max(0) as usize;
        let bonus_position = mtp_draft_position(kv_offset);

        Ok(MtpVerifyOutput {
            next_hidden,
            next_shared_kv,
            kv_offset,
            bonus_position,
            verify_hidden_full: None,
        })
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        // Pop the hidden out of the captured tensors. The convention
        // documented on `VerifyCaptured` is index 0 = hidden_full,
        // indices 1.. = the shared K/V slabs in
        // `[k_full, v_full, k_swa, v_swa]` order.
        let mut tensors = captured.tensors;
        assert!(
            !tensors.is_empty(),
            "VerifyCaptured must carry at least the hidden tensor at index 0"
        );
        let hidden_full = tensors.remove(0);
        let next_hidden = self.draft_hidden_at_position(hidden_full.as_ref().unwrap(), accepted);

        // Per-row tail-zero rollback. For B = 1 the accept slice is a
        // single-element view; the rotating-cache zeroing inside
        // `rollback_speculative_cache` is a no-op when `accepted.len() == 1`.
        let accepted_i32 = accepted as i32;
        let block_size_i32 = block_size as i32;
        let _ = self.with_state(|state| {
            self.wrapper
                .rollback_speculative_cache(state, &[accepted_i32], block_size_i32)
        });

        // Slice the captured shared K/V to the post-rollback length.
        let rejected = block_size - accepted - 1;
        let next_shared_kv = Self::slice_shared_kv(tensors, rejected);

        // Upstream rebinds the drafter with `prompt_cache[0].offset`
        // *after* rollback, i.e. the absolute post-rollback target cache
        // offset. Returning `accepted + 1` here was only a per-round
        // delta; the generator forwards this value verbatim to
        // `set_shared_kv`, so the drafter's RoPE position and
        // bidirectional masks drifted back to tiny offsets after the
        // first verify round. Read the cache directly so
        // the Rust path mirrors the Python reference and keeps
        // `kv_valid_len == kv_len` in the no-padding fast path. The drafter
        // query/RoPE anchor itself is `kv_offset - 1`, matching upstream
        // `_mtp_draft_position(kv_offset)`.
        let kv_offset = self
            .with_state(|state| {
                self.wrapper
                    .speculative_cache_offset(state, "full_attention")
            })
            .max(0) as usize;
        let bonus_position = mtp_draft_position(kv_offset);

        MtpVerifyOutput {
            next_hidden,
            next_shared_kv,
            kv_offset,
            bonus_position,
            verify_hidden_full: None,
        }
    }

    fn num_layers(&self) -> usize {
        self.wrapper.num_layers_value()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.wrapper.eos_token_ids_value()
    }
}

/// MTP target adapter for the Gemma 4 VLM wrapper.
///
/// Reuses [`Gemma4MtpTargetAdapter`] internally by delegating to the
/// VLM wrapper's inner text model. The VLM wrapper itself holds no
/// speculative state — vision features are fully prefilled before the
/// MTP round loop begins, so the round loop only interacts with the
/// text backbone (mirrors the [`mlxcel_core::drafter::dflash::SpeculativeTarget`]
/// VLM impl on `Qwen35VLModel`).
pub struct Gemma4VLMtpTargetAdapter<'a> {
    inner: Gemma4MtpTargetAdapter<'a>,
}

impl<'a> Gemma4VLMtpTargetAdapter<'a> {
    /// Construct an adapter over the inner text model's fallback slot.
    pub fn fallback(vlm: &'a crate::vision::Gemma4VLModel) -> Self {
        Self::fallback_with_block_size(vlm, 4)
    }

    /// Construct an adapter over the inner text model's fallback slot with the
    /// effective MTP block size.
    pub fn fallback_with_block_size(
        vlm: &'a crate::vision::Gemma4VLModel,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpTargetAdapter::fallback_with_block_size(&vlm.text_model, block_size),
        }
    }

    /// Construct an adapter over scheduler sequence `seq_id`'s layer state.
    pub fn for_sequence(
        vlm: &'a crate::vision::Gemma4VLModel,
        seq_id: SequenceId,
        state: Option<&'a mut [LayerState]>,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpTargetAdapter::for_sequence(&vlm.text_model, seq_id, state, block_size),
        }
    }

    /// Set the adopted prompt-cache prefix length (issue #518), delegating to
    /// the inner text-model adapter. See
    /// [`Gemma4MtpTargetAdapter::with_prefill_start_offset`].
    #[must_use]
    pub fn with_prefill_start_offset(mut self, prefill_start_offset: usize) -> Self {
        self.inner = self.inner.with_prefill_start_offset(prefill_start_offset);
        self
    }

    /// Forward the scheduler's classic prefill chunk size to the text target.
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.inner = self.inner.with_prefill_chunk_size(chunk_size);
        self
    }

    /// Forward the classic history-boundary split to the text target.
    #[must_use]
    pub fn with_prefill_boundary(
        mut self,
        boundary: impl Into<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.inner = self.inner.with_prefill_boundary(boundary);
        self
    }
}

impl<'a> MtpTarget for Gemma4VLMtpTargetAdapter<'a> {
    /// Delegated to the inner text adapter, which is where the caches a tree
    /// rollback selects from actually live. Inheriting the refusing defaults
    /// here made the whole tree path dead for every multimodal Gemma 4
    /// checkpoint while the text-only one worked, which is not a distinction
    /// anything about trees justifies: the vision tower is not in the verify
    /// forward at all (issue #1204).
    fn tree_round_is_available(&self) -> bool {
        self.inner.tree_round_is_available()
    }

    fn verify_forward_tree(
        &self,
        tree: &mlxcel_core::speculative::mtp::tree::DraftTree,
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    ) -> Result<VerifyForwardOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported>
    {
        self.inner
            .verify_forward_tree(tree, sampler, logprobs_config)
    }

    fn verify_finalize_tree(
        &self,
        path: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported> {
        self.inner.verify_finalize_tree(path, block_size, captured)
    }

    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        self.inner.prefill_and_seed(
            prompt_tokens,
            sampler,
            token_history,
            logprobs_config,
            cancel,
        )
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        self.inner.embed_token(token_id)
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.inner
            .verify_forward(verify_input, sampler, logprobs_config, draw_position)
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.inner.verify_finalize(accepted, block_size, captured)
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.inner.eos_token_ids()
    }
}

/// MTP target adapter for the Gemma 4 Unified wrapper.
///
/// Reuses [`Gemma4MtpTargetAdapter`] internally by delegating to the Unified
/// wrapper's inner text model. Identical rationale to
/// [`Gemma4VLMtpTargetAdapter`]: any multimodal (image / audio) features are
/// fully prefilled before the MTP round loop begins, so the round loop only
/// interacts with the text backbone — draft and verify operate on text tokens.
/// The encoder-free vision embedder and per-layer-inputs state of
/// [`crate::vision::Gemma4UnifiedModel`] hold no speculative state.
pub struct Gemma4UnifiedMtpTargetAdapter<'a> {
    inner: Gemma4MtpTargetAdapter<'a>,
}

impl<'a> Gemma4UnifiedMtpTargetAdapter<'a> {
    /// Construct an adapter over the inner text model's fallback slot.
    pub fn fallback(unified: &'a crate::vision::Gemma4UnifiedModel) -> Self {
        Self::fallback_with_block_size(unified, 4)
    }

    /// Construct an adapter over the inner text model's fallback slot with the
    /// effective MTP block size.
    pub fn fallback_with_block_size(
        unified: &'a crate::vision::Gemma4UnifiedModel,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpTargetAdapter::fallback_with_block_size(
                &unified.text_model,
                block_size,
            ),
        }
    }

    /// Construct an adapter over scheduler sequence `seq_id`'s layer state.
    pub fn for_sequence(
        unified: &'a crate::vision::Gemma4UnifiedModel,
        seq_id: SequenceId,
        state: Option<&'a mut [LayerState]>,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpTargetAdapter::for_sequence(
                &unified.text_model,
                seq_id,
                state,
                block_size,
            ),
        }
    }

    /// Set the adopted prompt-cache prefix length (issue #518), delegating to
    /// the inner text-model adapter. See
    /// [`Gemma4MtpTargetAdapter::with_prefill_start_offset`].
    #[must_use]
    pub fn with_prefill_start_offset(mut self, prefill_start_offset: usize) -> Self {
        self.inner = self.inner.with_prefill_start_offset(prefill_start_offset);
        self
    }

    /// Forward the scheduler's classic prefill chunk size to the text target.
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.inner = self.inner.with_prefill_chunk_size(chunk_size);
        self
    }

    /// Forward the classic history-boundary split to the text target.
    #[must_use]
    pub fn with_prefill_boundary(
        mut self,
        boundary: impl Into<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.inner = self.inner.with_prefill_boundary(boundary);
        self
    }
}

impl<'a> MtpTarget for Gemma4UnifiedMtpTargetAdapter<'a> {
    /// Delegated to the inner text adapter, which is where the caches a tree
    /// rollback selects from actually live. Inheriting the refusing defaults
    /// here made the whole tree path dead for every multimodal Gemma 4
    /// checkpoint while the text-only one worked, which is not a distinction
    /// anything about trees justifies: the vision tower is not in the verify
    /// forward at all (issue #1204).
    fn tree_round_is_available(&self) -> bool {
        self.inner.tree_round_is_available()
    }

    fn verify_forward_tree(
        &self,
        tree: &mlxcel_core::speculative::mtp::tree::DraftTree,
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
    ) -> Result<VerifyForwardOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported>
    {
        self.inner
            .verify_forward_tree(tree, sampler, logprobs_config)
    }

    fn verify_finalize_tree(
        &self,
        path: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpVerifyOutput, mlxcel_core::speculative::mtp::target::TreeVerifyUnsupported> {
        self.inner.verify_finalize_tree(path, block_size, captured)
    }

    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        self.inner.prefill_and_seed(
            prompt_tokens,
            sampler,
            token_history,
            logprobs_config,
            cancel,
        )
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        self.inner.embed_token(token_id)
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.inner
            .verify_forward(verify_input, sampler, logprobs_config, draw_position)
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.inner.verify_finalize(accepted, block_size, captured)
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.inner.eos_token_ids()
    }
}

// ===========================================================================
// Batched MTP target adapter (B > 1)
// ===========================================================================

/// Drafter-requested capture-layer ids for the batched verify path.
///
/// `None` means "capture the last decoder layer's pre-norm hidden state
/// only" — which is exactly the seed/verify contract the B = 1 adapter
/// uses (it passes `capture_layer_ids: None` to
/// `forward_with_speculative_sinks`). The batched MTP path reuses that
/// shape: `MtpBatchedVerifyOutput::next_hidden` is the last-layer hidden
/// at the accepted position, `[B, 1, backbone]`.
const BATCHED_CAPTURE_LAYER_IDS: Option<&[usize]> = None;

/// Batched MTP target adapter binding a [`Gemma4Wrapper`] to a
/// **caller-owned** `[B, ...]` cache vector.
///
/// ## Why this is a distinct struct from [`Gemma4MtpTargetAdapter`]
///
/// The B = 1 adapter routes every trait call through the wrapper's
/// per-[`SequenceId`] cache slot. That slot model is single-row by
/// construction — one `Vec<Cache>` per `SequenceId` — so it cannot
/// express a `[B, ...]` verify forward where all `B` rows advance
/// through one MLX dispatch. The batched adapter instead owns a single
/// `Vec<Cache>` (every per-layer cache carries a leading batch dim `B`)
/// and drives it through
/// [`Gemma4Wrapper::forward_with_speculative_sinks_explicit_cache`].
///
/// ## Interior mutability
///
/// [`MtpTarget`]'s trait methods take `&self` (the round-loop driver
/// holds the target by shared reference for the burst's lifetime), but
/// the batched verify forward MUST mutate the `[B, ...]` cache in place.
/// The cache is therefore held behind a [`RefCell`]. The scheduler is
/// single-threaded (every MLX dispatch goes through the same stream), so
/// a `RefCell` is sufficient — no `Mutex` is needed. Each trait method
/// borrows the cache mutably for the duration of one forward; the borrow
/// is released before the method returns, so no two borrows ever
/// overlap.
///
/// ## Scope: equal-length and variable-length prompts within a window
///
/// `prefill_and_seed_batched` forwards the `[B, max_prompt_len]` prompt
/// batch in one pass. When every row's prompt is the **same length**, the
/// 2-D causal masks (`create_causal_mask(L, 0)`) broadcast cleanly across
/// the batch and the result is byte-identical to running B separate B = 1
/// prefills.
///
/// **Variable-length (ragged)** prompts are handled by
/// [`Self::prefill_and_seed_batched_ragged`] (routed automatically when the
/// rows differ in length), gated upstream by the
/// `MLXCEL_ENABLE_MTP_BATCH_RAGGED` opt-in. Each row is left-padded to
/// `max_prompt_len` with a per-row left-padding causal mask; in the eligible
/// non-capped regime (`max_prompt_len <= sliding_window`) that single mask is
/// byte-identical to the windowed left-padding mask, so it is correct for both
/// the full-attention and sliding-window layers. Greedy parity is preserved by
/// the left-padding uniform per-row position shift (see that method's docs).
/// The verify rounds are always uniform width (`block_size` per row) so they
/// are unconditionally batched; the constant per-row `left_padding` stashed at
/// prefill keeps every round in each row's shifted RoPE frame.
pub struct Gemma4MtpBatchedTargetAdapter<'a> {
    /// Borrowed target wrapper. The wrapper owns its weights; this
    /// adapter owns the per-burst `[B, ...]` cache separately.
    wrapper: &'a Gemma4Wrapper,
    /// The caller-owned `[B, ...]` per-layer cache for this burst. Starts
    /// empty; the first `prefill_and_seed_batched` grows every per-layer
    /// cache with a leading batch dim `B`. Held behind a `RefCell` so the
    /// `&self` trait methods can mutate it in place — see the struct
    /// docstring.
    caches: RefCell<Vec<Cache>>,
    /// Batch size. Set at construction; every trait call's per-row
    /// vectors must match this length.
    batch_size: usize,
    /// Buffered rotating-cache slack for MTP verify append + rollback.
    rotating_buffer_size: i32,
    /// Per-row logical target cache lengths (= each row's `kv_valid_len`). The
    /// physical cache offset is the global max after rollback, but shorter rows
    /// have their tails zeroed and must pass their own valid length to the
    /// drafter masks and RoPE anchor. For the equal-length path every entry
    /// equals the shared prompt length; for the ragged (left-padded) path each
    /// entry is the row's unpadded prompt length plus the tokens accepted so
    /// far.
    positions: RefCell<Vec<usize>>,
    /// Per-row left-padding extent in the shared K/V seq-len axis. `0` for every
    /// row on the equal-length path; `max_prompt_len - prompt_len[r]` on the
    /// ragged path, constant across the whole burst (the prompt's leading
    /// padding is never trimmed). Threaded into every seed so the drafter rolls
    /// each row's K/V into the prefix-valid layout and rotates queries in the
    /// row's shifted frame.
    left_padding: RefCell<Vec<usize>>,
    /// Classic serving prefill chunk size, used by the per-row prefill on the
    /// row-wise geometries (issue #2190); zero keeps one forward per segment.
    /// Mirrors [`Gemma4MtpTargetAdapter`]'s field of the same name.
    prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk,
    /// Per-row chat history boundary (issue #1143) for that prefill; `None`
    /// rows, and rows past the end of this vector, have no boundary.
    prefill_boundaries: Vec<mlxcel_core::prefill_plan::PrefillSplits>,
}

impl<'a> Gemma4MtpBatchedTargetAdapter<'a> {
    /// Construct a batched adapter for a `batch_size`-row burst.
    ///
    /// The adapter allocates a fresh `[B, ...]` cache vector via
    /// [`Gemma4Wrapper::make_speculative_caches`]; the cache is empty
    /// until the first `prefill_and_seed_batched` call.
    pub fn new(wrapper: &'a Gemma4Wrapper, batch_size: usize) -> Self {
        Self::new_with_block_size(wrapper, batch_size, 4)
    }

    /// Construct a batched adapter with the effective MTP block size requested
    /// by the dispatch path. Sliding layers get a small upstream-style
    /// rollback buffer from the first prefill onward.
    pub fn new_with_block_size(
        wrapper: &'a Gemma4Wrapper,
        batch_size: usize,
        block_size: usize,
    ) -> Self {
        assert!(
            batch_size >= 1,
            "Gemma4MtpBatchedTargetAdapter: batch_size must be >= 1",
        );
        let rotating_buffer_size = mtp_rotating_buffer_size(block_size);
        Self {
            wrapper,
            caches: RefCell::new(wrapper.make_speculative_caches()),
            batch_size,
            rotating_buffer_size,
            positions: RefCell::new(vec![0; batch_size]),
            left_padding: RefCell::new(vec![0; batch_size]),
            prefill_chunk_size: mlxcel_core::prefill_plan::PrefillChunk::process_default(),
            prefill_boundaries: Vec::new(),
        }
    }

    /// Use the serving prefill chunk size for the per-row prefill the
    /// row-wise geometries take (issue #2190). Zero means one forward.
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.prefill_chunk_size = chunk_size.into();
        self
    }

    /// Split each row's prefill at its classic history boundary (issue #1143),
    /// as [`Gemma4MtpTargetAdapter::with_prefill_boundary`] does for B = 1.
    #[must_use]
    pub fn with_prefill_boundaries(
        mut self,
        boundaries: Vec<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.prefill_boundaries = boundaries;
        self
    }

    /// Batch size accessor (test / diagnostic).
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Build a `[B, width]` i32 tensor from per-row token slices that all
    /// have the same `width`. Returns an `Err` if any row's width
    /// differs from the first (the batched verify forward requires a
    /// rectangular input).
    fn rectangular_input(
        per_row: &[Vec<i32>],
        expected_batch: usize,
    ) -> Result<(UniquePtr<MlxArray>, i32), DrafterError> {
        if per_row.len() != expected_batch {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 batched MTP target: expected {expected_batch} rows, got {}",
                    per_row.len()
                ),
            });
        }
        if per_row.is_empty() {
            return Err(DrafterError::DraftFailed {
                reason: "Gemma4 batched MTP target: empty batch".to_string(),
            });
        }
        let width = per_row[0].len();
        if width == 0 {
            return Err(DrafterError::DraftFailed {
                reason: "Gemma4 batched MTP target: rows must be non-empty".to_string(),
            });
        }
        for (r, row) in per_row.iter().enumerate() {
            if row.len() != width {
                return Err(DrafterError::DraftFailed {
                    reason: format!(
                        "Gemma4 batched MTP target: row {r} has width {} but row 0 has \
                         width {width}; the batched verify forward requires a \
                         rectangular [B, width] input (equal-length rows)",
                        row.len()
                    ),
                });
            }
        }
        let mut flat: Vec<i32> = Vec::with_capacity(expected_batch * width);
        for row in per_row {
            flat.extend_from_slice(row);
        }
        let arr = mlxcel_core::from_slice_i32(&flat, &[expected_batch as i32, width as i32]);
        Ok((arr, width as i32))
    }

    /// Build a **left-padded** `[B, max_prompt_len]` i32 tensor from per-row
    /// prompt slices of (possibly) different lengths, returning the padded
    /// tensor plus per-row `(max_len, left_padding, valid_len)` metadata.
    ///
    /// Row `r` (length `L_r`) is placed at padded indices
    /// `[max_len - L_r, max_len)`; the leading `left_padding[r] = max_len - L_r`
    /// columns hold a padding token (`0`). Left-padding is the parity-preserving
    /// layout: every real token in a row is shifted right by the same constant
    /// `left_padding[r]`, so the proportional-RoPE phase applied uniformly across
    /// the batch (scalar offset `0` → position == padded index) preserves every
    /// intra-row relative position. The leading padding columns are masked out by
    /// the caller-supplied left-padding attention mask, so they never affect any
    /// real query's output, and each row's last real token lands at the shared
    /// padded index `max_len - 1` (so the seed bonus is sampled from the uniform
    /// last position, exactly as the equal-length path does).
    ///
    /// Returns `Err` on batch-size mismatch or an empty / zero-length row.
    fn left_padded_input(
        per_row: &[Vec<i32>],
        expected_batch: usize,
    ) -> Result<LeftPaddedPrefill, DrafterError> {
        if per_row.len() != expected_batch {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 batched MTP target: expected {expected_batch} rows, got {}",
                    per_row.len()
                ),
            });
        }
        if per_row.is_empty() {
            return Err(DrafterError::DraftFailed {
                reason: "Gemma4 batched MTP target: empty batch".to_string(),
            });
        }
        let mut max_len = 0usize;
        for (r, row) in per_row.iter().enumerate() {
            if row.is_empty() {
                return Err(DrafterError::DraftFailed {
                    reason: format!("Gemma4 batched MTP target: prompt row {r} must be non-empty"),
                });
            }
            max_len = max_len.max(row.len());
        }

        let mut flat: Vec<i32> = vec![0; expected_batch * max_len];
        let mut left_padding: Vec<usize> = Vec::with_capacity(expected_batch);
        let mut valid_len: Vec<usize> = Vec::with_capacity(expected_batch);
        for (r, row) in per_row.iter().enumerate() {
            let lp = max_len - row.len();
            let base = r * max_len + lp;
            flat[base..base + row.len()].copy_from_slice(row);
            left_padding.push(lp);
            valid_len.push(row.len());
        }
        let arr = mlxcel_core::from_slice_i32(&flat, &[expected_batch as i32, max_len as i32]);
        Ok(LeftPaddedPrefill {
            arr,
            max_len,
            left_padding,
            valid_len,
        })
    }

    /// Per-row argmax over a `[B, width, vocab]` logits tensor.
    ///
    /// Returns `out[r][s]` = argmax of `logits[r, s, :]`. Materialises a
    /// nested `Vec<Vec<i32>>` so the batched walk can iterate without
    /// re-entering MLX per cell. Mirrors `argmax_logits_per_row` in the
    /// DFlash batched round loop.
    fn argmax_per_row(logits: &MlxArray, batch_size: i32, width: i32) -> Vec<Vec<i32>> {
        let shape = mlxcel_core::array_shape(logits);
        debug_assert_eq!(shape.len(), 3, "expected [B, width, vocab] logits");
        let argmax = mlxcel_core::argmax_last_axis(logits);
        mlxcel_core::eval(&argmax);
        let flat = materialize_argmax_i32_vec(&argmax, (batch_size * width) as usize);
        let mut out: Vec<Vec<i32>> = Vec::with_capacity(batch_size as usize);
        for r in 0..batch_size {
            let start = (r * width) as usize;
            let end = start + width as usize;
            out.push(flat[start..end].to_vec());
        }
        out
    }

    /// Divergent-round analogue of [`Self::slice_shared_kv_batched`]
    /// (issue #203): compact each captured shared K/V slab the same way
    /// `rollback_speculative_cache_divergent` compacts the live caches, so
    /// the slabs handed to the drafter keep every row's valid K/V as a
    /// contiguous prefix (`normalize_batched_shared_kv_states` assumes the
    /// row's real entries occupy `[left_padding[r], left_padding[r] +
    /// kv_valid_len[r])`).
    ///
    /// Per row: move the accepted window entries from the shared physical
    /// write base `[o_pre, o_pre + accepted[r] + 1)` down to the row's
    /// logical valid end `ve_pre[r]`, zero the vacated region up to
    /// `o_post`, then crop every slab to `o_post`.
    fn compact_shared_kv_batched(
        tensors: Vec<UniquePtr<MlxArray>>,
        ve_pre: &[i32],
        accepted: &[i32],
        o_pre: i32,
        o_post: i32,
    ) -> Result<Vec<UniquePtr<MlxArray>>, DrafterError> {
        tensors
            .into_iter()
            .map(|ptr| {
                let array = ptr.as_ref().expect("shared K/V slab must be non-null");
                let shape = mlxcel_core::array_shape(array);
                if shape.len() != 4 || shape[0] != ve_pre.len() as i32 {
                    return Err(DrafterError::DraftFailed {
                        reason: format!(
                            "Gemma4 batched MTP target: shared K/V slab must be \
                             [B={}, H, kv, D], got shape {:?}",
                            ve_pre.len(),
                            shape
                        ),
                    });
                }
                // Validate every row against the slab axis BEFORE any
                // slice_update (mirrors compact_partial_accept_rows).
                let slab_len = shape[2];
                for (r, (&ve, &a)) in ve_pre.iter().zip(accepted).enumerate() {
                    if ve > o_pre || a < 0 || o_pre + a + 1 > slab_len || o_post > slab_len {
                        return Err(DrafterError::DraftFailed {
                            reason: format!(
                                "Gemma4 batched MTP target: slab compaction row {r} out \
                                 of bounds (ve_pre {ve}, accepted {a}, o_pre {o_pre}, \
                                 o_post {o_post}, slab_len {slab_len})"
                            ),
                        });
                    }
                }
                let dtype = mlxcel_core::array_dtype(array);
                let mut out = mlxcel_core::copy(array);
                for (r, (&ve, &a)) in ve_pre.iter().zip(accepted).enumerate() {
                    let n = a + 1;
                    let bi = r as i32;
                    if ve < o_pre {
                        // Materialize the source slice with an explicit copy
                        // BEFORE the update: a bare slice is a lazy view of
                        // the same buffer, and `slice_update` may donate that
                        // buffer to its output, so an overlapping move
                        // (`ve + n > o_pre`) would read already-overwritten
                        // rows without the copy.
                        let src = mlxcel_core::copy(&mlxcel_core::slice(
                            &out,
                            &[bi, 0, o_pre, 0],
                            &[bi + 1, shape[1], o_pre + n, shape[3]],
                        ));
                        out = mlxcel_core::slice_update(
                            &out,
                            &src,
                            &[bi, 0, ve, 0],
                            &[bi + 1, shape[1], ve + n, shape[3]],
                        );
                    }
                    let z_start = ve + n;
                    if z_start < o_post {
                        let span = o_post - z_start;
                        let zero = mlxcel_core::zeros(&[1, shape[1], span, shape[3]], dtype);
                        out = mlxcel_core::slice_update(
                            &out,
                            &zero,
                            &[bi, 0, z_start, 0],
                            &[bi + 1, shape[1], o_post, shape[3]],
                        );
                    }
                }
                Ok(mlxcel_core::slice(
                    &out,
                    &[0, 0, 0, 0],
                    &[shape[0], shape[1], o_post, shape[3]],
                ))
            })
            .collect()
    }

    /// Slice the captured shared K/V slabs to the post-rollback length.
    ///
    /// Batched analogue of [`Gemma4MtpTargetAdapter::slice_shared_kv`]:
    /// crops every slab along the `kv_len` axis (axis 2 of
    /// `[B, num_kv_heads, kv_len, head_dim]`) by `rejected`. `rejected ==
    /// 0` short-circuits so the full-accept case pays zero overhead.
    fn slice_shared_kv_batched(
        tensors: Vec<UniquePtr<MlxArray>>,
        rejected: usize,
    ) -> Vec<UniquePtr<MlxArray>> {
        if rejected == 0 {
            return tensors;
        }
        tensors
            .into_iter()
            .map(|ptr| {
                let array = ptr.as_ref().expect("shared K/V slab must be non-null");
                let shape = mlxcel_core::array_shape(array);
                debug_assert!(
                    shape.len() == 4,
                    "shared K/V slab must be 4-D, got shape {:?}",
                    shape
                );
                let kv_len = shape[2];
                let new_kv_len = kv_len - rejected as i32;
                debug_assert!(
                    new_kv_len >= 0,
                    "slice_shared_kv_batched: rejected ({rejected}) exceeds kv_len ({kv_len})",
                );
                let starts: Vec<i32> = vec![0, 0, 0, 0];
                let stops: Vec<i32> = vec![shape[0], shape[1], new_kv_len, shape[3]];
                mlxcel_core::slice(array, &starts, &stops)
            })
            .collect()
    }

    /// Run the sink-aware `[B, width]` forward and return the logits plus
    /// the captured hidden (last entry, `[B, width, hidden]`) and the
    /// canonical-order shared K/V vector (`[k_full, v_full, k_swa,
    /// v_swa]`).
    ///
    /// Borrows the adapter's `[B, ...]` cache mutably for the duration of
    /// the forward. The borrow is released before this returns.
    fn batched_sink_forward(
        &self,
        input_arr: &MlxArray,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        Vec<UniquePtr<MlxArray>>,
    ) {
        // Verify rounds (and the equal-length prefill) take the `mask == None`
        // path, where the forward derives both attention-family masks from the
        // cache offsets. For a ragged burst the prompt's per-row leading
        // padding is still resident in the shared cache, so we thread the
        // stashed per-row `left_padding` so the verify forward masks each row's
        // `[0, left_padding[r])` padding keys — without it the verify query
        // attends the padding K/V and breaks greedy parity for the
        // most-left-padded row. For the equal-length path `left_padding` is
        // all-zero, so the forward takes its byte-identical plain-mask branch.
        let left_padding: Vec<i32> = self
            .left_padding
            .borrow()
            .iter()
            .map(|&p| p as i32)
            .collect();
        let lp_ref: Option<&[i32]> = if left_padding.iter().any(|&p| p > 0) {
            Some(&left_padding)
        } else {
            None
        };
        // Prefill (offset 0) has no stale tail, so `per_row_valid_end` is None;
        // the verify forward is the sole producer of `Some` (issue #163).
        let (logits, hidden, shared_kv, _) =
            self.batched_sink_forward_with_mask(input_arr, None, lp_ref, None, false);
        (logits, hidden, shared_kv)
    }

    /// Sink-aware batched forward with an optional explicit attention mask.
    ///
    /// `mask` is `None` for the equal-length path and for every verify round
    /// (the forward derives both the full-attention and sliding-window causal
    /// masks from the cache offsets). In the `mask == None` path, `left_padding`
    /// (per-row leading padding columns) is threaded so the verify forward masks
    /// each ragged row's resident `[0, left_padding[r])` padding keys; it is
    /// `None` / all-zero for the equal-length path (byte-identical plain masks).
    ///
    /// For the ragged **prefill** the caller instead passes a single explicit
    /// **left-padding** causal mask (with `left_padding == None`): in the
    /// eligible regime (`max_prompt_len <= sliding_window`, non-capped key axis)
    /// the windowed left-padding mask is byte-identical to the plain
    /// left-padding mask, so one `[B, 1, max_len, max_len]` mask is correct for
    /// *both* the full-attention and sliding-window layers (the forward copies
    /// the single mask into both slots). This equivalence is unit-tested in
    /// `mlxcel_core::utils` (`windowed_left_padding_mask_matches_plain_left_padding_when_uncapped`).
    ///
    /// `per_row_valid_end` (issue #163) is supplied ONLY by the verify forward:
    /// it carries each row's logical valid key end (`left_padding[r] +
    /// positions[r]`) so the offset-derived masks exclude the row's stale
    /// `[valid_end, offset)` rejected-draft / zeroed tail after divergent
    /// accepts. Both prefill paths pass `None` (offset 0 has no gap).
    ///
    /// `mtp_verify` marks a verify forward, exactly as the B = 1 adapter does
    /// (issue #2190): on the row-wise geometries it routes B = 1 through the
    /// linear verify layout and B > 1 through the per-batch-row verify.
    /// Prefill passes `false`. The returned flag reports a per-row verify
    /// that could not be decode-exact (see `Gemma4SpeculativeSinks`).
    #[allow(clippy::type_complexity)]
    fn batched_sink_forward_with_mask(
        &self,
        input_arr: &MlxArray,
        mask: Option<&MlxArray>,
        left_padding: Option<&[i32]>,
        per_row_valid_end: Option<&[i32]>,
        mtp_verify: bool,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        Vec<UniquePtr<MlxArray>>,
        bool,
    ) {
        let mut sinks = Gemma4SpeculativeSinks::with_hidden_and_shared_kv();
        sinks.mtp_verify = mtp_verify;
        let logits = {
            let mut caches = self.caches.borrow_mut();
            self.wrapper.forward_with_speculative_sinks_explicit_cache(
                input_arr,
                None,
                None,
                mask,
                &mut caches,
                BATCHED_CAPTURE_LAYER_IDS,
                Some(&mut sinks),
                left_padding,
                per_row_valid_end,
            )
        };

        let hidden_sink = sinks
            .hidden_sink
            .expect("with_hidden_and_shared_kv installs the hidden sink");
        let hidden_full = hidden_sink
            .into_iter()
            .next_back()
            .expect("hidden sink must carry at least one entry after a forward pass");

        let shared_kv_map = sinks
            .shared_kv_sink
            .expect("with_hidden_and_shared_kv installs the shared K/V sink");
        let mut shared_kv: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(4);
        if let Some((k_full, v_full)) = shared_kv_map.get("full_attention") {
            shared_kv.push(mlxcel_core::copy(k_full.as_ref().unwrap()));
            shared_kv.push(mlxcel_core::copy(v_full.as_ref().unwrap()));
        }
        if let Some((k_swa, v_swa)) = shared_kv_map.get("sliding_attention") {
            shared_kv.push(mlxcel_core::copy(k_swa.as_ref().unwrap()));
            shared_kv.push(mlxcel_core::copy(v_swa.as_ref().unwrap()));
        }

        (logits, hidden_full, shared_kv, sinks.row_verify_inexact)
    }

    fn enable_rotating_cache_buffer(&self) {
        let mut caches = self.caches.borrow_mut();
        for cache in caches.iter_mut() {
            if let Err(error) = cache.enable_mtp_rotating_buffer(self.rotating_buffer_size) {
                tracing::warn!(
                    error,
                    buffer_size = self.rotating_buffer_size,
                    "Gemma4 batched MTP could not enable rotating-cache rollback buffer"
                );
            }
        }
    }

    /// Slice the `[B, T, *]` hidden tensor down to its last position,
    /// yielding `[B, 1, *]`.
    fn last_position_hidden(hidden_full: &MlxArray) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(hidden_full);
        debug_assert_eq!(shape.len(), 3, "hidden must be 3-D [B, T, hidden]");
        let last = shape[1] - 1;
        mlxcel_core::slice(hidden_full, &[0, last, 0], &[shape[0], last + 1, shape[2]])
    }

    fn last_position_draft_hidden(&self, hidden_full: &MlxArray) -> UniquePtr<MlxArray> {
        let hidden = Self::last_position_hidden(hidden_full);
        self.wrapper
            .speculative_draft_hidden(hidden.as_ref().unwrap())
    }

    /// Slice a `[B, T, H]` hidden tensor at a per-row accepted position,
    /// yielding `[B, 1, H]`.
    ///
    /// Each row's next drafter state must align with that row's last
    /// emitted token (`accepted_per_row[r]` in the verify block). A
    /// simple last-position slice is only correct when every row fully
    /// accepts the whole block.
    fn hidden_at_positions_batched(
        hidden_full: &MlxArray,
        positions: &[usize],
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        let shape = mlxcel_core::array_shape(hidden_full);
        debug_assert_eq!(shape.len(), 3, "hidden must be 3-D [B, T, hidden]");
        let batch = shape[0] as usize;
        let seq_len = shape[1].max(1);
        if positions.len() != batch {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 batched MTP target: hidden position count {} does not match \
                     batch size {batch}",
                    positions.len()
                ),
            });
        }

        let mut rows: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(batch);
        for (r, &position) in positions.iter().enumerate() {
            let pos = (position as i32).min(seq_len - 1);
            rows.push(mlxcel_core::slice(
                hidden_full,
                &[r as i32, pos, 0],
                &[(r as i32) + 1, pos + 1, shape[2]],
            ));
        }

        let mut iter = rows.into_iter();
        let mut out = iter
            .next()
            .expect("batch size is non-zero for hidden_at_positions_batched");
        for row in iter {
            out = mlxcel_core::concatenate(out.as_ref().unwrap(), row.as_ref().unwrap(), 0);
        }
        Ok(out)
    }

    fn draft_hidden_at_positions_batched(
        &self,
        hidden_full: &MlxArray,
        positions: &[usize],
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        let hidden = Self::hidden_at_positions_batched(hidden_full, positions)?;
        Ok(self
            .wrapper
            .speculative_draft_hidden(hidden.as_ref().unwrap()))
    }

    /// Variable-length-prompt (ragged) prefill + seed.
    ///
    /// Left-pads every row to `max_prompt_len`, runs one sink-aware forward
    /// with a per-row left-padding causal mask, and emits per-row seed metadata
    /// so each row's later verify rounds and drafter cross-attention stay
    /// byte-identical to that row's standalone B = 1 run.
    ///
    /// ## Greedy-parity mechanism (left-padding uniform shift)
    ///
    /// Row `r` (length `L_r`) is placed at padded indices `[lp_r, max_len)`
    /// with `lp_r = max_len - L_r`. Proportional RoPE is applied with a single
    /// scalar offset (`0` at prefill), so a token at padded index `i` is rotated
    /// to absolute position `i`. Every real token of row `r` is therefore
    /// shifted right by the same constant `lp_r` versus a standalone run that
    /// would place it at `[0, L_r)`. Because attention depends only on the
    /// *relative* RoPE phase `q_pos - k_pos`, and both query and key of any
    /// in-row pair carry the same `+lp_r` shift, every in-row relative phase —
    /// and thus every attention score and every argmax — is preserved. The
    /// left-padding mask blocks all real queries from attending to the leading
    /// padding keys, so padding contributes nothing. In subsequent verify
    /// rounds the shared physical cache offset is `max_len` for every row, so
    /// each row's appended verify tokens land at absolute positions
    /// `max_len + j`, again a uniform `+lp_r` shift versus the standalone
    /// `L_r + j` — parity is preserved end-to-end.
    ///
    /// Consequently the seed's `kv_offset_per_row` and `bonus_position_per_row`
    /// are **uniform** (`max_len` / `max_len - 1`, the padded frame), while
    /// `left_padding_per_row[r] = lp_r` and `kv_valid_len_per_row[r] = L_r` are
    /// per-row. The drafter's `set_shared_kv_batched` consumes the per-row
    /// left-padding / valid-length to left-roll each row's shared K/V into the
    /// prefix-valid layout (`normalize_batched_shared_kv_states`) and mask the
    /// padded tail.
    ///
    /// ## Eligibility
    ///
    /// Restricted to `max_prompt_len <= sliding_window` (non-capped
    /// RotatingKVCache regime). In that regime the windowed left-padding mask is
    /// byte-identical to the plain left-padding mask, so the single mask passed
    /// to the forward is correct for both full-attention and sliding-window
    /// layers. Outside it, the function returns `Err(DrafterError::DraftFailed)`
    /// so the burst driver declines the window and the scheduler re-enqueues the
    /// rows for per-row B = 1 service.
    ///
    /// The window is one forward, so it is skipped only when every row is
    /// cancelled (`Ok(None)`, issue #4377).
    fn prefill_and_seed_batched_ragged(
        &self,
        prompt_tokens_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        row_cancel: &[Arc<AtomicBool>],
    ) -> Result<Option<(Vec<i32>, MtpBatchedVerifyOutput)>, DrafterError> {
        let LeftPaddedPrefill {
            arr: prompt_arr,
            max_len,
            left_padding,
            valid_len,
        } = Self::left_padded_input(prompt_tokens_per_row, self.batch_size)?;

        // Eligibility: only the non-capped sliding-window regime is supported.
        let sliding_window = self.wrapper.sliding_window_value();
        if sliding_window > 0 && max_len > sliding_window {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 ragged batched MTP prefill declined: max_prompt_len {max_len} \
                     exceeds sliding_window {sliding_window} (capped RotatingKVCache regime is \
                     not supported by the windowed left-padding mask); falling back to per-row \
                     B=1 service"
                ),
            });
        }

        if every_row_cancelled(row_cancel) {
            return Ok(None);
        }
        #[cfg(test)]
        crate::models::prefill_test_support::record_prefill_forward(max_len);

        // Build the per-row left-padding causal mask `[B, 1, max_len, max_len]`.
        // In the eligible non-capped regime this is correct for both the
        // full-attention and sliding-window layers (proven equivalent to the
        // windowed left-padding mask in `mlxcel_core::utils`).
        let left_padding_i32: Vec<i32> = left_padding.iter().map(|&p| p as i32).collect();
        let mask = mlxcel_core::utils::create_causal_mask_with_left_padding(
            max_len as i32,
            0,
            &left_padding_i32,
        );

        let (logits, hidden_full, shared_kv, _) = self.batched_sink_forward_with_mask(
            &prompt_arr,
            Some(mask.as_ref().unwrap()),
            // Prefill passes an explicit left-padding mask above, so the
            // `mask == None` left-padding plumbing is not needed here.
            None,
            // Prefill is at offset 0: no stale tail, so no per-row valid end.
            None,
            false,
        );
        self.enable_rotating_cache_buffer();

        // Every row's last real token sits at the shared padded index
        // `max_len - 1` (left-padding right-aligns the prompts), so the seed
        // bonus is sampled from the uniform last position — the same op
        // sequence as the equal-length path. At temperature 0 each row's bonus
        // is byte-identical to that row's standalone B = 1 seed.
        let first_bonus_per_row =
            mlxcel_core::sampling::sample_seed_rows_alone(&logits, sampler, prompt_tokens_per_row);

        let next_hidden = self.last_position_draft_hidden(&hidden_full);

        // Stash per-row logical valid lengths (= unpadded prompt lengths) and
        // the constant per-row left-padding for the verify-round bookkeeping in
        // `verify_finalize_batched`. The physical/padded anchors are uniform at
        // `max_len`; only `kv_valid_len` and `left_padding` are per-row.
        {
            let mut positions = self.positions.borrow_mut();
            *positions = valid_len.clone();
        }
        {
            let mut lp = self.left_padding.borrow_mut();
            *lp = left_padding.clone();
        }
        let seed = self.build_seed_metadata(next_hidden, shared_kv, &valid_len, &left_padding);
        Ok(Some((first_bonus_per_row, seed)))
    }

    /// Assemble the per-row seed/finalize metadata from each row's logical
    /// `kv_valid_len` and constant `left_padding`, using the uniform shifted-
    /// frame formula that keeps both the equal-length and ragged paths
    /// byte-identical to standalone B = 1 runs:
    ///
    /// - `kv_valid_len[r]` — count of real K/V entries (prompt + accepted).
    /// - `left_padding[r]` — leading padding columns (constant per burst).
    /// - `kv_offset[r] = left_padding[r] + kv_valid_len[r]` — physical/padded
    ///   absolute offset (the drafter's RoPE frame for row `r`).
    /// - `bonus_position[r] = kv_offset[r] - 1` — the row's frozen bonus anchor.
    ///
    /// For the equal-length path `left_padding[r] == 0`, so this reduces to
    /// `kv_offset == kv_valid_len == positions[r]` and `bonus_position ==
    /// positions[r] - 1` — exactly the legacy equal-length metadata.
    fn build_seed_metadata(
        &self,
        next_hidden: UniquePtr<MlxArray>,
        next_shared_kv: Vec<UniquePtr<MlxArray>>,
        kv_valid_len: &[usize],
        left_padding: &[usize],
    ) -> MtpBatchedVerifyOutput {
        let (kv_offset_per_row, bonus_position_per_row) =
            seed_anchors_from_valid_len(kv_valid_len, left_padding);
        MtpBatchedVerifyOutput {
            next_hidden,
            next_shared_kv,
            kv_offset_per_row,
            bonus_position_per_row,
            kv_valid_len_per_row: kv_valid_len.to_vec(),
            left_padding_per_row: left_padding.to_vec(),
        }
    }
}

impl<'a> MtpTarget for Gemma4MtpBatchedTargetAdapter<'a> {
    // The B = 1 surface is required by the trait but never driven on the
    // batched adapter — the batched round-loop driver only calls the
    // `*_batched` methods. We panic rather than silently mis-routing so a
    // wiring bug surfaces loudly in tests.
    fn prefill_and_seed(
        &self,
        _prompt_tokens: &[i32],
        _sampler: &SamplingConfig,
        _token_history: &[i32],
        _logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        _cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        panic!(
            "Gemma4MtpBatchedTargetAdapter must be driven through the B > 1 \
             (`*_batched`) MtpTarget methods, not the B = 1 surface"
        );
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        // Embedding is row-independent; the batched drafter calls this
        // per row. Delegate to the same wrapper accessor the B = 1
        // adapter uses.
        let input_ids = mlxcel_core::from_slice_i32(&[token_id], &[1, 1]);
        <Gemma4Wrapper as mlxcel_core::generate::LanguageModel>::embed_tokens(
            self.wrapper,
            &input_ids,
        )
        .expect("Gemma4Wrapper exposes its embed_tokens table")
    }

    fn verify_forward(
        &self,
        _verify_input: &[i32],
        _sampler: &SamplingConfig,
        _logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        _draw_position: usize,
    ) -> VerifyForwardOutput {
        panic!(
            "Gemma4MtpBatchedTargetAdapter must be driven through \
             verify_forward_batched, not the B = 1 verify_forward"
        );
    }

    fn verify_finalize(
        &self,
        _accepted: usize,
        _block_size: usize,
        _captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        panic!(
            "Gemma4MtpBatchedTargetAdapter must be driven through \
             verify_finalize_batched, not the B = 1 verify_finalize"
        );
    }

    fn num_layers(&self) -> usize {
        self.wrapper.num_layers_value()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.wrapper.eos_token_ids_value()
    }

    // --- Batched surface (the actual implementation) -----------------

    fn prefill_and_seed_batched(
        &self,
        prompt_tokens_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        row_cancel: &[Arc<AtomicBool>],
    ) -> Result<Option<(Vec<i32>, MtpBatchedVerifyOutput)>, DrafterError> {
        // The row-wise geometries (31B and 12B) verify each
        // row exactly as the B = 1 linear adapter does, which needs each row's
        // prompt KV built the way classic serving builds it (issue #2190).
        if self.wrapper.mtp_row_verify_enabled() {
            return self.prefill_and_seed_rows(prompt_tokens_per_row, sampler, row_cancel);
        }

        // Route by prompt-length uniformity. Equal-length rows take the
        // original rectangular [B, L] prefill (mask derived internally from
        // offset 0); variable-length rows take the left-padding path.
        let first_len = prompt_tokens_per_row.first().map(Vec::len).unwrap_or(0);
        let is_ragged = prompt_tokens_per_row
            .iter()
            .any(|row| row.len() != first_len);
        if is_ragged {
            return self.prefill_and_seed_batched_ragged(
                prompt_tokens_per_row,
                sampler,
                row_cancel,
            );
        }

        // Build the rectangular [B, L] prompt batch.
        let (prompt_arr, prompt_len) =
            Self::rectangular_input(prompt_tokens_per_row, self.batch_size)?;

        // One forward for the whole window: skipped only when no row is left
        // to serve (issue #4377).
        if every_row_cancelled(row_cancel) {
            return Ok(None);
        }
        #[cfg(test)]
        crate::models::prefill_test_support::record_prefill_forward(prompt_len as usize);

        // Sink-aware prefill. The adapter's [B, ...] cache now holds
        // `prompt_len` entries per row.
        let (logits, hidden_full, shared_kv) = self.batched_sink_forward(&prompt_arr);
        self.enable_rotating_cache_buffer();

        let first_bonus_per_row =
            mlxcel_core::sampling::sample_seed_rows_alone(&logits, sampler, prompt_tokens_per_row);

        // Build the seed MtpBatchedVerifyOutput. After prefill every row
        // has `prompt_len` cache entries; the bonus token is NOT yet in
        // the cache, so each row's `kv_offset` / `kv_valid_len` is
        // `prompt_len`, while the drafter position is `prompt_len - 1`.
        // With equal-length prompts there is no left-padding.
        let next_hidden = self.last_position_draft_hidden(&hidden_full);
        let prompt_len_usize = prompt_len as usize;
        {
            let mut positions = self.positions.borrow_mut();
            *positions = vec![prompt_len_usize; self.batch_size];
        }
        {
            let mut lp = self.left_padding.borrow_mut();
            *lp = vec![0; self.batch_size];
        }
        let valid_len = self.positions.borrow().clone();
        let left_padding = self.left_padding.borrow().clone();
        let seed = self.build_seed_metadata(next_hidden, shared_kv, &valid_len, &left_padding);
        Ok(Some((first_bonus_per_row, seed)))
    }

    fn verify_forward_batched(
        &self,
        verify_input_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        draw_positions: &[usize],
    ) -> Result<MtpBatchedVerifyForwardOutput, DrafterError> {
        // Build the rectangular [B, block_size] verify batch.
        let (verify_arr, width) = Self::rectangular_input(verify_input_per_row, self.batch_size)?;

        // Per-row valid-length tail exclusion (issue #163). Compute each row's
        // logical valid key end (`left_padding[r] + positions[r]`) BEFORE the
        // forward: `positions` here reflects the state after the previous
        // round's finalize, i.e. the pre-window logical end. After divergent
        // accepts a shorter row's valid end lags the physical cache offset, so
        // threading it lets the verify mask exclude that row's stale
        // `[valid_end, offset)` rejected-draft / zeroed tail (this is the sole
        // producer of `Some(per_row_valid_end)`). The first verify round after
        // prefill is uniform (`valid_end == offset` for every row), a
        // byte-identical no-op. `left_padding` is also threaded so a ragged
        // burst keeps masking each row's resident `[0, left_padding[r])` keys;
        // it is all-zero (→ None) for the equal-length path.
        let (left_padding, valid_ends): (Vec<i32>, Vec<i32>) = {
            let lp = self.left_padding.borrow();
            let pos = self.positions.borrow();
            let lp_i32: Vec<i32> = lp.iter().map(|&p| p as i32).collect();
            let ve: Vec<i32> = lp
                .iter()
                .zip(pos.iter())
                .map(|(&l, &p)| (l + p) as i32)
                .collect();
            (lp_i32, ve)
        };
        let lp_ref: Option<&[i32]> = if left_padding.iter().any(|&p| p > 0) {
            Some(&left_padding)
        } else {
            None
        };

        // Sink-aware verify forward. The [B, ...] cache grows by `width`
        // entries per row; `verify_finalize_batched` trims it back.
        let (logits, hidden_full, shared_kv, row_verify_inexact) =
            self.batched_sink_forward_with_mask(&verify_arr, None, lp_ref, Some(&valid_ends), true);
        if row_verify_inexact {
            // The shared sliding ring compacted against the shared offset and
            // dropped keys a lagging row still needs. Refuse rather than emit
            // tokens classic decode would not (issue #2190).
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 batched MTP verify: a row lagging the shared cache offset lost \
                     sliding keys to compaction (row valid ends {valid_ends:?}); the per-row \
                     verify cannot stay decode-exact"
                ),
            });
        }

        // issue #350: mask the model's output-illegal placeholder ids on the
        // [B, width, vocab] verify logits BEFORE the per-row argmax, so a
        // suppressed id can never win a near-tie verify position (the leak).
        // `apply_token_bias` broadcasts the [1, vocab] mask across the
        // [B, width] grid; the bias is forwarded from the server `enqueue_request`
        // (the batched burst shares one sampler across rows). An empty map (every
        // non-multimodal model) short-circuits to the raw logits, so the baseline
        // stays bit-exact.
        let logits = if sampler.token_bias.is_empty() {
            logits
        } else {
            mlxcel_core::sampling::apply_token_bias(&logits, &sampler.token_bias)
        };

        // Greedy-parity: per-row argmax over the [B, width, vocab]
        // logits. At temperature 0 this matches the drafter-less
        // target's own argmax extension, identically to the B = 1
        // adapter's `argmax_per_position`. A seeded, unfiltered sampler
        // takes each row's keyed draws at its own positions instead (#4154),
        // so a row draws what it draws alone.
        let target_tokens_per_row =
            mlxcel_core::sampling_keyed::keyed_block_tokens(&logits, sampler, draw_positions)
                .unwrap_or_else(|| Self::argmax_per_row(&logits, self.batch_size as i32, width));

        // Stash the captured hidden + shared K/V for finalize. Index 0 =
        // hidden_full ([B, width, hidden]), indices 1.. = shared K/V
        // slabs in [k_full, v_full, k_swa, v_swa] order — same
        // convention as the B = 1 adapter's `VerifyCaptured`.
        let mut tensors: Vec<UniquePtr<MlxArray>> = Vec::with_capacity(5);
        tensors.push(hidden_full);
        tensors.extend(shared_kv);

        Ok(MtpBatchedVerifyForwardOutput {
            target_tokens_per_row,
            captured: VerifyCaptured {
                tensors,
                scalars: Vec::new(),
            },
        })
    }

    fn verify_finalize_batched(
        &self,
        accepted_per_row: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpBatchedVerifyOutput, DrafterError> {
        if accepted_per_row.len() != self.batch_size {
            return Err(DrafterError::DraftFailed {
                reason: format!(
                    "Gemma4 batched MTP target: verify_finalize_batched expected \
                     {} accept counts, got {}",
                    self.batch_size,
                    accepted_per_row.len()
                ),
            });
        }

        // Pop the captured hidden out (index 0); indices 1.. are the
        // pre-slice shared K/V slabs.
        let mut tensors = captured.tensors;
        if tensors.is_empty() {
            return Err(DrafterError::DraftFailed {
                reason: "Gemma4 batched MTP target: VerifyCaptured must carry the \
                         hidden tensor at index 0"
                    .to_string(),
            });
        }
        let hidden_full = tensors.remove(0);
        let next_hidden = self
            .draft_hidden_at_positions_batched(hidden_full.as_ref().unwrap(), accepted_per_row)?;

        // Per-row rollback on the adapter's own [B, ...] cache.
        //
        // Uniform rounds (every row's logical valid end still equals the
        // shared physical write base, which is always true until the first divergent
        // accept) keep the legacy contract:
        // `rollback_speculative_cache_explicit` trims by `block_size -
        // max(accepted) - 1` and per-row zeros the tails for rows below max.
        //
        // Divergent rounds (issue #203) instead COMPACT: each row's accepted
        // window K/V moves down to the row's logical valid end so physical
        // slot == logical position is restored for every row, exactly like
        // the row's standalone B = 1 run. The captured drafter slabs get the
        // same per-row compaction so `normalize_batched_shared_kv_states`'s
        // contiguous-prefix assumption holds.
        let accepted_i32: Vec<i32> = accepted_per_row.iter().map(|&a| a as i32).collect();
        let width = block_size as i32;
        let ve_pre: Option<Vec<i32>> = {
            let lp = self.left_padding.borrow();
            let pos = self.positions.borrow();
            if lp.len() == self.batch_size && pos.len() == self.batch_size {
                Some(
                    lp.iter()
                        .zip(pos.iter())
                        .map(|(&l, &p)| (l + p) as i32)
                        .collect(),
                )
            } else {
                None
            }
        };
        let (post_rollback_kv_offset, next_shared_kv) = {
            let mut caches = self.caches.borrow_mut();
            let o_pre =
                crate::models::gemma4::first_present_cache_offset(caches.as_slice()) - width;
            let divergent = !crate::models::gemma4::mtp_divergent_fix_disabled()
                && ve_pre
                    .as_ref()
                    .map(|ve| ve.iter().any(|&v| v != o_pre))
                    .unwrap_or(false);
            if divergent {
                let ve_pre = ve_pre.as_ref().expect("divergent implies Some(ve_pre)");
                tracing::debug!(
                    o_pre,
                    ?ve_pre,
                    accepted = ?accepted_i32,
                    "gemma4 batched MTP divergent finalize (compacting rollback)"
                );
                let o_post = self
                    .wrapper
                    .rollback_speculative_cache_divergent(&mut caches, ve_pre, &accepted_i32, width)
                    .map_err(|e| DrafterError::DraftFailed {
                        reason: format!("Gemma4 batched MTP divergent rollback failed: {e}"),
                    })?;
                let next_shared_kv =
                    Self::compact_shared_kv_batched(tensors, ve_pre, &accepted_i32, o_pre, o_post)?;
                (o_post.max(0) as usize, next_shared_kv)
            } else {
                self.wrapper
                    .rollback_speculative_cache_explicit(&mut caches, &accepted_i32, width)
                    .map_err(|e| DrafterError::DraftFailed {
                        reason: format!("Gemma4 batched MTP rollback failed: {e}"),
                    })?;
                let offset =
                    first_cache_offset(caches.as_mut_slice(), "full_attention").max(0) as usize;
                // Slice the captured shared K/V to the post-rollback length.
                // The global trim amount is `block_size - max(accepted) - 1`;
                // this matches the cache trim above.
                let max_accepted = accepted_per_row.iter().copied().max().unwrap_or(0);
                let rejected = block_size.saturating_sub(max_accepted).saturating_sub(1);
                (offset, Self::slice_shared_kv_batched(tensors, rejected))
            }
        };

        // Post-rollback per-row logical metadata. The physical cache offset
        // remains the global post-rollback max (used above for slicing the
        // captured K/V slabs), but each row advanced by its own
        // accepted+bonus count. `self.positions` tracks each row's logical
        // valid length (`kv_valid_len`); advance it by `accepted + 1`. The
        // constant per-row `left_padding` (0 for equal-length, `max_prompt_len
        // - prompt_len[r]` for ragged) was stashed at prefill and persists
        // unchanged — the prompt's leading padding is never trimmed.
        {
            let mut positions = self.positions.borrow_mut();
            if positions.len() != self.batch_size {
                *positions = vec![post_rollback_kv_offset; self.batch_size];
            }
            for (row_pos, &accepted) in positions.iter_mut().zip(accepted_per_row) {
                *row_pos += accepted + 1;
            }
        }
        let kv_valid_len = self.positions.borrow().clone();
        let left_padding = self.left_padding.borrow().clone();
        // `build_seed_metadata` derives `kv_offset = left_padding + kv_valid_len`
        // and `bonus_position = kv_offset - 1`, threading the row's shifted RoPE
        // frame so the drafter masks zeroed tails and rotates queries at the
        // row's own bonus anchor. For equal-length rows (`left_padding == 0`)
        // this reduces to the legacy `kv_offset == kv_valid_len` metadata.
        let out =
            self.build_seed_metadata(next_hidden, next_shared_kv, &kv_valid_len, &left_padding);
        Ok(out)
    }
}

/// Batched MTP target adapter for the Gemma 4 VLM wrapper.
///
/// Reuses [`Gemma4MtpBatchedTargetAdapter`] internally by delegating to
/// the VLM wrapper's inner text model. Same rationale as the B = 1
/// [`Gemma4VLMtpTargetAdapter`]: vision features are fully prefilled
/// before the MTP round loop begins, so the round loop only interacts
/// with the text backbone.
pub struct Gemma4VLMtpBatchedTargetAdapter<'a> {
    inner: Gemma4MtpBatchedTargetAdapter<'a>,
}

impl<'a> Gemma4VLMtpBatchedTargetAdapter<'a> {
    /// Construct a batched adapter routing every trait call through the
    /// inner text model's own `[B, ...]` cache.
    pub fn new(vlm: &'a crate::vision::Gemma4VLModel, batch_size: usize) -> Self {
        Self::new_with_block_size(vlm, batch_size, 4)
    }

    /// Construct a batched VLM MTP adapter with the effective requested block
    /// size.
    pub fn new_with_block_size(
        vlm: &'a crate::vision::Gemma4VLModel,
        batch_size: usize,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpBatchedTargetAdapter::new_with_block_size(
                &vlm.text_model,
                batch_size,
                block_size,
            ),
        }
    }

    /// See [`Gemma4MtpBatchedTargetAdapter::with_prefill_chunk_size`].
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.inner = self.inner.with_prefill_chunk_size(chunk_size);
        self
    }

    /// See [`Gemma4MtpBatchedTargetAdapter::with_prefill_boundaries`].
    #[must_use]
    pub fn with_prefill_boundaries(
        mut self,
        boundaries: Vec<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.inner = self.inner.with_prefill_boundaries(boundaries);
        self
    }

    /// Batch size accessor (test / diagnostic).
    pub fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }
}

impl<'a> MtpTarget for Gemma4VLMtpBatchedTargetAdapter<'a> {
    // The B = 1 surface forwards to the inner batched adapter, whose B = 1
    // stubs panic — the batched VLM adapter is only ever driven through
    // the `*_batched` methods. `token_history` and
    // `logprobs_config` are forwarded verbatim so the
    // signature matches the trait even though the inner panics.
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        self.inner.prefill_and_seed(
            prompt_tokens,
            sampler,
            token_history,
            logprobs_config,
            cancel,
        )
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        self.inner.embed_token(token_id)
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.inner
            .verify_forward(verify_input, sampler, logprobs_config, draw_position)
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.inner.verify_finalize(accepted, block_size, captured)
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.inner.eos_token_ids()
    }

    fn prefill_and_seed_batched(
        &self,
        prompt_tokens_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        row_cancel: &[Arc<AtomicBool>],
    ) -> Result<Option<(Vec<i32>, MtpBatchedVerifyOutput)>, DrafterError> {
        self.inner
            .prefill_and_seed_batched(prompt_tokens_per_row, sampler, row_cancel)
    }

    fn verify_forward_batched(
        &self,
        verify_input_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        draw_positions: &[usize],
    ) -> Result<MtpBatchedVerifyForwardOutput, DrafterError> {
        self.inner
            .verify_forward_batched(verify_input_per_row, sampler, draw_positions)
    }

    fn verify_finalize_batched(
        &self,
        accepted_per_row: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpBatchedVerifyOutput, DrafterError> {
        self.inner
            .verify_finalize_batched(accepted_per_row, block_size, captured)
    }
}

/// Batched MTP target adapter for the Gemma 4 Unified wrapper.
///
/// Reuses [`Gemma4MtpBatchedTargetAdapter`] internally by delegating to the
/// Unified wrapper's inner text model. Same rationale as the B = 1
/// [`Gemma4UnifiedMtpTargetAdapter`]: any multimodal features are fully
/// prefilled before the MTP round loop begins, so the round loop only
/// interacts with the text backbone.
pub struct Gemma4UnifiedMtpBatchedTargetAdapter<'a> {
    inner: Gemma4MtpBatchedTargetAdapter<'a>,
}

impl<'a> Gemma4UnifiedMtpBatchedTargetAdapter<'a> {
    /// Construct a batched adapter routing every trait call through the inner
    /// text model's own `[B, ...]` cache.
    pub fn new(unified: &'a crate::vision::Gemma4UnifiedModel, batch_size: usize) -> Self {
        Self::new_with_block_size(unified, batch_size, 4)
    }

    /// Construct a batched Unified MTP adapter with the effective requested
    /// block size.
    pub fn new_with_block_size(
        unified: &'a crate::vision::Gemma4UnifiedModel,
        batch_size: usize,
        block_size: usize,
    ) -> Self {
        Self {
            inner: Gemma4MtpBatchedTargetAdapter::new_with_block_size(
                &unified.text_model,
                batch_size,
                block_size,
            ),
        }
    }

    /// See [`Gemma4MtpBatchedTargetAdapter::with_prefill_chunk_size`].
    #[must_use]
    pub fn with_prefill_chunk_size(
        mut self,
        chunk_size: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
    ) -> Self {
        self.inner = self.inner.with_prefill_chunk_size(chunk_size);
        self
    }

    /// See [`Gemma4MtpBatchedTargetAdapter::with_prefill_boundaries`].
    #[must_use]
    pub fn with_prefill_boundaries(
        mut self,
        boundaries: Vec<mlxcel_core::prefill_plan::PrefillSplits>,
    ) -> Self {
        self.inner = self.inner.with_prefill_boundaries(boundaries);
        self
    }

    /// Batch size accessor (test / diagnostic).
    pub fn batch_size(&self) -> usize {
        self.inner.batch_size()
    }
}

impl<'a> MtpTarget for Gemma4UnifiedMtpBatchedTargetAdapter<'a> {
    // The B = 1 surface forwards to the inner batched adapter, whose B = 1
    // stubs panic — the batched Unified adapter is only ever driven through
    // the `*_batched` methods.
    fn prefill_and_seed(
        &self,
        prompt_tokens: &[i32],
        sampler: &SamplingConfig,
        token_history: &[i32],
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        cancel: &AtomicBool,
    ) -> Option<(
        i32,
        MtpVerifyOutput,
        Option<mlxcel_core::sampling::TokenLogprobData>,
    )> {
        self.inner.prefill_and_seed(
            prompt_tokens,
            sampler,
            token_history,
            logprobs_config,
            cancel,
        )
    }

    fn embed_token(&self, token_id: i32) -> UniquePtr<MlxArray> {
        self.inner.embed_token(token_id)
    }

    fn verify_forward(
        &self,
        verify_input: &[i32],
        sampler: &SamplingConfig,
        logprobs_config: &mlxcel_core::sampling::LogprobsConfig,
        draw_position: usize,
    ) -> VerifyForwardOutput {
        self.inner
            .verify_forward(verify_input, sampler, logprobs_config, draw_position)
    }

    fn verify_finalize(
        &self,
        accepted: usize,
        block_size: usize,
        captured: VerifyCaptured,
    ) -> MtpVerifyOutput {
        self.inner.verify_finalize(accepted, block_size, captured)
    }

    fn num_layers(&self) -> usize {
        self.inner.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.inner.eos_token_ids()
    }

    fn prefill_and_seed_batched(
        &self,
        prompt_tokens_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        row_cancel: &[Arc<AtomicBool>],
    ) -> Result<Option<(Vec<i32>, MtpBatchedVerifyOutput)>, DrafterError> {
        self.inner
            .prefill_and_seed_batched(prompt_tokens_per_row, sampler, row_cancel)
    }

    fn verify_forward_batched(
        &self,
        verify_input_per_row: &[Vec<i32>],
        sampler: &SamplingConfig,
        draw_positions: &[usize],
    ) -> Result<MtpBatchedVerifyForwardOutput, DrafterError> {
        self.inner
            .verify_forward_batched(verify_input_per_row, sampler, draw_positions)
    }

    fn verify_finalize_batched(
        &self,
        accepted_per_row: &[usize],
        block_size: usize,
        captured: VerifyCaptured,
    ) -> Result<MtpBatchedVerifyOutput, DrafterError> {
        self.inner
            .verify_finalize_batched(accepted_per_row, block_size, captured)
    }
}

#[cfg(test)]
#[path = "gemma4_mtp_target_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "gemma4_mtp_target_cancel_tests.rs"]
mod cancel_tests;
