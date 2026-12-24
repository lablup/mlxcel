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

//! DFlash target side of `qwen4_exp` (issue #3771): the burst's caches, its
//! prefill and verify forwards with per-layer captures, and the rollback.
//!
//! ## What the drafter reads
//!
//! A DFlash2 drafter trained on this family (`RadixArk/Qwen4-35B-A3B-Dflash2`)
//! reads, at every `target_layer_ids` entry, the **mixed** hidden of that
//! layer: the `[B, L, hc_count * hidden]` streams after the layer, collapsed
//! by the model's final `hyper_connection_mixer` to `[B, L, hidden]`. That is
//! what upstream `Qwen4ExpModel.__call__` appends for `capture_layer_ids`
//! (https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/qwen4_exp/language.py),
//! and what the drafter's `fc.weight` (`[hidden, taps * hidden]`) is shaped
//! for. It is not the pre-mixer streams the native MTP head consumes.
//!
//! ## Lessons carried from upstream
//!
//! Neywa-Labs/mlx-vlm#2581 and Neywa-Labs/mlx-vlm#2630 list the ways this
//! path went wrong there; each is closed by construction here:
//!
//! - the capture is one function ([`LayerTaps::record`]) on one layer loop
//!   ([`Qwen4ExpModel::forward_hidden_streams_tapped`]) that prefill chunks,
//!   single rows and verify blocks all run, so no fast path returns another
//!   tensor;
//! - greedy acceptance reads the logits of the model's real output (final
//!   mixer, head), never a captured layer;
//! - the verify block's rollback capture travels in its own output and is
//!   rolled back once; the model's per-sequence rollback log is not touched.
//!
//! The burst owns fresh caches ([`Qwen4ExpDFlashCache`]), as every server
//! DFlash target does, and is B = 1.

use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::drafter::dflash::SpeculativeTarget;
use mlxcel_core::prefill_plan::{PrefillCaps, PrefillPlan, PrefillSplits};
use mlxcel_core::{MlxArray, UniquePtr};

use super::rollback::SpeculativeCapture;
use super::{Qwen4ExpCache, Qwen4ExpLayerCache, Qwen4ExpModel};

/// One layer's state in a DFlash burst.
pub struct Qwen4ExpDFlashCache {
    cache: Qwen4ExpCache,
    /// Newest prompt rows a prefill captures at the tap layers (the
    /// drafter's context window), `None` for every row.
    capture_tail: Option<usize>,
}

impl Qwen4ExpLayerCache for Qwen4ExpDFlashCache {
    fn attention_offset(&self) -> Option<i32> {
        self.cache.attention_offset()
    }

    fn with_qwen4_cache<R>(&mut self, f: impl FnOnce(&mut Qwen4ExpCache) -> R) -> R {
        f(&mut self.cache)
    }
}

/// Output of one burst forward (prefill or verify block).
pub struct Qwen4ExpDFlashOutput {
    /// `[1, L, vocab]` logits of a verify block, `[1, 1, vocab]` (the last
    /// row) of a prefill.
    pub logits: UniquePtr<MlxArray>,
    /// The mixed hidden after every tap layer, `[1, L, hidden]` each, in tap
    /// order. A prefill limited by
    /// [`Qwen4ExpModel::limit_dflash_prefill_capture`] keeps only the newest
    /// rows of a longer prompt.
    pub hidden_states: Vec<UniquePtr<MlxArray>>,
    /// What a rollback of a verify block needs; `None` for a prefill, which
    /// is never rolled back.
    capture: Option<SpeculativeCapture>,
}

/// The per-layer captures one forward collects.
pub(crate) struct LayerTaps<'a> {
    ids: &'a [usize],
    /// Collapse in the verify block's decode-equivalent form.
    decode_equivalent: bool,
    /// Keep only the newest this many rows of each capture.
    tail: Option<i32>,
    captured: Vec<UniquePtr<MlxArray>>,
}

impl<'a> LayerTaps<'a> {
    pub(crate) fn new(ids: &'a [usize], decode_equivalent: bool, tail: Option<i32>) -> Self {
        Self {
            ids,
            decode_equivalent,
            tail,
            captured: Vec::with_capacity(ids.len()),
        }
    }

    /// Capture `streams` (the `[B, L, hc_count * hidden]` output of layer
    /// `layer_idx`) collapsed by the final mixer, when the layer is a tap.
    ///
    /// Used by: [`Qwen4ExpModel::forward_hidden_streams_tapped`].
    pub(crate) fn record(&mut self, model: &Qwen4ExpModel, layer_idx: usize, streams: &MlxArray) {
        if !self.ids.contains(&layer_idx) {
            return;
        }
        let mixed = model.collapse_streams(streams, self.decode_equivalent);
        let shape = mlxcel_core::array_shape(&mixed);
        let mixed = match self.tail {
            Some(rows) if rows < shape[1] => mlxcel_core::slice(
                &mixed,
                &[0, shape[1] - rows, 0],
                &[shape[0], shape[1], shape[2]],
            ),
            _ => mixed,
        };
        self.captured.push(mixed);
    }

    /// Whether the layer loop submits each layer's output for evaluation as
    /// it is built, as a one-row decode step does: a verify block off Metal
    /// (issue #4400). Its rows run one at a time there to keep decode's bytes,
    /// so the lazy graph of a 3-row block takes about 8 ms of host time to
    /// build on GB10; submitted whole, the GPU idles for that long every
    /// round (a width-3 round measured 59 ms, and 51 to 56 ms layer by
    /// layer). Evaluation order does not change a kernel or its inputs, and
    /// `dflash_verify_logits_match_the_probed_verify_forward` holds the
    /// logits to the forward the exactness probe measures. Metal keeps the
    /// single submission it was measured with.
    ///
    /// Used by: [`Qwen4ExpModel::forward_hidden_streams_tapped`].
    pub(crate) fn submits_each_layer(&self) -> bool {
        self.decode_equivalent && !mlxcel_core::metal_is_available()
    }

    pub(crate) fn into_captured(self) -> Vec<UniquePtr<MlxArray>> {
        self.captured
    }
}

impl Qwen4ExpModel {
    /// Fresh burst caches.
    ///
    /// Used by: the server DFlash burst (`DFlashTargetModel::make_dflash_caches`).
    pub fn make_dflash_caches(&self) -> Vec<Qwen4ExpDFlashCache> {
        self.make_internal_caches()
            .into_iter()
            .map(|cache| Qwen4ExpDFlashCache {
                cache,
                capture_tail: None,
            })
            .collect()
    }

    /// Capture only the newest `rows` prompt rows at the tap layers on the
    /// next prefill: the drafter keeps a `sliding_window` context and skips
    /// older rows before `fc`, so capturing them would only hold memory.
    pub fn limit_dflash_prefill_capture(&self, caches: &mut [Qwen4ExpDFlashCache], rows: usize) {
        for cache in caches {
            cache.capture_tail = Some(rows.max(1));
        }
    }

    /// The burst's prompt prefill: the scheduler's classic partition of this
    /// prompt (`chunk` and the prompt-cache `boundary` splits), each piece
    /// through the plain forward and evaluated before the next, as classic
    /// prefill runs it, so the first token and the state decode continues
    /// from are classic decode's. The taps are concatenated over the pieces.
    ///
    /// `cancel` is read before each piece, the first included: once it is set
    /// no further piece runs, and the result is `None`, with `caches` holding
    /// only part of the prompt.
    ///
    /// Used by: the server DFlash burst (`DFlashTargetModel::prefill_burst`).
    pub fn dflash_prefill(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen4ExpDFlashCache],
        taps: &[usize],
        chunk: impl Into<mlxcel_core::prefill_plan::PrefillChunk>,
        boundary: PrefillSplits,
        cancel: &AtomicBool,
    ) -> Option<Qwen4ExpDFlashOutput> {
        let shape = mlxcel_core::array_shape(input_ids);
        assert_eq!(shape[0], 1, "Qwen4-Exp DFlash prefill is B = 1");
        let length = shape[1].max(0) as usize;
        let caps = PrefillCaps::for_model(self, false);
        let ranges = PrefillPlan::with_prefix(length, 0, boundary, chunk, caps).ranges();
        let window = caches.first().and_then(|c| c.capture_tail);
        let first_captured = window.map_or(0, |rows| length.saturating_sub(rows));
        let mut parts: Vec<Vec<UniquePtr<MlxArray>>> = taps.iter().map(|_| Vec::new()).collect();
        let mut logits = None;
        for (index, range) in ranges.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            #[cfg(test)]
            crate::models::prefill_test_support::record_prefill_forward(range.len());
            let ids =
                mlxcel_core::slice(input_ids, &[0, range.start as i32], &[1, range.end as i32]);
            // Rows of this piece inside the capture window.
            let keep = range.end.saturating_sub(first_captured.max(range.start));
            let piece_taps: &[usize] = if keep == 0 { &[] } else { taps };
            let mut layer_taps = LayerTaps::new(piece_taps, false, Some(keep as i32));
            let streams = self.forward_hidden_streams_tapped(
                &ids,
                None,
                caches,
                None,
                None,
                Some(&mut layer_taps),
            );
            let captured = layer_taps.into_captured();
            if index + 1 == ranges.len() {
                let hidden = self.collapse_streams(&streams, false);
                let s = mlxcel_core::array_shape(&hidden);
                let last = s[1] - 1;
                let last_hidden =
                    mlxcel_core::slice(&hidden, &[0, last, 0], &[s[0], last + 1, s[2]]);
                logits = Some(self.logits(&last_hidden));
            } else {
                mlxcel_core::eval(&streams);
                captured.iter().for_each(|c| mlxcel_core::eval(c));
                mlxcel_core::clear_memory_cache();
            }
            for (slot, hidden) in parts.iter_mut().zip(captured) {
                slot.push(hidden);
            }
        }
        let hidden_states = parts
            .iter()
            .filter(|pieces| !pieces.is_empty())
            .map(|pieces| {
                let refs: Vec<&MlxArray> = pieces.iter().map(|p| &**p).collect();
                mlxcel_core::concatenate_many(&refs, 1)
            })
            .collect();
        Some(Qwen4ExpDFlashOutput {
            logits: logits.expect("a prefill has at least one piece"),
            hidden_states,
            capture: None,
        })
    }

    /// One verify block: every row in its decode-equivalent form (the
    /// contract `mtp_exactness_allows` measures), the logits of the model's
    /// output, the taps, and the rollback capture.
    ///
    /// Used by: the server DFlash burst (`SpeculativeTarget::verify_forward*`).
    pub fn dflash_verify(
        &self,
        input_ids: &MlxArray,
        caches: &mut [Qwen4ExpDFlashCache],
        taps: &[usize],
    ) -> Qwen4ExpDFlashOutput {
        let appended = mlxcel_core::array_shape(input_ids)[1];
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut layer_taps = LayerTaps::new(taps, true, None);
        let streams = self.forward_hidden_streams_tapped(
            input_ids,
            None,
            caches,
            None,
            Some(&mut layers),
            Some(&mut layer_taps),
        );
        let collapsed = self.collapse_streams(&streams, true);
        Qwen4ExpDFlashOutput {
            logits: self.logits_decode_equivalent(&collapsed),
            hidden_states: layer_taps.into_captured(),
            capture: Some(SpeculativeCapture { appended, layers }),
        }
    }

    /// Keep the bonus and the `accepted` drafts of the verify block `out`
    /// describes. A full accept keeps everything.
    ///
    /// # Panics
    /// When `out` is a prefill or the capture does not match the caches: the
    /// round loop has then lost track of the sequence state, and continuing
    /// would emit text classic decode does not.
    pub fn dflash_rollback(
        &self,
        caches: &mut [Qwen4ExpDFlashCache],
        out: &Qwen4ExpDFlashOutput,
        accepted: i32,
    ) {
        let capture = out
            .capture
            .as_ref()
            .expect("Qwen4-Exp DFlash rollback of a forward that was not a verify block");
        let keep = (accepted + 1).min(capture.appended);
        if let Err(err) = self.rollback_speculative(caches, capture, keep) {
            panic!("Qwen4-Exp DFlash rollback failed: {err}");
        }
    }
}

/// Both `qwen4_moe` checkpoints (with and without a vision tower) load as the
/// VLM wrapper; a text-only request runs the burst on its text backbone.
impl SpeculativeTarget for crate::vision::Qwen4ExpVLModel {
    type Cache = Qwen4ExpDFlashCache;
    type VerifyOut = Qwen4ExpDFlashOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        // The drafter owns the list (`target_layer_ids`).
        &[]
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        self.text_model.dflash_verify(verify_input, caches, &[])
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.text_model
            .dflash_verify(verify_input, caches, capture_layer_ids)
    }

    /// The prompt in one plain pass; the server burst runs
    /// [`Qwen4ExpModel::dflash_prefill`] with the classic partition instead.
    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.text_model
            .dflash_prefill(
                verify_input,
                caches,
                capture_layer_ids,
                0,
                PrefillSplits::NONE,
                &AtomicBool::new(false),
            )
            .expect("never cancelled")
    }

    /// The acceptance-aware width policy may choose, each round, between the
    /// widths the gate probed and a one-row classic step (issue #4260).
    /// Only off Metal does the server hand the loop that list
    /// (`DFlashTargetModel::b1_exact_widths`: the requested width and, since
    /// issue #4400, width 2 when its own probe passes), so on Metal the
    /// policy stays off and every round keeps the requested width, as
    /// before. On GB10 a width-3 verify round costs more than the drafts it
    /// lands on prose, and without the policy the burst runs below classic
    /// decode (issue #4291). A one-row step is the decode chain the probe
    /// compares against, so it needs no measurement of its own.
    fn adapts_over_probed_widths(&self) -> bool {
        true
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        verify_out: &Self::VerifyOut,
        accepted: i32,
        _block_size: i32,
    ) {
        self.text_model
            .dflash_rollback(caches, verify_out, accepted);
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        assert!(
            !verify_out.hidden_states.is_empty(),
            "Qwen4-Exp DFlash verify output must carry the captured tap layers"
        );
        let refs: Vec<&MlxArray> = verify_out.hidden_states.iter().map(|h| &**h).collect();
        mlxcel_core::concatenate_many(&refs, -1)
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        &verify_out.logits
    }
}

#[cfg(test)]
#[path = "qwen4_exp_dflash_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "qwen4_exp_dflash_checkpoint_tests.rs"]
mod checkpoint_tests;
