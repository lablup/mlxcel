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

//! Muse Glimmer as a DFlash speculative-decoding target (issue #1343).
//!
//! The Muse Glimmer assistant drafter is fed five of the target's residual
//! streams and its proposals are verified by one causal target forward over
//! the block, so the target needs:
//!
//! - a verify forward returning full-block softcapped logits plus the
//!   post-layer hidden states at the drafter's `target_layer_ids`, captured
//!   before the final norm ([`MuseGlimmerTextModel::forward_speculative`]);
//! - a rollback to the committed prefix after a partial accept. Every Muse
//!   cache is a KV cache, so the rollback is a pure trim: `KVCache::trim`
//!   on the full layers, `RotatingKVCache::trim` on the sliding ones
//!   ([`MuseGlimmerTextModel::rollback_speculative_cache`]);
//! - the sliding caches armed with a speculative buffer before the first
//!   round (`muse_glimmer_prefill.rs` arms them right after the prompt), so a
//!   verify block that crosses the ring boundary can be appended and rewound
//!   without overwriting still-visible window entries
//!   ([`MuseGlimmerTextModel::enable_speculative_buffers`]);
//! - the block-versus-chain exactness probe that decides whether a `bs`-row
//!   verify block reproduces `bs` single-token decode steps on this host
//!   ([`MuseGlimmerTextModel::dflash_exactness_allows`]), run at every width
//!   the adaptive round loop can settle on
//!   ([`MuseGlimmerTextModel::dflash_exactness_allows_every_width`]).
//!
//! The prompt itself goes through `muse_glimmer_prefill.rs`: the pieces of
//! classic decode's prefill plan, one [`MuseGlimmerTextModel::forward_speculative`]
//! each (issue #4308). A forward that is not a verify block computes logits
//! for its last row only.
//!
//! A child of `muse_glimmer.rs` so it can reach the private model fields;
//! the server reaches it through
//! `mlxcel_core::drafter::dflash::SpeculativeTarget`.

use mlxcel_core::concatenate_many;
use mlxcel_core::drafter::dflash::SpeculativeTarget;
use mlxcel_core::drafter::dflash::muse::MUSE_ASSISTANT_INITIAL_BLOCK_SIZE;
use mlxcel_core::{MlxArray, UniquePtr};

use super::{MuseCache, MuseGlimmerDecoderLayer, MuseGlimmerTextModel, MuseGlimmerTextWrapper};
use crate::models::muse_glimmer_layers::KIND as DIAG_KIND;
use crate::models::speculative_exactness::{
    BlockChainExactness, ProbeKey, compare_block_against_chain, mtp_exactness_gate,
};
use crate::models::speculative_exactness_diag as diag;
use crate::models::speculative_exactness_draws as draws;

/// Independent synthetic inputs the exactness probe compares before it
/// reports equality; see `models::qwen3_5::PROBE_DRAWS` for why one is not
/// enough.
const PROBE_DRAWS: usize = 3;

/// Prompt length of each probe draw.
const PROBE_PROMPT_LEN: usize = 8;

/// Verify-pass output for the speculative path.
///
/// `hidden_states` is ordered to match the `capture_layer_ids` argument so
/// the drafter can concatenate it along the feature axis. There is no
/// rollback snapshot: every Muse layer holds a KV cache and the rollback is
/// a trim.
///
/// Used by: the DFlash round loop, the server DFlash burst.
pub struct VerifyOutput {
    /// `[B, bs, vocab]` softcapped logits for every verify row; `[B, 1,
    /// vocab]`, the last row, for a prefill or a one-row step.
    pub logits: UniquePtr<MlxArray>,
    /// One `[B, bs, hidden]` post-layer residual stream per requested layer.
    pub hidden_states: Vec<UniquePtr<MlxArray>>,
}

/// The verify widths a run with `block_size` as its ceiling can settle on,
/// narrowest first, and therefore the widths the exactness gate has to
/// clear before the burst engages.
///
/// Two of them since issue #1343: the drafter's declared depth
/// ([`MUSE_ASSISTANT_INITIAL_BLOCK_SIZE`]), which the round loop warms up
/// at, and the requested ceiling the throughput comparator widens to. One
/// when the ceiling is at or below the depth, which is what
/// `--draft-block-size 4` (or narrower) asks for. Rounds the emission
/// budget forces narrower still are not listed: that clamp predates the
/// adaptive width and applies to every DFlash family.
///
/// Used by: [`MuseGlimmerTextModel::dflash_exactness_allows_every_width`].
pub(crate) fn probed_verify_widths(block_size: usize) -> Vec<usize> {
    let depth = MUSE_ASSISTANT_INITIAL_BLOCK_SIZE.min(block_size);
    if depth > 1 && depth != block_size {
        vec![depth, block_size]
    } else {
        vec![block_size]
    }
}

/// The verify width a CUDA burst with a DFlash2 drafter probes below the
/// requested one (issue #4419). A verify block there attends one row at a
/// time and reads each quantized weight once per 7 rows, so its cost grows
/// with the width: on GB10 with the 4-bit target the drafter's default 8
/// rows decoded a code prompt at 13.3 tok/s and 4 rows at 16.7, against 12.3
/// classic. With both widths probed the round loop's width policy picks per
/// round.
const DFLASH2_CUDA_NARROW_VERIFY_WIDTH: usize = 4;

/// The verify widths the B = 1 gate measures for a DFlash2 drafter at
/// `block_size`: the requested width, which these drafters verify at on
/// every backend, and on CUDA [`DFLASH2_CUDA_NARROW_VERIFY_WIDTH`] below it.
/// The requested width gates the burst; the narrower one is kept only when
/// its own probe passes.
///
/// Used by: the Muse Glimmer `DFlashTargetModel::b1_probed_widths` and the
/// startup warm in `speculative_burst::dflash_target_exactness_allows`.
pub(crate) fn dflash2_verify_widths(block_size: usize) -> Vec<usize> {
    if mlxcel_core::row_invariant::on_cuda() && block_size > DFLASH2_CUDA_NARROW_VERIFY_WIDTH {
        vec![DFLASH2_CUDA_NARROW_VERIFY_WIDTH, block_size]
    } else {
        vec![block_size]
    }
}

/// Speculative buffer the sliding caches are armed with for a `block_size`
/// verify: `clamp(block_size * 8, 32, 128)` rows, the Gemma 4 MTP rule,
/// floored at `block_size` itself.
///
/// The floor is the difference from `gemma4_mtp_target::mtp_rotating_buffer_size`,
/// and it is what makes the rule safe for an operator-chosen width.
/// `--draft-block-size` is not bounded above anywhere on the way in
/// (`resolve_draft_block_size` returns the override verbatim), and the
/// buffer is the slack past `max_size` that lets a verify block be
/// appended across the ring boundary and then rewound. A block wider than
/// the buffer overwrites window rows that are still visible, and
/// `RotatingKVCache::trim` rewinds the offsets without restoring them: the
/// sequence then continues from a window with holes in it, silently, with
/// no error anywhere. The Gemma rule's 128-row cap makes that reachable at
/// `--draft-block-size 129` and above; the floor keeps
/// `buffer >= block_size` at every width.
///
/// Used by: `DFlashTargetModel::enable_speculative_buffers` on the Muse
/// targets, the Muse exactness probe.
pub fn speculative_buffer_size(block_size: usize) -> i32 {
    (block_size * 8)
        .clamp(32, 128)
        .max(block_size)
        .min(i32::MAX as usize) as i32
}

impl MuseGlimmerTextModel {
    /// The mixed sliding / full cache vector a speculative burst runs on.
    /// Independent of the scheduler's per-sequence slots.
    ///
    /// Used by: the server DFlash burst (`DFlashTargetModel::make_dflash_caches`).
    pub fn make_speculative_caches(&self) -> Vec<MuseCache> {
        self.make_muse_caches()
    }

    /// Arm every sliding cache with a `buffer_size`-row speculative buffer
    /// so a verify block appended past the ring boundary can be rewound.
    /// Runs on fresh caches or on prefilled ones; the full-layer caches need
    /// nothing.
    ///
    /// Used by: `DFlashTargetModel::enable_speculative_buffers`,
    /// [`Self::probe_block_chain_exactness`].
    pub fn enable_speculative_buffers(&self, caches: &mut [MuseCache], buffer_size: i32) {
        for (idx, cache) in caches.iter_mut().enumerate() {
            if let Err(error) = cache.enable_speculative_buffer(buffer_size) {
                tracing::warn!(
                    error,
                    layer_idx = idx,
                    "Muse Glimmer sliding cache could not arm its speculative buffer"
                );
            }
        }
    }

    /// One forward over `input_ids` (`[1, L]`) that also captures the
    /// post-layer residual streams at `capture_layer_ids`, before the final
    /// norm and the head.
    ///
    /// The arithmetic is the generation forward's: `mask = None` so every
    /// layer builds its own causal plus sliding mask, the same embedding
    /// norm, the same softcapped head. That is the exactness premise, and
    /// the probe below measures whether the kernels honour it at this block
    /// width.
    ///
    /// `verify` marks a verify block (the burst's verify and the probe's
    /// block arm): its attention runs row by row so each row reproduces its
    /// single-token decode step's kernel and key order (issue #4172).
    /// Prefill and the probe's chain arm pass `false`, so they stay the
    /// generation forward exactly, except that an armed target
    /// ([`Self::arm_row_invariant_products`]) runs every one-row step here on
    /// the row-invariant kernel its verify blocks run (issue #4185). Only a
    /// verify block's logits are read row by row, so with `false` the norm and
    /// the head see the last row alone, as in the generation forward (#3070).
    ///
    /// Used by: `SpeculativeTarget::verify_forward_with_capture_layers`,
    /// `SpeculativeTarget::prefill_forward_with_capture_layers`,
    /// [`Self::probe_block_chain_exactness`].
    pub fn forward_speculative(
        &self,
        input_ids: &MlxArray,
        caches: &mut [MuseCache],
        capture_layer_ids: &[usize],
        verify: bool,
    ) -> VerifyOutput {
        self.forward_speculative_on(
            input_ids,
            caches,
            capture_layer_ids,
            verify,
            self.row_invariant_products.get(),
        )
    }

    /// One classic decode step inside a burst (issue #4260), `[1, 1]` input.
    ///
    /// `reproducible` keeps it on the kernel the verify rows run, so a stream
    /// the width policy moves between drafted rounds and classic steps prints
    /// one text whatever the timings were (33.2 ms on an M3 Ultra).
    /// Otherwise it is the step classic decode runs without a drafter: MLX's
    /// one-row `qmv` and fused attention (28.0 ms), unless
    /// `MLXCEL_GLIMMER_ROW_INVARIANT=always` put classic decode on the
    /// row-invariant kernel too.
    ///
    /// Used by: `SpeculativeTarget::classic_step_forward`.
    pub fn forward_classic_step(
        &self,
        input_ids: &MlxArray,
        caches: &mut [MuseCache],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> VerifyOutput {
        let row_invariant = self.row_invariant_products.get()
            && (reproducible || RowInvariantMode::from_env() == RowInvariantMode::Always);
        self.forward_speculative_on(
            input_ids,
            caches,
            capture_layer_ids,
            reproducible,
            row_invariant,
        )
    }

    fn forward_speculative_on(
        &self,
        input_ids: &MlxArray,
        caches: &mut [MuseCache],
        capture_layer_ids: &[usize],
        verify: bool,
        row_invariant: bool,
    ) -> VerifyOutput {
        let out = self.forward_layers(
            input_ids,
            capture_layer_ids,
            verify,
            row_invariant,
            |idx, layer, h| layer.forward_with_verify(h, &mut caches[idx], None, verify),
        );
        // A multi-row prefill reaches classic decode's ring as one block, so
        // the row-wise verify that follows must take its key order from there.
        if !verify && mlxcel_core::array_shape(input_ids)[1] > 1 {
            for cache in caches.iter_mut() {
                cache.reanchor_speculative_ring_after_prefill();
            }
        }
        out
    }

    /// One verify forward over `[rows, L]` tokens in which row `r` continues
    /// its own cache vector `rows[r]` (issue #4260). The rows share the
    /// embedding, the weight products and the head; positions, cache updates
    /// and attention are per row, so rows may sit at different offsets.
    ///
    /// Every row equals its own `[1, L]` verify bit for bit where the shared
    /// products do not depend on the row count, which
    /// [`Self::dflash_batched_exactness_allows`] measures per `(rows, L)`.
    ///
    /// Used by: `RowSpeculativeTarget::verify_forward_rows`, the row-window
    /// exactness probe.
    pub fn forward_speculative_rows(
        &self,
        input_ids: &MlxArray,
        rows: &mut [&mut [MuseCache]],
        capture_layer_ids: &[usize],
    ) -> VerifyOutput {
        self.forward_layers(
            input_ids,
            capture_layer_ids,
            true,
            self.row_invariant_products.get(),
            |idx, layer, h| {
                let mut caches: Vec<&mut MuseCache> =
                    rows.iter_mut().map(|row| &mut row[idx]).collect();
                layer.forward_verify_rows(h, &mut caches)
            },
        )
    }

    /// The body of the speculative forwards: `step(idx, layer, h)` runs one
    /// decoder layer on the caller's caches. Logits cover every row of a
    /// `verify` block and the last row otherwise.
    fn forward_layers(
        &self,
        input_ids: &MlxArray,
        capture_layer_ids: &[usize],
        verify: bool,
        row_invariant: bool,
        mut step: impl FnMut(usize, &MuseGlimmerDecoderLayer, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> VerifyOutput {
        // Verify projections stay byte-equal to decode: row-invariant once
        // armed (issue #4185), else in row chunks `qmv` serves (issue #4172).
        let _row_invariant =
            crate::models::muse_glimmer_numerics::verify_rows::RowInvariantScope::enter(
                row_invariant,
            );
        let _row_chunks = crate::models::muse_glimmer_numerics::verify_rows::Scope::enter(verify);
        let mut h = self
            .numerics
            .residual_input(self.embed_input_ids(input_ids));
        let shape = mlxcel_core::array_shape(&h);
        diag::capture(0, DIAG_KIND, "embedding", &h);
        #[cfg(test)]
        if !verify {
            crate::models::prefill_test_support::record_prefill_forward(shape[1] as usize);
        }
        let hidden_dtype = mlxcel_core::array_dtype(&h);
        let mut hidden_slots: Vec<Option<UniquePtr<MlxArray>>> =
            (0..capture_layer_ids.len()).map(|_| None).collect();

        for (idx, layer) in self.layers.iter().enumerate() {
            h = step(idx, layer, &h);
            for (slot, &want) in capture_layer_ids.iter().enumerate() {
                if want == idx {
                    hidden_slots[slot] = Some(mlxcel_core::copy(&h));
                }
            }
        }

        // Keep the vector length-aligned with the request; the drafter's
        // compatibility gate rejects out-of-range ids before this runs, so
        // a miss here means that gate was bypassed. Say so rather than
        // handing the drafter a zero slab that reads as a residual stream.
        let hidden_states: Vec<UniquePtr<MlxArray>> = hidden_slots
            .into_iter()
            .enumerate()
            .map(|(slot, captured)| {
                captured.unwrap_or_else(|| {
                    tracing::error!(
                        slot,
                        requested_layer =
                            capture_layer_ids.get(slot).copied().unwrap_or(usize::MAX),
                        num_layers = self.layers.len(),
                        "Muse Glimmer verify captured no residual stream for this drafter slot; \
                         the pairing check should have refused this drafter, and the drafter \
                         will now read zeros for that layer"
                    );
                    mlxcel_core::zeros(&[shape[0], shape[1], shape[2]], hidden_dtype)
                })
            })
            .collect();

        let last_row = (!verify).then(|| (shape[1].max(1) - 1) as usize);
        let h = self
            .norm
            .forward(&mlxcel_core::generate::select_row(h, last_row));
        diag::capture(self.layers.len(), DIAG_KIND, "final_norm", &h);
        let logits = self.lm_head.forward(&h);
        diag::capture(self.layers.len(), DIAG_KIND, "lm_head", &logits);
        let logits = Self::softcap_logits(
            &logits,
            self.output_multiplier,
            self.final_logit_softcapping,
        );
        diag::capture(self.layers.len(), DIAG_KIND, "logits", &logits);
        VerifyOutput {
            logits,
            hidden_states,
        }
    }

    /// Rewind `caches` to the committed prefix after a partial accept of a
    /// `block_size`-row verify block: `n = accepted + 1` rows stay, every
    /// cache trims `block_size - n` positions. No data moves; the next
    /// append overwrites the rejected rows.
    ///
    /// A full accept never calls this.
    ///
    /// Used by: `SpeculativeTarget::rollback_partial`.
    pub fn rollback_speculative_cache(
        &self,
        caches: &mut [MuseCache],
        accepted: i32,
        block_size: i32,
    ) {
        let trim = block_size - (accepted + 1);
        if trim <= 0 {
            return;
        }
        for (layer_idx, cache) in caches.iter_mut().enumerate() {
            let trimmed = cache.trim(trim);
            if trimmed != trim {
                // Reachable only if a cache was armed with less speculative
                // slack than the block it verified, which
                // `speculative_buffer_size` now prevents. A short rewind
                // leaves the window holding rejected rows, so the
                // continuation is not the committed prefix any more: name it
                // rather than let the stream drift silently.
                tracing::error!(
                    layer_idx,
                    requested = trim,
                    trimmed,
                    "Muse Glimmer cache could not rewind the whole rejected tail; this \
                     sequence's continuation is no longer exact"
                );
            }
            debug_assert_eq!(
                trimmed, trim,
                "a Muse cache must rewind the whole rejected tail"
            );
        }
    }

    /// Whether the DFlash burst may engage at `block_size` verify rows on
    /// this host: the block-versus-chain probe, run at most once per
    /// (model, width) per process through [`mtp_exactness_gate`], which
    /// also owns the decline log line, the `qmv_wide` retry and the
    /// `MLXCEL_MTP_ALLOW_INEXACT` override.
    ///
    /// Used by: [`Self::dflash_exactness_allows_every_width`].
    pub fn dflash_exactness_allows(&self, block_size: usize) -> bool {
        self.arm_row_invariant_products();
        mtp_exactness_gate(self.single_probe_key(block_size), || {
            self.probe_block_chain_exactness(block_size)
        })
    }

    /// Route this target's speculative forwards ([`Self::forward_speculative`]:
    /// verify blocks, and the one-row steps of a burst and of the probes'
    /// chains) through the row-invariant quantized kernel from now on (issue
    /// #4185), when the host offers it and `MLXCEL_GLIMMER_ROW_INVARIANT` does
    /// not opt out. Called before every exactness probe and by the gate, so
    /// the probe measures the products serving will run. Classic decode is
    /// not affected (it keeps MLX's faster one-row `qmv`) unless the mode is
    /// `always`. Idempotent; never disarms, since caches filled since then
    /// hold its results.
    ///
    /// Used by: [`Self::dflash_exactness_allows`],
    /// [`Self::probe_block_chain_exactness_at`] and the batched probe.
    pub(crate) fn arm_row_invariant_products(&self) {
        if self.row_invariant_products.get()
            || RowInvariantMode::from_env() == RowInvariantMode::Off
            || !mlxcel_core::row_invariant::quantized_available()
        {
            return;
        }
        self.row_invariant_products.set(true);
        tracing::info!(
            "Muse Glimmer: speculative forwards now run the row-invariant quantized \
             kernel where it takes the weights, so their verify blocks need no qmv_wide \
             switch (issue #4185)"
        );
    }

    /// The logits of `block`'s single-token decode steps after `prompt`, on
    /// plain caches as classic decode runs them, one raw-byte row per token:
    /// the chain arm of every exactness probe.
    ///
    /// The probes draw each row's prompt and block from a salt, and a block
    /// is a prefix of every wider block from the same salt, so the B = 1
    /// probe, every width and every window size ask for the same chains
    /// again. Those come from [`ProbeChains`], computed once per kernel state
    /// (the chain depends on `qmv_wide` and on the row-invariant products,
    /// never on the width or the row count); the long past-window prefills
    /// they would repeat were most of the startup warm (issue #4185).
    ///
    /// Used by: the B = 1 and the batched probe draws.
    /// `chain_block` is `block` extended to [`PROBE_CHAIN_HORIZON`] tokens
    /// from the same salt (`block` itself when it is longer), so the narrower
    /// widths the warm measures first already compute the wider widths'
    /// chains.
    pub(super) fn probe_chain_positions(
        &self,
        prompt: &[i32],
        block: &[i32],
        chain_block: &[i32],
    ) -> Vec<Vec<u8>> {
        debug_assert!(chain_block.starts_with(block));
        let key = ProbeChainKey::new(
            prompt.to_vec(),
            mlxcel_core::qmv_wide_enabled(),
            self.row_invariant_products.get(),
        );
        if let Some(positions) = self.probe_chains.get(&key, block) {
            return positions;
        }
        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let mut caches = self.make_muse_caches();
        let _ = self.forward_speculative(&as_input(prompt), &mut caches, &[], false);
        let positions: Vec<Vec<u8>> = chain_block
            .iter()
            .map(|token| {
                let out = self.forward_speculative(&as_input(&[*token]), &mut caches, &[], false);
                let logits = out.logits.as_ref().expect("probe logits");
                let shape = mlxcel_core::array_shape(logits);
                let row = mlxcel_core::slice(logits, &[0, 0, 0], &[1, 1, shape[2]]);
                mlxcel_core::array_to_raw_bytes(&row)
            })
            .collect();
        self.probe_chains.insert(key, chain_block, &positions);
        positions[..block.len()].to_vec()
    }

    /// Drop the memoized probe chains once the gates have every verdict
    /// they need; a probe run later recomputes what it asks for.
    ///
    /// Used by: `MuseGlimmerTextWrapper::release_probe_chains`.
    pub fn release_probe_chains(&self) {
        self.probe_chains.clear();
        self.probe_row_caches.clear();
    }

    /// Whether [`Self::arm_row_invariant_products`] has armed this target.
    ///
    /// Used by: the verify-rows and verify-profile tests.
    #[cfg(test)]
    pub(crate) fn row_invariant_products(&self) -> bool {
        self.row_invariant_products.get()
    }

    /// The verdict-cache key of the B = 1 probe at `block_size`.
    pub(super) fn single_probe_key(&self, block_size: usize) -> ProbeKey {
        ProbeKey {
            family: crate::models::speculative_exactness::ProbeFamily::MuseGlimmer,
            block_size: block_size as u32,
            hidden_size: self.hidden_size as u32,
            num_hidden_layers: self.layers.len() as u32,
        }
    }

    /// Whether the DFlash burst may engage with `block_size` as its verify
    /// ceiling: the probe has to pass at EVERY width the round loop runs at
    /// systematically, not only at the ceiling.
    ///
    /// Since issue #1343 the loop no longer holds one width. It starts at
    /// the drafter's declared depth (`MUSE_ASSISTANT_INITIAL_BLOCK_SIZE`,
    /// four rows) and widens to the requested ceiling only when a
    /// measurement window emits more tokens per millisecond there, so a
    /// gate that probed the ceiling alone would admit a width it never
    /// measured. The forward width selects which quantized-matmul kernel
    /// MLX dispatches, so a pass at one width is not evidence about
    /// another: `docs/benchmarks.md` records the same comparison reading
    /// 20.6 percent disagreement at width 8 and 0.0 percent at width 32.
    ///
    /// Both probes are memoised per (model, width) by [`mtp_exactness_gate`],
    /// so this costs one extra probe per process, not per request.
    ///
    /// Used by: the server DFlash burst gate.
    pub fn dflash_exactness_allows_every_width(&self, block_size: usize) -> bool {
        probed_verify_widths(block_size)
            .into_iter()
            .all(|width| self.dflash_exactness_allows(width))
    }

    /// Measure whether a `block_size`-row verify block produces logits
    /// byte-identical to `block_size` single-token decode steps from the
    /// same state, over [`PROBE_DRAWS`] synthetic inputs. The chain arm runs
    /// on plain caches, as classic decode does; the block arm runs on caches
    /// prefilled and armed the way the burst's are.
    pub fn probe_block_chain_exactness(&self, block_size: usize) -> BlockChainExactness {
        let lengths =
            draws::prompt_lengths(PROBE_PROMPT_LEN, PROBE_DRAWS, self.probe_long_context());
        self.probe_block_chain_exactness_at(block_size, &lengths)
    }

    /// Prompt length of the probe's long draw: past the sliding window, where
    /// a verify block's rows and the decode steps stop seeing the same keys
    /// unless the model accounts for it (issue #3409). `None` without a
    /// sliding layer.
    ///
    /// `None` on CUDA too unless `MLXCEL_SDPA_DETERMINISTIC=1` (issue #4419).
    /// By default a one-row decode attention there goes to cuDNN once its
    /// keys are a leading slice of a 256-step cache buffer and to
    /// `sdpa_vector` otherwise, and the cuDNN engine is not bit-reproducible
    /// (#2128, #3898). The chain's plain sliding caches and the block's
    /// armed ones are laid out differently, so past 256 positions the two
    /// arms part at the first sliding layer's attention whatever the verify
    /// does (881 of 8192 bytes at 300 positions on GB10), and classic decode
    /// does not repeat itself there either. With the switch every one-row
    /// attention is `sdpa_vector` and the long draw is byte-identical. The
    /// ring order past the window is held on CUDA by the tiny-model tests,
    /// whose window is below 256 positions.
    pub(super) fn probe_long_context(&self) -> Option<usize> {
        let sliding = self
            .make_muse_caches()
            .iter()
            .any(|cache| matches!(cache, MuseCache::Rotating(_)));
        if sliding && !mlxcel_core::row_invariant::long_context_decode_reproducible() {
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| {
                tracing::info!(
                    "Muse Glimmer: on CUDA the default one-row decode attention is not \
                     bit-reproducible from 256 cached positions (cuDNN), so the exactness \
                     probe compares its short draws only. Set MLXCEL_SDPA_DETERMINISTIC=1 \
                     on every server whose temperature-0 output must match past that \
                     context; the probe then also runs its past-window draw"
                );
            });
            return None;
        }
        sliding.then(|| draws::past_window(self.sliding_cache_window as usize))
    }

    /// [`Self::probe_block_chain_exactness`] over draws of the given prompt
    /// lengths, one draw per entry.
    ///
    /// Used by: [`Self::probe_block_chain_exactness`] and the exactness survey test.
    pub fn probe_block_chain_exactness_at(
        &self,
        block_size: usize,
        prompt_lengths: &[usize],
    ) -> BlockChainExactness {
        if block_size < 2 {
            return BlockChainExactness::NotRun("block width below 2 drafts nothing");
        }
        let vocab = self.vocab_size;
        if vocab < 2 {
            return BlockChainExactness::NotRun("degenerate vocabulary");
        }
        self.arm_row_invariant_products();
        draws::run_draws(prompt_lengths, |draw, prompt_len| {
            self.probe_one_draw(block_size, vocab, draw, prompt_len)
        })
    }

    fn probe_one_draw(
        &self,
        block_size: usize,
        vocab: usize,
        draw: usize,
        prompt_len: usize,
    ) -> BlockChainExactness {
        let salt = draw * 977 + 1;
        let wrap =
            |i: usize, stride: usize, offset: usize| ((i * stride + offset + salt) % vocab) as i32;
        let prompt: Vec<i32> = (0..prompt_len).map(|i| wrap(i, 7, 1)).collect();
        let chain_block: Vec<i32> = (0..block_size.max(PROBE_CHAIN_HORIZON))
            .map(|i| wrap(i, 13, 3))
            .collect();
        let block = &chain_block[..block_size];

        let as_input =
            |tokens: &[i32]| mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let position_bytes = |logits: &MlxArray, index: i32| -> Vec<u8> {
            let shape = mlxcel_core::array_shape(logits);
            let row = mlxcel_core::slice(logits, &[0, index, 0], &[shape[0], index + 1, shape[2]]);
            mlxcel_core::array_to_raw_bytes(&row)
        };

        let chain_positions = self.probe_chain_positions(&prompt, block, &chain_block);

        let mut block_caches = self.make_muse_caches();
        self.enable_speculative_buffers(&mut block_caches, speculative_buffer_size(block_size));
        let whole = 0..prompt.len();
        let _ = self.prefill_speculative_ranges(
            &as_input(&prompt),
            &mut block_caches,
            &[],
            std::slice::from_ref(&whole),
            None,
            &std::sync::atomic::AtomicBool::new(false),
        );
        let out = self.forward_speculative(&as_input(block), &mut block_caches, &[], true);
        let block_positions: Vec<Vec<u8>> = (0..block_size)
            .map(|i| position_bytes(&out.logits, i as i32))
            .collect();

        compare_block_against_chain(&block_positions, &chain_positions)
    }
}

/// The server-side burst reaches the decoder through the wrapper; these
/// forward the three hooks `DFlashTargetModel` needs.
///
/// Used by: `DFlashTargetModel` on `MuseGlimmerTextWrapper` and
/// `MuseGlimmerVlmModel`.
impl MuseGlimmerTextWrapper {
    pub fn make_speculative_caches(&self) -> Vec<MuseCache> {
        self.model.make_speculative_caches()
    }

    /// Used by: `dflash_batched_width::release_probe_chains` (after the
    /// server warm) and `generate_dflash_glimmer` (after the CLI gate).
    pub fn release_probe_chains(&self) {
        self.model.release_probe_chains();
    }

    pub fn enable_speculative_buffers(&self, caches: &mut [MuseCache], buffer_size: i32) {
        self.model.enable_speculative_buffers(caches, buffer_size);
    }

    pub fn dflash_exactness_allows_every_width(&self, block_size: usize) -> bool {
        self.model.dflash_exactness_allows_every_width(block_size)
    }

    /// The probe at `block_size` alone, for a drafter that verifies at the
    /// requested width every round (a DFlash2 drafter, issue #4133), where
    /// the assistant's 4-row warm-up width is never run.
    pub fn dflash_exactness_allows(&self, block_size: usize) -> bool {
        self.model.dflash_exactness_allows(block_size)
    }
}

/// DFlash target adapter for the Muse Glimmer text decoder. The VLM wrapper
/// delegates to the same methods through its `text`.
impl SpeculativeTarget for MuseGlimmerTextWrapper {
    type Cache = MuseCache;
    type VerifyOut = VerifyOutput;

    fn capture_layer_ids(&self) -> &[usize] {
        // The drafter owns the capture list (`MuseAssistantConfig::target_layer_ids`);
        // the round loop passes it through `verify_forward_with_capture_layers`.
        &[]
    }

    fn verify_forward(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
    ) -> Self::VerifyOut {
        self.model
            .forward_speculative(verify_input, caches, &[], true)
    }

    fn verify_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.model
            .forward_speculative(verify_input, caches, capture_layer_ids, true)
    }

    /// The prompt prefill is not a verify block: it keeps the generation
    /// forward's fused attention (issue #4172).
    fn prefill_forward_with_capture_layers(
        &self,
        verify_input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
    ) -> Self::VerifyOut {
        self.model
            .forward_speculative(verify_input, caches, capture_layer_ids, false)
    }

    /// The gate measures the widths in [`probed_verify_widths`], not every
    /// width, so the policy picks among those (issue #4260).
    fn adapts_over_probed_widths(&self) -> bool {
        true
    }

    fn classic_step_forward(
        &self,
        input: &MlxArray,
        caches: &mut [Self::Cache],
        capture_layer_ids: &[usize],
        reproducible: bool,
    ) -> Self::VerifyOut {
        self.model
            .forward_classic_step(input, caches, capture_layer_ids, reproducible)
    }

    fn rollback_partial(
        &self,
        caches: &mut [Self::Cache],
        _verify_out: &Self::VerifyOut,
        accepted: i32,
        block_size: i32,
    ) {
        self.model
            .rollback_speculative_cache(caches, accepted, block_size);
    }

    fn concat_hidden_for_drafter(&self, verify_out: &Self::VerifyOut) -> UniquePtr<MlxArray> {
        debug_assert!(
            !verify_out.hidden_states.is_empty(),
            "Muse verify output must carry at least one captured hidden layer"
        );
        let slabs: Vec<&MlxArray> = verify_out
            .hidden_states
            .iter()
            .map(|slab| slab.as_ref().expect("captured hidden must be non-null"))
            .collect();
        concatenate_many(&slabs, -1)
    }

    fn verify_logits<'a>(&self, verify_out: &'a Self::VerifyOut) -> &'a MlxArray {
        verify_out
            .logits
            .as_ref()
            .expect("Muse verify output must carry logits")
    }
}

/// Test seams for `muse_glimmer_speculative_tests` (the captured slab must
/// be the residual stream before the final norm, which only the private
/// norm, head and softcap can demonstrate).
#[cfg(test)]
impl MuseGlimmerTextModel {
    pub(crate) fn head_for_test(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        let normed = self.norm.forward(h);
        let logits = self.lm_head.forward(&normed);
        Self::softcap_logits(
            &logits,
            self.output_multiplier,
            self.final_logit_softcapping,
        )
    }
}

/// When a Muse Glimmer target routes its one-row and verify products
/// through the row-invariant kernel (`MLXCEL_GLIMMER_ROW_INVARIANT`, issue
/// #4185).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowInvariantMode {
    /// Never: the verify stays on MLX's `qmv` with `qmv_wide` off, as
    /// before #4185 (`0`, `false`, `no`, `off`).
    Off,
    /// Once a drafter asks for the exactness gate (the default).
    Drafter,
    /// From load, drafter or not (`always`), so a target served without a
    /// drafter runs the kernels a drafter's verify does and prints the same
    /// greedy text.
    Always,
}

impl RowInvariantMode {
    pub(crate) fn parse(value: Option<&str>) -> Self {
        match value.map(|v| v.trim().to_ascii_lowercase()) {
            Some(v) if matches!(v.as_str(), "0" | "false" | "no" | "off") => Self::Off,
            Some(v) if v == "always" => Self::Always,
            _ => Self::Drafter,
        }
    }

    /// The process setting, read once.
    pub(crate) fn from_env() -> Self {
        static MODE: std::sync::OnceLock<RowInvariantMode> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            Self::parse(
                std::env::var("MLXCEL_GLIMMER_ROW_INVARIANT")
                    .ok()
                    .as_deref(),
            )
        })
    }
}

/// Tokens every probe chain runs, so the narrow widths the warm measures
/// first leave the chains of the wider ones (the B = 1 gate's widths and the
/// batched widths up to the default ceiling) in [`ProbeChains`].
pub(super) const PROBE_CHAIN_HORIZON: usize = 8;

/// What a probe chain depends on besides its block: the prompt and the
/// process-wide kernel state its single-token steps ran under.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ProbeChainKey {
    prompt: Vec<i32>,
    qmv_wide: bool,
    row_invariant: bool,
}

impl ProbeChainKey {
    pub(super) fn new(prompt: Vec<i32>, qmv_wide: bool, row_invariant: bool) -> Self {
        Self {
            prompt,
            qmv_wide,
            row_invariant,
        }
    }
}

/// Memoized probe chains: per [`ProbeChainKey`], the block the chain ran and
/// its logits rows. A shorter block that is a prefix of the stored one reads
/// the leading rows; a longer or different block recomputes and replaces it.
///
/// Used by: [`MuseGlimmerTextModel::probe_chain_positions`].
#[derive(Default)]
pub(crate) struct ProbeChains(
    std::sync::Mutex<std::collections::HashMap<ProbeChainKey, (Vec<i32>, Vec<Vec<u8>>)>>,
);

impl ProbeChains {
    pub(super) fn get(&self, key: &ProbeChainKey, block: &[i32]) -> Option<Vec<Vec<u8>>> {
        let chains = self.0.lock().ok()?;
        let (stored, positions) = chains.get(key)?;
        stored
            .starts_with(block)
            .then(|| positions[..block.len()].to_vec())
    }

    pub(super) fn insert(&self, key: ProbeChainKey, block: &[i32], positions: &[Vec<u8>]) {
        if let Ok(mut chains) = self.0.lock() {
            chains.insert(key, (block.to_vec(), positions.to_vec()));
        }
    }

    pub(super) fn clear(&self) {
        if let Ok(mut chains) = self.0.lock() {
            chains.clear();
        }
    }
}
