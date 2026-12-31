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

//! MIR's block-diffusion and self-speculative decode loops.
//!
//! Both score a block of `B` slots after the committed sequence with one
//! non-causal pass, in which every slot sees the whole block, and then run
//! one causal pass over the tokens they keep.
//!
//! * **Block diffusion** starts from `B` per-slot mask ids. Each denoising
//!   pass fills every slot whose best token reaches the threshold, and always
//!   the most confident one, until the block is full. With editing on, a pass
//!   may also replace a filled token it now disagrees with at the editing
//!   threshold, and up to [`EDIT_PASSES`] further passes run once the block is
//!   full. A causal pass then writes the block to the caches.
//! * **Self-speculation** drafts the `B - 1` tokens after the last exact one
//!   with a single denoising pass, and reads that block causally. The longest
//!   prefix the causal pass reproduces is kept, plus its next token, so every
//!   emitted token is the causal argmax of the tokens before it.
//!
//! Ported from `BlockDiffusionSampler` and `SelfSpecSampler` in the
//! checkpoint repository's
//! `inference/serving_ext/dsv4_ext/vllm_decode/models.py`
//! (<https://huggingface.co/lablup/MIR-11B-preview>, by Lablup Inc.,
//! Apache License 2.0). See the top-level NOTICE.

use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mlxcel_core::generate::LanguageModel;
use mlxcel_core::memory::{cache_clear_interval, should_clear_cache_crossing};
use mlxcel_core::{LoopDetectionConfig, MlxArray, UniquePtr, detect_repetition_loop};

use super::{
    BLOCK_LENGTHS, DEFAULT_BLOCK_LENGTH, DEFAULT_THRESHOLD, EDIT_PASSES, MAX_BLOCK_LENGTH,
    SPECULATIVE_BLOCK_LENGTHS, check_block_length,
};
use crate::models::DeepSeekV4Model;
use crate::models::deepseek_v4::canvas::{BannedIds, CanvasSequence};
use crate::models::diffusion_gemma::generate::{SnapshotCallback, emit_step_snapshot};
use crate::models::nemotron_labs_diffusion::linear_spec::accept_length;
use crate::models::nemotron_labs_diffusion::{NldFinishReason, NldGenerationMode};

/// Options of one block-diffusion or self-speculative generation. Decoding is
/// greedy.
#[derive(Debug, Clone)]
pub struct MirGenerateOptions {
    pub max_new_tokens: usize,
    /// Slots per block; [`check_block_length`] knows which a mode takes.
    pub block_length: usize,
    /// Confidence in `[0, 1]` at which a denoising pass fills a slot.
    pub threshold: f32,
    /// Confidence in `[0, 1]` at which a denoising pass replaces a filled
    /// token; `None` and 0 turn editing off, as in the reference. Block
    /// diffusion only.
    pub edit_threshold: Option<f32>,
    /// Cap on the denoising passes per block; the last one fills every slot.
    pub max_steps: Option<usize>,
    /// Stop ids on top of the checkpoint's.
    pub extra_eos_token_ids: Vec<i32>,
    /// Never predict a stop id, and run to `max_new_tokens`.
    pub ignore_eos: bool,
    /// Stop once the final tokens end in this repetition; off by default. A
    /// block that is still being denoised is not checked: it often holds one
    /// token in many slots that later passes replace.
    pub loop_detection: LoopDetectionConfig,
    /// Polled before every forward pass.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for MirGenerateOptions {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            block_length: DEFAULT_BLOCK_LENGTH,
            threshold: DEFAULT_THRESHOLD,
            edit_threshold: None,
            max_steps: None,
            extra_eos_token_ids: Vec::new(),
            ignore_eos: false,
            loop_detection: LoopDetectionConfig::disabled(),
            cancel: None,
        }
    }
}

/// Counters of one generation.
#[derive(Debug, Clone)]
pub struct MirGenerationStats {
    pub prompt_tokens: usize,
    pub prompt_time_s: f64,
    /// Tokens emitted, a stop id excluded.
    pub generated_tokens: usize,
    pub generation_time_s: f64,
    /// Blocks denoised, or speculative rounds run.
    pub blocks: usize,
    /// Non-causal passes: denoising steps, or drafts.
    pub canvas_passes: usize,
    /// Causal passes after the prompt: block commits, or verifications.
    pub causal_passes: usize,
    pub finish_reason: NldFinishReason,
}

impl MirGenerationStats {
    fn new(prompt_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            prompt_time_s: 0.0,
            generated_tokens: 0,
            generation_time_s: 0.0,
            blocks: 0,
            canvas_passes: 0,
            causal_passes: 0,
            finish_reason: NldFinishReason::Length,
        }
    }

    pub fn prompt_tps(&self) -> f64 {
        self.prompt_tokens as f64 / self.prompt_time_s.max(1e-9)
    }

    pub fn generation_tps(&self) -> f64 {
        self.generated_tokens as f64 / self.generation_time_s.max(1e-9)
    }

    /// Tokens emitted per forward pass after the prompt.
    pub fn tokens_per_pass(&self) -> f64 {
        self.generated_tokens as f64 / (self.canvas_passes + self.causal_passes).max(1) as f64
    }
}

/// One forward pass of a decode loop, for tests and tracing.
#[derive(Debug, Clone, PartialEq)]
pub enum MirStepTrace {
    /// The block after a denoising pass, masked slots included.
    Denoise { block: usize, canvas: Vec<i32> },
    /// A verified draft: the block, the causal argmax after each of its
    /// slots, and how many of those were kept.
    Verify {
        draft: Vec<i32>,
        verified: Vec<i32>,
        accepted: usize,
    },
}

/// The block one denoising run fills.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Canvas {
    pub(crate) tokens: Vec<i32>,
    pending: Vec<bool>,
    passes: usize,
    edit_passes: usize,
}

/// How [`Canvas::step`] fills and edits slots.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FillRule {
    pub(crate) threshold: f32,
    pub(crate) edit_threshold: Option<f32>,
    /// Passes after which the block is taken as it is.
    pub(crate) max_passes: usize,
}

impl FillRule {
    pub(crate) fn new(options: &MirGenerateOptions) -> Self {
        let edit_threshold = options.edit_threshold.filter(|&edit| edit > 0.0);
        // Every pass fills at least one slot, so this never cuts a run short
        // unless the caller asks for fewer.
        let natural = options.block_length + edit_threshold.map_or(0, |_| EDIT_PASSES);
        Self {
            threshold: options.threshold,
            edit_threshold,
            max_passes: options.max_steps.unwrap_or(natural).max(1),
        }
    }
}

impl Canvas {
    pub(crate) fn masked(first_mask: i32, len: usize) -> Self {
        Self {
            tokens: (first_mask..).take(len).collect(),
            pending: vec![true; len],
            passes: 0,
            edit_passes: 0,
        }
    }

    /// Apply one denoising pass: `best` is each slot's most likely token and
    /// `confidence` its probability. Returns whether the block is finished.
    pub(crate) fn step(&mut self, best: &[i32], confidence: &[f32], rule: &FillRule) -> bool {
        // Edits look at the slots filled before this pass.
        let mut edits = 0;
        if let Some(edit) = rule.edit_threshold {
            for slot in 0..self.tokens.len() {
                if !self.pending[slot]
                    && best[slot] != self.tokens[slot]
                    && confidence[slot] >= edit
                {
                    self.tokens[slot] = best[slot];
                    edits += 1;
                }
            }
        }

        let surest = (0..self.tokens.len())
            .filter(|&slot| self.pending[slot])
            .reduce(|a, b| if confidence[b] > confidence[a] { b } else { a });
        self.passes += 1;
        let last = self.passes >= rule.max_passes;
        for slot in 0..self.tokens.len() {
            if self.pending[slot]
                && (last || Some(slot) == surest || confidence[slot] >= rule.threshold)
            {
                self.tokens[slot] = best[slot];
                self.pending[slot] = false;
            }
        }
        if last {
            return true;
        }
        if self.pending.contains(&true) {
            return false;
        }
        // The block is full. Keep editing it while that is on, has passes
        // left, and the previous editing pass still changed something.
        let settled = self.edit_passes > 0 && edits == 0;
        if rule.edit_threshold.is_none() || self.edit_passes >= EDIT_PASSES || settled {
            return true;
        }
        self.edit_passes += 1;
        false
    }

    /// The block as a reader should see it now: the filled tokens, and the
    /// latest prediction where a slot is still masked.
    pub(crate) fn preview(&self, best: &[i32]) -> Vec<i32> {
        self.tokens
            .iter()
            .zip(&self.pending)
            .zip(best)
            .map(|((&token, &pending), &best)| if pending { best } else { token })
            .collect()
    }
}

/// Ends a decode loop.
#[derive(Debug)]
pub(super) enum End {
    /// Normally; the reason goes into the stats.
    Finished(NldFinishReason),
    /// By a failed evaluation, or by scores that are not numbers.
    Failed(String),
}

/// The state both loops share: what was emitted, and who is told.
struct Run<'a, 's> {
    options: &'a MirGenerateOptions,
    eos: Vec<i32>,
    /// Set to keep stop ids from being predicted (`ignore_eos`).
    no_eos: Option<BannedIds>,
    on_token: &'a mut dyn FnMut(i32) -> bool,
    snapshots: Option<(NonZeroUsize, SnapshotCallback<'s>)>,
    committed: Vec<i32>,
    stats: MirGenerationStats,
}

impl Run<'_, '_> {
    fn remaining(&self) -> usize {
        self.options.max_new_tokens - self.stats.generated_tokens
    }

    fn check_cancelled(&self) -> Result<(), End> {
        match &self.options.cancel {
            Some(cancel) if cancel.load(Ordering::Relaxed) => {
                Err(End::Finished(NldFinishReason::Aborted))
            }
            _ => Ok(()),
        }
    }

    /// Emit committed tokens, stopping at a stop id, at the token budget, when
    /// the receiver declines more, or on a repetition the caller stops on.
    fn emit(&mut self, tokens: &[i32]) -> Result<(), End> {
        for &token in tokens {
            if self.eos.contains(&token) {
                return Err(End::Finished(NldFinishReason::Stop));
            }
            self.stats.generated_tokens += 1;
            self.committed.push(token);
            if !(self.on_token)(token) {
                return Err(End::Finished(NldFinishReason::Aborted));
            }
            if self.remaining() == 0 {
                return Err(End::Finished(NldFinishReason::Length));
            }
            if detect_repetition_loop(&self.committed, &self.options.loop_detection) {
                return Err(End::Finished(NldFinishReason::RepetitionLoop));
            }
        }
        Ok(())
    }

    /// Show the committed tokens followed by `block` when `step` is due.
    fn preview(&mut self, step: usize, block: impl FnOnce() -> Vec<i32>) -> Result<(), End> {
        let remaining = self.remaining();
        if emit_step_snapshot(
            &mut self.snapshots,
            step,
            &mut self.committed,
            remaining,
            &self.eos,
            block,
        ) {
            Ok(())
        } else {
            Err(End::Finished(NldFinishReason::Aborted))
        }
    }

    /// Whether [`Self::preview`] shows anything at `step`.
    fn preview_due(&self, step: usize) -> bool {
        self.snapshots
            .as_ref()
            .is_some_and(|(interval, _)| step.is_multiple_of(interval.get()))
    }

    /// Read the draft of a speculative round into `block`, and show it.
    fn take_draft(&mut self, draft: &Best, block: &mut [i32], round: usize) -> Result<(), End> {
        block[1..].copy_from_slice(&draft.read()?.0[1..]);
        self.stats.canvas_passes += 1;
        self.preview(round, || block[1..].to_vec())?;
        self.check_cancelled()
    }

    /// Each row's most likely token.
    fn best(&self, logits: UniquePtr<MlxArray>) -> Result<Vec<i32>, End> {
        Ok(self.start_best(logits).read()?.0)
    }

    /// [`Self::best`] started on the GPU but not waited for.
    fn start_best(&self, logits: UniquePtr<MlxArray>) -> Best {
        let best = Best::new(&self.allowed(logits));
        mlxcel_core::async_eval_all_or_defer(&[&best.tokens, &best.scores]);
        best
    }

    /// Each row's most likely token and its probability.
    fn best_with_confidence(
        &self,
        logits: UniquePtr<MlxArray>,
    ) -> Result<(Vec<i32>, Vec<f32>), End> {
        Best::new(&mlxcel_core::softmax_precise(&self.allowed(logits), -1)).read()
    }

    fn allowed(&self, logits: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        match &self.no_eos {
            Some(no_eos) => no_eos.suppress(&logits),
            None => logits,
        }
    }
}

/// The position (int32) and the value (f32) of each row's maximum.
pub(super) struct Best {
    pub(super) tokens: UniquePtr<MlxArray>,
    pub(super) scores: UniquePtr<MlxArray>,
}

impl Best {
    pub(super) fn new(scores: &MlxArray) -> Self {
        let tokens = mlxcel_core::argmax(scores, -1, false);
        let scores = mlxcel_core::max_axis(scores, -1, false);
        Self {
            tokens: mlxcel_core::astype(&tokens, mlxcel_core::dtype::INT32),
            scores: mlxcel_core::astype(&scores, mlxcel_core::dtype::FLOAT32),
        }
    }

    pub(super) fn read(&self) -> Result<(Vec<i32>, Vec<f32>), End> {
        read_best(&self.tokens, &self.scores)
    }
}

/// Read what [`Best`] holds, in one evaluation.
///
/// A failed evaluation, an allocation during a long prompt for example, ends
/// this generation instead of the process. So does a maximum that is not a
/// finite number: its position means nothing, and the loop would go on with
/// token 0 up to the token budget.
///
/// The bytes are read without queueing a copy, which would wait for the
/// verification queued behind a draft.
fn read_best(best: &MlxArray, value: &MlxArray) -> Result<(Vec<i32>, Vec<f32>), End> {
    let failed = |e: String| End::Failed(format!("MIR: the forward pass failed: {e}"));
    mlxcel_core::try_eval_all(&[best, value]).map_err(|e| failed(e.to_string()))?;
    let words = |array: &MlxArray| -> Result<Vec<[u8; 4]>, End> {
        let bytes = mlxcel_core::array_evaluated_bytes(array).map_err(|e| failed(e.to_string()))?;
        Ok(bytes.as_chunks().0.to_vec())
    };
    let best = words(best)?.into_iter().map(i32::from_ne_bytes).collect();
    let value: Vec<f32> = words(value)?.into_iter().map(f32::from_ne_bytes).collect();
    if value.iter().any(|v| !v.is_finite()) {
        return Err(End::Failed(
            "MIR: the model produced scores that are not finite numbers".to_string(),
        ));
    }
    Ok((best, value))
}

impl DeepSeekV4Model {
    /// Stream one generation in `mode`, which must not be `ar`. `on_token`
    /// gets each committed token and returns `false` to stop; a stop id ends
    /// the generation without being emitted.
    ///
    /// `snapshots` additionally receives, every given number of denoising
    /// passes (or speculative rounds), the committed tokens followed by the
    /// block as it stands. It never contains a mask or a stop id.
    pub fn generate_mir(
        &self,
        prompt_tokens: &[i32],
        mode: NldGenerationMode,
        options: &MirGenerateOptions,
        on_token: &mut dyn FnMut(i32) -> bool,
        snapshots: Option<(NonZeroUsize, SnapshotCallback<'_>)>,
    ) -> Result<MirGenerationStats, String> {
        self.generate_mir_traced(
            prompt_tokens,
            mode,
            options,
            on_token,
            snapshots,
            &mut |_| {},
        )
    }

    /// Stream one generation in `mode` without previews.
    #[cfg(test)]
    pub(crate) fn generate_mir_streaming(
        &self,
        prompt_tokens: &[i32],
        mode: NldGenerationMode,
        options: &MirGenerateOptions,
        mut on_token: impl FnMut(i32) -> bool,
    ) -> Result<MirGenerationStats, String> {
        self.generate_mir(prompt_tokens, mode, options, &mut on_token, None)
    }

    /// [`Self::generate_mir`] that also reports every pass to `on_step`.
    pub fn generate_mir_traced(
        &self,
        prompt_tokens: &[i32],
        mode: NldGenerationMode,
        options: &MirGenerateOptions,
        on_token: &mut dyn FnMut(i32) -> bool,
        snapshots: Option<(NonZeroUsize, SnapshotCallback<'_>)>,
        on_step: &mut dyn FnMut(MirStepTrace),
    ) -> Result<MirGenerationStats, String> {
        let vocab = self.validate_mir_request(prompt_tokens, mode, options)?;
        let mut eos = self.eos_token_ids();
        eos.extend(&options.extra_eos_token_ids);
        // A cache write after the last read of an earlier generation may have
        // left its failure on this thread; it is not this generation's.
        let _ = mlxcel_core::take_deferred_eval_error();
        let no_eos = options
            .ignore_eos
            .then(|| BannedIds::new(vocab, eos.iter().filter_map(|&id| id.try_into().ok())));
        let mut run = Run {
            options,
            eos,
            no_eos,
            on_token,
            snapshots,
            committed: Vec::new(),
            stats: MirGenerationStats::new(prompt_tokens.len()),
        };
        if options.max_new_tokens == 0 {
            return Ok(run.stats);
        }

        let start = Instant::now();
        let mut sequence = self.new_canvas_sequence();
        let prefill = self.prefill_mir(prompt_tokens, &mut sequence, &run);
        mlxcel_core::clear_memory_cache();
        run.stats.prompt_time_s = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let end = match prefill {
            Err(end) => end,
            Ok(first) => match mode {
                NldGenerationMode::Diffusion => self.diffuse(&mut run, &mut sequence, on_step),
                NldGenerationMode::LinearSpeculative => {
                    self.speculate(&mut run, &mut sequence, first, on_step)
                }
                NldGenerationMode::Ar => {
                    return Err("MIR: ar decoding runs through the ordinary engine".to_string());
                }
            },
        };
        run.stats.generation_time_s = start.elapsed().as_secs_f64();
        // A cancelled or failed round leaves a pass on the GPU. Its failure
        // must not reach the next generation, nor its buffers outlive this one.
        let _ = mlxcel_core::try_synchronize_default();
        match end {
            End::Finished(reason) => run.stats.finish_reason = reason,
            End::Failed(error) => return Err(error),
        }
        Ok(run.stats)
    }

    fn validate_mir_request(
        &self,
        prompt_tokens: &[i32],
        mode: NldGenerationMode,
        options: &MirGenerateOptions,
    ) -> Result<usize, String> {
        let (_, vocab) = self.mir_vocabulary().ok_or(
            "block diffusion and self-speculation need a MIR checkpoint; this DeepSeek-V4 \
             checkpoint decodes autoregressively only",
        )?;
        if prompt_tokens.is_empty() {
            return Err("MIR: the prompt is empty".to_string());
        }
        if let Some(id) = prompt_tokens
            .iter()
            .find(|&&id| usize::try_from(id).map_or(true, |id| id >= vocab))
        {
            return Err(format!("MIR: prompt token {id} is outside the vocabulary"));
        }
        check_block_length(mode, options.block_length)?;
        for (name, value) in [
            ("diffusion threshold", Some(options.threshold)),
            ("diffusion edit threshold", options.edit_threshold),
        ] {
            if let Some(value) = value
                && !(0.0..=1.0).contains(&value)
            {
                return Err(format!("MIR: {name} {value} is outside [0, 1]"));
            }
        }
        Ok(vocab)
    }

    /// Prefill the prompt and return the causal argmax after it.
    fn prefill_mir(
        &self,
        prompt: &[i32],
        sequence: &mut CanvasSequence,
        run: &Run<'_, '_>,
    ) -> Result<i32, End> {
        let chunk = match mlxcel_core::generate::prefill_chunk_len() {
            0 => prompt.len(),
            chunk => chunk,
        };
        let mut logits = None;
        for part in prompt.chunks(chunk) {
            run.check_cancelled()?;
            logits = Some(self.append(part, sequence));
        }
        let logits = logits.expect("the prompt is not empty");
        Ok(run.best(logits)?[0])
    }

    /// The id that masks slot 0; slot `k` uses the id `k` above it.
    fn first_slot_mask(&self) -> i32 {
        self.mir_vocabulary().expect("checked at the start").0 + 1
    }

    fn diffuse(
        &self,
        run: &mut Run<'_, '_>,
        sequence: &mut CanvasSequence,
        on_step: &mut dyn FnMut(MirStepTrace),
    ) -> End {
        let rule = FillRule::new(run.options);
        let mut blocks = || -> Result<Infallible, End> {
            loop {
                let mut canvas = Canvas::masked(self.first_slot_mask(), run.options.block_length);
                let mut finished = false;
                while !finished {
                    run.check_cancelled()?;
                    let logits = self.read_block(&canvas.tokens, sequence);
                    let (best, confidence) = run.best_with_confidence(logits)?;
                    finished = canvas.step(&best, &confidence, &rule);
                    run.stats.canvas_passes += 1;
                    on_step(MirStepTrace::Denoise {
                        block: run.stats.blocks,
                        canvas: canvas.tokens.clone(),
                    });
                    run.preview(run.stats.canvas_passes, || canvas.preview(&best))?;
                }
                run.stats.blocks += 1;
                // A block that ends the generation needs no commit pass.
                run.emit(&canvas.tokens)?;
                run.check_cancelled()?;
                self.append(&canvas.tokens, sequence);
                run.stats.causal_passes += 1;
                mlxcel_core::clear_memory_cache();
            }
        };
        let Err(end) = blocks();
        end
    }

    fn speculate(
        &self,
        run: &mut Run<'_, '_>,
        sequence: &mut CanvasSequence,
        mut next: i32,
        on_step: &mut dyn FnMut(MirStepTrace),
    ) -> End {
        let mut rounds = || -> Result<Infallible, End> {
            run.emit(&[next])?;
            loop {
                // Slot 0 holds the last exact token, whose row is not written
                // yet. The block keeps its length even when fewer tokens are
                // wanted; `emit` cuts the surplus.
                let round = run.stats.blocks + 1;
                let emitted = run.stats.generated_tokens;
                let mut block =
                    Canvas::masked(self.first_slot_mask(), run.options.block_length).tokens;
                block[0] = next;

                run.check_cancelled()?;
                let draft = run.start_best(self.read_block(&block, sequence));
                // The draft goes into the verification on the GPU. Preparing
                // that pass overlaps the draft, and nothing waits in between,
                // unless a preview shows the draft while it is verified.
                let shown = run.preview_due(round);
                if shown {
                    run.take_draft(&draft, &mut block, round)?;
                }
                let length = block.len() as i32;
                let drafted = mlxcel_core::utils::slice_axis(&draft.tokens, 1, 1, length);
                let head = mlxcel_core::from_slice_i32(&[next], &[1, 1]);
                let input = mlxcel_core::concatenate(&head, &drafted, 1);
                run.check_cancelled()?;
                let (logits, rows) = self.read_causal(&input, sequence);
                let verified = run.start_best(logits);

                if !shown {
                    run.take_draft(&draft, &mut block, round)?;
                }
                let verified = verified.read()?.0;
                run.stats.causal_passes += 1;
                run.stats.blocks = round;
                let accepted = accept_length(&verified, &block, block.len());
                on_step(MirStepTrace::Verify {
                    draft: block.clone(),
                    verified: verified.clone(),
                    accepted,
                });
                run.emit(&verified[..accepted])?;
                run.preview(round, Vec::new)?;
                self.commit(rows, accepted, sequence);
                next = verified[accepted - 1];
                // Each release makes the next pass allocate its buffers again.
                if should_clear_cache_crossing(
                    emitted,
                    run.stats.generated_tokens,
                    cache_clear_interval(),
                ) {
                    mlxcel_core::clear_memory_cache();
                }
            }
        };
        let Err(end) = rounds();
        end
    }
}

const _: () = assert!(
    BLOCK_LENGTHS[BLOCK_LENGTHS.len() - 1] == MAX_BLOCK_LENGTH
        && SPECULATIVE_BLOCK_LENGTHS[SPECULATIVE_BLOCK_LENGTHS.len() - 1] == MAX_BLOCK_LENGTH
);
