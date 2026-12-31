// Copyright 2026 Lablup Inc.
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

//! Paired teacher forcing for an isolated precision worker (issue #4590).
//! The worker owns the model and the process-wide diagnostic mask exclusively.
//! No sampling, graph replay, profile lookup or environment mutation occurs here.

mod dispatch;
mod metrics;
#[cfg(test)]
mod tests;

use anyhow::{Result, anyhow, ensure};
use mlxcel_core::autotune::precision::{
    CorpusFingerprint, DispatchRecord, EvaluationSplit, InferencePhase, PrecisionCandidate,
    QualityBudget, QualityMeasurement, Rejection, RejectionReason,
};
use mlxcel_core::fp4_policy::{Fp4Format, Fp4Mode};
use mlxcel_core::fp4_runtime;
use serde::Serialize;

use crate::{LanguageModel, LoadedModel, tokenizer::MlxcelTokenizer};

/// Token counts include the BOS prefix, when present. The long context
/// crosses chunk boundaries. Each continuation ends in two verify blocks.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct QualityPlan {
    pub short_context: u32,
    pub long_context: u32,
    pub chunk: u32,
    pub decode_tokens: u32,
    pub verify_width: u32,
}

impl Default for QualityPlan {
    fn default() -> Self {
        Self {
            short_context: 32,
            long_context: 512,
            chunk: 128,
            decode_tokens: 32,
            verify_width: 4,
        }
    }
}

impl QualityPlan {
    fn validate(self) -> Result<()> {
        ensure!(
            self.short_context > 1
                && self.short_context < self.long_context
                && self.chunk > 0
                && self.chunk < self.long_context
                && self.long_context <= 1_048_576
                && self.long_context.div_ceil(self.chunk) <= 128,
            "need a short prompt and a longer prompt spanning 2..=128 chunks"
        );
        ensure!(
            (32..=512).contains(&self.decode_tokens) && (2..=64).contains(&self.verify_width),
            "quality needs 32..=512 decode steps and verify width 2..=64"
        );
        Ok(())
    }

    fn length(self, context: u32) -> usize {
        (context + self.decode_tokens + 2 * self.verify_width + 1) as usize
    }
}

/// The measurements and decision for exactly one split. Held-out results
/// can veto a winner but are never exposed through the ranking accessor.
#[derive(Debug, Serialize)]
pub struct QualityResult {
    pub split: EvaluationSplit,
    pub plan: QualityPlan,
    pub budget: QualityBudget,
    pub corpus: CorpusFingerprint,
    pub token_fingerprint: CorpusFingerprint,
    pub bos: Option<i32>,
    pub logits_dtype: i32,
    pub decided_margin: f64,
    pub min_decided: u64,
    pub max_decided_flips: u64,
    pub reference: Vec<QualityMeasurement>,
    pub unchanged_default: Vec<QualityMeasurement>,
    pub repeat: Vec<QualityMeasurement>,
    pub candidate: Vec<QualityMeasurement>,
    pub dispatch: Vec<DispatchRecord>,
    pub ppl_increase: Option<f64>,
    pub ppl_increase_over_default: Option<f64>,
    pub rejection: Option<Rejection>,
}

impl QualityResult {
    pub fn ranking_delta(&self) -> Option<f64> {
        self.ppl_increase
            .filter(|_| self.split == EvaluationSplit::Tuning && self.rejection.is_none())
    }
}

/// One forward and its exact next-token labels. Prefill scores the last
/// real position of each chunk, as generation consumes only that row.
#[derive(Clone, Debug)]
struct Block {
    phase: InferencePhase,
    context: u32,
    width: u32,
    targets: Vec<i32>,
    logits: Vec<f32>,
    dtype: i32,
    mask: u64,
}

struct Controls {
    format: Fp4Format,
    split: EvaluationSplit,
    blocks: Vec<Block>,
    reference: Vec<QualityMeasurement>,
    repeat: Vec<QualityMeasurement>,
    default: Vec<QualityMeasurement>,
}

struct Partition {
    cases: [Vec<i32>; 2],
    fingerprint: CorpusFingerprint,
}

fn partition(ids: &[i32], bos: Option<i32>, plan: QualityPlan) -> Result<Partition> {
    let mut rest = ids;
    let mut take = |context| -> Result<Vec<i32>> {
        let n = plan.length(context) - usize::from(bos.is_some());
        ensure!(
            rest.len() >= n,
            "corpus is too short for disjoint short and long histories on both splits"
        );
        let (tokens, tail) = rest.split_at(n);
        rest = tail;
        Ok(bos.into_iter().chain(tokens.iter().copied()).collect())
    };
    let cases = [take(plan.short_context)?, take(plan.long_context)?];
    let bytes: Vec<_> = cases
        .iter()
        .flatten()
        .flat_map(|t| t.to_le_bytes())
        .collect();
    Ok(Partition {
        cases,
        fingerprint: CorpusFingerprint::of(&bytes),
    })
}

/// Load the model with the trial resources available, leave that scope,
/// then create the evaluator. The same tokenizer and weight bytes serve
/// all arms. Only a single split's reference logits are retained.
pub struct QualityEvaluator<'a> {
    model: &'a LoadedModel,
    plan: QualityPlan,
    budget: QualityBudget,
    bos: Option<i32>,
    corpus: CorpusFingerprint,
    tuning_tokens: Vec<i32>,
    partitions: [Partition; 2],
    controls: Option<Controls>,
}

impl<'a> QualityEvaluator<'a> {
    pub fn new(
        model: &'a LoadedModel,
        tokenizer: &MlxcelTokenizer,
        corpus: &str,
        plan: QualityPlan,
        budget: QualityBudget,
    ) -> Result<Self> {
        plan.validate()?;
        // TF32 may have any value: it is part of an entry's identity, and the
        // repeated W4A16 control rejects a setting that does not repeat.
        for (key, expected) in [("MLXCEL_DECODE_GRAPHS", "0"), ("MLXCEL_FP4_TRACE", "1")] {
            ensure!(
                std::env::var(key).as_deref() == Ok(expected)
                    || (key == "MLXCEL_FP4_TRACE" && std::env::var(key).as_deref() == Ok("mask")),
                "start the isolated quality worker with {key}={expected}"
            );
        }
        ensure!(
            mlxcel_core::fp4_policy::fp4_mode().mode == Fp4Mode::Auto,
            "quality requires an unforced default"
        );
        ensure!(
            model
                .position_limit()
                .is_none_or(|limit| plan.length(plan.long_context) - 1 <= limit),
            "quality context exceeds model position limit"
        );
        let bos = tokenizer.bos_token_id().map(i32::try_from).transpose()?;
        let tokens = tokenizer
            .encode(corpus, false)?
            .into_iter()
            .map(i32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let (tuning, held_out) = tokens.split_at(tokens.len() / 2);
        let partitions = [
            partition(tuning, bos, plan)?,
            partition(held_out, bos, plan)?,
        ];
        ensure!(
            partitions[0].fingerprint != partitions[1].fingerprint,
            "identical tuning and held-out token histories"
        );
        Ok(Self {
            model,
            plan,
            budget,
            bos,
            corpus: CorpusFingerprint::of(corpus.as_bytes()),
            tuning_tokens: bos.into_iter().chain(tuning.iter().copied()).collect(),
            partitions,
            controls: None,
        })
    }

    /// Only this partition may supply prompts to the latency ranking.
    pub fn tuning_tokens(&self) -> &[i32] {
        &self.tuning_tokens
    }

    pub fn evaluate(
        &mut self,
        candidate: &PrecisionCandidate,
        split: EvaluationSplit,
    ) -> Result<QualityResult> {
        ensure!(
            !fp4_runtime::active(),
            "leave the model load scope before evaluating controls"
        );
        let format = candidate.format();
        let data = &self.partitions[usize::from(split == EvaluationSplit::HeldOut)];
        let run = |arm: Option<&PrecisionCandidate>| {
            let forward = || run_cases(self.model, data, self.plan);
            match arm {
                Some(c) => fp4_runtime::with_candidate(c, forward),
                None => forward(),
            }
        };
        if self
            .controls
            .as_ref()
            .is_none_or(|c| c.format != format || c.split != split)
        {
            self.controls = None;
            let forced = PrecisionCandidate::w4a16(format);
            let blocks = run(Some(&forced))?;
            let (_, failure) = dispatch::observe(&blocks, &forced);
            ensure!(failure.is_none(), "invalid W4A16 control {failure:?}");
            let reference = metrics::compare(&blocks, &blocks, split)?;
            let repeat_blocks = run(Some(&forced))?;
            let repeat = metrics::compare(&blocks, &repeat_blocks, split)?;
            ensure!(
                repeat_blocks
                    .iter()
                    .zip(&blocks)
                    .all(|(a, b)| a.mask == b.mask),
                "reference dispatch changed on repeat"
            );
            drop(repeat_blocks);
            let default_blocks = run(None)?;
            ensure!(
                default_blocks.iter().all(|b| b.mask != 0),
                "unchanged default produced no FP4 trace"
            );
            let default = metrics::compare(&blocks, &default_blocks, split)?;
            self.controls = Some(Controls {
                format,
                split,
                blocks,
                reference,
                repeat,
                default,
            });
        }
        let controls = self.controls.as_ref().unwrap();
        let actual = run(Some(candidate))?;
        let (dispatch, fallback) = dispatch::observe(&actual, candidate);
        let measured = metrics::compare(&controls.blocks, &actual, split)?;
        let mut result = QualityResult {
            split,
            plan: self.plan,
            budget: self.budget,
            corpus: self.corpus.clone(),
            token_fingerprint: data.fingerprint.clone(),
            bos: self.bos,
            logits_dtype: controls.blocks[0].dtype,
            decided_margin: metrics::DECIDED_MARGIN,
            min_decided: metrics::MIN_DECIDED,
            max_decided_flips: 0,
            reference: controls.reference.clone(),
            unchanged_default: controls.default.clone(),
            repeat: controls.repeat.clone(),
            ppl_increase: metrics::relative(&measured, &controls.reference),
            ppl_increase_over_default: metrics::relative(&measured, &controls.default),
            candidate: measured,
            dispatch,
            rejection: fallback,
        };
        result.rejection = metrics::reject(&result).or(result.rejection);
        Ok(result)
    }
}

fn run_cases(model: &LoadedModel, data: &Partition, plan: QualityPlan) -> Result<Vec<Block>> {
    let mut blocks = Vec::new();
    for (ids, context) in data
        .cases
        .iter()
        .zip([plan.short_context, plan.long_context])
    {
        model.reset_runtime_state();
        let mut caches = model.make_caches();
        run_history(
            ids,
            context,
            plan,
            &mut caches,
            |caches, phase, offset, input, targets| {
                let _phase = fp4_runtime::enter(phase);
                let width = input.len() as i32;
                let x = mlxcel_core::from_slice_i32(input, &[1, width]);
                mlxcel_core::fp4_trace_reset_execution_mask();
                let y = if matches!(
                    phase,
                    InferencePhase::Prefill | InferencePhase::ChunkedPrefill
                ) {
                    model.try_forward_last_logits_with_sequence_id(
                        &x,
                        None,
                        caches,
                        None,
                        input.len() - 1,
                    )
                } else {
                    model.try_forward_with_sequence_id(&x, None, caches, None)
                }
                .map_err(|e| anyhow!(e))?;
                let shape = mlxcel_core::array_shape(&y);
                ensure!(
                    matches!(shape.as_slice(), [1,n,v] if *n == targets.len() as i32 && *v > 1),
                    "unexpected teacher-forced logits {shape:?}"
                );
                let logits =
                    mlxcel_core::utils::try_array_to_vec_f32(&y).map_err(|e| anyhow!(e))?;
                blocks.push(Block {
                    phase,
                    context: offset,
                    width: width as u32,
                    targets: targets.to_vec(),
                    logits,
                    dtype: mlxcel_core::array_dtype(&y),
                    mask: mlxcel_core::fp4_trace_execution_mask(),
                });
                Ok(())
            },
        )?;
    }
    model.reset_runtime_state();
    Ok(blocks)
}

/// The cache is owned by the history and passed through every phase. The
/// evaluator never samples, so every arm observes the same continuation.
fn run_history<C>(
    ids: &[i32],
    context: u32,
    plan: QualityPlan,
    cache: &mut C,
    mut step: impl FnMut(&mut C, InferencePhase, u32, &[i32], &[i32]) -> Result<()>,
) -> Result<()> {
    ensure!(
        ids.len() == plan.length(context),
        "incomplete teacher-forced history"
    );
    let mut start = 0;
    let mut advance = |phase, width: usize, last_only| {
        let end = start + width;
        let first = if last_only { end } else { start + 1 };
        step(
            cache,
            phase,
            start as u32,
            &ids[start..end],
            &ids[first..=end],
        )?;
        start = end;
        Ok::<_, anyhow::Error>(())
    };
    if context == plan.short_context {
        advance(InferencePhase::Prefill, context as usize, true)?;
    } else {
        for offset in (0..context).step_by(plan.chunk as usize) {
            advance(
                InferencePhase::ChunkedPrefill,
                plan.chunk.min(context - offset) as usize,
                true,
            )?;
        }
    }
    for _ in 0..plan.decode_tokens {
        advance(InferencePhase::Decode, 1, false)?;
    }
    for _ in 0..2 {
        advance(
            InferencePhase::SpeculativeVerify,
            plan.verify_width as usize,
            false,
        )?;
    }
    Ok(())
}
