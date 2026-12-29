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

//! Token-weighted quality. Thresholds are fixed before any timing trial.

use super::*;

pub(super) const DECIDED_MARGIN: f64 = 2.0;
pub(super) const MIN_DECIDED: u64 = 8;

fn top_two(row: &[f32]) -> (usize, f64) {
    let mut best = 0;
    let mut runner_up = f32::NEG_INFINITY;
    for (i, &value) in row.iter().enumerate().skip(1) {
        if value > row[best] {
            runner_up = row[best];
            best = i;
        } else {
            runner_up = runner_up.max(value);
        }
    }
    (best, f64::from(row[best]) - f64::from(runner_up))
}

fn measure(
    reference: &Block,
    actual: &Block,
    split: EvaluationSplit,
) -> Result<QualityMeasurement> {
    ensure!(
        reference.phase == actual.phase
            && reference.context == actual.context
            && reference.width == actual.width
            && reference.targets == actual.targets
            && reference.dtype == actual.dtype
            && reference.logits.len() == actual.logits.len(),
        "mismatched teacher-forced history, shape or dtype"
    );
    let n = actual.targets.len();
    ensure!(
        n > 0 && actual.logits.len().is_multiple_of(n) && actual.logits.len() / n > 1,
        "missing logits or malformed vocabulary"
    );
    let vocab = actual.logits.len() / n;
    let mut m = QualityMeasurement {
        split,
        context_tokens: actual.context,
        forward_tokens: actual.width,
        scored_tokens: n as u64,
        nll_sum: 0.,
        non_finite: 0,
        decided_margin: DECIDED_MARGIN,
        decided_positions: 0,
        decided_flips: 0,
        max_flip_margin: 0.,
        logit_error_p99: 0.,
        logit_error_max: 0.,
    };
    let mut errors = Vec::with_capacity(actual.logits.len());
    for ((r, a), &target) in reference
        .logits
        .chunks_exact(vocab)
        .zip(actual.logits.chunks_exact(vocab))
        .zip(&actual.targets)
    {
        ensure!((target as usize) < vocab, "token outside logits vocabulary");
        let bad = a.iter().filter(|v| !v.is_finite()).count();
        m.non_finite += bad as u64;
        if bad > 0 {
            continue;
        }
        let (winner, _) = top_two(a);
        let max = f64::from(a[winner]);
        let normalizer = a.iter().map(|&x| (f64::from(x) - max).exp()).sum::<f64>();
        let loss = (max - f64::from(a[target as usize])) + normalizer.ln();
        if !loss.is_finite() {
            m.non_finite += 1;
            continue;
        }
        m.nll_sum += loss;
        if !r.iter().all(|v| v.is_finite()) {
            continue;
        }
        let (expected, gap) = top_two(r);
        if gap >= DECIDED_MARGIN {
            m.decided_positions += 1;
            if winner != expected {
                m.decided_flips += 1;
            }
        }
        if winner != expected {
            m.max_flip_margin = m.max_flip_margin.max(gap);
        }
        for (&x, &y) in r.iter().zip(a) {
            let error = (f64::from(x) - f64::from(y)).abs();
            m.logit_error_max = m.logit_error_max.max(error);
            errors.push(error);
        }
    }
    if !errors.is_empty() {
        let index = (errors.len() * 99).div_ceil(100) - 1;
        m.logit_error_p99 = *errors.select_nth_unstable_by(index, f64::total_cmp).1;
    }
    Ok(m)
}

pub(super) fn compare(
    reference: &[Block],
    actual: &[Block],
    split: EvaluationSplit,
) -> Result<Vec<QualityMeasurement>> {
    ensure!(
        !reference.is_empty() && reference.len() == actual.len(),
        "incomplete paired evidence"
    );
    reference
        .iter()
        .zip(actual)
        .map(|(a, b)| measure(a, b, split))
        .collect()
}

/// Compute the ratio from summed token losses, never the average of
/// per-forward PPLs. Each shape must have a matching control.
pub(super) fn relative(
    actual: &[QualityMeasurement],
    reference: &[QualityMeasurement],
) -> Option<f64> {
    if actual.is_empty() || actual.len() != reference.len() {
        return None;
    }
    let mut tokens = 0u64;
    let mut loss = 0.;
    for (a, b) in actual.iter().zip(reference) {
        if a.split != b.split
            || a.context_tokens != b.context_tokens
            || a.forward_tokens != b.forward_tokens
            || a.non_finite != 0
            || b.non_finite != 0
            || a.scored_tokens == 0
            || a.scored_tokens != b.scored_tokens
        {
            return None;
        }
        tokens = tokens.checked_add(a.scored_tokens)?;
        loss += a.nll_sum - b.nll_sum;
    }
    Some((loss / tokens as f64).exp_m1()).filter(|x| x.is_finite())
}

pub(super) fn reject(result: &QualityResult) -> Option<Rejection> {
    let reject = |reason, detail| Some(Rejection { reason, detail });
    let controls = [
        &result.reference,
        &result.repeat,
        &result.unchanged_default,
        &result.candidate,
    ];
    if controls
        .iter()
        .flat_map(|arm| arm.iter())
        .any(|m| m.non_finite > 0 || !m.nll_sum.is_finite())
    {
        return reject(
            RejectionReason::NonFinite,
            "non-finite control or candidate logits/loss".into(),
        );
    }
    if result.repeat.iter().any(|m| m.logit_error_max != 0.) {
        return reject(
            RejectionReason::TrialFailed,
            "forced W4A16 failed exact repeatability".into(),
        );
    }
    let decided = result
        .candidate
        .iter()
        .map(|m| m.decided_positions)
        .sum::<u64>();
    if decided < MIN_DECIDED
        || result.ppl_increase.is_none()
        || result.ppl_increase_over_default.is_none()
    {
        return reject(
            RejectionReason::InsufficientCoverage,
            format!("need paired finite PPL and {MIN_DECIDED} decided positions, saw {decided}"),
        );
    }
    let increase = result.ppl_increase?;
    let flips = result
        .candidate
        .iter()
        .map(|m| m.decided_flips)
        .sum::<u64>();
    if flips > result.max_decided_flips || !result.budget.admits_ppl_increase(increase) {
        return reject(
            RejectionReason::OverQualityBudget,
            format!(
                "PPL increase {increase:.6} (limit {:.6}), {flips}/{decided} decided flips (limit {})",
                result.budget.max_ppl_increase(),
                result.max_decided_flips
            ),
        );
    }
    None
}
