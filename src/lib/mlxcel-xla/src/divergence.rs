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

//! Is a token that differs from a reference a near-tie? (issue #4248)
//!
//! A greedy stream leaves a reference as soon as two almost equal logits swap
//! places, which a different kernel or precision is enough to cause. A token
//! mismatch is therefore not a defect by itself, and the reference can be the
//! side that is wrong. The epic #566 divergences were settled by looking at
//! the logits of both sides at the diverging step, and this module applies
//! that as one rule, which `spike/openxla/near_tie_check.py` mirrors:
//!
//! - **near-tie**: both sides have the same two best tokens, those two are the
//!   ones the sides picked, and both margins are below the threshold;
//! - **not judged**: the reference recorded no usable logits for the step;
//! - **needs analysis**: everything else, whichever side turns out wrong.
//!
//! One side's margin is not enough: a defect that lifts a token from six
//! logits behind to level looks like a tie on the side that has the defect.

use serde_json::Value;

/// Largest logit difference between the two candidates of a near-tie.
///
/// An f16 logit between 16 and 32 has a spacing of 1/64 (0.016), so this
/// allows about three rounding steps of the GPU default precision. Greedy
/// decoding that is wrong for another reason shows margins of whole logits.
pub const DEFAULT_NEAR_TIE_MARGIN: f32 = 0.05;

/// How many candidates a report lists per side.
pub const REPORTED_CANDIDATES: usize = 5;

/// Exit status of a gate whose stream equals the reference.
pub const EXIT_EXACT: i32 = 0;
/// Exit status when a divergence needs analysis or could not be judged.
pub const EXIT_NEEDS_ANALYSIS: i32 = 1;
/// Exit status when every divergence is a near-tie.
pub const EXIT_NEAR_TIE: i32 = 3;
/// Exit status when nothing else failed but [`uninformative_reference`] holds.
pub const EXIT_WEAK_REFERENCE: i32 = 4;

/// Mantissa bits of the logits: this backend may run in f16, the reference is
/// fp32.
const OUR_MANTISSA_BITS: i32 = 10;
const REFERENCE_MANTISSA_BITS: i32 = 23;

/// What the logits of both sides say about one diverging step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    NearTie,
    /// Not a statement about which side is wrong.
    NeedsAnalysis,
    NotJudged,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NearTie => "near-tie",
            Self::NeedsAnalysis => "needs analysis",
            Self::NotJudged => "not judged",
        })
    }
}

/// The threshold and the logit cap a divergence is judged with.
#[derive(Clone, Copy, Debug)]
pub struct NearTieRule {
    pub margin: f32,
    /// The model's `cap * tanh(x / cap)` on its final logits. It shrinks
    /// margins, so they are compared with the cap undone.
    pub softcap: Option<f32>,
}

impl NearTieRule {
    fn uncap(&self, logit: f32) -> f32 {
        self.softcap
            .map_or(logit, |cap| cap * (logit / cap).atanh())
    }

    /// Whether one rounding step at `logit` stays below the margin once the
    /// cap is undone. Near the cap, distinct logits round to the same value.
    fn resolves(&self, logit: f32, mantissa_bits: i32) -> bool {
        let Some(cap) = self.softcap else { return true };
        let ratio = logit / cap;
        let slope = 1.0 / (1.0 - ratio * ratio);
        let step = 2f32.powi(logit.abs().max(f32::MIN_POSITIVE).log2().floor() as i32);
        slope > 0.0 && step * 2f32.powi(-mantissa_bits) * slope < self.margin
    }
}

/// One judged divergence.
#[derive(Clone, Debug, PartialEq)]
pub struct Divergence {
    pub verdict: Verdict,
    pub reason: &'static str,
    /// This backend's top logit minus the logit of the lower ranked of the two
    /// tokens, with the cap undone. NaN when it cannot be computed.
    pub margin: f32,
    /// The reference's top-1 minus top-2 logit, with the cap undone.
    pub reference_margin: Option<f32>,
    /// This backend's top [`REPORTED_CANDIDATES`] `(token, logit)`, best first.
    pub candidates: Vec<(i32, f32)>,
}

/// The `count` largest logits as `(token, logit)`, best first; equal logits
/// keep the lower token first, as argmax does. NaN ranks last.
#[must_use]
pub fn top_candidates(logits: &[f32], count: usize) -> Vec<(i32, f32)> {
    let key = |value: f32| {
        if value.is_nan() {
            f32::NEG_INFINITY
        } else {
            value
        }
    };
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| key(logits[b]).total_cmp(&key(logits[a])).then(a.cmp(&b)));
    order
        .into_iter()
        .take(count)
        .map(|token| (token as i32, logits[token]))
        .collect()
}

/// Whether both sides hold the same two best tokens, in either order.
#[must_use]
pub fn same_top_two(ours: &[(i32, f32)], reference: &[(i32, f32)]) -> bool {
    let pair = |side: &[(i32, f32)]| {
        let mut ids: Vec<i32> = side.iter().take(2).map(|&(id, _)| id).collect();
        ids.sort_unstable();
        ids
    };
    ours.len() >= 2 && pair(ours) == pair(reference)
}

fn usable_candidates(side: &[(i32, f32)]) -> bool {
    side.len() >= 2
        && side.iter().all(|(_, value)| value.is_finite())
        && side.is_sorted_by(|a, b| a.1 >= b.1)
}

/// Judge a step where this backend chose `got` and the reference chose
/// `expected`, from this backend's `logits` and the reference's best
/// candidates at that step, best first.
///
/// # Errors
///
/// Refuses a token outside the vocabulary.
pub fn judge_divergence(
    logits: &[f32],
    got: i32,
    expected: i32,
    reference: Option<&[(i32, f32)]>,
    rule: &NearTieRule,
) -> Result<Divergence, String> {
    let logit = |token: i32| {
        usize::try_from(token)
            .ok()
            .and_then(|index| logits.get(index).copied())
            .ok_or_else(|| {
                format!(
                    "token {token} is outside the vocabulary of {}",
                    logits.len()
                )
            })
    };
    let (got_logit, expected_logit) = (logit(got)?, logit(expected)?);
    let candidates = top_candidates(logits, REPORTED_CANDIDATES);
    let has_nan = logits.iter().any(|value| value.is_nan());
    let margin = if has_nan {
        f32::NAN
    } else {
        rule.uncap(candidates[0].1) - rule.uncap(got_logit.min(expected_logit))
    };
    let reference = reference.filter(|side| usable_candidates(side));
    let reference_margin = reference.map(|side| rule.uncap(side[0].1) - rule.uncap(side[1].1));

    let mut picked = [got, expected];
    picked.sort_unstable();
    let (verdict, reason) = match (reference, reference_margin) {
        _ if has_nan => (Verdict::NeedsAnalysis, "XLA logits contain NaN"),
        (Some(side), Some(reference_margin)) => {
            let unresolved = |side: &[(i32, f32)], bits| {
                side.iter()
                    .take(2)
                    .any(|&(_, value)| !rule.resolves(value, bits))
            };
            if !same_top_two(&candidates, side) {
                (
                    Verdict::NeedsAnalysis,
                    "the two sides have different top-2 candidates",
                )
            } else if !same_top_two(&candidates, &picked.map(|token| (token, 0.0))) {
                (
                    Verdict::NeedsAnalysis,
                    "a picked token is not in the top 2 of these logits",
                )
            } else if unresolved(&candidates, OUR_MANTISSA_BITS)
                || unresolved(side, REFERENCE_MANTISSA_BITS)
            {
                (
                    Verdict::NeedsAnalysis,
                    "the logits are too close to the final logit cap to show a tie",
                )
            } else if margin < rule.margin && reference_margin < rule.margin {
                (
                    Verdict::NearTie,
                    "same top-2 candidates, both margins below the threshold",
                )
            } else {
                (
                    Verdict::NeedsAnalysis,
                    "a margin is not below the threshold",
                )
            }
        }
        _ => (
            Verdict::NotJudged,
            "the reference recorded no usable logits for this step",
        ),
    };
    Ok(Divergence {
        verdict,
        reason,
        margin,
        reference_margin,
        candidates,
    })
}

/// A reference stream read from an oracle JSON (`oracle_continuation.py`,
/// `xla_traj_dump`).
#[derive(Clone, Debug)]
pub struct ReferenceStream {
    /// Which program wrote it: `hf`, `xla` or `unrecorded`.
    pub source: String,
    pub prompt: Vec<i32>,
    pub tokens: Vec<i32>,
    /// Best candidates per step, `None` where no usable logits were recorded.
    pub candidates: Vec<Option<Vec<(i32, f32)>>>,
}

impl ReferenceStream {
    /// # Errors
    ///
    /// Names the field that is missing, empty or malformed, or says that the
    /// recorded `token_count` is not the length of `ref_token_ids`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let oracle: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let ids = |key: &str| {
            oracle[key]
                .as_array()
                .and_then(|values| values.iter().map(token_id).collect::<Option<Vec<i32>>>())
                .filter(|ids| !ids.is_empty())
                .ok_or_else(|| format!("oracle {key} is not a non-empty array of token ids"))
        };
        let tokens = ids("ref_token_ids")?;
        if let Some(count) = oracle.get("token_count")
            && count.as_u64() != Some(tokens.len() as u64)
        {
            return Err(format!(
                "oracle token_count is {count}, but ref_token_ids holds {} tokens",
                tokens.len()
            ));
        }
        let step = |key: &str, index: usize| oracle.get(key)?.get(index)?.as_array();
        let candidates = (0..tokens.len())
            .map(|index| {
                let top_ids = step("ref_top5_ids", index)?;
                let logits = step("ref_top5_logits", index)?;
                if top_ids.len() != logits.len() || logits.len() < 2 {
                    return None;
                }
                // An increasing pair can round to a tie in f32.
                let mut previous = f64::INFINITY;
                top_ids
                    .iter()
                    .zip(logits)
                    .map(|(id, logit)| {
                        let value = logit.as_f64()?;
                        if value > previous || !(value as f32).is_finite() {
                            return None;
                        }
                        previous = value;
                        Some((token_id(id)?, value as f32))
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            source: oracle["oracle_kind"]
                .as_str()
                .unwrap_or("unrecorded")
                .to_string(),
            prompt: ids("prompt_ids")?,
            tokens,
            candidates,
        })
    }
}

fn token_id(value: &Value) -> Option<i32> {
    i32::try_from(value.as_i64()?).ok()
}

/// Compare every step of `reference` with a greedy engine and return
/// `(step, token the engine chose)` for each one that differs.
///
/// `generate(input, count)` returns `count` greedy tokens after `input`. After
/// a divergence the engine restarts behind the reference's own token, so one
/// near-tie does not leave the rest of the stream unchecked.
///
/// # Errors
///
/// Says how many steps were compared when `generate` fails or stops early.
pub fn follow_reference(
    reference: &ReferenceStream,
    mut generate: impl FnMut(&[i32], usize) -> Result<Vec<i32>, String>,
) -> Result<Vec<(usize, i32)>, String> {
    let total = reference.tokens.len();
    let mut divergences = Vec::new();
    let mut done = 0;
    while done < total {
        let input = [&reference.prompt, &reference.tokens[..done]].concat();
        let rest = &reference.tokens[done..];
        let got = generate(&input, rest.len())
            .and_then(|got| {
                if got.len() == rest.len() {
                    Ok(got)
                } else {
                    Err(format!(
                        "the engine returned {} of {} tokens",
                        got.len(),
                        rest.len()
                    ))
                }
            })
            .map_err(|error| format!("{error} ({done} of {total} steps compared)"))?;
        match got.iter().zip(rest).position(|(a, b)| a != b) {
            Some(offset) => {
                divergences.push((done + offset, got[offset]));
                done += offset + 1;
            }
            None => done = total,
        }
    }
    Ok(divergences)
}

/// The most steps [`follow_reference`] checked in a row by decoding.
///
/// The first step, and the one behind every divergence, comes from a prefill
/// and is not counted, so restarts shorten the run.
#[must_use]
pub fn longest_decode_run(total: usize, divergences: &[(usize, i32)]) -> usize {
    let mut start = 0;
    let mut longest = 0;
    for end in divergences.iter().map(|&(step, _)| step + 1).chain([total]) {
        longest = longest.max((end - start).saturating_sub(1));
        start = end;
    }
    longest
}

/// Judge the `divergences` of [`follow_reference`].
///
/// `replay(visit)` feeds the reference stream through an engine that returns
/// logits and calls `visit(step, logits)` for every step.
///
/// # Errors
///
/// Propagates a failed replay, and refuses one that skipped a step.
pub fn judge_stream(
    reference: &ReferenceStream,
    divergences: &[(usize, i32)],
    rule: &NearTieRule,
    replay: impl FnOnce(&mut dyn FnMut(usize, &[f32])) -> Result<(), String>,
) -> Result<Vec<Divergence>, String> {
    let mut judged = Vec::new();
    let mut failure = None;
    replay(&mut |step, logits| {
        let Some(&(_, got)) = divergences.iter().find(|&&(at, _)| at == step) else {
            return;
        };
        let candidates = reference.candidates[step].as_deref();
        match judge_divergence(logits, got, reference.tokens[step], candidates, rule) {
            Ok(one) => judged.push(one),
            Err(error) => failure = Some(format!("step {step}: {error}")),
        }
    })?;
    match failure {
        Some(error) => Err(error),
        None if judged.len() != divergences.len() => {
            Err("the replay did not reach every divergence".to_string())
        }
        None => Ok(judged),
    }
}

/// The gate's exit status for the judged divergences of one stream.
#[must_use]
pub fn gate_exit_code(judged: &[Divergence], weak_reference: bool) -> i32 {
    if judged.iter().any(|one| one.verdict != Verdict::NearTie) {
        EXIT_NEEDS_ANALYSIS
    } else if weak_reference {
        EXIT_WEAK_REFERENCE
    } else if judged.is_empty() {
        EXIT_EXACT
    } else {
        EXIT_NEAR_TIE
    }
}

/// Why matching this reference stream would prove little, or `None`.
///
/// A prompt that sends both sides into repeating one word ("France France
/// ...") passes a token-identity gate for almost any graph (issue #4248).
#[must_use]
pub fn uninformative_reference(tokens: &[i32]) -> Option<String> {
    const MIN_TOKENS: usize = 8;
    let distinct = tokens
        .iter()
        .collect::<std::collections::HashSet<_>>()
        .len();
    (tokens.len() >= MIN_TOKENS && distinct * 4 <= tokens.len()).then(|| {
        format!(
            "the reference repeats itself ({distinct} distinct tokens in {}); \
             use a prompt in the checkpoint's chat format",
            tokens.len()
        )
    })
}

#[cfg(test)]
#[path = "divergence_tests.rs"]
mod tests;
