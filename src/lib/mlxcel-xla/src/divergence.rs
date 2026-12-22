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

//! Is a token that differs from a reference a near-tie or a real gap?
//! (issue #4248)
//!
//! A greedy stream leaves a reference as soon as two almost equal logits swap
//! places, which a different kernel or precision is enough to cause. A token
//! mismatch is therefore not a defect by itself, and the reference can be the
//! side that is wrong. The epic #566 divergences were settled by looking at
//! the logits of the diverging step: a near-tie keeps the same two candidates
//! on top and only swaps their order, while a real numeric gap changes which
//! candidates are there.

/// Largest logit difference between the two candidates of a near-tie.
///
/// An f16 logit between 16 and 32 has a spacing of 1/64 (0.016), so this
/// allows about three rounding steps of the GPU default precision. Greedy
/// decoding that is wrong for another reason shows margins of whole logits.
pub const DEFAULT_NEAR_TIE_MARGIN: f32 = 0.05;

/// How many candidates a report lists per side.
pub const REPORTED_CANDIDATES: usize = 5;

/// How this backend's logits rank a token that differs from the reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DivergenceKind {
    /// Both tokens are this backend's top two, closer than the margin.
    NearTie,
    /// Anything else. It needs an explanation, not necessarily a fix here.
    Gap,
}

impl std::fmt::Display for DivergenceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NearTie => "near-tie",
            Self::Gap => "gap",
        })
    }
}

/// One judged divergence.
#[derive(Clone, Debug, PartialEq)]
pub struct Divergence {
    pub kind: DivergenceKind,
    /// This backend's top logit minus the logit of the lower ranked of the two
    /// tokens. NaN when either logit is NaN.
    pub margin: f32,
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

/// Judge a step where this backend chose `got` and the reference `reference`,
/// from this backend's `logits` at that step.
///
/// `got` is checked against the logits too: when the token the backend chose
/// is not one of the two best here, the step is a gap, whatever the reference
/// says.
///
/// # Errors
///
/// Refuses a token outside the vocabulary.
pub fn judge_divergence(
    logits: &[f32],
    got: i32,
    reference: i32,
    near_tie_margin: f32,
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
    let (got_logit, reference_logit) = (logit(got)?, logit(reference)?);
    let candidates = top_candidates(logits, REPORTED_CANDIDATES);
    let margin = if got_logit.is_nan() || reference_logit.is_nan() {
        f32::NAN
    } else {
        candidates[0].1 - got_logit.min(reference_logit)
    };
    let on_top = |token| candidates.iter().take(2).any(|&(top, _)| top == token);
    let kind = if on_top(got) && on_top(reference) && margin < near_tie_margin {
        DivergenceKind::NearTie
    } else {
        DivergenceKind::Gap
    };
    Ok(Divergence {
        kind,
        margin,
        candidates,
    })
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
