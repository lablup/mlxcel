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

//! The reveal rules of Nemotron-Labs-Diffusion's block-diffusion samplers.
//!
//! A port of the `threshold is not None` branch of mlx-vlm
//! `LanguageModel.generate_blocks`. Each denoising step scores the masked
//! positions, sorts them by descending confidence (rank `k` from 0) and
//! reveals the ranks its sampler keeps, plus rank 0 so every step makes
//! progress:
//!
//! | Sampler | Keeps rank `k` with confidence `c` |
//! |---|---|
//! | `native` | `c >= threshold` |
//! | `fixed` | `k < limit && c >= threshold` |
//! | `confidence_threshold_ref` | the leading run of `c >= threshold && c >= pos_thr(k)`, then `k < limit` |
//! | `confidence_threshold_bound` | `c >= threshold \|\| (c >= min_threshold && c >= pos_thr(k))`, then `k < limit` when a per-step cap is set |
//! | `cumulative_error` | `cumsum(ln(max(c, 1e-12))) >= ln(max(threshold, 1e-12))`, then `k < limit` |
//!
//! `limit` is the masked count, `min(masked, max(1, num_to_transfer))` for
//! `fixed`, then capped by `max_transfer_per_step`. `pos_thr(k)` is
//! `1 - factor / (k + 2)`, and always passes at rank 0.
//!
//! The reference compares in the confidence dtype, where a bf16 threshold of
//! 0.9 is 0.8984375 and the positional thresholds round too, so
//! [`RevealRule::criteria_device`] runs those comparisons on device, op for
//! op. The integer logic (`k < limit`, the leading run, rank 0) is exact
//! anywhere and runs on the host in [`RevealRule::combine`].
//! [`RevealRule::criteria_host`] is the same arithmetic in f32, for tests.
//!
//! Equal confidences are ranked by ascending block position (a stable
//! descending sort), where the reference takes whatever `mx.argsort` returns.

use mlxcel_core::{MlxArray, dtype};

use super::forward::NldAttention;
use super::sampling::{dtype_min, to_vec_i32};

/// The floor `cumulative_error` clamps confidences and the threshold to
/// before taking the logarithm.
const CONFIDENCE_FLOOR: f32 = 1e-12;

/// A block-diffusion reveal rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NldSampler {
    /// Every position at or above the threshold (the reference default).
    Native,
    /// At most `num_to_transfer` positions per step.
    Fixed,
    /// The leading run that clears the threshold and the positional threshold.
    ConfidenceThresholdRef,
    /// The threshold, or the lower bound together with the positional
    /// threshold.
    ConfidenceThresholdBound,
    /// The leading run whose joint probability stays above the threshold.
    CumulativeError,
}

impl NldSampler {
    /// The canonical names, sorted.
    pub const NAMES: [&'static str; 5] = [
        "confidence_threshold_bound",
        "confidence_threshold_ref",
        "cumulative_error",
        "fixed",
        "native",
    ];

    /// Parse a sampler name or one of the reference's aliases, ignoring case.
    /// `default` is `Ok(None)`: the checkpoint's `default_diffusion_sampler`.
    pub fn parse(name: &str) -> Result<Option<Self>, String> {
        Ok(Some(match name.trim().to_ascii_lowercase().as_str() {
            "default" => return Ok(None),
            "native" | "hf" | "upstream" | "confidence_threshold" | "threshold" => Self::Native,
            "fixed" => Self::Fixed,
            "confidence_threshold_ref" | "threshold_ref" | "ref" => Self::ConfidenceThresholdRef,
            "confidence_threshold_bound" | "optimized" | "threshold_bound" | "bound" => {
                Self::ConfidenceThresholdBound
            }
            "cumulative_error" | "cumulative" => Self::CumulativeError,
            other => {
                return Err(format!(
                    "unsupported Nemotron-Labs-Diffusion sampler {other:?}; expected one of {:?}",
                    Self::NAMES
                ));
            }
        }))
    }

    /// The canonical name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Fixed => "fixed",
            Self::ConfidenceThresholdRef => "confidence_threshold_ref",
            Self::ConfidenceThresholdBound => "confidence_threshold_bound",
            Self::CumulativeError => "cumulative_error",
        }
    }

    /// The attention every forward of a generation with this sampler uses.
    /// The reference switches its f32 eager attention on for `native` only.
    pub fn attention(self) -> NldAttention {
        match self {
            Self::Native => NldAttention::Eager,
            _ => NldAttention::Fast,
        }
    }
}

/// The comparisons a reveal rule reads, one flag per rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RevealCriteria {
    /// `c >= threshold`.
    pub threshold: Vec<bool>,
    /// `c >= pos_thr(k)`.
    pub positional: Vec<bool>,
    /// `c >= min_threshold`.
    pub lower_bound: Vec<bool>,
    /// `cumsum(ln(max(c, floor))) >= ln(max(threshold, floor))`.
    pub cumulative: Vec<bool>,
}

/// One sampler with its resolved parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RevealRule {
    pub sampler: NldSampler,
    pub threshold: f32,
    pub min_threshold: f32,
    pub scaling_factor: f32,
    pub num_to_transfer: usize,
    /// Already clamped to `[1, block length]`.
    pub max_transfer_per_step: Option<usize>,
}

/// Ranks of `conf` by descending value; equal values keep position order.
pub fn descending_order(conf: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..conf.len()).collect();
    order.sort_by(|&a, &b| conf[b].total_cmp(&conf[a]));
    order
}

impl RevealRule {
    /// The reference's `transfer_limit` for `masked` masked positions.
    pub fn limit(&self, masked: usize) -> usize {
        let limit = match self.sampler {
            NldSampler::Fixed => masked.min(self.num_to_transfer.max(1)),
            _ => masked,
        };
        match self.max_transfer_per_step {
            Some(cap) => limit.min(cap),
            None => limit,
        }
    }

    fn needs(&self) -> (bool, bool, bool, bool) {
        match self.sampler {
            NldSampler::Native | NldSampler::Fixed => (true, false, false, false),
            NldSampler::ConfidenceThresholdRef => (true, true, false, false),
            NldSampler::ConfidenceThresholdBound => (true, true, true, false),
            NldSampler::CumulativeError => (false, false, false, true),
        }
    }

    /// The comparisons over `sorted` (descending confidences) in f32.
    pub fn criteria_host(&self, sorted: &[f32]) -> RevealCriteria {
        let (threshold, positional, lower_bound, cumulative) = self.needs();
        let mut out = RevealCriteria::default();
        if threshold {
            out.threshold = sorted.iter().map(|&c| c >= self.threshold).collect();
        }
        if positional {
            out.positional = sorted
                .iter()
                .enumerate()
                .map(|(k, &c)| k == 0 || c >= 1.0 - self.scaling_factor / (k as f32 + 2.0))
                .collect();
        }
        if lower_bound {
            out.lower_bound = sorted.iter().map(|&c| c >= self.min_threshold).collect();
        }
        if cumulative {
            let cut = self.threshold.max(CONFIDENCE_FLOOR).ln();
            let mut sum = 0.0f32;
            out.cumulative = sorted
                .iter()
                .map(|&c| {
                    sum += c.max(CONFIDENCE_FLOOR).ln();
                    sum >= cut
                })
                .collect();
        }
        out
    }

    /// The comparisons over `sorted` `[n]` (descending confidences) on
    /// device, in its own dtype, as the reference computes them.
    pub(crate) fn criteria_device(&self, sorted: &MlxArray) -> RevealCriteria {
        let (threshold, positional, lower_bound, cumulative) = self.needs();
        let dt = mlxcel_core::array_dtype(sorted);
        let n = mlxcel_core::array_shape(sorted)[0];
        let scalar = |value: f32| mlxcel_core::full_f32(&[], value, dt);
        let flags = |mask: &MlxArray| to_vec_i32(mask).iter().map(|&v| v != 0).collect();
        let mut out = RevealCriteria::default();
        if threshold {
            out.threshold = flags(&mlxcel_core::greater_equal(sorted, &scalar(self.threshold)));
        }
        if positional {
            // `1.0 - factor / (k.astype(dt) + 2.0)`, each step in `dt`.
            let rank = mlxcel_core::arange_i32(0, n, 1);
            let denominator = mlxcel_core::add(&mlxcel_core::astype(&rank, dt), &scalar(2.0));
            let cut = mlxcel_core::subtract(
                &scalar(1.0),
                &mlxcel_core::divide(&scalar(self.scaling_factor), &denominator),
            );
            let first = mlxcel_core::equal(&rank, &mlxcel_core::zeros(&[], dtype::INT32));
            let cut = mlxcel_core::where_cond(&first, &scalar(dtype_min(dt)), &cut);
            out.positional = flags(&mlxcel_core::greater_equal(sorted, &cut));
        }
        if lower_bound {
            out.lower_bound = flags(&mlxcel_core::greater_equal(
                sorted,
                &scalar(self.min_threshold),
            ));
        }
        if cumulative {
            // The running sum stays in `dt`; the right side is an f32 scalar,
            // so the comparison promotes to f32.
            let logs = mlxcel_core::log(&mlxcel_core::maximum(sorted, &scalar(CONFIDENCE_FLOOR)));
            let sum = mlxcel_core::cumsum(&logs, 0, false, true);
            let cut = mlxcel_core::log(&mlxcel_core::full_f32(
                &[],
                self.threshold.max(CONFIDENCE_FLOOR),
                dtype::FLOAT32,
            ));
            out.cumulative = flags(&mlxcel_core::greater_equal(
                &mlxcel_core::astype(&sum, dtype::FLOAT32),
                &cut,
            ));
        }
        out
    }

    /// Which of `n` ranks are revealed, from their comparisons.
    pub fn combine(&self, criteria: &RevealCriteria, n: usize) -> Vec<bool> {
        let limit = self.limit(n);
        let mut keep: Vec<bool> = match self.sampler {
            NldSampler::Native => criteria.threshold.clone(),
            NldSampler::Fixed => (0..n).map(|k| k < limit && criteria.threshold[k]).collect(),
            NldSampler::ConfidenceThresholdRef => {
                let mut run = true;
                (0..n)
                    .map(|k| {
                        run = run && criteria.threshold[k] && criteria.positional[k];
                        run && k < limit
                    })
                    .collect()
            }
            NldSampler::ConfidenceThresholdBound => (0..n)
                .map(|k| {
                    let keep = criteria.threshold[k]
                        || (criteria.lower_bound[k] && criteria.positional[k]);
                    keep && (self.max_transfer_per_step.is_none() || k < limit)
                })
                .collect(),
            NldSampler::CumulativeError => (0..n)
                .map(|k| criteria.cumulative[k] && k < limit)
                .collect(),
        };
        if let Some(first) = keep.first_mut() {
            *first = true;
        }
        keep
    }

    /// Ranks of `sorted` (descending f32 confidences) the rule reveals, by
    /// f32 arithmetic.
    pub fn keep_sorted_host(&self, sorted: &[f32]) -> Vec<bool> {
        self.combine(&self.criteria_host(sorted), sorted.len())
    }

    /// Which masked positions one denoising step reveals. `conf` `[n]` holds
    /// the confidences in position order and `host` the same values read
    /// back. On the forced last step, or with one position left, everything
    /// is revealed.
    pub(crate) fn select(&self, conf: &MlxArray, host: &[f32], force: bool) -> Vec<bool> {
        let n = host.len();
        if force || n <= 1 {
            return vec![true; n];
        }
        let order = descending_order(host);
        let index: Vec<i32> = order.iter().map(|&i| i as i32).collect();
        let index = mlxcel_core::from_slice_i32(&index, &[n as i32]);
        let sorted = mlxcel_core::take(conf, &index, 0);
        let keep = self.combine(&self.criteria_device(&sorted), n);
        let mut out = vec![false; n];
        for (rank, &position) in order.iter().enumerate() {
            out[position] = keep[rank];
        }
        out
    }
}
