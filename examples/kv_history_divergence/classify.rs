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

//! Per-element comparator for the two history arms (issue #4121).
//!
//! The rules are the ones in `docs/notes/kv-contents-reproducer-spec.md`, "The
//! comparator", plus one origin-layer rule: a run is `equal` when no element
//! differs, `corrupted` when any rule below fails, and `rounding-equivalent`
//! otherwise.
//!
//! - `ulp_span <= ULP_BOUND` for every element of every layer and side.
//! - `ulp_span <= ORIGIN_ULP_BOUND` in layer 0, whose K and V are computed
//!   from the token embeddings alone, so the two arms feed it identical
//!   inputs and any difference there is the write path's own arithmetic.
//! - `n_clipped == 0`.
//! - `max_abs_delta` does not grow with position (see [`growth`]).
//! - The same positions are written in both arms: every row that holds data
//!   in one arm holds data in the other, and the context positions, which
//!   both arms write with the same prefill forward, are byte-identical.
//!
//! `ulp_span` is `|a - b|` divided by the storage step at a reference
//! magnitude, chosen by [`Scale`]. The element's own magnitude is not used: a
//! near-zero element, or one whose sign changes, reports thousands of its own
//! steps for a change attention cannot see. The bound is calibrated in
//! `docs/notes/kv-contents-reproducer-spec.md` ("ULP_BOUND calibration"), which also
//! records why [`SCALE`] is the channel and not the row.

use anyhow::Result;

use crate::format::Format;

/// Largest `ulp_span` a rounding-equivalent run may show in any layer: the
/// smallest power of two at least twice the largest span of the calibration
/// runs (115 on GB10), checked to stay below the smallest span of the
/// row-shift control (466). At the channel
/// scale one bf16 step is 1/128 to 1/256 of the channel's magnitude, so 256
/// steps is a delta of one to two times that magnitude: this rejects a row
/// written with another position's values, not a small error. Finer
/// write-path errors are left to the layer 0 bound and the position rules.
/// On Metal (M3 Ultra) the calibration runs reach 147, so the rule admits no
/// power of two below the shift control (464) and this shared value is kept;
/// no Metal verdict depends on it (#4143).
pub const ULP_BOUND: f32 = 256.0;

/// Largest `ulp_span` a rounding-equivalent run may show in layer 0: twice
/// the largest layer 0 span of the calibration runs (4.0 on GB10, from the
/// quantized projection's kernel switch at 8 rows; the same 4.0 on M3 Ultra
/// Metal, where that switch comes at 18 rows).
pub const ORIGIN_ULP_BOUND: f32 = 8.0;

/// The reference magnitude `ulp_span` divides by.
pub const SCALE: Scale = Scale::Channel;

/// Kendall tau-b of `(position, max_abs_delta)` at or above which the
/// position series counts as rising.
pub const GROWTH_TAU: f64 = 0.5;

/// The last quarter's mean `max_abs_delta` over the first quarter's, at or
/// above which a rising series counts as growth.
pub const GROWTH_RATIO: f64 = 2.0;

/// Which magnitude one storage step of `ulp_span` is measured at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// The largest `|x|` over `head_dim` at that `(layer, side, head,
    /// position)`, in either arm: the per-token grid int8 storage uses.
    Row,
    /// The largest `|x|` over every position at that `(layer, side, head,
    /// head_dim index)`, in either arm. Qwen3's K carries outlier channels
    /// (up to 494 against single digits elsewhere), so a row scale makes one
    /// step 2.0 for every element of a row that holds one.
    Channel,
}

impl Scale {
    pub fn name(self) -> &'static str {
        match self {
            Self::Row => "row",
            Self::Channel => "channel",
        }
    }
}

/// Number of log2 buckets in a `ulp_span` histogram: bucket 0 holds spans
/// up to 1/2, bucket `i` holds `(2^(i-2), 2^(i-1)]`, the last everything
/// above.
const BUCKETS: usize = 24;

fn bucket(span: f32) -> usize {
    if span <= 0.5 {
        return 0;
    }
    ((span.log2().ceil() as i64 + 1).clamp(1, BUCKETS as i64 - 1)) as usize
}

/// Upper edge of bucket `i`, the value a percentile read from it reports.
fn bucket_edge(i: usize) -> f32 {
    2f32.powi(i as i32 - 1)
}

/// What one side (K or V) of one layer showed.
#[derive(Debug, Clone, Default)]
pub struct SideStats {
    pub elems: usize,
    pub diff_elems: usize,
    pub max_ulp: f32,
    pub max_abs: f32,
    /// First sequence position with any differing element.
    pub first_diff_pos: Option<usize>,
    hist: [usize; BUCKETS],
}

impl SideStats {
    /// The `q`-quantile of `ulp_span` over the differing elements, as the
    /// upper edge of its histogram bucket; 0 when nothing differs.
    pub fn ulp_quantile(&self, q: f64) -> f32 {
        let total: usize = self.hist.iter().sum();
        if total == 0 {
            return 0.0;
        }
        let rank = ((q * total as f64).ceil() as usize).clamp(1, total);
        let mut seen = 0;
        for (i, &n) in self.hist.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return bucket_edge(i).min(self.max_ulp);
            }
        }
        self.max_ulp
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Equal,
    RoundingEquivalent,
    Corrupted,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Self::Equal => "equal",
            Self::RoundingEquivalent => "rounding-equivalent",
            Self::Corrupted => "corrupted",
        }
    }
}

/// Everything the classification rests on, kept so the verdict line can
/// carry its own evidence.
#[derive(Debug, Clone)]
pub struct Report {
    pub class: Class,
    pub scale: Scale,
    pub reasons: Vec<String>,
    pub layers: Vec<[SideStats; 2]>,
    pub max_ulp: f32,
    pub n_clipped: usize,
    /// Rows holding data in one arm and only zero bytes in the other.
    pub holes: usize,
    /// Differing elements at context positions (written by one shared prefill).
    pub prefix_diff_elems: usize,
    pub growth_tau: f64,
    pub growth_ratio: f64,
}

/// One layer's K and V in both arms and their shared `[B, H, T, D]` shape.
pub type LayerPair<'a> = ([&'a [u8]; 2], [&'a [u8]; 2], &'a [i32]);

/// Compare K and V of every layer between the plain arm `a` and the block arm
/// `b`. `context` is the number of leading positions both arms wrote with the
/// same prefill forward. Layers unreadable in both arms are `None`; the caller
/// rejects one-sided layers.
pub fn compare(
    layers: &[Option<LayerPair<'_>>],
    format: Format,
    context: usize,
    scale: Scale,
) -> Result<Report> {
    let mut out = Vec::with_capacity(layers.len());
    let mut per_pos: Vec<f32> = Vec::new();
    let (mut n_clipped, mut holes, mut prefix_diff) = (0usize, 0usize, 0usize);
    let eb = format.elem_bytes();
    for (li, layer) in layers.iter().enumerate() {
        let mut sides: [SideStats; 2] = Default::default();
        let Some((a, b, shape)) = layer else {
            out.push(sides);
            continue;
        };
        anyhow::ensure!(
            shape.len() == 4,
            "layer {li}: KV rank {} is not 4",
            shape.len()
        );
        let [batch, heads, len, dim] = [shape[0], shape[1], shape[2], shape[3]].map(|d| d as usize);
        if per_pos.len() < len {
            per_pos.resize(len, 0.0);
        }
        for (side, stats) in sides.iter_mut().enumerate() {
            let (x, y) = (a[side], b[side]);
            anyhow::ensure!(
                x.len() == batch * heads * len * dim * eb && y.len() == x.len(),
                "layer {li}: KV byte length {} / {} does not match shape {shape:?}",
                x.len(),
                y.len()
            );
            let both = |i: usize| (format.decode(x, i), format.decode(y, i));
            // Per (batch, head, head_dim index): the largest magnitude over
            // every position, for the channel scale.
            let mut channel = vec![0f32; batch * heads * dim];
            if scale == Scale::Channel {
                for row in 0..batch * heads * len {
                    let base = (row / len) * dim;
                    for d in 0..dim {
                        let (vx, vy) = both(row * dim + d);
                        let c = &mut channel[base + d];
                        *c = c.max(vx.abs()).max(vy.abs());
                    }
                }
            }
            for row in 0..batch * heads * len {
                let pos = row % len;
                let span = row * dim * eb..(row + 1) * dim * eb;
                let (rx, ry) = (&x[span.clone()], &y[span]);
                stats.elems += dim;
                if rx == ry {
                    n_clipped += (0..dim)
                        .filter(|&d| format.saturated(format.decode(rx, d)))
                        .count();
                    continue;
                }
                if rx.iter().all(|&v| v == 0) != ry.iter().all(|&v| v == 0) {
                    holes += 1;
                }
                let row_max = (0..dim)
                    .map(|d| format.decode(rx, d).abs().max(format.decode(ry, d).abs()))
                    .fold(0f32, f32::max);
                for d in 0..dim {
                    let (vx, vy) = (format.decode(rx, d), format.decode(ry, d));
                    if format.saturated(vx) || format.saturated(vy) {
                        n_clipped += 1;
                    }
                    if rx[d * eb..(d + 1) * eb] == ry[d * eb..(d + 1) * eb] {
                        continue;
                    }
                    let reference = match scale {
                        Scale::Row => row_max,
                        Scale::Channel => channel[(row / len) * dim + d],
                    };
                    let delta = (vx - vy).abs();
                    let ulp = if delta.is_finite() {
                        delta / format.step(reference)
                    } else {
                        f32::INFINITY
                    };
                    stats.diff_elems += 1;
                    stats.max_ulp = stats.max_ulp.max(ulp);
                    stats.max_abs = stats.max_abs.max(delta);
                    stats.hist[bucket(ulp)] += 1;
                    stats.first_diff_pos = Some(stats.first_diff_pos.map_or(pos, |p| p.min(pos)));
                    per_pos[pos] = per_pos[pos].max(delta);
                    if pos < context {
                        prefix_diff += 1;
                    }
                }
            }
        }
        out.push(sides);
    }

    let max_ulp = out
        .iter()
        .flat_map(|s| s.iter().map(|x| x.max_ulp))
        .fold(0f32, f32::max);
    let origin_ulp = out.first().map_or(0.0, |s| s[0].max_ulp.max(s[1].max_ulp));
    let any_diff = out.iter().any(|s| s.iter().any(|x| x.diff_elems > 0));
    let history = per_pos.get(context.min(per_pos.len())..).unwrap_or(&[]);
    let (growth_tau, growth_ratio) = growth(history);

    let mut reasons = Vec::new();
    if max_ulp > ULP_BOUND {
        reasons.push(format!("ulp_span {max_ulp:.1} > ULP_BOUND {ULP_BOUND}"));
    }
    if origin_ulp > ORIGIN_ULP_BOUND {
        reasons.push(format!(
            "layer 0 ulp_span {origin_ulp:.1} > ORIGIN_ULP_BOUND {ORIGIN_ULP_BOUND}"
        ));
    }
    if n_clipped > 0 {
        reasons.push(format!("n_clipped {n_clipped}"));
    }
    if growth_tau >= GROWTH_TAU && growth_ratio >= GROWTH_RATIO {
        reasons.push(format!(
            "max_abs_delta grows with position (tau {growth_tau:.3}, ratio {growth_ratio:.2})"
        ));
    }
    if holes > 0 {
        reasons.push(format!("{holes} rows written in one arm only"));
    }
    if prefix_diff > 0 {
        reasons.push(format!("{prefix_diff} context elements differ"));
    }
    let class = if !reasons.is_empty() {
        Class::Corrupted
    } else if any_diff {
        Class::RoundingEquivalent
    } else {
        Class::Equal
    };
    Ok(Report {
        class,
        scale,
        reasons,
        layers: out,
        max_ulp,
        n_clipped,
        holes,
        prefix_diff_elems: prefix_diff,
        growth_tau,
        growth_ratio,
    })
}

/// Kendall tau-b between position and `series`, and the mean of the last
/// quarter over the mean of the first. Both are needed: tau alone calls a
/// rise from 1.0 to 1.01 growth, the ratio alone a single late outlier.
/// A first quarter of exact zeros against a non-zero last quarter is an
/// infinite ratio, which is growth if tau agrees. Fewer than 8 positions
/// cannot show a trend and report `(0, 1)`.
pub fn growth(series: &[f32]) -> (f64, f64) {
    let n = series.len();
    if n < 8 {
        return (0.0, 1.0);
    }
    let (mut concordant, mut discordant, mut ties) = (0i64, 0i64, 0i64);
    for i in 0..n {
        for j in i + 1..n {
            let d = f64::from(series[j]) - f64::from(series[i]);
            if d > 0.0 {
                concordant += 1;
            } else if d < 0.0 {
                discordant += 1;
            } else {
                ties += 1;
            }
        }
    }
    let pairs = (n * (n - 1) / 2) as i64;
    let denom = ((pairs as f64) * ((pairs - ties) as f64)).sqrt();
    let tau = if denom > 0.0 {
        (concordant - discordant) as f64 / denom
    } else {
        0.0
    };
    let quarter = n / 4;
    let mean = |s: &[f32]| s.iter().map(|&v| f64::from(v)).sum::<f64>() / s.len() as f64;
    let (first, last) = (mean(&series[..quarter]), mean(&series[n - quarter..]));
    let ratio = if first > 0.0 {
        last / first
    } else if last > 0.0 {
        f64::INFINITY
    } else {
        1.0
    };
    (tau, ratio)
}

impl Report {
    /// Largest `ulp_span` in layer 0.
    pub fn origin_ulp(&self) -> f32 {
        self.layers
            .first()
            .map_or(0.0, |s| s[0].max_ulp.max(s[1].max_ulp))
    }

    fn reasons_text(&self) -> String {
        if self.reasons.is_empty() {
            "-".to_owned()
        } else {
            self.reasons.join("; ")
        }
    }

    /// The fields every verdict line carries, after its label.
    fn fields(&self) -> String {
        format!(
            "{}\tscale\t{}\tulp_bound\t{ULP_BOUND}\tmax_ulp_span\t{:.3}\t\
             origin_ulp_bound\t{ORIGIN_ULP_BOUND}\tlayer0_max_ulp_span\t{:.3}\t\
             n_clipped\t{}\tholes\t{}\tcontext_diff_elems\t{}\tgrowth_tau\t{:.4}\t\
             growth_ratio\t{:.4}\treasons\t{}",
            self.class.name(),
            self.scale.name(),
            self.max_ulp,
            self.origin_ulp(),
            self.n_clipped,
            self.holes,
            self.prefix_diff_elems,
            self.growth_tau,
            self.growth_ratio,
            self.reasons_text(),
        )
    }
}

/// Print the per-layer evidence and the run's one classification line.
pub fn print(report: &Report, format: Format, width: i32, backend: &str) {
    println!(
        "# layer_columns\tlayer\tside\tdiff_elems\telems\tmax_abs\tmax_ulp\t\
         ulp_p50\tulp_p99\tulp_p999\tfirst_diff_pos"
    );
    for (li, sides) in report.layers.iter().enumerate() {
        for (name, s) in ["k", "v"].iter().zip(sides) {
            println!(
                "# layer\t{li}\t{name}\t{}\t{}\t{:.6}\t{:.3}\t{}\t{}\t{}\t{}",
                s.diff_elems,
                s.elems,
                s.max_abs,
                s.max_ulp,
                s.ulp_quantile(0.5),
                s.ulp_quantile(0.99),
                s.ulp_quantile(0.999),
                s.first_diff_pos.map_or("-".to_owned(), |p| p.to_string()),
            );
        }
    }
    println!(
        "# classification\twidth\t{width}\tbackend\t{backend}\tkv_dtype\t{}\tclass\t{}",
        format.name(),
        report.fields(),
    );
}

/// One control comparison: `label` names what was compared with what.
pub fn print_control(label: &str, report: &Report) {
    println!("# control\t{label}\tclass\t{}", report.fields());
}

#[cfg(test)]
#[path = "classify_tests.rs"]
mod tests;
