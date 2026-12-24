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

//! The run's verdict (issue #4121): the classification of the longest
//! history, and the controls that show what the comparator can tell apart.
//!
//! - `plain-vs-plain-repeat`: the plain arm against its own repeat. It is
//!   the run-to-run floor, and `equal` unless the backend is not
//!   reproducible (on GB10, one-row decode SDPA past 256 cache positions
//!   without `MLXCEL_SDPA_DETERMINISTIC=1`).
//! - `plain-vs-block-<scale>`: the classified comparison under the scale the
//!   rules do not use, for the calibration record.
//! - `plain-vs-block-shifted` and `-shifted-layers1+`: the block arm with
//!   every history row written one position late, in all layers and in
//!   layers 1 and up only. The second shows that the bound over the deep
//!   layers rejects it without the layer 0 rule. Both must classify as
//!   `corrupted`: [`finish`] fails otherwise, because a comparator that
//!   accepts misplaced rows cannot vouch for the run.

use anyhow::Result;

use crate::LayerKv;
use crate::classify::{self, Class, LayerPair, Report, SCALE, Scale};
use crate::format::{Format, shift_rows};

fn pairs<'a>(a: &'a [Option<LayerKv>], b: &'a [Option<LayerKv>]) -> Vec<Option<LayerPair<'a>>> {
    a.iter()
        .zip(b)
        .map(|(x, y)| match (x, y) {
            (Some((kx, vx, _)), Some((ky, vy, _))) => Some((
                [kx.0.as_slice(), vx.0.as_slice()],
                [ky.0.as_slice(), vy.0.as_slice()],
                kx.1.as_slice(),
            )),
            _ => None,
        })
        .collect()
}

/// `layers` with every row from `from` on shifted one position late, in the
/// layers at or past `first_layer`.
fn shifted(
    layers: &[Option<LayerKv>],
    format: Format,
    from: usize,
    first_layer: usize,
) -> Vec<Option<LayerKv>> {
    layers
        .iter()
        .enumerate()
        .map(|(li, layer)| {
            layer.as_ref().map(|((k, ks), (v, vs), dt)| {
                if li < first_layer {
                    return ((k.clone(), ks.clone()), (v.clone(), vs.clone()), *dt);
                }
                (
                    (shift_rows(k, ks, format, from), ks.clone()),
                    (shift_rows(v, vs, format, from), vs.clone()),
                    *dt,
                )
            })
        })
        .collect()
}

/// What [`finish`] was given about the run.
pub struct Run<'a> {
    pub plain: &'a [Option<LayerKv>],
    pub block: &'a [Option<LayerKv>],
    pub repeat: &'a [Option<LayerKv>],
    pub format: Format,
    pub context: usize,
    pub width: i32,
    pub backend: &'a str,
    /// Whether the plain arm reproduced its own KV and logits at every
    /// position.
    pub reproducible: bool,
}

/// Print the classification and the controls; returns the classification,
/// or `None` when the plain arm did not reproduce itself, in which case no
/// plain-versus-block verdict is meaningful. Fails when a shifted control is
/// not `corrupted`.
pub fn finish(run: &Run<'_>) -> Result<Option<Class>> {
    let compare = |a: &[Option<LayerKv>], b: &[Option<LayerKv>], scale| -> Result<Report> {
        classify::compare(&pairs(a, b), run.format, run.context, scale)
    };
    let report = compare(run.plain, run.block, SCALE)?;
    let verdict = if run.reproducible {
        classify::print(&report, run.format, run.width, run.backend);
        Some(report.class)
    } else {
        println!(
            "# classification\twidth\t{}\tbackend\t{}\tkv_dtype\t{}\tclass\tunreliable\t\
             reasons\tthe plain arm did not reproduce its own KV and logits; see the \
             plain-vs-plain-repeat control",
            run.width,
            run.backend,
            run.format.name()
        );
        None
    };
    classify::print_control(
        "plain-vs-plain-repeat",
        &compare(run.plain, run.repeat, SCALE)?,
    );
    let other = match SCALE {
        Scale::Row => Scale::Channel,
        Scale::Channel => Scale::Row,
    };
    classify::print_control(
        &format!("plain-vs-block-{}", other.name()),
        &compare(run.plain, run.block, other)?,
    );
    for (label, first_layer) in [
        ("plain-vs-block-shifted", 0),
        ("plain-vs-block-shifted-layers1+", 1),
    ] {
        if first_layer >= run.block.len() {
            continue;
        }
        let late = shifted(run.block, run.format, run.context, first_layer);
        let control = compare(run.plain, &late, SCALE)?;
        classify::print_control(label, &control);
        anyhow::ensure!(
            control.class == Class::Corrupted,
            "positive control failed: {label} is {}, so the comparator cannot tell \
             misplaced rows from rounding on this run",
            control.class.name()
        );
    }
    Ok(verdict)
}

#[cfg(test)]
#[path = "verdict_tests.rs"]
mod tests;
