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

//! Offline HIP quantized matmul cells. Reuse the kernel tuner's eager launch,
//! warm-up, interleaved timing, sample budget and dispersion guard.

use super::*;
use crate::autotune::rocm_qmm::{QmmProfile, Route, Shape};
use crate::memory;

/// Error of one route's BF16 product against the exact float32 product of the
/// same activations and dequantized weights.
#[derive(Clone, Copy, Debug)]
struct Accuracy {
    max_err: f32,
    relative_rms: f32,
}

impl Accuracy {
    fn finite(self) -> bool {
        self.max_err.is_finite() && self.relative_rms.is_finite()
    }
}

/// A route that changes the numbers is admitted only when it is at least as
/// accurate as the rule against the exact product, up to BF16 rounding noise:
/// every route rounds its output to BF16, and on Qwen3-8B the rule itself
/// switches from QMV (relative RMS 2.2e-3) to WMMA (1.7e-3) between 8 and 9
/// rows. The slack covers that difference and nothing larger.
fn admitted(candidate: Accuracy, rule: Accuracy, bitwise: bool, numeric: bool) -> bool {
    candidate.finite()
        && rule.finite()
        && (bitwise
            || (numeric
                && candidate.relative_rms <= rule.relative_rms * 1.5
                && candidate.max_err <= rule.max_err * 2.))
}

fn rms(a: &MlxArray) -> f32 {
    ffi::item_f32(&ffi::sqrt(&ffi::mean_all(&ffi::square(a))))
}

fn benchmark(s: Shape, routes: &[Route], numeric: bool, cfg: ProfileConfig) -> Option<Route> {
    let mode = if s.group == 16 { "nvfp4" } else { "affine" };
    let x = random_bf16(&[s.m, s.k], 78);
    let wf = random_bf16(&[s.n, s.k], 31);
    let wf = ffi::multiply(&wf, &ffi::full_f32(&[1], 0.02, dtype::BFLOAT16));
    let q = ffi::quantize_weights_with_mode(&wf, s.group, 4, mode);
    let w = ffi::quantized_weights_w(&q);
    let scales = ffi::quantized_weights_scales(&q);
    let bias = ffi::quantized_weights_has_biases(&q).then(|| ffi::quantized_weights_biases(&q));
    if bias.is_some() != (s.group != 16) {
        return None;
    }
    let product = || {
        let b = bias
            .as_ref()
            .map_or(std::ptr::null(), |v| &**v as *const MlxArray);
        // SAFETY: all arrays live through the call, and b is null or a live bias.
        unsafe { ffi::quantized_matmul(&x, &w, &scales, b, true, s.group, 4, mode) }
    };
    let launch = || Some(vec![product()]);
    let route = |t: &Tactic| {
        routes
            .iter()
            .copied()
            .find(|r| Some(*r as i64) == t.param(0))
    };
    let apply = |t: &Tactic| {
        assert!(s.publish(route(t)));
    };
    let default = Tactic::new("rule", vec![0]);
    let control = Tactic::new("control", vec![0]);
    let mut kept = vec![default.clone(), control.clone()];
    apply(&default);
    let rule_out = ffi::astype(&product(), dtype::FLOAT32);
    let b = bias
        .as_ref()
        .map_or(std::ptr::null(), |v| &**v as *const MlxArray);
    // SAFETY: the arrays live through the call, and b is null or a live bias.
    let dense = unsafe { ffi::dequantize(&w, &scales, b, s.group, 4, mode) };
    let exact = ffi::matmul(
        &ffi::astype(&x, dtype::FLOAT32),
        &ffi::transpose(&ffi::astype(&dense, dtype::FLOAT32)),
    );
    let scale = rms(&exact);
    if !scale.is_finite() || scale <= 0. {
        return None;
    }
    let accuracy = |out: &MlxArray| {
        let delta = ffi::subtract(out, &exact);
        Accuracy {
            max_err: ffi::item_f32(&ffi::max_all(&ffi::abs(&delta))),
            relative_rms: rms(&delta) / scale,
        }
    };
    let rule = accuracy(&rule_out);
    let peak_limit = (crate::hardware::get_hardware().device_memory_bytes / 16).min(1 << 30);
    for &r in routes {
        let t = Tactic::new(format!("{r:?}"), vec![r as i64]);
        apply(&t);
        let base = memory::active_memory();
        memory::reset_peak_memory();
        let candidate = product();
        crate::eval(&candidate);
        let scratch = memory::peak_memory().saturating_sub(base);
        let candidate = ffi::astype(&candidate, dtype::FLOAT32);
        let bitwise = ffi::item_f32(&ffi::max_all(&ffi::abs(&ffi::subtract(
            &candidate, &rule_out,
        )))) == 0.;
        let got = accuracy(&candidate);
        let ok = scratch <= peak_limit && admitted(got, rule, bitwise, numeric);
        println!(
            "  {s:?} {r:?} vs exact: max_err={} relative_rms={} (rule {} / {}) bitwise={bitwise} extra_peak={scratch} {}",
            got.max_err,
            got.relative_rms,
            rule.max_err,
            rule.relative_rms,
            if ok { "admit" } else { "skip" }
        );
        if ok {
            kept.push(t);
        }
    }
    apply(&default);
    if kept.len() == 2 {
        return None;
    }
    let cell = Cell {
        name: format!("rocm_qmm/{s:?}"),
        bucket: ShapeBucket::from_dims(&[s.m as usize, s.n as usize, s.k as usize]),
        candidates: kept,
        default,
        apply: &apply,
        launch: &launch,
        launches: 1,
        graphs: std::cell::RefCell::new(Vec::new()),
    };
    let pass = || {
        let result = profile(&cell, cfg);
        apply(&cell.default);
        let result = result?;
        for m in &result.measurements {
            println!(
                "  {} {} median={:.2} spread={:.2} us samples={}",
                cell.name,
                m.tactic,
                m.median_us,
                m.spread_us,
                m.reps()
            );
        }
        let again = result.measurements.iter().find(|m| m.tactic == control)?;
        if result.changed
            && result.default_us.is_some()
            && result.best_us < again.median_us * (1. - result.required_improvement)
        {
            route(&result.best)
        } else {
            None
        }
    };
    let first = pass()?;
    (pass() == Some(first)).then_some(first)
}

/// Tune supported cells on the current GPU, keeping only confirmed winners.
pub fn tune(profile: &mut QmmProfile, shapes: &[Shape], numeric: bool, cfg: ProfileConfig) {
    for &s in shapes {
        let routes = profile.candidates(s);
        if routes.len() < 2 {
            println!("  skip {s:?} no alternative route");
            continue;
        }
        if let Some(r) = benchmark(s, &routes, numeric, cfg) {
            println!("  {s:?} confirmed {r:?}");
            profile.cells.push((s, r));
        } else {
            println!("  {s:?} keep the rule");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numeric_admission_is_bounded_by_the_rules_own_accuracy() {
        let acc = |max_err, relative_rms| Accuracy {
            max_err,
            relative_rms,
        };
        let rule = acc(0.03, 1.7e-3);
        // Bitwise-equal routes need no numeric admission.
        assert!(admitted(rule, rule, true, false));
        // A numerics-changing route stays out unless numeric admission is on.
        assert!(!admitted(acc(0.03, 1.7e-3), rule, false, false));
        // QMV at nine rows on Qwen3-8B: 2.2e-3 against the WMMA rule's 1.7e-3.
        assert!(admitted(acc(0.044, 2.2e-3), rule, false, true));
        // More accurate than the rule.
        assert!(admitted(acc(0.03, 1.2e-3), rule, false, true));
        // Clearly less accurate than the rule, in RMS or in the worst element.
        assert!(!admitted(acc(0.03, 2.6e-3), rule, false, true));
        assert!(!admitted(acc(0.07, 1.7e-3), rule, false, true));
        // A route that would have passed the old 1% bound against the rule.
        assert!(!admitted(acc(0.05, 9e-3), rule, false, true));
        assert!(!admitted(acc(f32::NAN, 0.), rule, false, true));
        assert!(!admitted(rule, acc(f32::INFINITY, 0.), true, true));
    }
}
