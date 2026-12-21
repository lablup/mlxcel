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

//! The classifier on synthetic KV: each rule must be able to fail.

use super::*;

const HEADS: usize = 2;
const LEN: usize = 32;
const DIM: usize = 8;
const CONTEXT: usize = 8;

fn bf16(x: f32) -> [u8; 2] {
    ((x.to_bits() >> 16) as u16).to_le_bytes()
}

/// A `[1, HEADS, LEN, DIM]` bf16 tensor whose element at `(h, t, d)` is
/// `value(h, t, d)`.
fn tensor(value: impl Fn(usize, usize, usize) -> f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADS * LEN * DIM * 2);
    for h in 0..HEADS {
        for t in 0..LEN {
            for d in 0..DIM {
                out.extend(bf16(value(h, t, d)));
            }
        }
    }
    out
}

fn base(h: usize, t: usize, d: usize) -> f32 {
    1.0 + ((h * 7 + t * 3 + d) % 11) as f32 / 16.0
}

const SHAPE: [i32; 4] = [1, HEADS as i32, LEN as i32, DIM as i32];

/// Layer 0 identical in both arms, layer 1 `plain` against `block` on K.
fn classify_with(plain: &[u8], block: &[u8], scale: Scale) -> Report {
    let layers = vec![
        Some(([plain, plain], [plain, plain], &SHAPE[..])),
        Some(([plain, plain], [block, plain], &SHAPE[..])),
    ];
    compare(&layers, Format::Bf16, CONTEXT, scale).expect("compare")
}

fn classify(plain: &[u8], block: &[u8]) -> Report {
    classify_with(plain, block, SCALE)
}

#[test]
fn identical_arms_are_equal() {
    let a = tensor(base);
    let report = classify(&a, &a);
    assert_eq!(report.class, Class::Equal, "{:?}", report.reasons);
}

#[test]
fn one_step_history_noise_is_rounding_equivalent() {
    let a = tensor(base);
    // One bf16 step at magnitude [1, 2) is 2^-7; alternate its sign along the
    // history so there is no trend.
    let b = tensor(|h, t, d| {
        let v = base(h, t, d);
        if t >= CONTEXT && d == 0 {
            v + if t % 2 == 0 { 1.0 } else { -1.0 } / 128.0
        } else {
            v
        }
    });
    let report = classify(&a, &b);
    assert_eq!(
        report.class,
        Class::RoundingEquivalent,
        "{:?}",
        report.reasons
    );
    assert!(report.max_ulp <= 1.0, "{}", report.max_ulp);
}

#[test]
fn a_sign_flipped_row_is_corrupted() {
    // A row written negated (a wrong slot or a wrong rotation gives deltas of
    // the same size): about 2 * absmax, i.e. 2^(mantissa + 1) steps.
    let a = tensor(base);
    let b = tensor(|h, t, d| {
        if t == CONTEXT + 3 {
            -base(h, t, d)
        } else {
            base(h, t, d)
        }
    });
    let report = classify(&a, &b);
    assert_eq!(report.class, Class::Corrupted);
    assert!(report.max_ulp > ULP_BOUND, "{}", report.max_ulp);
}

#[test]
fn a_delta_that_grows_with_position_is_corrupted() {
    let a = tensor(base);
    // Stays far inside ULP_BOUND, so only the growth rule can fire.
    let b = tensor(|h, t, d| {
        let v = base(h, t, d);
        if t >= CONTEXT && d == 2 {
            v + (t - CONTEXT + 1) as f32 / 128.0
        } else {
            v
        }
    });
    let report = classify(&a, &b);
    assert!(report.max_ulp < ULP_BOUND, "{}", report.max_ulp);
    assert_eq!(report.class, Class::Corrupted, "{:?}", report.reasons);
    assert!(report.growth_tau >= GROWTH_TAU, "{}", report.growth_tau);
    assert!(
        report.reasons.iter().any(|r| r.contains("grows")),
        "{:?}",
        report.reasons
    );
}

#[test]
fn a_context_difference_is_corrupted() {
    let a = tensor(base);
    let b = tensor(|h, t, d| base(h, t, d) + if t == 2 && d == 0 { 1.0 / 128.0 } else { 0.0 });
    let report = classify(&a, &b);
    assert_eq!(report.class, Class::Corrupted);
    assert_eq!(report.prefix_diff_elems, HEADS);
}

#[test]
fn a_row_missing_from_one_arm_is_corrupted() {
    let a = tensor(base);
    let b = tensor(|h, t, d| if t == LEN - 1 { 0.0 } else { base(h, t, d) });
    let report = classify(&a, &b);
    assert_eq!(report.class, Class::Corrupted);
    assert_eq!(report.holes, HEADS);
}

#[test]
fn a_saturated_element_is_corrupted() {
    let a = tensor(base);
    let b = tensor(|h, t, d| {
        if t == CONTEXT && d == 0 {
            f32::INFINITY
        } else {
            base(h, t, d)
        }
    });
    let report = classify(&a, &b);
    assert_eq!(report.class, Class::Corrupted);
    assert!(report.n_clipped > 0);
}

#[test]
fn an_outlier_channel_does_not_hide_its_row() {
    // Channel 0 holds an outlier (one bf16 step there is 2.0); channel 1
    // moves by 64 of its own steps. The row scale reads that as a quarter of
    // a step; the channel scale sees it.
    let a = tensor(|_, _, d| if d == 0 { 400.0 } else { 1.0 });
    let b = tensor(|_, t, d| match d {
        0 => 400.0,
        1 if t >= CONTEXT => 1.5,
        _ => 1.0,
    });
    let row = classify_with(&a, &b, Scale::Row);
    let channel = classify_with(&a, &b, Scale::Channel);
    assert!(row.max_ulp <= 0.25, "{}", row.max_ulp);
    assert_eq!(channel.max_ulp, 64.0);
}

#[test]
fn a_layer_zero_difference_above_its_bound_is_corrupted() {
    let a = tensor(base);
    let b = tensor(|h, t, d| {
        base(h, t, d)
            + if t == CONTEXT && d == 0 {
                16.0 / 128.0
            } else {
                0.0
            }
    });
    // Sixteen steps: inside ULP_BOUND, outside ORIGIN_ULP_BOUND.
    let layers = vec![Some(([&a[..], &a[..]], [&b[..], &a[..]], &SHAPE[..]))];
    let report = compare(&layers, Format::Bf16, CONTEXT, SCALE).expect("compare");
    assert_eq!(report.class, Class::Corrupted, "{:?}", report.reasons);
    assert!(report.max_ulp <= ULP_BOUND && report.origin_ulp() > ORIGIN_ULP_BOUND);
    // The same difference in layer 1 is within bounds.
    assert_eq!(classify(&a, &b).class, Class::RoundingEquivalent);
}

#[test]
fn a_row_shift_is_corrupted() {
    // Rows that alternate in sign along the sequence, as K rows under RoPE
    // do in their fast channels: written one slot late, each element moves
    // by twice its magnitude.
    let a = tensor(|h, t, d| {
        if t % 2 == 0 {
            base(h, t, d)
        } else {
            -base(h, t, d)
        }
    });
    let shifted = crate::format::shift_rows(&a, &SHAPE, Format::Bf16, CONTEXT);
    let report = classify(&a, &shifted);
    assert_eq!(report.class, Class::Corrupted, "{:?}", report.reasons);
}

#[test]
fn steps_match_the_formats() {
    assert_eq!(Format::Bf16.step(1.5), 2f32.powi(-7));
    assert_eq!(Format::F16.step(1.5), 2f32.powi(-10));
    assert_eq!(Format::F16.step(0.0), 2f32.powi(-24));
    assert_eq!(Format::I8.step(100.0), 1.0);
    assert!(Format::I8.saturated(-128.0) && !Format::I8.saturated(127.0));
}

#[test]
fn growth_needs_both_trend_and_size() {
    let flat: Vec<f32> = (0..32).map(|i| 1.0 + (i % 3) as f32).collect();
    let (tau, _) = growth(&flat);
    assert!(tau < GROWTH_TAU, "{tau}");
    // Strictly rising but by 1%: tau is 1, the ratio is not 2.
    let slight: Vec<f32> = (0..32).map(|i| 1.0 + i as f32 * 0.0003).collect();
    let (tau, ratio) = growth(&slight);
    assert!(tau > 0.99 && ratio < GROWTH_RATIO, "{tau} {ratio}");
}
