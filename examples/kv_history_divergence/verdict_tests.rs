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

//! The verdict on synthetic KV: what must withhold a classification.

use super::*;

const SHAPE: [i32; 4] = [1, 1, 16, 4];
const CONTEXT: usize = 4;

/// Two bf16 layers whose element at `(position, channel)` is `value`.
fn layers(value: impl Fn(usize, usize) -> f32) -> Vec<Option<LayerKv>> {
    let bytes: Vec<u8> = (0..16)
        .flat_map(|t| (0..4).map(move |d| (t, d)))
        .flat_map(|(t, d)| ((value(t, d).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let side = || (bytes.clone(), SHAPE.to_vec());
    let layer = || Some((side(), side(), mlxcel_core::dtype::BFLOAT16));
    vec![layer(), layer()]
}

/// Rows that alternate in sign, so a row written one slot late is visible.
fn alternating(t: usize, d: usize) -> f32 {
    let v = 1.0 + d as f32 / 8.0;
    if t.is_multiple_of(2) { v } else { -v }
}

fn run(kv: &[Option<LayerKv>], reproducible: bool) -> Result<Option<Class>> {
    finish(&Run {
        plain: kv,
        block: kv,
        repeat: kv,
        format: Format::Bf16,
        context: CONTEXT,
        width: 4,
        backend: "test",
        reproducible,
    })
}

#[test]
fn a_run_whose_controls_hold_is_classified() {
    let kv = layers(alternating);
    assert_eq!(run(&kv, true).expect("controls hold"), Some(Class::Equal));
}

#[test]
fn an_unreproducible_run_has_no_class() {
    let kv = layers(alternating);
    assert_eq!(run(&kv, false).expect("controls hold"), None);
}

#[test]
fn a_run_whose_shift_control_passes_is_rejected() {
    // Every row is the same, so a shifted history equals the original.
    let err = run(&layers(|_, d| 1.0 + d as f32), true).expect_err("no power");
    assert!(err.to_string().contains("positive control failed"), "{err}");
}
