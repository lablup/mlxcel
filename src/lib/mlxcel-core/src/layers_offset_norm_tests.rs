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

//! `RMSNorm::from_offset` and `Linear::forward_fused_bias`.

use crate::layers::{GemmaRMSNorm, Linear, RMSNorm};
use crate::{MlxArray, UniquePtr, dtype, ffi};

fn bits(x: &MlxArray) -> Vec<u8> {
    ffi::eval(x);
    ffi::array_to_raw_bytes(x)
}

fn wave(shape: &[i32], step: f32, dt: i32) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let values: Vec<f32> = (0..n).map(|i| (i as f32 * step).sin() * 1.7).collect();
    ffi::astype(&ffi::from_slice_f32(&values, shape), dt)
}

/// The formula of the reference, spelled with explicit casts.
fn reference(x: &MlxArray, offset: &MlxArray, eps: f32) -> UniquePtr<MlxArray> {
    let one = ffi::full_f32(&[1], 1.0, dtype::FLOAT32);
    let scale = ffi::add(&one, &ffi::astype(offset, dtype::FLOAT32));
    let y = ffi::fast_rms_norm(&ffi::astype(x, dtype::FLOAT32), &scale, eps);
    ffi::astype(&y, ffi::array_dtype(x))
}

#[test]
fn offset_norm_is_the_reference_formula_bit_for_bit() {
    for dt in [dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32] {
        let x = wave(&[3, 7, 64], 0.31, dt);
        let offset = ffi::multiply(
            &wave(&[64], 0.77, dtype::BFLOAT16),
            &ffi::full_f32(&[1], 0.05, dtype::BFLOAT16),
        );
        let norm = RMSNorm::from_offset(&offset, 1e-6);
        assert_eq!(ffi::array_dtype(&norm.weight), dtype::FLOAT32);
        let y = norm.forward(&x);
        assert_eq!(ffi::array_dtype(&y), dt);
        assert_eq!(bits(&y), bits(&reference(&x, &offset, 1e-6)));
    }
}

/// `1 + 2^-10` is one in bf16, so adding in the weight's dtype erases the
/// offset, and adding twice doubles the scale. Both must be distinguishable.
#[test]
fn offset_is_added_once_and_in_f32() {
    let tiny = ffi::full_f32(&[4], 2f32.powi(-10), dtype::BFLOAT16);
    let norm = RMSNorm::from_offset(&tiny, 1e-6);
    let expected = 1.0 + 2f32.powi(-10);
    assert_eq!(
        crate::utils::array_to_vec_f32(&norm.weight),
        vec![expected; 4],
        "the scale is 1 + offset, added once and not rounded to bf16"
    );
    let in_dtype = GemmaRMSNorm::new(ffi::copy(&tiny), 1e-6);
    assert_eq!(
        crate::utils::array_to_vec_f32(in_dtype.adjusted_weight()),
        vec![1.0; 4],
        "the same offset added in bf16 is lost, which is why this constructor exists"
    );
}

/// The plain norms keep their graph: no widening and no cast.
#[test]
fn plain_norm_is_unchanged() {
    let x = wave(&[2, 64], 0.31, dtype::BFLOAT16);
    let w = wave(&[64], 0.5, dtype::BFLOAT16);
    let y = RMSNorm::new(ffi::copy(&w), 1e-6).forward(&x);
    assert_eq!(bits(&y), bits(&ffi::fast_rms_norm(&x, &w, 1e-6)));
}

#[test]
fn fused_bias_is_one_addmm() {
    let x = wave(&[5, 32], 0.31, dtype::BFLOAT16);
    let w = wave(&[16, 32], 0.17, dtype::BFLOAT16);
    let b = wave(&[16], 0.9, dtype::BFLOAT16);
    let layer = Linear::new(ffi::copy(&w), Some(ffi::copy(&b)));
    let expected = ffi::addmm(&b, &x, &ffi::transpose(&w), 1.0, 1.0);
    assert_eq!(bits(&layer.forward_fused_bias(&x)), bits(&expected));

    let no_bias = Linear::new(ffi::copy(&w), None);
    assert_eq!(
        bits(&no_bias.forward_fused_bias(&x)),
        bits(&no_bias.forward(&x))
    );
}
