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

//! Tests for `device_resident`: the value, dtype and shape of a
//! one-element array survive the move, and a larger array comes back as an
//! equal copy.

use super::device_resident;
use crate::dtype;
use crate::ffi;

fn bits(a: &ffi::MlxArray) -> Vec<f32> {
    let f = ffi::astype(a, dtype::FLOAT32);
    ffi::eval(&f);
    super::array_to_vec_f32(&f)
}

#[test]
fn one_element_arrays_keep_value_dtype_and_shape() {
    for (shape, dt) in [
        (vec![1], dtype::FLOAT32),
        (vec![1], dtype::BFLOAT16),
        (vec![], dtype::BFLOAT16),
        (vec![1, 1], dtype::FLOAT16),
    ] {
        let src = ffi::astype(
            &ffi::reshape(&ffi::from_slice_f32(&[0.296875], &[1]), &shape),
            dt,
        );
        ffi::eval(&src);
        let out = device_resident(&src);
        assert_eq!(ffi::array_shape(&out), shape);
        assert_eq!(ffi::array_dtype(&out), dt);
        assert_eq!(bits(&out), bits(&src));
    }
}

#[test]
fn larger_arrays_come_back_as_equal_copies() {
    let src = ffi::from_slice_f32(&[1.5, -2.0, 0.25], &[3]);
    let out = device_resident(&src);
    assert_eq!(ffi::array_shape(&out), vec![3]);
    assert_eq!(bits(&out), vec![1.5, -2.0, 0.25]);
}

#[test]
fn small_arrays_keep_their_bits() {
    // A norm-sized bf16 row, a two-element f16 array (four bytes, padded on
    // the device) and a u32 plane.
    let row: Vec<f32> = (0..5376)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
        .collect();
    let cases = [
        ffi::astype(&ffi::from_slice_f32(&row, &[5376]), dtype::BFLOAT16),
        ffi::astype(&ffi::from_slice_f32(&[-0.0, 3.5], &[1, 2]), dtype::FLOAT16),
        ffi::astype(
            &ffi::from_slice_f32(&[7.0, 65535.0, 1.0], &[3]),
            dtype::UINT32,
        ),
    ];
    for src in &cases {
        ffi::eval(src);
        let out = device_resident(src);
        assert_eq!(ffi::array_shape(&out), ffi::array_shape(src));
        assert_eq!(ffi::array_dtype(&out), ffi::array_dtype(src));
        assert_eq!(ffi::array_to_raw_bytes(&out), ffi::array_to_raw_bytes(src));
    }
}
