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

//! Tests for `device_resident_scalar`: the value, dtype and shape of a
//! one-element array survive the move, and a larger array comes back as an
//! equal copy.

use super::device_resident_scalar;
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
        let out = device_resident_scalar(&src);
        assert_eq!(ffi::array_shape(&out), shape);
        assert_eq!(ffi::array_dtype(&out), dt);
        assert_eq!(bits(&out), bits(&src));
    }
}

#[test]
fn larger_arrays_come_back_as_equal_copies() {
    let src = ffi::from_slice_f32(&[1.5, -2.0, 0.25], &[3]);
    let out = device_resident_scalar(&src);
    assert_eq!(ffi::array_shape(&out), vec![3]);
    assert_eq!(bits(&out), vec![1.5, -2.0, 0.25]);
}
