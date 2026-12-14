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

//! Strided copies of half-precision tensors (transposes, slices, pads) move
//! the same bits as the f32 copy of the same layout. On CUDA a same-dtype copy
//! whose last axis is contiguous on both sides and a whole number of 16-byte
//! vectors takes a wider kernel than f32 does, so the f32 copy is the
//! reference; shapes that are not a whole number of vectors, and slices that
//! start off a vector boundary, cover the fallbacks.

use crate::{dtype, ffi};

fn bits(a: &ffi::MlxArray) -> Vec<u8> {
    let f = ffi::astype(a, dtype::FLOAT32);
    ffi::eval(&f);
    ffi::array_to_raw_bytes(&f)
}

fn check(
    label: &str,
    x: &ffi::MlxArray,
    op: &dyn Fn(&ffi::MlxArray) -> cxx::UniquePtr<ffi::MlxArray>,
) {
    let x32 = ffi::astype(x, dtype::FLOAT32);
    ffi::eval(&x32);
    let got = ffi::contiguous(&op(x), false);
    let want = ffi::contiguous(&op(&x32), false);
    assert!(
        bits(&got) == bits(&want),
        "{label}: the half-precision copy differs from the f32 copy"
    );
}

#[test]
fn half_precision_strided_copies_match_the_f32_copy() {
    let _device = crate::streams::lock_default_device();
    for dt in [dtype::BFLOAT16, dtype::FLOAT16] {
        for &(b, h, l, d) in &[
            (1, 32, 525, 256),
            (2, 4, 77, 512),
            (1, 3, 9, 12),
            (1, 2, 5, 7),
        ] {
            let x = unsafe { ffi::random_normal(&[b, h, l, d], dtype::FLOAT32, std::ptr::null()) };
            let x = ffi::astype(&x, dt);
            ffi::eval(&x);
            let tag = format!("dtype {dt} [{b}, {h}, {l}, {d}]");
            check(&format!("{tag} transpose"), &x, &|a| {
                ffi::transpose_axes(a, &[0, 2, 1, 3])
            });
            check(&format!("{tag} leading slice"), &x, &|a| {
                ffi::slice(a, &[0, 0, 0, 0], &[b, h, (l + 1) / 2, d])
            });
            check(&format!("{tag} offset slice"), &x, &|a| {
                ffi::slice(a, &[0, 0, 1, 1], &[b, h, l, d])
            });
            check(&format!("{tag} pad"), &x, &|a| {
                ffi::pad(a, &[0, 0, 0, 0, 0, 3, 0, 0], 0.0)
            });
            check(&format!("{tag} fill"), &x, &|a| {
                let zero = ffi::subtract(
                    &ffi::slice(a, &[0, 0, 0, 0], &[1, 1, 1, 1]),
                    &ffi::slice(a, &[0, 0, 0, 0], &[1, 1, 1, 1]),
                );
                let dst = ffi::contiguous(a, false);
                ffi::slice_update(
                    &dst,
                    &ffi::broadcast_to(&zero, &[b, h, l / 2, d]),
                    &[0, 0, l - l / 2, 0],
                    &[b, h, l, d],
                )
            });
        }
    }
}
