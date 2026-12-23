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

//! Tests for [`crate::gemv_rows`] (issue #3912). The reference in every
//! byte comparison is plain `matmul` of one row, which the kernel under test
//! plays no part in.

/// The kernel exists on CUDA only, and so do the comparisons with MLX's
/// CUDA gemv.
#[cfg(feature = "cuda")]
mod cuda {
    use super::super::*;
    use crate::{array_shape, array_to_raw_bytes, astype, contiguous, eval, random_seed, slice};

    fn random(shape: &[i32], dt: i32) -> UniquePtr<MlxArray> {
        // SAFETY: a null key pointer selects MLX's global PRNG state.
        let normal = unsafe { crate::random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
        let x = astype(&normal, dt);
        eval(&x);
        x
    }

    /// `matmul(row, w^T)`: the decode step's product.
    fn one_row(row: &MlxArray, w: &MlxArray) -> Vec<u8> {
        // SAFETY: a null bias pointer is the documented "no bias" value.
        let y = unsafe { crate::linear_forward(row, w, std::ptr::null()) };
        eval(&y);
        array_to_raw_bytes(&y)
    }

    /// Rows of `[1, rows, k]` blocks through the kernel against the one-row
    /// `matmul` of each row in a buffer of its own; returns the differing bytes.
    fn differing_bytes(k: i32, n: i32, dt: i32, widths: &[i32]) -> usize {
        let w = random(&[n, k], dt);
        let mut differing = 0;
        for &rows in widths {
            let x = random(&[1, rows, k], dt);
            let block = product(&x, &w).expect("the kernel takes this product");
            eval(&block);
            assert_eq!(array_shape(&block), vec![1, rows, n]);
            let block = array_to_raw_bytes(&block);
            let row_nbytes = block.len() / rows as usize;
            for j in 0..rows {
                let row = contiguous(&slice(&x, &[0, j, 0], &[1, j + 1, k]), false);
                eval(&row);
                let j = j as usize;
                differing += one_row(&row, &w)
                    .iter()
                    .zip(&block[j * row_nbytes..(j + 1) * row_nbytes])
                    .filter(|(a, b)| a != b)
                    .count();
            }
        }
        differing
    }

    /// Every dense projection shape of the Nemotron 3.5 Super NVFP4 pack (whose
    /// Mamba, attention, latent, router and head projections are BF16) and of
    /// Mellum 2.1 12B (hidden 2304), at the widths an MTP verify block has.
    #[test]
    fn gemv_rows_matches_single_row_matmul_bitwise() {
        if !available() {
            eprintln!("skipping: the gemv_rows kernel is not available on this device");
            return;
        }
        random_seed(3912);
        let shapes = [
            // Nemotron-H: Mamba in/out, attention q/o and k/v, latent in/out, router.
            (4096, 18560),
            (8192, 4096),
            (4096, 4096),
            (4096, 256),
            (4096, 1024),
            (1024, 4096),
            (4096, 512),
            // Mellum: attention and router.
            (2304, 2304),
            (2304, 64),
        ];
        for (k, n) in shapes {
            assert_eq!(
                differing_bytes(k, n, dtype::BFLOAT16, &[2, 3, 4, 8, 16]),
                0,
                "bf16 {k} -> {n}: a block row differs from the one-row matmul"
            );
        }
    }

    /// The LM head shape (4096 -> 131072, a 1 GiB BF16 weight).
    #[test]
    fn gemv_rows_matches_single_row_matmul_bitwise_lm_head() {
        if !available() {
            eprintln!("skipping: the gemv_rows kernel is not available on this device");
            return;
        }
        random_seed(3913);
        assert_eq!(
            differing_bytes(4096, 131072, dtype::BFLOAT16, &[2, 3, 4]),
            0
        );
    }

    /// The three lane widths MLX's gemv picks from `K` (4 at `K % 128 == 0`, 2
    /// at `K % 64 == 0`, else 1), in each dtype, including widths that leave a
    /// lane without a column and a weight with fewer rows than a block.
    #[test]
    fn gemv_rows_matches_single_row_matmul_bitwise_every_lane_width_and_dtype() {
        if !available() {
            eprintln!("skipping: the gemv_rows kernel is not available on this device");
            return;
        }
        random_seed(3914);
        for dt in [dtype::BFLOAT16, dtype::FLOAT16, dtype::FLOAT32] {
            for (k, n) in [
                (1024, 300),
                (192, 257),
                (100, 37),
                (64, 5),
                (7, 3),
                (1280, 1536),
            ] {
                assert_eq!(
                    differing_bytes(k, n, dt, &[2, 5, 16]),
                    0,
                    "dtype {dt}, {k} -> {n}: a block row differs from the one-row matmul"
                );
            }
        }
    }

    /// What the test above would miss if the kernel were `matmul` in disguise:
    /// plain `matmul` of the block does differ from its rows at these shapes,
    /// which is why the verify forwards could not batch it.
    #[test]
    fn block_matmul_differs_from_single_row_matmul() {
        if !available() {
            eprintln!("skipping: the gemv_rows kernel is not available on this device");
            return;
        }
        random_seed(3915);
        let (k, n, rows) = (4096, 18560, 4);
        let w = random(&[n, k], dtype::BFLOAT16);
        let x = random(&[1, rows, k], dtype::BFLOAT16);
        let block = one_row(&x, &w);
        let row_nbytes = block.len() / rows as usize;
        let differing: usize = (0..rows)
            .map(|j| {
                let row = contiguous(&slice(&x, &[0, j, 0], &[1, j + 1, k]), false);
                eval(&row);
                let j = j as usize;
                one_row(&row, &w)
                    .iter()
                    .zip(&block[j * row_nbytes..(j + 1) * row_nbytes])
                    .filter(|(a, b)| a != b)
                    .count()
            })
            .sum();
        assert!(
            differing > 0,
            "matmul of a 4-row block now equals its rows: gemv_rows may no longer be needed"
        );
    }

    #[test]
    fn product_declines_outside_its_contract() {
        if !available() {
            return;
        }
        let w = random(&[8, 64], dtype::BFLOAT16);
        // One row is the decode step itself.
        assert!(product(&random(&[1, 1, 64], dtype::BFLOAT16), &w).is_none());
        assert!(product(&random(&[64], dtype::BFLOAT16), &w).is_none());
        assert!(product(&random(&[1, MAX_ROWS + 1, 64], dtype::BFLOAT16), &w).is_none());
        assert!(product(&random(&[1, 2, 64], dtype::FLOAT32), &w).is_none());
        assert!(product(&random(&[1, 2, 32], dtype::BFLOAT16), &w).is_none());
        assert!(product(&random(&[2, 2, 64], dtype::BFLOAT16), &w).is_some());
    }

    /// [`linear`] adds a dense layer's bias as the layer does, and leaves a
    /// product it cannot take to the layer.
    #[test]
    fn linear_matches_the_layer_row_by_row() {
        if !available() {
            return;
        }
        random_seed(3916);
        let (k, n, rows) = (256, 96, 3);
        for with_bias in [false, true] {
            let bias = with_bias.then(|| random(&[n], dtype::BFLOAT16));
            let layer = UnifiedLinear::Regular(crate::layers::Linear::new(
                random(&[n, k], dtype::BFLOAT16),
                bias,
            ));
            let x = random(&[1, rows, k], dtype::BFLOAT16);
            let block = linear(&layer, &x);
            eval(&block);
            let block = array_to_raw_bytes(&block);
            let row_nbytes = block.len() / rows as usize;
            for j in 0..rows {
                let row = contiguous(&slice(&x, &[0, j, 0], &[1, j + 1, k]), false);
                let one = layer.forward(&row);
                eval(&one);
                let j = j as usize;
                assert_eq!(
                    array_to_raw_bytes(&one).as_slice(),
                    &block[j * row_nbytes..(j + 1) * row_nbytes],
                    "row {j} (bias: {with_bias})"
                );
            }
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn unavailable_off_cuda() {
    use super::*;
    assert!(!available());
    let w = crate::ones(&[4, 8], dtype::FLOAT32);
    let x = crate::ones(&[1, 2, 8], dtype::FLOAT32);
    assert!(product(&x, &w).is_none());
}

/// A one-row (or one-column) matmul against a column slice of wider rows
/// gives the product of the packed copy on every backend. ROCm's GEMV
/// shortcut read such a view as packed and took every row after the first
/// from the wrong place (the DeepSeek V3.2 indexer's decode scores).
#[test]
fn a_vector_product_reads_a_column_slice_of_wider_rows() {
    use super::super::*;
    use crate::{contiguous, eval, matmul, slice, transpose_axes};
    let _device = crate::streams::lock_default_device();
    let (n, k, w, at) = (12, 32, 96, 64);
    let values = |len: i32, seed: f32| -> Vec<f32> {
        // Sliced and packed layouts can use different reduction orders.
        // Keep every partial sum exact in f32 (32 * 64^2 < 2^24) so a
        // bitwise mismatch tests the row stride, not rounding.
        (0..len)
            .map(|i| ((i as f32 * 0.37 + seed).sin() * 64.0).round())
            .collect()
    };
    let to_f32 = |a: &MlxArray| -> Vec<f32> {
        eval(a);
        crate::utils::array_to_vec_f32(a)
    };
    let wide = ffi::from_slice_f32(&values(n * w, 0.1), &[1, 1, n, w]);
    let keys = slice(&wide, &[0, 0, 0, at], &[1, 1, n, at + k]);
    let packed = contiguous(&keys, false);
    // [1, H, 1, K] queries against the transposed slice, heads broadcast.
    let q = ffi::from_slice_f32(&values(4 * k, 0.7), &[1, 4, 1, k]);
    let got = to_f32(&matmul(&q, &transpose_axes(&keys, &[0, 1, 3, 2])));
    let want = to_f32(&matmul(&q, &transpose_axes(&packed, &[0, 1, 3, 2])));
    assert_eq!(got, want, "one query row against a sliced B");
    // The other GEMV shape: sliced A rows against one column.
    let v = ffi::from_slice_f32(&values(k, 0.3), &[1, 1, k, 1]);
    assert_eq!(
        to_f32(&matmul(&keys, &v)),
        to_f32(&matmul(&packed, &v)),
        "sliced A rows against one column"
    );
}
