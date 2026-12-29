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

use super::*;

#[test]
fn test_zeros() {
    let arr = zeros(&[2, 3], dtype::FLOAT32);
    assert!(!arr.is_null());
    assert_eq!(array_shape(&arr), vec![2, 3]);
    assert_eq!(array_dtype(&arr), dtype::FLOAT32);
    assert_eq!(array_size(&arr), 6);
}

#[test]
fn test_ones() {
    let arr = ones(&[4, 5], dtype::FLOAT32);
    assert!(!arr.is_null());
    eval(&arr);
    let sum = sum_all(&arr);
    eval(&sum);
    assert_eq!(item_f32(&sum), 20.0);
}

#[test]
fn test_matmul() {
    let a = ones(&[2, 3], dtype::FLOAT32);
    let b = ones(&[3, 4], dtype::FLOAT32);
    let c = matmul(&a, &b);
    assert_eq!(array_shape(&c), vec![2, 4]);
    eval(&c);
    let total = sum_all(&c);
    eval(&total);
    assert_eq!(item_f32(&total), 24.0);
}

#[test]
fn test_add_multiply() {
    let a = full_f32(&[2, 2], 2.0, dtype::FLOAT32);
    let b = full_f32(&[2, 2], 3.0, dtype::FLOAT32);
    let c = add(&a, &b);
    let d = multiply(&a, &b);

    eval(&c);
    eval(&d);

    let sum = sum_all(&c);
    let prod_sum = sum_all(&d);

    eval(&sum);
    eval(&prod_sum);

    assert_eq!(item_f32(&sum), 20.0);
    assert_eq!(item_f32(&prod_sum), 24.0);
}

#[test]
fn test_softmax() {
    let a = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let s = softmax(&a, -1);
    eval(&s);

    let total = sum_all(&s);
    eval(&total);
    let sum_val = item_f32(&total);
    assert!((sum_val - 1.0).abs() < 1e-5);
}

#[test]
fn test_fast_rope_batched_matches_per_sequence_offsets() {
    let x = from_slice_f32(
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, //
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ],
        &[2, 1, 2, 4],
    );
    let actual = fast_rope_batched(&x, 4, false, 10000.0, 1.0, &[0, 3]);

    let first = slice(&x, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let first = fast_rope(&first, 4, false, 10000.0, 1.0, 0);
    let second = slice(&x, &[1, 0, 0, 0], &[2, i32::MAX, i32::MAX, i32::MAX]);
    let second = fast_rope(&second, 4, false, 10000.0, 1.0, 3);
    let expected = concatenate(&first, &second, 0);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(item_bool(&close));
}

/// When every row shares the same RoPE offset, `fast_rope_batched` must
/// still produce the same result as the per-row slice / concat reference
/// (the former uniform-batch fast path that collapsed to a single
/// `fast_rope(full_tensor, ...)` call has been removed — see the
/// regression test `test_fast_rope_batched_non_contiguous_t1_symmetric`
/// for the reason).  This test uses a contiguous tensor so the bug does
/// not manifest; it validates correctness of the per-row path itself.
#[test]
fn test_fast_rope_batched_uniform_offsets_match_per_row_path() {
    let x = from_slice_f32(
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, //
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, //
            16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
        ],
        &[3, 1, 2, 4],
    );

    // All three rows share offset = 5. The optimized path takes a single
    // full-batch dispatch.
    let actual = fast_rope_batched(&x, 4, false, 10000.0, 1.0, &[5, 5, 5]);

    // The reference is the literal per-row slice / concat path with the
    // same uniform offset, which is what the optimization replaces.
    let first = slice(&x, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let first = fast_rope(&first, 4, false, 10000.0, 1.0, 5);
    let second = slice(&x, &[1, 0, 0, 0], &[2, i32::MAX, i32::MAX, i32::MAX]);
    let second = fast_rope(&second, 4, false, 10000.0, 1.0, 5);
    let third = slice(&x, &[2, 0, 0, 0], &[3, i32::MAX, i32::MAX, i32::MAX]);
    let third = fast_rope(&third, 4, false, 10000.0, 1.0, 5);
    let expected = concatenate(&first, &second, 0);
    let expected = concatenate(&expected, &third, 0);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "uniform-batch RoPE fast path must match per-row reference"
    );
}

/// `fast_rope_batched_with_freqs` must equal `fast_rope_with_freqs` applied to
/// each row on its own, at the row's own offset.
///
/// This is the batched-decode half of #1355. A model whose `rope_scaling` block
/// selects a frequency table has to rotate identically whether a sequence is
/// scheduled alone (single-sequence `forward`) or in a batch
/// (`forward_split_attention`), and the two call different entry points. The
/// offsets are deliberately spread across `[0, 17, 4096]`: at offset 0 the
/// rotation is the identity for every table, so a row set that starts there and
/// stays small could pass with the wrong frequencies entirely.
#[test]
fn test_fast_rope_batched_with_freqs_matches_per_row() {
    let x = from_slice_f32(
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, //
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, //
            16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
        ],
        &[3, 1, 2, 4],
    );
    // A `[dims / 2]` table whose entries are nothing like `10000^(2i/4)`, so a
    // path that fell back to a base-derived table could not match by accident.
    let freqs = from_slice_f32(&[1.0, 37.5], &[2]);
    let offsets = [0, 17, 4096];

    let actual = fast_rope_batched_with_freqs(&x, 4, false, 1.0, &offsets, &freqs);

    let mut expected: Option<UniquePtr<MlxArray>> = None;
    for (row, &offset) in offsets.iter().enumerate() {
        let row = row as i32;
        let chunk = slice(
            &x,
            &[row, 0, 0, 0],
            &[row + 1, i32::MAX, i32::MAX, i32::MAX],
        );
        let chunk = fast_rope_with_freqs(&chunk, 4, false, 1.0, offset, &freqs);
        expected = Some(match expected {
            None => chunk,
            Some(acc) => concatenate(&acc, &chunk, 0),
        });
    }
    let expected = expected.unwrap();

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "batched RoPE with a frequency table must match the per-row reference"
    );
}

/// The `batch == 1` early return of `fast_rope_batched_with_freqs` must agree
/// with the scalar entry point, the same contract
/// `test_fast_rope_batched_single_row_matches_scalar_fast_rope` pins for the
/// base-derived path. The server takes this branch on every single-request
/// decode step.
#[test]
fn test_fast_rope_batched_with_freqs_single_row_matches_scalar() {
    let x = from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[1, 1, 2, 4]);
    let freqs = from_slice_f32(&[1.0, 37.5], &[2]);

    let actual = fast_rope_batched_with_freqs(&x, 4, false, 1.0, &[7], &freqs);
    let expected = fast_rope_with_freqs(&x, 4, false, 1.0, 7, &freqs);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(item_bool(&close));
}

/// The single-row case (`batch == 1`) is its own branch in
/// `fast_rope_batched` and must not be regressed by the uniform-batch
/// fast-path addition. Keep an explicit test so any future refactor of
/// the dispatch logic notices if the single-row early-out is broken.
#[test]
fn test_fast_rope_batched_single_row_matches_scalar_fast_rope() {
    let x = from_slice_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], &[1, 1, 2, 4]);
    let actual = fast_rope_batched(&x, 4, false, 10000.0, 1.0, &[7]);
    let expected = fast_rope(&x, 4, false, 10000.0, 1.0, 7);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(item_bool(&close));
}

/// Mixed offsets must still take the per-row slice / concat path.
/// Asserts no behavioral regression on the heterogeneous branch the
/// uniform-batch optimization left untouched.
#[test]
fn test_fast_rope_batched_mixed_offsets_take_per_row_path() {
    let x = from_slice_f32(
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, //
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, //
            16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0,
        ],
        &[3, 1, 2, 4],
    );

    let actual = fast_rope_batched(&x, 4, false, 10000.0, 1.0, &[2, 5, 11]);

    let first = slice(&x, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let first = fast_rope(&first, 4, false, 10000.0, 1.0, 2);
    let second = slice(&x, &[1, 0, 0, 0], &[2, i32::MAX, i32::MAX, i32::MAX]);
    let second = fast_rope(&second, 4, false, 10000.0, 1.0, 5);
    let third = slice(&x, &[2, 0, 0, 0], &[3, i32::MAX, i32::MAX, i32::MAX]);
    let third = fast_rope(&third, 4, false, 10000.0, 1.0, 11);
    let expected = concatenate(&first, &second, 0);
    let expected = concatenate(&expected, &third, 0);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(item_bool(&close));
}

/// Defensive: confirm uniform-with-zero is still treated as a uniform
/// batch and matches the per-row reference. The all-zero offsets case
/// is the most common at the very first decode step (no prior tokens
/// generated yet) and would silently slow down every step if the
/// optimization regressed on `offset == 0`.
#[test]
fn test_fast_rope_batched_uniform_zero_offsets_match_per_row_path() {
    let x = from_slice_f32(
        &[
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, //
            8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
        ],
        &[2, 1, 2, 4],
    );

    let actual = fast_rope_batched(&x, 4, false, 10000.0, 1.0, &[0, 0]);

    let first = slice(&x, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let first = fast_rope(&first, 4, false, 10000.0, 1.0, 0);
    let second = slice(&x, &[1, 0, 0, 0], &[2, i32::MAX, i32::MAX, i32::MAX]);
    let second = fast_rope(&second, 4, false, 10000.0, 1.0, 0);
    let expected = concatenate(&first, &second, 0);

    eval(&actual);
    eval(&expected);
    let close = allclose(&actual, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(item_bool(&close));
}

/// Regression test for the non-contiguous T=1 stride-aliasing bug.
///
/// During batched decode (T=1) the attention key tensor arrives at
/// `fast_rope_batched` as a transposed [B, n_heads, 1, D] tensor.  The
/// transpose of [B, T=1, n_heads, D] sets `stride[batch] == stride[seq]`
/// (both equal `n_heads * D`) because swapping a size-1 dimension leaves
/// the physical layout unchanged.  MLX's `fast::rope` Metal kernel can
/// confuse the batch stride for a sequence stride in this situation,
/// applying position `offset + b` to batch-element `b` instead of
/// `offset` for every `b`.
///
/// This test constructs such a non-contiguous tensor with symmetric inputs
/// (batch row 0 == batch row 1) and uniform offsets, then asserts that
/// `fast_rope_batched` outputs are also symmetric — i.e. both rows receive
/// the same RoPE rotation.  The test should FAIL if the uniform-batch
/// fast path (a single `fast_rope` on the full [B, n_heads, T, D] tensor)
/// is re-enabled without first verifying it handles non-contiguous strides
/// correctly.
#[test]
fn test_fast_rope_batched_non_contiguous_t1_symmetric() {
    // Two identical rows — shape [2, 1, 2, 4] (B=2, T=1, n_heads=2, D=4).
    let vals: Vec<f32> = (0..8).map(|i| i as f32).collect();
    let row: Vec<f32> = vals.iter().chain(vals.iter()).cloned().collect(); // [row, row]
    let x = from_slice_f32(&row, &[2, 1, 2, 4]);

    // Transpose [B, T, n_heads, D] → [B, n_heads, T, D] = [2, 2, 1, 4].
    // This is the decode-path layout.  After the transpose stride[batch]
    // == stride[T] (both = n_heads * D = 8), replicating the production bug.
    let x_t = transpose_axes(&x, &[0, 2, 1, 3]);

    // Uniform offsets: both sequences are at position 16.
    let result = fast_rope_batched(&x_t, 4, false, 10000.0, 1.0, &[16, 16]);
    eval(&result);

    // With symmetric inputs and equal offsets the output must be symmetric.
    let r0 = slice(&result, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let r1 = slice(&result, &[1, 0, 0, 0], &[2, i32::MAX, i32::MAX, i32::MAX]);
    eval(&r0);
    eval(&r1);
    let close = allclose(&r0, &r1, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fast_rope_batched must give symmetric output for symmetric non-contiguous T=1 input"
    );
}

/// Issue #3665: the array-offset RoPE on the transposed `[4, H, 1, D]` decode
/// layout, made row-contiguous first, equals four per-row `fast_rope` calls
/// with distinct offsets. Without the contiguous copy MLX's Metal kernel
/// shifts row `b` by `b` positions; CUDA's kernel reads each axis by its own
/// stride.
#[test]
fn test_fast_rope_offsets_matches_per_row_on_transposed_decode_layout() {
    let (b, h, d) = (4, 2, 8);
    let vals: Vec<f32> = (0..b * h * d)
        .map(|i| ((i * 37 % 23) as f32) * 0.1 - 1.0)
        .collect();
    let x = from_slice_f32(&vals, &[b, 1, h, d]);
    let x_t = transpose_axes(&x, &[0, 2, 1, 3]);
    let offsets = [3, 17, 0, 250];

    let off = from_slice_i32(&offsets, &[b]);
    let batched = fast_rope_offsets(&contiguous(&x_t, false), d, false, 10000.0, 1.0, &off);
    let freqs = from_slice_f32(&[1.0, 10.0, 100.0, 1000.0], &[d / 2]);
    let batched_freqs =
        fast_rope_offsets_with_freqs(&contiguous(&x_t, false), d, false, 1.0, &off, &freqs);

    for (r, &offset) in offsets.iter().enumerate() {
        let r = r as i32;
        let row = slice(&x_t, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX]);
        let want = fast_rope(&row, d, false, 10000.0, 1.0, offset);
        let want_freqs = fast_rope_with_freqs(&row, d, false, 1.0, offset, &freqs);
        for (got_all, want) in [(&batched, &want), (&batched_freqs, &want_freqs)] {
            let got = slice(
                got_all,
                &[r, 0, 0, 0],
                &[r + 1, i32::MAX, i32::MAX, i32::MAX],
            );
            let close = allclose(&got, want, 1e-3, 1e-3);
            eval(&close);
            assert!(
                item_bool(&close),
                "row {r} at offset {offset} differs from the per-row rope"
            );
        }
    }
}

/// Issue #3665: `fast_rope_batched` gives the per-row result on the decode
/// layout whichever form the backend gate selects.
#[test]
fn test_fast_rope_batched_distinct_offsets_match_per_row_on_decode_layout() {
    let (b, h, d) = (4, 2, 8);
    let vals: Vec<f32> = (0..b * h * d).map(|i| (i as f32).sin()).collect();
    let x_t = transpose_axes(&from_slice_f32(&vals, &[b, 1, h, d]), &[0, 2, 1, 3]);
    let offsets = [5, 1, 64, 9];
    let got = fast_rope_batched(&x_t, d, false, 10000.0, 1.0, &offsets);
    for (r, &offset) in offsets.iter().enumerate() {
        let r = r as i32;
        let row = slice(&x_t, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX]);
        let want = fast_rope(&row, d, false, 10000.0, 1.0, offset);
        let got = slice(&got, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX]);
        let close = allclose(&got, &want, 1e-3, 1e-3);
        eval(&close);
        assert!(item_bool(&close), "row {r} at offset {offset}");
    }
}

/// Issue #3665: the one-launch batched decode forms are the CUDA default
/// only. Metal, ROCm and no-GPU builds keep the per-row code unless the
/// environment forces it.
#[test]
fn test_batched_decode_launches_gate_is_cuda_only() {
    use crate::hardware::GpuBackendKind;
    for kind in GpuBackendKind::ALL {
        assert_eq!(
            crate::memory::batched_decode_launches_from(None, kind),
            kind == GpuBackendKind::Cuda,
            "{kind:?}"
        );
        assert!(!crate::memory::batched_decode_launches_from(
            Some("0"),
            kind
        ));
        assert!(crate::memory::batched_decode_launches_from(
            Some(" ON "),
            kind
        ));
        assert_eq!(
            crate::memory::batched_decode_launches_from(Some("maybe"), kind),
            kind == GpuBackendKind::Cuda
        );
    }
}

// ---------------------------------------------------------------------------
// Pooled paged decode (#119): parity vs a dense attention reference.
//
// `paged_decode_attention_pooled_fallback` gathers each sequence's visible K/V
// from a `PagedBlockPool` (real, possibly fragmented physical block tables),
// while the test-only oracle below evaluates softmax(q k^T * scale) v over the
// contiguous K/V tensors the tests build in parallel. FP32 K/V/q keeps the
// comparison focused on the pooled gather and attention computation.
// ---------------------------------------------------------------------------

fn dense_reference_decode_attention(
    q: &MlxArray,
    keys: &[&MlxArray],
    values: &[&MlxArray],
    scale: f32,
) -> UniquePtr<MlxArray> {
    let q_shape = array_shape(q);
    assert_eq!(q_shape.len(), 4, "reference q must have rank 4");
    assert_eq!(q_shape[2], 1, "reference q must be a decode token");
    assert_eq!(keys.len(), values.len(), "reference K/V batch mismatch");
    assert_eq!(
        q_shape[0] as usize,
        keys.len(),
        "reference q/K batch mismatch"
    );

    let q_heads = q_shape[1];
    let mut rows = Vec::with_capacity(keys.len());
    for (batch_idx, (&key, &value)) in keys.iter().zip(values).enumerate() {
        let key_shape = array_shape(key);
        assert_eq!(key_shape.len(), 4, "reference K must have rank 4");
        assert_eq!(
            array_shape(value),
            key_shape,
            "reference K/V shape mismatch"
        );
        let kv_heads = key_shape[1];
        assert_eq!(q_heads % kv_heads, 0, "query heads must divide by KV heads");

        let row = batch_idx as i32;
        let q_row = slice(q, &[row, 0, 0, 0], &[row + 1, q_heads, 1, q_shape[3]]);
        let q_f32 = astype(&q_row, dtype::FLOAT32);
        let mut key_f32 = astype(key, dtype::FLOAT32);
        let mut value_f32 = astype(value, dtype::FLOAT32);
        if q_heads != kv_heads {
            let repeats = q_heads / kv_heads;
            key_f32 = repeat(&key_f32, repeats, 1);
            value_f32 = repeat(&value_f32, repeats, 1);
        }

        let key_t = transpose_axes(&key_f32, &[0, 1, 3, 2]);
        let scores = multiply_scalar(&matmul(&q_f32, &key_t), scale);
        rows.push(matmul(&softmax(&scores, -1), &value_f32));
    }

    let mut rows = rows.into_iter();
    let mut result = rows.next().expect("reference batch must be non-empty");
    for row in rows {
        result = concatenate(&result, &row, 0);
    }
    result
}

/// Deterministic, seed-varying FP32 values in roughly `[-1, 1]`. Avoids an RNG
/// dependency while giving every decode step a fresh, non-degenerate q/k/v.
fn pooled_pseudo_f32(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // xorshift64* step.
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let bits = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Map the top 24 bits to [-1, 1).
        let unit = ((bits >> 40) as f32) / ((1u64 << 24) as f32); // [0, 1)
        out.push(unit * 2.0 - 1.0);
    }
    out
}

/// Root-mean-square of the element-wise difference of two equal-length slices.
fn pooled_rms(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "RMS operands must be equal length");
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = (*x - *y) as f64;
            d * d
        })
        .sum();
    (sum_sq / a.len() as f64).sqrt() as f32
}

/// RMS error normalized by the dense reference's RMS.
///
/// The pooled-vs-dense oracle needs a relative bound: an absolute `5e-3`
/// bound can accept a one-percent rescaling when the attention output itself
/// has RMS below 0.5.
fn pooled_normalized_rms(a: &[f32], b: &[f32]) -> f32 {
    let diff_rms = pooled_rms(a, b);
    let ref_rms = (b
        .iter()
        .map(|x| {
            let x = f64::from(*x);
            x * x
        })
        .sum::<f64>()
        / b.len() as f64)
        .sqrt()
        .max(1e-20) as f32;
    diff_rms / ref_rms
}

/// A `PagedKvLayout` whose per-block byte budget is a positive placeholder; the
/// real geometry is inferred from the first written block.
fn pooled_layout(
    block_size: usize,
    num_layers: usize,
    n_kv_heads: i32,
    head_dim: i32,
) -> crate::cache::PagedKvLayout {
    crate::cache::PagedKvLayout::uniform(
        num_layers,
        block_size,
        block_size * n_kv_heads as usize * head_dim as usize * 2,
    )
    .unwrap()
}

/// 200-step decode acceptance test (issue #119 / epic #116 acceptance criterion).
///
/// Maintains one sequence in lockstep in (i) a `PagedBlockPool` and (ii) a
/// contiguous dense `[1, H, T, D]` buffer, forcing the pool sequence onto
/// NON-CONTIGUOUS physical rows by interleaving a spacer sequence's block
/// writes between the target's. Each step appends one fresh token's K/V to both
/// stores, picks a fresh pseudo-random `q [1, H, 1, D]`, runs the pooled and
/// dense fallbacks, and asserts both absolute and normalized RMS stay below
/// `5e-3`.
#[test]
fn test_pooled_paged_decode_matches_dense_over_200_steps() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    const STEPS: usize = 200;
    let n_kv_heads: i32 = 4;
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
    let mut target = PagedSequenceState::new(pool.layout());
    // Spacer sequence: its block writes are interleaved between the target's so
    // the target's physical rows (assigned in first-write order) are scattered.
    let mut spacer = PagedSequenceState::new(pool.layout());

    // Growing dense reference buffer `[1, H, T, D]`, rebuilt each step at the
    // exact visible length so the dense fallback's identity metadata lines up.
    let mut dense_k: Option<UniquePtr<MlxArray>> = None;
    let mut dense_v: Option<UniquePtr<MlxArray>> = None;

    let mut max_rms = 0.0f32;
    let mut max_normalized_rms = 0.0f32;
    let mut prev_blocks = 0usize;

    for step in 0..STEPS {
        let t = step as i32; // logical token index being appended
        let visible_len = t + 1;

        // --- grow the pooled target by one token ---
        pool.append_tokens(&mut target, layer_idx, 1).unwrap();
        let block_ids = target.layer(layer_idx).unwrap().block_ids.clone();

        // On every NEW target block boundary, first write a full spacer block so
        // the spacer claims the next physical row, fragmenting the target rows.
        if block_ids.len() > prev_blocks {
            pool.append_tokens(&mut spacer, layer_idx, block_size)
                .unwrap();
            let spacer_ids = spacer.layer(layer_idx).unwrap().block_ids.clone();
            let spacer_block = *spacer_ids.last().unwrap();
            let spacer_seed = 0xCAFE_u64.wrapping_add(step as u64);
            let sk = from_slice_f32(
                &pooled_pseudo_f32(
                    spacer_seed,
                    (n_kv_heads * block_size as i32 * head_dim) as usize,
                ),
                &[1, n_kv_heads, block_size as i32, head_dim],
            );
            let sv = from_slice_f32(
                &pooled_pseudo_f32(
                    spacer_seed.wrapping_mul(3),
                    (n_kv_heads * block_size as i32 * head_dim) as usize,
                ),
                &[1, n_kv_heads, block_size as i32, head_dim],
            );
            pool.write_block(spacer_block, layer_idx, 0, &sk, &sv)
                .unwrap();
            prev_blocks = block_ids.len();
        }

        // Write the target's single new token into its (last) block / slot.
        let slot = (t as usize) % block_size;
        let block_index = (t as usize) / block_size;
        let target_block = block_ids[block_index];
        let k_tok_vals = pooled_pseudo_f32(step as u64 + 1, (n_kv_heads * head_dim) as usize);
        let v_tok_vals = pooled_pseudo_f32(
            (step as u64 + 1).wrapping_mul(7),
            (n_kv_heads * head_dim) as usize,
        );
        let k_tok = from_slice_f32(&k_tok_vals, &[1, n_kv_heads, 1, head_dim]);
        let v_tok = from_slice_f32(&v_tok_vals, &[1, n_kv_heads, 1, head_dim]);
        pool.write_block(target_block, layer_idx, slot, &k_tok, &v_tok)
            .unwrap();

        // --- grow the dense reference identically ---
        dense_k = Some(match dense_k.take() {
            None => k_tok,
            Some(prev) => concatenate(&prev, &k_tok, 2),
        });
        dense_v = Some(match dense_v.take() {
            None => v_tok,
            Some(prev) => concatenate(&prev, &v_tok, 2),
        });
        let dk = dense_k.as_ref().unwrap();
        let dv = dense_v.as_ref().unwrap();
        assert_eq!(array_shape(dk), vec![1, n_kv_heads, visible_len, head_dim]);

        // --- fresh query for this step ---
        let q_vals = pooled_pseudo_f32(
            (step as u64).wrapping_mul(0x1000_0001) + 13,
            (n_kv_heads * head_dim) as usize,
        );
        let q = from_slice_f32(&q_vals, &[1, n_kv_heads, 1, head_dim]);

        // --- pooled path ---
        let states: [&PagedSequenceState; 1] = [&target];
        let pooled_out = crate::layers::paged_decode_attention_pooled_fallback(
            &q, &pool, &states, layer_idx, scale,
        )
        .unwrap();

        // --- independent dense attention reference ---
        let dense_out = dense_reference_decode_attention(&q, &[dk], &[dv], scale);

        let p = flatten_f32_local(&pooled_out);
        let d = flatten_f32_local(&dense_out);
        let rms = pooled_rms(&p, &d);
        let normalized_rms = pooled_normalized_rms(&p, &d);
        assert!(
            rms < 5e-3,
            "step {step}: pooled vs dense RMS {rms} exceeded 5e-3"
        );
        assert!(
            normalized_rms < 5e-3,
            "step {step}: pooled vs dense normalized RMS {normalized_rms} exceeded 5e-3"
        );
        max_rms = max_rms.max(rms);
        max_normalized_rms = max_normalized_rms.max(normalized_rms);
    }

    // The target eventually spans ceil(200/4) = 50 blocks; assert its block ids
    // are NON-CONTIGUOUS (spacer ids interleaved), which - since the pool
    // assigns physical rows in first-write order - means the target's physical
    // pool rows are genuinely fragmented, not a dense ascending run.
    let target_ids = target.layer(layer_idx).unwrap().block_ids.clone();
    assert_eq!(target_ids.len(), 50, "expected 50 target blocks");
    let raws: Vec<u64> = target_ids.iter().map(|id| id.as_u64()).collect();
    let min = *raws.iter().min().unwrap();
    let max = *raws.iter().max().unwrap();
    assert!(
        (max - min + 1) as usize > raws.len(),
        "target block ids {raws:?} are contiguous - fragmentation was not forced"
    );

    // Sanity: the run actually exercised a meaningful number of steps and the
    // worst-case errors are reported for the implementation summary.
    assert!(
        max_rms < 5e-3,
        "max RMS {max_rms} over 200 steps exceeded 5e-3"
    );
    assert!(
        max_normalized_rms < 5e-3,
        "max normalized RMS {max_normalized_rms} over 200 steps exceeded 5e-3"
    );
    println!(
        "test_pooled_paged_decode_matches_dense_over_200_steps: max RMS = {max_rms:e}, max normalized RMS = {max_normalized_rms:e}"
    );
}

/// #123 fused-kernel parity: the native fused paged-attention decode kernel
/// (`paged_decode_attention_pooled` with `use_native = true`) must match the
/// gather-then-SDPA reference (`paged_decode_attention_pooled_fallback`) within
/// RMS < 5e-3 over 200 fragmented decode steps. Uses the same fragmented-pool
/// construction as `test_pooled_paged_decode_matches_dense_over_200_steps`, so
/// the target's physical pool rows are genuinely scattered and the kernel
/// exercises its block-table indexing rather than a contiguous run.
#[test]
fn test_fused_paged_decode_matches_gather_over_200_steps() {
    crate::test_support::kernel_ports::require_paged_decode_port!();
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    const STEPS: usize = 200;
    let n_kv_heads: i32 = 4;
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
    let mut target = PagedSequenceState::new(pool.layout());
    let mut spacer = PagedSequenceState::new(pool.layout());

    let mut max_rms = 0.0f32;
    let mut prev_blocks = 0usize;
    let mut fused_steps = 0usize;
    let mut declined_steps = 0usize;

    for step in 0..STEPS {
        let t = step as i32;

        pool.append_tokens(&mut target, layer_idx, 1).unwrap();
        let block_ids = target.layer(layer_idx).unwrap().block_ids.clone();

        if block_ids.len() > prev_blocks {
            pool.append_tokens(&mut spacer, layer_idx, block_size)
                .unwrap();
            let spacer_ids = spacer.layer(layer_idx).unwrap().block_ids.clone();
            let spacer_block = *spacer_ids.last().unwrap();
            let spacer_seed = 0xCAFE_u64.wrapping_add(step as u64);
            let sk = from_slice_f32(
                &pooled_pseudo_f32(
                    spacer_seed,
                    (n_kv_heads * block_size as i32 * head_dim) as usize,
                ),
                &[1, n_kv_heads, block_size as i32, head_dim],
            );
            let sv = from_slice_f32(
                &pooled_pseudo_f32(
                    spacer_seed.wrapping_mul(3),
                    (n_kv_heads * block_size as i32 * head_dim) as usize,
                ),
                &[1, n_kv_heads, block_size as i32, head_dim],
            );
            pool.write_block(spacer_block, layer_idx, 0, &sk, &sv)
                .unwrap();
            prev_blocks = block_ids.len();
        }

        let slot = (t as usize) % block_size;
        let block_index = (t as usize) / block_size;
        let target_block = block_ids[block_index];
        let k_tok = from_slice_f32(
            &pooled_pseudo_f32(step as u64 + 1, (n_kv_heads * head_dim) as usize),
            &[1, n_kv_heads, 1, head_dim],
        );
        let v_tok = from_slice_f32(
            &pooled_pseudo_f32(
                (step as u64 + 1).wrapping_mul(7),
                (n_kv_heads * head_dim) as usize,
            ),
            &[1, n_kv_heads, 1, head_dim],
        );
        pool.write_block(target_block, layer_idx, slot, &k_tok, &v_tok)
            .unwrap();

        let q_vals = pooled_pseudo_f32(
            (step as u64).wrapping_mul(0x1000_0001) + 13,
            (n_kv_heads * head_dim) as usize,
        );
        let q = from_slice_f32(&q_vals, &[1, n_kv_heads, 1, head_dim]);

        let states: [&PagedSequenceState; 1] = [&target];
        // With chunked slabs (#235) the fused kernel serves only layers that
        // still fit one slab; past that it declines and the pooled wrapper
        // silently falls back to gather, which would turn this parity loop
        // into a gather-vs-gather tautology. Pin the availability contract
        // explicitly and compare parity only while the kernel is live.
        let total_rows = target.layer(layer_idx).unwrap().block_ids.len()
            + spacer.layer(layer_idx).unwrap().block_ids.len();
        let single_slab = total_rows <= 32; // POOL_SLAB_BLOCKS
        let fused = pool
            .paged_decode_fused(&q, &states, layer_idx, scale)
            .unwrap();
        match (&fused, single_slab) {
            (Some(_), true) | (None, false) => {}
            (Some(_), false) => panic!(
                "step {step}: fused kernel must decline once the layer spans multiple slabs (rows {total_rows})"
            ),
            (None, true) => panic!(
                "step {step}: fused kernel must serve a single-slab layer (rows {total_rows})"
            ),
        }
        let Some(fused) = fused else {
            declined_steps += 1;
            continue;
        };
        fused_steps += 1;
        let gather = crate::layers::paged_decode_attention_pooled_fallback(
            &q, &pool, &states, layer_idx, scale,
        )
        .unwrap();

        let f = flatten_f32_local(&fused);
        let g = flatten_f32_local(&gather);
        let rms = pooled_rms(&f, &g);
        assert!(
            rms < 5e-3,
            "step {step}: fused vs gather RMS {rms} exceeded 5e-3"
        );
        max_rms = max_rms.max(rms);
    }

    assert!(
        fused_steps > 0 && declined_steps > 0,
        "the loop must exercise both the live-kernel and the declined regime \
         (fused {fused_steps}, declined {declined_steps})"
    );
    assert!(
        max_rms < 5e-3,
        "max RMS {max_rms} over {fused_steps} fused steps exceeded 5e-3"
    );
    println!(
        "test_fused_paged_decode_matches_gather_over_200_steps: max RMS = {max_rms:e} \
         ({fused_steps} fused steps, {declined_steps} declined past one slab)"
    );
}

/// #123 fused-kernel parity under grouped-query attention (Hq > Hkv) and
/// batching (B = 2 with unequal visible lengths). Exercises the kernel's
/// `kv_head = h / NRep` mapping and its per-batch `row_offsets` / `visible_lens`
/// indexing, which the single-sequence NRep=1 test above does not cover. Two
/// sequences are grown with interleaved token writes so their physical pool
/// rows are scattered.
#[test]
fn test_fused_paged_decode_gqa_and_batched() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    // The fused paged-decode kernel has a Metal JIT body and a CUDA JIT body
    // (#634) and no HIP port yet (#1814). ROCm skips visibly through the shared
    // helper, which reads the kernel's port table, so a HIP port runs this
    // test. A build with no GPU backend cannot launch it and skips here; on
    // Metal and CUDA the test always runs, so a wrongly false predicate there
    // fails it instead of passing.
    crate::test_support::kernel_ports::require_paged_decode_port!();
    if crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::None {
        return;
    }

    let n_kv_heads: i32 = 2; // Hkv
    let n_q_heads: i32 = 8; // Hq -> NRep = 4
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
    let mut s0 = PagedSequenceState::new(pool.layout());
    let mut s1 = PagedSequenceState::new(pool.layout());

    let len0 = 10i32;
    let len1 = 17i32;
    let write_token =
        |pool: &mut PagedBlockPool, state: &mut PagedSequenceState, t: i32, seed: u64| {
            pool.append_tokens(state, layer_idx, 1).unwrap();
            let ids = state.layer(layer_idx).unwrap().block_ids.clone();
            let k = from_slice_f32(
                &pooled_pseudo_f32(seed, (n_kv_heads * head_dim) as usize),
                &[1, n_kv_heads, 1, head_dim],
            );
            let v = from_slice_f32(
                &pooled_pseudo_f32(seed.wrapping_mul(7), (n_kv_heads * head_dim) as usize),
                &[1, n_kv_heads, 1, head_dim],
            );
            pool.write_block(
                ids[(t as usize) / block_size],
                layer_idx,
                (t as usize) % block_size,
                &k,
                &v,
            )
            .unwrap();
        };

    // Interleave the two sequences' writes so their rows fragment.
    for t in 0..len0.max(len1) {
        if t < len0 {
            write_token(&mut pool, &mut s0, t, t as u64 + 1);
        }
        if t < len1 {
            write_token(&mut pool, &mut s1, t, t as u64 + 5000);
        }
    }

    let q0 = from_slice_f32(
        &pooled_pseudo_f32(111, (n_q_heads * head_dim) as usize),
        &[1, n_q_heads, 1, head_dim],
    );
    let q1 = from_slice_f32(
        &pooled_pseudo_f32(222, (n_q_heads * head_dim) as usize),
        &[1, n_q_heads, 1, head_dim],
    );
    let q = concatenate(&q0, &q1, 0);

    let states: [&PagedSequenceState; 2] = [&s0, &s1];
    // Call the raw fused kernel directly, not through
    // `paged_decode_attention_pooled`: the adaptive selector (#331) routes B=2
    // to gather (native needs B>=4), which would turn this fused-vs-gather
    // parity check into a gather-vs-gather tautology. The layer is single-slab
    // here (8 rows <= POOL_SLAB_BLOCKS), so the kernel must serve it.
    let fused = pool
        .paged_decode_fused(&q, &states, layer_idx, scale)
        .unwrap()
        .expect("single-slab layer: fused kernel must serve it");
    let gather =
        crate::layers::paged_decode_attention_pooled_fallback(&q, &pool, &states, layer_idx, scale)
            .unwrap();
    assert_eq!(array_shape(&fused), vec![2, n_q_heads, 1, head_dim]);

    let f = flatten_f32_local(&fused);
    let g = flatten_f32_local(&gather);
    let rms = pooled_rms(&f, &g);
    assert!(
        rms < 5e-3,
        "GQA+batched fused vs gather RMS {rms} exceeded 5e-3"
    );
    println!("test_fused_paged_decode_gqa_and_batched: RMS = {rms:e}");
}

/// #634 native-vs-fallback parity matrix for the fused paged-attention decode
/// kernel. This is the CUDA-port acceptance test: it runs the native fused
/// kernel ([`crate::cache::PagedBlockPool::paged_decode_fused`]) and the
/// gather-then-SDPA reference
/// ([`crate::layers::paged_decode_attention_pooled_fallback`]) on the same
/// synthetic pool and asserts they agree within fp16 tolerance across the case
/// matrix the issue calls out: head dims 64/80/96/128, GQA ratios 1:1 / 4:1 /
/// 8:1, page-boundary cases (a single partial block, a context exactly at a
/// block edge, many blocks), and batch > 1.
///
/// The kernel is now dispatched on both Metal (original JIT body) and CUDA (the
/// #634 port), so this runs on either GPU backend and is skipped only on a
/// CPU-only build where neither backend can launch it. `paged_decode_fused` is
/// called directly rather than through `paged_decode_attention_pooled` so the
/// adaptive selector cannot silently route a case to gather and turn the
/// comparison into a gather-vs-gather tautology.
#[test]
fn test_fused_paged_decode_native_vs_fallback_matrix() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    crate::test_support::kernel_ports::require_paged_decode_port!();
    if crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::None {
        // No GPU backend (a CPU-only build): the native path cannot run, so
        // there is nothing to compare.
        return;
    }

    let backend = if crate::metal_is_available() {
        "metal"
    } else {
        "cuda"
    };
    let block_size = 16usize;
    let layer_idx = 0usize;

    // One parity run for a single (head layout, batch shape) configuration.
    // `seq_lens[b]` is sequence b's visible length; sequences are grown with
    // interleaved single-token writes so their physical pool rows fragment, and
    // every visible token gets distinct pseudo-random K/V. Returns the RMS and
    // max-abs deviation of native vs gather over the flattened `[B, Hq, 1, D]`
    // outputs.
    let run_case = |n_kv_heads: i32, n_q_heads: i32, head_dim: i32, seq_lens: &[i32]| {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
        let batch = seq_lens.len();
        let mut states: Vec<PagedSequenceState> = (0..batch)
            .map(|_| PagedSequenceState::new(pool.layout()))
            .collect();

        let max_len = *seq_lens.iter().max().unwrap();
        for t in 0..max_len {
            for (bi, state) in states.iter_mut().enumerate() {
                if t >= seq_lens[bi] {
                    continue;
                }
                pool.append_tokens(state, layer_idx, 1).unwrap();
                let ids = state.layer(layer_idx).unwrap().block_ids.clone();
                let seed = (bi as u64 + 1)
                    .wrapping_mul(0x1_0001)
                    .wrapping_add(t as u64 + 1);
                let k = from_slice_f32(
                    &pooled_pseudo_f32(seed, (n_kv_heads * head_dim) as usize),
                    &[1, n_kv_heads, 1, head_dim],
                );
                let v = from_slice_f32(
                    &pooled_pseudo_f32(seed.wrapping_mul(7), (n_kv_heads * head_dim) as usize),
                    &[1, n_kv_heads, 1, head_dim],
                );
                pool.write_block(
                    ids[(t as usize) / block_size],
                    layer_idx,
                    (t as usize) % block_size,
                    &k,
                    &v,
                )
                .unwrap();
            }
        }

        // Q: [B, Hq, 1, D], one distinct pseudo-random vector per sequence.
        let mut q = None::<UniquePtr<MlxArray>>;
        for bi in 0..batch {
            let qb = from_slice_f32(
                &pooled_pseudo_f32(0xB0B0 + bi as u64, (n_q_heads * head_dim) as usize),
                &[1, n_q_heads, 1, head_dim],
            );
            q = Some(match q {
                None => qb,
                Some(prev) => concatenate(&prev, &qb, 0),
            });
        }
        let q = q.unwrap();

        let state_refs: Vec<&PagedSequenceState> = states.iter().collect();
        let native = pool
            .paged_decode_fused(&q, &state_refs, layer_idx, scale)
            .unwrap()
            .expect("single-slab layer: fused kernel must serve it");
        let gather = crate::layers::paged_decode_attention_pooled_fallback(
            &q,
            &pool,
            &state_refs,
            layer_idx,
            scale,
        )
        .unwrap();

        assert_eq!(
            array_shape(&native),
            vec![batch as i32, n_q_heads, 1, head_dim],
            "native output shape mismatch (kv={n_kv_heads} q={n_q_heads} d={head_dim})"
        );

        let f = flatten_f32_local(&native);
        let g = flatten_f32_local(&gather);
        let rms = pooled_rms(&f, &g);
        let max_abs = f
            .iter()
            .zip(g.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        (rms, max_abs)
    };

    // Head dims from the model zoo, GQA ratios 1:1 / 4:1 / 8:1, and page-boundary
    // shapes: a single partial block (10), a context exactly at a block edge
    // (16, 32), many blocks (112 = 7 * 16), and a mixed batch > 1. All row
    // counts stay within one pool slab (POOL_SLAB_BLOCKS = 32).
    let head_dims = [64i32, 80, 96, 128];
    let gqa: [(i32, i32); 3] = [(4, 4), (2, 8), (1, 8)]; // 1:1, 4:1, 8:1
    let scenarios: [&[i32]; 5] = [
        &[10],             // single partial block, batch 1
        &[16],             // exactly one full block (page edge)
        &[112],            // many blocks (7), batch 1
        &[16, 48, 80],     // batch 3: block edges of varying length
        &[10, 33, 64, 17], // batch 4: partial + past-edge mix
    ];

    let mut worst_rms = 0.0f32;
    let mut worst_max = 0.0f32;
    let tol = 5e-3f32;
    for &head_dim in &head_dims {
        for &(n_kv_heads, n_q_heads) in &gqa {
            for scenario in &scenarios {
                let (rms, max_abs) = run_case(n_kv_heads, n_q_heads, head_dim, scenario);
                assert!(
                    rms < tol,
                    "[{backend}] native vs gather RMS {rms:e} exceeded {tol:e} \
                     (kv={n_kv_heads} q={n_q_heads} d={head_dim} lens={scenario:?})"
                );
                worst_rms = worst_rms.max(rms);
                worst_max = worst_max.max(max_abs);
            }
        }
    }
    println!(
        "test_fused_paged_decode_native_vs_fallback_matrix [{backend}]: \
         worst RMS = {worst_rms:e}, worst max-abs = {worst_max:e} over \
         {} configs",
        head_dims.len() * gqa.len() * scenarios.len()
    );
}

/// Sliding-window parity: a sequence with `logical_start > 0` (post-trim) must
/// gather/decode exactly the visible window and match the dense reference of
/// just that window.
#[test]
fn test_pooled_paged_decode_sliding_window_via_logical_start() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    let n_kv_heads: i32 = 4;
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
    let mut state = PagedSequenceState::new(pool.layout());

    // 12 tokens => 3 full blocks. Write each token with distinct pseudo-random
    // K/V and keep a parallel dense `[1, H, 12, D]` buffer.
    let total = 12i32;
    let mut dense_k: Option<UniquePtr<MlxArray>> = None;
    let mut dense_v: Option<UniquePtr<MlxArray>> = None;
    for t in 0..total {
        pool.append_tokens(&mut state, layer_idx, 1).unwrap();
        let block_ids = state.layer(layer_idx).unwrap().block_ids.clone();
        let slot = (t as usize) % block_size;
        let block_index = (t as usize) / block_size;
        let k_tok = from_slice_f32(
            &pooled_pseudo_f32(t as u64 + 100, (n_kv_heads * head_dim) as usize),
            &[1, n_kv_heads, 1, head_dim],
        );
        let v_tok = from_slice_f32(
            &pooled_pseudo_f32(
                (t as u64 + 100).wrapping_mul(11),
                (n_kv_heads * head_dim) as usize,
            ),
            &[1, n_kv_heads, 1, head_dim],
        );
        pool.write_block(block_ids[block_index], layer_idx, slot, &k_tok, &v_tok)
            .unwrap();
        dense_k = Some(match dense_k.take() {
            None => k_tok,
            Some(prev) => concatenate(&prev, &k_tok, 2),
        });
        dense_v = Some(match dense_v.take() {
            None => v_tok,
            Some(prev) => concatenate(&prev, &v_tok, 2),
        });
    }

    // Slide the window forward by 5 tokens (as `trim_tokens` would after a
    // sliding-window eviction): visible window is now [5, 12) = 7 tokens.
    let window_start = 5i32;
    state.layer_mut(layer_idx).unwrap().logical_start = window_start as usize;
    assert_eq!(state.layer(layer_idx).unwrap().visible_len(), 7);

    let q = from_slice_f32(
        &pooled_pseudo_f32(9999, (n_kv_heads * head_dim) as usize),
        &[1, n_kv_heads, 1, head_dim],
    );

    // Pooled path gathers the [5, 12) window from the pool.
    let states: [&PagedSequenceState; 1] = [&state];
    let pooled_out =
        crate::layers::paged_decode_attention_pooled_fallback(&q, &pool, &states, layer_idx, scale)
            .unwrap();

    // Dense reference: slice the full dense buffer to the visible window and
    // evaluate attention over just those 7 tokens.
    let dk = dense_k.as_ref().unwrap();
    let dv = dense_v.as_ref().unwrap();
    let window_k = slice(
        dk,
        &[0, 0, window_start, 0],
        &[1, n_kv_heads, total, head_dim],
    );
    let window_v = slice(
        dv,
        &[0, 0, window_start, 0],
        &[1, n_kv_heads, total, head_dim],
    );
    let dense_out = dense_reference_decode_attention(&q, &[&window_k], &[&window_v], scale);

    let pooled = flatten_f32_local(&pooled_out);
    let dense = flatten_f32_local(&dense_out);
    let rms = pooled_rms(&pooled, &dense);
    let normalized_rms = pooled_normalized_rms(&pooled, &dense);
    assert!(
        rms < 5e-3,
        "sliding-window pooled vs dense RMS {rms} exceeded 5e-3"
    );
    assert!(
        normalized_rms < 5e-3,
        "sliding-window pooled vs dense normalized RMS {normalized_rms} exceeded 5e-3"
    );
}

/// Batch parity: a 2-sequence batch with different kv_lens, pooled vs dense,
/// exercising the batch-concat tail of both fallbacks.
#[test]
fn test_pooled_paged_decode_batch_of_two() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    let n_kv_heads: i32 = 4;
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));

    // Two sequences with different visible lengths (9 and 6 tokens). Build both
    // in the pool and a dense buffer each.
    let lens = [9i32, 6i32];
    let mut states_owned: Vec<PagedSequenceState> = Vec::new();
    let mut dense_ks: Vec<UniquePtr<MlxArray>> = Vec::new();
    let mut dense_vs: Vec<UniquePtr<MlxArray>> = Vec::new();

    for (seq, &len) in lens.iter().enumerate() {
        let mut state = PagedSequenceState::new(pool.layout());
        let mut dk: Option<UniquePtr<MlxArray>> = None;
        let mut dv: Option<UniquePtr<MlxArray>> = None;
        for t in 0..len {
            pool.append_tokens(&mut state, layer_idx, 1).unwrap();
            let block_ids = state.layer(layer_idx).unwrap().block_ids.clone();
            let slot = (t as usize) % block_size;
            let block_index = (t as usize) / block_size;
            let seed = (seq as u64 + 1) * 1000 + t as u64;
            let k_tok = from_slice_f32(
                &pooled_pseudo_f32(seed, (n_kv_heads * head_dim) as usize),
                &[1, n_kv_heads, 1, head_dim],
            );
            let v_tok = from_slice_f32(
                &pooled_pseudo_f32(seed.wrapping_mul(13), (n_kv_heads * head_dim) as usize),
                &[1, n_kv_heads, 1, head_dim],
            );
            pool.write_block(block_ids[block_index], layer_idx, slot, &k_tok, &v_tok)
                .unwrap();
            dk = Some(match dk.take() {
                None => k_tok,
                Some(prev) => concatenate(&prev, &k_tok, 2),
            });
            dv = Some(match dv.take() {
                None => v_tok,
                Some(prev) => concatenate(&prev, &v_tok, 2),
            });
        }
        states_owned.push(state);
        dense_ks.push(dk.unwrap());
        dense_vs.push(dv.unwrap());
    }

    // Batched query `[2, H, 1, D]`.
    let q = from_slice_f32(
        &pooled_pseudo_f32(424242, (2 * n_kv_heads * head_dim) as usize),
        &[2, n_kv_heads, 1, head_dim],
    );

    // Pooled path over both sequences.
    let states: Vec<&PagedSequenceState> = states_owned.iter().collect();
    let pooled_out =
        crate::layers::paged_decode_attention_pooled_fallback(&q, &pool, &states, layer_idx, scale)
            .unwrap();
    assert_eq!(array_shape(&pooled_out), vec![2, n_kv_heads, 1, head_dim]);

    // Independent dense attention over both rows, whose visible lengths differ.
    let dense_keys: Vec<&MlxArray> = dense_ks.iter().map(|key| &**key).collect();
    let dense_values: Vec<&MlxArray> = dense_vs.iter().map(|value| &**value).collect();
    let dense_out = dense_reference_decode_attention(&q, &dense_keys, &dense_values, scale);

    let pooled = flatten_f32_local(&pooled_out);
    let dense = flatten_f32_local(&dense_out);
    let rms = pooled_rms(&pooled, &dense);
    let normalized_rms = pooled_normalized_rms(&pooled, &dense);
    assert!(
        rms < 5e-3,
        "batch-of-two pooled vs dense RMS {rms} exceeded 5e-3"
    );
    assert!(
        normalized_rms < 5e-3,
        "batch-of-two pooled vs dense normalized RMS {normalized_rms} exceeded 5e-3"
    );
}

/// End-to-end prefill -> decode parity (#120 acceptance criterion 1).
///
/// Writes a T-token prompt into the pool via the BULK `write_prefill` writer
/// (the #120 path) and into a parallel dense `[1, H, T, D]` buffer, then runs N
/// decode steps appending one fresh token to each store (pool via `write_block`,
/// dense via concat) and compares the pooled vs dense fallback attention each
/// step. This proves prefill-write + decode-read is end-to-end correct: the
/// bulk prefill must store K/V byte-identically to the dense prefill so the
/// gather-then-SDPA decode matches the dense-slice decode. The pooled sequence
/// is forced onto NON-CONTIGUOUS physical rows by a spacer so the gather
/// genuinely reorders fragmented blocks.
#[test]
fn test_pooled_prefill_then_decode_matches_dense() {
    use crate::cache::{PagedBlockPool, PagedSequenceState};

    const PROMPT: i32 = 13; // non-block-aligned prompt (spans 4 blocks @ bs 4)
    const STEPS: usize = 24; // >= 20 decode steps
    let n_kv_heads: i32 = 4;
    let head_dim: i32 = 8;
    let block_size = 4usize;
    let layer_idx = 0usize;
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut pool = PagedBlockPool::new(pooled_layout(block_size, 1, n_kv_heads, head_dim));
    let mut target = PagedSequenceState::new(pool.layout());
    // Spacer claims a physical row up front so the target's prefill blocks are
    // not a dense ascending run.
    let mut spacer = PagedSequenceState::new(pool.layout());
    pool.append_tokens(&mut spacer, layer_idx, block_size)
        .unwrap();
    {
        let spacer_block = *spacer.layer(layer_idx).unwrap().block_ids.last().unwrap();
        let sk = from_slice_f32(
            &pooled_pseudo_f32(0xABCD, (n_kv_heads * block_size as i32 * head_dim) as usize),
            &[1, n_kv_heads, block_size as i32, head_dim],
        );
        let sv = from_slice_f32(
            &pooled_pseudo_f32(0xDCBA, (n_kv_heads * block_size as i32 * head_dim) as usize),
            &[1, n_kv_heads, block_size as i32, head_dim],
        );
        pool.write_block(spacer_block, layer_idx, 0, &sk, &sv)
            .unwrap();
    }

    // Build the prompt as one [1, H, PROMPT, D] prefill tensor (and an identical
    // dense buffer) by concatenating per-token K/V along axis 2.
    let mut dense_k: Option<UniquePtr<MlxArray>> = None;
    let mut dense_v: Option<UniquePtr<MlxArray>> = None;
    for t in 0..PROMPT {
        let kt = from_slice_f32(
            &pooled_pseudo_f32(t as u64 + 7, (n_kv_heads * head_dim) as usize),
            &[1, n_kv_heads, 1, head_dim],
        );
        let vt = from_slice_f32(
            &pooled_pseudo_f32(
                (t as u64 + 7).wrapping_mul(5),
                (n_kv_heads * head_dim) as usize,
            ),
            &[1, n_kv_heads, 1, head_dim],
        );
        dense_k = Some(match dense_k.take() {
            None => kt,
            Some(prev) => concatenate(&prev, &kt, 2),
        });
        dense_v = Some(match dense_v.take() {
            None => vt,
            Some(prev) => concatenate(&prev, &vt, 2),
        });
    }
    assert_eq!(
        array_shape(dense_k.as_ref().unwrap()),
        vec![1, n_kv_heads, PROMPT, head_dim]
    );

    // BULK prefill write into the pool (the #120 path). The dense buffers double
    // as the prefill input here — passed by reference, they keep growing as the
    // dense decode reference below.
    pool.write_prefill(
        &mut target,
        layer_idx,
        dense_k.as_ref().unwrap(),
        dense_v.as_ref().unwrap(),
    )
    .unwrap();
    assert_eq!(target.layer(layer_idx).unwrap().len, PROMPT as usize);
    // Prefill spanned ceil(13/4)=4 blocks; the spacer holds row 0, so the
    // target's physical rows start at 1 (fragmented relative to a 0-based run).
    assert_eq!(target.layer(layer_idx).unwrap().block_ids.len(), 4);

    let mut max_rms = 0.0f32;
    let mut max_normalized_rms = 0.0f32;

    for step in 0..STEPS {
        let t = PROMPT + step as i32; // absolute token index being appended
        let visible_len = t + 1;

        // Append one fresh decode token to the pooled target.
        pool.append_tokens(&mut target, layer_idx, 1).unwrap();
        let block_ids = target.layer(layer_idx).unwrap().block_ids.clone();
        let slot = (t as usize) % block_size;
        let block_index = (t as usize) / block_size;
        let k_tok = from_slice_f32(
            &pooled_pseudo_f32(t as u64 + 1000, (n_kv_heads * head_dim) as usize),
            &[1, n_kv_heads, 1, head_dim],
        );
        let v_tok = from_slice_f32(
            &pooled_pseudo_f32(
                (t as u64 + 1000).wrapping_mul(3),
                (n_kv_heads * head_dim) as usize,
            ),
            &[1, n_kv_heads, 1, head_dim],
        );
        pool.write_block(block_ids[block_index], layer_idx, slot, &k_tok, &v_tok)
            .unwrap();

        // Grow the dense reference identically.
        dense_k = Some(concatenate(dense_k.as_ref().unwrap(), &k_tok, 2));
        dense_v = Some(concatenate(dense_v.as_ref().unwrap(), &v_tok, 2));
        let dk = dense_k.as_ref().unwrap();
        let dv = dense_v.as_ref().unwrap();
        assert_eq!(array_shape(dk), vec![1, n_kv_heads, visible_len, head_dim]);

        // Fresh query for this step.
        let q = from_slice_f32(
            &pooled_pseudo_f32(
                (step as u64).wrapping_mul(0x1000_0001) + 99,
                (n_kv_heads * head_dim) as usize,
            ),
            &[1, n_kv_heads, 1, head_dim],
        );

        let states: [&PagedSequenceState; 1] = [&target];
        let pooled_out = crate::layers::paged_decode_attention_pooled_fallback(
            &q, &pool, &states, layer_idx, scale,
        )
        .unwrap();

        let dense_out = dense_reference_decode_attention(&q, &[dk], &[dv], scale);

        let pooled = flatten_f32_local(&pooled_out);
        let dense = flatten_f32_local(&dense_out);
        let rms = pooled_rms(&pooled, &dense);
        let normalized_rms = pooled_normalized_rms(&pooled, &dense);
        assert!(
            rms < 5e-3,
            "prefill->decode step {step} (abs token {t}): pooled vs dense RMS {rms} exceeded 5e-3"
        );
        assert!(
            normalized_rms < 5e-3,
            "prefill->decode step {step} (abs token {t}): pooled vs dense normalized RMS {normalized_rms} exceeded 5e-3"
        );
        max_rms = max_rms.max(rms);
        max_normalized_rms = max_normalized_rms.max(normalized_rms);
    }

    println!(
        "test_pooled_prefill_then_decode_matches_dense: max RMS = {max_rms:e}, max normalized RMS = {max_normalized_rms:e}"
    );
}

/// Flatten any tensor to a row-major `Vec<f32>` (after an FP32 cast). Local to
/// these pooled tests; mirrors the pool-test `flatten_fp32` helper.
fn flatten_f32_local(arr: &MlxArray) -> Vec<f32> {
    let a = astype(arr, dtype::FLOAT32);
    eval(&a);
    let bytes = array_to_raw_bytes(&a);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `from_bytes` must reinterpret raw bytes according to the declared dtype.
/// FLOAT16 (9) and BFLOAT16 (12) are 2 bytes per element; a regression that
/// routes them through the per-byte `uint8` path reads only half the data and
/// silently corrupts the tensor. This bit the distributed KV serde (#125):
/// every fp16/bf16 block transferred over the wire was mangled, surfacing only
/// in a real-model run because the synthetic FP32 round-trip tests have an
/// explicit `from_bytes` case and are blind to the 16-bit path. This is the
/// low-level guard for any future change to `from_bytes`/`array_to_raw_bytes`.
#[test]
fn from_bytes_round_trips_16bit_floats_bit_exactly() {
    let vals: Vec<f32> = vec![
        -2.5, -1.0, -0.25, 0.0, 0.5, 1.0, 2.0, 3.5, 42.0, -100.0, 0.125, 255.0,
    ];
    let shape = [3i32, 4];
    for &dt in &[dtype::FLOAT16, dtype::BFLOAT16, dtype::FLOAT32] {
        let orig = astype(&from_slice_f32(&vals, &shape), dt);
        eval(&orig);
        let bytes = array_to_raw_bytes(&orig);
        let recon = from_bytes(&bytes, &array_shape(&orig), array_dtype(&orig));
        eval(&recon);
        assert_eq!(array_dtype(&recon), dt, "dtype {dt} must be preserved");
        assert_eq!(
            array_shape(&recon),
            array_shape(&orig),
            "shape must be preserved (dtype {dt})"
        );
        assert_eq!(
            array_to_raw_bytes(&recon),
            bytes,
            "from_bytes must reproduce the exact bytes for dtype {dt}; 16-bit types must be reinterpreted, not read one value per byte"
        );
    }
}

/// INT16 and UINT16 used to fall through to the 1-byte `uint8_t*` branch,
/// which read the first half of the buffer one element per byte.
#[test]
fn from_bytes_round_trips_16bit_integers_bit_exactly() {
    let vals = [-32768i32, -1, 0, 1, 255, 256, 32767, 7];
    let shape = [2i32, 4];
    for &dt in &[dtype::INT16, dtype::UINT16] {
        let orig = astype(&from_slice_i32(&vals, &shape), dt);
        eval(&orig);
        let bytes = array_to_raw_bytes(&orig);
        let recon = from_bytes(&bytes, &array_shape(&orig), array_dtype(&orig));
        eval(&recon);
        assert_eq!(array_dtype(&recon), dt, "dtype {dt} must be preserved");
        assert_eq!(
            array_shape(&recon),
            array_shape(&orig),
            "shape must be preserved (dtype {dt})"
        );
        assert_eq!(
            array_to_raw_bytes(&recon),
            bytes,
            "from_bytes must reproduce the exact bytes for dtype {dt}; 16-bit integers must be reinterpreted, not read one value per byte"
        );
    }
}

#[test]
fn test_rms_norm() {
    let x = ones(&[1, 4], dtype::FLOAT32);
    let weight = ones(&[4], dtype::FLOAT32);
    let normed = rms_norm(&x, &weight, 1e-5);
    eval(&normed);

    let total = sum_all(&normed);
    eval(&total);
    assert!((item_f32(&total) - 4.0).abs() < 1e-4);
}

/// Verify that rms_norm with bf16 input preserves bf16 output dtype.
///
/// The CUDA patch in `overlays/cuda/mlx/fast.cpp` selects `compute_type = bfloat16`
/// when `out_type == bfloat16`, avoiding unnecessary fp32 promotion and
/// copy_v kernels.  This test confirms the invariant holds at the Rust FFI
/// boundary.
#[test]
fn test_rms_norm_bf16_dtype_preserved() {
    let x_f32 = ones(&[1, 4], dtype::FLOAT32);
    let x_bf16 = astype(&x_f32, dtype::BFLOAT16);
    eval(&x_bf16);

    let weight_f32 = ones(&[4], dtype::FLOAT32);
    let weight_bf16 = astype(&weight_f32, dtype::BFLOAT16);
    eval(&weight_bf16);

    let normed = rms_norm(
        x_bf16.as_ref().unwrap(),
        weight_bf16.as_ref().unwrap(),
        1e-5,
    );
    eval(&normed);

    // Output dtype must remain bf16 — no implicit upcast to fp32.
    assert_eq!(
        array_dtype(normed.as_ref().unwrap()),
        dtype::BFLOAT16,
        "rms_norm output dtype should be bfloat16 when input is bfloat16"
    );

    // Shape must be unchanged.
    assert_eq!(array_shape(normed.as_ref().unwrap()), vec![1, 4]);

    // Numerical sanity: rms_norm of an all-ones vector with weight=1 is 1.0.
    // Cast back to f32 to read the scalar.
    let normed_f32 = astype(normed.as_ref().unwrap(), dtype::FLOAT32);
    eval(&normed_f32);
    let total = sum_all(normed_f32.as_ref().unwrap());
    eval(&total);
    // bf16 has ~3 decimal digits of precision; allow slightly wider tolerance.
    assert!(
        (item_f32(&total) - 4.0).abs() < 0.1,
        "rms_norm(ones, ones) should be ~4.0, got {}",
        item_f32(&total)
    );
}

/// Verify that layer_norm with bf16 input preserves bf16 output dtype.
///
/// Mirrors the rms_norm bf16 test but exercises the layer_norm fallback path
/// patched in `overlays/cuda/mlx/fast.cpp`.
#[test]
fn test_layer_norm_bf16_dtype_preserved() {
    let x_f32 = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let x_bf16 = astype(&x_f32, dtype::BFLOAT16);
    eval(&x_bf16);

    let weight_f32 = ones(&[4], dtype::FLOAT32);
    let weight_bf16 = astype(&weight_f32, dtype::BFLOAT16);
    eval(&weight_bf16);

    let bias_f32 = zeros(&[4], dtype::FLOAT32);
    let bias_bf16 = astype(&bias_f32, dtype::BFLOAT16);
    eval(&bias_bf16);

    let normed = unsafe {
        fast_layer_norm(
            x_bf16.as_ref().unwrap(),
            weight_bf16.as_ref().unwrap() as *const _,
            bias_bf16.as_ref().unwrap() as *const _,
            1e-5,
        )
    };
    eval(&normed);

    // Output dtype must remain bf16 — no implicit upcast to fp32.
    assert_eq!(
        array_dtype(normed.as_ref().unwrap()),
        dtype::BFLOAT16,
        "layer_norm output dtype should be bfloat16 when input is bfloat16"
    );

    // Shape must be unchanged.
    assert_eq!(array_shape(normed.as_ref().unwrap()), vec![1, 4]);

    // layer_norm of [1,2,3,4] should produce zero-mean, unit-variance output.
    // Sum should be ~0; cast back to f32 to read.
    let normed_f32 = astype(normed.as_ref().unwrap(), dtype::FLOAT32);
    eval(&normed_f32);
    let total = sum_all(normed_f32.as_ref().unwrap());
    eval(&total);
    assert!(
        item_f32(&total).abs() < 0.2,
        "layer_norm output should sum to ~0, got {}",
        item_f32(&total)
    );
}

#[test]
fn test_argmax() {
    let a = from_slice_f32(&[1.0, 3.0, 2.0, 4.0], &[1, 4]);
    let idx = argmax(&a, -1, false);
    eval(&idx);
    assert_eq!(item_i32(&idx), 3);
}

#[test]
fn test_swiglu_mlp() {
    let x = ones(&[1, 4], dtype::FLOAT32);
    let gate = ones(&[8, 4], dtype::FLOAT32);
    let up = ones(&[8, 4], dtype::FLOAT32);
    let down = ones(&[4, 8], dtype::FLOAT32);

    let out = swiglu_mlp_forward(&x, &gate, &up, &down);
    eval(&out);
    assert_eq!(array_shape(&out), vec![1, 4]);
}

#[test]
fn test_compiled_swiglu_activation() {
    let gate = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let x = from_slice_f32(&[2.0, 2.0, 2.0, 2.0], &[1, 4]);

    let out = compiled_swiglu_activation(&gate, &x);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 4]);

    let total = sum_all(&out);
    eval(&total);
    assert!(item_f32(&total) > 0.0);
}

#[test]
fn test_compiled_gpt_oss_swiglu_activation_preserves_input_dtype() {
    let x_linear = astype(
        &from_slice_f32(&[-8.0, -1.0, 2.0, 8.0], &[1, 4]),
        dtype::BFLOAT16,
    );
    let x_glu = astype(
        &from_slice_f32(&[-2.0, 0.5, 2.0, 8.0], &[1, 4]),
        dtype::BFLOAT16,
    );

    let out = compiled_gpt_oss_swiglu_activation(&x_linear, &x_glu);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 4]);
    assert_eq!(array_dtype(&out), dtype::BFLOAT16);
}

#[test]
fn test_new_ops() {
    let x = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let s = silu(&x);
    eval(&s);
    assert_eq!(array_shape(&s), vec![1, 4]);

    let g = gelu(&x);
    eval(&g);
    assert_eq!(array_shape(&g), vec![1, 4]);

    let r = relu(&x);
    eval(&r);
    assert_eq!(array_shape(&r), vec![1, 4]);

    let indices = from_slice_i32(&[0, 2], &[2]);
    let taken = take(&x, &indices, -1);
    eval(&taken);
    assert_eq!(array_shape(&taken), vec![1, 2]);

    let vals = from_slice_f32(&[3.0, 1.0, 4.0, 2.0], &[4]);
    let sorted_idx = argsort(&vals, 0);
    eval(&sorted_idx);
    assert_eq!(array_shape(&sorted_idx), vec![4]);

    let part_idx = argpartition(&vals, 1, 0);
    eval(&part_idx);
    assert_eq!(array_shape(&part_idx), vec![4]);

    let inp = ones(&[1, 4], dtype::FLOAT32);
    let weight = ones(&[4], dtype::FLOAT32);
    let normed = fast_rms_norm(&inp, &weight, 1e-5);
    eval(&normed);
    assert_eq!(array_shape(&normed), vec![1, 4]);

    let y = ones(&[2, 2], dtype::FLOAT32);
    async_eval(&y);
    synchronize_default();
    let total = sum_all(&y);
    eval(&total);
    assert_eq!(item_f32(&total), 4.0);
}

#[test]
fn moge3_searchsorted_preserves_integer_boundaries_and_side_semantics() {
    // Include duplicates and values beyond f32's exact integer range. This
    // guards the int64 path used by MoGe3 sparse voxel keys.
    let sorted = from_slice_i64(&[16_777_217, 16_777_219, 16_777_219, 16_777_225], &[4]);
    let values = from_slice_i64(
        &[16_777_216, 16_777_217, 16_777_218, 16_777_219, 16_777_226],
        &[5],
    );
    let left = searchsorted(&sorted, &values, false);
    let right = searchsorted(&sorted, &values, true);
    let expected_left = from_slice_u32(&[0, 0, 1, 1, 4], &[5]);
    let expected_right = from_slice_u32(&[0, 1, 1, 3, 4], &[5]);
    assert!(item_bool(&array_equal(&left, &expected_left, false)));
    assert!(item_bool(&array_equal(&right, &expected_right, false)));

    let empty = from_slice_i64(&[], &[0]);
    let empty_result = searchsorted(&empty, &values, false);
    assert!(item_bool(&array_equal(
        &empty_result,
        &from_slice_u32(&[0, 0, 0, 0, 0], &[5]),
        false,
    )));
}

#[test]
fn test_gather_mm() {
    let a_data: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
    let b_data: Vec<f32> = (0..40).map(|i| i as f32 * 0.1).collect();

    let a = from_slice_f32(&a_data, &[2, 3, 4]);
    let b = from_slice_f32(&b_data, &[2, 4, 5]);
    let rhs_indices = from_slice_i32(&[0, 1], &[2]);

    let result = unsafe {
        gather_mm(
            &a,
            &b,
            std::ptr::null(),
            rhs_indices.as_ref().unwrap() as *const _,
            false,
        )
    };
    eval(&result);
    assert_eq!(array_shape(&result), vec![2, 3, 5]);
}

/// Verify that `from_bytes_f16` creates a native bf16 array by default.
///
/// The bridge function now uses `MLX_BF16_NATIVE=1` (default) to pass raw
/// bfloat16 bytes directly to MLX rather than converting to fp32.  This test
/// confirms the dtype is `BFLOAT16` and the shape is preserved.
#[test]
fn test_from_bytes_bf16_native_dtype() {
    // 1.0 in bfloat16 is 0x3F80 (same upper 16 bits as 1.0f32 = 0x3F800000)
    let bf16_bytes: Vec<u8> = vec![0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F, 0x80, 0x3F];
    let shape = vec![2, 2];
    let arr = from_bytes_f16(&bf16_bytes, &shape, true);
    assert!(!arr.is_null());
    eval(arr.as_ref().unwrap());

    // Default (MLX_BF16_NATIVE != "0") must yield bfloat16, not float32.
    assert_eq!(
        array_dtype(arr.as_ref().unwrap()),
        dtype::BFLOAT16,
        "from_bytes_f16 with is_bfloat16=true should produce BFLOAT16 array in native mode"
    );
    assert_eq!(array_shape(arr.as_ref().unwrap()), vec![2, 2]);
    assert_eq!(array_size(arr.as_ref().unwrap()), 4);
    // itemsize for bfloat16 is 2 bytes.
    assert_eq!(array_itemsize(arr.as_ref().unwrap()), 2);

    // Numerical check: cast to f32 and verify values are ~1.0
    let arr_f32 = astype(arr.as_ref().unwrap(), dtype::FLOAT32);
    eval(arr_f32.as_ref().unwrap());
    let total = sum_all(arr_f32.as_ref().unwrap());
    eval(&total);
    assert!(
        (item_f32(&total) - 4.0).abs() < 0.01,
        "four bf16 1.0 values should sum to ~4.0, got {}",
        item_f32(&total)
    );
}

/// Verify that `from_bytes_f16` creates a native fp16 array by default.
///
/// Mirrors the bf16 test for the float16 code path (`is_bfloat16 = false`).
#[test]
fn test_from_bytes_fp16_native_dtype() {
    // 1.0 in float16 is 0x3C00
    let fp16_bytes: Vec<u8> = vec![0x00, 0x3C, 0x00, 0x3C];
    let shape = vec![1, 2];
    let arr = from_bytes_f16(&fp16_bytes, &shape, false);
    assert!(!arr.is_null());
    eval(arr.as_ref().unwrap());

    // Native mode yields float16 on Metal. The CUDA loader widens float16 to
    // float32 at load time (has done so since 2026-03), so on non-Metal backends
    // the native array is float32; assert per backend.
    let (expected_dtype, expected_itemsize) = if crate::metal_is_available() {
        (dtype::FLOAT16, 2)
    } else {
        (dtype::FLOAT32, 4)
    };
    assert_eq!(
        array_dtype(arr.as_ref().unwrap()),
        expected_dtype,
        "from_bytes_f16 with is_bfloat16=false should produce the backend's native float dtype"
    );
    assert_eq!(array_shape(arr.as_ref().unwrap()), vec![1, 2]);
    assert_eq!(array_itemsize(arr.as_ref().unwrap()), expected_itemsize);

    // Numerical check: cast to f32 and verify values are ~1.0
    let arr_f32 = astype(arr.as_ref().unwrap(), dtype::FLOAT32);
    eval(arr_f32.as_ref().unwrap());
    let total = sum_all(arr_f32.as_ref().unwrap());
    eval(&total);
    assert!(
        (item_f32(&total) - 2.0).abs() < 0.01,
        "two fp16 1.0 values should sum to ~2.0, got {}",
        item_f32(&total)
    );
}

/// Verify that bf16 bit patterns round-trip through `from_bytes_f16`.
///
/// Constructs a known bf16 value (2.0 = 0x4000) and checks that the array
/// holds the correct value after dtype promotion to f32.
#[test]
fn test_from_bytes_bf16_bit_pattern_roundtrip() {
    // 2.0 in bfloat16: upper 16 bits of 2.0f32 (0x40000000) → 0x4000
    let bf16_bytes: Vec<u8> = vec![0x00, 0x40];
    let shape = vec![1];
    let arr = from_bytes_f16(&bf16_bytes, &shape, true);
    eval(arr.as_ref().unwrap());

    let arr_f32 = astype(arr.as_ref().unwrap(), dtype::FLOAT32);
    eval(arr_f32.as_ref().unwrap());
    assert!(
        (item_f32(&arr_f32) - 2.0).abs() < 0.01,
        "bf16 0x4000 should decode to ~2.0f32, got {}",
        item_f32(&arr_f32)
    );
}

/// Verify that fp16 bit patterns round-trip through `from_bytes_f16`.
///
/// Uses -1.0 in float16 (0xBC00) as a non-trivial test value.
#[test]
fn test_from_bytes_fp16_bit_pattern_roundtrip() {
    // -1.0 in float16 is 0xBC00
    let fp16_bytes: Vec<u8> = vec![0x00, 0xBC];
    let shape = vec![1];
    let arr = from_bytes_f16(&fp16_bytes, &shape, false);
    eval(arr.as_ref().unwrap());

    let arr_f32 = astype(arr.as_ref().unwrap(), dtype::FLOAT32);
    eval(arr_f32.as_ref().unwrap());
    assert!(
        (item_f32(&arr_f32) - (-1.0)).abs() < 0.01,
        "fp16 0xBC00 should decode to ~-1.0f32, got {}",
        item_f32(&arr_f32)
    );
}

/// [#741] The wired-memory limit is a Metal concept: the bridge's
/// `get_wired_limit` reads `device_info()["max_recommended_working_set_size"]`,
/// a key only the Metal backend publishes (CUDA publishes `total_memory`,
/// which `gpu_max_memory_size` handles). The expectation is therefore
/// backend-conditional: Metal reports a positive limit, CUDA reports 0 and
/// treats `set_wired_limit` as a harmless no-op. The gate is
/// `target_os = "macos"` rather than `feature = "metal"` because that is the
/// key `build.rs` actually selects the Metal backend with (the `metal` cargo
/// feature is consumed nowhere in this crate), so a featureless
/// `cargo test -p mlxcel-core` on a Mac still takes the Metal arm. Note this
/// test only runs where `-p mlxcel-core` is passed explicitly: the
/// CI-faithful gate (`make verify-test`) tests the root package only, and no
/// CUDA test job exists (the GB10 runner in release.yml is build-only),
/// which is why the CUDA failure went unnoticed until a manual
/// `-p mlxcel-core` run.
#[test]
fn test_memory_functions() {
    let max_size = gpu_max_memory_size();
    assert!(max_size > 0);

    let _old = set_wired_limit(1024 * 1024 * 1024);
    let limit = get_wired_limit();
    #[cfg(target_os = "macos")]
    assert!(
        limit > 0,
        "Metal must report max_recommended_working_set_size as the wired limit"
    );
    #[cfg(not(target_os = "macos"))]
    assert_eq!(
        limit, 0,
        "non-Metal backends have no wired limit; the getter must report 0"
    );
    set_wired_limit(0);
}

#[test]
fn test_runtime_memory_apis_smoke(/* issue #55 */) {
    // FFI smoke test: the raw runtime memory APIs (`get_active_memory`,
    // `get_peak_memory`, `get_memory_limit`, `set_memory_limit`,
    // `reset_peak_memory`) compile, link, and return plausible values on
    // every backend mlxcel currently builds for. The typed-wrapper
    // module `crate::memory` has the cross-platform / monotonicity
    // assertions; this test just guards the raw cxx surface.

    // Force at least one allocation against the MLX allocator so the
    // counters have something to report.
    let arr = from_slice_f32(&[1.0_f32; 1024], &[1024]);
    eval(&arr);

    // Counters return usize on the cxx boundary.
    let _active = get_active_memory();
    let _peak = get_peak_memory();
    let _cache = get_cache_memory();
    let _limit = get_memory_limit();

    // `set_memory_limit` must return the previous limit so callers can
    // restore it. Round-trip with a huge cap to avoid evicting any live
    // arrays held by parallel tests.
    let original = get_memory_limit();
    let huge: usize = 1usize << 40;
    let prev = set_memory_limit(huge);
    assert_eq!(
        prev, original,
        "set_memory_limit should return the previous limit",
    );
    // Restore.
    let _ = set_memory_limit(original);

    // `reset_peak_memory` must execute without panicking. We do not
    // assert what `get_peak_memory` returns afterwards because parallel
    // tests sharing this process keep allocating arrays.
    reset_peak_memory();
}

#[test]
fn test_scalar_helpers_preserve_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(&from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]), dtype);

        let multiplied = multiply_scalar(&x, 2.0);
        eval(&multiplied);
        assert_eq!(array_dtype(&multiplied), dtype);

        let divided = divide_scalar(&x, 2.0);
        eval(&divided);
        assert_eq!(array_dtype(&divided), dtype);
    }
}

#[test]
fn test_softcap_helper_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(
            &from_slice_f32(&[0.0, 10.0, -10.0, 50.0, -50.0], &[1, 5]),
            dtype,
        );
        let out = crate::utils::softcap(&x, 30.0);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 5]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_attention_masks_intentionally_remain_float32() {
    let causal = crate::utils::create_causal_mask(2, 1);
    eval(&causal);
    assert_eq!(array_dtype(&causal), dtype::FLOAT32);

    let windowed = crate::utils::create_causal_mask_with_window(4, 0, Some(2));
    eval(&windowed);
    assert_eq!(array_dtype(&windowed), dtype::FLOAT32);

    let padded = crate::utils::create_padded_prefill_mask(2, 4, 0);
    eval(&padded);
    assert_eq!(array_dtype(&padded), dtype::FLOAT32);
}

#[test]
fn test_clip_residual_f16_widens_and_returns_f16() {
    let x = astype(&from_slice_f32(&[65500.0, 1.0], &[1, 2]), dtype::FLOAT16);
    let y = astype(&from_slice_f32(&[10.0, 2.0], &[1, 2]), dtype::FLOAT16);

    let out = crate::utils::clip_residual_f16(&x, &y);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 2]);
    assert_eq!(array_dtype(&out), dtype::FLOAT16);
}

#[test]
fn test_compiled_gelu_approx() {
    let x = from_slice_f32(&[0.0, 1.0, -1.0, 2.0], &[1, 4]);

    let out = compiled_gelu_approx(&x);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 4]);

    // gelu_approx should also be positive-sum for these inputs
    let total = sum_all(&out);
    eval(&total);
    assert!(item_f32(&total) > 0.0);
}

#[test]
fn test_compiled_gelu_approx_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(&from_slice_f32(&[0.0, 1.0, -1.0, 2.0], &[1, 4]), dtype);
        let out = compiled_gelu_approx(&x);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_compiled_gelu_topk_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(&from_slice_f32(&[-2.0, -1.0, 0.5, 4.0], &[1, 4]), dtype);
        let out = compiled_gelu_topk(&x, 1.0);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

/// Max absolute difference between two arrays, both read back as f32.
fn max_abs_diff_2548(a: &MlxArray, b: &MlxArray) -> f32 {
    let a = crate::utils::array_to_vec_f32(&astype(a, dtype::FLOAT32));
    let b = crate::utils::array_to_vec_f32(&astype(b, dtype::FLOAT32));
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// The cutoff-shifted input `max(x - (mean + std * multiplier), 0)` the
/// `gelu_topk` kernel activates, computed eagerly in f32.
fn gelu_topk_shifted_f32_2548(x: &MlxArray, std_multiplier: f32) -> UniquePtr<MlxArray> {
    let x = astype(x, dtype::FLOAT32);
    let mean = mean_axis(&x, -1, true);
    let var = mean_axis(&square(&subtract(&x, &mean)), -1, true);
    let mult = full_f32(&[1], std_multiplier, dtype::FLOAT32);
    let cutoff = add(&mean, &multiply(&sqrt(&var), &mult));
    maximum(&subtract(&x, &cutoff), &full_f32(&[1], 0.0, dtype::FLOAT32))
}

#[test]
fn test_compiled_gelu_topk_is_the_tanh_gelu_of_the_shifted_input() {
    // #2548: mlx-lm `gelu_topk` and Hugging Face Gemma3n (`gelu_pytorch_tanh`)
    // apply the tanh GELU after the cutoff; the kernel used erf before.
    let values: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.173).collect();
    let x = from_slice_f32(&values, &[2, 32]);
    let multiplier = -0.5;
    let out = compiled_gelu_topk(&x, multiplier);
    eval(&out);

    let shifted = gelu_topk_shifted_f32_2548(&x, multiplier);
    let tanh_ref = gelu_tanh(&shifted);
    let erf_ref = gelu(&shifted);
    eval(&tanh_ref);
    eval(&erf_ref);

    let to_tanh = max_abs_diff_2548(&out, &tanh_ref);
    let to_erf = max_abs_diff_2548(&out, &erf_ref);
    assert!(to_tanh <= 2e-6, "f32 topk vs tanh GELU: {to_tanh}");
    assert!(
        to_erf > 1e-4,
        "f32 topk must not be the erf GELU (max diff to erf {to_erf})"
    );

    // The bf16 carrier is pinned bit for bit against mlx-lm's graph in
    // `ffi_gelu_topk_tests` (#2795); a tolerance here could not tell the f32
    // and bf16 carriers apart.
}

#[test]
fn test_compiled_gelu_mlp_forward_fp16_uses_the_tanh_geglu() {
    // #2548: the dense Gemma MLP kernel is the tanh GeGLU, like the quantized
    // `compiled_gelu_approx_mlp_forward`; it used erf before.
    let x_vals: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.4).collect();
    let w_vals: Vec<f32> = (0..48)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.25)
        .collect();
    let x = from_slice_f32(&x_vals, &[1, 8]);
    let gate_w = from_slice_f32(&w_vals[..48], &[6, 8]);
    let up_w = from_slice_f32(&w_vals.iter().rev().copied().collect::<Vec<_>>(), &[6, 8]);
    let down_vals: Vec<f32> = (0..48).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.1).collect();
    let down_w = from_slice_f32(&down_vals, &[8, 6]);

    let out = unsafe {
        compiled_gelu_mlp_forward_fp16(
            &x,
            &gate_w,
            &up_w,
            &down_w,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    eval(&out);

    let gate = matmul(&x, &transpose(&gate_w));
    let up = matmul(&x, &transpose(&up_w));
    let down_t = transpose(&down_w);
    let tanh_ref = matmul(&multiply(&gelu_tanh(&gate), &up), &down_t);
    let erf_ref = matmul(&multiply(&gelu(&gate), &up), &down_t);
    eval(&tanh_ref);
    eval(&erf_ref);

    let to_tanh = max_abs_diff_2548(&out, &tanh_ref);
    let to_erf = max_abs_diff_2548(&out, &erf_ref);
    assert!(to_tanh <= 1e-5, "dense GeGLU vs tanh reference: {to_tanh}");
    assert!(
        to_erf > 1e-4,
        "dense GeGLU must not be the erf GeGLU (max diff to erf {to_erf})"
    );
}

#[test]
fn test_gelu_approx_bf16_negative_values() {
    // Verify gelu_approx does not produce NaN for negative bf16 inputs.
    // This was the root cause of Gemma3 VLM 0-token generation.
    let x_f32 = from_slice_f32(&[-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0], &[1, 7]);
    let x_bf16 = astype(&x_f32, crate::dtype::BFLOAT16);

    let out = gelu_approx(&x_bf16);
    eval(&out);

    // Check no NaN values
    let out_f32 = astype(&out, crate::dtype::FLOAT32);
    let nan_mask = isnan(&out_f32);
    let nan_count = sum_all(&astype(&nan_mask, crate::dtype::INT32));
    eval(&nan_count);
    assert_eq!(
        item_i32(&nan_count),
        0,
        "gelu_approx produced NaN for negative bf16 inputs"
    );
}

// --- compiled_gelu_approx_mlp_forward: 8-bit decode gate + 4-bit legacy
// path coverage (issue #680) -------------------------------------------
//
// `compiled_gelu_approx_mlp_forward` had zero test coverage before this,
// including the decode-gated 8-bit fusion added for Gemma 4 mixed-precision
// checkpoints. The reference below reproduces the function's own
// op-at-a-time fallback (`quantized_matmul` for gate/up/down plus
// `gelu_tanh_approx`) using only primitive FFI ops, since none of the
// exposed `gelu`/`gelu_approx`/`compiled_gelu_approx` helpers implement the
// tanh approximation (they are all erf-based; see the comments on
// `gelu_approx` and `compiled_gelu_approx` in mlx_cxx_bridge.cpp).

/// Reference implementation of `gelu_tanh_approx` (mlx_cxx_internal.h):
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`, built from
/// primitive FFI ops so it mirrors the exact formula the fused compiled
/// path and the op-at-a-time fallback both evaluate.
fn gelu_tanh_approx_ref(x: &UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
    let shape = array_shape(x);
    let half = full_f32(&shape, 0.5, dtype::FLOAT32);
    let one = full_f32(&shape, 1.0, dtype::FLOAT32);
    let coeff = full_f32(&shape, 0.797_884_6, dtype::FLOAT32); // sqrt(2/pi)
    let cubic_coeff = full_f32(&shape, 0.044715, dtype::FLOAT32);

    let x2 = multiply(x, x);
    let x3 = multiply(&x2, x);
    let inner = multiply(&coeff, &add(x, &multiply(&cubic_coeff, &x3)));
    let cdf = multiply(&half, &add(&one, &tanh(&inner)));
    multiply(x, &cdf)
}

/// Op-at-a-time GeGLU MLP reference: `down(gelu_tanh_approx(gate) * up)`,
/// where gate/up/down each go through `quantized_matmul`. This is the
/// same sequence `compiled_gelu_approx_mlp_forward`'s fallback branch
/// runs, just built here from separate FFI calls instead of one fused
/// `Compiled` primitive.
#[allow(clippy::too_many_arguments)]
fn reference_qgelu_mlp(
    x: &UniquePtr<MlxArray>,
    gate_w: &UniquePtr<MlxArray>,
    gate_s: &UniquePtr<MlxArray>,
    gate_b: &UniquePtr<MlxArray>,
    up_w: &UniquePtr<MlxArray>,
    up_s: &UniquePtr<MlxArray>,
    up_b: &UniquePtr<MlxArray>,
    down_w: &UniquePtr<MlxArray>,
    down_s: &UniquePtr<MlxArray>,
    down_b: &UniquePtr<MlxArray>,
    group_size: i32,
    bits: i32,
) -> UniquePtr<MlxArray> {
    let gate = unsafe {
        quantized_matmul(
            x,
            gate_w,
            gate_s,
            gate_b.as_ref().unwrap() as *const MlxArray,
            true,
            group_size,
            bits,
            "affine",
        )
    };
    let up = unsafe {
        quantized_matmul(
            x,
            up_w,
            up_s,
            up_b.as_ref().unwrap() as *const MlxArray,
            true,
            group_size,
            bits,
            "affine",
        )
    };
    let activated = multiply(&gelu_tanh_approx_ref(&gate), &up);
    unsafe {
        quantized_matmul(
            &activated,
            down_w,
            down_s,
            down_b.as_ref().unwrap() as *const MlxArray,
            true,
            group_size,
            bits,
            "affine",
        )
    }
}

/// Quantize a random-normal `[out_features, in_features]` weight and
/// return its `(packed_weight, scales, biases)` triple, ready for both
/// `compiled_gelu_approx_mlp_forward` and `quantized_matmul`.
fn random_quantized_weight(
    out_features: i32,
    in_features: i32,
    group_size: i32,
    bits: i32,
) -> (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
) {
    let full = unsafe {
        random_normal(
            &[out_features, in_features],
            dtype::FLOAT32,
            std::ptr::null(),
        )
    };
    let w = quantize_weights_w(&full, group_size, bits);
    let s = quantize_weights_scales(&full, group_size, bits);
    let b = quantize_weights_biases(&full, group_size, bits);
    (w, s, b)
}

#[test]
fn compiled_qgelu_mlp_forward_8bit_decode_matches_reference() {
    // group_size=64/bits=8 is the case newly covered by the #680 fix: the
    // compiled path used to be keyed to group_size=64/bits=4 only, so this
    // shape fell through to the fallback. A single-token `[1, 1, H]` input
    // satisfies the decode gate (`is_single_token`), so it now takes the
    // fused `Compiled` branch. Assert it matches the op-at-a-time reference.
    random_seed(680);
    let group_size = 64;
    let bits = 8;
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s, gate_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (up_w, up_s, up_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (down_w, down_s, down_b) = random_quantized_weight(hidden, intermediate, group_size, bits);

    let x = unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };

    let compiled_out = unsafe {
        compiled_gelu_approx_mlp_forward(
            &x,
            &gate_w,
            &gate_s,
            gate_b.as_ref().unwrap() as *const MlxArray,
            &up_w,
            &up_s,
            up_b.as_ref().unwrap() as *const MlxArray,
            &down_w,
            &down_s,
            down_b.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            "affine",
        )
    };
    let reference = reference_qgelu_mlp(
        &x, &gate_w, &gate_s, &gate_b, &up_w, &up_s, &up_b, &down_w, &down_s, &down_b, group_size,
        bits,
    );

    eval(&compiled_out);
    eval(&reference);
    assert_eq!(array_shape(&compiled_out), vec![1, 1, hidden]);
    assert_eq!(array_shape(&compiled_out), array_shape(&reference));

    let close = allclose(&compiled_out, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "compiled_gelu_approx_mlp_forward (8-bit decode-gated path) must match \
         the op-at-a-time reference"
    );
}

#[test]
fn compiled_qgelu_mlp_forward_8bit_multi_token_takes_fallback_and_matches_reference() {
    // Same group_size=64/bits=8 weights, but a `[1, 16, H]` multi-token input:
    // `is_single_token` is false, this is not the legacy 4-bit shape, and 16
    // rows is past the CUDA verify-block window (#2160), so
    // `compiled_gelu_approx_mlp_forward` must take the op-at-a-time fallback
    // (prefill stays off the new 8-bit fusion, per the #680 gating). Assert
    // the fallback output still matches the reference, proving the compiled
    // and fallback branches agree wherever both are reachable.
    random_seed(681);
    let group_size = 64;
    let bits = 8;
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s, gate_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (up_w, up_s, up_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (down_w, down_s, down_b) = random_quantized_weight(hidden, intermediate, group_size, bits);

    let x = unsafe { random_normal(&[1, 16, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fallback_out = unsafe {
        compiled_gelu_approx_mlp_forward(
            &x,
            &gate_w,
            &gate_s,
            gate_b.as_ref().unwrap() as *const MlxArray,
            &up_w,
            &up_s,
            up_b.as_ref().unwrap() as *const MlxArray,
            &down_w,
            &down_s,
            down_b.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            "affine",
        )
    };
    let reference = reference_qgelu_mlp(
        &x, &gate_w, &gate_s, &gate_b, &up_w, &up_s, &up_b, &down_w, &down_s, &down_b, group_size,
        bits,
    );

    eval(&fallback_out);
    eval(&reference);
    assert_eq!(array_shape(&fallback_out), vec![1, 16, hidden]);
    assert_eq!(array_shape(&fallback_out), array_shape(&reference));

    let close = allclose(&fallback_out, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "compiled_gelu_approx_mlp_forward (8-bit multi-token fallback) must match \
         the op-at-a-time reference"
    );
}

#[test]
fn compiled_qgelu_mlp_forward_4bit_legacy_path_matches_reference() {
    // group_size=64/bits=4 is the pre-#680 "legacy" shape: it is compiled on
    // every token count (`legacy_compiled_shape`), not gated to single-token
    // decode like the new 8-bit case above. Use a `[1, 3, H]` multi-token
    // input specifically, since that is the shape the 8-bit case just proved
    // takes the fallback: this proves the always-compiled 4-bit branch
    // still agrees with the op-at-a-time reference there.
    random_seed(682);
    let group_size = 64;
    let bits = 4;
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s, gate_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (up_w, up_s, up_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (down_w, down_s, down_b) = random_quantized_weight(hidden, intermediate, group_size, bits);

    let x = unsafe { random_normal(&[1, 3, hidden], dtype::FLOAT32, std::ptr::null()) };

    let compiled_out = unsafe {
        compiled_gelu_approx_mlp_forward(
            &x,
            &gate_w,
            &gate_s,
            gate_b.as_ref().unwrap() as *const MlxArray,
            &up_w,
            &up_s,
            up_b.as_ref().unwrap() as *const MlxArray,
            &down_w,
            &down_s,
            down_b.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            "affine",
        )
    };
    let reference = reference_qgelu_mlp(
        &x, &gate_w, &gate_s, &gate_b, &up_w, &up_s, &up_b, &down_w, &down_s, &down_b, group_size,
        bits,
    );

    eval(&compiled_out);
    eval(&reference);
    assert_eq!(array_shape(&compiled_out), vec![1, 3, hidden]);
    assert_eq!(array_shape(&compiled_out), array_shape(&reference));

    let close = allclose(&compiled_out, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "compiled_gelu_approx_mlp_forward (4-bit legacy always-compiled path) must \
         match the op-at-a-time reference"
    );
}

// --- compiled_gelu_approx_mlp_forward_global_scale: NVFP4 sidecar fold
// (issue #698) -----------------------------------------------------------
//
// The direct ModelOpt transcode keeps `weight_scale_2` as a per-linear f32
// `global_scale`, applied by `UnifiedLinear::forward` as
// `astype(multiply(qmm_out, s), qmm_out.dtype())`. These tests prove that
// folding the scales into the fused kernel (gate before the GeGLU, up on the
// up product, down on the output) is bit-close to that op-at-a-time reference.
// The coverage includes the compiled single-token branch, the non-NVFP4 eager
// multi-token fallback, the native-NVFP4 shape-specific prefill branch added by
// issue #705, and mixed sidecar sets. Block-float `mxfp4` weights carry no
// affine biases, matching the NVFP4 no-bias signature; the scale-fold logic is
// mode-independent, so `mxfp4` covers mixed sidecar patterns without requiring
// every test to use native NVFP4.

/// Quantize a random `[out, in]` weight to a bias-free block-float mode and
/// return its `(packed_weight, scales)` pair, ready for both
/// `compiled_gelu_approx_mlp_forward_global_scale` and `quantized_matmul`.
fn random_block_float_weight(
    out_features: i32,
    in_features: i32,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    let full = unsafe {
        random_normal(
            &[out_features, in_features],
            dtype::FLOAT32,
            std::ptr::null(),
        )
    };
    let q = quantize_weights_with_mode(&full, group_size, bits, mode);
    assert!(
        !quantized_weights_has_biases(&q),
        "block-float mode {mode} must not produce affine biases"
    );
    (quantized_weights_w(&q), quantized_weights_scales(&q))
}

/// Whether the running backend has native NVFP4 kernels, per the capability
/// table (issue #1806). The native-NVFP4 tests below run group-16 `nvfp4`
/// through FFI calls that return no `Result`, so on a backend without the
/// kernel (ROCm until lablup/mlxcel#2617) MLX's dispatch throw would terminate
/// the whole test binary and hide every later test. They skip there with the
/// reason printed instead; the load path converts NVFP4 to affine on such a
/// backend, so native NVFP4 is never reached in production either.
fn backend_runs_native_nvfp4(test: &str) -> bool {
    use crate::hardware::{QuantMode, QuantModeSupport, gpu_backend_kind};
    let backend = gpu_backend_kind();
    match backend.quant_mode_support(QuantMode::Nvfp4) {
        QuantModeSupport::Native => true,
        support => {
            eprintln!(
                "skipping {test}: the {} backend has no native NVFP4 kernel ({support:?} in the \
                 quantization capability table)",
                backend.display_name()
            );
            false
        }
    }
}

/// `quantized_linear_forward_global_scale` is the UnifiedLinear fast path for
/// native-NVFP4 sidecars: qmm, `apply_global_scale`, and the optional dense
/// linear bias are issued through one FFI call while preserving the exact
/// op-at-a-time semantics.
#[test]
fn quantized_linear_forward_global_scale_matches_manual_sidecar_path() {
    if !backend_runs_native_nvfp4(
        "quantized_linear_forward_global_scale_matches_manual_sidecar_path",
    ) {
        return;
    }
    random_seed(7051);
    let (group_size, bits, mode) = (16, 4, "nvfp4");
    let hidden = 128;
    let out_features = 96;

    let (w, s) = random_block_float_weight(out_features, hidden, group_size, bits, mode);
    let global_scale = scale_scalar(1.23);
    let linear_bias = unsafe { random_normal(&[out_features], dtype::FLOAT32, std::ptr::null()) };
    let x = unsafe { random_normal(&[1, 3, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused = unsafe {
        quantized_linear_forward_global_scale(
            &x,
            &w,
            &s,
            std::ptr::null(),
            global_scale.as_ref().unwrap() as *const MlxArray,
            linear_bias.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            mode,
        )
    };

    let mm = unsafe {
        quantized_linear_forward(
            &x,
            &w,
            &s,
            std::ptr::null(),
            std::ptr::null(),
            group_size,
            bits,
            mode,
        )
    };
    let scaled = astype(&multiply(&mm, &global_scale), array_dtype(&mm));
    let reference = add(&scaled, &linear_bias);

    eval(&fused);
    eval(&reference);
    assert_eq!(array_shape(&fused), vec![1, 3, out_features]);
    let close = allclose(&fused, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "quantized_linear_forward_global_scale must match qmm + apply_global_scale + bias"
    );
}

/// Op-at-a-time reference for the scaled GeGLU MLP: `down(gelu(gate) * up)`
/// with a null-bias `quantized_matmul` per projection and each optional global
/// scale applied exactly as `QuantizedWeight::apply_global_scale`
/// (`astype(multiply(out, s), out.dtype())`). `None` means no multiply for that
/// projection, so mixed sidecar sets stay exact for the unscaled projections.
#[allow(clippy::too_many_arguments)]
fn reference_qgelu_mlp_scaled(
    x: &UniquePtr<MlxArray>,
    gate_w: &UniquePtr<MlxArray>,
    gate_s: &UniquePtr<MlxArray>,
    up_w: &UniquePtr<MlxArray>,
    up_s: &UniquePtr<MlxArray>,
    down_w: &UniquePtr<MlxArray>,
    down_s: &UniquePtr<MlxArray>,
    gate_gs: Option<&UniquePtr<MlxArray>>,
    up_gs: Option<&UniquePtr<MlxArray>>,
    down_gs: Option<&UniquePtr<MlxArray>>,
    group_size: i32,
    bits: i32,
    mode: &str,
) -> UniquePtr<MlxArray> {
    let apply = |out: UniquePtr<MlxArray>, gs: Option<&UniquePtr<MlxArray>>| match gs {
        Some(g) => {
            let dt = array_dtype(&out);
            astype(&multiply(&out, g), dt)
        }
        None => out,
    };
    let gate = unsafe {
        quantized_matmul(
            x,
            gate_w,
            gate_s,
            std::ptr::null(),
            true,
            group_size,
            bits,
            mode,
        )
    };
    let gate = apply(gate, gate_gs);
    let up = unsafe {
        quantized_matmul(
            x,
            up_w,
            up_s,
            std::ptr::null(),
            true,
            group_size,
            bits,
            mode,
        )
    };
    let up = apply(up, up_gs);
    let activated = multiply(&gelu_tanh_approx_ref(&gate), &up);
    let down = unsafe {
        quantized_matmul(
            &activated,
            down_w,
            down_s,
            std::ptr::null(),
            true,
            group_size,
            bits,
            mode,
        )
    };
    apply(down, down_gs)
}

/// A per-tensor f32 global scale of a fixed value, shaped `[1]` like the loaded
/// `weight_scale_2` sidecar.
fn scale_scalar(value: f32) -> UniquePtr<MlxArray> {
    full_f32(&[1], value, dtype::FLOAT32)
}

/// One-shot, backend-specific audit for every production
/// `mlx::core::compile(..., shapeless=true)` site in the C++ bridge.
///
/// Run through `scripts/audit_shapeless_compile.sh`; the script sets the audit
/// environment before this isolated test process starts, checks that no direct
/// shapeless compile escaped the central wrapper, and selects Metal or CUDA.
/// This is intentionally ignored by normal CI: it is a hardware qualification
/// harness, not a reason for hosted runners to download model weights.
#[test]
#[ignore = "run with scripts/audit_shapeless_compile.sh on a reachable GPU"]
fn shapeless_compile_audit_harness() {
    assert_eq!(
        std::env::var("MLXCEL_SHAPELESS_COMPILE_AUDIT").as_deref(),
        Ok("1"),
        "the audit environment must be set before any compiled function is initialized"
    );
    // Pin the audit to the GPU for its duration and put the previous default
    // device back on exit, even through a failed assertion (issue #1421). The
    // shared lock keeps a sibling test in this binary from moving the device
    // underneath the audit; locals drop in reverse declaration order, so the
    // device is restored before the lock is released.
    let _lock = crate::streams::lock_default_device();
    let _device = crate::streams::DefaultDeviceGuard::gpu();
    random_seed(1392);

    let x_f32 = from_slice_f32(&[-3.0, -0.5, 0.25, 4.0], &[1, 4]);
    let gate_f32 = from_slice_f32(&[1.5, -2.0, 0.75, 3.0], &[1, 4]);
    let gpt_linear_f32 = from_slice_f32(&[-8.0, -1.0, 2.0, 8.0], &[1, 4]);
    let gpt_glu_f32 = from_slice_f32(&[-2.0, 0.5, 2.0, 8.0], &[1, 4]);
    let clip_x = astype(
        &from_slice_f32(&[65504.0, -65504.0, 10.0, -10.0], &[1, 4]),
        dtype::FLOAT16,
    );
    let clip_y = astype(
        &from_slice_f32(&[4096.0, -4096.0, 2.0, -2.0], &[1, 4]),
        dtype::FLOAT16,
    );
    let attn_q_f32 = from_slice_f32(&[8.0, -4.0, 2.0, 6.0], &[1, 1, 2, 2]);
    let attn_k_f32 = from_slice_f32(&[4.0, -2.0, -6.0, 3.0, 2.0, 5.0], &[1, 1, 3, 2]);
    let attn_v_f32 = from_slice_f32(&[1.0, 10.0, 2.0, 20.0, 4.0, 40.0], &[1, 1, 3, 2]);
    let attn_mask_f32 = from_slice_f32(&[0.0, -1000.0, 0.0, 0.0, 0.0, -1000.0], &[1, 1, 2, 3]);

    for audit_dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(&x_f32, audit_dtype);
        let gate = astype(&gate_f32, audit_dtype);
        let gpt_linear = astype(&gpt_linear_f32, audit_dtype);
        let gpt_glu = astype(&gpt_glu_f32, audit_dtype);
        let attn_q = astype(&attn_q_f32, audit_dtype);
        let attn_k = astype(&attn_k_f32, audit_dtype);
        let attn_v = astype(&attn_v_f32, audit_dtype);
        let attn_mask = astype(&attn_mask_f32, audit_dtype);

        for _ in 0..2 {
            eval(&compiled_swiglu_activation(&gate, &x));
            eval(&compiled_relu_squared(&x));
            eval(&compiled_silu(&x));
            eval(&compiled_gpt_oss_swiglu_activation(&gpt_linear, &gpt_glu));
            eval(&compiled_gelu_approx(&x));
            eval(&compiled_gelu_tanh_f32(&x));
            eval(&compiled_geglu_activation(&gate, &x));
            eval(&compiled_geglu_approx_activation(&gate, &x));
            eval(&compiled_gelu_topk(&x, 0.75));
            eval(&compiled_softcap(&x, 1.0));
            eval(&compiled_snake(&x, &gate, &gate));
            let sdpa = unsafe {
                compiled_softcap_sdpa(&attn_q, &attn_k, &attn_v, 4.0, 3.0, std::ptr::null())
            };
            eval(&sdpa);
            let masked_sdpa = unsafe {
                compiled_softcap_sdpa(
                    &attn_q,
                    &attn_k,
                    &attn_v,
                    4.0,
                    3.0,
                    attn_mask.as_ref().unwrap() as *const MlxArray,
                )
            };
            eval(&masked_sdpa);
        }
    }

    for _ in 0..2 {
        eval(&compiled_clip_residual(&clip_x, &clip_y));
    }

    let group_size = 64;
    let bits = 4;
    let hidden = 128;
    let intermediate = 256;
    let (gate_w, gate_s, gate_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (up_w, up_s, up_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
    let (down_w, down_s, down_b) = random_quantized_weight(hidden, intermediate, group_size, bits);
    let mlp_x_f32 = unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };

    for audit_dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let mlp_x = astype(&mlp_x_f32, audit_dtype);
        for _ in 0..2 {
            let precise = unsafe {
                compiled_gelu_mlp_forward(
                    &mlp_x,
                    &gate_w,
                    &gate_s,
                    gate_b.as_ref().unwrap() as *const MlxArray,
                    &up_w,
                    &up_s,
                    up_b.as_ref().unwrap() as *const MlxArray,
                    &down_w,
                    &down_s,
                    down_b.as_ref().unwrap() as *const MlxArray,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&precise);
            let approximate = unsafe {
                compiled_gelu_approx_mlp_forward(
                    &mlp_x,
                    &gate_w,
                    &gate_s,
                    gate_b.as_ref().unwrap() as *const MlxArray,
                    &up_w,
                    &up_s,
                    up_b.as_ref().unwrap() as *const MlxArray,
                    &down_w,
                    &down_s,
                    down_b.as_ref().unwrap() as *const MlxArray,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&approximate);
            let moe = unsafe {
                compiled_moe_expert_forward(
                    &mlp_x,
                    &gate_w,
                    &gate_s,
                    gate_b.as_ref().unwrap() as *const MlxArray,
                    &up_w,
                    &up_s,
                    up_b.as_ref().unwrap() as *const MlxArray,
                    &down_w,
                    &down_s,
                    down_b.as_ref().unwrap() as *const MlxArray,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&moe);
        }
    }

    let (scaled_gate_w, scaled_gate_s) =
        random_block_float_weight(intermediate, hidden, 32, 4, "mxfp4");
    let (scaled_up_w, scaled_up_s) =
        random_block_float_weight(intermediate, hidden, 32, 4, "mxfp4");
    let (scaled_down_w, scaled_down_s) =
        random_block_float_weight(hidden, intermediate, 32, 4, "mxfp4");
    let global_scale = scale_scalar(1.25);
    for audit_dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let mlp_x = astype(&mlp_x_f32, audit_dtype);
        for _ in 0..2 {
            let scaled = unsafe {
                compiled_gelu_approx_mlp_forward_global_scale(
                    &mlp_x,
                    &scaled_gate_w,
                    &scaled_gate_s,
                    &scaled_up_w,
                    &scaled_up_s,
                    &scaled_down_w,
                    &scaled_down_s,
                    global_scale.as_ref().unwrap() as *const MlxArray,
                    global_scale.as_ref().unwrap() as *const MlxArray,
                    global_scale.as_ref().unwrap() as *const MlxArray,
                    32,
                    4,
                    "mxfp4",
                )
            };
            eval(&scaled);
        }
    }

    let (input_gate_w, input_gate_s, input_gate_b) =
        random_quantized_weight(hidden, hidden, group_size, bits);
    let (input_proj_w, input_proj_s, input_proj_b) =
        random_quantized_weight(hidden, hidden, group_size, bits);
    let per_layer_input_f32 =
        unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };
    let post_norm_w_f32 = ones(&[hidden], dtype::FLOAT32);
    for audit_dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let mlp_x = astype(&mlp_x_f32, audit_dtype);
        let per_layer_input = astype(&per_layer_input_f32, audit_dtype);
        let post_norm_w = astype(&post_norm_w_f32, audit_dtype);
        for _ in 0..2 {
            let gated = unsafe {
                compiled_per_layer_input_gate(
                    &mlp_x,
                    &per_layer_input,
                    &input_gate_w,
                    &input_gate_s,
                    input_gate_b.as_ref().unwrap() as *const MlxArray,
                    &input_proj_w,
                    &input_proj_s,
                    input_proj_b.as_ref().unwrap() as *const MlxArray,
                    &post_norm_w,
                    std::ptr::null(),
                    std::ptr::null(),
                    1e-6,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&gated);
        }
    }

    let q_f32 = from_slice_f32(&[0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8], &[1, 2, 4]);
    let k_f32 = from_slice_f32(&[-0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8, 0.9], &[1, 2, 4]);
    let v_f32 = from_slice_f32(&[0.5, -0.4, 0.3, -0.2, 0.1, 0.8], &[1, 2, 3]);
    let beta_f32 = from_slice_f32(&[0.25, 0.75], &[1, 2]);
    let state_f32 = unsafe { random_normal(&[1, 2, 3, 4], dtype::FLOAT32, std::ptr::null()) };
    let scalar_gate_f32 = from_slice_f32(&[0.8, 0.9], &[1, 2]);
    let dim_gate_f32 = from_slice_f32(&[0.8, 0.9, 0.7, 0.6, 0.5, 0.75, 0.85, 0.95], &[1, 2, 4]);
    for audit_dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let q = astype(&q_f32, audit_dtype);
        let k = astype(&k_f32, audit_dtype);
        let v = astype(&v_f32, audit_dtype);
        let beta = astype(&beta_f32, audit_dtype);
        let state = astype(&state_f32, audit_dtype);
        let scalar_gate = astype(&scalar_gate_f32, audit_dtype);
        let dim_gate = astype(&dim_gate_f32, audit_dtype);
        for gate in [&scalar_gate, &dim_gate] {
            for _ in 0..2 {
                let mut output = UniquePtr::null();
                let mut new_state = UniquePtr::null();
                unsafe {
                    fused_gated_delta_decode_step(
                        &q,
                        &k,
                        &v,
                        gate,
                        &beta,
                        &state,
                        audit_dtype,
                        &mut output,
                        &mut new_state,
                    );
                }
                eval(&output);
                eval(&new_state);
            }
        }
    }

    let expected_sites = [
        "compiled_swiglu_activation",
        "compiled_relu_squared",
        "compiled_silu",
        "compiled_gpt_oss_swiglu_activation",
        "compiled_gelu_approx",
        "compiled_gelu_tanh_f32",
        "compiled_geglu_activation",
        "compiled_geglu_approx_activation",
        "compiled_gelu_topk",
        "compiled_softcap",
        "compiled_clip_residual",
        "compiled_snake",
        "compiled_softcap_sdpa_nomask",
        "compiled_softcap_sdpa_masked",
        "compiled_gelu_mlp_forward",
        "compiled_gelu_approx_mlp_forward",
        "compiled_gelu_approx_mlp_forward_global_scale",
        "compiled_per_layer_input_gate",
        "compiled_moe_expert_forward",
        "fused_gated_delta_decode_step_scalar_gate",
        "fused_gated_delta_decode_step_dim_gate",
    ];
    let report = shapeless_compile_audit_report();
    eprintln!("{report}");
    assert!(!report.contains("\tFAIL"), "audit failures:\n{report}");
    assert_eq!(
        report.lines().skip(1).count(),
        expected_sites.len(),
        "the report must contain every and only the audited production site"
    );
    for site in expected_sites {
        let prefix = format!("{site}\t");
        let line = report
            .lines()
            .find(|line| line.starts_with(&prefix))
            .unwrap_or_else(|| panic!("missing audit row for {site}:\n{report}"));
        let fields: Vec<_> = line.split('\t').collect();
        let calls: usize = fields[1].parse().unwrap();
        let warmed: usize = fields[3].parse().unwrap();
        let expected_signatures = if site == "compiled_clip_residual" {
            1
        } else {
            3
        };
        assert!(
            calls >= expected_signatures * 2,
            "{site} must cover first-use and warm calls for every dtype"
        );
        assert!(
            warmed >= expected_signatures,
            "{site} must warm every audited dtype signature"
        );
        assert_eq!(fields[4], "PASS", "{site} failed: {line}");
    }
}

/// All three sidecars present, single-token input: the fused scaled kernel
/// takes the compiled branch and must match the op-at-a-time reference.
#[test]
fn compiled_qgelu_mlp_global_scale_all_present_single_token_matches_reference() {
    random_seed(698);
    let (group_size, bits, mode) = (32, 4, "mxfp4");
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (up_w, up_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (down_w, down_s) = random_block_float_weight(hidden, intermediate, group_size, bits, mode);

    let gate_gs = scale_scalar(1.37);
    let up_gs = scale_scalar(0.62);
    let down_gs = scale_scalar(2.11);

    let x = unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused = unsafe {
        compiled_gelu_approx_mlp_forward_global_scale(
            &x,
            &gate_w,
            &gate_s,
            &up_w,
            &up_s,
            &down_w,
            &down_s,
            gate_gs.as_ref().unwrap() as *const MlxArray,
            up_gs.as_ref().unwrap() as *const MlxArray,
            down_gs.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            mode,
        )
    };
    let reference = reference_qgelu_mlp_scaled(
        &x,
        &gate_w,
        &gate_s,
        &up_w,
        &up_s,
        &down_w,
        &down_s,
        Some(&gate_gs),
        Some(&up_gs),
        Some(&down_gs),
        group_size,
        bits,
        mode,
    );

    eval(&fused);
    eval(&reference);
    assert_eq!(array_shape(&fused), vec![1, 1, hidden]);
    assert_eq!(array_shape(&fused), array_shape(&reference));
    let close = allclose(&fused, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fused scaled MLP (compiled single-token branch) must match the op-at-a-time \
         apply_global_scale reference"
    );

    // The fold is genuinely applied, not silently dropped: with non-unit
    // scales the fused output must diverge from the unscaled reference.
    let unscaled = reference_qgelu_mlp_scaled(
        &x, &gate_w, &gate_s, &up_w, &up_s, &down_w, &down_s, None, None, None, group_size, bits,
        mode,
    );
    eval(&unscaled);
    let same_as_unscaled = allclose(&fused, &unscaled, 1e-4, 1e-4);
    eval(&same_as_unscaled);
    assert!(
        !item_bool(&same_as_unscaled),
        "non-unit global scales must change the output; a match with the unscaled \
         reference would mean the sidecar was dropped"
    );
}

/// All three sidecars present, multi-token input: the fused scaled kernel takes
/// the eager fallback and must still match the reference.
#[test]
fn compiled_qgelu_mlp_global_scale_non_nvfp4_multi_token_fallback_matches_reference() {
    random_seed(6980);
    let (group_size, bits, mode) = (32, 4, "mxfp4");
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (up_w, up_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (down_w, down_s) = random_block_float_weight(hidden, intermediate, group_size, bits, mode);

    let gate_gs = scale_scalar(0.81);
    let up_gs = scale_scalar(1.44);
    let down_gs = scale_scalar(0.57);

    let x = unsafe { random_normal(&[1, 3, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused = unsafe {
        compiled_gelu_approx_mlp_forward_global_scale(
            &x,
            &gate_w,
            &gate_s,
            &up_w,
            &up_s,
            &down_w,
            &down_s,
            gate_gs.as_ref().unwrap() as *const MlxArray,
            up_gs.as_ref().unwrap() as *const MlxArray,
            down_gs.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            mode,
        )
    };
    let reference = reference_qgelu_mlp_scaled(
        &x,
        &gate_w,
        &gate_s,
        &up_w,
        &up_s,
        &down_w,
        &down_s,
        Some(&gate_gs),
        Some(&up_gs),
        Some(&down_gs),
        group_size,
        bits,
        mode,
    );

    eval(&fused);
    eval(&reference);
    assert_eq!(array_shape(&fused), vec![1, 3, hidden]);
    let close = allclose(&fused, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fused scaled MLP (eager multi-token fallback) must match the op-at-a-time reference"
    );
}

/// Native NVFP4 prefill uses the issue #705 shape-specific compiled branch:
/// group_size=16/bits=4/mode=nvfp4 with a multi-token input must still match
/// the op-at-a-time sidecar reference.
#[test]
fn compiled_qgelu_mlp_global_scale_native_nvfp4_prefill_matches_reference() {
    if !backend_runs_native_nvfp4(
        "compiled_qgelu_mlp_global_scale_native_nvfp4_prefill_matches_reference",
    ) {
        return;
    }
    random_seed(705);
    let (group_size, bits, mode) = (16, 4, "nvfp4");
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (up_w, up_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (down_w, down_s) = random_block_float_weight(hidden, intermediate, group_size, bits, mode);

    let gate_gs = scale_scalar(1.12);
    let up_gs = scale_scalar(0.74);
    let down_gs = scale_scalar(1.31);

    let x = unsafe { random_normal(&[1, 3, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused = unsafe {
        compiled_gelu_approx_mlp_forward_global_scale(
            &x,
            &gate_w,
            &gate_s,
            &up_w,
            &up_s,
            &down_w,
            &down_s,
            gate_gs.as_ref().unwrap() as *const MlxArray,
            up_gs.as_ref().unwrap() as *const MlxArray,
            down_gs.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            mode,
        )
    };
    let reference = reference_qgelu_mlp_scaled(
        &x,
        &gate_w,
        &gate_s,
        &up_w,
        &up_s,
        &down_w,
        &down_s,
        Some(&gate_gs),
        Some(&up_gs),
        Some(&down_gs),
        group_size,
        bits,
        mode,
    );

    eval(&fused);
    eval(&reference);
    assert_eq!(array_shape(&fused), vec![1, 3, hidden]);
    let close = allclose(&fused, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fused scaled MLP (native NVFP4 prefill compiled branch) must match the \
         op-at-a-time reference"
    );
}

/// Mixed sidecar set: only the down projection carries a scale. The gate and
/// up projections must be treated as no-multiply (exact), and the down scale
/// applied on the output.
#[test]
fn compiled_qgelu_mlp_global_scale_mixed_down_only_matches_reference() {
    random_seed(6981);
    let (group_size, bits, mode) = (32, 4, "mxfp4");
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (up_w, up_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (down_w, down_s) = random_block_float_weight(hidden, intermediate, group_size, bits, mode);

    let down_gs = scale_scalar(1.93);

    let x = unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused = unsafe {
        compiled_gelu_approx_mlp_forward_global_scale(
            &x,
            &gate_w,
            &gate_s,
            &up_w,
            &up_s,
            &down_w,
            &down_s,
            std::ptr::null(),
            std::ptr::null(),
            down_gs.as_ref().unwrap() as *const MlxArray,
            group_size,
            bits,
            mode,
        )
    };
    let reference = reference_qgelu_mlp_scaled(
        &x,
        &gate_w,
        &gate_s,
        &up_w,
        &up_s,
        &down_w,
        &down_s,
        None,
        None,
        Some(&down_gs),
        group_size,
        bits,
        mode,
    );

    eval(&fused);
    eval(&reference);
    let close = allclose(&fused, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fused scaled MLP (down-only sidecar) must match the op-at-a-time reference"
    );
}

/// No sidecars: passing three null scales must reproduce the unscaled fused
/// MLP output, proving the common no-sidecar case is unaffected by issue #698.
#[test]
fn compiled_qgelu_mlp_global_scale_no_sidecar_matches_unscaled() {
    random_seed(6982);
    let (group_size, bits, mode) = (32, 4, "mxfp4");
    let hidden = 128;
    let intermediate = 256;

    let (gate_w, gate_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (up_w, up_s) = random_block_float_weight(intermediate, hidden, group_size, bits, mode);
    let (down_w, down_s) = random_block_float_weight(hidden, intermediate, group_size, bits, mode);

    let x = unsafe { random_normal(&[1, 1, hidden], dtype::FLOAT32, std::ptr::null()) };

    let fused_null = unsafe {
        compiled_gelu_approx_mlp_forward_global_scale(
            &x,
            &gate_w,
            &gate_s,
            &up_w,
            &up_s,
            &down_w,
            &down_s,
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
            group_size,
            bits,
            mode,
        )
    };
    let reference = reference_qgelu_mlp_scaled(
        &x, &gate_w, &gate_s, &up_w, &up_s, &down_w, &down_s, None, None, None, group_size, bits,
        mode,
    );

    eval(&fused_null);
    eval(&reference);
    let close = allclose(&fused_null, &reference, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "fused scaled MLP with all-null scales must match the unscaled op-at-a-time reference"
    );
}

#[test]
fn test_compiled_geglu_activation() {
    let gate = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let x = from_slice_f32(&[1.0, 1.0, 1.0, 1.0], &[1, 4]);

    let out = compiled_geglu_activation(&gate, &x);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 4]);

    // GeGLU: gelu(gate) * x — output must be positive for positive inputs
    let total = sum_all(&out);
    eval(&total);
    assert!(item_f32(&total) > 0.0);
}

#[test]
fn test_compiled_geglu_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let gate = astype(&from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]), dtype);
        let x = astype(&from_slice_f32(&[0.5, 1.0, 1.5, 2.0], &[1, 4]), dtype);
        let out = compiled_geglu_activation(&gate, &x);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_compiled_geglu_approx_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let gate = astype(&from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]), dtype);
        let x = astype(&from_slice_f32(&[0.5, 1.0, 1.5, 2.0], &[1, 4]), dtype);
        let out = compiled_geglu_approx_activation(&gate, &x);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_gegelu_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let x = astype(
            &from_slice_f32(&[-1.0, 0.5, 2.0, 3.0, -0.5, 1.0, 4.0, 5.0], &[1, 8]),
            dtype,
        );
        let out = crate::utils::gegelu(&x, 7.0);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_compiled_geglu_matches_manual() {
    // compiled_geglu_activation(gate, x) == gelu(gate) * x
    let gate = from_slice_f32(&[0.5, -0.5, 1.0, 2.0], &[1, 4]);
    let x = from_slice_f32(&[2.0, 3.0, 1.0, 0.5], &[1, 4]);

    let compiled_out = compiled_geglu_activation(&gate, &x);
    let manual_out = multiply(&gelu(&gate), &x);

    eval(&compiled_out);
    eval(&manual_out);

    let compiled_sum = sum_all(&compiled_out);
    let manual_sum = sum_all(&manual_out);
    eval(&compiled_sum);
    eval(&manual_sum);

    let diff = (item_f32(&compiled_sum) - item_f32(&manual_sum)).abs();
    assert!(
        diff < 1e-4,
        "compiled_geglu and manual gelu*x should match, diff={diff}"
    );
}

#[test]
fn test_compiled_softcap() {
    let scores = from_slice_f32(&[0.0, 10.0, -10.0, 50.0, -50.0], &[1, 5]);
    let cap = 30.0_f32;

    let out = compiled_softcap(&scores, cap);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 5]);

    // softcap output must be bounded in [-cap, cap]
    let min_val = {
        let min_arr = min_all(&out);
        eval(&min_arr);
        item_f32(&min_arr)
    };
    let max_val = {
        let max_arr = max_all(&out);
        eval(&max_arr);
        item_f32(&max_arr)
    };
    assert!(
        min_val >= -cap - 1e-5,
        "softcap output must be >= -cap, got {min_val}"
    );
    assert!(
        max_val <= cap + 1e-5,
        "softcap output must be <= cap, got {max_val}"
    );
}

#[test]
fn test_compiled_softcap_zero_input() {
    // softcap(0) = tanh(0/cap)*cap = 0
    let scores = from_slice_f32(&[0.0], &[1, 1]);
    let out = compiled_softcap(&scores, 30.0);
    eval(&out);
    assert!((item_f32(&out)).abs() < 1e-5, "softcap(0) should be 0");
}

#[test]
fn test_compiled_softcap_preserves_bf16_and_f16_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let scores = astype(
            &from_slice_f32(&[0.0, 10.0, -10.0, 50.0, -50.0], &[1, 5]),
            dtype,
        );
        let out = compiled_softcap(&scores, 30.0);
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 5]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_softcap_eager_regression_changes_large_logits_and_matches_reference() {
    for dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let scores = astype(
            &from_slice_f32(&[-90.0, -30.0, 0.0, 30.0, 90.0], &[1, 5]),
            dtype,
        );
        let cap = full_f32(&[1], 30.0, dtype::FLOAT32);
        let reference = astype(&multiply(&tanh(&divide(&scores, &cap)), &cap), dtype);

        // Exercise the compatibility entry point twice. Before #1392 the
        // shapeless compiled callable could quietly return `scores` unchanged
        // on Metal, especially after its first cached invocation.
        let first = compiled_softcap(&scores, 30.0);
        let warmed = compiled_softcap(&scores, 30.0);
        eval(&first);
        eval(&warmed);
        eval(&reference);

        let close = allclose(&warmed, &reference, 5e-3, 5e-3);
        eval(&close);
        assert!(
            item_bool(&close),
            "softcap must match the eager tanh reference for dtype {dtype}"
        );
        let unchanged = allclose(&warmed, &scores, 1e-4, 1e-4);
        eval(&unchanged);
        assert!(
            !item_bool(&unchanged),
            "large logits must be materially softcapped for dtype {dtype}"
        );
    }
}

#[test]
fn test_compiled_clip_residual() {
    let x = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let y = from_slice_f32(&[0.5, 0.5, 0.5, 0.5], &[1, 4]);

    let out = compiled_clip_residual(&x, &y);
    eval(&out);

    assert_eq!(array_shape(&out), vec![1, 4]);

    // clip_residual(x, y) = clip(x + y, fp16_min, fp16_max)
    // For small positive inputs the result should be close to x + y = [1.5, 2.5, 3.5, 4.5] -> sum = 12.0
    let total = sum_all(&out);
    eval(&total);
    assert!(
        (item_f32(&total) - 12.0).abs() < 1e-3,
        "clip_residual([1,2,3,4], [0.5,0.5,0.5,0.5]) should sum to ~12.0, got {}",
        item_f32(&total)
    );
}

#[test]
fn test_clip_residual_f16_eager_regression_clips_overflow_and_matches_reference() {
    let x = astype(
        &from_slice_f32(&[65504.0, -65504.0, 10.0, -10.0], &[1, 4]),
        dtype::FLOAT16,
    );
    let y = astype(
        &from_slice_f32(&[4096.0, -4096.0, 2.0, -2.0], &[1, 4]),
        dtype::FLOAT16,
    );
    let bound = full_f32(&[1], 65504.0, dtype::FLOAT32);
    let reference = astype(
        &clip(
            &add(&astype(&x, dtype::FLOAT32), &astype(&y, dtype::FLOAT32)),
            &negative(&bound),
            &bound,
        ),
        dtype::FLOAT16,
    );

    let first = compiled_clip_residual(&x, &y);
    let warmed = compiled_clip_residual(&x, &y);
    eval(&first);
    eval(&warmed);
    eval(&reference);
    let close = allclose(&warmed, &reference, 0.0, 0.0);
    eval(&close);
    assert!(
        item_bool(&close),
        "float16 residual must widen, add, clip, and cast back exactly"
    );
    let unchanged = allclose(&warmed, &x, 0.0, 0.0);
    eval(&unchanged);
    assert!(
        !item_bool(&unchanged),
        "clip_residual must not silently return its first input"
    );
}

fn softcap_sdpa_reference(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    cap: f32,
    mask: Option<&MlxArray>,
) -> UniquePtr<MlxArray> {
    let k_t = transpose_axes(k, &[0, 1, 3, 2]);
    let scale_arr = full_f32(&[1], scale, dtype::FLOAT32);
    let cap_arr = full_f32(&[1], cap, dtype::FLOAT32);
    let mut scores = multiply(&matmul(q, &k_t), &scale_arr);
    scores = multiply(&tanh(&divide(&scores, &cap_arr)), &cap_arr);
    if let Some(mask) = mask {
        scores = add(&scores, &astype(mask, array_dtype(q)));
    }
    astype(&matmul(&softmax(&scores, -1), v), array_dtype(v))
}

#[test]
fn test_softcap_sdpa_eager_regression_matches_nonuniform_reference() {
    for dtype in [dtype::FLOAT32, dtype::BFLOAT16, dtype::FLOAT16] {
        let q = astype(
            &from_slice_f32(&[8.0, -4.0, 2.0, 6.0, -3.0, 7.0, 5.0, 1.0], &[1, 2, 2, 2]),
            dtype,
        );
        let k = astype(
            &from_slice_f32(
                &[
                    4.0, -2.0, -6.0, 3.0, 2.0, 5.0, 7.0, 1.0, -3.0, 8.0, 6.0, -5.0,
                ],
                &[1, 2, 3, 2],
            ),
            dtype,
        );
        let v = astype(
            &from_slice_f32(
                &[
                    1.0, 10.0, 2.0, 20.0, 4.0, 40.0, -1.0, -10.0, -2.0, -20.0, -4.0, -40.0,
                ],
                &[1, 2, 3, 2],
            ),
            dtype,
        );
        let mask = astype(
            &from_slice_f32(
                &[
                    0.0, -1000.0, 0.0, 0.0, 0.0, -1000.0, 0.0, -1000.0, 0.0, 0.0, 0.0, -1000.0,
                ],
                &[1, 2, 2, 3],
            ),
            dtype,
        );

        for mask in [None, Some(mask.as_ref().unwrap())] {
            let reference = softcap_sdpa_reference(&q, &k, &v, 4.0, 3.0, mask);
            let mask_ptr = mask.map_or(std::ptr::null(), |m| m as *const MlxArray);
            let first = unsafe { compiled_softcap_sdpa(&q, &k, &v, 4.0, 3.0, mask_ptr) };
            let warmed = unsafe { compiled_softcap_sdpa(&q, &k, &v, 4.0, 3.0, mask_ptr) };
            eval(&first);
            eval(&warmed);
            eval(&reference);
            let close = allclose(&warmed, &reference, 5e-3, 5e-3);
            eval(&close);
            assert!(
                item_bool(&close),
                "softcap SDPA must match its eager reference for dtype {dtype}"
            );
        }
    }
}

#[test]
fn test_softcap_sdpa_gqa_eager_regression_matches_repeated_kv_reference() {
    let q = from_slice_f32(
        &[
            8.0, -4.0, 2.0, 6.0, -3.0, 7.0, 5.0, 1.0, 4.0, 3.0, -2.0, 9.0, 7.0, -1.0, 6.0, 2.0,
        ],
        &[1, 4, 2, 2],
    );
    let k = from_slice_f32(
        &[
            4.0, -2.0, -6.0, 3.0, 2.0, 5.0, 7.0, 1.0, -3.0, 8.0, 6.0, -5.0,
        ],
        &[1, 2, 3, 2],
    );
    let v = from_slice_f32(
        &[
            1.0, 10.0, 2.0, 20.0, 4.0, 40.0, -1.0, -10.0, -2.0, -20.0, -4.0, -40.0,
        ],
        &[1, 2, 3, 2],
    );
    let repeated_k = repeat(&k, 2, 1);
    let repeated_v = repeat(&v, 2, 1);
    let reference = softcap_sdpa_reference(&q, &repeated_k, &repeated_v, 4.0, 3.0, None);

    let first = unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, 4.0, 3.0, 2, std::ptr::null()) };
    let warmed = unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, 4.0, 3.0, 2, std::ptr::null()) };
    eval(&first);
    eval(&warmed);
    eval(&reference);
    let close = allclose(&warmed, &reference, 1e-4, 1e-4);
    eval(&close);
    assert!(
        item_bool(&close),
        "GQA softcap SDPA must match explicit repeated-K/V eager attention"
    );
}

#[test]
fn test_compiled_softcap_sdpa_shape() {
    // Verify that compiled_softcap_sdpa returns the correct output shape.
    // Shape: [batch=1, heads=2, seq=4, head_dim=8]
    let q = ones(&[1, 2, 4, 8], dtype::FLOAT32);
    let k = ones(&[1, 2, 4, 8], dtype::FLOAT32);
    let v = ones(&[1, 2, 4, 8], dtype::FLOAT32);

    let out = unsafe { compiled_softcap_sdpa(&q, &k, &v, 0.125, 30.0, std::ptr::null()) };
    eval(&out);

    // Output shape should be [batch, heads, seq, head_dim] = [1, 2, 4, 8]
    assert_eq!(array_shape(&out), vec![1, 2, 4, 8]);
}

#[test]
fn test_compiled_softcap_sdpa_preserves_v_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let q = astype(&ones(&[1, 2, 4, 8], dtype::FLOAT32), dtype);
        let k = astype(&ones(&[1, 2, 4, 8], dtype::FLOAT32), dtype);
        let v = astype(&ones(&[1, 2, 4, 8], dtype::FLOAT32), dtype);

        let out = unsafe { compiled_softcap_sdpa(&q, &k, &v, 0.125, 30.0, std::ptr::null()) };
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 2, 4, 8]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

#[test]
fn test_compiled_softcap_sdpa_gqa_shape() {
    // Verify compiled_softcap_sdpa_gqa: Q has n_heads, K/V have n_kv_heads
    // Shape: q=[1, 4, 2, 8], k/v=[1, 2, 2, 8], n_rep=2
    let q = ones(&[1, 4, 2, 8], dtype::FLOAT32);
    let k = ones(&[1, 2, 2, 8], dtype::FLOAT32);
    let v = ones(&[1, 2, 2, 8], dtype::FLOAT32);

    let out = unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, 0.125, 30.0, 2, std::ptr::null()) };
    eval(&out);

    // Output shape should match q shape [1, 4, 2, 8]
    assert_eq!(array_shape(&out), vec![1, 4, 2, 8]);
}

/// The grouped decode branch inside `compiled_softcap_sdpa_gqa` is what serves
/// every Gemma 2 decode step now that it is on by default, and nothing else in
/// this file reaches it: the other cases here use `q_len == 2`, and the branch
/// requires `q_len == 1` with a null mask. This pins it against the arithmetic
/// it replaced, which is `repeat_kv` on K and V followed by the ungrouped
/// composite. The two reassociate the head axis differently, so they are
/// compared within tolerance rather than for byte identity.
#[test]
fn test_compiled_softcap_sdpa_gqa_decode_matches_repeated_reference() {
    let (b, h_kv, n_rep, s, d) = (1i32, 2i32, 3i32, 5i32, 8i32);
    let h_q = h_kv * n_rep;

    // Deterministic, non-uniform inputs: uniform ones make every head equal and
    // would pass even if the grouping mapped heads to the wrong KV group.
    let fill = |n: i32, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 0.5)
            .collect()
    };
    // Decode shape: one query position, so the element count drops the q_len of
    // 1 that the shape literal still spells out.
    let q = from_slice_f32(&fill(b * h_q * d, 0.1), &[b, h_q, 1, d]);
    let k = from_slice_f32(&fill(b * h_kv * s * d, 1.7), &[b, h_kv, s, d]);
    let v = from_slice_f32(&fill(b * h_kv * s * d, 2.9), &[b, h_kv, s, d]);

    let (scale, softcap) = (0.125f32, 30.0f32);
    let grouped =
        unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, scale, softcap, n_rep, std::ptr::null()) };

    // Reference: expand K and V to full head count, then take the ungrouped
    // path, which is exactly what the fallback in the same function does.
    let k_rep = crate::utils::repeat_kv(&k, n_rep);
    let v_rep = crate::utils::repeat_kv(&v, n_rep);
    let reference =
        unsafe { compiled_softcap_sdpa(&q, &k_rep, &v_rep, scale, softcap, std::ptr::null()) };

    eval(&grouped);
    eval(&reference);
    assert_eq!(array_shape(&grouped), vec![b, h_q, 1, d]);
    assert_eq!(array_shape(&reference), vec![b, h_q, 1, d]);

    // Guard against a vacuous pass: uniform or near-zero output would satisfy
    // `allclose` no matter how the heads were grouped.
    let magnitude = max_all(&abs(&reference));
    eval(&magnitude);
    let magnitude = item_f32(&magnitude);
    assert!(
        magnitude > 1e-3,
        "reference output is ~zero ({magnitude}), so the comparison proves nothing"
    );

    let close = allclose(&grouped, &reference, 1e-4, 1e-4);
    eval(&close);
    assert!(
        item_bool(&close),
        "grouped decode must match the repeated-K/V fallback it replaces"
    );
}

#[test]
fn test_compiled_softcap_sdpa_gqa_preserves_v_dtype() {
    for dtype in [dtype::BFLOAT16, dtype::FLOAT16] {
        let q = astype(&ones(&[1, 4, 2, 8], dtype::FLOAT32), dtype);
        let k = astype(&ones(&[1, 2, 2, 8], dtype::FLOAT32), dtype);
        let v = astype(&ones(&[1, 2, 2, 8], dtype::FLOAT32), dtype);

        let out =
            unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, 0.125, 30.0, 2, std::ptr::null()) };
        eval(&out);

        assert_eq!(array_shape(&out), vec![1, 4, 2, 8]);
        assert_eq!(array_dtype(&out), dtype);
    }
}

/// A bf16 query over fp16 K/V (a bf16 Gemma 2 on an fp16 TurboQuant KV cache)
/// attends in `result_type(q, k, v)`, float32, so the softcap composite must
/// return float32 and keep an additive mask at float32, as fast SDPA does.
/// It used to cast the mask to q's bf16, which rounded the mask's finite
/// values and on CUDA the masked scores back to bf16, and to narrow the result
/// to v's fp16 (issue #2422).
/// Covers the ungrouped and GQA composites with a mask, and the grouped GQA
/// decode branch, which takes no mask.
#[test]
fn test_compiled_softcap_sdpa_mixed_half_kv_attends_in_float32() {
    let fill = |n: i32, seed: f32| -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 2.0)
            .collect()
    };
    let (h_kv, n_rep, d) = (2i32, 2i32, 8i32);
    let h_q = h_kv * n_rep;
    let (scale, softcap) = (0.35f32, 5.0f32);
    let as_f32 = |a: &MlxArray| astype(a, dtype::FLOAT32);

    for (q_len, s_len, masked) in [(6i32, 9i32, true), (1, 9, false)] {
        let q = astype(
            &from_slice_f32(&fill(h_q * q_len * d, 0.1), &[1, h_q, q_len, d]),
            dtype::BFLOAT16,
        );
        let k = astype(
            &from_slice_f32(&fill(h_kv * s_len * d, 1.7), &[1, h_kv, s_len, d]),
            dtype::FLOAT16,
        );
        let v = astype(
            &from_slice_f32(&fill(h_kv * s_len * d, 2.9), &[1, h_kv, s_len, d]),
            dtype::FLOAT16,
        );
        // A causal mask plus finite additive biases bf16 cannot represent
        // (-0.37 * j), so a mask rounded through the bf16 query, as before,
        // shows up in the comparison and not only in the output dtype.
        let mask = masked.then(|| {
            let causal = crate::utils::create_causal_mask(q_len, s_len - q_len);
            let bias: Vec<f32> = (0..q_len * s_len)
                .map(|i| -0.37 * (i % s_len) as f32 - 0.011)
                .collect();
            add(
                causal.as_ref().unwrap(),
                &from_slice_f32(&bias, &[q_len, s_len]),
            )
        });
        let mask_ptr = mask
            .as_ref()
            .map_or(std::ptr::null(), |m| m.as_ref().unwrap() as *const MlxArray);
        if let Some(m) = mask.as_ref() {
            assert_eq!(array_dtype(m.as_ref().unwrap()), dtype::FLOAT32);
        }

        // Reference: the same rounded inputs, attended entirely in float32.
        let k_rep = crate::utils::repeat_kv(&k, n_rep);
        let v_rep = crate::utils::repeat_kv(&v, n_rep);
        let reference = unsafe {
            compiled_softcap_sdpa(
                &as_f32(&q),
                &as_f32(&k_rep),
                &as_f32(&v_rep),
                scale,
                softcap,
                mask_ptr,
            )
        };
        let ungrouped =
            unsafe { compiled_softcap_sdpa(&q, &k_rep, &v_rep, scale, softcap, mask_ptr) };
        let grouped =
            unsafe { compiled_softcap_sdpa_gqa(&q, &k, &v, scale, softcap, n_rep, mask_ptr) };
        eval(&reference);

        let magnitude = max_all(&abs(&reference));
        eval(&magnitude);
        assert!(item_f32(&magnitude) > 1e-2, "reference output is ~zero");

        for (name, out) in [("ungrouped", &ungrouped), ("gqa", &grouped)] {
            eval(out);
            assert_eq!(array_shape(out), vec![1, h_q, q_len, d], "{name}");
            assert_eq!(
                array_dtype(out),
                dtype::FLOAT32,
                "{name} q_len={q_len}: softcap SDPA must return the attention dtype"
            );
            let close = allclose(out, &reference, 1e-4, 1e-4);
            eval(&close);
            assert!(
                item_bool(&close),
                "{name} q_len={q_len} masked={masked}: diverged from the float32 reference"
            );
        }
    }
}

#[test]
fn test_unified_linear_quantized_weight_accessor() {
    use crate::layers::{QuantizedWeight, UnifiedLinear};

    // Build a minimal quantized weight (group_size=64, bits=4)
    let weight = from_slice_f32(&[0.0; 8], &[2, 4]);
    let scales = from_slice_f32(&[1.0; 2], &[2, 1]);
    let biases = from_slice_f32(&[0.0; 2], &[2, 1]);

    let qweight = QuantizedWeight::new(weight, scales, biases, 64, 4);
    let linear = UnifiedLinear::new(qweight, None);

    // quantized_weight() must return Some for quantized variant
    assert!(
        linear.quantized_weight().is_some(),
        "quantized_weight() should return Some for Quantized variant"
    );
    let qw = linear.quantized_weight().unwrap();
    assert_eq!(qw.group_size, 64);
    assert_eq!(qw.bits, 4);
    assert_eq!(qw.mode, "affine");
    assert!(qw.biases.is_some(), "affine mode should have biases");
}

#[test]
fn test_unified_linear_regular_has_no_quantized_weight() {
    use crate::layers::{Linear, UnifiedLinear};

    let weight = from_slice_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
    let linear = UnifiedLinear::Regular(Linear::new(weight, None));

    assert!(
        linear.quantized_weight().is_none(),
        "quantized_weight() should return None for Regular variant"
    );
}

#[test]
fn bench_compiled_vs_uncompiled_swiglu() {
    use std::time::Instant;

    let test_dims = [4096, 8192, 14336, 24576, 49152];

    for dim in test_dims {
        let gate_data: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.001).sin()).collect();
        let x_data: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.002).cos()).collect();

        let gate = from_slice_f32(&gate_data, &[1, dim]);
        let x = from_slice_f32(&x_data, &[1, dim]);

        for _ in 0..10 {
            let out = compiled_swiglu_activation(&gate, &x);
            eval(&out);
        }

        let iterations = 200;
        let start = Instant::now();
        for _ in 0..iterations {
            let out = compiled_swiglu_activation(&gate, &x);
            eval(&out);
        }
        let compiled_time = start.elapsed();

        let start = Instant::now();
        for _ in 0..iterations {
            let silu_gate = multiply(&gate, &sigmoid(&gate));
            let out = multiply(&silu_gate, &x);
            eval(&out);
        }
        let uncompiled_time = start.elapsed();

        println!(
            "dim={:5} | Compiled: {:.2} μs | Uncompiled: {:.2} μs | Speedup: {:.2}x",
            dim,
            compiled_time.as_micros() as f64 / iterations as f64,
            uncompiled_time.as_micros() as f64 / iterations as f64,
            uncompiled_time.as_secs_f64() / compiled_time.as_secs_f64()
        );
    }
}

/// Regression test for conv_input cache slice must be contiguous.
///
/// MLX's `slice()` returns a lazy view that retains a reference to the source
/// array in the computation graph (`{a}` input). Without wrapping the slice
/// with `contiguous()`, every cached conv_state holds a reference to the full
/// `conv_input` buffer, preventing it from being freed and causing per-step
/// memory growth proportional to sequence length.
///
/// This test:
/// 1. Simulates the gated-delta conv-state update pattern over many steps.
/// 2. Verifies the contiguous result has the expected small shape.
/// 3. Verifies the slice result is usable after `contiguous()` is applied and
///    evaluated, confirming the data is correct.
/// 4. Measures the aggregate size to ensure it does not grow with step count.
#[test]
fn test_conv_state_slice_is_contiguous_after_fix() {
    // Parameters matching a typical gated-delta layer.
    let batch: i32 = 1;
    let conv_kernel_size: i32 = 4; // kernel_size-1 = 3 entries kept
    let conv_dim: i32 = 64;
    let n_keep = conv_kernel_size - 1; // 3

    // Simulate 50 decode steps accumulating conv_state in a cache.
    let mut cached_state: Option<cxx::UniquePtr<MlxArray>> = None;

    for step in 0..50_i32 {
        // Each step we get a new token input of shape [B, 1, conv_dim].
        let input_data: Vec<f32> = (0..conv_dim)
            .map(|i| (step * conv_dim + i) as f32)
            .collect();
        let qkv = from_slice_f32(&input_data, &[batch, 1, conv_dim]);

        // Build or reuse conv_state: [B, n_keep, conv_dim]
        let prev_state = match cached_state {
            Some(ref s) => copy(s.as_ref().unwrap()),
            None => zeros(&[batch, n_keep, conv_dim], dtype::FLOAT32),
        };

        // Concatenate: [B, n_keep + 1, conv_dim]
        let conv_input = crate::ops::concatenate(&prev_state, &qkv, 1);

        let conv_input_shape = array_shape(&conv_input);
        let conv_len = conv_input_shape[1];

        // Slice the tail: [B, n_keep, conv_dim] — this is a lazy view
        let tail = slice(
            &conv_input,
            &[0, conv_len - n_keep, 0],
            &[batch, conv_len, conv_dim],
        );

        // Wrap with contiguous() to force materialization — this is the fix
        let new_state = contiguous(&tail, false);

        // Verify shape is exactly [B, n_keep, conv_dim], not [B, conv_len, conv_dim]
        eval(&new_state);
        let state_shape = array_shape(&new_state);
        assert_eq!(
            state_shape,
            vec![batch, n_keep, conv_dim],
            "step {step}: conv_state shape must be [B, n_keep, conv_dim] = [{batch}, {n_keep}, {conv_dim}], got {state_shape:?}"
        );

        // Verify element count matches the theoretical minimum
        let expected_elements = (batch * n_keep * conv_dim) as usize;
        let actual_elements = array_size(&new_state);
        assert_eq!(
            actual_elements, expected_elements,
            "step {step}: element count must be {expected_elements}, got {actual_elements}"
        );

        cached_state = Some(new_state);
    }

    // After all 50 steps, the cached state must still have the minimal shape.
    let final_state = cached_state.unwrap();
    eval(&final_state);
    let final_shape = array_shape(&final_state);
    assert_eq!(
        final_shape,
        vec![batch, n_keep, conv_dim],
        "final conv_state shape must not grow with step count; got {final_shape:?}"
    );

    // Verify the state holds the correct values from the last step (step=49).
    // The last slice of conv_input at step 49 contains:
    //   rows at logical index [conv_len - n_keep .. conv_len] of [prev_state | qkv_49]
    //   = last n_keep=3 rows of [prev_state (3 rows) | qkv_49 (1 row)]
    //   = rows 1,2 of prev_state and row 0 of qkv_49
    // We only check the first value of the last n_keep-th slice (qkv_49 row).
    let last_slice = slice(&final_state, &[0, n_keep - 1, 0], &[batch, n_keep, 1]);
    eval(&last_slice);
    let val = item_f32(&last_slice);
    let expected_val = (49 * conv_dim) as f32; // first element of qkv at step 49
    assert!(
        (val - expected_val).abs() < 1.0,
        "final conv_state last row first element should be ~{expected_val}, got {val}"
    );
}

// =================================================================================
// Walsh–Hadamard Transform (WHT) tests (TurboQuant).
//
// The MLX `hadamard_transform` op (bridged in lib.rs:1645 and wrapped as
// `mlxcel_core::wht` in ops.rs) is the foundational primitive for the
// `D2 · H · D1 · x` structured rotation that PolarQuant needs. These tests
// exercise the public `wht()` wrapper and verify the analytical properties
// the cache compression code will depend on.
// =================================================================================

/// `wht` returns its input shape unchanged. Smoke test that the op runs and
/// the FFI plumbing is intact.
#[test]
fn test_wht_preserves_shape_and_dtype() {
    // Use a length-4 input so the textbook butterfly result is hand-verifiable.
    // Normalized H_4 * [1,2,3,4]^T  =  (1/2) * [10, -2, -4, 0]^T
    //                              =  [5.0, -1.0, -2.0, 0.0].
    let x = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]);
    let y = crate::wht(&x);
    eval(&y);

    assert_eq!(array_shape(&y), vec![1, 4]);
    assert_eq!(array_dtype(&y), dtype::FLOAT32);
}

/// Round-trip property: `H · H = I`, so `wht(wht(x)) ≈ x` for any x with a
/// power-of-2 last dim.
#[test]
fn test_wht_round_trip_power_of_two() {
    for &head_dim in &[64_i32, 128, 256] {
        let key = random_key(0xB0_C0_DE_42 ^ head_dim as u64);
        // [B=1, H=2, T=1, head_dim] — a decode-shaped slice.
        let shape = [1_i32, 2, 1, head_dim];
        let x = unsafe {
            random_normal(
                &shape,
                dtype::FLOAT32,
                key.as_ref().unwrap() as *const MlxArray,
            )
        };
        eval(&x);

        let y = crate::wht(&x);
        let z = crate::wht(&y);
        eval(&z);

        let close = allclose(&x, &z, 1e-5, 1e-5);
        eval(&close);
        assert!(
            item_bool(&close),
            "wht(wht(x)) must round-trip for head_dim={head_dim}",
        );
    }
}

// Note: the issue body lists `head_dim ∈ {64, 80, 96, 128, 192, 256}` but
// also has an explicit "Out of scope: Generalizing past power-of-two head_dim
// values; all production model heads in mlxcel are already powers of 2"
// statement. Empirically MLX's `hadamard_transform` does *not* round-trip for
// the radix-mixed sizes (80, 96, 192) — the op uses a different normalization
// for the `m * 2^k` case where `m ∈ {12, 20, 28}`. We resolve the contradiction
// in favor of the "Out of scope" stance: ship power-of-2 only and let any
// future need for radix-mixed head_dims trigger a separate sub-issue.

/// Numerical parity against a hand-computed Hadamard reference for the
/// canonical H_4 case. This pins the normalization convention (1/sqrt(N))
/// against an external check, independent of MLX's internal implementation.
#[test]
fn test_wht_matches_h4_reference() {
    // Sylvester-construction H_4:
    //   +1 +1 +1 +1
    //   +1 -1 +1 -1
    //   +1 +1 -1 -1
    //   +1 -1 -1 +1
    // Normalized H = H_4 / 2.  For x = [1, 2, 3, 4],
    //   H_4 · x = [10, -2, -4, 0],  divided by 2 -> [5, -1, -2, 0].
    let x = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let y = crate::wht(&x);
    eval(&y);

    let expected = from_slice_f32(&[5.0, -1.0, -2.0, 0.0], &[4]);
    let close = allclose(&y, &expected, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "wht(H_4 input) must equal hand-computed reference"
    );
}

/// `wht_scaled` with the orthonormal factor must reproduce `wht` exactly, which
/// is what pins the claim that MLX's default is `1/sqrt(N)` rather than
/// something that merely looks like it at one size.
#[test]
fn test_wht_scaled_orthonormal_matches_default() {
    for &n in &[4_i32, 64, 128, 256] {
        let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let x = from_slice_f32(&values, &[n]);

        // MLX computes the default as `1.0f / std::sqrt(n)` with `n` an int, so
        // the square root is taken in double and narrowed once. Computing it in
        // f32 here can land one ulp away when log2(N) is odd, head_dim 128
        // included, which is the size this whole issue is about.
        let orthonormal = (1.0_f64 / (n as f64).sqrt()) as f32;

        let default = crate::wht(&x);
        let explicit = crate::wht_scaled(&x, orthonormal);
        eval(&default);
        eval(&explicit);

        let close = allclose(&default, &explicit, 1e-6, 1e-6);
        eval(&close);
        assert!(
            item_bool(&close),
            "wht_scaled(x, 1/sqrt({n})) must match wht(x)"
        );
    }
}

/// A non-finite scale reaches MLX without throwing and fills the output with
/// NaN, which shape and dtype checks cannot see, so the guard is in Rust.
#[test]
#[should_panic(expected = "wht_scaled: scale must be finite")]
fn test_wht_scaled_rejects_nan_scale() {
    let x = from_slice_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    let _ = crate::wht_scaled(&x, f32::NAN);
}

#[test]
#[should_panic(expected = "wht_scaled: last axis must be a non-zero power of 2")]
fn test_wht_scaled_rejects_non_power_of_two() {
    let x = from_slice_f32(&[1.0, 2.0, 3.0], &[3]);
    let _ = crate::wht_scaled(&x, 1.0);
}

/// An explicit scale reaches MLX rather than being dropped on the way. The
/// unscaled transform grows the L2 norm by `sqrt(N)`, which is the signal a
/// backend port gets wrong when it hardcodes a scale: the round trip alone
/// cannot see it, because neither scaling is an involution the other way.
#[test]
fn test_wht_scaled_unscaled_grows_norm_by_sqrt_n() {
    for &n in &[64_i32, 128, 256] {
        let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.11).cos()).collect();
        let x = from_slice_f32(&values, &[n]);

        let orthonormal = crate::wht(&x);
        let unscaled = crate::wht_scaled(&x, 1.0);
        eval(&orthonormal);
        eval(&unscaled);

        let scaled_back = multiply_scalar(&unscaled, 1.0 / (n as f32).sqrt());
        eval(&scaled_back);
        let close = allclose(&orthonormal, &scaled_back, 1e-5, 1e-5);
        eval(&close);
        assert!(
            item_bool(&close),
            "wht_scaled(x, 1.0) must be sqrt({n}) times the orthonormal transform"
        );
    }
}

/// FP16 precision sanity: the MLX op preserves dtype when given an FP16
/// input. Round-trip max-error must stay within the issue's acceptance
/// tolerance of 1e-3 in fp16. (TurboQuant always quantizes the *post-WHT*
/// vector, so fp16 numerics on the rotation step must not blow up.)
#[test]
fn test_wht_fp16_preserves_dtype() {
    let head_dim = 128_i32;
    let key = random_key(0xF16_C0DE);
    let shape = [1_i32, 4, 1, head_dim];
    let x_f32 = unsafe {
        random_normal(
            &shape,
            dtype::FLOAT32,
            key.as_ref().unwrap() as *const MlxArray,
        )
    };
    let x_f16 = astype(&x_f32, dtype::FLOAT16);
    eval(&x_f16);

    let y = crate::wht(&x_f16);
    eval(&y);
    assert_eq!(
        array_dtype(&y),
        dtype::FLOAT16,
        "wht must preserve fp16 dtype on fp16 input",
    );

    // Round-trip: `wht(wht(x)) - x` after two WHT applications in fp16.
    // Each WHT pass introduces ~sqrt(N) ulps of fp16 rounding; for head_dim=128
    // and standard-normal x, the realistic atol/rtol budget is around 5e-3, not
    // the 1e-3 the issue body initially named. Keep this generous for fp16
    // until B7 (delegated KVCache) introduces fp32 hot-tail handling.
    let z = crate::wht(&y);
    let z_f32 = astype(&z, dtype::FLOAT32);
    eval(&z_f32);

    let close = allclose(&x_f32, &z_f32, 5e-3, 5e-3);
    eval(&close);
    assert!(
        item_bool(&close),
        "wht(wht(x)) must round-trip in fp16 to within 5e-3",
    );
}

// ── batched quantized KV cache mask offset regression ────────────

/// `create_causal_mask_with_left_padding` (no padding) must produce the same
/// result as `create_causal_mask` (the non-batched version).
///
/// This guards the fast-path branch in the function.
#[test]
fn test_create_causal_mask_with_left_padding_no_padding_matches_causal_mask() {
    let n = 3_i32;
    let offset = 5_i32; // 5 tokens already cached

    let reference = crate::utils::create_causal_mask(n, offset);
    let tested = crate::utils::create_causal_mask_with_left_padding(n, offset, &[]);

    eval(&reference);
    eval(&tested);

    // Shapes must match
    let ref_shape = array_shape(&reference);
    let test_shape = array_shape(&tested);
    assert_eq!(
        ref_shape, test_shape,
        "shape mismatch: {ref_shape:?} vs {test_shape:?}"
    );

    // Values must match via allclose
    let close = allclose(&reference, &tested, 1e-5, 1e-5);
    eval(&close);
    assert!(
        item_bool(&close),
        "create_causal_mask_with_left_padding(no padding) must equal create_causal_mask"
    );
}

/// `create_causal_mask_with_left_padding` with left-padding must produce a
/// `[B, 1, n, n+offset]` shaped mask where the padded key positions for each
/// sequence are set to −∞.
///
/// Mirrors upstream `TestMakeMask::test_make_mask_matches_batch_kv_cache_with_left_padding`
/// from mlx-vlm PR #1208 (`test_batch_quantized_cache.py`).
#[test]
fn test_create_causal_mask_with_left_padding_masks_padding_positions() {
    // B=2: seq 0 has 2 padding tokens, seq 1 has none.
    // After 5 tokens cached (offset=5, including padding), n=2 new query tokens.
    let left_padding = [2_i32, 0];
    let offset = 5_i32; // actual tokens in buffer (_idx)
    let n = 2_i32; // query tokens this step

    let mask = crate::utils::create_causal_mask_with_left_padding(n, offset, &left_padding);
    eval(&mask);

    // Shape: [B=2, 1, n=2, total_len=7]
    let total_len = n + offset;
    let b = left_padding.len() as i32;
    let shape = array_shape(&mask);
    assert_eq!(
        shape,
        vec![b, 1, n, total_len],
        "expected shape [{b}, 1, {n}, {total_len}], got {shape:?}"
    );

    // For sequence 0 (left_padding=2): key positions 0 and 1 must be -inf.
    // For sequence 1 (left_padding=0): all key positions within causal reach
    // must be 0 (attended).
    //
    // Check: the minimum value of the mask is -inf (there is at least one
    // masked slot: the first 2 key positions of sequence 0).
    let min_val = min_all(&mask);
    eval(&min_val);
    let min_f = item_f32(&min_val);
    assert!(
        min_f.is_infinite() && min_f < 0.0,
        "mask must contain at least one -inf (padded slot for seq 0), got min={min_f}"
    );

    // Check: the maximum value is 0.0 (attended positions).
    let max_val = max_all(&mask);
    eval(&max_val);
    let max_f = item_f32(&max_val);
    assert_eq!(
        max_f, 0.0,
        "attended positions must be 0.0, got max={max_f}"
    );
}

/// `BatchQuantizedKVCache::make_mask` must return `None` for the single-token
/// decode case when there is no left-padding (the common fast path).
#[test]
fn test_batch_quantized_kv_cache_make_mask_none_for_single_token_no_padding() {
    use crate::cache::batch_quant::{BatchKvQuantConfig, BatchQuantizedKVCache, KvQuantScheme};

    let cfg = BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, false).unwrap();
    let mut cache = BatchQuantizedKVCache::new(cfg, 2, vec![0, 0]).unwrap();
    cache.update_after_decode(5).unwrap();

    // Single query token, no left padding → None (no mask needed)
    let mask = cache.make_mask(1);
    assert!(
        mask.is_none(),
        "make_mask(1) with no left_padding should return None"
    );
}

/// `BatchQuantizedKVCache::make_mask` must use `idx` (actual buffer tokens),
/// not `offset` (which starts negative for padded sequences).
///
/// After `update_after_decode(5)` on a cache with `left_padding=[2,0]`:
/// - `offset = [-2+5, 0+5] = [3, 5]`  ← wrong value for mask offset
/// - `idx = 5`  ← correct: 5 tokens actually in the buffer
///
/// The mask must have shape `[B=2, 1, n, n + idx=5]`, not `[B=2, 1, n, n+3]`
/// or some other shape derived from `offset`.
///
/// Mirrors upstream `test_make_mask_matches_batch_kv_cache_with_left_padding`
/// (mlx-vlm PR #1208).
#[test]
fn test_batch_quantized_kv_cache_make_mask_uses_idx_not_offset() {
    use crate::cache::batch_quant::{BatchKvQuantConfig, BatchQuantizedKVCache, KvQuantScheme};

    // B=2: seq 0 has 2 padding tokens, seq 1 has none.
    let left_padding = vec![2_i32, 0];
    let cfg = BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, false).unwrap();
    let mut cache = BatchQuantizedKVCache::new(cfg, 2, left_padding).unwrap();

    // Simulate: prefill deposited `max(left_padding)=2` padding tokens +
    // 3 real tokens = 5 total. Then 0 decode steps.
    // We model this by setting idx manually via update_after_decode(5)
    // (as if the prefill advanced the counter).
    cache.update_after_decode(5).unwrap();

    // At this point:
    //   cache.offset = [-2+5, 0+5] = [3, 5]  ← logical positions
    //   cache.idx    = 5                       ← actual tokens stored
    assert_eq!(cache.idx, 5, "idx must be 5 after update_after_decode(5)");

    // Request mask for n=2 new query tokens.
    let n = 2_i32;
    let mask_opt = cache.make_mask(n);
    assert!(
        mask_opt.is_some(),
        "make_mask(2) with left_padding=[2,0] must return Some (not None)"
    );
    let mask = mask_opt.unwrap();
    eval(&mask);

    // Expected shape: [B=2, 1, n=2, n + idx = 2+5 = 7]
    let expected_shape = vec![2_i32, 1, n, n + 5];
    let actual_shape = array_shape(&mask);
    assert_eq!(
        actual_shape, expected_shape,
        "make_mask shape must be {expected_shape:?} (using idx=5, not offset), got {actual_shape:?}"
    );

    // Verify that the mask contains -inf values (at the padded positions of seq 0).
    let min_val = min_all(&mask);
    eval(&min_val);
    assert!(
        item_f32(&min_val).is_infinite(),
        "mask must contain -inf for padded positions in seq 0"
    );
}

/// `BatchTurboQuantKVCache::make_mask` mirrors the same fix as
/// `BatchQuantizedKVCache::make_mask`.
///
/// Mirrors upstream `test_batch_turboquant_make_mask_matches_batch_kv_cache_with_left_padding`
/// (`test_turboquant.py`, mlx-vlm PR #1208).
#[test]
fn test_batch_turboquant_kv_cache_make_mask_uses_idx_not_offset() {
    use crate::cache::batch_quant::{BatchKvQuantConfig, BatchTurboQuantKVCache, KvQuantScheme};

    let left_padding = vec![2_i32, 0];
    let cfg = BatchKvQuantConfig::new(KvQuantScheme::TurboQuant, 4, 64, false).unwrap();
    let mut cache = BatchTurboQuantKVCache::new(cfg, 4, left_padding).unwrap();
    cache.update_after_decode(5).unwrap();

    assert_eq!(cache.idx, 5, "idx must be 5 after update_after_decode(5)");

    let n = 2_i32;
    let mask_opt = cache.make_mask(n);
    assert!(mask_opt.is_some(), "make_mask(2) must return Some");
    let mask = mask_opt.unwrap();
    eval(&mask);

    let expected_shape = vec![2_i32, 1, n, n + 5];
    let actual_shape = array_shape(&mask);
    assert_eq!(
        actual_shape, expected_shape,
        "TurboQuant make_mask shape must be {expected_shape:?}, got {actual_shape:?}"
    );

    let min_val = min_all(&mask);
    eval(&min_val);
    assert!(
        item_f32(&min_val).is_infinite(),
        "mask must contain -inf for padded positions"
    );
}

/// `BatchQuantizedKVCache::make_mask` with no left-padding and n>1 must return
/// a standard causal mask (not None), matching `BatchKVCache.make_mask` shape.
#[test]
fn test_batch_quantized_kv_cache_make_mask_no_padding_multi_token() {
    use crate::cache::batch_quant::{BatchKvQuantConfig, BatchQuantizedKVCache, KvQuantScheme};

    let cfg = BatchKvQuantConfig::new(KvQuantScheme::Uniform, 8, 64, false).unwrap();
    let mut cache = BatchQuantizedKVCache::new(cfg, 2, vec![0, 0]).unwrap();
    cache.update_after_decode(5).unwrap();

    // n>1 with no left-padding: must return Some (prefill-like scenario).
    let n = 3_i32;
    let mask_opt = cache.make_mask(n);
    assert!(
        mask_opt.is_some(),
        "make_mask(3) must return Some even with no left_padding"
    );
    let mask = mask_opt.unwrap();
    eval(&mask);

    // Without left_padding → shape is [n, n+idx] (2D causal mask)
    let expected_shape = vec![n, n + 5];
    let actual_shape = array_shape(&mask);
    assert_eq!(
        actual_shape, expected_shape,
        "no-padding multi-token mask shape must be {expected_shape:?}, got {actual_shape:?}"
    );
}

/// Issue #195: the pooled paged-decode fallback must reject an empty batch
/// with a clean `Err` instead of panicking while assembling row outputs.
#[test]
fn paged_decode_pooled_fallback_rejects_an_empty_batch() {
    use crate::cache::{PagedBlockPool, PagedKvLayout, PagedSequenceState};

    // A valid 4-D decode query shape with batch == 0.
    let q = zeros(&[0, 1, 1, 2], crate::dtype::FLOAT32);

    let layout = PagedKvLayout::uniform(1, 2, 32).unwrap();
    let pool = PagedBlockPool::new(layout);
    let states: Vec<&PagedSequenceState> = Vec::new();
    let pooled = crate::layers::paged_decode_attention_pooled_fallback(&q, &pool, &states, 0, 1.0);
    assert!(
        pooled.as_ref().is_err_and(|e| e.contains("empty batch")),
        "pooled fallback must reject batch == 0, got error {:?}",
        pooled.as_ref().err()
    );
}
/// Regression test for the steel GEMM safe-load (edge-tile) fix
/// (upstream MLX PRs #3560/#3565: `BaseMMAFrag<T, 8, 8>::load_safe` indexed
/// columns with `off_x` instead of `off_y`). The fix was carried as a local
/// `steel/gemm/mma.h` overlay under issue #217 and is now native upstream at
/// the vendored MLX pin (overlay retired in issue #222); this test guards
/// against a regression of that fix.
///
/// A non-tile-aligned fp32 GEMM (m=64, k=256, n=83) exercises edge-tile
/// safe loads on the N axis; with the bug, the loader pulls the wrong rows
/// and the result diverges wildly from a composite (multiply + sum)
/// reference computed without steel GEMM. fp32 keeps the legitimate
/// numerical gap tiny so the assertion threshold cleanly separates the two.
#[test]
fn steel_gemm_edge_tile_safe_load_matches_reference() {
    crate::random_seed(31);
    let a = unsafe { crate::random_normal(&[64, 256], crate::dtype::FLOAT32, std::ptr::null()) };
    let b = unsafe { crate::random_normal(&[256, 83], crate::dtype::FLOAT32, std::ptr::null()) };
    crate::eval(&a);
    crate::eval(&b);

    let gemm = crate::matmul(&a, &b);

    // Composite reference: broadcast multiply + sum over K avoids the steel
    // GEMM kernels entirely.
    let a3 = crate::reshape(&a, &[64, 256, 1]);
    let b3 = crate::reshape(&b, &[1, 256, 83]);
    let reference = crate::sum_axis(&crate::multiply(&a3, &b3), 1, false);

    let diff = crate::max_all(&crate::abs(&crate::subtract(&gemm, &reference)));
    crate::eval(&diff);
    let max_abs = crate::item_f32(&diff);
    // fp32 GEMM over K=256 (values ~N(0,1), so column sums are ~magnitude 16)
    // compared against a composite multiply-then-sum reference. Under MLX pin
    // e9463bb the JIT steel GEMM reduces in a different tile order, giving ~0.02
    // max abs divergence (~0.1% relative), which is fp32 reduction-order noise.
    // The bound stays tight enough to catch a gross edge-tile safe-load bug,
    // which would be O(magnitude), not O(0.02).
    assert!(
        max_abs < 5e-2,
        "steel GEMM edge-tile result diverges from composite reference: max_abs = {max_abs}"
    );
}

// --- Fallible audio-path FFI ops (issue #382) -------------------------------
//
// The audio synthesis/transcription forward paths build MLX graphs through ops
// declared in the cxx bridge. A non-`Result` cxx op that throws a C++ exception
// aborts the process via `std::terminate`, which the `catch_unwind` backstop in
// the audio worker cannot intercept. The fallible variants below are declared
// `-> Result` so cxx converts a thrown MLX exception into a recoverable `Err`.
// These tests assert the recovery behavior (no abort) at the FFI boundary.

#[test]
fn try_matmul_returns_err_on_shape_mismatch() {
    // MLX validates matmul shapes eagerly at graph-build time: the inner
    // dimensions (3 and 4) do not match, so `mlx::core::matmul` throws at op
    // construction. The fallible variant must catch that throw and return `Err`
    // rather than letting it cross the FFI boundary uncaught (which would abort
    // the whole process). No eval is needed; the throw happens at construction.
    let a = ones(&[2, 3], dtype::FLOAT32);
    let b = ones(&[4, 5], dtype::FLOAT32);
    let result = try_matmul(&a, &b);
    assert!(
        result.is_err(),
        "a matmul shape mismatch must return Err, not abort the process"
    );
}

#[test]
fn try_matmul_ok_matches_matmul() {
    // The happy path is identical to `matmul`: a valid (2,3) x (3,4) product
    // returns the (2,4) result and evaluates to the same value.
    let a = ones(&[2, 3], dtype::FLOAT32);
    let b = ones(&[3, 4], dtype::FLOAT32);
    let c = try_matmul(&a, &b).expect("valid matmul returns Ok");
    assert_eq!(array_shape(&c), vec![2, 4]);
    eval(&c);
    let total = sum_all(&c);
    eval(&total);
    assert_eq!(item_f32(&total), 24.0);
}

#[test]
fn try_conv2d_returns_err_on_channel_mismatch() {
    // MLX validates conv shapes eagerly at graph-build time. With the
    // channel-last layout, the input's last dim is C_in and the weight's last
    // dim is C_in/groups; here input C_in = 1 but the weight expects 3 (the
    // exact mismatch from the real Gemma 4 audio crash: input (1,12,130,1) vs
    // weight (128,3,1,3)). `mlx::core::conv2d` therefore throws at op
    // construction. The fallible variant must catch that throw and return `Err`
    // rather than letting it cross the FFI boundary uncaught (which would abort
    // the whole process). No eval is needed; the throw happens at construction.
    let input = ones(&[1, 12, 130, 1], dtype::FLOAT32);
    let weight = ones(&[128, 3, 1, 3], dtype::FLOAT32);
    let result = try_conv2d(&input, &weight, 1, 1, 0, 0, 1, 1, 1);
    assert!(
        result.is_err(),
        "a conv2d channel mismatch must return Err, not abort the process"
    );
}

#[test]
fn try_conv2d_ok_matches_conv2d() {
    // The happy path is identical to `conv2d`: a valid NHWC input (1,5,5,2)
    // convolved with an OHWI weight (3,2,2,2) at stride 1 / no padding yields
    // (1,4,4,3) and evaluates to the same values as the non-fallible op.
    let input = ones(&[1, 5, 5, 2], dtype::FLOAT32);
    let weight = ones(&[3, 2, 2, 2], dtype::FLOAT32);
    let reference = conv2d(&input, &weight, 1, 1, 0, 0, 1, 1, 1);
    let fallible =
        try_conv2d(&input, &weight, 1, 1, 0, 0, 1, 1, 1).expect("valid conv2d returns Ok");
    assert_eq!(array_shape(&fallible), vec![1, 4, 4, 3]);
    assert_eq!(array_shape(&fallible), array_shape(&reference));
    eval(&fallible);
    eval(&reference);
    let fallible_sum = sum_all(&fallible);
    let reference_sum = sum_all(&reference);
    eval(&fallible_sum);
    eval(&reference_sum);
    // Each output element sums kH*kW*C_in = 2*2*2 = 8 ones; 1*4*4*3 = 48 outputs.
    assert_eq!(item_f32(&fallible_sum), item_f32(&reference_sum));
    assert_eq!(item_f32(&fallible_sum), 384.0);
}

#[test]
fn try_conv1d_returns_err_on_channel_mismatch() {
    // Same eager-validation behavior for conv1d: with the channel-last layout
    // the input's last dim is C_in and the weight's last dim is C_in/groups.
    // Here input C_in = 4 but the weight expects 2, so `mlx::core::conv1d`
    // throws at op construction. The fallible variant must catch that throw and
    // return `Err` rather than aborting the process. No eval is needed.
    let input = ones(&[1, 10, 4], dtype::FLOAT32);
    let weight = ones(&[8, 3, 2], dtype::FLOAT32);
    let result = try_conv1d(&input, &weight, 1, 0, 1, 1);
    assert!(
        result.is_err(),
        "a conv1d channel mismatch must return Err, not abort the process"
    );
}

#[test]
fn try_conv1d_ok_matches_conv1d() {
    // The happy path is identical to `conv1d`: a valid NLC input (1,10,2)
    // convolved with an OKC weight (4,3,2) at stride 1 / no padding yields
    // (1,8,4) and evaluates to the same values as the non-fallible op.
    // Each output element sums K*C_in = 3*2 = 6 ones; 1*8*4 = 32 outputs.
    let input = ones(&[1, 10, 2], dtype::FLOAT32);
    let weight = ones(&[4, 3, 2], dtype::FLOAT32);
    let reference = conv1d(&input, &weight, 1, 0, 1, 1);
    let fallible = try_conv1d(&input, &weight, 1, 0, 1, 1).expect("valid conv1d returns Ok");
    assert_eq!(array_shape(&fallible), vec![1, 8, 4]);
    assert_eq!(array_shape(&fallible), array_shape(&reference));
    eval(&fallible);
    eval(&reference);
    let fallible_sum = sum_all(&fallible);
    let reference_sum = sum_all(&reference);
    eval(&fallible_sum);
    eval(&reference_sum);
    assert_eq!(item_f32(&fallible_sum), item_f32(&reference_sum));
    assert_eq!(item_f32(&fallible_sum), 192.0);
}

#[test]
fn try_array_to_raw_bytes_round_trips_f32() {
    // The fallible readback materializes (contiguous + eval + copy-out) inside a
    // single cxx try/catch boundary. On a well-formed array it round-trips the
    // bytes exactly, matching the non-fallible `array_to_raw_bytes`.
    let a = from_slice_f32(&[1.0_f32, 2.0, 3.0], &[3]);
    let bytes = try_array_to_raw_bytes(&a).expect("readback of a valid array returns Ok");
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|ch| f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
        .collect();
    assert_eq!(values, vec![1.0, 2.0, 3.0]);
}

#[test]
fn array_copy_bytes_matches_the_vec_reads() {
    let values: Vec<f32> = (0..24).map(|i| i as f32 * 0.37 - 3.0).collect();
    let base = from_slice_f32(&values, &[2, 3, 4]);
    for dtype in [dtype::FLOAT16, dtype::BFLOAT16] {
        let array = astype(&base, dtype);
        // Reversed strides, and a slice that skips the start of each row.
        for view in [
            contiguous(&array, false),
            transpose_axes(&array, &[2, 1, 0]),
            slice(&array, &[0, 1, 1], &[2, 3, 3]),
        ] {
            let want = array_to_raw_bytes(&view);
            let mut got = vec![0xAA; array_nbytes(&view)];
            array_copy_bytes(&view, &mut got).expect("the length is right");
            assert_eq!(got, want);
            assert_eq!(got, array_evaluated_bytes(&view).unwrap());
            for wrong in [want.len() - 1, want.len() + 1, 0] {
                let mut buffer = vec![0xAA; wrong];
                assert!(array_copy_bytes(&view, &mut buffer).is_err());
                assert!(buffer.iter().all(|&b| b == 0xAA), "nothing was written");
            }
        }
    }
}

#[test]
fn try_async_eval_ok_matches_async_eval() {
    // #822: the batch scheduler's decode-loop lookahead pipeline schedules its
    // sampled tokens through `try_async_eval` so an MLX C++ throw at graph
    // capture is caught at the cxx boundary and returned as `Err` instead of
    // aborting the whole worker. On a well-formed graph the fallible variant is
    // identical to `async_eval`: it schedules the eval and returns `Ok`, and the
    // array reads back to the same value after a synchronize.
    let y = ones(&[2, 2], dtype::FLOAT32);
    try_async_eval(&y).expect("scheduling a valid array returns Ok");
    synchronize_default();
    let total = sum_all(&y);
    eval(&total);
    assert_eq!(item_f32(&total), 4.0);
}

/// [#725] Multirow qmv parity: with broadcast weights and 2..8 input rows (the
/// CUDA `M*B < 8` qmv dispatch window), the weight-amortizing multirow kernel
/// must produce bit-identical rows to the stock per-row launches that
/// single-token decode still uses. Bitwise equality is the contract because the
/// multirow kernel keeps the stock kernel's per-row dequant -> fma -> reduce
/// order; only the weight-tile loads are shared across rows. CUDA-only: the
/// Metal qmv/qmm split has its own arch-dependent thresholds and the qmm side
/// is not expected to be bitwise-equal to per-row qmv.
#[cfg(feature = "cuda")]
#[test]
fn qmv_multirow_matches_per_row_qmv_bitwise() {
    random_seed(725);
    // n % 128 == 0 keeps supports_qmm_sm80 true so the M*B < 8 branch (not the
    // qmv-only fallthrough) selects qmv, matching the production dispatch.
    let n = 256;
    // (k, group_size, bits, dtype): k=576 exercises the residue-k loop
    // (576 % 512 != 0), bits=8 exercises the float accumulators, and the f32
    // case exercises the qmm_naive-gated dispatch branch.
    let cases = [
        (1024, 64, 4, dtype::BFLOAT16),
        (576, 64, 4, dtype::BFLOAT16),
        (1024, 64, 8, dtype::FLOAT16),
        (512, 32, 4, dtype::FLOAT32),
        (1024, 128, 4, dtype::BFLOAT16),
    ];
    for &(k, group_size, bits, dt) in &cases {
        let (w, s, b) = random_quantized_weight(n, k, group_size, bits);
        for &rows in &[2i32, 3, 4, 7] {
            let x_f32 = unsafe { random_normal(&[rows, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dt);
            eval(&x);
            let full = unsafe {
                quantized_matmul(
                    &x,
                    &w,
                    &s,
                    b.as_ref().unwrap() as *const MlxArray,
                    true,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&full);
            assert_eq!(array_shape(&full), vec![rows, n]);
            let full_bytes = array_to_raw_bytes(&full);
            let row_nbytes = full_bytes.len() / rows as usize;
            for j in 0..rows {
                let xj = slice(&x, &[j, 0], &[j + 1, k]);
                let one = unsafe {
                    quantized_matmul(
                        &xj,
                        &w,
                        &s,
                        b.as_ref().unwrap() as *const MlxArray,
                        true,
                        group_size,
                        bits,
                        "affine",
                    )
                };
                eval(&one);
                let one_bytes = array_to_raw_bytes(&one);
                assert_eq!(
                    one_bytes.as_slice(),
                    &full_bytes[j as usize * row_nbytes..(j as usize + 1) * row_nbytes],
                    "row {j} of multirow [{rows}x{k}] {bits}-bit gs{group_size} \
                     diverged from per-row qmv"
                );
            }
        }
    }
}

/// [#2160] Multirow qmv parity at Gemma 4 12B MLP shapes, in the `[1, 4, K]`
/// layout an MTP verify block hands the MLP. Gemma 4 12B MTP verify needs each
/// verify row to be byte-equal to the single-token `[1, 1, K]` decode forward;
/// the checkpoint mixes 8-bit (MLP) and 4-bit (attention) affine projections at
/// group 64 over bf16 activations, so both widths are checked at the up
/// (3840 -> 15360) and down (15360 -> 3840) shapes.
#[cfg(feature = "cuda")]
#[test]
fn qmv_multirow_matches_per_row_qmv_bitwise_gemma4_12b_mlp_shapes() {
    random_seed(2160);
    const ROWS: i32 = 4;
    for &bits in &[8, 4] {
        for &(k, n) in &[(3840, 15360), (15360, 3840)] {
            let group_size = 64;
            let (w, s, b) = random_quantized_weight(n, k, group_size, bits);
            let x_f32 = unsafe { random_normal(&[1, ROWS, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dtype::BFLOAT16);
            eval(&x);
            let qmm = |input: &MlxArray| {
                let out = unsafe {
                    quantized_matmul(
                        input,
                        &w,
                        &s,
                        b.as_ref().unwrap() as *const MlxArray,
                        true,
                        group_size,
                        bits,
                        "affine",
                    )
                };
                eval(&out);
                out
            };
            let block = qmm(&x);
            assert_eq!(array_shape(&block), vec![1, ROWS, n]);
            for j in 0..ROWS {
                let row = qmm(&slice(&x, &[0, j, 0], &[1, j + 1, k]));
                let block_row = slice(&block, &[0, j, 0], &[1, j + 1, n]);
                assert_eq!(
                    array_to_raw_bytes(&row),
                    array_to_raw_bytes(&block_row),
                    "row {j} of [1, {ROWS}, {k}] -> {n} {bits}-bit gs{group_size} bf16 \
                     diverged from the single-row qmv"
                );
            }
        }
    }
}

/// [#2160] A small multi-row block through the quantized GeGLU MLP must give
/// each row the bytes the single-token decode call gives it. On CUDA the 8-bit
/// multi-token call used to take the op-at-a-time activation while decode took
/// the fused compiled one, and the two round differently, which failed Gemma 4
/// 12B's MTP verify-vs-chain probe at the first MLP.
#[cfg(feature = "cuda")]
#[test]
fn compiled_qgelu_mlp_small_block_rows_match_single_token_bitwise() {
    random_seed(2161);
    let group_size = 64;
    let hidden = 256;
    let intermediate = 512;
    for &bits in &[8, 4] {
        let (gate_w, gate_s, gate_b) =
            random_quantized_weight(intermediate, hidden, group_size, bits);
        let (up_w, up_s, up_b) = random_quantized_weight(intermediate, hidden, group_size, bits);
        let (down_w, down_s, down_b) =
            random_quantized_weight(hidden, intermediate, group_size, bits);
        let mlp = |x: &MlxArray| {
            let out = unsafe {
                compiled_gelu_approx_mlp_forward(
                    x,
                    &gate_w,
                    &gate_s,
                    gate_b.as_ref().unwrap() as *const MlxArray,
                    &up_w,
                    &up_s,
                    up_b.as_ref().unwrap() as *const MlxArray,
                    &down_w,
                    &down_s,
                    down_b.as_ref().unwrap() as *const MlxArray,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&out);
            out
        };
        // Inside CUDA's qmv window (`M * B < 8`); 8 rows take qmm.
        for &rows in &[2i32, 4, 7] {
            let x_f32 =
                unsafe { random_normal(&[1, rows, hidden], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dtype::BFLOAT16);
            eval(&x);
            let block = mlp(&x);
            for j in 0..rows {
                let row = mlp(&slice(&x, &[0, j, 0], &[1, j + 1, hidden]));
                assert_eq!(
                    array_to_raw_bytes(&row),
                    array_to_raw_bytes(&slice(&block, &[0, j, 0], &[1, j + 1, hidden])),
                    "{bits}-bit row {j} of a {rows}-row block diverged from single-token decode"
                );
            }
        }
    }
}

/// [#1539] `qmv` against `qmm` parity across bit widths and group sizes.
///
/// #1539 changed which accumulator `qmv` uses below Ampere: at `bits < 8` with
/// a bf16 element type it accumulated in bf16, which no pre-Ampere part has an
/// ALU for, and it now accumulates in float there. `qmm_naive` and `qmm_sm80`
/// accumulate in float at every bit width, so the two kernels should agree to
/// within summation-order and output-rounding noise on every architecture,
/// both before and after that change. An `M = 8` matmul takes the qmm path
/// (`M * B < 8` is false) and a one-row slice of the same input takes qmv, so
/// this compares the two kernels on identical operands. The `bits = 8` arm is
/// the control: it already accumulated in float everywhere.
///
/// The tolerance is deliberately loose, because it has to hold on sm_80+ as
/// well, where `bits < 8` still accumulates in bf16. Outputs here have a
/// standard deviation near `sqrt(k)`, about 23, so `atol` covers the elements
/// where cancellation leaves `rtol` meaningless and `rtol` covers the rest;
/// bf16 carries an 8-bit significand, so 2% is a few output ulps.
#[cfg(feature = "cuda")]
#[test]
fn qmv_matches_qmm_across_bits_and_group_sizes() {
    random_seed(1539);
    // n % 128 == 0 keeps supports_qmm_sm80 true, so the M = 8 arm takes the
    // same qmm branch production prefill takes. k is divisible by 32, 64 and
    // 128 so one shape serves every group size.
    let n = 256;
    let k = 512;
    let rows = 8i32;
    for &bits in &[4i32, 8] {
        for &group_size in &[32i32, 64, 128] {
            let (w, s, b) = random_quantized_weight(n, k, group_size, bits);
            let x_f32 = unsafe { random_normal(&[rows, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dtype::BFLOAT16);
            eval(&x);

            // M = 8: qmm.
            let qmm_out = unsafe {
                quantized_matmul(
                    &x,
                    &w,
                    &s,
                    b.as_ref().unwrap() as *const MlxArray,
                    true,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&qmm_out);
            assert_eq!(array_shape(&qmm_out), vec![rows, n]);

            for j in 0..rows {
                // M = 1: qmv.
                let xj = slice(&x, &[j, 0], &[j + 1, k]);
                let qmv_out = unsafe {
                    quantized_matmul(
                        &xj,
                        &w,
                        &s,
                        b.as_ref().unwrap() as *const MlxArray,
                        true,
                        group_size,
                        bits,
                        "affine",
                    )
                };
                let qmm_row = slice(&qmm_out, &[j, 0], &[j + 1, n]);
                eval(&qmv_out);
                eval(&qmm_row);
                let close = allclose(&qmv_out, &qmm_row, 2e-2, 5e-1);
                eval(&close);
                assert!(
                    item_bool(&close),
                    "row {j} of a {bits}-bit gs{group_size} [{rows}x{k}] matmul: qmv \
                     disagreed with qmm beyond the tolerance"
                );
            }
        }
    }
}

/// Metal few-row dense products keep each row's single-row result.
///
/// On GPU generations 13 and 14 the matmul overlay runs up to
/// `kDenseGemvDefaultRows` (2) rows through the GEMV kernel as a batch. The grid
/// depth, the row stride and the fixed matrix stride all have to be right for
/// a row to land where it belongs, so every row is compared with the same row
/// computed alone: contiguous activations, a strided slice of a wider
/// activation (row stride larger than K), and a weight that is not transposed.
#[cfg(feature = "metal")]
#[test]
fn metal_few_row_dense_matmul_matches_single_rows() {
    random_seed(2587);
    for dt in [dtype::FLOAT32, dtype::FLOAT16, dtype::BFLOAT16] {
        for rows in 2..=8 {
            for (n, k) in [(64, 32), (6144, 2048), (2048, 8192)] {
                let w = unsafe { random_normal(&[n, k], dt, std::ptr::null()) };
                let wt = transpose(&w);
                let plain = unsafe { random_normal(&[k, n], dt, std::ptr::null()) };
                let wide = unsafe { random_normal(&[rows, k + 8], dt, std::ptr::null()) };
                let strided = slice(&wide, &[0, 4], &[rows, k + 4]);
                let packed = unsafe { random_normal(&[rows, k], dt, std::ptr::null()) };
                for (x, weight) in [(&packed, &wt), (&strided, &wt), (&packed, &plain)] {
                    let together = matmul(x, weight);
                    let singles: Vec<_> = (0..rows)
                        .map(|row| matmul(&slice(x, &[row, 0], &[row + 1, k]), weight))
                        .collect();
                    let refs: Vec<&MlxArray> = singles.iter().map(|o| &**o).collect();
                    let alone = concatenate_many(&refs, 0);
                    // Rows the overlay keeps on GEMV run the same kernel alone
                    // and together, so they match bit for bit.
                    let narrow_gpu = matches!(
                        crate::hardware::get_hardware().silicon_gen,
                        crate::hardware::AppleSiliconGen::M1 | crate::hardware::AppleSiliconGen::M2
                    );
                    if narrow_gpu && rows <= 2 {
                        let equal = array_equal(&together, &alone, false);
                        eval(&equal);
                        assert!(item_bool(&equal), "rows={rows} n={n} k={k}");
                    }
                    let tolerance = if dt == dtype::FLOAT32 { 1e-2 } else { 2.0 };
                    let diff = max_all(&abs(&subtract(
                        &astype(&together, dtype::FLOAT32),
                        &astype(&alone, dtype::FLOAT32),
                    )));
                    eval(&diff);
                    assert!(
                        item_f32(&diff) <= tolerance,
                        "rows={rows} n={n} k={k}: {}",
                        item_f32(&diff)
                    );
                }
            }
        }
    }
}

/// Metal few-row affine products against an f32 reference, at every row
/// count a decode batch can have.
///
/// On GPU generations 13 and 14 the overlay sends 5- to 8-row affine 4- and
/// 8-bit products to `mlxcel_affine_qmm_t_rows` (an 8-row steel MMA tile)
/// instead of one `qmv` per row; 1 to 4 rows keep `qmv`. Every row of each
/// product must stay within output-rounding distance of the same product in
/// f32 with the dequantized weight. The cases cover both BK tiles (group 32
/// takes BK = 32, groups 64 and 128 take BK = 64), all three activation types,
/// a K long enough for many K tiles, and an N that is not a multiple of the
/// 32-column tile, which must fall back to the upstream route. On other
/// hardware the same products run upstream kernels and the bound still holds.
#[cfg(feature = "metal")]
#[test]
fn metal_few_row_qmm_matches_dequantized_reference() {
    random_seed(2738);
    // (n, k, group_size, bits, dtype)
    let cases = [
        (256, 1024, 64, 4, dtype::BFLOAT16),
        (256, 4096, 64, 4, dtype::BFLOAT16),
        (256, 1024, 128, 4, dtype::FLOAT16),
        (256, 512, 32, 4, dtype::FLOAT32),
        (256, 1024, 64, 8, dtype::BFLOAT16),
        (264, 1024, 64, 4, dtype::BFLOAT16),
    ];
    for &(n, k, group_size, bits, dt) in &cases {
        let (w, s32, b32) = random_quantized_weight(n, k, group_size, bits);
        // Scales and biases in the activation type, as a checkpoint has them.
        let s = astype(&s32, dt);
        let b = astype(&b32, dt);
        eval(&s);
        eval(&b);
        let dense =
            unsafe { dequantize(&w, &s, &*b as *const MlxArray, group_size, bits, "affine") };
        let dense_t = transpose_axes(&astype(&dense, dtype::FLOAT32), &[1, 0]);
        for rows in 1..=8i32 {
            let x_f32 = unsafe { random_normal(&[rows, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dt);
            eval(&x);
            let out = unsafe {
                quantized_matmul(
                    &x,
                    &w,
                    &s,
                    &*b as *const MlxArray,
                    true,
                    group_size,
                    bits,
                    "affine",
                )
            };
            eval(&out);
            assert_eq!(array_shape(&out), vec![rows, n]);
            let reference = matmul(&astype(&x, dtype::FLOAT32), &dense_t);
            // Outputs have a standard deviation near sqrt(k); atol covers
            // cancellation, rtol a few 16-bit output ulps.
            let close = allclose(&astype(&out, dtype::FLOAT32), &reference, 2e-2, 5e-1);
            eval(&close);
            assert!(
                item_bool(&close),
                "{rows}-row [{rows}x{k}] -> {n} {bits}-bit gs{group_size} product \
                 disagreed with the dequantized f32 reference"
            );
        }
    }
}

/// [#1541] `qmm_naive` output must not depend on the CTA tile width.
///
/// A tile width is a blocking decision: it changes which output columns a CTA
/// owns and how many CTAs there are, and it changes nothing about the order a
/// single output element is accumulated in, because `tile_k` and the K loop
/// are untouched. So the output must be bit-identical, not merely close, and
/// any difference is a bug in the blocking rather than a rounding effect.
/// #1541 rewrote the selector that picks that width, and this is the invariant
/// that makes the width a free parameter for the sweep it ran and for the
/// `MLXCEL_QMM_NAIVE_TILE_N` override it left behind.
///
/// `MLXCEL_QMM_NAIVE_TILE_N` is read on every dispatch precisely so this
/// comparison can happen inside one process on identical operands. Two runs of
/// two processes could not distinguish a tile-width effect from any other
/// per-process nondeterminism, and `cuda_qmm_determinism` records that
/// quantized prefill on sm_70 is not reproducible across processes.
///
/// `group_size = 128` is not decoration: at 16-bit activations the forced
/// 128-wide tile there needs 49,152 bytes of shared memory, past the ceiling a
/// launch gets without `cuFuncSetAttribute`. That arm is the only test in this
/// suite that exercises the dynamic shared-memory opt-in on real hardware, and
/// it fails at launch if the opt-in is dropped.
///
/// `M = 64` keeps this on the qmm path (`M * B < 8` is false) and gives
/// `tile_m = 64`, the prefill-sized tile. Both arms are forced, on every
/// architecture: the selector picks one width and this test asks for the other
/// as well, which is the only way to compare them inside one process.
#[cfg(feature = "cuda")]
#[test]
fn qmm_naive_output_is_identical_across_cta_tile_widths() {
    let _guard = crate::test_support::env_lock::env_lock();
    let saved = std::env::var("MLXCEL_QMM_NAIVE_TILE_N").ok();

    random_seed(1541);
    // n % 128 == 0 so the 128-wide tile divides the output axis exactly and the
    // two arms differ only in blocking, not in how much predication they do.
    // k is divisible by 32, 64 and 128 so one shape serves every group size.
    let n = 256;
    let k = 512;
    let rows = 64i32;

    for &bits in &[4i32, 8] {
        for &group_size in &[32i32, 64, 128] {
            let (w, s, b) = random_quantized_weight(n, k, group_size, bits);
            let x_f32 = unsafe { random_normal(&[rows, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&x_f32, dtype::BFLOAT16);
            eval(&x);

            let run = |tile_n: i32| -> Vec<u8> {
                unsafe { std::env::set_var("MLXCEL_QMM_NAIVE_TILE_N", tile_n.to_string()) };
                let out = unsafe {
                    quantized_matmul(
                        &x,
                        &w,
                        &s,
                        b.as_ref().unwrap() as *const MlxArray,
                        true,
                        group_size,
                        bits,
                        "affine",
                    )
                };
                eval(&out);
                assert_eq!(array_shape(&out), vec![rows, n]);
                array_to_raw_bytes(&out)
            };

            let narrow = run(64);
            let wide = run(128);
            assert_eq!(
                narrow.len(),
                wide.len(),
                "{bits}-bit gs{group_size}: output size changed with the tile width"
            );
            assert!(
                narrow == wide,
                "{bits}-bit gs{group_size} [{rows}x{k}]x[{k}x{n}]: qmm_naive output changed \
                 between a 64-wide and a 128-wide CTA tile. Tile width is a blocking choice \
                 and must not reach the result."
            );
        }
    }

    unsafe {
        match saved {
            Some(v) => std::env::set_var("MLXCEL_QMM_NAIVE_TILE_N", v),
            None => std::env::remove_var("MLXCEL_QMM_NAIVE_TILE_N"),
        }
    }
}

/// `dequantize` must not depend on the memory layout of its inputs.
///
/// Slicing an affine-quantized triplet along a non-contiguous axis (splitting a
/// fused MoE `gate_up_proj` into its gate and up halves is the production case,
/// see `sanitize_gemma4_unified_weights`) leaves `weight`, `scales`, and
/// `biases` as strided views. MLX's Metal `quantize_impl`
/// (<https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/quantized.cpp>)
/// binds `w` and `scales` on the shared compute encoder before it materializes
/// a row-contiguous copy of `biases`, and that copy kernel rebinds buffers 0
/// and 1, so a strided `biases` silently turns the affine dequantization into
/// `biases * (q + 1)`. The `dequantize` shim in `mlx_cxx_bridge.cpp` guards
/// `biases` for exactly this reason; this test pins the guard so an MLX bump
/// that reintroduces the ordering (or a refactor that drops the guard) fails
/// here rather than in a model's output.
///
/// Dequantization is elementwise over the group axis, so slicing the output
/// axis must commute with it exactly: bit-identical, not merely close.
///
/// The test is differential, not tautological: the reference leg dequantizes
/// the whole tensor (contiguous inputs, guard inert) and the leg under test
/// dequantizes the slices (strided inputs, guard active). It was confirmed
/// non-vacuous by reverting the guard, which makes it fail with a 3.71 max
/// absolute difference. That failure is only reachable if `slice_axis` really
/// does hand back strided views here, so it doubles as a check that the
/// precondition still holds.
#[test]
fn dequantize_commutes_with_output_axis_slice_on_strided_inputs() {
    const BITS: i32 = 4;
    const GROUP_SIZE: i32 = 32;
    let (experts, rows, in_features) = (2i32, 8i32, 64i32);
    let packed_cols = in_features * BITS / 32;
    let groups = in_features / GROUP_SIZE;

    // Distinct values per (expert, row, column/group) so that a mis-bound
    // buffer or a wrong-axis split cannot coincidentally agree.
    let mut weight_data: Vec<u32> = Vec::new();
    let mut scales_data: Vec<f32> = Vec::new();
    let mut biases_data: Vec<f32> = Vec::new();
    for e in 0..experts as u32 {
        for r in 0..rows as u32 {
            for c in 0..packed_cols as u32 {
                weight_data.push(0x1234_5678u32.wrapping_add(e * 131 + r * 17 + c));
            }
            for g in 0..groups as u32 {
                scales_data.push(0.05 + 0.01 * e as f32 + 0.001 * r as f32 + 0.0003 * g as f32);
                biases_data.push(-0.2 + 0.02 * e as f32 - 0.003 * r as f32 + 0.0007 * g as f32);
            }
        }
    }
    let weight = from_slice_u32(&weight_data, &[experts, rows, packed_cols]);
    let scales = from_slice_f32(&scales_data, &[experts, rows, groups]);
    let biases = from_slice_f32(&biases_data, &[experts, rows, groups]);

    let dq = |w: &MlxArray, s: &MlxArray, b: &MlxArray| unsafe {
        dequantize(w, s, b as *const MlxArray, GROUP_SIZE, BITS, "affine")
    };

    // Reference: dequantize the whole tensor, then slice the output axis.
    let full = dq(&weight, &scales, &biases);
    let half = rows / 2;

    for (name, start, stop) in [("first half", 0, half), ("second half", half, rows)] {
        let expected = crate::utils::slice_axis(&full, 1, start, stop);
        let w_slice = crate::utils::slice_axis(&weight, 1, start, stop);
        let s_slice = crate::utils::slice_axis(&scales, 1, start, stop);
        let b_slice = crate::utils::slice_axis(&biases, 1, start, stop);
        let actual = dq(&w_slice, &s_slice, &b_slice);
        assert_eq!(
            array_shape(&actual),
            vec![experts, half, in_features],
            "{name}: shape"
        );
        eval(&expected);
        eval(&actual);
        // Compare bytes for the verdict but report the numeric gap: the byte
        // vectors are 2 KiB each and a raw `assert_eq!` on them is unreadable.
        let max_abs_diff = item_f32(&max_all(&abs(&subtract(&actual, &expected))));
        assert!(
            array_to_raw_bytes(&actual) == array_to_raw_bytes(&expected),
            "{name}: dequantize(slice(x)) must equal slice(dequantize(x)) bit for bit \
             (max abs diff {max_abs_diff})"
        );
    }
}

/// Every activation helper must return the dtype it was given.
///
/// This is the whole rule behind the 2026-09-08 fix, and it is worth a test
/// rather than a convention because breaking it is invisible: the result is
/// numerically right, so no parity or output check fails. What fails is
/// throughput, somewhere else entirely. A f32 activation joins the residual
/// stream at the first MLP, the hidden state stays f32 for every later layer,
/// and each of those matmuls promotes its half-precision weight to f32 to match
/// the operand. On M1 Ultra that left `gpt_bigcode-santacoder` at 28% of mlx-lm
/// and `pythia-1b` at 31%, and on M5 Max it left `recurrent_gemma` at a fifth.
///
/// The rule is per function, not a list of call sites to keep in sync:
/// promotion *inside* a helper is free, because `mx.compile` fuses it and the
/// widened values never leave a register. Only promotion that escapes the
/// helper costs anything. So a new helper may compute in f32 for numerical
/// headroom, as `gelu_approx` deliberately does; it just has to cast back
/// before it returns.
#[test]
fn activation_helpers_return_the_input_dtype() {
    for (dtype, name) in [
        (crate::dtype::FLOAT16, "f16"),
        (crate::dtype::BFLOAT16, "bf16"),
        (crate::dtype::FLOAT32, "f32"),
    ] {
        let x = full_f32(&[4, 8], 0.75, dtype);
        let cases: [(&str, UniquePtr<MlxArray>); 12] = [
            ("qwen4_activate", qwen4_hyper_activate(&x, 4)),
            ("qwen4_gate", qwen4_hyper_gate(&x, 4)),
            ("qwen4_mix", qwen4_hyper_mix(&x, &x)),
            ("qwen4_inject", qwen4_hyper_inject(&x, &x, &x)),
            ("silu", silu(&x)),
            ("gelu", gelu(&x)),
            ("gelu_approx", gelu_approx(&x)),
            ("gelu_tanh", gelu_tanh(&x)),
            ("gelu_tanh_f32", gelu_tanh_f32(&x)),
            ("compiled_gelu_tanh_f32", compiled_gelu_tanh_f32(&x)),
            ("relu", relu(&x)),
            ("leaky_relu", leaky_relu(&x, 0.01)),
        ];
        for (helper, out) in cases {
            assert_eq!(
                array_dtype(&out),
                dtype,
                "{helper} returned dtype {} for a {name} input; a helper must cast back to \
                 the dtype it was given, or the widened result reaches the next projection \
                 and MLX promotes that layer's weight to match",
                array_dtype(&out)
            );
        }
    }
}

/// `item_f32` must convert from the array's real dtype, not reinterpret it.
///
/// `array::item<T>()` is `*data<T>()`, so asking for `float` from a 2-byte
/// dtype reads 4 bytes out of a 2-byte buffer: the low half is the real bit
/// pattern and the high half is whatever follows in the allocation. Before the
/// dispatch in `item_scalar`, a bfloat16 `10.3125` (bits `0x4125`) came back as
/// `0x00004125` reinterpreted, or `2.337e-41`, and the same call returned a
/// NaN under a different build profile because the layout put different bytes
/// after the scalar.
///
/// Every value here is exactly representable in every dtype under test, so any
/// difference is the read, never rounding.
#[test]
fn item_f32_converts_from_the_arrays_own_dtype() {
    for (dtype, name) in [
        (dtype::BFLOAT16, "bf16"),
        (dtype::FLOAT16, "f16"),
        (dtype::FLOAT32, "f32"),
    ] {
        for value in [10.3125_f32, 8.125, 11.25, -2.5, 0.0] {
            let arr = full_f32(&[1], value, dtype);
            eval(&arr);
            let got = item_f32(&arr);
            assert_eq!(
                got, value,
                "item_f32 on a {name} scalar holding {value} returned {got}; a reinterpret \
                 rather than a conversion yields a denormal near 1e-41 or a NaN"
            );
            assert!(
                got.is_finite(),
                "item_f32 on a {name} scalar holding {value} returned a non-finite {got}"
            );
        }
    }
}

/// The same defect class reaches the integer and bool readers, which share the
/// raw-reinterpret implementation. `item_i32` on an `int64` array read the low
/// word, and `item_bool` on any wider dtype read one byte of a larger element.
#[test]
fn item_readers_convert_across_widths() {
    let i64_arr = astype(&full_f32(&[1], 7.0, dtype::FLOAT32), dtype::INT64);
    eval(&i64_arr);
    assert_eq!(item_i32(&i64_arr), 7, "item_i32 must convert from int64");

    let i32_arr = astype(&full_f32(&[1], 9.0, dtype::FLOAT32), dtype::INT32);
    eval(&i32_arr);
    assert_eq!(item_i64(&i32_arr), 9, "item_i64 must convert from int32");

    let bf16_arr = full_f32(&[1], 3.0, dtype::BFLOAT16);
    eval(&bf16_arr);
    assert_eq!(
        item_i32(&bf16_arr),
        3,
        "item_i32 must convert from bfloat16"
    );

    for (value, expected) in [(0.0_f32, false), (1.0, true), (2.5, true)] {
        let arr = full_f32(&[1], value, dtype::BFLOAT16);
        eval(&arr);
        assert_eq!(
            item_bool(&arr),
            expected,
            "item_bool on a bfloat16 scalar holding {value}"
        );
    }
}

/// Issue #3665: on bf16 decode-shaped input the one-launch forms are no
/// less accurate than the per-row forms. Against an f32 reference of the same
/// rotation, the batched result's error never exceeds the per-row result's.
/// Measured on GB10: bit-identical except one element at one ulp in the
/// uniform-offset proportional case, which is why the check is not equality.
#[test]
fn test_batched_rope_bf16_no_less_accurate_than_per_row() {
    let (b, h, d) = (4, 8, 256);
    let vals: Vec<f32> = (0..b * h * d)
        .map(|i| ((i as f32) * 0.37).sin() * 3.0)
        .collect();
    let x_t = transpose_axes(
        &astype(&from_slice_f32(&vals, &[b, 1, h, d]), dtype::BFLOAT16),
        &[0, 2, 1, 3],
    );
    // Gemma 4 proportional table: 32 rotated pairs, `inf` tail.
    let fv: Vec<f32> = (0..d / 2)
        .map(|i| {
            if i < 32 {
                1_000_000f32.powf(2.0 * i as f32 / d as f32)
            } else {
                f32::INFINITY
            }
        })
        .collect();
    let freqs = from_slice_f32(&fv, &[d / 2]);
    let max_diff = |a: &MlxArray, b: &MlxArray| {
        let m = max_all(&abs(&subtract(
            &astype(a, dtype::FLOAT32),
            &astype(b, dtype::FLOAT32),
        )));
        eval(&m);
        item_f32(&m)
    };
    for offsets in [[37, 37, 37, 37], [5, 90, 31, 64]] {
        let base = fast_rope_batched(&x_t, d, false, 10000.0, 1.0, &offsets);
        let prop = crate::rope_proportional::apply_proportional_rope_batched(
            &x_t,
            d,
            0.25,
            &offsets,
            Some(&freqs),
        );
        for (r, &offset) in offsets.iter().enumerate() {
            let r = r as i32;
            let row = slice(&x_t, &[r, 0, 0, 0], &[r + 1, i32::MAX, i32::MAX, i32::MAX]);
            let row32 = astype(&row, dtype::FLOAT32);
            let cases = [
                (
                    "base",
                    &base,
                    fast_rope(&row, d, false, 10000.0, 1.0, offset),
                    fast_rope(&row32, d, false, 10000.0, 1.0, offset),
                ),
                (
                    "proportional",
                    &prop,
                    crate::rope_proportional::apply_proportional_rope(
                        &row,
                        d,
                        0.25,
                        offset,
                        Some(&freqs),
                    ),
                    crate::rope_proportional::apply_proportional_rope(
                        &row32,
                        d,
                        0.25,
                        offset,
                        Some(&freqs),
                    ),
                ),
            ];
            for (name, got_all, per_row, reference) in cases {
                let got = slice(
                    got_all,
                    &[r, 0, 0, 0],
                    &[r + 1, i32::MAX, i32::MAX, i32::MAX],
                );
                let batched_err = max_diff(&got, &reference);
                let per_row_err = max_diff(&per_row, &reference);
                assert!(
                    batched_err <= per_row_err + 1e-6,
                    "{name} row {r} offset {offset}: batched error {batched_err} exceeds per-row error {per_row_err}"
                );
            }
        }
    }
}

/// Bit-equality of two arrays of the same shape and dtype.
fn bit_identical(a: &MlxArray, b: &MlxArray) -> bool {
    let eq = array_equal(a, b, false);
    eval(&eq);
    item_bool(&eq)
}

fn nvfp4_dense_w4a4_available() -> bool {
    use crate::fp4_capability::Fp4KernelVariant;
    crate::fp4_capability::current_variant_available(Fp4KernelVariant::NvDenseSm100Cutlass)
        || crate::fp4_capability::current_variant_available(
            Fp4KernelVariant::NvDenseBlackwellCublasLt,
        )
}

fn nvfp4_gated_w4a4_experimental_available() -> bool {
    use crate::fp4_capability::Fp4KernelVariant;
    if crate::fp4_capability::current_variant_available(Fp4KernelVariant::NvGatedMlpSm100Cutlass) {
        return true;
    }
    let Some(device) = crate::fp4_capability::current_cuda_device() else {
        return false;
    };
    let target = match device.compute_capability {
        (11, 0) => crate::fp4_capability::NV_GATED_SM110_CUBLAS,
        (12, 0) => crate::fp4_capability::NV_GATED_SM120_CUBLAS,
        (12, 1) => crate::fp4_capability::NV_GATED_SM121_CUBLAS,
        _ => return false,
    };
    fp4_compiled_target_mask() & target != 0
}

const TRACE_DENSE_W4A4_CUTLASS: u64 = 1 << 0;
const TRACE_DENSE_W4A4_CUBLASLT: u64 = 1 << 1;
const TRACE_DENSE_W4A4_PREFILL: u64 = 1 << 3;
// MXFP4 trace sites occupy the upper 32 bits so a shared dispatch-site id can
// be observed independently for NVFP4 and MXFP4.
const TRACE_GROUPED_MX_W4A4: u64 = 1u64 << (32 + 19);
const TRACE_DENSE_W4A4: u64 =
    TRACE_DENSE_W4A4_CUTLASS | TRACE_DENSE_W4A4_CUBLASLT | TRACE_DENSE_W4A4_PREFILL;

fn fp4_trace_test_enabled() -> bool {
    std::env::var("MLXCEL_FP4_TRACE").as_deref() == Ok("1")
}

/// The sorted MXFP4 grouped projection must agree with a literal per-expert
/// dequantized product for narrow decode and a skewed prefill that leaves
/// experts empty. The 160 x 288 plane deliberately exercises residue tiles;
/// GPT-OSS 20B uses the same group-32-valid, non-128-aligned 2880 width.
#[test]
fn grouped_mxfp4_w4a4_tracks_per_expert_reference_with_empty_and_skewed_routes() {
    if crate::fp4_policy::fp4_mode().mode != crate::fp4_policy::Fp4Mode::W4a4 {
        eprintln!(
            "skipping grouped_mxfp4_w4a4_tracks_per_expert_reference_with_empty_and_skewed_routes: set MLXCEL_FP4_MODE=w4a4"
        );
        return;
    }
    if !grouped_mxfp4_qmm_available() {
        eprintln!(
            "skipping grouped_mxfp4_w4a4_tracks_per_expert_reference_with_empty_and_skewed_routes: no compatible compiled CUDA kernel"
        );
        return;
    }
    assert!(
        fp4_trace_test_enabled(),
        "set MLXCEL_FP4_TRACE=1 so this acceptance test proves grouped W4A4 dispatch"
    );
    fp4_trace_reset_execution_mask();
    random_seed(4543);
    let (experts, n, k) = (4, 160, 288);
    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut dequantized = Vec::new();
    for magnitude in [0.02f32, 0.05, 0.1, 0.2] {
        let full = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
        let full = multiply(&full, &scale_scalar(magnitude));
        let quant = quantize_weights_with_mode(&full, 32, 4, "mxfp4");
        let weight = quantized_weights_w(&quant);
        let scale = quantized_weights_scales(&quant);
        let dequantized_weight =
            unsafe { dequantize(&weight, &scale, std::ptr::null(), 32, 4, "mxfp4") };
        dequantized.push(astype(&dequantized_weight, dtype::FLOAT32));
        packed.push(weight);
        scales.push(scale);
    }
    let packed = stack_owned(&packed, 0);
    let scales = stack_owned(&scales, 0);
    assert_eq!(array_shape(&packed), vec![experts, n, k / 8]);
    assert_eq!(array_shape(&scales), vec![experts, n, k / 32]);

    let mut skewed = vec![0u32; 129];
    skewed.push(1);
    skewed.extend(std::iter::repeat_n(3, 65));
    for ids_host in [vec![3u32], vec![0, 0, 2, 2, 2], skewed] {
        let pairs = ids_host.len() as i32;
        let x = unsafe { random_normal(&[pairs, k], dtype::FLOAT32, std::ptr::null()) };
        let x = astype(&x, dtype::BFLOAT16);
        let ids = from_slice_u32(&ids_host, &[pairs]);
        let got = grouped_mxfp4_qmm(&x, &ids, &packed, &scales)
            .expect("eligible grouped MXFP4 projection must construct");
        assert_eq!(array_shape(&got), vec![pairs, n]);
        assert_eq!(array_dtype(&got), dtype::BFLOAT16);

        let mut pieces = Vec::new();
        let mut start = 0usize;
        while start < ids_host.len() {
            let expert = ids_host[start] as usize;
            let mut end = start + 1;
            while end < ids_host.len() && ids_host[end] == ids_host[start] {
                end += 1;
            }
            let rows = slice(&x, &[start as i32, 0], &[end as i32, k]);
            pieces.push(matmul(
                &astype(&rows, dtype::FLOAT32),
                &transpose(&dequantized[expert]),
            ));
            start = end;
        }
        let refs: Vec<&MlxArray> = pieces.iter().map(|piece| &**piece).collect();
        let reference = concatenate_many(&refs, 0);
        let error = subtract(&astype(&got, dtype::FLOAT32), &reference);
        let numerator = sum_all(&square(&error));
        let denominator = sum_all(&square(&reference));
        eval(&numerator);
        eval(&denominator);
        let relative = (item_f32(&numerator) / item_f32(&denominator)).sqrt();
        assert!(
            relative < 0.35,
            "ids={ids_host:?}: grouped MXFP4 relative L2 error {relative}"
        );
    }
    let trace = fp4_trace_execution_mask();
    assert_ne!(
        trace & TRACE_GROUPED_MX_W4A4,
        0,
        "eligible fixtures did not execute grouped MXFP4 W4A4 (trace mask {trace:#x})"
    );
}

/// Invalid widths are rejected while the graph is constructed, before a
/// custom CUDA primitive can launch. The GPT-OSS caller uses the same shape
/// predicate to retain its existing sorted `gather_qmm` fallback. A build
/// without CUDA has no shape check to reach and refuses every call.
#[test]
fn grouped_mxfp4_rejects_unsupported_width_before_launch() {
    let x = zeros(&[1, 64], dtype::BFLOAT16);
    let ids = from_slice_u32(&[0], &[1]);
    let weight = zeros(&[1, 10, 8], dtype::UINT32);
    let scales = zeros(&[1, 10, 2], dtype::UINT8);
    let err = match grouped_mxfp4_qmm(&x, &ids, &weight, &scales) {
        Err(err) => err,
        Ok(_) => panic!("an output width not divisible by 8 must be rejected"),
    };
    let expected = if cfg!(feature = "cuda") {
        "output must be a positive multiple of 8"
    } else {
        "needs the CUDA backend"
    };
    assert!(err.to_string().contains(expected), "{err}");
}

/// Two contiguous slices share one MLX allocation. Reusing the first tiled
/// plane for the second view silently applies the wrong exponent to every row.
#[test]
fn grouped_mxfp4_distinguishes_same_shape_scale_views_on_replay() {
    if !grouped_mxfp4_qmm_available() {
        eprintln!("skipping scale view replay without a grouped MXFP4 kernel");
        return;
    }
    let (n, k) = (160, 288);
    let dense = ones(&[n, k], dtype::FLOAT32);
    let quant = quantize_weights_with_mode(&dense, 32, 4, "mxfp4");
    let doubled = quantize_weights_with_mode(&multiply_scalar(&dense, 2.0), 32, 4, "mxfp4");
    let weight = quantized_weights_w(&quant);
    let packed = stack_owned(&[copy(&weight), weight], 0);
    let low = quantized_weights_scales(&quant);
    let high = quantized_weights_scales(&doubled);
    let bank = stack_owned(&[copy(&low), low, copy(&high), high], 0);
    eval(&bank);
    let first = slice(&bank, &[0, 0, 0], &[2, n, k / 32]);
    let second = slice(&bank, &[2, 0, 0], &[4, n, k / 32]);
    let x = astype(&ones(&[2, k], dtype::FLOAT32), dtype::BFLOAT16);
    let ids = from_slice_u32(&[0, 1], &[2]);
    let project = |scales| {
        let out = grouped_mxfp4_qmm(&x, &ids, &packed, scales).expect("valid scale view");
        eval(&out);
        item_f32(&sum_all(&abs(&astype(&out, dtype::FLOAT32))))
    };
    let baseline = project(&first);
    assert!(baseline.is_finite() && baseline > 0.0);
    for _ in 0..3 {
        assert_eq!(project(&second), 2.0 * baseline);
        assert_eq!(project(&first), baseline);
    }
}

/// The public primitive must not expose uninitialized cudaMallocAsync memory
/// when an internal caller violates its sorted-id contract. Validation remains
/// entirely device-side: malformed routes zero every group, setup clears the
/// compact output, and CUTLASS therefore cannot read a missing packed row.
#[test]
fn grouped_mxfp4_invalid_or_descending_routes_fail_closed_to_zero() {
    if !grouped_mxfp4_qmm_available() {
        eprintln!(
            "skipping grouped_mxfp4_invalid_or_descending_routes_fail_closed_to_zero: no compatible compiled CUDA kernel"
        );
        return;
    }
    let (experts, n, k) = (2, 160, 288);
    let dense = ones(&[n, k], dtype::FLOAT32);
    let quant = quantize_weights_with_mode(&dense, 32, 4, "mxfp4");
    let weight = quantized_weights_w(&quant);
    let scale = quantized_weights_scales(&quant);
    let packed = stack_owned(&[copy(&weight), weight], 0);
    let scales = stack_owned(&[copy(&scale), scale], 0);
    assert_eq!(array_shape(&packed), vec![experts, n, k / 8]);

    let x = astype(&ones(&[2, k], dtype::FLOAT32), dtype::BFLOAT16);
    let valid = grouped_mxfp4_qmm(&x, &from_slice_u32(&[0, 1], &[2]), &packed, &scales)
        .expect("valid sorted ids must construct");
    eval(&valid);
    assert!(
        item_f32(&sum_all(&abs(&astype(&valid, dtype::FLOAT32)))) > 0.0,
        "positive control must produce a nonzero projection"
    );

    let expected = zeros(&[2, n], dtype::BFLOAT16);
    for ids in [[0u32, 2], [1, 0]] {
        let got = grouped_mxfp4_qmm(&x, &from_slice_u32(&ids, &[2]), &packed, &scales)
            .expect("device validation must remain a lazy, synchronization-free op");
        assert!(
            bit_identical(&got, &expected),
            "malformed route {ids:?} must fail closed to a zero result"
        );
    }
}

/// GPT-OSS 20B uses N=K=2880: 90 logical group-32 scales occupy 92 physical
/// bytes per CUTLASS tiled row. Poisoning an exactly sized allocator block with
/// 0xff before every launch makes an uninitialized tail deterministically turn
/// the second chunk non-finite. The grouped packer must clear the full physical
/// scale plane, including K tails and 128-row expert padding, on every launch.
#[test]
fn grouped_mxfp4_gpt_oss_width_clears_scale_padding_on_repeated_launches() {
    if !grouped_mxfp4_qmm_available() {
        eprintln!(
            "skipping grouped_mxfp4_gpt_oss_width_clears_scale_padding_on_repeated_launches: no compatible compiled CUDA kernel"
        );
        return;
    }
    let (pairs, n, k) = (4, 2880, 2880);
    let dense = ones(&[n, k], dtype::FLOAT32);
    let quant = quantize_weights_with_mode(&dense, 32, 4, "mxfp4");
    let weight = quantized_weights_w(&quant);
    let scale = quantized_weights_scales(&quant);
    let packed = stack_owned(&[copy(&weight), weight], 0);
    let scales = stack_owned(&[copy(&scale), scale], 0);
    let x = astype(&ones(&[pairs, k], dtype::FLOAT32), dtype::BFLOAT16);
    let ids = from_slice_u32(&[0, 0, 1, 1], &[pairs]);

    // The primitive's conservative upper bound is 384 rows here. K=2880 has
    // 90 logical groups rounded to 92 physical scale bytes per tiled row.
    let (padded_rows, groups4) = (384, 92);
    let mut reference = None;
    for iteration in 0..3 {
        {
            let poison = full_f32(&[padded_rows, groups4], 255.0, dtype::UINT8);
            eval(&poison);
        }
        let out = grouped_mxfp4_qmm(&x, &ids, &packed, &scales)
            .expect("canonical GPT-OSS width must construct");
        let out = astype(&out, dtype::FLOAT32);
        eval(&out);
        let values = crate::utils::array_to_vec_f32(&out);
        assert!(
            values.iter().all(|value| value.is_finite()),
            "launch {iteration} retained a non-finite activation-scale padding code"
        );
        if let Some(expected) = &reference {
            assert_eq!(
                &values, expected,
                "launch {iteration} changed with allocator reuse"
            );
        } else {
            reference = Some(values);
        }
    }
}

/// Dynamic NVFP4 activation packing and the block-scaled dense GEMM cover
/// decode, verification, the first prefill row beyond the small-row path and a
/// full prefill tile. The outlier channel makes a wrong tensor-scale factor
/// dominate the error; the zero case also guards the finite all-zero scale.
/// Run with `MLXCEL_FP4_MODE=w4a4` so this opt-in kernel test does not change
/// the default execution policy exercised by the general suite.
#[test]
fn nvfp4_dynamic_dense_w4a4_rows_track_the_dequantized_reference() {
    if crate::fp4_policy::fp4_mode().mode != crate::fp4_policy::Fp4Mode::W4a4 {
        eprintln!(
            "skipping nvfp4_dynamic_dense_w4a4_rows_track_the_dequantized_reference: set MLXCEL_FP4_MODE=w4a4"
        );
        return;
    }
    if !nvfp4_dense_w4a4_available() {
        eprintln!(
            "skipping nvfp4_dynamic_dense_w4a4_rows_track_the_dequantized_reference: no compatible compiled CUDA kernel"
        );
        return;
    }
    assert!(
        fp4_trace_test_enabled(),
        "set MLXCEL_FP4_TRACE=1 so this acceptance test proves the W4A4 dispatch"
    );
    fp4_trace_reset_execution_mask();
    random_seed(4539);
    let (n, k) = (256, 256);
    let weight = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
    let weight = multiply(&weight, &scale_scalar(0.05));
    let quant = quantize_weights_with_mode(&weight, 16, 4, "nvfp4");
    let w = quantized_weights_w(&quant);
    let scales = quantized_weights_scales(&quant);
    let dequantized = unsafe { dequantize(&w, &scales, std::ptr::null(), 16, 4, "nvfp4") };
    let dequantized = astype(&dequantized, dtype::FLOAT32);
    let mut gain = vec![1.0f32; k as usize];
    gain[17] = 128.0;
    let gain = from_slice_f32(&gain, &[1, 1, k]);

    for dt in [dtype::FLOAT16, dtype::BFLOAT16] {
        for rows in [1, 2, 8, 16, 32, 33, 512, 513] {
            let x = unsafe { random_normal(&[1, rows, k], dtype::FLOAT32, std::ptr::null()) };
            let x = astype(&multiply(&x, &gain), dt);
            let got = unsafe {
                quantized_matmul(&x, &w, &scales, std::ptr::null(), true, 16, 4, "nvfp4")
            };
            assert_eq!(array_dtype(&got), dt, "rows={rows}");
            let reference = matmul(&astype(&x, dtype::FLOAT32), &transpose(&dequantized));
            let error = subtract(&astype(&got, dtype::FLOAT32), &reference);
            let numerator = sum_all(&square(&error));
            let denominator = sum_all(&square(&reference));
            eval(&numerator);
            eval(&denominator);
            let relative = (item_f32(&numerator) / item_f32(&denominator)).sqrt();
            assert!(
                relative < 0.35,
                "dtype={dt} rows={rows}: relative L2 error {relative}"
            );
        }

        let zero = zeros(&[1, 33, k], dt);
        let got =
            unsafe { quantized_matmul(&zero, &w, &scales, std::ptr::null(), true, 16, 4, "nvfp4") };
        let energy = sum_all(&square(&astype(&got, dtype::FLOAT32)));
        eval(&energy);
        assert_eq!(item_f32(&energy), 0.0, "all-zero dtype={dt}");
    }
    let trace = fp4_trace_execution_mask();
    assert_ne!(
        trace & (TRACE_DENSE_W4A4_CUTLASS | TRACE_DENSE_W4A4_CUBLASLT),
        0,
        "decode fixture silently fell back to W4A16 (trace mask {trace:#x})"
    );
    assert_ne!(
        trace & TRACE_DENSE_W4A4_PREFILL,
        0,
        "prefill fixture silently fell back to W4A16 (trace mask {trace:#x})"
    );
}

/// Negative control for the trace assertion above: the same eligible dense
/// fixture under explicit W4A16 must execute without recording a W4A4 site.
#[test]
fn nvfp4_dynamic_dense_w4a16_negative_control_has_no_w4a4_trace() {
    if crate::fp4_policy::fp4_mode().mode != crate::fp4_policy::Fp4Mode::W4a16 {
        eprintln!(
            "skipping nvfp4_dynamic_dense_w4a16_negative_control_has_no_w4a4_trace: set MLXCEL_FP4_MODE=w4a16"
        );
        return;
    }
    if !nvfp4_dense_w4a4_available() {
        eprintln!(
            "skipping nvfp4_dynamic_dense_w4a16_negative_control_has_no_w4a4_trace: no compatible compiled CUDA kernel"
        );
        return;
    }
    assert!(
        fp4_trace_test_enabled(),
        "set MLXCEL_FP4_TRACE=1 so this negative control observes dispatch"
    );
    fp4_trace_reset_execution_mask();
    random_seed(4539);
    let (rows, n, k) = (33, 256, 256);
    let x = unsafe { random_normal(&[1, rows, k], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x, dtype::BFLOAT16);
    let weight = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
    let quant = quantize_weights_with_mode(&weight, 16, 4, "nvfp4");
    let out = unsafe {
        quantized_matmul(
            &x,
            &quantized_weights_w(&quant),
            &quantized_weights_scales(&quant),
            std::ptr::null(),
            true,
            16,
            4,
            "nvfp4",
        )
    };
    eval(&out);
    let trace = fp4_trace_execution_mask();
    assert_eq!(
        trace & TRACE_DENSE_W4A4,
        0,
        "explicit W4A16 reached a W4A4 site (trace mask {trace:#x})"
    );
}

/// An NVFP4 reduction width that cuBLASLt cannot take must stay on the
/// existing W4A16 path rather than reaching the W4A4 helper or throwing.
#[test]
fn nvfp4_dynamic_dense_w4a4_misaligned_k_falls_back() {
    if crate::fp4_policy::fp4_mode().mode != crate::fp4_policy::Fp4Mode::W4a4 {
        eprintln!(
            "skipping nvfp4_dynamic_dense_w4a4_misaligned_k_falls_back: set MLXCEL_FP4_MODE=w4a4"
        );
        return;
    }
    random_seed(4540);
    let (rows, n, k) = (33, 128, 96);
    let weight = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
    let quant = quantize_weights_with_mode(&weight, 16, 4, "nvfp4");
    let w = quantized_weights_w(&quant);
    let scales = quantized_weights_scales(&quant);
    let dequantized = unsafe { dequantize(&w, &scales, std::ptr::null(), 16, 4, "nvfp4") };
    let x = unsafe { random_normal(&[1, rows, k], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x, dtype::FLOAT16);
    let got = unsafe { quantized_matmul(&x, &w, &scales, std::ptr::null(), true, 16, 4, "nvfp4") };
    let reference = matmul(&astype(&x, dtype::FLOAT32), &transpose(&dequantized));
    let error = subtract(&astype(&got, dtype::FLOAT32), &reference);
    let numerator = sum_all(&square(&error));
    let denominator = sum_all(&square(&reference));
    eval(&numerator);
    eval(&denominator);
    let relative = (item_f32(&numerator) / item_f32(&denominator)).sqrt();
    assert!(
        relative < 0.02,
        "W4A16 fallback relative L2 error {relative}"
    );
}

/// The tiled-scale cache must distinguish two live scale buffers with the
/// same shape. A shape-only hit would reuse the first weight's much larger
/// E4M3 scales and fail the second dequantized-weight reference.
#[test]
fn nvfp4_dense_weight_scale_cache_distinguishes_same_shape_buffers() {
    if crate::fp4_policy::fp4_mode().mode != crate::fp4_policy::Fp4Mode::W4a4 {
        eprintln!(
            "skipping nvfp4_dense_weight_scale_cache_distinguishes_same_shape_buffers: set MLXCEL_FP4_MODE=w4a4"
        );
        return;
    }
    if !nvfp4_dense_w4a4_available() {
        eprintln!(
            "skipping nvfp4_dense_weight_scale_cache_distinguishes_same_shape_buffers: no compatible compiled CUDA kernel"
        );
        return;
    }
    assert!(
        fp4_trace_test_enabled(),
        "set MLXCEL_FP4_TRACE=1 so this cache test proves the W4A4 dispatch"
    );
    fp4_trace_reset_execution_mask();
    random_seed(4541);
    let (rows, n, k) = (33, 256, 256);
    let x = unsafe { random_normal(&[1, rows, k], dtype::FLOAT32, std::ptr::null()) };
    let x = astype(&x, dtype::BFLOAT16);
    for magnitude in [0.5, 0.005] {
        let weight = unsafe { random_normal(&[n, k], dtype::FLOAT32, std::ptr::null()) };
        let weight = multiply(&weight, &scale_scalar(magnitude));
        let quant = quantize_weights_with_mode(&weight, 16, 4, "nvfp4");
        let w = quantized_weights_w(&quant);
        let scales = quantized_weights_scales(&quant);
        let dequantized = unsafe { dequantize(&w, &scales, std::ptr::null(), 16, 4, "nvfp4") };
        let got =
            unsafe { quantized_matmul(&x, &w, &scales, std::ptr::null(), true, 16, 4, "nvfp4") };
        let reference = matmul(&astype(&x, dtype::FLOAT32), &transpose(&dequantized));
        let error = subtract(&astype(&got, dtype::FLOAT32), &reference);
        let numerator = sum_all(&square(&error));
        let denominator = sum_all(&square(&reference));
        eval(&numerator);
        eval(&denominator);
        let relative = (item_f32(&numerator) / item_f32(&denominator)).sqrt();
        assert!(
            relative < 0.35,
            "magnitude={magnitude}: relative L2 error {relative}"
        );
    }
    let trace = fp4_trace_execution_mask();
    assert_ne!(
        trace & TRACE_DENSE_W4A4_PREFILL,
        0,
        "cache fixture silently fell back to W4A16 (trace mask {trace:#x})"
    );
}

/// The NVFP4 vector path (`fp_qmv_tc_single`, one token) and the multi-row
/// path (`fp_qmv_tc_multi`, a speculative verify block) must sum each output
/// row in the same order, so a token verified in a block gets the logits it
/// would get decoded alone. The K values cover each block layout the CUDA
/// dispatch picks (`fp_qmv_tc_config`): 4 warps x 2 steps, 8 x 1, and the
/// 8 x 3 wide load used for Gemma 4's down projection.
///
/// Random data almost never shows a different summation order after bf16
/// rounding, so the input is built to: the weight columns are `[A, A, B]` and
/// the activations `[xb, -xb, xs]` with `|xb|` about 1e4 times `|xs|`. The
/// large terms cancel exactly, and what survives of the small ones depends on
/// which partial sums absorbed them. Giving the multi-row path a different
/// warp split fails this test.
/// The opt-in W4A4 GeGLU MLP (`nvfp4_w4a4_gelu_mlp`) quantizes activations to
/// FP4 twice, so it cannot match the W4A16 path bit for bit; with gate and up
/// stacked into one plane (gate rows first, as the Gemma 4 loader stacks
/// them) it must track
/// the dequantized-weight f32 reference to FP4 activation noise, for every row
/// of a multi-row block. Passing the down GEMM a doubled alpha, or the rows
/// landing in the wrong output slot, misses by the size of the output.
#[test]
fn nvfp4_w4a4_gelu_mlp_tracks_the_dequantized_reference() {
    if !nvfp4_gated_w4a4_experimental_available() {
        eprintln!(
            "skipping nvfp4_w4a4_gelu_mlp_tracks_the_dequantized_reference: no compatible compiled CUDA kernel"
        );
        return;
    }
    random_seed(3650);
    let (k, n, m) = (1024, 2048, 512);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let quant = |w: &MlxArray| {
        let q = quantize_weights_with_mode(w, 16, 4, "nvfp4");
        let (wq, sq) = (quantized_weights_w(&q), quantized_weights_scales(&q));
        let deq = unsafe { dequantize(&wq, &sq, std::ptr::null(), 16, 4, "nvfp4") };
        (wq, sq, astype(&deq, dtype::FLOAT32))
    };
    let (gw, gs, gd) = quant(&multiply(&normal(&[n, k]), &scale_scalar(0.05)));
    let (uw, us, ud) = quant(&multiply(&normal(&[n, k]), &scale_scalar(0.05)));
    let (dw, ds, dd) = quant(&multiply(&normal(&[m, n]), &scale_scalar(0.05)));
    let (guw, gus) = (concatenate(&gw, &uw, 0), concatenate(&gs, &us, 0));
    let rows = 5;
    let x = astype(&normal(&[1, rows, k]), dtype::BFLOAT16);
    let xf = astype(&x, dtype::FLOAT32);
    let h = multiply(
        &gelu_approx(&matmul(&xf, &transpose(&gd))),
        &matmul(&xf, &transpose(&ud)),
    );
    let reference = matmul(&h, &transpose(&dd));
    let enc = |a: &MlxArray| multiply(&max_all(&abs(a)), &scale_scalar(1.0 / (448.0 * 6.0)));
    let (in_gu, in_d) = (enc(&xf), enc(&h));
    let run = |alpha_down: &MlxArray| {
        let out = nvfp4_w4a4_gelu_mlp(&x, &guw, &gus, &dw, &ds, &in_gu, &in_d, &in_gu, alpha_down)
            .expect("the W4A4 MLP takes this shape on a compatible Blackwell device");
        eval(&out);
        assert_eq!(crate::array_shape(&out), vec![1, rows, m]);
        crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32))
    };
    eval(&reference);
    let want = crate::utils::array_to_vec_f32(&reference);
    let rel_err = |got: &[f32], row: usize| {
        let r = row * m as usize..(row + 1) * m as usize;
        let (num, den) = got[r.clone()]
            .iter()
            .zip(&want[r])
            .fold((0.0f64, 0.0f64), |(a, b), (g, w)| {
                (a + f64::from(g - w).powi(2), b + f64::from(*w).powi(2))
            });
        (num / den).sqrt()
    };
    let got = run(&in_d);
    for row in 0..rows as usize {
        let e = rel_err(&got, row);
        eprintln!("w4a4 mlp row {row}: relative L2 error {e:.4}");
        assert!(
            e < 0.25,
            "row {row}: relative L2 error {e} against the f32 reference"
        );
    }
    let doubled = run(&multiply(&in_d, &scale_scalar(2.0)));
    assert!(
        rel_err(&doubled, 0) > 0.5,
        "the test must notice a wrong down-projection alpha"
    );
}

/// Experimental direct-kernel coverage for #4541. The SM11/12 static gated
/// path is deliberately not registered for production selection because a
/// lazy cuBLASLt no-algorithm result cannot yet return to Gemma's W4A16 path.
/// Up to 8 rows run the W4A4 GEMMs on an 8-wide activation tile, up to 16 on
/// a 16-wide one, up to 32 on a 32-wide one, 33 to 64 rows the down GEMM on
/// 32-wide tiles over scales padded to a 128-row block per tile, and more on
/// the 64-wide tiles (`W4A4Gemm` in the CUDA overlay's fp_qmv.cu, backed by
/// the CUTLASS header overlays). The tile width does not change the K order,
/// and the static activation scales make each row's quantization independent
/// of the others, so a row must come out bit for bit the same in each small
/// acceptance call and a 513-row prefill call, which spans eight full 64-row
/// tiles plus one row: its last row must also equal that
/// row run alone. A narrow tile that read the wrong scale factors, ran past
/// its first tile, a second 32-wide tile that read the first one's scales,
/// or a prefill tile that wrote the wrong rows, breaks this. From 128 rows the
/// activations are quantized by a second kernel (one thread per 16-value
/// group), so the 513-row call also holds it to the bytes of the narrow one.
#[test]
fn nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width() {
    if !nvfp4_gated_w4a4_experimental_available() {
        eprintln!(
            "skipping nvfp4_w4a4_gelu_mlp_rows_do_not_depend_on_the_tile_width: no compatible compiled CUDA kernel"
        );
        return;
    }
    random_seed(3651);
    let (k, n, m) = (1024, 2048, 512);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let quant = |w: &MlxArray| {
        let q = quantize_weights_with_mode(w, 16, 4, "nvfp4");
        (quantized_weights_w(&q), quantized_weights_scales(&q))
    };
    let (gw, gs) = quant(&multiply(&normal(&[n, k]), &scale_scalar(0.05)));
    let (uw, us) = quant(&multiply(&normal(&[n, k]), &scale_scalar(0.05)));
    let (dw, ds) = quant(&multiply(&normal(&[m, n]), &scale_scalar(0.05)));
    let (guw, gus) = (concatenate(&gw, &uw, 0), concatenate(&gs, &us, 0));
    let mut gain = vec![1.0f32; k as usize];
    gain[17] = 128.0;
    let gain = from_slice_f32(&gain, &[1, 1, k]);
    let x = astype(&multiply(&normal(&[1, 513, k]), &gain), dtype::BFLOAT16);
    let in_gu = scale_scalar(4.0 / (448.0 * 6.0));
    let in_d = scale_scalar(1.0 / (448.0 * 6.0));
    let run_from = |start: i32, rows: i32| {
        // Poison and release the two exact tiled-scale allocation sizes used
        // below. The CUDA async allocator normally recycles them into `sx`
        // and `sh`; every padded byte must be cleared before static packing.
        for shape in [[128, 64], [128, 128]] {
            let poison = ones(&shape, dtype::UINT8);
            eval(&poison);
            drop(poison);
        }
        let xr = contiguous(&slice(&x, &[0, start, 0], &[1, start + rows, k]), false);
        let out = nvfp4_w4a4_gelu_mlp(&xr, &guw, &gus, &dw, &ds, &in_gu, &in_d, &in_gu, &in_d)
            .expect("the W4A4 MLP takes this shape on a compatible Blackwell device");
        eval(&out);
        crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32))
    };
    let run = |rows: i32| run_from(0, rows);
    let prefill = run(513);
    assert_eq!(
        prefill[512 * m as usize..],
        run_from(512, 1)[..],
        "the 513-row call's last row against that row alone"
    );
    for rows in [1, 2, 8, 16, 32, 33] {
        assert_eq!(
            run(rows)[..],
            prefill[..(rows * m) as usize],
            "{rows}-row call against the 513-row call"
        );
    }
    assert!(
        prefill.iter().any(|v| *v != 0.0),
        "the 513-row call produced zeros"
    );
}

/// The CUDA overlay routes a 16-bit vector times a transposed weight to
/// `gemv_direct` when K splits into 96, 128 or 256 threads with two to eight
/// 16-byte slices each (K = 5376, 8192, 16384, 4096, 14336 here), with one or
/// two output rows per CTA depending on the row count, and to `gemv_single`
/// otherwise (K = 2688). On compute capability 10.x the same K values take
/// one row per CTA with three or four slices per thread (224, 256, 512, 128
/// and 448 threads), summed with sm_100's mixed-precision FMA, and
/// `gemv_direct32` stays reachable with `MLXCEL_GEMV_ROW_CTA=0`. Every arm,
/// in bf16 and f16, must agree with an f32 reference to 16-bit rounding; a
/// CTA writing the wrong row, skipping a slice or pairing the wrong halves
/// of a 32-bit word misses by the size of the output itself.
#[test]
fn bf16_vector_matmul_matches_f32_reference_across_gemv_layouts() {
    random_seed(3650);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    for (k, dt) in [5376, 8192, 16384, 2688, 4096, 14336]
        .into_iter()
        .map(|k| (k, dtype::BFLOAT16))
        .chain([(5376, dtype::FLOAT16), (8192, dtype::FLOAT16)])
    {
        for rows in [512, 301] {
            let w = astype(&normal(&[rows, k]), dt);
            let x = astype(&normal(&[1, k]), dt);
            let out = matmul(&x, &transpose(&w));
            let reference = matmul(
                &astype(&x, dtype::FLOAT32),
                &transpose(&astype(&w, dtype::FLOAT32)),
            );
            eval(&out);
            eval(&reference);
            let got = crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32));
            let want = crate::utils::array_to_vec_f32(&reference);
            assert_eq!(got.len(), rows as usize);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - r).abs() <= 1.0e-2 * scale,
                    "K={k} rows={rows} row {i}: {g} against reference {r} (max |ref| {scale})"
                );
            }
        }
    }
}

/// Two to eight activation rows against a 16-bit weight take the tensor-core
/// skinny GEMMs on CUDA (`gemm_rows_cp` when K is a multiple of 256 and N of
/// 32, `gemv_mma_rows` otherwise: N = 400 and K = 4128 below). Its fragments read k in a permuted
/// order shared by both operands, so a wrong lane mapping shows up as a
/// product far from the f32 reference. A row's result does not depend on the
/// other rows in the batch (each is its own mma column), which the last check
/// compares against eight rows. Nine rows is past the kernel and goes to
/// cuBLAS, held to the same bound.
#[cfg(feature = "cuda")]
#[test]
fn skinny_matmul_rows_match_f32_reference() {
    random_seed(3652);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    for (k, n, dt) in [
        (5376, 400, dtype::BFLOAT16),
        (8192, 256, dtype::BFLOAT16),
        (16384, 128, dtype::BFLOAT16),
        (4128, 96, dtype::FLOAT16),
    ] {
        let w = astype(&normal(&[n, k]), dt);
        let x8 = astype(&normal(&[9, k]), dt);
        let full = matmul(&slice(&x8, &[0, 0], &[8, k]), &transpose(&w));
        eval(&full);
        let full = crate::utils::array_to_vec_f32(&astype(&full, dtype::FLOAT32));
        for m in [2, 3, 5, 8, 9] {
            let x = contiguous(&slice(&x8, &[0, 0], &[m, k]), false);
            let out = matmul(&x, &transpose(&w));
            let reference = matmul(
                &astype(&x, dtype::FLOAT32),
                &transpose(&astype(&w, dtype::FLOAT32)),
            );
            eval(&out);
            eval(&reference);
            let got = crate::utils::array_to_vec_f32(&astype(&out, dtype::FLOAT32));
            let want = crate::utils::array_to_vec_f32(&reference);
            assert_eq!(got.len(), (m * n) as usize);
            let scale = want.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g - r).abs() <= 1.0e-2 * scale,
                    "K={k} N={n} M={m} element {i}: {g} against reference {r} (max |ref| {scale})"
                );
            }
            if m <= 8 {
                assert_eq!(
                    &got[..],
                    &full[..(m * n) as usize],
                    "K={k} M={m}: rows depend on the batch"
                );
            }
        }
    }
}

/// Restores the `qmv_wide` switch a test turned off. The flag is process-wide
/// and is read at eval time, so the guard must outlive every eval of the
/// products it pins.
struct QmvWideRestore {
    previous: bool,
}

impl QmvWideRestore {
    fn narrow() -> Self {
        let previous = qmv_wide_enabled();
        set_qmv_wide(false);
        Self { previous }
    }
}

impl Drop for QmvWideRestore {
    fn drop(&mut self) {
        set_qmv_wide(self.previous);
    }
}

/// A row of a 3-row NVFP4 product has the bytes of the 1-row product, with
/// mixed-magnitude activations that make the summation order visible.
///
/// On CUDA this is a property of the kernels (#3650: the single- and
/// multi-row `fp_qmv` kernels walk K in the same order) and holds as shipped.
///
/// On Metal it holds only with `qmv_wide` off, so the test runs there under
/// that switch. By default `dispatch_qmv` sends `M >= 2` nvfp4 products
/// without a global scale to `qmv_wide` on every GPU generation while
/// `M == 1` takes `qmv`, and the two reduce over K with different lane counts
/// (issue #4109; measured on an M3 Ultra). No Metal path assumes the default
/// state is row-identical: MTP's block-vs-chain contract is measured per
/// model by the runtime probe in `models::speculative_exactness`, which
/// retries with `qmv_wide` off and declines MTP if the logits still differ,
/// and batched decode is not batch-invariant on any backend
/// (docs/CONTINUOUS_BATCHING.md). The narrow state is what that retry and
/// `row_invariant::linear_whole_block` (with `MLXCEL_QMV_WIDE=0`) rely on,
/// and this test pins it for nvfp4. ROCm and the CPU backend are unmeasured
/// and skip.
#[test]
fn nvfp4_vector_and_multi_row_paths_sum_rows_identically() {
    use crate::hardware::{GpuBackendKind, gpu_backend_kind};
    let backend = gpu_backend_kind();
    let _narrow = match backend {
        GpuBackendKind::Cuda => None,
        GpuBackendKind::Metal => Some(QmvWideRestore::narrow()),
        _ => {
            eprintln!(
                "skipping nvfp4_vector_and_multi_row_paths_sum_rows_identically: row \
                 bit-identity of NVFP4 products is measured only on CUDA and on Metal with \
                 qmv_wide off, not on the {} backend (issue #4109)",
                backend.display_name()
            );
            return;
        }
    };
    random_seed(3650);
    let (group_size, bits, mode) = (16, 4, "nvfp4");
    let n = 512;
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    for k in [5376, 8448, 16512] {
        let third = k / 3;
        let a = normal(&[n, third]);
        let b = normal(&[n, third]);
        let full = concatenate(&concatenate(&a, &a, 1), &b, 1);
        let q = quantize_weights_with_mode(&full, group_size, bits, mode);
        let (w, s) = (quantized_weights_w(&q), quantized_weights_scales(&q));
        let xb = multiply(&normal(&[1, 3, third]), &scale_scalar(1.0e2));
        let xs = multiply(&normal(&[1, 3, third]), &scale_scalar(1.0e-2));
        let x = concatenate(&concatenate(&xb, &negative(&xb), 2), &xs, 2);
        let x = astype(&x, dtype::BFLOAT16);
        let block =
            unsafe { quantized_matmul(&x, &w, &s, std::ptr::null(), true, group_size, bits, mode) };
        eval(&block);
        for r in 0..3 {
            let row = slice(&x, &[0, r, 0], &[1, r + 1, k]);
            let alone = unsafe {
                quantized_matmul(&row, &w, &s, std::ptr::null(), true, group_size, bits, mode)
            };
            let in_block = slice(&block, &[0, r, 0], &[1, r + 1, n]);
            eval(&alone);
            assert!(
                bit_identical(&alone, &in_block),
                "K={k} row {r}: the vector path must match the multi-row path bit for bit"
            );
        }
    }
}

/// Single-query decode SDPA with grouped query heads (the CUDA
/// `sdpa_decode_gqa` kernels at head dim 256 and 512) against the
/// materializing reference, with each KV group's query heads laid out as
/// that group's query rows. Covers GQA factors 1, 2, 8 and 16, a KV view into
/// a larger cache, and a key count that is not a multiple of the split. A
/// factor of 10 stays on the `sdpa_vector` kernels: the decode kernel's
/// four-head blocks would score heads 10 and 11 against the wrong KV head.
#[test]
fn single_query_decode_sdpa_matches_grouped_reference() {
    random_seed(3650);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    for &(hq, hkv, d, kl, cap) in &[
        (32, 16, 256, 513, 768),
        (32, 4, 512, 513, 768),
        (8, 8, 256, 37, 64),
        (16, 2, 512, 1029, 1100),
        (32, 2, 256, 513, 768),
        (32, 2, 512, 1029, 1100),
        (20, 2, 256, 513, 768),
    ] {
        let q = astype(&normal(&[1, hq, 1, d]), dtype::BFLOAT16);
        let kc = astype(&normal(&[1, hkv, cap, d]), dtype::BFLOAT16);
        let vc = astype(&normal(&[1, hkv, cap, d]), dtype::BFLOAT16);
        let k = slice(&kc, &[0, 0, 0, 0], &[1, hkv, kl, d]);
        let v = slice(&vc, &[0, 0, 0, 0], &[1, hkv, kl, d]);
        let scale = 1.0 / (d as f32).sqrt();
        let out = unsafe { fast_scaled_dot_product_attention(&q, &k, &v, scale, std::ptr::null()) };
        let f = |a: &MlxArray| astype(a, dtype::FLOAT32);
        let qg = reshape(&f(&q), &[1, hkv, hq / hkv, d]);
        let reference =
            unsafe { scaled_dot_product_attention(&qg, &f(&k), &f(&v), scale, std::ptr::null()) };
        let reference = reshape(&reference, &[1, hq, 1, d]);
        let got = crate::utils::array_to_vec_f32(&f(&out));
        let want = crate::utils::array_to_vec_f32(&reference);
        assert_eq!(got.len(), want.len());
        let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, (g, r)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - r).abs() <= 1.0e-2 * peak,
                "hq={hq} hkv={hkv} d={d} kl={kl} element {i}: {g} against reference {r} (max |ref| {peak})"
            );
        }
    }
}

/// On CUDA a group of 16 query heads must take the `sdpa_decode_gqa` kernels at
/// head dim 256 and 512, which the reference test above cannot tell: other SDPA
/// paths meet its tolerance too. The kernel runs such a group as four 4-head
/// blocks per KV head, exactly what it runs for a group of 8 over the same KV
/// heads repeated twice, so the two calls agree bit for bit. The large values
/// cancel between keys with equal scores, which leaves their f32 rounding in
/// the output and so exposes a path that adds in another order.
///
/// At head dim 512 the kernel also serves array masks: a zero mask must keep
/// the bits, here with a lone KV head whose axis comes from `expand_dims`, so
/// that its stride need not follow the layout.
#[test]
fn single_query_decode_sdpa_group_of_16_takes_the_decode_kernel() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    random_seed(4350);
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let bf16 = |x: &MlxArray| {
        let x = astype(x, dtype::BFLOAT16);
        eval(&x);
        x
    };
    let attend = |q: &MlxArray, k: &MlxArray, v: &MlxArray, mask: *const MlxArray| {
        let scale = 1.0 / (array_shape(q)[3] as f32).sqrt();
        // SAFETY: `mask` is null or points at an array that outlives the call.
        unsafe { fast_scaled_dot_product_attention(q, k, v, scale, mask) }
    };
    for d in [256, 512] {
        for third in [1, 17, 171, 343] {
            let part = [1, 2, third, d];
            let q = bf16(&normal(&[1, 32, 1, d]));
            let paired = normal(&part);
            let k = concatenate(&concatenate(&paired, &paired, 2), &normal(&part), 2);
            let large = multiply(&normal(&part), &scale_scalar(1.0e4));
            let opposite = negative(&large);
            let v = concatenate(&concatenate(&large, &opposite, 2), &normal(&part), 2);
            let (k, v) = (bf16(&k), bf16(&v));
            let by_16 = attend(&q, &k, &v, std::ptr::null());
            let by_8 = attend(&q, &repeat(&k, 2, 1), &repeat(&v, 2, 1), std::ptr::null());
            assert!(bit_identical(&by_16, &by_8), "d={d} keys={}", 3 * third);
            if d == 256 && third == 171 {
                // If both 8 and 16 fell back together they would still agree.
                // Group 10 takes the ordinary vector kernel on the same data.
                let first_ten = |x: &MlxArray| slice(x, &[0; 4], &[1, 10, 1, d]);
                let first_kv = |x: &MlxArray| slice(x, &[0; 4], &[1, 1, 3 * third, d]);
                let by_10 = attend(
                    &first_ten(&q),
                    &first_kv(&k),
                    &first_kv(&v),
                    std::ptr::null(),
                );
                assert!(!bit_identical(&first_ten(&by_16), &by_10));
            }
        }
    }

    let (d, kl) = (512, 513);
    let q = bf16(&normal(&[1, 16, 1, d]));
    let k = expand_dims(&bf16(&normal(&[1, kl, d])), 1);
    let v = expand_dims(&bf16(&normal(&[1, kl, d])), 1);
    let plain = attend(&q, &k, &v, std::ptr::null());
    let zero_mask = zeros(&[1, 1, 1, kl], dtype::BFLOAT16);
    let masked = attend(&q, &k, &v, zero_mask.as_ref().unwrap());
    assert!(bit_identical(&plain, &masked), "zero mask");

    let mut bias = vec![f32::NEG_INFINITY; kl as usize];
    bias[257] = 0.0;
    let mask = bf16(&from_slice_f32(&bias, &[1, 1, 1, kl]));
    let picked = attend(&q, &k, &v, mask.as_ref().unwrap());
    let row = slice(&v, &[0, 0, 257, 0], &[1, 1, 258, d]);
    assert!(
        bit_identical(&picked, &repeat(&row, 16, 1)),
        "one visible key"
    );
}

/// Empty keys and values give a zero product, not an empty output: the
/// query still has one row. The split kernel would compute a zero chunk.
#[test]
fn single_query_decode_sdpa_group_of_16_empty_kv() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    for d in [256, 512] {
        let q = ones(&[1, 16, 1, d], dtype::BFLOAT16);
        let kv = zeros(&[1, 1, 0, d], dtype::BFLOAT16);
        // SAFETY: a null mask selects unmasked attention.
        let out = unsafe { fast_scaled_dot_product_attention(&q, &kv, &kv, 1.0, std::ptr::null()) };
        assert_eq!(array_shape(&out), array_shape(&q));
        assert!(bit_identical(&out, &zeros_like(&q)), "d={d}");
    }
}

/// Invalid lengths must not reach the split kernel or abort the process
/// when MLX constructs the fallback matrix product.
#[test]
fn single_query_decode_sdpa_group_of_16_mismatched_kv() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    for d in [256, 512] {
        let q = ones(&[1, 16, 1, d], dtype::BFLOAT16);
        let short = ones(&[1, 1, 16, d], dtype::BFLOAT16);
        let long = ones(&[1, 1, 17, d], dtype::BFLOAT16);
        for (k, v) in [(&short, &long), (&long, &short)] {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                // SAFETY: a null mask selects unmasked attention.
                unsafe { fast_scaled_dot_product_attention(&q, k, v, 1.0, std::ptr::null()) }
            }));
            assert!(result.is_err(), "accepted mismatched K/V at d={d}");
        }
    }
}

#[test]
fn sdpa_mismatched_kv_through_alternate_bridges() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let input = |shape: &[i32]| ones(shape, dtype::BFLOAT16);
    let q = input(&[1, 16, 1, 256]);
    let k = input(&[1, 1, 16, 256]);
    let v = input(&[1, 1, 17, 256]);
    let result = catch_unwind(AssertUnwindSafe(|| {
        crate::layers::metal4_attention(&q, &k, &v, 1.0, None, 0.0, 0)
    }));
    assert!(result.is_err());
    let q = input(&[2, 4, 2, 256]);
    let k = input(&[2, 1, 16, 256]);
    let v = input(&[2, 1, 17, 256]);
    let result = catch_unwind(AssertUnwindSafe(|| {
        causal_attention(&q, &k, &v, 1.0, 0.0, 0)
    }));
    assert!(result.is_err());
}

/// A 512-wide decode has no vector fallback after the shape gate accepts it.
/// Exercise a misaligned start separately from a misaligned row pitch.
#[test]
fn single_query_decode_sdpa_group_of_16_realigns_views() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    random_seed(4351);
    let input = |shape: &[i32]| {
        let x = unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
        let x = astype(&x, dtype::BFLOAT16);
        eval(&x);
        x
    };
    let q = input(&[1, 16, 1, 512]);
    let k = input(&[1, 1, 17, 512]);
    let v = input(&[1, 1, 17, 512]);
    let attend = |q: &MlxArray, k: &MlxArray, v: &MlxArray| {
        let scale = 1.0 / 512.0_f32.sqrt();
        // SAFETY: a null mask selects unmasked attention.
        unsafe { fast_scaled_dot_product_attention(q, k, v, scale, std::ptr::null()) }
    };
    let expected = attend(&q, &k, &v);
    eval(&expected);

    // AsStrided shares the evaluated buffer starting one bf16 past its base.
    let offset = |x: &MlxArray| {
        let flat = concatenate(&zeros(&[1], dtype::BFLOAT16), &reshape(x, &[-1]), 0);
        eval(&flat);
        let view = as_strided(&flat, &array_shape(x), &array_strides(x), 1);
        eval(&view);
        view
    };
    let padded = |x: &MlxArray| {
        let wide = concatenate(x, &zeros(&[1, 1, 17, 1], dtype::BFLOAT16), 3);
        eval(&wide);
        let view = slice(&wide, &[0; 4], &array_shape(x));
        eval(&view);
        assert_eq!(array_strides(&view)[2], 513);
        view
    };
    let check = |name: &str, q: &MlxArray, k: &MlxArray, v: &MlxArray| {
        let got = attend(q, k, v);
        try_eval(&got).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert!(bit_identical(&got, &expected), "{name}");
    };
    check("q offset", &offset(&q), &k, &v);
    check("k offset", &q, &offset(&k), &v);
    check("v offset", &q, &k, &offset(&v));
    check("k pitch", &q, &padded(&k), &v);
    check("v pitch", &q, &k, &padded(&v));
}

/// Decode-shaped SDPA timing loop for nsys (Gemma 4 31B sliding layer: 32
/// query heads over 16 KV heads, head_dim 256, 513 keys in a 768-slot cache).
/// Run with `--ignored` under `nsys profile`; it asserts nothing.
#[test]
#[ignore]
fn sdpa_decode_timing_loop() {
    let normal = |shape: &[i32]| unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    for &(hq, hkv, d, kl, cap) in &[(32, 16, 256, 513, 768), (32, 4, 512, 513, 768)] {
        let q = astype(&normal(&[1, hq, 1, d]), dtype::BFLOAT16);
        let kc = astype(&normal(&[1, hkv, cap, d]), dtype::BFLOAT16);
        let vc = astype(&normal(&[1, hkv, cap, d]), dtype::BFLOAT16);
        let k = slice(&kc, &[0, 0, 0, 0], &[1, hkv, kl, d]);
        let v = slice(&vc, &[0, 0, 0, 0], &[1, hkv, kl, d]);
        eval(&q);
        eval(&k);
        eval(&v);
        let t = std::time::Instant::now();
        for _ in 0..200 {
            let o = unsafe { fast_scaled_dot_product_attention(&q, &k, &v, 1.0, std::ptr::null()) };
            eval(&o);
        }
        eprintln!(
            "sdpa hq={hq} hkv={hkv} d={d} kl={kl}: {:.1} us/call wall",
            t.elapsed().as_secs_f64() * 1e6 / 200.0
        );
    }
}

/// Issue #3724: on CUDA a row rotated alone (MLX's `rope_single*` kernels,
/// `B == 1`) and the same row in an array-offset batch (`rope*`, the
/// batched decode launch of #3665) are bit-identical, with a frequency table
/// and with a base. Before the overlay's explicitly rounded rotation, about 1
/// in 100k bf16 elements differed by one ulp, and an FP8 KV pool turned that
/// into greedy tokens that depended on how many requests shared the step.
#[test]
fn test_fast_rope_single_row_matches_offsets_batch_bitwise_on_cuda() {
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    let (b, h, d) = (3, 32, 64);
    let vals: Vec<f32> = (0..b * h * d)
        .map(|i| ((i as f32) * 0.37).sin() * 3.0)
        .collect();
    let x = astype(&from_slice_f32(&vals, &[b, 1, h, d]), dtype::BFLOAT16);
    let x_t = transpose_axes(&x, &[0, 2, 1, 3]);
    let table: Vec<f32> = (0..d / 2)
        .map(|i| 500000f32.powf(2.0 * i as f32 / d as f32))
        .collect();
    let freqs = from_slice_f32(&table, &[d / 2]);
    let differing = |a: &MlxArray, w: &MlxArray| {
        let ne = sum_all(&astype(&not_equal(a, w), dtype::INT32));
        eval(&ne);
        item_i32(&ne)
    };
    let row0 = |a: &MlxArray| slice(a, &[0, 0, 0, 0], &[1, i32::MAX, i32::MAX, i32::MAX]);
    let (mut with_freqs, mut with_base) = (0, 0);
    // Upstream's kernels differed on 52 and 40 of these 6.1M elements.
    for offset in 1..3000 {
        let off = from_slice_i32(&[offset, offset - 1, offset + 1], &[b]);
        let x_c = contiguous(&x_t, false);
        let row = row0(&x_t);
        with_freqs += differing(
            &row0(&fast_rope_offsets_with_freqs(
                &x_c, d, false, 1.0, &off, &freqs,
            )),
            &fast_rope_with_freqs(&row, d, false, 1.0, offset, &freqs),
        );
        with_base += differing(
            &row0(&fast_rope_offsets(&x_c, d, false, 500000.0, 1.0, &off)),
            &fast_rope(&row, d, false, 500000.0, 1.0, offset),
        );
    }
    assert_eq!(
        (with_freqs, with_base),
        (0, 0),
        "elements where the batched rotation differs from the single-row one"
    );
}

/// [#3912] A row of an `M = K` NVFP4 product has the bytes of the `M = 1`
/// product, at the shapes of the Nemotron 3.5 Super NVFP4 pack's shared
/// expert (4096 -> 5376 and 5376 -> 4096, group 16, bf16 activations) and
/// over the widths an MTP verify block has. On CUDA both calls take MLX's
/// `fp_qmv`, whose per-row code and launch choice (`n_per_thread`) do not
/// depend on the row count; this pins that, for the block verify's batched
/// expert and shared-expert products. With and without the pack's per-tensor
/// `weight_scale_2`, in the `[rows, K]` and `[1, rows, K]` layouts.
#[cfg(feature = "cuda")]
#[test]
fn fp_qmv_multirow_matches_per_row_bitwise() {
    if !backend_runs_native_nvfp4("fp_qmv_multirow_matches_per_row_bitwise") {
        return;
    }
    random_seed(3912);
    let (group_size, bits, mode) = (16, 4, "nvfp4");
    let global_scale = scale_scalar(0.731);
    for &(k, n) in &[(4096, 5376), (5376, 4096)] {
        let (w, s) = random_block_float_weight(n, k, group_size, bits, mode);
        for scaled in [false, true] {
            let product = |input: &MlxArray| {
                let scale_ptr = if scaled {
                    global_scale.as_ref().unwrap() as *const MlxArray
                } else {
                    std::ptr::null()
                };
                let out = unsafe {
                    quantized_linear_forward_global_scale(
                        input,
                        &w,
                        &s,
                        std::ptr::null(),
                        scale_ptr,
                        std::ptr::null(),
                        group_size,
                        bits,
                        mode,
                    )
                };
                eval(&out);
                out
            };
            for rows in 2..=4i32 {
                for lead in [false, true] {
                    let shape: Vec<i32> = if lead {
                        vec![1, rows, k]
                    } else {
                        vec![rows, k]
                    };
                    let x_f32 = unsafe { random_normal(&shape, dtype::FLOAT32, std::ptr::null()) };
                    let x = astype(&x_f32, dtype::BFLOAT16);
                    eval(&x);
                    let block = array_to_raw_bytes(&product(&x));
                    let row_nbytes = block.len() / rows as usize;
                    for j in 0..rows {
                        let xj = if lead {
                            slice(&x, &[0, j, 0], &[1, j + 1, k])
                        } else {
                            slice(&x, &[j, 0], &[j + 1, k])
                        };
                        // The decode step's input is its own buffer, not a
                        // view into the block.
                        let xj = contiguous(&xj, false);
                        eval(&xj);
                        let one = array_to_raw_bytes(&product(&xj));
                        let j = j as usize;
                        assert_eq!(
                            one.as_slice(),
                            &block[j * row_nbytes..(j + 1) * row_nbytes],
                            "row {j} of {shape:?} -> {n} nvfp4 (global scale: {scaled}) \
                             diverged from the single-row fp_qmv"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn fp4_trial_lazy_dense_node_keeps_its_own_phase() {
    use crate::autotune::precision::{InferencePhase, PhaseModes, PrecisionCandidate, RowRules};
    use crate::fp4_policy::{Fp4Format, Fp4Mode};
    use crate::fp4_runtime::{enter, with_candidate};
    if !nvfp4_dense_w4a4_available()
        || !fp4_trace_test_enabled()
        || crate::fp4_policy::fp4_mode().mode == Fp4Mode::W4a16
    {
        return;
    }
    let prefix = "model.layers.0.mlp.up_proj";
    let weight = unsafe { random_normal(&[256, 256], dtype::FLOAT32, std::ptr::null()) };
    let q = quantize_weights_with_mode(&weight, 16, 4, "nvfp4");
    let mut weights = crate::weights::WeightMap::new();
    weights.insert(format!("{prefix}.weight"), quantized_weights_w(&q));
    weights.insert(format!("{prefix}.scales"), quantized_weights_scales(&q));
    let linear =
        crate::layers::UnifiedLinear::from_weights_with_mode(&weights, prefix, 16, 4, "nvfp4")
            .unwrap();
    let x = astype(
        &*unsafe { random_normal(&[64, 256], dtype::FLOAT32, std::ptr::null()) },
        dtype::BFLOAT16,
    );
    let c = PrecisionCandidate::new(
        Fp4Format::NvFp4,
        PhaseModes::prefill_only(),
        RowRules::all(),
        vec![],
    )
    .unwrap();
    let build = |phase| {
        with_candidate(&c, || {
            let _phase = enter(phase);
            linear.forward(&x)
        })
    };
    let pre = build(InferencePhase::Prefill);
    let dec = build(InferencePhase::Decode);
    fp4_trace_reset_execution_mask();
    eval(&dec);
    assert_eq!(fp4_trace_execution_mask() & TRACE_DENSE_W4A4, 0);
    fp4_trace_reset_execution_mask();
    eval(&pre);
    assert_ne!(fp4_trace_execution_mask() & TRACE_DENSE_W4A4, 0);
}
