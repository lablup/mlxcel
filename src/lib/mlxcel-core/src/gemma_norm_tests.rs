// Copyright 2026 Lablup Inc.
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

//! Fused Gemma sandwich norms (`gemma_norm.cpp`) against the unfused ops they
//! replace. Both ports follow their own backend's rounding and reduction.
//! Require identical bits in every output, including signed zero. Set
//! MLXCEL_GEMMA_FUSED_NORMS=1 to include the opt-in wave32 HIP port.

use super::*;
use crate::layers::{
    GemmaRMSNorm, RMSNorm, gemma_norm_add_norm, gemma_norm_add_scale, gemma_norm_add_scale_norm,
    gemma_rms_norm_add, gemma_rms_norm_add_norm,
};

fn gpu_or_skip() -> Option<crate::streams::DefaultDeviceLock> {
    let lock = crate::streams::lock_default_device();
    if !crate::gemma_norm_fused_available() {
        eprintln!("skipping: no enabled Gemma norm port for this device");
        return None;
    }
    Some(lock)
}

fn values(arr: &MlxArray) -> Vec<f32> {
    let a = astype(arr, dtype::FLOAT32);
    eval(&a);
    array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Fraction of identical elements and the largest difference relative to the
/// reference RMS.
fn compare(got: &MlxArray, want: &MlxArray) -> (f64, f64) {
    let (g, w) = (values(got), values(want));
    assert_eq!(g.len(), w.len());
    let same = g
        .iter()
        .zip(&w)
        .filter(|(a, b)| a.to_bits() == b.to_bits())
        .count();
    let rms = (w.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / w.len() as f64)
        .sqrt()
        .max(1e-20);
    let max = g
        .iter()
        .zip(&w)
        .map(|(a, b)| ((*a as f64) - (*b as f64)).abs())
        .fold(0.0, f64::max);
    (same as f64 / g.len() as f64, max / rms)
}

/// The kernels use MLX's launch shape and reduction for the sums of squares,
/// so every element must match the separate ops bit for bit.
fn assert_matches(label: &str, got: &MlxArray, want: &MlxArray) {
    let (same, max) = compare(got, want);
    assert!(
        same == 1.0 && max == 0.0,
        "{label}: {:.4}% identical, max deviation {max:.3e} of the reference RMS",
        same * 100.0
    );
}

fn random(seed: u64, shape: &[i32], dt: i32, center: f32, spread: f32) -> UniquePtr<MlxArray> {
    random_seed(seed);
    let n = unsafe { random_normal(shape, dtype::FLOAT32, std::ptr::null()) };
    let v = add(
        &full_f32(&[1], center, dtype::FLOAT32),
        &multiply(&n, &full_f32(&[1], spread, dtype::FLOAT32)),
    );
    let v = astype(&v, dt);
    eval(&v);
    v
}

fn norm(seed: u64, dim: i32, dt: i32, eps: f32) -> RMSNorm {
    RMSNorm::new(random(seed, &[dim], dt, 1.0, 0.1), eps)
}

#[test]
fn gemma_norm_add_norm_matches_the_unfused_ops() {
    let Some(_lock) = gpu_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        for &(rows, dim) in &[
            (1, 5376),
            (3, 5376),
            (1, 2560),
            (2, 1024),
            (1, 8192),
            (64, 5376),
            (525, 5376),
            (2100, 5376),
            (300, 2560),
            (200, 1024),
            (100, 8192),
        ] {
            let h = random(11, &[1, rows, dim], dt, 0.0, 3.0);
            let x = random(12, &[1, rows, dim], dt, 0.0, 1.0);
            let n1 = norm(13, dim, dt, 1e-6);
            let n2 = norm(14, dim, dt, 1e-6);
            let (after, normed) =
                gemma_norm_add_norm(&h, &x, &n1, &n2).expect("eligible inputs run fused");
            let want_after = add(&x, &n1.forward(&h));
            let want_normed = n2.forward(&want_after);
            let label = format!("dtype {dt} rows {rows} dim {dim}");
            assert_matches(&format!("{label} new_residual"), &after, &want_after);
            assert_matches(&format!("{label} normed"), &normed, &want_normed);
        }
    }
}

#[test]
fn gemma_norm_add_scale_matches_the_unfused_ops() {
    let Some(_lock) = gpu_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        for &(rows, dim) in &[
            (1, 5376),
            (20, 5376),
            (512, 5376),
            (2100, 5376),
            (1, 2560),
            (300, 2560),
            (1, 8192),
            (100, 8192),
        ] {
            let h = random(21, &[1, rows, dim], dt, 0.0, 3.0);
            let x = random(22, &[1, rows, dim], dt, 0.0, 1.0);
            let n = norm(23, dim, dt, 1e-6);
            let scale = random(24, &[1], dt, 0.7, 0.0);
            let got = gemma_norm_add_scale(&h, &x, &n, &scale).expect("eligible inputs run fused");
            let want = multiply(&add(&x, &n.forward(&h)), &scale);
            assert_matches(&format!("dtype {dt} rows {rows} dim {dim}"), &got, &want);
        }
    }
}

#[test]
fn gemma_norm_add_scale_norm_matches_the_unfused_ops() {
    let Some(_lock) = gpu_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        for &(rows, dim) in &[
            (1, 5376),
            (20, 5376),
            (512, 5376),
            (2100, 5376),
            (1, 2560),
            (300, 2560),
            (1, 8192),
            (100, 8192),
        ] {
            let h = random(31, &[1, rows, dim], dt, 0.0, 3.0);
            let x = random(32, &[1, rows, dim], dt, 0.0, 1.0);
            let n = norm(33, dim, dt, 1e-6);
            let next = norm(35, dim, dt, 1e-6);
            let scale = random(34, &[1], dt, 0.7, 0.0);
            let (out, normed) = gemma_norm_add_scale_norm(&h, &x, &n, &scale, &next)
                .expect("eligible inputs run fused");
            let want = multiply(&add(&x, &n.forward(&h)), &scale);
            let label = format!("dtype {dt} rows {rows} dim {dim}");
            assert_matches(&format!("{label} out"), &out, &want);
            // The norm is taken of the kernel's own output, as the next layer
            // would take it.
            assert_matches(&format!("{label} normed"), &normed, &next.forward(&out));
        }
    }
}

#[test]
fn gemma_norm_fusion_declines_mixed_dtypes() {
    let Some(_lock) = gpu_or_skip() else { return };
    let h = random(31, &[1, 1, 1024], dtype::BFLOAT16, 0.0, 1.0);
    let x = random(32, &[1, 1, 1024], dtype::BFLOAT16, 0.0, 1.0);
    let n_f32 = norm(33, 1024, dtype::FLOAT32, 1e-6);
    let n_bf16 = norm(34, 1024, dtype::BFLOAT16, 1e-6);
    assert!(gemma_norm_add_norm(&h, &x, &n_f32, &n_bf16).is_none());
    let scale_f32 = random(35, &[1], dtype::FLOAT32, 1.0, 0.0);
    assert!(gemma_norm_add_scale(&h, &x, &n_bf16, &scale_f32).is_none());
}

#[test]
fn gemma_norm_fusion_declines_rows_wider_than_8192() {
    let Some(_lock) = gpu_or_skip() else { return };
    let h = random(41, &[1, 1, 16384], dtype::BFLOAT16, 0.0, 1.0);
    let x = random(42, &[1, 1, 16384], dtype::BFLOAT16, 0.0, 1.0);
    let n = norm(43, 16384, dtype::BFLOAT16, 1e-6);
    assert!(gemma_norm_add_norm(&h, &x, &n, &n).is_none());
}

/// A row-contiguous view one element into its buffer is 2 bytes off a
/// 16-byte boundary, which sends the kernels down their element-wise path
/// (`vec_ok` in `gemma_norm.cpp`). That path must give the same bytes as the
/// unfused ops too, at a decode size (a thread per vector) and a prefill
/// size (the lane layout).
#[test]
fn gemma_norms_on_unaligned_views_match_the_unfused_ops() {
    let Some(_lock) = gpu_or_skip() else { return };
    let dt = dtype::BFLOAT16;
    let dim = 5376;
    for &rows in &[3, 300] {
        let view = |seed: u64, center: f32, spread: f32| {
            let flat = random(seed, &[rows * dim + 1], dt, center, spread);
            let v = reshape(&slice(&flat, &[1], &[rows * dim + 1]), &[1, rows, dim]);
            eval(&v);
            v
        };
        let h = view(51, 0.0, 3.0);
        let x = view(52, 0.0, 1.0);
        let n1 = norm(53, dim, dt, 1e-6);
        let n2 = norm(54, dim, dt, 1e-6);
        let label = format!("unaligned rows {rows}");
        let (after, normed) =
            gemma_norm_add_norm(&h, &x, &n1, &n2).expect("eligible inputs run fused");
        let want_after = add(&x, &n1.forward(&h));
        assert_matches(
            &format!("{label} add_norm new_residual"),
            &after,
            &want_after,
        );
        assert_matches(
            &format!("{label} add_norm normed"),
            &normed,
            &n2.forward(&want_after),
        );
        let scale = random(55, &[1], dt, 0.7, 0.0);
        let out = gemma_norm_add_scale(&h, &x, &n1, &scale).expect("eligible inputs run fused");
        let want = multiply(&add(&x, &n1.forward(&h)), &scale);
        assert_matches(&format!("{label} add_scale"), &out, &want);
        let (out, normed) =
            gemma_norm_add_scale_norm(&h, &x, &n1, &scale, &n2).expect("eligible inputs run fused");
        assert_matches(&format!("{label} add_scale_norm out"), &out, &want);
        assert_matches(
            &format!("{label} add_scale_norm normed"),
            &normed,
            &n2.forward(&out),
        );
    }
}

/// The Gemma 2 / Gemma 3 decoder layer's `1 + w` norms: post-attention norm,
/// residual add and pre-feed-forward norm, then post-feed-forward norm and
/// residual add, each bit for bit what the separate ops give.
#[test]
fn gemma_rms_norm_sandwich_matches_the_unfused_ops() {
    let Some(_lock) = gpu_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        // Gemma 3 4B / 27B and Gemma 2 9B widths.
        for &(rows, dim) in &[(1, 2560), (16, 2560), (300, 2560), (8, 5376), (5, 3584)] {
            let h = random(41, &[1, rows, dim], dt, 0.0, 3.0);
            let x = random(42, &[1, rows, dim], dt, 0.0, 1.0);
            let g = |seed| GemmaRMSNorm::new(random(seed, &[dim], dt, 0.0, 0.2), 1e-6);
            let (n1, n2, n3) = (g(43), g(44), g(45));
            let (after, normed) =
                gemma_rms_norm_add_norm(&h, &x, &n1, &n2).expect("eligible inputs run fused");
            let want_after = add(&x, &n1.forward(&h));
            let want_normed = n2.forward(&want_after);
            let label = format!("dtype {dt} rows {rows} dim {dim}");
            assert_matches(&format!("{label} new_residual"), &after, &want_after);
            assert_matches(&format!("{label} normed"), &normed, &want_normed);
            let out = gemma_rms_norm_add(&h, &x, &n3).expect("eligible inputs run fused");
            assert_matches(&format!("{label} add"), &out, &add(&x, &n3.forward(&h)));
        }
    }
}

#[test]
fn gemma_norms_preserve_intermediate_rounding_on_partial_blocks() {
    let Some(_lock) = gpu_or_skip() else { return };
    for dt in [dtype::FLOAT16, dtype::BFLOAT16] {
        // Two full 1024-element strides and a final eight-element tail.
        let dim = 2056;
        let shape = [2, 3, dim];
        let norm1 = norm(61, dim, dt, 1e-6);
        let norm2 = norm(62, dim, dt, 1e-4);
        let residual = random(63, &shape, dt, 0.0, 0.25);
        let scale = full_f32(&[1], -0.75, dt);
        for spread in [0.0, 1e-5, 1024.0] {
            let h = random(64, &shape, dt, 0.0, spread);
            let want = multiply(&add(&residual, &norm1.forward(&h)), &scale);
            let (out, normed) = gemma_norm_add_scale_norm(&h, &residual, &norm1, &scale, &norm2)
                .expect("eligible partial block runs fused");
            assert_matches("partial residual", &out, &want);
            assert_matches("partial next norm", &normed, &norm2.forward(&want));
        }
    }
}

#[test]
fn gemma_norms_decline_non_vector_widths() {
    let Some(_lock) = gpu_or_skip() else { return };
    let dt = dtype::FLOAT16;
    let h = random(71, &[2, 1025], dt, 0.0, 1.0);
    let n = norm(72, 1025, dt, 1e-6);
    let scale = full_f32(&[1], 1.0, dt);
    assert!(gemma_norm_add_norm(&h, &h, &n, &n).is_none());
    assert!(gemma_norm_add_scale(&h, &h, &n, &scale).is_none());
    assert!(gemma_norm_add_scale_norm(&h, &h, &n, &scale, &n).is_none());
}
