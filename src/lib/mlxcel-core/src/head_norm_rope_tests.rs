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

//! The fused per-head norm + RoPE (`head_norm_rope.cpp`) against the separate
//! ops Gemma 4's batched decode runs without it: reshape, `fast::rms_norm`,
//! transpose and the array-offset `fast::rope`. The kernel follows MLX's
//! launch shape, reduction order and rounding, so every element must match.

use super::*;
use crate::layers::{HeadRope, RMSNorm, head_norm_rope_batched};

fn cuda_or_skip() -> Option<crate::streams::DefaultDeviceLock> {
    let lock = crate::streams::lock_default_device();
    if !crate::gemma_norm_fused_available() {
        eprintln!("skipping: the fused head norm + RoPE is CUDA only");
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

fn assert_identical(label: &str, got: &MlxArray, want: &MlxArray) {
    assert_eq!(array_shape(got), array_shape(want), "{label}: shape");
    let (g, w) = (values(got), values(want));
    let differ: Vec<usize> = (0..g.len())
        .filter(|&i| g[i].to_bits() != w[i].to_bits())
        .collect();
    assert!(
        differ.is_empty(),
        "{label}: {} of {} elements differ, first at {} ({} vs {})",
        differ.len(),
        g.len(),
        differ[0],
        g[differ[0]],
        w[differ[0]]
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

fn heads(x: &MlxArray, batch: i32, h: i32, d: i32) -> UniquePtr<MlxArray> {
    reshape(x, &[batch, 1, h, d])
}

fn check(dt: i32, batch: i32, hq: i32, hk: i32, d: i32, proportional: bool) {
    let width = (hq + 2 * hk) * d;
    let qkv = random(21, &[batch, 1, width], dt, 0.0, 2.0);
    let q = slice_last_dim(&qkv, 0, hq * d);
    let k = slice_last_dim(&qkv, hq * d, (hq + hk) * d);
    let v = slice_last_dim(&qkv, (hq + hk) * d, width);
    let q_norm = RMSNorm::new(random(22, &[d], dt, 1.0, 0.3), 1e-6);
    let k_norm = RMSNorm::new(random(23, &[d], dt, 1.0, 0.3), 1e-6);
    let offsets: Vec<i32> = (0..batch).map(|b| 7 + 997 * b).collect();
    let freqs = proportional
        .then(|| crate::rope_proportional::compute_proportional_rope_freqs(d, 0.25, 1.0e6, 1.0))
        .flatten();
    let rope = match freqs.as_deref() {
        Some(f) => HeadRope::Freqs(f),
        None => HeadRope::Base {
            dims: d,
            base: 10_000.0,
            scale: 1.0,
        },
    };
    let (gq, gk, gv) = head_norm_rope_batched(
        &q, &k, &v, &q_norm, &k_norm, 1e-6, hq, hk, d, rope, &offsets,
    )
    .expect("eligible inputs run fused");
    let rotate = |x: &MlxArray| match freqs.as_deref() {
        Some(f) => fast_rope_offsets_with_freqs(
            &contiguous(x, false),
            d,
            false,
            1.0,
            &rope_offsets_array(&offsets),
            f,
        ),
        // The array-offset launch the batched decode takes, a decode graph's
        // at batch 1 too. MLX serves one row with its `rope_single` kernel,
        // which the fused kernel matches as well (`SingleRow`).
        None => fast_rope_offsets(
            &contiguous(x, false),
            d,
            false,
            10_000.0,
            1.0,
            &rope_offsets_array(&offsets),
        ),
    };
    let wq = rotate(&transpose_axes(
        &q_norm.forward(&heads(&q, batch, hq, d)),
        &[0, 2, 1, 3],
    ));
    let wk = rotate(&transpose_axes(
        &k_norm.forward(&heads(&k, batch, hk, d)),
        &[0, 2, 1, 3],
    ));
    let wv = transpose_axes(
        &fast_rms_norm_no_weight(&heads(&v, batch, hk, d), 1e-6),
        &[0, 2, 1, 3],
    );
    let label =
        format!("dtype {dt} batch {batch} hq {hq} hk {hk} d {d} proportional {proportional}");
    assert_identical(&format!("{label} q"), &gq, &wq);
    assert_identical(&format!("{label} k"), &gk, &wk);
    assert_identical(&format!("{label} v"), &gv, &wv);
}

#[test]
fn head_norm_rope_matches_the_separate_ops() {
    let Some(_lock) = cuda_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        // Gemma 4 31B sliding and full-attention layers.
        check(dt, 8, 32, 16, 256, false);
        check(dt, 8, 32, 4, 512, true);
        check(dt, 1, 32, 16, 256, false);
        check(dt, 1, 32, 4, 512, true);
        check(dt, 3, 8, 2, 128, false);
    }
}

/// A prefill chunk: `l` tokens of one or more rows at a shared offset, the
/// way Gemma 4's uniform prefill path rotates them (scalar-offset
/// `fast::rope`, or the full-head proportional rope with its table).
fn check_prefill(dt: i32, batch: i32, l: i32, hq: i32, hk: i32, d: i32, proportional: bool) {
    let width = (hq + 2 * hk) * d;
    let qkv = random(31, &[batch, l, width], dt, 0.0, 2.0);
    let q = slice_last_dim(&qkv, 0, hq * d);
    let k = slice_last_dim(&qkv, hq * d, (hq + hk) * d);
    let v = slice_last_dim(&qkv, (hq + hk) * d, width);
    let q_norm = RMSNorm::new(random(32, &[d], dt, 1.0, 0.3), 1e-6);
    let k_norm = RMSNorm::new(random(33, &[d], dt, 1.0, 0.3), 1e-6);
    let offset = 37;
    let offsets = vec![offset; batch as usize];
    let freqs = proportional
        .then(|| crate::rope_proportional::compute_proportional_rope_freqs(d, 0.25, 1.0e6, 1.0))
        .flatten();
    let rope = match freqs.as_deref() {
        Some(f) => HeadRope::Freqs(f),
        None => HeadRope::Base {
            dims: d,
            base: 10_000.0,
            scale: 1.0,
        },
    };
    let (gq, gk, gv) = head_norm_rope_batched(
        &q, &k, &v, &q_norm, &k_norm, 1e-6, hq, hk, d, rope, &offsets,
    )
    .expect("eligible inputs run fused");
    let rotate = |x: &MlxArray| match freqs.as_deref() {
        Some(f) => crate::rope_proportional::apply_proportional_rope(x, d, 0.25, offset, Some(f)),
        None => fast_rope(x, d, false, 10_000.0, 1.0, offset),
    };
    let split = |x: &MlxArray, h: i32| reshape(x, &[batch, l, h, d]);
    let wq = rotate(&transpose_axes(
        &q_norm.forward(&split(&q, hq)),
        &[0, 2, 1, 3],
    ));
    let wk = rotate(&transpose_axes(
        &k_norm.forward(&split(&k, hk)),
        &[0, 2, 1, 3],
    ));
    let wv = transpose_axes(
        &fast_rms_norm_no_weight(&split(&v, hk), 1e-6),
        &[0, 2, 1, 3],
    );
    let label = format!("prefill dtype {dt} batch {batch} l {l} d {d} proportional {proportional}");
    assert_identical(&format!("{label} q"), &gq, &wq);
    assert_identical(&format!("{label} k"), &gk, &wk);
    assert_identical(&format!("{label} v"), &gv, &wv);
}

#[test]
fn head_norm_rope_matches_the_separate_ops_over_a_prefill_chunk() {
    let Some(_lock) = cuda_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        check_prefill(dt, 1, 526, 32, 16, 256, false);
        check_prefill(dt, 1, 526, 32, 4, 512, true);
        check_prefill(dt, 2, 77, 8, 2, 128, false);
    }
}
