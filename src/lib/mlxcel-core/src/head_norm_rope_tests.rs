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

fn fused_or_skip() -> Option<crate::streams::DefaultDeviceLock> {
    let lock = crate::streams::lock_default_device();
    if !crate::head_norm_rope_available() || !crate::layers::head_norm_rope_enabled() {
        eprintln!("skipping: the fused head norm + RoPE is unavailable or disabled");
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
    check_v(dt, batch, hq, hk, d, proportional, true);
}

/// `v_norm == false` is the Qwen 3 / Gemma 3 shape: only q and k carry a
/// norm, and the values must come back exactly as given, in head layout.
fn check_v(dt: i32, batch: i32, hq: i32, hk: i32, d: i32, proportional: bool, v_norm: bool) {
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
    let v_eps = v_norm.then_some(1e-6);
    let (gq, gk, gv) = head_norm_rope_batched(
        &q, &k, &v, &q_norm, &k_norm, v_eps, hq, hk, d, rope, &offsets,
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
    let wv = if v_norm {
        transpose_axes(
            &fast_rms_norm_no_weight(&heads(&v, batch, hk, d), 1e-6),
            &[0, 2, 1, 3],
        )
    } else {
        transpose_axes(&heads(&v, batch, hk, d), &[0, 2, 1, 3])
    };
    let label = format!(
        "dtype {dt} batch {batch} hq {hq} hk {hk} d {d} proportional {proportional} v_norm {v_norm}"
    );
    assert_identical(&format!("{label} q"), &gq, &wq);
    assert_identical(&format!("{label} k"), &gk, &wk);
    assert_identical(&format!("{label} v"), &gv, &wv);
}

#[test]
fn head_norm_rope_matches_the_separate_ops() {
    let Some(_lock) = fused_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        // Gemma 4 31B sliding and full-attention layers.
        check(dt, 8, 32, 16, 256, false);
        check(dt, 8, 32, 4, 512, true);
        check(dt, 1, 32, 16, 256, false);
        check(dt, 1, 32, 4, 512, true);
        check(dt, 3, 8, 2, 128, false);
    }
}

#[test]
fn head_norm_rope_without_a_value_norm_passes_values_through() {
    let Some(_lock) = fused_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        // Qwen 3 8B (32 q heads, 8 kv heads, d 128) and Gemma 3 4B (8 q, 4
        // kv, d 256) decode rows.
        check_v(dt, 8, 32, 8, 128, false, false);
        check_v(dt, 1, 32, 8, 128, false, false);
        check_v(dt, 5, 8, 4, 256, false, false);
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
        &q,
        &k,
        &v,
        &q_norm,
        &k_norm,
        Some(1e-6),
        hq,
        hk,
        d,
        rope,
        &offsets,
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
    let Some(_lock) = fused_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        check_prefill(dt, 1, 526, 32, 16, 256, false);
        check_prefill(dt, 1, 526, 32, 4, 512, true);
        check_prefill(dt, 2, 77, 8, 2, 128, false);
    }
}

/// A prefill chunk's heads written into padded buffers
/// (`head_norm_rope_padded`): the leading rows are the unpadded launch's bit
/// for bit, the key and value rows past the chunk are zero, and causal
/// attention over the buffers (`causal_attention_rows`, folded when there are
/// several rows) returns what the attention call over the unpadded heads does.
fn check_padded_prefill(dt: i32, batch: i32, l: i32, hq: i32, hk: i32, d: i32) {
    let width = (hq + 2 * hk) * d;
    let qkv = random(51, &[batch, l, width], dt, 0.0, 2.0);
    let q = slice_last_dim(&qkv, 0, hq * d);
    let k = slice_last_dim(&qkv, hq * d, (hq + hk) * d);
    let v = slice_last_dim(&qkv, (hq + hk) * d, width);
    let q_norm = RMSNorm::new(random(52, &[d], dt, 1.0, 0.3), 1e-6);
    let k_norm = RMSNorm::new(random(53, &[d], dt, 1.0, 0.3), 1e-6);
    let offsets = vec![0; batch as usize];
    let rope = || HeadRope::Base {
        dims: d,
        base: 10_000.0,
        scale: 1.0,
    };
    let label = format!("dtype {dt} batch {batch} l {l} hq {hq} hk {hk} d {d}");
    let (wq, wk, wv) = head_norm_rope_batched(
        &q,
        &k,
        &v,
        &q_norm,
        &k_norm,
        Some(1e-6),
        hq,
        hk,
        d,
        rope(),
        &offsets,
    )
    .expect("eligible inputs run fused");
    let got = crate::layers::head_norm_rope_padded(
        &q,
        &k,
        &v,
        &q_norm,
        &k_norm,
        Some(1e-6),
        hq,
        hk,
        d,
        rope(),
        &offsets,
    )
    .expect("a chunk that is not a whole bucket is padded");
    assert_identical(&format!("{label} q"), &got.queries, &wq);
    assert_identical(&format!("{label} k"), &got.keys, &wk);
    assert_identical(&format!("{label} v"), &got.values, &wv);
    let padded = array_shape(&got.key_buf)[2];
    assert!(
        padded > l && padded % 128 == 0,
        "{label}: padded to {padded}"
    );
    for (name, buf) in [("k", &got.key_buf), ("v", &got.value_buf)] {
        let tail = slice(buf, &[0, 0, l, 0], &[batch, hk, padded, d]);
        assert!(
            values(&tail).iter().all(|x| x.to_bits() == 0),
            "{label}: {name} padding rows are not zero"
        );
    }
    let want = crate::causal_attention(&wq, &wk, &wv, 0.0625, 0.0, 0);
    let rows =
        crate::causal_attention_rows(&got.query_buf, &got.key_buf, &got.value_buf, 0.0625, l);
    assert_identical(&format!("{label} attention"), &rows, &want);
}

#[test]
fn padded_prefill_heads_match_the_unpadded_launch_and_attention() {
    // Padding to the SDPA prefill bucket is CUDA only.
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        eprintln!("skipping: padded prefill heads are CUDA only");
        return;
    }
    let Some(_lock) = fused_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        check_padded_prefill(dt, 1, 526, 32, 16, 256);
        check_padded_prefill(dt, 7, 77, 8, 2, 256);
        check_padded_prefill(dt, 3, 200, 8, 4, 512);
    }
}

/// The decode step's KV pool write with the key/value launch folded in
/// (`kv_norm_rope_scatter`, Step 97) against the launch followed by the FP8
/// scatter. The same rows must land at the same slab rows with the same
/// bytes, and the rows not written must stay as they were.
fn check_pool_write(dt: i32, batch: i32, hq: i32, hk: i32, d: i32, proportional: bool) {
    let width = (hq + 2 * hk) * d;
    let qkv = random(41, &[batch, 1, width], dt, 0.0, 2.0);
    let q = slice_last_dim(&qkv, 0, hq * d);
    let k = slice_last_dim(&qkv, hq * d, (hq + hk) * d);
    let v = slice_last_dim(&qkv, (hq + hk) * d, width);
    let q_norm = RMSNorm::new(random(42, &[d], dt, 1.0, 0.3), 1e-6);
    let k_norm = RMSNorm::new(random(43, &[d], dt, 1.0, 0.3), 1e-6);
    let offsets: Vec<i32> = (0..batch).map(|b| 11 + 613 * b).collect();
    let freqs = proportional
        .then(|| crate::rope_proportional::compute_proportional_rope_freqs(d, 0.25, 1.0e6, 1.0))
        .flatten();
    fn rope(f: Option<&MlxArray>, d: i32) -> HeadRope<'_> {
        match f {
            Some(f) => HeadRope::Freqs(f),
            None => HeadRope::Base {
                dims: d,
                base: 10_000.0,
                scale: 1.0,
            },
        }
    }
    let slab_rows = 3 * batch + 4;
    let pairs: Vec<i32> = (0..batch)
        .flat_map(|b| [b, (3 * b + 2) % slab_rows])
        .collect();
    let pairs = from_slice_i32(&pairs, &[batch, 2]);
    let slab = || {
        let s = astype(
            &full_f32(&[slab_rows, hk * d], 17.0, dtype::FLOAT32),
            dtype::UINT8,
        );
        eval(&s);
        s
    };
    let write = |gk: &MlxArray, gv: &MlxArray| {
        let (dk, dv) = (slab(), slab());
        let mut nk = UniquePtr::null();
        let mut nv = UniquePtr::null();
        inplace_scatter_rows_pair(
            &dk,
            &dv,
            &transpose_axes(gk, &[0, 2, 1, 3]),
            &transpose_axes(gv, &[0, 2, 1, 3]),
            &pairs,
            &mut nk,
            &mut nv,
        );
        eval(&nk);
        eval(&nv);
        (array_to_raw_bytes(&nk), array_to_raw_bytes(&nv))
    };
    // Fused: the launch's outputs are still unevaluated graph nodes.
    let (_, gk, gv) = head_norm_rope_batched(
        &q,
        &k,
        &v,
        &q_norm,
        &k_norm,
        Some(1e-6),
        hq,
        hk,
        d,
        rope(freqs.as_deref(), d),
        &offsets,
    )
    .expect("eligible inputs run fused");
    let (fk, fv) = write(&gk, &gv);
    // Separate: evaluating the launch first leaves the write plain rows.
    let (_, gk, gv) = head_norm_rope_batched(
        &q,
        &k,
        &v,
        &q_norm,
        &k_norm,
        Some(1e-6),
        hq,
        hk,
        d,
        rope(freqs.as_deref(), d),
        &offsets,
    )
    .expect("eligible inputs run fused");
    eval(&gk);
    eval(&gv);
    let (sk, sv) = write(&gk, &gv);
    let label = format!("pool write dtype {dt} batch {batch} hk {hk} d {d}");
    for (side, got, want) in [("k", &fk, &sk), ("v", &fv, &sv)] {
        let differ = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        assert_eq!(
            differ,
            0,
            "{label} {side}: {differ} of {} bytes differ",
            got.len()
        );
        // Each written row differs from the slab's fill somewhere.
        assert!(got.iter().filter(|&&x| x != 17).count() > (batch * hk * d) as usize / 2);
    }
}

#[test]
fn kv_pool_write_with_the_head_norm_folded_in_matches_the_separate_launches() {
    if !crate::cuda_is_available() {
        return;
    }
    let Some(_lock) = fused_or_skip() else { return };
    for &dt in &[dtype::BFLOAT16, dtype::FLOAT16] {
        check_pool_write(dt, 8, 32, 16, 256, false);
        check_pool_write(dt, 5, 32, 4, 512, true);
        check_pool_write(dt, 1, 32, 16, 256, false);
    }
}

/// Explicit opt-in must reach the HIP port on a wave32 GPU. Equal key and
/// value projections still need different normalization and rotation.
#[cfg(feature = "rocm")]
#[test]
fn hip_head_norm_rope_partial_shared_kv_and_opt_out() {
    let _lock = crate::streams::lock_default_device();
    if !crate::default_device_is_gpu() {
        return;
    }
    let enabled = std::env::var("MLXCEL_HEAD_NORM_ROPE").as_deref() == Ok("1")
        && crate::rocm_device_warp_size() == 32;
    assert_eq!(crate::head_norm_rope_available(), enabled);
    for dt in [dtype::BFLOAT16, dtype::FLOAT16] {
        let offsets = [0, 7, 131000];
        let q = random(41, &[3, 1, 4 * 128], dt, 0.0, 1.0);
        let kv = random(42, &[3, 1, 128], dt, 0.0, 1.0);
        let norm = RMSNorm::new(random(43, &[128], dt, 1.0, 0.3), 1e-6);
        let fused = head_norm_rope_batched(
            &q,
            &kv,
            &kv,
            &norm,
            &norm,
            Some(1e-5),
            4,
            1,
            128,
            HeadRope::Base {
                dims: 64,
                base: 10000.0,
                scale: 0.5,
            },
            &offsets,
        );
        if !enabled {
            assert!(fused.is_none());
            continue;
        }
        let (fq, fk, fv) = fused.expect("HIP wave32 dispatch");
        let reference = |x: &MlxArray, h| {
            let x = norm.forward(&heads(x, 3, h, 128));
            fast_rope_offsets(
                &transpose_axes(&x, &[0, 2, 1, 3]),
                64,
                false,
                10000.0,
                0.5,
                &rope_offsets_array(&offsets),
            )
        };
        assert_identical("partial Q", &fq, &reference(&q, 4));
        assert_identical("partial K", &fk, &reference(&kv, 1));
        assert_identical(
            "shared V",
            &fv,
            &fast_rms_norm_no_weight(&heads(&kv, 3, 1, 128), 1e-5),
        );
    }
}
