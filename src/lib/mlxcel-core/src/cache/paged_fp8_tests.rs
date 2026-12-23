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

//! FP8 E4M3 paged pool storage (issue #3666).

use super::super::{PagedBlockPool, PagedKvLayout, PagedSequenceState};
use super::{PagedKvDtype, PagedKvScale};
use crate::dtype;
use crate::ffi;
use crate::ffi::MlxArray;
use cxx::UniquePtr;

const BLOCK: usize = 16;

fn pool(num_layers: usize, kv_dtype: PagedKvDtype) -> PagedBlockPool {
    let layout = PagedKvLayout::uniform(num_layers, BLOCK, BLOCK * 64).unwrap();
    let mut pool = PagedBlockPool::new(layout);
    pool.set_kv_dtype(kv_dtype, None).unwrap();
    pool
}

/// Deterministic pseudo-random `[1, h, n, d]` values in roughly [-2, 2].
fn random(seed: u32, h: i32, n: i32, d: i32, dt: i32) -> UniquePtr<MlxArray> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut values = Vec::with_capacity((h * n * d) as usize);
    for _ in 0..h * n * d {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        values.push((state as f32 / u32::MAX as f32) * 4.0 - 2.0);
    }
    ffi::astype(&ffi::from_slice_f32(&values, &[1, h, n, d]), dt)
}

fn to_f32(a: &MlxArray) -> Vec<f32> {
    let a = ffi::astype(a, dtype::FLOAT32);
    let a = ffi::contiguous(&a, false);
    ffi::eval(&a);
    ffi::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x - y) * f64::from(x - y))
        .sum();
    (sum / a.len() as f64).sqrt()
}

#[test]
fn fp8_pool_stores_bytes_and_gathers_the_compute_dtype() {
    let mut p = pool(1, PagedKvDtype::Fp8E4m3);
    let k = random(1, 2, 37, 64, dtype::BFLOAT16);
    let v = random(2, 2, 37, 64, dtype::BFLOAT16);
    let mut state = PagedSequenceState::new(p.layout());
    p.write_prefill(&mut state, 0, &k, &v).unwrap();

    let (pool_k, pool_v) = p.single_slab_tensors(0).expect("one slab");
    assert_eq!(ffi::array_dtype(pool_k), dtype::UINT8);
    assert_eq!(ffi::array_dtype(pool_v), dtype::UINT8);
    // One byte per element: half the bytes of the f16 pool.
    let native = {
        let mut n = pool(1, PagedKvDtype::Native);
        let mut s = PagedSequenceState::new(n.layout());
        n.write_prefill(&mut s, 0, &k, &v).unwrap();
        n.pool_tensor_bytes()
    };
    assert_eq!(p.pool_tensor_bytes() * 2, native);

    let (gk, gv) = p.gather_visible(&state, 0).unwrap().unwrap();
    assert_eq!(ffi::array_dtype(&gk), dtype::BFLOAT16);
    assert_eq!(ffi::array_shape(&gk), vec![1, 2, 37, 64]);
    // E4M3 keeps 3 mantissa bits: relative error at most 2^-4 per element.
    for (orig, got) in [(&k, &gk), (&v, &gv)] {
        let (o, g) = (to_f32(orig), to_f32(got));
        for (x, y) in o.iter().zip(&g) {
            assert!(
                (x - y).abs() <= x.abs() * 0.0625 + 2.0f32.powi(-9),
                "{x} vs {y}"
            );
        }
    }
}

#[test]
fn fp8_scale_divides_on_write_and_multiplies_on_read() {
    let layout = PagedKvLayout::uniform(1, BLOCK, BLOCK * 64).unwrap();
    let mut p = PagedBlockPool::new(layout);
    p.set_kv_dtype(
        PagedKvDtype::Fp8E4m3,
        Some(&[PagedKvScale { k: 4.0, v: 0.5 }]),
    )
    .unwrap();
    // Values up to 1000 would saturate at 448 without the K scale.
    let k = ffi::astype(
        &ffi::from_slice_f32(&[1000.0, -800.0, 2.0, 0.0], &[1, 1, 1, 4]),
        dtype::FLOAT16,
    );
    let v = ffi::astype(
        &ffi::from_slice_f32(&[0.1, -0.2, 0.3, 100.0], &[1, 1, 1, 4]),
        dtype::FLOAT16,
    );
    let mut state = PagedSequenceState::new(p.layout());
    p.write_prefill(&mut state, 0, &k, &v).unwrap();
    let (gk, gv) = p.gather_visible(&state, 0).unwrap().unwrap();
    let (gk, gv) = (to_f32(&gk), to_f32(&gv));
    for (x, y) in [1000.0f32, -800.0, 2.0, 0.0].iter().zip(&gk) {
        assert!((x - y).abs() <= x.abs() * 0.0625, "K {x} vs {y}");
    }
    for (x, y) in [0.1f32, -0.2, 0.3, 100.0].iter().zip(&gv) {
        assert!((x - y).abs() <= x.abs() * 0.0625, "V {x} vs {y}");
    }
}

#[test]
fn set_kv_dtype_is_refused_once_storage_exists() {
    let mut p = pool(1, PagedKvDtype::Native);
    let k = random(3, 1, 4, 8, dtype::FLOAT16);
    let mut state = PagedSequenceState::new(p.layout());
    p.write_prefill(&mut state, 0, &k, &k).unwrap();
    assert!(p.set_kv_dtype(PagedKvDtype::Fp8E4m3, None).is_err());
    // Same dtype again is a no-op, not an error.
    assert!(p.set_kv_dtype(PagedKvDtype::Native, None).is_ok());
    // Bad scales are refused.
    let mut q = PagedBlockPool::new(PagedKvLayout::uniform(1, BLOCK, BLOCK * 64).unwrap());
    let bad = [PagedKvScale { k: 0.0, v: 1.0 }];
    assert!(q.set_kv_dtype(PagedKvDtype::Fp8E4m3, Some(&bad)).is_err());
}

/// A shared partial tail forked by copy-on-write copies the E4M3 bytes as they
/// are (no decode / re-encode), and both sequences still gather their data.
#[test]
fn fp8_copy_on_write_keeps_bytes() {
    let mut p = pool(1, PagedKvDtype::Fp8E4m3);
    let k = random(4, 2, 6, 64, dtype::FLOAT16);
    let v = random(5, 2, 6, 64, dtype::FLOAT16);
    let mut a = PagedSequenceState::new(p.layout());
    p.write_prefill(&mut a, 0, &k, &v).unwrap();
    let (ka, _) = p.gather_visible(&a, 0).unwrap().unwrap();
    let before = to_f32(&ka);
    // Share the partial block with a second sequence, then extend it.
    let mut b = a.clone();
    for id in &b.layers[0].block_ids {
        p.retain_block(*id).unwrap();
    }
    let k2 = random(6, 2, 3, 64, dtype::FLOAT16);
    p.write_prefill(&mut b, 0, &k2, &k2).unwrap();
    let (kb, _) = p.gather_visible(&b, 0).unwrap().unwrap();
    let kb = to_f32(&kb);
    // Gathered as [1, H, L, D]: compare each head's first 6 positions.
    let (heads, d) = (2, 64);
    for h in 0..heads {
        assert_eq!(
            &kb[h * 9 * d..h * 9 * d + 6 * d],
            &before[h * 6 * d..(h + 1) * 6 * d],
            "head {h}: b's prefix must be a's bytes"
        );
    }
    let (ka2, _) = p.gather_visible(&a, 0).unwrap().unwrap();
    assert_eq!(to_f32(&ka2), before, "a is untouched by b's write");
}

/// FP8 write then fused decode matches the f16 reference within RMS 2e-2 on
/// random data (issue #3666 acceptance), and also matches the gather path over
/// the same FP8 pool closely (same quantized inputs).
#[test]
fn fp8_fused_decode_matches_f16_reference() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    let cuda = crate::hardware::gpu_backend_kind() == crate::hardware::GpuBackendKind::Cuda;
    if !cuda {
        // The fp8 port is CUDA only; other backends decline to gather.
        return;
    }
    let (hq, hkv, d) = (8, 2, 128);
    let lens = [300, 517, 64, 1024];
    let mut fp8 = pool(1, PagedKvDtype::Fp8E4m3);
    let mut f16 = pool(1, PagedKvDtype::Native);
    fp8.set_slab_blocks(256).unwrap();
    f16.set_slab_blocks(256).unwrap();
    let mut s8 = Vec::new();
    let mut s16 = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        let k = random(10 + i as u32, hkv, n, d, dtype::FLOAT16);
        let v = random(20 + i as u32, hkv, n, d, dtype::FLOAT16);
        let mut a = PagedSequenceState::new(fp8.layout());
        let mut b = PagedSequenceState::new(f16.layout());
        fp8.write_prefill(&mut a, 0, &k, &v).unwrap();
        f16.write_prefill(&mut b, 0, &k, &v).unwrap();
        s8.push(a);
        s16.push(b);
    }
    let q = random(99, hq * lens.len() as i32, 1, d, dtype::FLOAT16);
    let q = ffi::reshape(&q, &[lens.len() as i32, hq, 1, d]);
    let scale = 1.0 / (d as f32).sqrt();
    let r8: Vec<&PagedSequenceState> = s8.iter().collect();
    let r16: Vec<&PagedSequenceState> = s16.iter().collect();

    let (out8, outcome8) = fp8
        .paged_decode_batched_with_floor(&q, &r8, 0, scale, 0)
        .unwrap();
    let out8 = out8.unwrap_or_else(|| panic!("fp8 fused decode declined: {outcome8:?}"));
    let (out16, _) = f16
        .paged_decode_batched_with_floor(&q, &r16, 0, scale, 0)
        .unwrap();
    let out16 = out16.expect("f16 fused decode");
    assert!(
        matches!(outcome8, crate::paged_v2::PagedDecodeOutcome::Fused { .. }),
        "fp8 pool must take the fused v2 launch, got {outcome8:?}"
    );
    let e = rms(&to_f32(&out8), &to_f32(&out16));
    eprintln!("fp8 vs f16 fused decode RMS {e:.3e}");
    assert!(e < 2e-2, "fp8 vs f16 fused RMS {e}");

    // The fp8 kernel and the dequantizing gather read the same bytes.
    let mut gathered = Vec::new();
    for (b, state) in r8.iter().enumerate() {
        let qb = ffi::slice(&q, &[b as i32, 0, 0, 0], &[b as i32 + 1, hq, 1, d]);
        let (k, v) = fp8.gather_visible(state, 0).unwrap().unwrap();
        let k = ffi::repeat(&k, hq / hkv, 1);
        let v = ffi::repeat(&v, hq / hkv, 1);
        let s = ffi::multiply(
            &ffi::matmul(&qb, &ffi::transpose_axes(&k, &[0, 1, 3, 2])),
            &ffi::full_f32(&[1], scale, dtype::FLOAT16),
        );
        let p = ffi::softmax(&ffi::astype(&s, dtype::FLOAT32), -1);
        gathered.extend(to_f32(&ffi::matmul(&p, &ffi::astype(&v, dtype::FLOAT32))));
    }
    let e = rms(&to_f32(&out8), &gathered);
    eprintln!("fp8 kernel vs fp8 gather RMS {e:.3e}");
    assert!(e < 5e-3, "fp8 kernel vs fp8 gather RMS {e}");
}

/// Non-unit per-layer scales reach the fused path: K folds into the softmax
/// scale and V multiplies the output, so a scaled bf16 pool decodes to the
/// same attention as the f16 reference (the same process also runs the f16
/// and fp8 kernels back to back, which a shared kernel cache key would break).
#[test]
fn fp8_fused_decode_applies_scales_on_bf16() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    let (hq, hkv, d) = (4, 2, 64);
    let lens = [96, 200];
    let mut fp8 = pool(1, PagedKvDtype::Fp8E4m3);
    fp8.set_kv_dtype(
        PagedKvDtype::Fp8E4m3,
        Some(&[PagedKvScale { k: 4.0, v: 0.25 }]),
    )
    .unwrap();
    let mut f16 = pool(1, PagedKvDtype::Native);
    fp8.set_slab_blocks(256).unwrap();
    f16.set_slab_blocks(256).unwrap();
    let mut s8 = Vec::new();
    let mut s16 = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        // K spans +-8 (stored /4), V spans +-0.5 (stored x4).
        let k = ffi::multiply(
            &random(30 + i as u32, hkv, n, d, dtype::BFLOAT16),
            &ffi::full_f32(&[1], 4.0, dtype::BFLOAT16),
        );
        let v = ffi::multiply(
            &random(40 + i as u32, hkv, n, d, dtype::BFLOAT16),
            &ffi::full_f32(&[1], 0.25, dtype::BFLOAT16),
        );
        let mut a = PagedSequenceState::new(fp8.layout());
        let mut b = PagedSequenceState::new(f16.layout());
        fp8.write_prefill(&mut a, 0, &k, &v).unwrap();
        f16.write_prefill(&mut b, 0, &k, &v).unwrap();
        s8.push(a);
        s16.push(b);
    }
    let q = random(98, hq * lens.len() as i32, 1, d, dtype::BFLOAT16);
    let q = ffi::reshape(&q, &[lens.len() as i32, hq, 1, d]);
    let scale = 0.5 / (d as f32).sqrt();
    let r8: Vec<&PagedSequenceState> = s8.iter().collect();
    let r16: Vec<&PagedSequenceState> = s16.iter().collect();
    let (out8, outcome) = fp8
        .paged_decode_batched_with_floor(&q, &r8, 0, scale, 0)
        .unwrap();
    assert!(
        matches!(outcome, crate::paged_v2::PagedDecodeOutcome::Fused { .. }),
        "{outcome:?}"
    );
    let (out16, _) = f16
        .paged_decode_batched_with_floor(&q, &r16, 0, scale, 0)
        .unwrap();
    let (out8, out16) = (to_f32(&out8.unwrap()), to_f32(&out16.unwrap()));
    // Outputs are V-sized (+-0.25 scale): compare relative to their RMS.
    let norm =
        (out16.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / out16.len() as f64).sqrt();
    let e = rms(&out8, &out16) / norm;
    eprintln!("scaled bf16 fp8 vs native fused relative RMS {e:.3e}");
    // A dropped or doubled scale is an O(1) error; E4M3 rounding is ~4%.
    assert!(e < 8e-2, "scaled fp8 vs native relative RMS {e}");
}

/// The v1 kernel has no fp8 port and declines an FP8 pool.
#[test]
fn fp8_pool_declines_v1() {
    let mut p = pool(1, PagedKvDtype::Fp8E4m3);
    let k = random(7, 2, 8, 64, dtype::FLOAT16);
    let mut state = PagedSequenceState::new(p.layout());
    p.write_prefill(&mut state, 0, &k, &k).unwrap();
    let q = random(8, 4, 1, 64, dtype::FLOAT16);
    let q = ffi::reshape(&q, &[1, 4, 1, 64]);
    if crate::paged_v2::v2_enabled() {
        return;
    }
    assert!(
        p.paged_decode_fused(&q, &[&state], 0, 0.125)
            .unwrap()
            .is_none()
    );
}

/// Head dims 256 and 512 on CUDA take the paged split/combine kernels
/// (`paged_decode_split`) instead of the v2 partial and merge. Each must give
/// the attention of the gathered visible window, for a bf16 pool and an FP8
/// pool, with GQA groups of 2 and 8, a sliding window start that is not page
/// aligned, and lengths on both sides of a page boundary.
#[test]
fn paged_decode_split_matches_the_gathered_window() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    let lens = [70usize, 582, 17, 1024];
    let starts = [0usize, 37, 0, 300];
    for (hq, hkv, d) in [(32, 16, 256), (32, 4, 512)] {
        for kv_dtype in [PagedKvDtype::Native, PagedKvDtype::Fp8E4m3] {
            let mut p = pool(1, kv_dtype);
            p.set_slab_blocks(512).unwrap();
            let mut states = Vec::new();
            for (i, &n) in lens.iter().enumerate() {
                let k = random(40 + i as u32, hkv, n as i32, d, dtype::BFLOAT16);
                let v = random(60 + i as u32, hkv, n as i32, d, dtype::BFLOAT16);
                let mut s = PagedSequenceState::new(p.layout());
                p.write_prefill(&mut s, 0, &k, &v).unwrap();
                s.layer_mut(0).unwrap().logical_start = starts[i];
                states.push(s);
            }
            let q = random(7, hq * lens.len() as i32, 1, d, dtype::BFLOAT16);
            let q = ffi::reshape(&q, &[lens.len() as i32, hq, 1, d]);
            let (pk, pv) = p.single_slab_tensors(0).expect("single slab");
            assert!(
                ffi::paged_decode_split_eligible(&q, pk, pv),
                "d {d} {kv_dtype:?} should take the split kernels"
            );
            let scale = 1.0 / (d as f32).sqrt();
            let refs: Vec<&PagedSequenceState> = states.iter().collect();
            let (out, outcome) = p
                .paged_decode_batched_with_floor(&q, &refs, 0, scale, 0)
                .unwrap();
            let out = out.unwrap_or_else(|| panic!("fused decode declined: {outcome:?}"));
            assert_eq!(ffi::array_dtype(&out), dtype::BFLOAT16);
            let mut want = Vec::new();
            for (b, state) in refs.iter().enumerate() {
                let qb = ffi::slice(&q, &[b as i32, 0, 0, 0], &[b as i32 + 1, hq, 1, d]);
                let (k, v) = p.gather_visible(state, 0).unwrap().unwrap();
                let k = ffi::astype(&ffi::repeat(&k, hq / hkv, 1), dtype::FLOAT32);
                let v = ffi::astype(&ffi::repeat(&v, hq / hkv, 1), dtype::FLOAT32);
                let s = ffi::multiply(
                    &ffi::matmul(
                        &ffi::astype(&qb, dtype::FLOAT32),
                        &ffi::transpose_axes(&k, &[0, 1, 3, 2]),
                    ),
                    &ffi::full_f32(&[1], scale, dtype::FLOAT32),
                );
                want.extend(to_f32(&ffi::matmul(&ffi::softmax(&s, -1), &v)));
            }
            let e = rms(&to_f32(&out), &want);
            eprintln!("split d {d} {kv_dtype:?}: RMS against the gathered window {e:.3e}");
            assert!(e < 4e-3, "split d {d} {kv_dtype:?} RMS {e}");
        }
    }
}

/// The bf16 split read rounds once, to nearest: at Gemma 4's score range its
/// output is the f32 attention rounded to bf16, except where f32 rounding
/// moves a value across a bf16 rounding boundary. The dense decode kernel is
/// held to the same limit, so a paged greedy stream that parts from a dense
/// one is not a fault of the paged read (issue #4331). The RMS limit of the tests above would pass a truncating
/// cast; that would miss about half of the values here.
#[test]
fn paged_decode_split_rounds_the_f32_attention_to_nearest() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    for (hq, hkv, d) in [(32, 16, 256), (32, 4, 512), (16, 8, 256), (16, 1, 512)] {
        for n in [17usize, 140, 1024] {
            let k = random(40 + n as u32, hkv, n as i32, d, dtype::BFLOAT16);
            let v = random(60 + n as u32, hkv, n as i32, d, dtype::BFLOAT16);
            let q = random(7, hq, 1, d, dtype::BFLOAT16);
            let scale = 10.0 / (d as f32).sqrt();
            let mut p = pool(1, PagedKvDtype::Native);
            p.set_slab_blocks(128).unwrap();
            let mut state = PagedSequenceState::new(p.layout());
            p.write_prefill(&mut state, 0, &k, &v).unwrap();
            let (pk, pv) = p.single_slab_tensors(0).expect("single slab");
            assert!(ffi::paged_decode_split_eligible(&q, pk, pv));
            let (paged, outcome) = p
                .paged_decode_batched_with_floor(&q, &[&state], 0, scale, 0)
                .unwrap();
            let paged = paged.unwrap_or_else(|| panic!("fused decode declined: {outcome:?}"));
            // SAFETY: a null mask means no mask; the arrays outlive the call.
            let dense = unsafe {
                ffi::fast_scaled_dot_product_attention(&q, &k, &v, scale, std::ptr::null())
            };

            let wide = |x: &MlxArray| ffi::astype(&ffi::repeat(x, hq / hkv, 1), dtype::FLOAT32);
            let scores = ffi::multiply(
                &ffi::matmul(
                    &ffi::astype(&q, dtype::FLOAT32),
                    &ffi::transpose_axes(&wide(&k), &[0, 1, 3, 2]),
                ),
                &ffi::full_f32(&[1], scale, dtype::FLOAT32),
            );
            let exact = ffi::matmul(&ffi::softmax(&scores, -1), &wide(&v));
            let nearest = to_f32(&ffi::astype(&exact, dtype::BFLOAT16));
            let missed = |out: &MlxArray| {
                assert_eq!(ffi::array_dtype(out), dtype::BFLOAT16);
                let out = to_f32(out);
                let wrong = out.iter().zip(&nearest).filter(|(a, b)| a != b).count();
                wrong as f64 / nearest.len() as f64
            };
            let (paged, dense) = (missed(&paged), missed(&dense));
            eprintln!(
                "{hq}/{hkv} heads d {d} n {n}: not nearest, paged {paged:.5} dense {dense:.5}"
            );
            assert!(paged < 0.01, "paged d {d} n {n}: {paged} of the values");
            // The dense decode kernel serves groups of up to 8 query heads. At
            // 16 (Gemma 4 12B's global layers) MLX's unfused fallback rounds
            // the scores and weights to bf16 as well, so only the paged read
            // is held to the limit there.
            if hq / hkv <= 8 {
                assert!(dense < 0.01, "dense d {d} n {n}: {dense} of the values");
            }
        }
    }
}

/// Forty rows put more than one wave of CTAs on a B200 at both head dims
/// (640 sliding, 160 global), which takes the narrow four-warp ring
/// (Report Step 84) instead of the eight-warp one. It must still give the
/// attention of the gathered visible window, also where a row's pages are
/// not consecutive in the pool (Report Step 92). Sixty-four rows (1024
/// sliding CTAs) take the three-warp ring at head dim 256 (Step 96).
#[test]
fn paged_decode_split_past_one_wave_matches_the_gathered_window() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    for (rows, hq, hkv, d) in [(40, 32, 16, 256), (40, 32, 4, 512), (64, 32, 16, 256)] {
        let lens: Vec<usize> = (0..rows).map(|i| 17 + (i * 97) % 1000).collect();
        let mut p = pool(1, PagedKvDtype::Fp8E4m3);
        p.set_slab_blocks(4096).unwrap();
        // Each row is written in two halves, every row's first half before
        // any second half, so a row's pages are not consecutive pool rows
        // past its midpoint: a kernel that steps from one page into the
        // next pool row instead of the row's next page reads another row's
        // keys there.
        let mut states = Vec::new();
        let mut kv = Vec::new();
        for (i, &n) in lens.iter().enumerate() {
            let k = random(140 + i as u32, hkv, n as i32, d, dtype::BFLOAT16);
            let v = random(260 + i as u32, hkv, n as i32, d, dtype::BFLOAT16);
            let half = (n / 2) as i32;
            let mut s = PagedSequenceState::new(p.layout());
            p.write_prefill(
                &mut s,
                0,
                &ffi::slice(&k, &[0, 0, 0, 0], &[1, hkv, half, d]),
                &ffi::slice(&v, &[0, 0, 0, 0], &[1, hkv, half, d]),
            )
            .unwrap();
            states.push(s);
            kv.push((k, v, half, n as i32));
        }
        for (i, (k, v, half, n)) in kv.iter().enumerate() {
            let s = &mut states[i];
            p.write_prefill(
                s,
                0,
                &ffi::slice(k, &[0, 0, *half, 0], &[1, hkv, *n, d]),
                &ffi::slice(v, &[0, 0, *half, 0], &[1, hkv, *n, d]),
            )
            .unwrap();
            s.layer_mut(0).unwrap().logical_start = (i * 13) % 50;
        }
        let q = random(9, hq * lens.len() as i32, 1, d, dtype::BFLOAT16);
        let q = ffi::reshape(&q, &[lens.len() as i32, hq, 1, d]);
        let scale = 1.0 / (d as f32).sqrt();
        let refs: Vec<&PagedSequenceState> = states.iter().collect();
        let (out, outcome) = p
            .paged_decode_batched_with_floor(&q, &refs, 0, scale, 0)
            .unwrap();
        let out = out.unwrap_or_else(|| panic!("fused decode declined: {outcome:?}"));
        let mut want = Vec::new();
        for (b, state) in refs.iter().enumerate() {
            let qb = ffi::slice(&q, &[b as i32, 0, 0, 0], &[b as i32 + 1, hq, 1, d]);
            let (k, v) = p.gather_visible(state, 0).unwrap().unwrap();
            let k = ffi::astype(&ffi::repeat(&k, hq / hkv, 1), dtype::FLOAT32);
            let v = ffi::astype(&ffi::repeat(&v, hq / hkv, 1), dtype::FLOAT32);
            let s = ffi::multiply(
                &ffi::matmul(
                    &ffi::astype(&qb, dtype::FLOAT32),
                    &ffi::transpose_axes(&k, &[0, 1, 3, 2]),
                ),
                &ffi::full_f32(&[1], scale, dtype::FLOAT32),
            );
            want.extend(to_f32(&ffi::matmul(&ffi::softmax(&s, -1), &v)));
        }
        let e = rms(&to_f32(&out), &want);
        eprintln!("split d {d} {rows} rows: RMS against the gathered window {e:.3e}");
        assert!(e < 4e-3, "split d {d} {rows} rows RMS {e}");
    }
}

/// The FP8 split kernel decodes E4M3 with the hardware pair conversion on
/// sm_89 and later. Every E4M3 value is exact in bf16, so a native pool
/// holding the decoded keys and values must give bit-identical attention at
/// either head dim when the CUDA-core kernel runs (`MLXCEL_PAGED_SPLIT_RING=0`):
/// the decode is the only step where the two kernels differ. By default the
/// FP8 pool takes the tensor-core ring kernel (Report Steps 56 and 57),
/// whose f16 softmax weights bound the difference instead.
#[test]
fn paged_decode_split_fp8_is_bit_identical_to_its_decoded_values() {
    if !ffi::paged_attention_kernels_available() || !ffi::default_device_is_gpu() {
        return;
    }
    if crate::hardware::gpu_backend_kind() != crate::hardware::GpuBackendKind::Cuda {
        return;
    }
    let lens = [70i32, 582, 17, 1024];
    for (hq, hkv, d) in [(32, 16, 256), (32, 4, 512)] {
        let mut fp8 = pool(1, PagedKvDtype::Fp8E4m3);
        let mut native = pool(1, PagedKvDtype::Native);
        fp8.set_slab_blocks(512).unwrap();
        native.set_slab_blocks(512).unwrap();
        let (mut fp8_states, mut native_states) = (Vec::new(), Vec::new());
        for (i, &n) in lens.iter().enumerate() {
            // Scaled so some values land in E4M3's subnormal range.
            let k = ffi::multiply(
                &random(40 + i as u32, hkv, n, d, dtype::BFLOAT16),
                &ffi::full_f32(&[1], 0.05, dtype::BFLOAT16),
            );
            let v = random(60 + i as u32, hkv, n, d, dtype::BFLOAT16);
            let mut s = PagedSequenceState::new(fp8.layout());
            fp8.write_prefill(&mut s, 0, &k, &v).unwrap();
            let (dk, dv) = fp8.gather_visible(&s, 0).unwrap().unwrap();
            assert_eq!(ffi::array_dtype(&dk), dtype::BFLOAT16);
            let mut t = PagedSequenceState::new(native.layout());
            native.write_prefill(&mut t, 0, &dk, &dv).unwrap();
            fp8_states.push(s);
            native_states.push(t);
        }
        let q = random(7, hq * lens.len() as i32, 1, d, dtype::BFLOAT16);
        let q = ffi::reshape(&q, &[lens.len() as i32, hq, 1, d]);
        let scale = 1.0 / (d as f32).sqrt();
        let mut outs = Vec::new();
        for (p, states) in [(&mut fp8, &fp8_states), (&mut native, &native_states)] {
            let (pk, pv) = p.single_slab_tensors(0).expect("single slab");
            assert!(ffi::paged_decode_split_eligible(&q, pk, pv));
            let refs: Vec<&PagedSequenceState> = states.iter().collect();
            let (out, outcome) = p
                .paged_decode_batched_with_floor(&q, &refs, 0, scale, 0)
                .unwrap();
            outs.push(to_f32(
                &out.unwrap_or_else(|| panic!("fused decode declined: {outcome:?}")),
            ));
        }
        let ring_off = |name: &str| std::env::var(name).is_ok_and(|v| v == "0");
        let cuda_core = ring_off("MLXCEL_PAGED_SPLIT_RING")
            || (d == 512 && ring_off("MLXCEL_PAGED_SPLIT_RING512"));
        if !cuda_core {
            // The FP8 pool takes the tensor-core ring kernel where the device
            // has it (Report Steps 56 and 57), which rounds the softmax
            // weights to f16 for the second product; the native pool stays on
            // the CUDA-core kernel. The decode is still exact, so the two
            // differ only by that rounding.
            let e = rms(&outs[0], &outs[1]);
            eprintln!("d {d}: FP8 ring against native split RMS {e:.3e}");
            assert!(e < 1e-3, "d {d}: RMS {e}");
            continue;
        }
        let differing = outs[0]
            .iter()
            .zip(&outs[1])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            differing,
            0,
            "d {d}: {differing} of {} outputs differ",
            outs[0].len()
        );
    }
}
