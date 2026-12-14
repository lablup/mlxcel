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

//! Affine 4-bit quantized matmul cost by row count, for the small-batch
//! decode window (1 to 64 rows) where one weight read serves every row.
//!
//! Shapes are Qwen3-4B's and Gemma 3 4B's projections (4-bit, group 64, bf16
//! activations, scales and biases). Each (shape, rows) pair runs T products
//! round-robin over weight copies large enough to stay out of L2, summed into
//! one root, best of ROUNDS; the host time includes the adds, so read kernel
//! time from `nsys` (`nsys profile --stats=true`) when it matters. With
//! `MLXCEL_TRACE_ARCH=1` the backend prints which kernel each call takes.
//!
//! Usage: cargo run --profile test-fast --features cuda --example qmm_rows_sweep
//!          [ ROWS,ROWS,... ] [ T ] [ ROUNDS ] [ SHAPE_INDEX ]
//! Defaults: 1,8,9,16,32,64, T=64, ROUNDS=3. `SHAPE=OUT,IN` replaces the
//! shape table, `MODE=nvfp4` and `MODE=mxfp4` select group 16 and 32.
//! `GROUP_SIZE=32|64|128` controls affine only. `QMM_REPEAT_ROW=1`
//! exercises a repeated input. `QMM_REPORT=1` adds layout and memory data.
//! For a ROCm dispatch trace see scripts/bench_rocm_qmm.py.

use mlxcel_core::{
    MlxArray, UniquePtr, abs, add, astype, dequantize, dtype, eval, from_slice_f32, item_f32,
    matmul, max_all, quantize_weights_with_mode, quantized_matmul, quantized_weights_biases,
    quantized_weights_has_biases, quantized_weights_scales, quantized_weights_w, subtract,
    synchronize_default, transpose,
};
use std::time::Instant;

/// Each process measures one quantization layout.
fn mode() -> (&'static str, i32) {
    static LAYOUT: std::sync::OnceLock<(&'static str, i32)> = std::sync::OnceLock::new();
    *LAYOUT.get_or_init(|| match std::env::var("MODE").as_deref() {
        Ok("nvfp4") => ("nvfp4", 16),
        Ok("mxfp4") => ("mxfp4", 32),
        Ok("affine") | Err(_) => {
            let group = std::env::var("GROUP_SIZE")
                .map_or(64, |s| s.parse::<i32>().expect("invalid GROUP_SIZE"));
            assert!(
                matches!(group, 32 | 64 | 128),
                "unsupported affine GROUP_SIZE"
            );
            ("affine", group)
        }
        _ => panic!("expected MODE=affine, nvfp4 or mxfp4"),
    })
}
const BITS: i32 = 4;

/// (name, out, in).
const SHAPES: &[(&str, i32, i32)] = &[
    ("qwen3-4b q_proj", 4096, 2560),
    ("qwen3-4b k/v_proj", 1024, 2560),
    ("qwen3-4b o_proj", 2560, 4096),
    ("qwen3-4b gate/up", 9728, 2560),
    ("qwen3-4b down", 2560, 9728),
    ("gemma3-4b gate/up", 10240, 2560),
    ("gemma3-4b down", 2560, 10240),
];

fn make(shape: &[i32], seed: usize) -> UniquePtr<MlxArray> {
    let total: usize = shape.iter().map(|&d| d as usize).product();
    let data: Vec<f32> = (0..total)
        .map(|i| (((i + seed * 7919) as f32) * 0.000271).sin() * 0.05)
        .collect();
    astype(&from_slice_f32(&data, shape), dtype::BFLOAT16)
}

struct QuantizedWeight {
    w: UniquePtr<MlxArray>,
    scales: UniquePtr<MlxArray>,
    biases: Option<UniquePtr<MlxArray>>,
}

fn quantize(out: i32, inp: i32, seed: usize) -> QuantizedWeight {
    let (mode, group) = mode();
    let wf = make(&[out, inp], seed);
    let q = quantize_weights_with_mode(&wf, group, BITS, mode);
    let w = quantized_weights_w(&q);
    let scales = quantized_weights_scales(&q);
    let biases = quantized_weights_has_biases(&q).then(|| quantized_weights_biases(&q));
    eval(&w);
    eval(&scales);
    if let Some(b) = &biases {
        eval(b);
    }
    QuantizedWeight { w, scales, biases }
}

fn qmm(x: &MlxArray, qw: &QuantizedWeight) -> UniquePtr<MlxArray> {
    let (mode, group) = mode();
    let biases = qw
        .biases
        .as_ref()
        .map_or(std::ptr::null(), |b| &**b as *const MlxArray);
    // SAFETY: every array outlives the call; the biases pointer is null or valid.
    unsafe { quantized_matmul(x, &qw.w, &qw.scales, biases, true, group, BITS, mode) }
}

/// Largest |product - reference| and largest |reference| for `x` against the
/// dequantized weight multiplied in f32.
fn check(x: &MlxArray, qw: &QuantizedWeight) -> (f32, f32) {
    let (mode, group) = mode();
    let biases = qw
        .biases
        .as_ref()
        .map_or(std::ptr::null(), |b| &**b as *const MlxArray);
    // SAFETY: every array outlives the call; the biases pointer is null or valid.
    let wd = unsafe { dequantize(&qw.w, &qw.scales, biases, group, BITS, mode) };
    let reference = matmul(
        &astype(x, dtype::FLOAT32),
        &transpose(&astype(&wd, dtype::FLOAT32)),
    );
    let got = astype(&qmm(x, qw), dtype::FLOAT32);
    let err = item_f32(&max_all(&abs(&subtract(&got, &reference))));
    let mag = item_f32(&max_all(&abs(&reference)));
    (err, mag)
}

fn run(x: &MlxArray, weights: &[QuantizedWeight], t: usize) -> f64 {
    let start = Instant::now();
    let mut acc: Option<UniquePtr<MlxArray>> = None;
    for i in 0..t {
        let y = qmm(x, &weights[i % weights.len()]);
        acc = Some(match acc {
            None => y,
            Some(a) => add(&a, &y),
        });
    }
    eval(&acc.unwrap());
    synchronize_default();
    start.elapsed().as_secs_f64()
}

fn main() {
    if let Some(model) = std::env::var_os("QMM_PROFILE_MODEL") {
        let path = std::path::Path::new(&model);
        for line in mlxcel_core::autotune::catalog::apply_tuning_profile(Some(path)) {
            eprintln!("{line}");
        }
    }
    let args: Vec<String> = std::env::args().collect();
    let rows: Vec<i32> = args
        .get(1)
        .map(|s| s.split(',').filter_map(|v| v.parse().ok()).collect())
        .unwrap_or_else(|| vec![1, 8, 9, 16, 32, 64]);
    let t: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let rounds: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(3);
    let only: Option<usize> = args.get(4).and_then(|s| s.parse().ok());
    // `BWTEST=MB` times a max-reduction over that many megabytes of f32 (the
    // read floor for a weight of that size), then exits.
    if let Some(mb) = std::env::var("BWTEST")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        let n = (mb * 1024 * 1024 / 4) as i32;
        let arrays: Vec<_> = (0..16)
            .map(|s| {
                let a = mlxcel_core::multiply(
                    &make(&[n], s + 1),
                    &astype(&from_slice_f32(&[1.0], &[1]), dtype::BFLOAT16),
                );
                let a = astype(&a, dtype::FLOAT32);
                eval(&a);
                a
            })
            .collect();
        for _ in 0..rounds {
            for a in &arrays {
                eval(&max_all(a));
            }
        }
        synchronize_default();
        return;
    }
    println!(
        "{:<20} {:>6} {:>6} {:>5} {:>10} {:>9}",
        "shape", "out", "in", "rows", "us", "GB/s"
    );
    // `SHAPE=OUT,IN` times one extra shape instead of the table.
    let extra: Option<(i32, i32)> = std::env::var("SHAPE").ok().and_then(|v| {
        let (o, i) = v.split_once(',')?;
        Some((o.parse().ok()?, i.parse().ok()?))
    });
    let custom = extra.map(|(o, i)| [("custom", o, i)]);
    let shapes: &[(&str, i32, i32)] = custom.as_ref().map_or(SHAPES, |c| c.as_slice());
    for (i, &(name, out, inp)) in shapes.iter().enumerate() {
        if only.is_some_and(|o| o != i) {
            continue;
        }
        let (layout, group) = mode();
        assert!(
            out > 0 && inp > 0 && inp % group == 0,
            "invalid projection shape"
        );
        assert!(t > 0 && rounds > 0 && rows.iter().all(|&m| m > 0));
        let sidecar = if layout == "affine" { 4 } else { 1 };
        let bytes =
            i64::from(out) * i64::from(inp) / 2 + i64::from(out) * i64::from(inp / group) * sidecar;
        let copies = ((256 * 1024 * 1024) / bytes).clamp(2, 32) as usize;
        let weights: Vec<QuantizedWeight> =
            (0..copies).map(|s| quantize(out, inp, s + 1)).collect();
        for &m in &rows {
            let x = if std::env::var("QMM_REPEAT_ROW").as_deref() == Ok("1") {
                mlxcel_core::tile(&make(&[1, inp], 0), &[m, 1])
            } else {
                make(&[m, inp], 0)
            };
            eval(&x);
            if std::env::var_os("CHECK").is_some() {
                let (err, mag) = check(&x, &weights[0]);
                println!("{name:<20} rows {m:>3}: max |err| {err:.3e} of max |ref| {mag:.3e}");
            }
            let _ = run(&x, &weights, t);
            let report = std::env::var("QMM_REPORT").as_deref() == Ok("1");
            let active = report.then(|| {
                mlxcel_core::reset_peak_memory();
                mlxcel_core::get_active_memory()
            });
            let best = (0..rounds)
                .map(|_| run(&x, &weights, t))
                .fold(f64::MAX, f64::min);
            if let Some(active) = active {
                let peak = mlxcel_core::get_peak_memory();
                let w = &weights[0];
                println!(
                    "QMM_REPORT {}",
                    serde_json::json!({
                        "layout": layout, "group": group, "transpose": true,
                        "x_strides": mlxcel_core::array_strides(&x),
                        "w_strides": mlxcel_core::array_strides(&w.w),
                        "scale_strides": mlxcel_core::array_strides(&w.scales),
                        "bias": w.biases.is_some(), "scales": true, "weight_copies": copies,
                        "active_bytes": active,
                        "peak_bytes": peak, "extra_peak_bytes": peak.saturating_sub(active),
                    })
                );
            }
            let us = best * 1e6 / t as f64;
            println!(
                "{name:<20} {out:>6} {inp:>6} {m:>5} {us:>10.2} {:>9.0}",
                bytes as f64 / us / 1e3
            );
        }
    }
}
