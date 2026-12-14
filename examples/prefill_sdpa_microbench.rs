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

// Per-call time of a multi-row causal prefill attention at Gemma 4 31B's two
// head geometries (sliding: 32 query / 16 key heads at head dim 256; global:
// 32 query / 4 key heads at head dim 512), through the production
// `causal_attention` entry, with the attained TFLOPS of the causal work.
//
// Usage:
//   cargo build --release --features cuda --example prefill_sdpa_microbench
//   ./target/release/examples/prefill_sdpa_microbench [ROWS...] [--len L]

use std::time::Instant;

use mlxcel_core::{
    MlxArray, UniquePtr, astype, causal_attention, dtype, eval, from_slice_f32, synchronize_default,
};

fn pseudo_f32(seed: u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let s = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32;
            u / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

fn tensor(seed: u64, shape: &[i32]) -> UniquePtr<MlxArray> {
    let n: usize = shape.iter().map(|d| *d as usize).product();
    let arr = astype(
        &from_slice_f32(&pseudo_f32(seed, n), shape),
        dtype::BFLOAT16,
    );
    eval(&arr);
    arr
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut len = 520;
    let mut rows = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--len" {
            len = args[i + 1].parse().expect("--len L");
            i += 2;
        } else {
            rows.push(args[i].parse::<i32>().expect("row count"));
            i += 1;
        }
    }
    if rows.is_empty() {
        rows = vec![1, 4, 16, 31];
    }
    println!("geometry,rows,len,us_per_call,tflops");
    for (name, hq, hkv, d) in [("sliding", 32, 16, 256), ("global", 32, 4, 512)] {
        for &r in &rows {
            let q = tensor(1, &[r, hq, len, d]);
            let k = tensor(2, &[r, hkv, len, d]);
            let v = tensor(3, &[r, hkv, len, d]);
            let scale = 1.0;
            for _ in 0..5 {
                eval(&causal_attention(&q, &k, &v, scale, 0.0, 0));
            }
            synchronize_default();
            let iters = 20;
            let t = Instant::now();
            for _ in 0..iters {
                eval(&causal_attention(&q, &k, &v, scale, 0.0, 0));
            }
            synchronize_default();
            let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            // QK^T and PV over the causal half: 2 GEMMs x 2 flops x L^2/2.
            let flops = 2.0 * (r * hq) as f64 * (len as f64).powi(2) * d as f64;
            println!("{name},{r},{len},{us:.1},{:.1}", flops / us / 1e6);
        }
    }
}
