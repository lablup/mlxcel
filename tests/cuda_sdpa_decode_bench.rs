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

//! Per-call cost and output hash of the one-row decode SDPA (issue #3928).
//!
//! One process measures one dispatch, because MLX latches the switches into
//! statics: run it once per arm with the environment that selects the arm
//! (`MLXCEL_SDPA_DETERMINISTIC`, `MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE`,
//! `MLXCEL_SDPA_VECTOR_GQA`, `MLXCEL_SDPA_PLAN_SKIP`, `MLX_CUDA_USE_CUDNN_SDPA`). It is `#[ignore]`d: it asserts nothing about
//! speed and exists to print the table.
//!
//! ```sh
//! cargo test --profile test-fast --features cuda --test cuda_sdpa_decode_bench --no-run
//! MLXCEL_SDPA_DETERMINISTIC=1 gpu-lock run --tag sdpa-bench -- \
//!     target/test-fast/deps/cuda_sdpa_decode_bench-<hash> --ignored --nocapture --test-threads=1
//! ```
//!
//! `MLXCEL_SDPA_BENCH_SHAPES` overrides the shape list: semicolon-separated
//! `heads,kv_heads,head_dim` triples. `MLXCEL_SDPA_BENCH_LENS` overrides the
//! key counts (comma-separated), `MLXCEL_SDPA_BENCH_LAYERS` the number of
//! separate caches the calls cycle through (default 16). Each line is
//! `sdpa-bench,<arm>,<heads>,<kv_heads>,<head_dim>,<keys>,<extent>,<layers>,<median us>,<min us>,<max us>,<hash>,<distinct>`.
//! The hash is of the float32-widened output of the first cache's call, so two
//! arms that print the same hash for a shape produced the same bits there, and
//! `distinct` counts the different outputs of 300 repeats of that one call (1
//! when the dispatch is repeatable).

#![cfg(feature = "cuda")]

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::time::Instant;

use mlxcel_core::{MlxArray, UniquePtr};

const DEFAULT_SHAPES: &str = "16,8,128;32,8,128;32,4,128;32,8,64;8,8,128";
const DEFAULT_LENS: &str = "300,1000,1500,2826,7366,15653";
const WARMUP_CALLS: usize = 64;
const CALLS_PER_BATCH: usize = 200;
const BATCHES: usize = 7;
const REPEAT_CALLS: usize = 300;
const DEFAULT_LAYERS: usize = 16;

fn hash_array(arr: &MlxArray) -> u64 {
    let f = mlxcel_core::astype(arr, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&f);
    let mut h = DefaultHasher::new();
    mlxcel_core::array_to_raw_bytes(&f).hash(&mut h);
    h.finish()
}

fn fixed_f16(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let n: i32 = shape.iter().product();
    let mut state = seed;
    let values: Vec<f32> = (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        })
        .collect();
    let out = mlxcel_core::astype(
        &mlxcel_core::from_slice_f32(&values, shape),
        mlxcel_core::dtype::FLOAT16,
    );
    mlxcel_core::eval(&out);
    out
}

fn parse_list<T: std::str::FromStr>(text: &str, sep: char) -> Vec<T> {
    text.split(sep)
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("not a number: {s:?}"))
        })
        .collect()
}

fn arm_label() -> String {
    let get = |name: &str| std::env::var(name).unwrap_or_else(|_| "-".to_string());
    format!(
        "det={}/cudnn-decode={}/gqa={}/skip={}/cudnn={}",
        get("MLXCEL_SDPA_DETERMINISTIC"),
        get("MLXCEL_SDPA_DETERMINISTIC_CUDNN_DECODE"),
        get("MLXCEL_SDPA_VECTOR_GQA"),
        get("MLXCEL_SDPA_PLAN_SKIP"),
        get("MLX_CUDA_USE_CUDNN_SDPA")
    )
}

/// One decode step's attention calls: `layers` separate caches read in turn,
/// as a model's layers are, so that a call finds its keys and values cold. One
/// reused buffer stays in the GPU's cache up to about 16 MB and makes a kernel
/// that reads its input several times look as cheap as one that reads it
/// once. k and v are the first `len` rows of an `extent`-row cache buffer, as
/// `KVCache::update_and_fetch` hands them over.
fn bench_shape(heads: i32, kv_heads: i32, head_dim: i32, len: i32, layers: usize) {
    // mlxcel's KV cache grows in 256-row steps, which is also the extent
    // `use_cudnn_for_decoding` requires.
    let extent = (len + 255) / 256 * 256;
    let q = fixed_f16(&[1, heads, 1, head_dim], 3);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let caches: Vec<_> = (0..layers as u64)
        .map(|layer| {
            let k_buffer = fixed_f16(&[1, kv_heads, extent, head_dim], 10 + 2 * layer);
            let v_buffer = fixed_f16(&[1, kv_heads, extent, head_dim], 11 + 2 * layer);
            let k = mlxcel_core::slice(&k_buffer, &[0, 0, 0, 0], &[1, kv_heads, len, head_dim]);
            let v = mlxcel_core::slice(&v_buffer, &[0, 0, 0, 0], &[1, kv_heads, len, head_dim]);
            mlxcel_core::eval(&k);
            mlxcel_core::eval(&v);
            (k_buffer, v_buffer, k, v)
        })
        .collect();

    let call = |layer: usize| {
        let (_, _, k, v) = &caches[layer % layers];
        // SAFETY: a null mask pointer is the documented "no mask" argument.
        let out = unsafe {
            mlxcel_core::layers::attention_from_ptr(&q, k, v, scale, std::ptr::null(), 0.0, 0)
        };
        mlxcel_core::eval(&out);
        out
    };

    for i in 0..WARMUP_CALLS {
        call(i);
    }
    mlxcel_core::synchronize_default();
    let mut per_call_us: Vec<f64> = (0..BATCHES)
        .map(|_| {
            let started = Instant::now();
            for i in 0..CALLS_PER_BATCH {
                call(i);
            }
            mlxcel_core::synchronize_default();
            started.elapsed().as_secs_f64() * 1e6 / CALLS_PER_BATCH as f64
        })
        .collect();
    per_call_us.sort_by(f64::total_cmp);
    // Repeat one layer's call and count the distinct outputs.
    let mut hashes: Vec<u64> = (0..REPEAT_CALLS).map(|_| hash_array(&call(0))).collect();
    let first = hashes[0];
    hashes.sort_unstable();
    hashes.dedup();
    println!(
        "sdpa-bench,{},{heads},{kv_heads},{head_dim},{len},{extent},{layers},{:.1},{:.1},{:.1},{first:016x},{}",
        arm_label(),
        per_call_us[BATCHES / 2],
        per_call_us[0],
        per_call_us[BATCHES - 1],
        hashes.len(),
    );
}

#[test]
#[ignore = "prints a timing table; run it explicitly, one process per dispatch arm"]
fn decode_sdpa_per_call_cost() {
    let shapes =
        std::env::var("MLXCEL_SDPA_BENCH_SHAPES").unwrap_or_else(|_| DEFAULT_SHAPES.to_string());
    let lens = std::env::var("MLXCEL_SDPA_BENCH_LENS").unwrap_or_else(|_| DEFAULT_LENS.to_string());
    let lens: Vec<i32> = parse_list(&lens, ',');
    let layers: usize = std::env::var("MLXCEL_SDPA_BENCH_LAYERS")
        .ok()
        .map(|v| v.parse().expect("MLXCEL_SDPA_BENCH_LAYERS is a count"))
        .unwrap_or(DEFAULT_LAYERS)
        .max(1);
    // The harness leaves the cursor after "test <name> ... ".
    println!();
    for shape in shapes.split(';').filter(|s| !s.trim().is_empty()) {
        let dims: Vec<i32> = parse_list(shape, ',');
        assert_eq!(dims.len(), 3, "shape is heads,kv_heads,head_dim: {shape:?}");
        for &len in &lens {
            bench_shape(dims[0], dims[1], dims[2], len, layers);
        }
    }
}
