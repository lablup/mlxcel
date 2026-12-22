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

//! The row-invariant quantized product on the Muse Glimmer 30B projection
//! shapes (issue #4185): hidden 6656, 32 x 128 query heads, 2 x 128 KV
//! heads, MLP 19968, vocab 202048, at group 64 (the 1.0 4-bit checkpoint)
//! and group 128. Every row of an M-row product must equal the same row
//! computed alone for M up to 33 (chunked past 16), and the cost per row
//! count is printed next to MLX's own product.
//!
//! `cargo test ... row_invariant_qmv_glimmer -- --ignored --nocapture`

use super::embedding_test_support::mlx_test_guard;
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

const BITS: i32 = 4;
const SHAPES: [(&str, i32, i32); 6] = [
    ("q_proj", 6656, 4096),
    ("kv_proj", 6656, 256),
    ("o_proj", 4096, 6656),
    ("gate_up", 6656, 19968),
    ("down", 19968, 6656),
    ("lm_head", 6656, 202048),
];

fn randn(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let key = mlxcel_core::random_key(seed);
    // SAFETY: `key` lives across the call.
    let x = unsafe {
        mlxcel_core::random_normal(shape, dtype::FLOAT32, key.as_ref().unwrap() as *const _)
    };
    let x = mlxcel_core::astype(&x, dtype::BFLOAT16);
    mlxcel_core::eval(&x);
    x
}

fn layer(n: i32, k: i32, group: i32) -> UnifiedLinear {
    let w = mlxcel_core::multiply_scalar(&randn(&[n, k], 3), 0.02);
    let q = mlxcel_core::quantize_weights(&w, group, BITS);
    let mut weights = mlxcel_core::weights::WeightMap::new();
    weights.insert("p.weight".to_string(), mlxcel_core::quantized_weights_w(&q));
    weights.insert(
        "p.scales".to_string(),
        mlxcel_core::quantized_weights_scales(&q),
    );
    weights.insert(
        "p.biases".to_string(),
        mlxcel_core::quantized_weights_biases(&q),
    );
    for value in weights.values() {
        mlxcel_core::eval(value);
    }
    UnifiedLinear::from_weights(&weights, "p", group, BITS).expect("quantized layer")
}

fn rows_of(x: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray> {
    mlxcel_core::contiguous(&mlxcel_core::utils::slice_axis(x, 0, start, end), false)
}

fn product(layer: &UnifiedLinear, x: &MlxArray) -> UniquePtr<MlxArray> {
    let y = mlxcel_core::row_invariant::quantized(layer, x).expect("row-invariant product");
    mlxcel_core::eval(&y);
    y
}

#[test]
#[ignore = "Glimmer-sized products for issue #4185; needs the GPU lock"]
fn row_invariant_qmv_glimmer_rows_match_one_row_products() {
    let _guard = mlx_test_guard();
    if !mlxcel_core::row_invariant::quantized_available() {
        eprintln!("skipping: no row-invariant quantized kernel on this host");
        return;
    }
    let mut mismatches = Vec::new();
    for group in [64, 128] {
        for (name, k, n) in SHAPES {
            let layer = layer(n, k, group);
            let x = randn(&[33, k], 5);
            let alone: Vec<Vec<u8>> = (0..33)
                .map(|r| mlxcel_core::array_to_raw_bytes(&product(&layer, &rows_of(&x, r, r + 1))))
                .collect();
            let mut cells = Vec::new();
            for m in [2, 4, 8, 9, 12, 16, 17, 33] {
                let y = product(&layer, &rows_of(&x, 0, m));
                let equal = (0..m)
                    .filter(|&r| {
                        mlxcel_core::array_to_raw_bytes(&rows_of(&y, r, r + 1)) == alone[r as usize]
                    })
                    .count();
                if equal != m as usize {
                    mismatches.push(format!("gs {group} {name} M {m}"));
                }
                cells.push(format!("{m}:{equal}/{m}"));
            }
            eprintln!("gs {group} {name:8} K {k:5} N {n:6} | {}", cells.join(" "));
        }
    }
    assert!(
        mismatches.is_empty(),
        "rows differ from their one-row products: {mismatches:?}"
    );
}

/// Median wall time of one product per row count, row-invariant against
/// MLX's own dispatch (which this process leaves on `qmv_wide`/`qmv_mma`
/// unless `MLXCEL_QMV_WIDE=0`). Each sample includes one eval round trip.
#[test]
#[ignore = "measurement for issue #4185; needs the GPU lock"]
fn row_invariant_qmv_glimmer_product_cost() {
    let _guard = mlx_test_guard();
    if !mlxcel_core::row_invariant::quantized_available() {
        return;
    }
    let median_us = |run: &dyn Fn()| {
        for _ in 0..5 {
            run();
        }
        let mut times: Vec<f64> = (0..40)
            .map(|_| {
                let started = std::time::Instant::now();
                run();
                started.elapsed().as_secs_f64() * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    };
    for (name, k, n) in SHAPES {
        let layer = layer(n, k, 64);
        let mut cells = Vec::new();
        for m in [1, 2, 4, 8, 16] {
            let x = randn(&[m, k], 7);
            let ours = median_us(&|| {
                product(&layer, &x);
            });
            let mlx = median_us(&|| {
                mlxcel_core::eval(&layer.forward(&x));
            });
            cells.push(format!("M{m} {ours:6.0}/{mlx:6.0}us"));
        }
        eprintln!("{name:8} K {k:5} N {n:6} | {}", cells.join(" | "));
    }
}
