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

//! Where a Muse Glimmer verify step spends its time (issue #4185), on a real
//! checkpoint. Kernel routes are read once per process, so run once per
//! setting and compare:
//!
//! ```text
//! MLXCEL_QMV_WIDE=0 MLXCEL_GLIMMER_ROW_INVARIANT=0 cargo test ... real_checkpoint_profile -- --ignored --nocapture
//! cargo test ... real_checkpoint_profile -- --ignored --nocapture
//! ```
//!
//! The first is the route before #4185 (one `qmv` threadgroup per verify
//! row, `qmv_wide` off process-wide); the second the row-invariant products
//! with `qmv_wide` on.

use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::speculative_verify_attention::{attend_query_rows, attend_ring_rows};
use mlxcel_core::{MlxArray, UniquePtr};

use super::batched_speculative::tests::{as_rows, prefill_rows};

fn median_ms(mut run: impl FnMut(), reps: usize) -> f64 {
    run();
    let mut times: Vec<f64> = (0..reps)
        .map(|_| {
            let started = std::time::Instant::now();
            run();
            started.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn randn(shape: &[i32], seed: u64) -> UniquePtr<MlxArray> {
    let key = mlxcel_core::random_key(seed);
    // SAFETY: `key` lives across the call.
    let x = unsafe {
        mlxcel_core::random_normal(
            shape,
            mlxcel_core::dtype::FLOAT32,
            key.as_ref().unwrap() as *const _,
        )
    };
    let x = mlxcel_core::astype(&x, mlxcel_core::dtype::BFLOAT16);
    mlxcel_core::eval(&x);
    x
}

/// Whole verify forwards (`rows x width` tokens) from a prefill below and
/// past the sliding window, exact (`verify = true`) against the fused
/// kernels (`verify = false`), next to a one-token step of the same rows.
#[test]
#[ignore = "needs a Muse Glimmer checkpoint and the GPU lock"]
fn real_checkpoint_profile_of_the_verify_step() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MLXCEL_GLIMMER_CHECKPOINT")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    let (loaded, _) = crate::loading::load_model(std::path::Path::new(&path))
        .expect("load the Glimmer checkpoint");
    let model = match &loaded {
        crate::LoadedModel::MuseGlimmerVLM(vlm) => &vlm.text.model,
        crate::LoadedModel::MuseGlimmer(text) => &text.model,
        _ => panic!("{path} did not load as Muse Glimmer"),
    };
    model.arm_row_invariant_products();
    eprintln!(
        "MLXCEL_QMV_WIDE={:?} qmv_wide={} row_invariant={}",
        std::env::var("MLXCEL_QMV_WIDE").ok(),
        mlxcel_core::qmv_wide_enabled(),
        model.row_invariant_products()
    );
    let vocab = model.vocab_size;
    let prefills: Vec<usize> = std::env::var("MLXCEL_PROFILE_PREFILLS")
        .ok()
        .map(|v| v.split(',').filter_map(|p| p.parse().ok()).collect())
        .unwrap_or_else(|| vec![512, model.sliding_cache_window as usize + 256]);
    let shapes: Vec<(usize, usize)> = std::env::var("MLXCEL_PROFILE_SHAPES")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|p| {
                    let (r, w) = p.split_once('x')?;
                    Some((r.parse().ok()?, w.parse().ok()?))
                })
                .collect()
        })
        .unwrap_or_else(|| vec![(1, 1), (1, 4), (1, 8), (2, 4), (4, 1), (4, 4), (4, 8)]);
    for prefill in prefills {
        for &(rows, width) in &shapes {
            let mut cells = Vec::new();
            for verify in [false, true] {
                let prompts: Vec<Vec<i32>> = (0..rows)
                    .map(|r| {
                        (0..prefill)
                            .map(|i| ((i * 7 + r * 31 + 1) % vocab) as i32)
                            .collect()
                    })
                    .collect();
                let mut caches = prefill_rows(&model, &prompts, width.max(2));
                let flat: Vec<i32> = (0..rows * width)
                    .map(|i| ((i * 13 + 3) % vocab) as i32)
                    .collect();
                let input = mlxcel_core::from_slice_i32(&flat, &[rows as i32, width as i32]);
                let ms = median_ms(
                    || {
                        // The fused kernels have no window form: rows run
                        // in turn, as classic decode steps them.
                        if verify {
                            let out = model.forward_speculative_rows(
                                &input,
                                &mut as_rows(&mut caches),
                                &[],
                            );
                            mlxcel_core::eval(&out.logits);
                        } else {
                            for (r, row) in caches.iter_mut().enumerate() {
                                let r = r as i32;
                                let block = mlxcel_core::utils::slice_axis(&input, 0, r, r + 1);
                                let out = model.forward_speculative(&block, row, &[], false);
                                mlxcel_core::eval(&out.logits);
                            }
                        }
                        for row in &mut caches {
                            model.rollback_speculative_cache(row, -1, width as i32);
                        }
                    },
                    9,
                );
                cells.push(format!(
                    "{} {ms:7.2} ms",
                    if verify { "exact" } else { "fused" }
                ));
            }
            eprintln!(
                "prefill {prefill:5} rows {rows} width {width}: {}",
                cells.join(" | ")
            );
        }
    }
}

/// The verify attention alone, per verify step: every layer's row-wise
/// attention (`attend_ring_rows` on the sliding layers past the window,
/// `attend_query_rows` on the global ones) against the fused kernel, on the
/// 30B geometry (32 query heads, 2 KV heads, head_dim 128, 52 layers with a
/// 2048-token window), built as one graph per step like the forward does.
#[test]
#[ignore = "measurement for issue #4185; needs the GPU lock"]
fn profile_of_the_verify_attention() {
    let _guard = mlx_test_guard();
    const WINDOW: i32 = 2048;
    const LAYERS: usize = 52;
    // Glimmer 30B: three sliding layers per global one.
    let sliding = |layer: usize| layer % 4 != 3;
    let context = 2304;
    for (rows, width) in [(1, 1), (1, 4), (1, 8), (4, 4), (4, 8)] {
        let q = randn(&[rows, 32, width, 128], 1);
        let ring_k = randn(&[rows, 2, WINDOW - 1 + width, 128], 2);
        let ring_v = randn(&[rows, 2, WINDOW - 1 + width, 128], 3);
        let full_k = randn(&[rows, 2, context + width, 128], 4);
        let full_v = randn(&[rows, 2, context + width, 128], 5);
        let scale = 0.088;
        let run = |row_wise: bool| {
            let outs: Vec<UniquePtr<MlxArray>> = (0..LAYERS)
                .map(|layer| match (sliding(layer), row_wise) {
                    (true, true) => attend_ring_rows(&q, &ring_k, &ring_v, scale, WINDOW, 7),
                    (false, true) => attend_query_rows(&q, &full_k, &full_v, None, scale, 0),
                    (true, false) => {
                        mlxcel_core::causal_attention(&q, &ring_k, &ring_v, scale, 0.0, WINDOW)
                    }
                    (false, false) => {
                        mlxcel_core::causal_attention(&q, &full_k, &full_v, scale, 0.0, 0)
                    }
                })
                .collect();
            let refs: Vec<&MlxArray> = outs.iter().map(|o| &**o).collect();
            mlxcel_core::eval(&mlxcel_core::concatenate_many(&refs, 0));
        };
        let fused = median_ms(|| run(false), 9);
        let rows_ms = median_ms(|| run(true), 9);
        eprintln!(
            "attention rows {rows} width {width}: fused {fused:6.2} ms, row-wise {rows_ms:6.2} ms"
        );
    }
}
