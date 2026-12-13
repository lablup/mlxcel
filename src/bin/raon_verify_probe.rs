// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Raon-1 mini verify/draft cost probe (issue #3469, precondition 1).
//!
//! Times the exact verify forward at B rows and width `w` against the B = 1
//! verify and the native batched decode step, and checks each row's verify
//! logits against its own single-row decode chain. The numbers this probe
//! records are what the issue's gate reads: a 2-row width-3 verify at or
//! under 1.2x the 1-row verify.
//!
//! Run under the host GPU lock, release build:
//!
//! ```bash
//! /usr/bin/lockf -k /Users/devops/Development/.mlxcel-gpu.lock \
//!   target/release/raon_verify_probe models/raon-1-mini 5
//! ```
//!
//! `MLXCEL_RAON_ROW_INVARIANT=1` selects the row-invariant matvec kernel for
//! both the decode step and the verify block; without it the verify block
//! forms each row alone (the shipping default).

use std::time::Instant;

use mlxcel::models::raon1_mini::Raon1MiniModel;
use mlxcel::models::raon1_mini::speculative::{Raon1MiniSpecCache, Raon1MiniVerifyOutput};
use mlxcel_core::drafter::dflash::SpeculativeTarget;
use mlxcel_core::{MlxArray, UniquePtr};

fn ids(tokens: &[i32], rows: i32) -> UniquePtr<MlxArray> {
    assert_eq!(
        tokens.len() % rows.max(1) as usize,
        0,
        "rows must tile the tokens"
    );
    let width = (tokens.len() / rows.max(1) as usize) as i32;
    mlxcel_core::from_slice_i32(tokens, &[rows.max(1), width])
}

/// Tokens of prompt row `r`: the same shape, a different prefix.
fn prompt_for(r: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| 100 + ((i * 37 + 11 + r * 977) % 5000) as i32)
        .collect()
}

/// Block row `r` at `width`.
fn block_for(r: usize, width: usize) -> Vec<i32> {
    (0..width)
        .map(|i| 200 + ((i * 53 + 7 + r * 613) % 5000) as i32)
        .collect()
}

fn batched_prompts(len: usize, rows: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(len * rows);
    for r in 0..rows {
        out.extend(prompt_for(r, len));
    }
    out
}

fn batched_blocks(width: usize, rows: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(width * rows);
    for r in 0..rows {
        out.extend(block_for(r, width));
    }
    out
}

fn eval_out(out: &Raon1MiniVerifyOutput) {
    mlxcel_core::eval(&out.logits);
}

/// Logits row bytes `[r, pos]` of a verify output.
fn logits_at(logits: &MlxArray, r: i32, pos: i32) -> Vec<u8> {
    let shape = mlxcel_core::array_shape(logits);
    mlxcel_core::array_to_raw_bytes(&mlxcel_core::slice(
        logits,
        &[r, pos, 0],
        &[r + 1, pos + 1, shape[2]],
    ))
}

/// One prefill of `rows` prompts through the speculative prefill forward.
fn prefill(model: &Raon1MiniModel, len: usize, rows: usize) -> Vec<Raon1MiniSpecCache> {
    prefill_rows(model, len, rows).0
}

/// [`prefill`], also returning every row's last-position logits so a batched
/// prefill can be compared with the single-row one a decode chain starts from.
fn prefill_rows(
    model: &Raon1MiniModel,
    len: usize,
    rows: usize,
) -> (Vec<Raon1MiniSpecCache>, Vec<Vec<u8>>) {
    let mut caches = model.make_speculative_caches(None);
    let input = ids(&batched_prompts(len, rows), rows as i32);
    let out = model.forward_speculative(&input, &mut caches, &[], false, true);
    mlxcel_core::eval(&out.logits);
    let logits = (0..rows as i32)
        .map(|r| logits_at(&out.logits, r, 0))
        .collect();
    (caches, logits)
}

fn time_one<F: FnOnce()>(f: F) -> f64 {
    let start = Instant::now();
    f();
    start.elapsed().as_secs_f64() * 1000.0
}

fn main() {
    let _runtime = mlxcel::initialize_runtime();
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/raon-1-mini".to_string());
    let reps: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(5);
    let prompt_len: usize = std::env::args()
        .nth(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);

    assert!(
        reps > 0 && prompt_len > 0,
        "repetitions and prompt length must be positive"
    );
    let kernel = model_row_kernel_enabled();

    let (model, config) = Raon1MiniModel::load(&dir).expect("load raon-1-mini");
    println!(
        "# Raon-1 mini verify probe: {} layers, vocab {}, prompt {}, {reps} reps, row kernel {}",
        config.num_hidden_layers,
        config.vocab_size,
        prompt_len,
        if kernel { "on" } else { "off" }
    );

    // Per-row decode chains: one B = 1 prefill per row, then one token per
    // step. Rows carry different prompts and different blocks, so this also
    // catches cross-row contamination in a batched forward.
    let max_width = 5usize;
    let mut chain: Vec<Vec<Vec<u8>>> = Vec::with_capacity(4);
    let mut chain_prefill: Vec<Vec<u8>> = Vec::with_capacity(4);
    for r in 0..4usize {
        let mut caches = model.make_speculative_caches(None);
        let prompt = ids(&prompt_for(r, prompt_len), 1);
        let out = model.forward_speculative(&prompt, &mut caches, &[], false, true);
        mlxcel_core::eval(&out.logits);
        chain_prefill.push(logits_at(&out.logits, 0, 0));
        let mut steps = Vec::with_capacity(max_width);
        for t in &block_for(r, max_width) {
            let out = model.verify_forward(&ids(&[*t], 1), &mut caches);
            mlxcel_core::eval(&out.logits);
            steps.push(logits_at(&out.logits, 0, 0));
        }
        chain.push(steps);
    }

    println!();
    println!("| rows | step (ms) | width 3 (ms) | width 5 (ms) | prefill exact | verify exact |");
    println!("|---|---|---|---|---|---|");
    for rows in [1usize, 2, 4] {
        // Warm up this batch shape.
        let mut caches = prefill(&model, prompt_len, rows);
        let warm = model.verify_forward(&ids(&batched_blocks(3, rows), rows as i32), &mut caches);
        eval_out(&warm);

        let step = median(reps, || {
            let mut caches = prefill(&model, prompt_len, rows);
            time_one(|| {
                let one: Vec<i32> = (0..rows).map(|r| block_for(r, 1)[0]).collect();
                let out = model.verify_forward(&ids(&one, rows as i32), &mut caches);
                eval_out(&out);
            })
        });
        let (_, batched_prefill) = prefill_rows(&model, prompt_len, rows);
        let prefill_exact = (0..rows).all(|r| batched_prefill[r] == chain_prefill[r]);
        let mut verify = Vec::new();
        let mut exact_rows = true;
        for width in [3usize, 5] {
            verify.push(median(reps, || {
                let mut caches = prefill(&model, prompt_len, rows);
                time_one(|| {
                    let out = model.verify_forward(
                        &ids(&batched_blocks(width, rows), rows as i32),
                        &mut caches,
                    );
                    eval_out(&out);
                })
            }));

            let mut caches = prefill(&model, prompt_len, rows);
            let out =
                model.verify_forward(&ids(&batched_blocks(width, rows), rows as i32), &mut caches);
            mlxcel_core::eval(&out.logits);
            for (r, row) in chain[..rows].iter().enumerate() {
                for (pos, expected) in row[..width].iter().enumerate() {
                    if logits_at(&out.logits, r as i32, pos as i32) != *expected {
                        exact_rows = false;
                    }
                }
            }
        }
        println!(
            "| {rows} | {step:.1} | {:.1} | {:.1} | {} | {} |",
            verify[0],
            verify[1],
            if prefill_exact { "yes" } else { "no" },
            if exact_rows { "yes" } else { "no" }
        );
    }

    // Ratio the issue's gate reads.
    let one = median(reps, || {
        let mut caches = prefill(&model, prompt_len, 1);
        time_one(|| {
            let out = model.verify_forward(&ids(&batched_blocks(3, 1), 1), &mut caches);
            eval_out(&out);
        })
    });
    let two = median(reps, || {
        let mut caches = prefill(&model, prompt_len, 2);
        time_one(|| {
            let out = model.verify_forward(&ids(&batched_blocks(3, 2), 2), &mut caches);
            eval_out(&out);
        })
    });
    println!();
    println!(
        "2-row width-3 verify: {two:.1} ms vs 1-row {one:.1} ms = {:.3}x",
        two / one
    );
}

fn median<F: FnMut() -> f64>(reps: usize, mut f: F) -> f64 {
    let mut times: Vec<f64> = (0..reps).map(|_| f()).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[times.len() / 2]
}

fn model_row_kernel_enabled() -> bool {
    std::env::var("MLXCEL_RAON_ROW_INVARIANT").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}
