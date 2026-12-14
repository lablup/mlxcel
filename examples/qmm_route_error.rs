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

//! Numerical error of each ROCm quantized matmul route on real checkpoint
//! weights.
//!
//! Usage: qmm_route_error MODEL_DIR [LAYERS] [ROWS]
//! Defaults: LAYERS=0,17,35 and ROWS=2,4,8,9,16,32.
//!
//! For every biased affine projection of the chosen layers and every row
//! count, the program forces each tuner route (`rule`, `qmv`, `wmma`,
//! `dequant_gemm`) on that exact shape and compares the BF16 product with a
//! float32 product of the same activations and the dequantized weights. It
//! prints one JSON line per (layer, projection, rows, route) with the maximum
//! absolute error, the relative RMS error against the reference, and the same
//! two numbers against the `rule` route. A route the dispatcher cannot honor
//! falls back to the rule and reports `same_as_rule`.
//!
//! The activations are seeded Gaussian rows with a few large channels, which
//! approximates the outlier channels of real hidden states.

use anyhow::{Context, Result};
use mlxcel_core::{
    MlxArray, UniquePtr, abs, astype, dequantize, dtype, eval, from_slice_f32, item_f32, matmul,
    max_all, mean_all, quantized_matmul, rocm_qmm_set, sqrt, square, subtract, transpose,
};
use std::collections::HashMap;
use std::path::Path;

const ROUTES: &[(&str, i32)] = &[("rule", 0), ("qmv", 1), ("wmma", 2), ("dequant_gemm", 3)];
const PROJECTIONS: &[&str] = &[
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

fn activations(m: i32, k: i32, seed: u64) -> UniquePtr<MlxArray> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut uniform = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut data = Vec::with_capacity((m * k) as usize);
    for _ in 0..m * k {
        let (u, v) = (uniform(), uniform());
        data.push(((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32);
    }
    // Eight outlier channels at 20x, shared by every row.
    for row in 0..m as usize {
        for c in 0..8usize {
            let col = (c * 977 + 13) % k as usize;
            data[row * k as usize + col] *= 20.0;
        }
    }
    astype(&from_slice_f32(&data, &[m, k]), dtype::BFLOAT16)
}

fn rms(a: &MlxArray) -> f32 {
    item_f32(&sqrt(&mean_all(&square(a))))
}

fn stats(got: &MlxArray, reference: &MlxArray) -> (f32, f32) {
    let delta = subtract(&astype(got, dtype::FLOAT32), reference);
    (
        item_f32(&max_all(&abs(&delta))),
        rms(&delta) / rms(reference),
    )
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(
        args.get(1)
            .context("usage: qmm_route_error MODEL_DIR [LAYERS] [ROWS]")?,
    );
    let parse = |i: usize, default: &str| -> Vec<i32> {
        args.get(i)
            .map_or(default, String::as_str)
            .split(',')
            .filter_map(|v| v.parse().ok())
            .collect()
    };
    let layers = parse(2, "0,17,35");
    let rows = parse(3, "2,4,8,9,16,32");

    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(model.join("config.json"))?)?;
    let quant = &config["quantization"];
    let group = quant["group_size"].as_i64().context("group_size")? as i32;
    let bits = quant["bits"].as_i64().context("bits")? as i32;
    anyhow::ensure!(bits == 4, "only 4-bit affine checkpoints are supported");

    let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        model.join("model.safetensors.index.json"),
    )?)?;
    let map = index["weight_map"].as_object().context("weight_map")?;
    let mut shards: HashMap<String, mlxcel_core::weights::WeightMap> = HashMap::new();

    for &layer in &layers {
        for proj in PROJECTIONS {
            let base = format!("model.layers.{layer}.{proj}");
            let mut take = |suffix: &str| -> Result<UniquePtr<MlxArray>> {
                let key = format!("{base}.{suffix}");
                let shard = map
                    .get(&key)
                    .and_then(|v| v.as_str())
                    .with_context(|| format!("missing {key}"))?
                    .to_string();
                if !shards.contains_key(&shard) {
                    let loaded = mlxcel_core::weights::load_safetensors(model.join(&shard))
                        .map_err(anyhow::Error::msg)?;
                    shards.insert(shard.clone(), loaded);
                }
                let array = shards[&shard].get(&key).context("tensor not in shard")?;
                Ok(mlxcel_core::copy(array))
            };
            let w = take("weight")?;
            let scales = take("scales")?;
            let biases = take("biases")?;
            let shape = mlxcel_core::array_shape(&scales);
            let (n, k) = (shape[0], shape[1] * group);
            // SAFETY: all arrays live through the call.
            let wd = unsafe { dequantize(&w, &scales, &*biases, group, bits, "affine") };
            let wt = transpose(&astype(&wd, dtype::FLOAT32));
            eval(&wt);
            for &m in &rows {
                let x = activations(m, k, (layer as u64) << 8 | m as u64);
                let reference = matmul(&astype(&x, dtype::FLOAT32), &wt);
                eval(&reference);
                let mut rule: Option<UniquePtr<MlxArray>> = None;
                for &(name, route) in ROUTES {
                    rocm_qmm_set(0, 0, 0, 0, 0);
                    let accepted = route == 0 || rocm_qmm_set(m, n, k, group, route);
                    // SAFETY: all arrays live through the call.
                    let y = unsafe {
                        quantized_matmul(&x, &w, &scales, &*biases, true, group, bits, "affine")
                    };
                    eval(&y);
                    let (err, rel) = stats(&y, &reference);
                    let (vs_rule_err, vs_rule_rel, same) = match &rule {
                        None => (0.0, 0.0, true),
                        Some(r) => {
                            let r32 = astype(r, dtype::FLOAT32);
                            let (e, q) = stats(&y, &r32);
                            (e, q, e == 0.0)
                        }
                    };
                    println!(
                        "{}",
                        serde_json::json!({
                            "layer": layer, "proj": proj, "m": m, "n": n, "k": k,
                            "route": name, "accepted": accepted,
                            "max_err": err, "rel_rms": rel,
                            "ref_max": item_f32(&max_all(&abs(&reference))),
                            "vs_rule_max": vs_rule_err, "vs_rule_rel_rms": vs_rule_rel,
                            "same_as_rule": same,
                        })
                    );
                    if route == 0 {
                        rule = Some(y);
                    }
                }
                rocm_qmm_set(0, 0, 0, 0, 0);
            }
        }
    }
    Ok(())
}
