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

//! Dense Gemma 4 31B sliding attention probe. Pass the immutable first
//! safetensors shard of the NVIDIA NVFP4 checkpoint. See #3985.
//!
//! CSV columns are enabled, minimum rows, batch, length, padding, Q row
//! stride, mismatch bitmask (Q=1, K=2, V=4), sample index and elapsed µs.
//! Mismatches are data. Continue the sweep to localize affected shapes.

use mlxcel_core::{
    self as mx, MlxArray, UniquePtr,
    layers::{FusedQKVLinear, Linear},
    weights::WeightMap,
};
use std::{fs::File, time::Instant};

type Planes = [UniquePtr<MlxArray>; 3];

const H: i32 = 5376;

fn ready(y: &Planes) {
    let ptrs = y.each_ref().map(|p| &**p as *const MlxArray);
    // SAFETY: y owns all three arrays until evaluation finishes.
    unsafe { mx::eval_all(&ptrs) };
    mx::synchronize_default();
}

fn bytes(x: &MlxArray) -> Vec<u8> {
    let c = mx::contiguous(x, false);
    mx::eval(&c);
    mx::array_to_raw_bytes(&c)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let file = File::open(std::env::args().nth(1).ok_or("expected first shard")?)?;
    // SAFETY: the input checkpoint must remain immutable during this run.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let tensors = safetensors::SafeTensors::deserialize(&map)?;
    let enabled = match std::env::var("MLXCEL_GEMMA4_FUSED_QKV")?.as_str() {
        "1" => true,
        "0" => false,
        _ => return Err("set fusion to 0 or 1".into()),
    };
    let min: i64 = std::env::var("MLXCEL_GEMMA4_FUSED_QKV_MIN_ROWS")?.parse()?;
    mx::set_default_device(true);
    let start = Instant::now();
    let mut weights = WeightMap::new();
    let prefix = [
        "model.language_model.layers.0.self_attn",
        "language_model.model.layers.0.self_attn",
    ]
    .into_iter()
    .find(|prefix| tensors.tensor(&format!("{prefix}.q_proj.weight")).is_ok())
    .ok_or("missing layer 0 attention")?;
    let names = ["q", "k", "v"].map(|p| format!("{prefix}.{p}_proj"));
    for (name, out) in names.iter().zip([8192, 4096, 4096]) {
        let key = format!("{name}.weight");
        let t = tensors.tensor(&key)?;
        if t.dtype() != safetensors::Dtype::BF16
            || t.shape() != [out as usize, H as usize]
            || [
                "bias",
                "scales",
                "biases",
                "global_scale",
                "weight_scale",
                "weight_scale_2",
            ]
            .iter()
            .any(|suffix| tensors.tensor(&format!("{name}.{suffix}")).is_ok())
        {
            return Err(format!("expected dense BF16 {key} without scales or bias").into());
        }
        let w = mx::from_bytes_f16(t.data(), &[out, H], true);
        mx::eval(&w);
        weights.insert(key, w);
    }
    let planes = names
        .iter()
        .map(|name| Linear::from_weights(&weights, name))
        .collect::<Result<Vec<_>, _>>()?;
    mx::synchronize_default();
    let load = start.elapsed().as_micros();
    let before = mx::get_active_memory();
    let start = Instant::now();
    let packed = if enabled {
        Some(FusedQKVLinear::from_weights_separate(
            &weights, prefix, 64, 4, 32, 16, 256,
        )?)
    } else {
        None
    };
    if let Some(proj) = &packed {
        let dense = proj
            .qkv_proj
            .fused()
            .and_then(|lin| lin.regular_weight())
            .ok_or("expected one dense packed weight")?;
        mx::eval(&dense.weight);
    }
    mx::synchronize_default();
    eprintln!(
        "enabled={enabled} min={min} load_us={load} construct_us={} active_delta={} (reference retained)",
        start.elapsed().as_micros(),
        mx::get_active_memory() as i64 - before as i64
    );
    for (b, l, pad) in [
        (1, 1, 0),
        (2, 1, 0),
        (4, 1, 0),
        (8, 1, 0),
        (15, 1, 0),
        (16, 1, 0),
        (17, 1, 0),
        (32, 1, 0),
        (64, 1, 0),
        (1, 16, 0),
        (1, 32, 0),
        (1, 64, 0),
        (1, 128, 0),
        (4, 4, 8),
    ] {
        let data: Vec<_> = (0..b * l * (H + pad))
            .map(|i| ((i * 37 % 251) - 125) as f32 / 128.)
            .collect();
        let x = mx::astype(
            &mx::from_slice_f32(&data, &[b, l, H + pad]),
            mx::dtype::BFLOAT16,
        );
        let x = mx::slice(&x, &[0, 0, 0], &[b, l, H]);
        mx::eval(&x);
        let separate = || std::array::from_fn(|i| planes[i].forward(&x));
        let run = || match &packed {
            None => separate(),
            Some(proj) => {
                let (q, k, v) = proj.forward_rows(&x, min);
                [q, k, v]
            }
        };
        // Warm both paths. Keep contiguous copies and host reads outside timing.
        let reference = separate();
        ready(&reference);
        let warm = run();
        ready(&warm);
        let mut mismatches = 0;
        for (i, (a, r)) in warm.iter().zip(reference.iter()).enumerate() {
            assert_eq!(mx::array_shape(a), mx::array_shape(r));
            if bytes(a) != bytes(r) {
                mismatches |= 1 << i;
            }
        }
        let stride = mx::array_strides(&warm[0])[usize::from(l > 1)];
        for sample in 0..5 {
            let t = Instant::now();
            let y = run();
            ready(&y);
            println!(
                "{},{min},{b},{l},{pad},{stride},{mismatches},{sample},{}",
                u8::from(enabled),
                t.elapsed().as_micros()
            );
        }
    }
    eprintln!("peak_bytes={}", mx::get_peak_memory());
    Ok(())
}
