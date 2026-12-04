// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Octree point sampler (mlx-vlm `mlx_vlm/models/idol/decoder.py`:
//! `systematic_sample`, `OctreeProbabilityFixedlenDecoder`), adapted from
//! speridlabs/idol-sdk (Apache-2.0).
use super::config::OctreeArgs;
use super::layers::{
    Array, F16, F32, Linear, ModulatedCrossBlock, SinusoidalEmbedder, cast, layer_norm, pcd_embed,
    pcd_frequencies_v2, scalar,
};
use anyhow::{Context, Result, ensure};
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

/// Where the sampler's uniform draws come from: MLX's global generator (as
/// upstream), or arrays recorded from a reference run, in draw order.
pub enum Uniforms {
    Global,
    Recorded(std::collections::VecDeque<Array>),
}

impl Uniforms {
    pub fn draw(&mut self, shape: &[i32]) -> Result<Array> {
        match self {
            // SAFETY: a null key selects MLX's global key sequence.
            Self::Global => {
                Ok(unsafe { mx::random_uniform(0.0, 1.0, shape, F32, std::ptr::null()) })
            }
            Self::Recorded(queue) => {
                let value = queue
                    .pop_front()
                    .context("IDOL recorded uniforms ran out")?;
                ensure!(
                    mx::array_shape(&value) == shape,
                    "IDOL recorded uniforms have shape {:?}, the sampler needs {shape:?}",
                    mx::array_shape(&value)
                );
                Ok(cast(&value, F32))
            }
        }
    }
}

/// Split integer `counts [..]` over the bins of `probs [.., K]` with one
/// uniform `offsets [..]` per row: systematic resampling by CDF rounding.
pub fn systematic_sample(probs: &MlxArray, counts: &MlxArray, offsets: &MlxArray) -> Array {
    let probs = mx::maximum(&cast(probs, F32), &scalar(0.0, F32));
    let bins = *mx::array_shape(&probs).last().unwrap_or(&1);
    let total = mx::sum_axis(&probs, -1, true);
    let probs = mx::where_cond(
        &mx::greater(&total, &scalar(0.0, F32)),
        &mx::divide(&probs, &mx::maximum(&total, &scalar(1e-20, F32))),
        &scalar(1.0 / f64::from(bins), F32),
    );
    let cdf = mx::minimum(&mx::cumsum(&probs, -1, false, true), &scalar(1.0, F32));
    let counts = mx::expand_dims(counts, -1);
    let raw = mx::subtract(&mx::multiply(&cdf, &counts), &mx::expand_dims(offsets, -1));
    let raw = mx::add(&mx::floor(&raw), &scalar(1.0, F32));
    let cumulative = mx::astype(
        &mx::clip(&raw, &scalar(0.0, F32), &cast(&counts, F32)),
        mx::dtype::INT32,
    );
    let shape = mx::array_shape(&cumulative);
    let rank = shape.len();
    let mut stop = shape.clone();
    stop[rank - 1] = bins - 1;
    let head = mx::slice(&cumulative, &vec![0; rank], &stop);
    let mut zero_shape = shape.clone();
    zero_shape[rank - 1] = 1;
    let zeros = mx::zeros(&zero_shape, mx::dtype::INT32);
    let edges = mx::concatenate_many(&[&*zeros, &*head, &*counts], -1);
    let mut start = vec![0; rank];
    start[rank - 1] = 1;
    let upper = mx::slice(&edges, &start, &mx::array_shape(&edges));
    stop = mx::array_shape(&edges);
    stop[rank - 1] = bins;
    let lower = mx::slice(&edges, &vec![0; rank], &stop);
    mx::subtract(&upper, &lower)
}

pub struct OctreeDecoder {
    in_proj: Linear,
    pos_freqs: Array,
    input_layer: Linear,
    l_embedder: SinusoidalEmbedder,
    ada_ln: Linear,
    blocks: Vec<ModulatedCrossBlock>,
    out_proj: Linear,
    channels: i32,
}

impl OctreeDecoder {
    pub fn from_weights(w: &WeightMap, a: &OctreeArgs) -> Result<Self> {
        let c = a.model_channels;
        Ok(Self {
            in_proj: Linear::load(w, "in_proj", F32, 3, c, true)?,
            pos_freqs: pcd_frequencies_v2(c, 3, 10),
            input_layer: Linear::load(w, "input_layer", F32, c, c, true)?,
            l_embedder: SinusoidalEmbedder::load(w, "l_embedder", c, 1024.0, true)?,
            ada_ln: Linear::load(w, "adaLN_modulation.1", F32, c, 6 * c, true)?,
            blocks: (0..a.num_blocks)
                .map(|i| {
                    ModulatedCrossBlock::load(
                        w,
                        &format!("blocks.{i}"),
                        c,
                        a.cond_channels,
                        a.num_heads,
                        a.mlp_ratio,
                    )
                })
                .collect::<Result<_>>()?,
            out_proj: Linear::load(w, "out_proj", F32, c, 8, true)?,
            channels: c,
        })
    }

    /// Child logits `[B, N, 8]` for cell centres `x [B, N, 3]` at `level [B]`.
    pub fn forward(&self, x: &MlxArray, level: &MlxArray, cond: &MlxArray) -> Result<Array> {
        let h = mx::add(
            &self.in_proj.forward(x),
            &*pcd_embed(x, &self.pos_freqs, self.channels)?,
        );
        let h = self.input_layer.forward(&h);
        let modulation = cast(
            &self
                .ada_ln
                .forward(&mx::silu(&self.l_embedder.forward(level))),
            F16,
        );
        let (mut out, context) = (cast(&h, F16), cast(cond, F16));
        for block in &self.blocks {
            out = block.forward(&out, &modulation, &context)?;
        }
        Ok(self
            .out_proj
            .forward(&layer_norm(&cast(&out, mx::array_dtype(cond)), 1e-5)))
    }

    /// Distribute `num_points` over an octree of depth `level` and return
    /// points `[1, num_points, 3]` in `[0, 1)`. Variable-length packing runs on
    /// the host once per level; network passes and random draws stay in MLX.
    pub fn sample(
        &self,
        cond: &MlxArray,
        num_points: i32,
        level: u32,
        uniforms: &mut Uniforms,
    ) -> Result<Array> {
        ensure!(
            num_points >= 1 && level >= 1,
            "num_points and level must be positive"
        );
        ensure!(
            mx::array_shape(cond)[0] == 1,
            "decode expects a single object (batch size 1)"
        );
        let mut coords: Vec<[i32; 3]> = vec![[0, 0, 0]];
        let mut counts: Vec<i32> = vec![num_points];
        for depth in 1..=level {
            let cells = coords.len() as i32;
            let flat: Vec<f32> = coords.iter().flatten().map(|&v| v as f32).collect();
            let centers = mx::add(
                &mx::from_slice_f32(&flat, &[1, cells, 3]),
                &scalar(0.5, F32),
            );
            let centers = mx::divide(&centers, &scalar(f64::from(1u32 << (depth - 1)), F32));
            let level_value = mx::full_f32(&[1], (1u32 << depth) as f32, mx::dtype::INT32);
            let logits = self.forward(&centers, &level_value, cond)?;
            let probs = mx::softmax(&logits, -1);
            let counts_array = mx::from_slice_i32(&counts, &[1, cells]);
            let offsets = uniforms.draw(&[1, cells])?;
            let sampled = systematic_sample(&probs, &counts_array, &offsets);
            let sampled = int_values(&sampled)?;
            ensure!(
                sampled.len() == 8 * coords.len(),
                "IDOL octree sampled {} child counts for {} cells",
                sampled.len(),
                coords.len()
            );
            let mut next_coords = Vec::new();
            let mut next_counts = Vec::new();
            for (cell, parent) in coords.iter().enumerate() {
                for child in 0..8 {
                    let n = sampled[cell * 8 + child];
                    if n > 0 {
                        let offset = [child as i32 & 1, (child as i32 >> 1) & 1, child as i32 >> 2];
                        next_coords.push([
                            parent[0] * 2 + offset[0],
                            parent[1] * 2 + offset[1],
                            parent[2] * 2 + offset[2],
                        ]);
                        next_counts.push(n);
                    }
                }
            }
            ensure!(
                next_counts.iter().map(|&n| i64::from(n)).sum::<i64>() == i64::from(num_points),
                "IDOL octree level {depth} lost points"
            );
            coords = next_coords;
            counts = next_counts;
        }
        let mut points = Vec::with_capacity(3 * num_points as usize);
        for (cell, &n) in coords.iter().zip(&counts) {
            for _ in 0..n {
                points.extend(cell.iter().map(|&v| v as f32));
            }
        }
        let points = mx::from_slice_f32(&points, &[1, num_points, 3]);
        let jitter = uniforms.draw(&[1, num_points, 3])?;
        Ok(mx::divide(
            &mx::add(&points, &jitter),
            &scalar(f64::from(1u32 << level), F32),
        ))
    }
}

/// Read an integer array back to the host.
pub(super) fn int_values(x: &MlxArray) -> Result<Vec<i32>> {
    let x = mx::astype(x, mx::dtype::INT32);
    mx::eval(&x);
    let bytes = mx::array_to_raw_bytes(&x);
    ensure!(
        bytes.len().is_multiple_of(4),
        "IDOL integer readback is misaligned"
    );
    Ok(bytes
        .chunks_exact(4)
        .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

#[cfg(test)]
#[path = "octree_tests.rs"]
mod tests;
