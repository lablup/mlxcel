// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! DINOv3 trunk with spatial, joint and cached cross-frame attention
//! (mlx-vlm `encoder.py`: `rotary_embeddings`, `Attention`, `MLP`, `Block`,
//! `CrossFrameCache`, `DINOv3Trunk.encode`).

use std::collections::BTreeSet;

use anyhow::{Result, ensure};
use mlxcel_core::MlxArray;
use mlxcel_core::layers::{LayerNorm, Linear};
use mlxcel_core::weights::WeightMap;

use super::config::{Backbone, PATCH_SIZE, PREFIX_TOKENS};
use super::weights::{self, Array, Conv2d};
use crate::vision::dense::sam3d_body::rope::apply_rope;

/// Upper bound on one attention score block, in values. Queries are split into
/// row chunks above it so a backend that materializes `q @ k^T` (MLX's graph
/// fallback, which CUDA takes for f32) keeps a bounded working set. Softmax is
/// per query row, so the chunks compose to the unchunked result.
pub const MAX_SCORE_VALUES: usize = 1 << 28;

/// Patch-token sine and cosine tables, `[grid_h * grid_w, head_dim]` each.
///
/// Both coordinates are normalized by the longer grid side, as the checkpoint
/// was trained: `(i + 0.5) * 2 / max(gh, gw) - 1`. Periods are
/// `100 ** (arange(head_dim / 4) * 4 / head_dim)`, angles `2 pi coord / period`,
/// laid out as all `y` frequencies then all `x` frequencies, then tiled twice.
/// Arithmetic is f32 in upstream's operation order.
pub fn rotary_tables(height: usize, width: usize, head_dim: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(
        height > 0 && width > 0,
        "Depth Pro 2 RoPE grid must be non-empty"
    );
    ensure!(
        head_dim > 0 && head_dim.is_multiple_of(4),
        "Depth Pro 2 RoPE head_dim must be a positive multiple of four"
    );
    let quarter = head_dim / 4;
    let step = (2.0 / height.max(width) as f64) as f32;
    let exponent_step = (4.0 / head_dim as f64) as f32;
    let periods: Vec<f32> = (0..quarter)
        .map(|index| 100f32.powf(index as f32 * exponent_step))
        .collect();
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let tokens = height
        .checked_mul(width)
        .and_then(|tokens| tokens.checked_mul(head_dim))
        .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 RoPE table size overflowed"))?;
    let (mut sin, mut cos) = (Vec::with_capacity(tokens), Vec::with_capacity(tokens));
    for row in 0..height {
        let y = (row as f32 + 0.5) * step - 1.0;
        for column in 0..width {
            let x = (column as f32 + 0.5) * step - 1.0;
            let angles: Vec<f32> = [y, x]
                .iter()
                .flat_map(|&coord| periods.iter().map(move |&period| two_pi * coord / period))
                .collect();
            for _ in 0..2 {
                sin.extend(angles.iter().map(|angle| angle.sin()));
                cos.extend(angles.iter().map(|angle| angle.cos()));
            }
        }
    }
    Ok((sin, cos))
}

/// Device copies of [`rotary_tables`].
pub struct Rope {
    pub sin: Array,
    pub cos: Array,
    rows: usize,
}

impl Rope {
    pub fn new(height: usize, width: usize, head_dim: usize, frames: usize) -> Result<Self> {
        let (sin, cos) = rotary_tables(height, width, head_dim)?;
        let rows = height * width;
        let shape = [i32::try_from(rows)?, i32::try_from(head_dim)?];
        let (sin, cos) = (
            mlxcel_core::from_slice_f32(&sin, &shape),
            mlxcel_core::from_slice_f32(&cos, &shape),
        );
        if frames == 1 {
            return Ok(Self { sin, cos, rows });
        }
        let frames_i32 = i32::try_from(frames)?;
        Ok(Self {
            sin: mlxcel_core::tile(&sin, &[frames_i32, 1]),
            cos: mlxcel_core::tile(&cos, &[frames_i32, 1]),
            rows: rows * frames,
        })
    }
}

fn shape4(x: &MlxArray) -> [i32; 4] {
    let shape = mlxcel_core::array_shape(x);
    [shape[0], shape[1], shape[2], shape[3]]
}

/// `mx.fast.scaled_dot_product_attention` over `[B, H, N, D]`, split into
/// query-row chunks when one score block would exceed [`MAX_SCORE_VALUES`].
pub fn attention(q: &MlxArray, k: &MlxArray, v: &MlxArray, scale: f32) -> Array {
    attention_with_limit(q, k, v, scale, MAX_SCORE_VALUES)
}

fn attention_with_limit(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    scale: f32,
    limit: usize,
) -> Array {
    let [batch, heads, queries, _] = shape4(q);
    let keys = mlxcel_core::array_shape(k)[2];
    let per_row = (batch as usize) * (heads as usize) * (keys as usize);
    let rows = (limit / per_row.max(1)).max(1);
    let sdpa = |q: &MlxArray| unsafe {
        // SAFETY: a null mask pointer is the documented "no mask" form.
        mlxcel_core::scaled_dot_product_attention(q, k, v, scale, std::ptr::null())
    };
    if rows >= queries as usize {
        return sdpa(q);
    }
    let dims = shape4(q);
    let mut outputs = Vec::new();
    let mut start = 0i32;
    while start < queries {
        let stop = (start + rows as i32).min(queries);
        let chunk = mlxcel_core::slice(q, &[0, 0, start, 0], &[dims[0], dims[1], stop, dims[3]]);
        let out = sdpa(&chunk);
        // Materialize each chunk so at most one score block is live.
        mlxcel_core::eval(&out);
        outputs.push(out);
        start = stop;
    }
    let parts: Vec<&MlxArray> = outputs.iter().map(|out| &**out).collect();
    mlxcel_core::concatenate_many(&parts, 2)
}

pub struct Attention {
    qkv: Linear,
    proj: Linear,
    heads: usize,
    scale: f32,
}

pub struct Qkv {
    pub q: Array,
    pub k: Array,
    pub v: Array,
}

impl Attention {
    fn load(
        weights: &WeightMap,
        prefix: &str,
        dim: usize,
        heads: usize,
        biased: bool,
    ) -> Result<Self> {
        ensure!(
            heads > 0 && dim.is_multiple_of(heads),
            "Depth Pro 2 attention width must divide into heads"
        );
        Ok(Self {
            qkv: weights::linear(weights, &format!("{prefix}.qkv"), dim, 3 * dim, biased)?,
            proj: weights::linear(weights, &format!("{prefix}.proj"), dim, dim, true)?,
            heads,
            // Python evaluates `(dim // heads) ** -0.5` in double precision.
            scale: ((dim / heads) as f64).powf(-0.5) as f32,
        })
    }

    /// `Attention.project`: fused QKV, RoPE on the trailing `rope.rows` tokens.
    pub fn project(&self, x: &MlxArray, rope: Option<&Rope>) -> Result<Qkv> {
        let shape = mlxcel_core::array_shape(x);
        let (batch, tokens) = (shape[0], shape[1]);
        let heads = self.heads as i32;
        let qkv = mlxcel_core::reshape(&self.qkv.forward(x), &[batch, tokens, 3, heads, -1]);
        let qkv = mlxcel_core::transpose_axes(&qkv, &[2, 0, 3, 1, 4]);
        let head_dim = mlxcel_core::array_shape(&qkv)[4];
        let part = |index: i32| {
            let part = mlxcel_core::slice(
                &qkv,
                &[index, 0, 0, 0, 0],
                &[index + 1, batch, heads, tokens, head_dim],
            );
            mlxcel_core::reshape(&part, &[batch, heads, tokens, head_dim])
        };
        let (q, k, v) = (part(0), part(1), part(2));
        let (q, k) = match rope {
            Some(rope) => {
                let prefix = (tokens as usize)
                    .checked_sub(rope.rows)
                    .ok_or_else(|| anyhow::anyhow!("Depth Pro 2 RoPE table exceeds the tokens"))?;
                apply_rope(&q, &k, &rope.sin, &rope.cos, prefix)?
            }
            None => (q, k),
        };
        let dtype = mlxcel_core::array_dtype(&v);
        Ok(Qkv {
            q: mlxcel_core::astype(&q, dtype),
            k: mlxcel_core::astype(&k, dtype),
            v,
        })
    }

    pub fn attend(&self, qkv: &Qkv) -> Array {
        let out = attention(&qkv.q, &qkv.k, &qkv.v, self.scale);
        let [batch, _, tokens, _] = shape4(&out);
        let out = mlxcel_core::transpose_axes(&out, &[0, 2, 1, 3]);
        self.proj
            .forward(&mlxcel_core::reshape(&out, &[batch, tokens, -1]))
    }
}

enum Mlp {
    Gelu {
        fc1: Linear,
        fc2: Linear,
    },
    SwiGlu {
        gate: Linear,
        up: Linear,
        fc2: Linear,
    },
}

impl Mlp {
    fn load(weights: &WeightMap, prefix: &str, dim: usize, gated: bool) -> Result<Self> {
        let hidden = dim * 4;
        let fc2 = weights::linear(weights, &format!("{prefix}.fc2"), hidden, dim, true)?;
        Ok(if gated {
            Self::SwiGlu {
                gate: weights::linear(weights, &format!("{prefix}.fc1_g"), dim, hidden, true)?,
                up: weights::linear(weights, &format!("{prefix}.fc1_x"), dim, hidden, true)?,
                fc2,
            }
        } else {
            Self::Gelu {
                fc1: weights::linear(weights, &format!("{prefix}.fc1"), dim, hidden, true)?,
                fc2,
            }
        })
    }

    fn forward(&self, x: &MlxArray) -> Array {
        match self {
            // `nn.gelu` is the exact erf form, which `mlxcel_core::gelu` is.
            Self::Gelu { fc1, fc2 } => fc2.forward(&mlxcel_core::gelu(&fc1.forward(x))),
            Self::SwiGlu { gate, up, fc2 } => fc2.forward(&mlxcel_core::multiply(
                &mlxcel_core::silu(&gate.forward(x)),
                &up.forward(x),
            )),
        }
    }
}

/// Pre-norm ViT block. DINOv3 blocks (`dinov3=True`) use LayerNorm eps 1e-5,
/// a bias-free QKV and LayerScale; the focal head's blocks use eps 1e-6, a
/// biased QKV and no LayerScale.
pub struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    pub attn: Attention,
    mlp: Mlp,
    gammas: Option<(Array, Array)>,
}

impl Block {
    pub fn load(
        weights: &WeightMap,
        prefix: &str,
        dim: usize,
        heads: usize,
        gated: bool,
        dinov3: bool,
    ) -> Result<Self> {
        let eps = if dinov3 { 1e-5 } else { 1e-6 };
        let gammas = if dinov3 {
            Some((
                weights::exact(weights, &format!("{prefix}.gamma_1"), &[dim])?,
                weights::exact(weights, &format!("{prefix}.gamma_2"), &[dim])?,
            ))
        } else {
            None
        };
        Ok(Self {
            norm1: weights::layer_norm(weights, &format!("{prefix}.norm1"), dim, eps)?,
            norm2: weights::layer_norm(weights, &format!("{prefix}.norm2"), dim, eps)?,
            attn: Attention::load(weights, &format!("{prefix}.attn"), dim, heads, !dinov3)?,
            mlp: Mlp::load(weights, &format!("{prefix}.mlp"), dim, gated)?,
            gammas,
        })
    }

    pub fn project(&self, x: &MlxArray, rope: Option<&Rope>) -> Result<Qkv> {
        self.attn.project(&self.norm1.forward(x), rope)
    }

    pub fn forward(&self, x: &MlxArray, rope: Option<&Rope>) -> Result<Array> {
        let qkv = self.project(x, rope)?;
        Ok(self.finish(x, &qkv))
    }

    pub fn finish(&self, x: &MlxArray, qkv: &Qkv) -> Array {
        let attention = self.attn.attend(qkv);
        let attention = match &self.gammas {
            Some((gamma, _)) => mlxcel_core::multiply(gamma, &attention),
            None => attention,
        };
        let x = mlxcel_core::add(x, &attention);
        let residual = self.mlp.forward(&self.norm2.forward(&x));
        let residual = match &self.gammas {
            Some((_, gamma)) => mlxcel_core::multiply(gamma, &residual),
            None => residual,
        };
        mlxcel_core::add(&x, &residual)
    }
}

/// How cross-frame blocks combine the frames of one `encode` call.
pub enum CrossFrame<'a> {
    /// Multi-frame clips attend jointly; a single frame runs alone.
    Joint,
    /// Every frame runs alone (the focal estimator).
    Independent,
    /// One frame at a time against a ring of earlier frames.
    Cached(&'a mut CrossFrameCache),
}

struct CacheLayer {
    seen: usize,
    prefixes: Vec<Array>,
    keys: Vec<Array>,
    values: Vec<Array>,
}

/// Upstream `CrossFrameCache`: per cross-frame block, a ring of `window`
/// prefixes and patch keys/values. Slots are kept in ring order, which is the
/// order upstream's preallocated buffer holds them in.
pub struct CrossFrameCache {
    window: usize,
    layers: std::collections::BTreeMap<usize, CacheLayer>,
}

impl CrossFrameCache {
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            layers: Default::default(),
        }
    }

    /// Store this frame's prefix and patch K/V, then return the keys and
    /// values of the pooled prefix followed by every cached frame's patches.
    fn update(
        &mut self,
        index: usize,
        block: &Block,
        prefix: Array,
        qkv: &Qkv,
    ) -> Result<(Array, Array)> {
        let window = self.window;
        // The ring grows to `window` slots as frames arrive rather than
        // reserving them up front: `window` comes from the user's options.
        let layer = self.layers.entry(index).or_insert_with(|| CacheLayer {
            seen: 0,
            prefixes: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
        });
        let slot = layer.seen % window;
        let (key, value) = (mlxcel_core::copy(&qkv.k), mlxcel_core::copy(&qkv.v));
        if slot < layer.prefixes.len() {
            layer.prefixes[slot] = prefix;
            layer.keys[slot] = key;
            layer.values[slot] = value;
        } else {
            layer.prefixes.push(prefix);
            layer.keys.push(key);
            layer.values.push(value);
        }
        layer.seen += 1;
        let pooled =
            mlxcel_core::mean_axis(&mlxcel_core::stack_owned(&layer.prefixes, 0), 0, false);
        let pooled = block.project(&pooled, None)?;
        let gather = |pooled: &Array, slots: &[Array]| {
            let mut parts: Vec<&MlxArray> = vec![&**pooled];
            parts.extend(slots.iter().map(|slot| &**slot));
            mlxcel_core::concatenate_many(&parts, 2)
        };
        Ok((
            gather(&pooled.k, &layer.keys),
            gather(&pooled.v, &layer.values),
        ))
    }

    /// Evaluate the ring so later frames do not hold graphs of evicted ones.
    pub fn materialize(&self, output: &MlxArray) {
        let mut arrays: Vec<*const MlxArray> = vec![output as *const MlxArray];
        for layer in self.layers.values() {
            for slots in [&layer.prefixes, &layer.keys, &layer.values] {
                arrays.extend(slots.iter().map(|slot| &**slot as *const MlxArray));
            }
        }
        // SAFETY: every pointer references an array alive for this call.
        unsafe { mlxcel_core::eval_all(&arrays) };
    }
}

pub struct Dinov3Trunk {
    pub backbone: Backbone,
    patch_embed: Conv2d,
    prefix: Array,
    blocks: Vec<Block>,
    taps: BTreeSet<usize>,
    cross_frame_blocks: BTreeSet<usize>,
}

impl Dinov3Trunk {
    pub fn load(
        weights: &WeightMap,
        prefix: &str,
        backbone: Backbone,
        taps: &[usize],
        cross_frame_blocks: &[usize],
    ) -> Result<Self> {
        let dim = backbone.dim;
        let cls = weights::exact(weights, &format!("{prefix}.cls_token"), &[1, 1, dim])?;
        let reg = weights::exact(
            weights,
            &format!("{prefix}.reg_token"),
            &[1, PREFIX_TOKENS - 1, dim],
        )?;
        let blocks = (0..backbone.depth)
            .map(|index| {
                Block::load(
                    weights,
                    &format!("{prefix}.blocks.{index}"),
                    dim,
                    backbone.heads,
                    backbone.gated,
                    true,
                )
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            backbone,
            patch_embed: Conv2d::load(
                weights,
                &format!("{prefix}.patch_embed.proj"),
                3,
                dim,
                PATCH_SIZE,
                PATCH_SIZE as i32,
                0,
                true,
            )?,
            prefix: mlxcel_core::concatenate(&cls, &reg, 1),
            blocks,
            taps: taps.iter().copied().collect(),
            cross_frame_blocks: cross_frame_blocks.iter().copied().collect(),
        })
    }

    /// `DINOv3Trunk.encode`: the full token sequence after every tap block,
    /// and the patch grid. `x` is `[T, H, W, 3]` with `H` and `W` multiples of
    /// the patch size.
    pub fn encode(
        &self,
        x: &MlxArray,
        mut mode: CrossFrame<'_>,
    ) -> Result<(Vec<Array>, (usize, usize))> {
        let dtype = mlxcel_core::array_dtype(&self.prefix);
        let patches = self.patch_embed.forward(&mlxcel_core::astype(x, dtype));
        let [frames, grid_h, grid_w, dim] = shape4(&patches);
        let (count, grid) = (grid_h * grid_w, (grid_h as usize, grid_w as usize));
        ensure!(
            !matches!(mode, CrossFrame::Cached(_)) || frames == 1,
            "Cached Depth Pro 2 inference takes one frame at a time"
        );
        let prefix = mlxcel_core::broadcast_to(&self.prefix, &[frames, PREFIX_TOKENS as i32, dim]);
        let mut tokens = mlxcel_core::concatenate(
            &prefix,
            &mlxcel_core::reshape(&patches, &[frames, count, dim]),
            1,
        );
        let head_dim = self.backbone.head_dim();
        let rope = Rope::new(grid.0, grid.1, head_dim, 1)?;
        let joint = matches!(mode, CrossFrame::Joint) && frames > 1;
        let joint_rope = joint
            .then(|| Rope::new(grid.0, grid.1, head_dim, frames as usize))
            .transpose()?;
        let last_tap = self.taps.iter().next_back().copied().unwrap_or(0);
        let total = PREFIX_TOKENS as i32 + count;
        let mut features = Vec::with_capacity(self.taps.len());
        // Blocks after the last tap cannot reach any output, so they are skipped.
        for (index, block) in self.blocks.iter().enumerate().take(last_tap + 1) {
            if !self.cross_frame_blocks.contains(&index) {
                tokens = block.forward(&tokens, Some(&rope))?;
            } else {
                let prefix =
                    mlxcel_core::slice(&tokens, &[0, 0, 0], &[frames, PREFIX_TOKENS as i32, dim]);
                let patches = mlxcel_core::slice(
                    &tokens,
                    &[0, PREFIX_TOKENS as i32, 0],
                    &[frames, total, dim],
                );
                let patches = match &mut mode {
                    CrossFrame::Cached(cache) => {
                        let qkv = block.project(&patches, Some(&rope))?;
                        let (k, v) =
                            cache.update(index, block, mlxcel_core::copy(&prefix), &qkv)?;
                        block.finish(&patches, &Qkv { q: qkv.q, k, v })
                    }
                    _ if !joint => {
                        let out = block.forward(&tokens, Some(&rope))?;
                        mlxcel_core::slice(
                            &out,
                            &[0, PREFIX_TOKENS as i32, 0],
                            &[frames, total, dim],
                        )
                    }
                    _ => {
                        let pooled = mlxcel_core::mean_axis(&prefix, 0, true);
                        let sequence = mlxcel_core::concatenate(
                            &pooled,
                            &mlxcel_core::reshape(&patches, &[1, frames * count, dim]),
                            1,
                        );
                        let out = block.forward(&sequence, joint_rope.as_ref())?;
                        let out = mlxcel_core::slice(
                            &out,
                            &[0, PREFIX_TOKENS as i32, 0],
                            &[1, PREFIX_TOKENS as i32 + frames * count, dim],
                        );
                        mlxcel_core::reshape(&out, &[frames, count, dim])
                    }
                };
                // Cross-frame blocks leave every frame's prefix untouched.
                tokens = mlxcel_core::concatenate(&prefix, &patches, 1);
            }
            if self.taps.contains(&index) {
                features.push(mlxcel_core::copy(&tokens));
            }
        }
        Ok((features, grid))
    }
}

#[cfg(test)]
#[path = "trunk_tests.rs"]
mod tests;
