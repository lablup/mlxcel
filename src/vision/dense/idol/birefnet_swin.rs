// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0
//! Swin-L backbone of IDOL's BiRefNet (mlx-vlm `mlx_vlm/models/idol/birefnet.py`:
//! `_SwinLarge` and its blocks), adapted from speridlabs/idol-sdk (Apache-2.0).
//! NHWC, f32.
use super::deform_conv::Conv2d;
use super::layers::{Array, F32, LayerNorm32, Linear, shaped};
use anyhow::Result;
use mlxcel_core::{self as mx, MlxArray, weights::WeightMap};

const WINDOW: i32 = 12;
const EMBED: i32 = 192;
const DEPTHS: [usize; 4] = [2, 2, 18, 2];

fn norm(w: &WeightMap, prefix: &str, channels: i32) -> Result<LayerNorm32> {
    LayerNorm32::load(w, prefix, channels, 1e-5)
}

/// Relative position index of a `size x size` window, row-major pairs.
fn relative_position_index(size: i32) -> Vec<i32> {
    let n = (size * size) as usize;
    let mut index = Vec::with_capacity(n * n);
    for a in 0..n as i32 {
        for b in 0..n as i32 {
            let dy = a / size - b / size + size - 1;
            let dx = a % size - b % size + size - 1;
            index.push(dy * (2 * size - 1) + dx);
        }
    }
    index
}

struct WindowAttention {
    table: Array,
    index: Array,
    qkv: Linear,
    proj: Linear,
    heads: i32,
}

impl WindowAttention {
    fn load(w: &WeightMap, prefix: &str, dim: i32, heads: i32) -> Result<Self> {
        let n = WINDOW * WINDOW;
        Ok(Self {
            table: shaped(
                w,
                &format!("{prefix}.relative_position_bias_table"),
                F32,
                &[(2 * WINDOW - 1) * (2 * WINDOW - 1), heads],
            )?,
            index: mx::from_slice_i32(&relative_position_index(WINDOW), &[n * n]),
            qkv: Linear::load(w, &format!("{prefix}.qkv"), F32, dim, 3 * dim, true)?,
            proj: Linear::load(w, &format!("{prefix}.proj"), F32, dim, dim, true)?,
            heads,
        })
    }

    fn forward(&self, x: &MlxArray, mask: Option<&MlxArray>) -> Array {
        let s = mx::array_shape(x);
        let (b, n, c) = (s[0], s[1], s[2]);
        let qkv = mx::reshape(&self.qkv.forward(x), &[b, n, 3, self.heads, -1]);
        let qkv = mx::transpose_axes(&qkv, &[2, 0, 3, 1, 4]);
        let part = |i: i32| {
            mx::squeeze_axis(
                &mx::slice(
                    &qkv,
                    &[i, 0, 0, 0, 0],
                    &[i + 1, b, self.heads, n, c / self.heads],
                ),
                0,
            )
        };
        let bias = mx::take(&self.table, &self.index, 0);
        let bias = mx::transpose_axes(&mx::reshape(&bias, &[n, n, self.heads]), &[2, 0, 1]);
        let bias = match mask {
            Some(mask) => {
                let windows = mx::array_shape(mask)[0];
                let bias = mx::add(
                    &mx::reshape(&bias, &[1, 1, self.heads, n, n]),
                    &mx::reshape(mask, &[1, windows, 1, n, n]),
                );
                let bias = mx::broadcast_to(&bias, &[b / windows, windows, self.heads, n, n]);
                mx::reshape(&bias, &[b, self.heads, n, n])
            }
            None => bias,
        };
        let scale = (f64::from(c / self.heads)).powf(-0.5) as f32;
        // SAFETY: q, k, v are BHND views of `qkv`; the additive bias is live.
        let h = unsafe {
            mx::fast_scaled_dot_product_attention(&part(0), &part(1), &part(2), scale, &*bias)
        };
        let h = mx::reshape(&mx::transpose_axes(&h, &[0, 2, 1, 3]), &[b, n, c]);
        self.proj.forward(&h)
    }
}

fn window_partition(x: &MlxArray) -> Array {
    let s = mx::array_shape(x);
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    let x = mx::reshape(x, &[b, h / WINDOW, WINDOW, w / WINDOW, WINDOW, c]);
    let x = mx::transpose_axes(&x, &[0, 1, 3, 2, 4, 5]);
    mx::reshape(&x, &[-1, WINDOW, WINDOW, c])
}

fn window_reverse(x: &MlxArray, h: i32, w: i32) -> Array {
    let c = *mx::array_shape(x).last().unwrap_or(&0);
    let x = mx::reshape(x, &[-1, h / WINDOW, w / WINDOW, WINDOW, WINDOW, c]);
    let x = mx::transpose_axes(&x, &[0, 1, 3, 2, 4, 5]);
    mx::reshape(&x, &[-1, h, w, c])
}

fn roll2(x: &MlxArray, shift: i32) -> Array {
    mx::roll(&mx::roll(x, shift, 1), shift, 2)
}

struct SwinBlock {
    norm1: LayerNorm32,
    norm2: LayerNorm32,
    attn: WindowAttention,
    fc1: Linear,
    fc2: Linear,
    shift: i32,
}

impl SwinBlock {
    fn load(w: &WeightMap, prefix: &str, dim: i32, heads: i32, shift: i32) -> Result<Self> {
        Ok(Self {
            norm1: norm(w, &format!("{prefix}.norm1"), dim)?,
            norm2: norm(w, &format!("{prefix}.norm2"), dim)?,
            attn: WindowAttention::load(w, &format!("{prefix}.attn"), dim, heads)?,
            fc1: Linear::load(w, &format!("{prefix}.mlp.fc1"), F32, dim, 4 * dim, true)?,
            fc2: Linear::load(w, &format!("{prefix}.mlp.fc2"), F32, 4 * dim, dim, true)?,
            shift,
        })
    }

    fn forward(&self, x: &MlxArray, mask: &MlxArray) -> Array {
        let s = mx::array_shape(x);
        let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
        let pad_h = (WINDOW - h % WINDOW) % WINDOW;
        let pad_w = (WINDOW - w % WINDOW) % WINDOW;
        let mut y = mx::pad(
            &self.norm1.forward(x),
            &[0, 0, 0, pad_h, 0, pad_w, 0, 0],
            0.0,
        );
        let (hp, wp) = (h + pad_h, w + pad_w);
        if self.shift != 0 {
            y = roll2(&y, -self.shift);
        }
        let windows = mx::reshape(&window_partition(&y), &[-1, WINDOW * WINDOW, c]);
        let attended = self
            .attn
            .forward(&windows, (self.shift != 0).then_some(mask));
        let mut y = window_reverse(&mx::reshape(&attended, &[-1, WINDOW, WINDOW, c]), hp, wp);
        if self.shift != 0 {
            y = roll2(&y, self.shift);
        }
        let x = mx::add(x, &mx::slice(&y, &[0, 0, 0, 0], &[b, h, w, c]));
        let mlp = self
            .fc2
            .forward(&mx::gelu(&self.fc1.forward(&self.norm2.forward(&x))));
        mx::add(&x, &mlp)
    }
}

/// Shifted-window attention mask `[windows, n, n]` for a padded `hp x wp` grid.
fn shift_mask(hp: i32, wp: i32) -> Array {
    let (s, shift) = (WINDOW, WINDOW / 2);
    let region = |i: i32, size: i32| {
        if i < size - s {
            0
        } else if i < size - shift {
            1
        } else {
            2
        }
    };
    let mut labels = vec![0f32; (hp * wp) as usize];
    for y in 0..hp {
        for x in 0..wp {
            labels[(y * wp + x) as usize] = (3 * region(y, hp) + region(x, wp)) as f32;
        }
    }
    let windows = window_partition(&mx::from_slice_f32(&labels, &[1, hp, wp, 1]));
    let windows = mx::reshape(&windows, &[-1, s * s]);
    let same = mx::equal(&mx::expand_dims(&windows, 2), &mx::expand_dims(&windows, 1));
    mx::where_cond(
        &same,
        &mx::full_f32(&[], 0.0, F32),
        &mx::full_f32(&[], -100.0, F32),
    )
}

struct PatchMerging {
    norm: LayerNorm32,
    reduction: Linear,
}

impl PatchMerging {
    fn forward(&self, x: &MlxArray) -> Array {
        let s = mx::array_shape(x);
        let x = mx::pad(x, &[0, 0, 0, s[1] % 2, 0, s[2] % 2, 0, 0], 0.0);
        let s = mx::array_shape(&x);
        let (b, h, w, c) = (s[0], s[1] / 2, s[2] / 2, s[3]);
        // Channel order x[0::2, 0::2], x[1::2, 0::2], x[0::2, 1::2], x[1::2, 1::2].
        let x = mx::reshape(&x, &[b, h, 2, w, 2, c]);
        let x = mx::transpose_axes(&x, &[0, 1, 3, 4, 2, 5]);
        let x = mx::reshape(&x, &[b, h, w, 4 * c]);
        self.reduction.forward(&self.norm.forward(&x))
    }
}

struct Stage {
    blocks: Vec<SwinBlock>,
    downsample: Option<PatchMerging>,
}

pub(super) struct SwinLarge {
    patch_embed: Conv2d,
    patch_norm: LayerNorm32,
    stages: Vec<Stage>,
    norms: Vec<LayerNorm32>,
}

impl SwinLarge {
    pub(super) fn load(w: &WeightMap) -> Result<Self> {
        let mut stages = Vec::with_capacity(DEPTHS.len());
        let mut norms = Vec::with_capacity(DEPTHS.len());
        for (i, &depth) in DEPTHS.iter().enumerate() {
            let dim = EMBED << i;
            let heads = 6 << i;
            let prefix = format!("bb.layers.{i}");
            let blocks = (0..depth)
                .map(|j| {
                    let shift = if j % 2 == 1 { WINDOW / 2 } else { 0 };
                    SwinBlock::load(w, &format!("{prefix}.blocks.{j}"), dim, heads, shift)
                })
                .collect::<Result<_>>()?;
            let downsample = (i < 3)
                .then(|| -> Result<PatchMerging> {
                    Ok(PatchMerging {
                        norm: norm(w, &format!("{prefix}.downsample.norm"), 4 * dim)?,
                        reduction: Linear::load(
                            w,
                            &format!("{prefix}.downsample.reduction"),
                            F32,
                            4 * dim,
                            2 * dim,
                            false,
                        )?,
                    })
                })
                .transpose()?;
            stages.push(Stage { blocks, downsample });
            norms.push(norm(w, &format!("bb.norm{i}"), dim)?);
        }
        Ok(Self {
            patch_embed: Conv2d::load(w, "bb.patch_embed.proj", 3, EMBED, 4, 4, 0, true)?,
            patch_norm: norm(w, "bb.patch_embed.norm", EMBED)?,
            stages,
            norms,
        })
    }

    /// The four normalized stage outputs at strides 4, 8, 16 and 32.
    pub(super) fn forward(&self, x: &MlxArray) -> Result<Vec<Array>> {
        let mut x = self.patch_norm.forward(&*self.patch_embed.forward(x)?);
        let mut outputs = Vec::with_capacity(self.stages.len());
        for (stage, norm) in self.stages.iter().zip(&self.norms) {
            let s = mx::array_shape(&x);
            let hp = (s[1] + WINDOW - 1) / WINDOW * WINDOW;
            let wp = (s[2] + WINDOW - 1) / WINDOW * WINDOW;
            let mask = shift_mask(hp, wp);
            let mut out = mx::copy(&x);
            for block in &stage.blocks {
                out = block.forward(&out, &mask);
            }
            x = match &stage.downsample {
                Some(merge) => merge.forward(&out),
                None => mx::copy(&out),
            };
            let normed = norm.forward(&out);
            mx::eval(&x);
            mx::eval(&normed);
            outputs.push(normed);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_position_index_matches_swin_layout() {
        // For a 2x2 window the index is (dy + 1) * 3 + (dx + 1) with
        // dy, dx = query - key coordinates.
        let size = 2;
        let n = (size * size) as usize;
        let mut expected = Vec::new();
        for a in 0..n as i32 {
            for b in 0..n as i32 {
                expected.push((a / 2 - b / 2 + 1) * 3 + (a % 2 - b % 2 + 1));
            }
        }
        assert_eq!(relative_position_index(size), expected);
        let full = relative_position_index(WINDOW);
        assert_eq!(full.len(), 144 * 144);
        assert_eq!(full[0], (WINDOW - 1) * (2 * WINDOW - 1) + WINDOW - 1);
        assert_eq!(*full.iter().max().unwrap(), (2 * WINDOW - 1).pow(2) - 1);
        assert_eq!(*full.iter().min().unwrap(), 0);
    }
}
