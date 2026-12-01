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
// Adapted from mlx-vlm's LFM3-Audio (`lfm3_audio/depth.py`), MIT project;
// see NOTICE.

//! The bidirectional LFM3 depth decoder that turns one backbone hidden state
//! into a speech frame of 12 codebook codes, plus the frame embedding and
//! end-of-speech helpers the slot loop shares.

use super::config::Lfm3AudioConfig;
use crate::models::lfm3::{Lfm3Args, Lfm3Model};
use mlxcel_core::layers::{Embedding, Linear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

fn get(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Missing LFM3-Audio weight: {name}"))
}

/// RMSNorm that scales by the weight in f32 and rounds once, as the trained
/// per-codebook heads do.
struct HeadRmsNorm {
    weight: UniquePtr<MlxArray>,
    eps: f32,
}

impl HeadRmsNorm {
    fn from_weights(weights: &WeightMap, name: &str, eps: f32) -> Result<Self, String> {
        let weight = get(weights, name)?;
        Ok(Self {
            weight: mlxcel_core::astype(&weight, mlxcel_core::dtype::FLOAT32),
            eps,
        })
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let dtype = mlxcel_core::array_dtype(x);
        let wide = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let y = mlxcel_core::fast_rms_norm(&wide, &self.weight, self.eps);
        mlxcel_core::astype(&y, dtype)
    }
}

/// One codebook's input embedding and tied output head.
struct CodebookEmbedding {
    embedding: Embedding,
    norm: HeadRmsNorm,
}

impl CodebookEmbedding {
    fn from_weights(weights: &WeightMap, prefix: &str, eps: f32) -> Result<Self, String> {
        Ok(Self {
            embedding: Embedding::from_weights(weights, &format!("{prefix}.embedding"))?,
            norm: HeadRmsNorm::from_weights(
                weights,
                &format!("{prefix}.embedding_norm.weight"),
                eps,
            )?,
        })
    }

    fn logits(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        self.embedding.as_linear(&self.norm.forward(x))
    }
}

/// The depth decoder: `depth_linear` projects the backbone hidden state to 12
/// slots, and a small bidirectional LFM3 trunk mixes the revealed codebook
/// embeddings before each per-codebook head.
pub struct DepthDecoder {
    num_codebooks: usize,
    hidden: i32,
    depth_linear: Linear,
    mask_embedding: UniquePtr<MlxArray>,
    model: Lfm3Model,
    depth_embeddings: Vec<CodebookEmbedding>,
    /// Additive all-zero mask: full bidirectional attention over the 12 slots.
    bidirectional_mask: UniquePtr<MlxArray>,
}

impl DepthDecoder {
    pub fn from_weights(
        weights: &WeightMap,
        config: &Lfm3AudioConfig,
        depth_args: Lfm3Args,
    ) -> Result<Self, String> {
        let hidden = depth_args.hidden_size();
        let eps = depth_args.norm_eps();
        let num_codebooks = config.codebooks;
        let depth_linear = Linear::from_weights(weights, "depth_decoder.depth_linear")?;
        let mask_embedding = get(weights, "depth_decoder.mask_embedding")?;
        let depth_embeddings = (0..num_codebooks)
            .map(|k| {
                CodebookEmbedding::from_weights(
                    weights,
                    &format!("depth_decoder.depth_embeddings.{k}"),
                    eps,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let model = Lfm3Model::from_hidden_weights(depth_args, depth_trunk_weights(weights))?;
        let bidirectional_mask = mlxcel_core::zeros(
            &[num_codebooks as i32, num_codebooks as i32],
            mlxcel_core::dtype::FLOAT32,
        );
        Ok(Self {
            num_codebooks,
            hidden,
            depth_linear,
            mask_embedding,
            model,
            depth_embeddings,
            bidirectional_mask,
        })
    }

    pub fn num_codebooks(&self) -> usize {
        self.num_codebooks
    }

    /// `hidden` `[B, backbone_hidden]`, `codes` `[B, K]`, `masked` `[B, K]`
    /// (true = still hidden) -> logits `[B, K, codebook_size]`.
    pub fn forward(
        &self,
        hidden: &MlxArray,
        codes: &MlxArray,
        masked: &MlxArray,
    ) -> UniquePtr<MlxArray> {
        let batch = mlxcel_core::array_shape(hidden)
            .iter()
            .take(mlxcel_core::array_shape(hidden).len() - 1)
            .product::<i32>();
        let k = self.num_codebooks as i32;
        // (B, backbone_hidden) -> (B, K, depth_hidden)
        let dtype = mlxcel_core::array_dtype(&self.depth_linear.weight);
        let x = self
            .depth_linear
            .forward(&mlxcel_core::astype(hidden, dtype));
        let x = mlxcel_core::reshape(&x, &[batch, k, self.hidden]);

        let mut embed_ptr: Option<UniquePtr<MlxArray>> = None;
        for (slot, embedding) in self.depth_embeddings.iter().enumerate() {
            let column = mlxcel_core::slice(codes, &[0, slot as i32], &[batch, slot as i32 + 1]);
            let column = mlxcel_core::reshape(&column, &[batch]);
            let value = embedding.embedding.forward(&column);
            let value = mlxcel_core::reshape(&value, &[batch, 1, self.hidden]);
            embed_ptr = Some(match embed_ptr {
                None => value,
                Some(acc) => mlxcel_core::concatenate(&acc, &value, 1),
            });
        }
        let embeds = embed_ptr.expect("at least one codebook");
        let mask_embedding =
            mlxcel_core::astype(&self.mask_embedding, mlxcel_core::array_dtype(&embeds));
        let masked = mlxcel_core::reshape(masked, &[batch, k, 1]);
        let embeds = mlxcel_core::where_cond(&masked, &mask_embedding, &embeds);
        let x = mlxcel_core::add(&x, &embeds);

        let x = self
            .model
            .forward_hidden_only(&x, Some(&self.bidirectional_mask));
        let mut logits: Option<UniquePtr<MlxArray>> = None;
        for (slot, embedding) in self.depth_embeddings.iter().enumerate() {
            let row = mlxcel_core::slice(
                &x,
                &[0, slot as i32, 0],
                &[batch, slot as i32 + 1, self.hidden],
            );
            let row = mlxcel_core::reshape(&row, &[batch, self.hidden]);
            let value = embedding.logits(&row);
            let value = mlxcel_core::reshape(&value, &[batch, 1, -1]);
            logits = Some(match logits {
                None => value,
                Some(acc) => mlxcel_core::concatenate(&acc, &value, 1),
            });
        }
        logits.expect("at least one codebook")
    }
}

/// Rename `depth_decoder.model.*` into the `model.*` layout `Lfm3Model`
/// expects. The `to_logits` copies of the tied heads are dropped there.
pub fn depth_trunk_weights(weights: &WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (key, value) in weights {
        if key.contains(".to_logits.") {
            continue;
        }
        if let Some(rest) = key.strip_prefix("depth_decoder.model.") {
            out.insert(format!("model.{rest}"), mlxcel_core::copy(value));
        }
    }
    out
}

/// A frame with any end-of-speech code becomes all end-of-speech codes.
pub fn normalize_eos(mut codes: [i32; 12], eos_code: i32) -> [i32; 12] {
    if codes.contains(&eos_code) {
        codes = [eos_code; 12];
    }
    codes
}

/// Sum of each frame's per-codebook embeddings: `codes [..., K] -> [..., D]`.
pub fn embed_frames(table: &Embedding, codes: &MlxArray) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(codes);
    let k = *shape.last().expect("codes has at least one axis");
    let rows = codebook_table_rows(table);
    if k <= 0 || rows % k != 0 {
        // A shared table whose row count is not a multiple of the codebook
        // count cannot be offset per codebook.
        return table.forward(codes);
    }
    let step = rows / k;
    let offsets = mlxcel_core::arange_i32(0, k * step, step);
    let indices = mlxcel_core::add(codes, &offsets);
    let embedded = table.forward(&indices);
    mlxcel_core::sum_axis(&embedded, -2, false)
}

fn codebook_table_rows(table: &Embedding) -> i32 {
    mlxcel_core::array_shape(&table.weight)[0]
}

#[cfg(test)]
#[path = "depth_tests.rs"]
mod depth_tests;
