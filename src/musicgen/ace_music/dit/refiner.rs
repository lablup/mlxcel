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

//! The refiner: a small cross-attention on the last layers of the backbone.
//!
//! Each of the last [`REFINED_LAYERS`] layers stores 16 key and value vectors
//! and a scale. Audio positions read them with the query their mixer already
//! computed, and the result is added to the mixer output before the residual.
//! Upstream reports that audio is wrong without it, so an incomplete set does
//! not load.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use crate::models::qwen3_5::Qwen35Config;
use crate::models::qwen3_5_sequence_tower::MixerOutput;

/// Layers that carry a refiner, counted from the end of the backbone.
pub(super) const REFINED_LAYERS: usize = 6;
/// Key and value vectors per layer.
const SLOTS: i32 = 16;
const FIELDS: [&str; 3] = ["refiner_key", "refiner_value", "refiner_scale"];

/// Why a checkpoint's refiner was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum RefinerError {
    #[error(
        "the DiT weights have no refiner (backbone layers {first}-{last}), and audio is wrong \
         without it; download the DiT weights again"
    )]
    Missing { first: usize, last: usize },
    #[error("the DiT refiner is incomplete: missing tensor {0}")]
    Incomplete(String),
    #[error("unexpected refiner tensor {0}")]
    Unexpected(String),
    #[error("refiner tensor {name} has shape {found:?}, expected {expected:?}")]
    Shape {
        name: String,
        found: Vec<i32>,
        expected: Vec<i32>,
    },
    #[error("refiner tensor {name} must be stored as {expected}")]
    Dtype {
        name: String,
        expected: &'static str,
    },
}

struct RefinedLayer {
    /// `[1, heads, 16, head_dim]`
    key: UniquePtr<MlxArray>,
    value: UniquePtr<MlxArray>,
    scale: UniquePtr<MlxArray>,
}

pub(super) struct Refiner {
    first: usize,
    layers: Vec<RefinedLayer>,
}

fn is_refiner_tensor(name: &str) -> bool {
    name.rsplit('.').next().is_some_and(|f| FIELDS.contains(&f))
}

impl Refiner {
    /// Take the refiner out of `weights`, checking names, shapes and dtypes
    /// without reading any tensor. `prefix` is the backbone's `...layers.`.
    ///
    /// A refiner tensor anywhere else in the checkpoint (the text encoders, an
    /// earlier layer) is an error too.
    pub fn take(
        weights: &mut WeightMap,
        prefix: &str,
        config: &Qwen35Config,
    ) -> Result<Self, RefinerError> {
        let count = config.num_hidden_layers;
        let first = count.saturating_sub(REFINED_LAYERS);
        let hidden = config.hidden_size as i32;
        let expected: Vec<String> = (first..count)
            .flat_map(|i| FIELDS.map(|field| format!("{prefix}{i}.{field}")))
            .collect();

        let mut found: Vec<&String> = weights.keys().filter(|k| is_refiner_tensor(k)).collect();
        found.sort();
        if let Some(name) = found.iter().find(|name| !expected.contains(name)) {
            return Err(RefinerError::Unexpected((*name).clone()));
        }
        if found.is_empty() {
            return Err(RefinerError::Missing {
                first,
                last: count.saturating_sub(1),
            });
        }

        let mut tensor = |index: usize, field: &str, shape: &[i32], dt: i32, dt_name| {
            let name = format!("{prefix}{index}.{field}");
            let Some(value) = weights.remove(&name) else {
                return Err(RefinerError::Incomplete(name));
            };
            let found = mlxcel_core::array_shape(&value);
            if found != shape {
                return Err(RefinerError::Shape {
                    name,
                    found,
                    expected: shape.to_vec(),
                });
            }
            if mlxcel_core::array_dtype(&value) != dt {
                return Err(RefinerError::Dtype {
                    name,
                    expected: dt_name,
                });
            }
            Ok(value)
        };
        let layers = (first..count)
            .map(|index| {
                let heads = if config.is_linear_layer(index) {
                    config.linear_num_key_heads
                } else {
                    config.num_attention_heads
                } as i32;
                let by_head = |x: UniquePtr<MlxArray>| {
                    let x = mlxcel_core::reshape(&x, &[1, SLOTS, heads, hidden / heads]);
                    mlxcel_core::transpose_axes(&x, &[0, 2, 1, 3])
                };
                let matrix = [SLOTS, hidden];
                let key = tensor(index, FIELDS[0], &matrix, dtype::BFLOAT16, "BF16")?;
                let value = tensor(index, FIELDS[1], &matrix, dtype::BFLOAT16, "BF16")?;
                let scale = tensor(index, FIELDS[2], &[], dtype::FLOAT32, "F32")?;
                Ok(RefinedLayer {
                    key: by_head(key),
                    value: by_head(value),
                    scale,
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { first, layers })
    }

    /// The refined mixer output, or `None` for a layer without a refiner.
    ///
    /// `valid` is a boolean `[1, audio, 1]` mask over the positions from
    /// `audio_start` on. Everything before and every masked position passes
    /// through unchanged.
    pub fn apply(
        &self,
        mixer: &MixerOutput<'_>,
        audio_start: i32,
        valid: &MlxArray,
    ) -> Option<UniquePtr<MlxArray>> {
        let layer = self.layers.get(mixer.layer.checked_sub(self.first)?)?;
        let shape = mlxcel_core::array_shape(mixer.query);
        let (batch, time, heads, dim) = (shape[0], shape[1], shape[2], shape[3]);
        let audio = time - audio_start;
        let hidden = heads * dim;

        let query = mlxcel_core::slice(
            mixer.query,
            &[0, audio_start, 0, 0],
            &[batch, time, heads, dim],
        );
        let delta = mlxcel_core::layers::attention(
            &mlxcel_core::transpose_axes(&query, &[0, 2, 1, 3]),
            &layer.key,
            &layer.value,
            (dim as f32).powf(-0.5),
            None,
            0.0,
            0,
        );
        let delta = mlxcel_core::transpose_axes(&delta, &[0, 2, 1, 3]);
        let delta = mlxcel_core::reshape(&delta, &[batch, audio, hidden]);
        let delta =
            mlxcel_core::multiply(&mlxcel_core::astype(&delta, dtype::FLOAT32), &layer.scale);

        let text = mlxcel_core::slice(mixer.output, &[0, 0, 0], &[batch, audio_start, hidden]);
        let plain = mlxcel_core::slice(mixer.output, &[0, audio_start, 0], &[batch, time, hidden]);
        let refined = mlxcel_core::add(
            &plain,
            &mlxcel_core::astype(&delta, mlxcel_core::array_dtype(&plain)),
        );
        let refined = mlxcel_core::where_cond(valid, &refined, &plain);
        Some(mlxcel_core::utils::concatenate(&text, &refined, 1))
    }
}

#[cfg(test)]
#[path = "refiner_tests.rs"]
mod tests;
