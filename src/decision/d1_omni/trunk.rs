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

//! The d1-omni trunk (mlx-vlm's `mlx_vlm/models/d1_omni/encoder.py`
//! `Trunk`): LFM2.5-Encoder's bidirectional LFM2 layers
//! ([`crate::models::lfm2::Lfm2Model`], as `lfm2_embedding` builds them)
//! over a media prefix followed by text.
//!
//! The two prefix rules ride on
//! [`Lfm2Model::forward_embeds_media_prefixed`]:
//!
//! - the attention mask is the padding mask with a prefix block: a query
//!   inside the prefix never attends to a text key;
//! - the right tap of the centred 3-tap convolution is zeroed at position
//!   `prefix - 1`, so the last media position never reads the first text
//!   one.
//!
//! Together they make the prefix's hidden states independent of the text
//! (`trunk_tests` checks this). Every row of one batch follows the same
//! prefix (the questions of one request share its media), so the text is
//! the slice `prefix .. prefix + text_len` of every row.
//!
//! Because the prefix never reads the text, a request with several
//! questions runs it once ([`Trunk::prefix_state`]) and each batch of its
//! rows runs only the text after it ([`Trunk::text_hidden_after`]), as
//! upstream's `_run` does for rows that share a media prefix.

use anyhow::{Result, anyhow};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};
use serde_json::{Value, json};

use crate::decision::marker_head::MarkerBatch;
use crate::embeddings::loader::QuantizationParams;
use crate::models::lfm2::{Lfm2Model, MediaPrefixState, ModelArgs};

/// The LFM2 config the trunk is built from: `text_config` with the keys
/// `ModelArgs` needs and d1-omni's checkpoints leave out (no conv bias, the
/// bidirectional mixer) plus the top-level quantization.
pub(crate) fn trunk_args(
    text_config: &Value,
    quantization: Option<QuantizationParams>,
) -> Result<ModelArgs> {
    let mut config = text_config
        .as_object()
        .cloned()
        .ok_or_else(|| anyhow!("d1-omni config.json has no text_config object"))?;
    config.insert("model_type".to_string(), json!("lfm2"));
    config.entry("conv_bias").or_insert(json!(false));
    if let Some(params) = quantization {
        config.insert(
            "quantization".to_string(),
            json!({"group_size": params.group_size, "bits": params.bits}),
        );
    }
    let mut args: ModelArgs = serde_json::from_value(Value::Object(config))
        .map_err(|error| anyhow!("parsing the d1-omni text_config: {error}"))?;
    args.conv_causal = false;
    Ok(args)
}

/// The trunk and the dtype it runs in.
pub(crate) struct Trunk {
    model: Lfm2Model,
    dtype: i32,
}

impl Trunk {
    /// Build from the checkpoint's `encoder.*` tensors (prefix already
    /// stripped); LFM2's own sanitize renames the feed-forward and turns the
    /// conv weights.
    pub(crate) fn from_weights(args: ModelArgs, encoder: WeightMap) -> Result<Self> {
        let weights: WeightMap = encoder
            .into_iter()
            .map(|(key, value)| (format!("model.{key}"), value))
            .collect();
        let model = Lfm2Model::from_weights(args, weights)
            .map_err(|error| anyhow!("loading the d1-omni trunk: {error}"))?;
        let dtype = model.activation_dtype();
        Ok(Self { model, dtype })
    }

    /// The dtype the trunk, the media prefix and the head run in.
    pub(crate) fn dtype(&self) -> i32 {
        self.dtype
    }

    /// Hidden states of the text positions, `[B, T, D]`, zero at padding.
    ///
    /// `prefix` is the `[P, D]` media prefix every row of `batch` follows
    /// (`None` for text); `batch` holds the text ids and markers.
    pub(crate) fn text_hidden(
        &self,
        prefix: Option<&MlxArray>,
        batch: &MarkerBatch,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let (hidden, prefix_len) = self.hidden(prefix, batch)?;
        let rows = batch.rows as i32;
        let text_pad = mlxcel_core::reshape(
            &mlxcel_core::astype(&batch.arrays().1, self.dtype),
            &[rows, batch.length as i32, 1],
        );
        let shape = mlxcel_core::array_shape(&hidden);
        let text = mlxcel_core::slice(&hidden, &[0, prefix_len, 0], &[rows, shape[1], shape[2]]);
        Ok(mlxcel_core::multiply(&text, &text_pad))
    }

    /// Upstream `prefix_state`: the per-layer state text after the `[P, D]`
    /// media `prefix` reads, evaluated.
    pub(crate) fn prefix_state(&self, prefix: &MlxArray) -> Result<MediaPrefixState, String> {
        let shape = mlxcel_core::array_shape(prefix);
        let media = mlxcel_core::reshape(
            &mlxcel_core::astype(prefix, self.dtype),
            &[1, shape[0], shape[1]],
        );
        let state = self
            .model
            .media_prefix_state(&media)
            .ok_or_else(|| "the d1-omni trunk must be bidirectional".to_string())?;
        state.eval();
        Ok(state)
    }

    /// [`Self::text_hidden`] for rows that all follow the media prefix of
    /// `state`: only the text runs (upstream `after`). `[B, T, D]`, zero at
    /// padding.
    pub(crate) fn text_hidden_after(
        &self,
        state: &MediaPrefixState,
        batch: &MarkerBatch,
    ) -> Result<UniquePtr<MlxArray>, String> {
        let (text, attention, text_pad) = self.text_embeddings(batch);
        let rows = batch.rows as i32;
        let text_len = batch.length as i32;
        let prefix_len = state.length();
        let real = mlxcel_core::not_equal(&attention, &mlxcel_core::from_slice_i32(&[0], &[]));
        // Text sees every prefix key and its own real keys.
        let prefix_keys = mlxcel_core::ones(&[rows, prefix_len], dtype::BOOL);
        let mask = mlxcel_core::reshape(
            &mlxcel_core::concatenate(&prefix_keys, &real, 1),
            &[rows, 1, 1, prefix_len + text_len],
        );
        let hidden = self
            .model
            .forward_embeds_after_media_prefix(&text, state, &mask, &text_pad)?;
        Ok(mlxcel_core::multiply(&hidden, &text_pad))
    }

    /// The text embeddings of `batch` (zero at padding, in the trunk dtype),
    /// its `[B, T]` int attention and its `[B, T, 1]` padding multiplier.
    fn text_embeddings(
        &self,
        batch: &MarkerBatch,
    ) -> (
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
        UniquePtr<MlxArray>,
    ) {
        let (ids, attention) = batch.arrays();
        let text_pad = mlxcel_core::reshape(
            &mlxcel_core::astype(&attention, self.dtype),
            &[batch.rows as i32, batch.length as i32, 1],
        );
        // Upstream pads with zeros, not with the pad token's embedding.
        let text = mlxcel_core::multiply(
            &mlxcel_core::astype(&self.model.input_embeddings(&ids), self.dtype),
            &text_pad,
        );
        (text, attention, text_pad)
    }

    /// The trunk output over every position, `[B, P + T, D]`, and `P`.
    pub(crate) fn hidden(
        &self,
        prefix: Option<&MlxArray>,
        batch: &MarkerBatch,
    ) -> Result<(UniquePtr<MlxArray>, i32), String> {
        let (text, attention, _) = self.text_embeddings(batch);
        let rows = batch.rows as i32;
        let text_len = batch.length as i32;
        let (embeds, pad, prefix_len) = match prefix {
            Some(prefix) => {
                let shape = mlxcel_core::array_shape(prefix);
                let p = shape[0];
                let media = mlxcel_core::astype(prefix, self.dtype);
                let media = mlxcel_core::broadcast_to(
                    &mlxcel_core::reshape(&media, &[1, p, shape[1]]),
                    &[rows, p, shape[1]],
                );
                let ones = mlxcel_core::ones(&[rows, p], dtype::INT32);
                (
                    mlxcel_core::concatenate(&media, &text, 1),
                    mlxcel_core::concatenate(&ones, &attention, 1),
                    p,
                )
            }
            None => (text, mlxcel_core::copy(&attention), 0),
        };
        let length = prefix_len + text_len;
        let real = mlxcel_core::not_equal(&pad, &mlxcel_core::from_slice_i32(&[0], &[]));
        let mut mask = mlxcel_core::reshape(&real, &[rows, 1, 1, length]);
        let positions = mlxcel_core::arange_i32(0, length, 1);
        let boundary = mlxcel_core::from_slice_i32(&[prefix_len], &[]);
        if prefix_len > 0 {
            // `blocked[q, k] = q < prefix and k >= prefix`.
            let query_in_prefix = mlxcel_core::reshape(
                &mlxcel_core::less(&positions, &boundary),
                &[1, 1, length, 1],
            );
            let key_in_text = mlxcel_core::reshape(
                &mlxcel_core::greater_equal(&positions, &boundary),
                &[1, 1, 1, length],
            );
            let blocked = mlxcel_core::logical_and(&query_in_prefix, &key_in_text);
            mask = mlxcel_core::logical_and(&mask, &mlxcel_core::logical_not(&blocked));
        }
        let last_media = mlxcel_core::from_slice_i32(&[prefix_len - 1], &[]);
        let keep_right = mlxcel_core::reshape(
            &mlxcel_core::astype(&mlxcel_core::not_equal(&positions, &last_media), self.dtype),
            &[1, length, 1],
        );
        let pad_multiplier =
            mlxcel_core::reshape(&mlxcel_core::astype(&real, self.dtype), &[rows, length, 1]);
        let hidden = self
            .model
            .forward_embeds_media_prefixed(&embeds, &mask, &pad_multiplier, &keep_right)
            .ok_or_else(|| "the d1-omni trunk must be bidirectional".to_string())?;
        Ok((hidden, prefix_len))
    }
}

#[cfg(test)]
#[path = "trunk_tests.rs"]
mod tests;
