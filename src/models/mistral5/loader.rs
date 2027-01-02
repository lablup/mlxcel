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

//! Checked access to the canonical tensors.

use super::config::{Mistral5Config, TextConfig};
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, array_shape, astype, dtype};

pub(super) struct Loader<'a> {
    pub(super) weights: &'a WeightMap,
    pub(super) config: &'a Mistral5Config,
}

impl Loader<'_> {
    pub(super) fn text(&self) -> &TextConfig {
        &self.config.text_config
    }

    pub(super) fn tensor(&self, key: &str, want: &[i32]) -> Result<UniquePtr<MlxArray>, String> {
        let w = self
            .weights
            .get(key)
            .ok_or_else(|| format!("Missing weight: {key} (expected shape {want:?})"))?;
        let shape = array_shape(w);
        if shape != want {
            return Err(format!("{key}: expected shape {want:?}, got {shape:?}"));
        }
        Ok(mlxcel_core::copy(w))
    }

    pub(super) fn vector_f32(&self, key: &str, len: usize) -> Result<UniquePtr<MlxArray>, String> {
        let w = self.tensor(key, &[len as i32])?;
        Ok(astype(&w, dtype::FLOAT32))
    }

    /// A dense or quantized `[out, input]` projection without a bias.
    pub(super) fn linear(
        &self,
        prefix: &str,
        input: usize,
        out: usize,
    ) -> Result<UnifiedLinear, String> {
        linear_from(self.weights, self.config, prefix, input, out)
    }
}

/// [`Loader::linear`] over any map, for the head's float32 copy.
pub(super) fn linear_from(
    weights: &WeightMap,
    config: &Mistral5Config,
    prefix: &str,
    input: usize,
    out: usize,
) -> Result<UnifiedLinear, String> {
    let key = format!("{prefix}.weight");
    let shape = weights
        .get(&key)
        .map(|w| array_shape(w))
        .ok_or_else(|| format!("Missing weight: {key} (expected {out} output rows)"))?;
    if shape.len() != 2 || shape[0] != out as i32 {
        return Err(format!("{key}: expected {out} output rows, got {shape:?}"));
    }
    if weights.contains_key(&format!("{prefix}.bias")) {
        return Err(format!("{prefix}.bias: unexpected bias"));
    }
    let (group, bits, mode) = config.quant(prefix)?;
    let layer = UnifiedLinear::from_weights_with_mode(weights, prefix, group, bits, &mode)?;
    layer.check_input_width(prefix, input)?;
    Ok(layer)
}
