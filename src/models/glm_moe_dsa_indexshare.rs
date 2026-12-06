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

//! GLM-5.2 IndexShare schedule: which `glm_moe_dsa` layers own a DSA indexer
//! (issue #2964).
//!
//! GLM-5.2 keeps the GLM-5 `glm_moe_dsa` model type and adds per-layer
//! indexer sharing: a `full` layer runs its lightning indexer, a `shared`
//! layer reuses the top-k selection of the nearest earlier `full` layer
//! (`deepseek_v32::share`). The schedule is resolved as both references do,
//! ml-explore/mlx-lm `mlx_lm/models/glm_moe_dsa/config.py` at
//! 3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca and transformers
//! `GlmMoeDsaConfig.__post_init__`, first source present wins:
//!
//! 1. `indexer_types`, an explicit `"full"` / `"shared"` list. The scheduling
//!    fields below are then ignored, even when they disagree.
//! 2. `index_topk_pattern`: a string of `F` / `S` characters or a list of
//!    `"full"` / `"shared"`.
//! 3. `index_topk_freq` (default 1) and `index_skip_topk_offset` (default 2):
//!    layer `i` is `full` when `max(i - offset + 1, 0) % freq == 0`. The
//!    defaults make every layer `full`, so a pre-5.2 config resolves to the
//!    GLM-5 behavior.
//!
//! The released config (zai-org/GLM-5.2 `cf457fa7`, mlx-community/GLM-5.2-4bit
//! `6832ff4c`) ships both an explicit list and `index_topk_freq: 4`,
//! `index_skip_topk_offset: 3`, which agree: layers 0, 1 and 2, then every
//! fourth from layer 6, are `full`.
//!
//! The references do no validation; this module refuses what they would run
//! wrongly or not at all, naming the field and layer: a list whose length is
//! not `num_hidden_layers`, an entry other than `full` / `shared` (or `F` /
//! `S`), a `shared` first layer (mlx-lm would attend densely there,
//! transformers raises), and an `index_topk_freq` below 1 (both references
//! clamp it to 1). `index_share_for_mtp_iteration` is parsed and has no effect:
//! mlxcel runs no GLM-5.2 MTP head.

use serde::Deserialize;
use serde_json::Value;

use crate::models::deepseek_v32::IndexerType;

/// The IndexShare keys of a `glm_moe_dsa` `config.json`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct IndexShareConfig {
    #[serde(default)]
    pub indexer_types: Option<Vec<String>>,
    #[serde(default)]
    pub index_topk_pattern: Option<Value>,
    #[serde(default)]
    pub index_topk_freq: Option<i64>,
    #[serde(default)]
    pub index_skip_topk_offset: Option<i64>,
    /// Whether an MTP iteration reuses the main model's selection. Parsed so
    /// the released config loads; mlxcel runs no GLM-5.2 MTP head.
    #[serde(default)]
    pub index_share_for_mtp_iteration: Option<bool>,
}

const DEFAULT_FREQ: i64 = 1;
const DEFAULT_OFFSET: i64 = 2;

impl IndexShareConfig {
    /// The validated per-layer schedule for `num_layers` layers.
    pub fn resolve(&self, num_layers: usize) -> Result<Vec<IndexerType>, String> {
        let types = self.resolve_unchecked(num_layers)?;
        if types.len() != num_layers {
            let field = if self.indexer_types.is_some() {
                "indexer_types"
            } else {
                "index_topk_pattern"
            };
            return Err(format!(
                "glm_moe_dsa: `{field}` has {} entries for {num_layers} hidden layers",
                types.len()
            ));
        }
        if types.first() == Some(&IndexerType::Shared) {
            return Err(
                "glm_moe_dsa: layer 0 resolves to a `shared` DSA indexer layer, but there is no \
                 earlier `full` layer whose top-k selection it could reuse"
                    .to_string(),
            );
        }
        Ok(types)
    }

    /// The schedule as the references derive it, with entry and frequency
    /// checks but no length or first-layer check, so a test can compare it
    /// with the reference's own derivation.
    pub(crate) fn resolve_unchecked(&self, num_layers: usize) -> Result<Vec<IndexerType>, String> {
        if let Some(names) = &self.indexer_types {
            return names
                .iter()
                .enumerate()
                .map(|(layer, name)| parse_name(name, "indexer_types", layer))
                .collect();
        }
        if let Some(pattern) = &self.index_topk_pattern {
            return parse_pattern(pattern);
        }
        let freq = self.index_topk_freq.unwrap_or(DEFAULT_FREQ);
        if freq < 1 {
            return Err(format!(
                "glm_moe_dsa: `index_topk_freq` must be at least 1, got {freq}"
            ));
        }
        let offset = self.index_skip_topk_offset.unwrap_or(DEFAULT_OFFSET);
        Ok((0..num_layers as i64)
            .map(|i| {
                if (i - offset + 1).max(0) % freq == 0 {
                    IndexerType::Full
                } else {
                    IndexerType::Shared
                }
            })
            .collect())
    }

    /// The layers where an explicit `indexer_types` disagrees with the
    /// schedule its scheduling fields describe, when it has both. The list
    /// wins, as in both references; the caller reports the disagreement.
    pub(crate) fn explicit_list_disagreement(&self, num_layers: usize) -> Vec<usize> {
        let Some(names) = &self.indexer_types else {
            return Vec::new();
        };
        if self.index_topk_freq.is_none() && self.index_topk_pattern.is_none() {
            return Vec::new();
        }
        let derived = Self {
            indexer_types: None,
            ..self.clone()
        };
        let (Ok(explicit), Ok(derived)) = (
            names
                .iter()
                .enumerate()
                .map(|(layer, name)| parse_name(name, "indexer_types", layer))
                .collect::<Result<Vec<_>, _>>(),
            derived.resolve_unchecked(num_layers),
        ) else {
            return Vec::new();
        };
        (0..explicit.len().max(derived.len()))
            .filter(|&i| explicit.get(i) != derived.get(i))
            .collect()
    }
}

fn parse_name(name: &str, field: &str, layer: usize) -> Result<IndexerType, String> {
    match name {
        "full" => Ok(IndexerType::Full),
        "shared" => Ok(IndexerType::Shared),
        other => Err(format!(
            "glm_moe_dsa: unsupported indexer type `{other}` at {field}[{layer}] (expected \
             `full` or `shared`)"
        )),
    }
}

fn parse_pattern(pattern: &Value) -> Result<Vec<IndexerType>, String> {
    match pattern {
        Value::String(text) => text
            .chars()
            .enumerate()
            .map(|(layer, c)| match c {
                'F' => Ok(IndexerType::Full),
                'S' => Ok(IndexerType::Shared),
                other => Err(format!(
                    "glm_moe_dsa: unsupported character `{other}` at index_topk_pattern[{layer}] \
                     (expected `F` or `S`)"
                )),
            })
            .collect(),
        Value::Array(items) => items
            .iter()
            .enumerate()
            .map(|(layer, item)| match item.as_str() {
                Some(name) => parse_name(name, "index_topk_pattern", layer),
                None => Err(format!(
                    "glm_moe_dsa: index_topk_pattern[{layer}] is {item}, not a string"
                )),
            })
            .collect(),
        other => Err(format!(
            "glm_moe_dsa: `index_topk_pattern` must be a string or a list, got {other}"
        )),
    }
}

/// How many layers of a `glm_moe_dsa` config own a DSA indexer, and so cache
/// the indexer key beside the latent, or `None` when its schedule does not
/// resolve (the model refuses to load such a config).
///
/// Used by: `execution::kv_arch` (the DSA key-slot sizing).
pub(crate) fn full_indexer_layers(text: &Value, num_layers: u64) -> Option<u64> {
    let types = indexer_schedule(text, usize::try_from(num_layers).ok()?)?;
    Some(types.iter().filter(|t| **t == IndexerType::Full).count() as u64)
}

/// The validated per-layer DSA indexer schedule of a `glm_moe_dsa` config, or
/// `None` when its schedule does not resolve (the model refuses to load such a
/// config, so no caller has to handle a partial answer).
///
/// This is the one reader of [`IndexShareConfig::resolve`] outside the model
/// itself: `execution::kv_arch` sizes the DSA key slots from it, and the
/// pipeline partitioner turns its `shared` layers into adjacency groups.
///
/// Used by: `execution::kv_arch`, `distributed::pipeline`.
pub(crate) fn indexer_schedule(text: &Value, num_layers: usize) -> Option<Vec<IndexerType>> {
    IndexShareConfig::deserialize(text)
        .ok()?
        .resolve(num_layers)
        .ok()
}
