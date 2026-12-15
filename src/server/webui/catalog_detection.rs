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

use std::path::Path;

use serde_json::Value;

use crate::models::{
    ModelDetectionProbes, ModelType, config_has_embedding_architecture,
    embedding_variant_for_model_type, is_encoder_only_model_type,
    is_sequence_classification_architecture, modules_json_value_has_pooling,
};

use super::catalog_files::{IndexFile, read_bounded};
use super::catalog_fs::bounded_read_dir_paths;
use super::catalog_index::WeightKeyFacts;
use super::catalog_types::MAX_SIDECAR_BYTES;

pub(super) struct BoundedCatalogDetectionProbes<'a> {
    pub(super) index: &'a IndexFile,
}

impl BoundedCatalogDetectionProbes<'_> {
    fn weight_keys(&self, needed_for: &str) -> anyhow::Result<&WeightKeyFacts> {
        self.index.weight_keys()?.ok_or_else(|| {
            anyhow::anyhow!("{needed_for}; catalog metadata does not read SafeTensors headers")
        })
    }
}

impl ModelDetectionProbes for BoundedCatalogDetectionProbes<'_> {
    fn is_kokoro_checkpoint(&self, model_path: &Path, config: &Value) -> anyhow::Result<bool> {
        Ok(config.get("istftnet").is_some()
            || regular_file_exists(&model_path.join(crate::models::kokoro::KOKORO_WEIGHT_FILE)))
    }

    fn is_embedding_checkpoint(
        &self,
        model_path: &Path,
        config: &Value,
    ) -> anyhow::Result<Option<ModelType>> {
        bounded_embedding_checkpoint(model_path, config)
    }

    fn gemma4_has_vision_weights(
        &self,
        model_path: &Path,
        _config: &Value,
    ) -> anyhow::Result<bool> {
        if regular_file_exists(&model_path.join("processor_config.json")) {
            return Ok(true);
        }
        Ok(self
            .weight_keys("Gemma 4 text-vs-vision classification requires a bounded SafeTensors index or processor_config.json")?
            .gemma4_vision)
    }

    fn inkling_dir_is_mtp_only(&self, _model_path: &Path, _config: &Value) -> anyhow::Result<bool> {
        let keys = self.weight_keys(
            "Inkling MTP-vs-target classification requires a bounded SafeTensors index",
        )?;
        Ok(keys.inkling_mtp && !keys.inkling_target)
    }

    /// Decided without shard headers: the head is the only weight file, and no
    /// index names a decoder layer.
    fn inkling2_dir_is_mtp_only(&self, model_path: &Path) -> bool {
        let head = model_path.join("mtp.safetensors");
        let index_allows = match self.index.weight_keys() {
            Ok(keys) => keys.is_none_or(|keys| !keys.inkling2_target),
            Err(_) => false,
        };
        index_allows
            && regular_file_exists(&head)
            && bounded_read_dir_paths(model_path).is_ok_and(|entries| {
                entries.iter().all(|entry| {
                    *entry == head || entry.extension().is_none_or(|ext| ext != "safetensors")
                })
            })
    }

    fn inkling_has_vision_weights(
        &self,
        _model_path: &Path,
        _config: &Value,
    ) -> anyhow::Result<bool> {
        Ok(self.weight_keys(VISION_NEEDS_INDEX)?.inkling_vision)
    }

    fn kimi_k3_has_vision_weights(
        &self,
        _model_path: &Path,
        _config: &Value,
    ) -> anyhow::Result<bool> {
        Ok(self.weight_keys(VISION_NEEDS_INDEX)?.kimi_k3_vision)
    }

    /// Catalog metadata never reads SafeTensors headers, so a checkpoint
    /// without a bounded index keeps its config-declared VLM answer.
    fn vlm_has_vision_weights(&self, _model_path: &Path) -> anyhow::Result<bool> {
        Ok(self
            .index
            .weight_keys()
            .ok()
            .flatten()
            .is_none_or(|keys| keys.vlm_vision))
    }

    fn has_ace_music_loop(&self, model_path: &Path) -> bool {
        crate::models::ace_music_loop::LOOP_MARKERS
            .iter()
            .any(|marker| rooted_regular_file_exists(model_path, marker))
    }
}

const VISION_NEEDS_INDEX: &str =
    "vision capability classification requires a bounded SafeTensors index";

fn regular_file_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_file())
        .unwrap_or(false)
}

fn rooted_regular_file_exists(root: &Path, components: &[&str]) -> bool {
    if components.is_empty() {
        return false;
    }
    let Ok(meta) = std::fs::symlink_metadata(root) else {
        return false;
    };
    if !meta.file_type().is_dir() {
        return false;
    }
    let mut path = root.to_path_buf();
    for component in &components[..components.len() - 1] {
        path.push(component);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            return false;
        };
        if !meta.file_type().is_dir() {
            return false;
        }
    }
    path.push(components[components.len() - 1]);
    regular_file_exists(&path)
}

fn bounded_embedding_checkpoint(
    model_path: &Path,
    config: &Value,
) -> anyhow::Result<Option<ModelType>> {
    if is_sequence_classification_architecture(config) {
        return Ok(None);
    }
    let Some(model_type_raw) = config.get("model_type").and_then(Value::as_str) else {
        return Ok(None);
    };
    let model_type = model_type_raw.to_ascii_lowercase();
    let encoder_only = is_encoder_only_model_type(&model_type);
    let layout_says_embedding = encoder_only
        || config_has_embedding_architecture(config)
        || bounded_modules_json_has_pooling(model_path)?
        || rooted_regular_file_exists(model_path, &["1_Pooling", "config.json"]);
    if !layout_says_embedding {
        return Ok(None);
    }
    embedding_variant_for_model_type(&model_type).map(Some).ok_or_else(|| {
        anyhow::anyhow!(
            "{} is an embedding checkpoint, but model_type `{model_type_raw}` has no embedding family in mlxcel",
            model_path.display()
        )
    })
}

fn bounded_modules_json_has_pooling(model_path: &Path) -> anyhow::Result<bool> {
    let modules_path = model_path.join("modules.json");
    if !modules_path.exists() {
        return Ok(false);
    }
    let file = read_bounded(&modules_path, MAX_SIDECAR_BYTES)
        .map_err(|err| anyhow::anyhow!(err.into_reason()))?;
    let value = serde_json::from_slice(&file.bytes)
        .map_err(|err| anyhow::anyhow!("modules.json is malformed JSON: {err}"))?;
    Ok(modules_json_value_has_pooling(&value))
}
