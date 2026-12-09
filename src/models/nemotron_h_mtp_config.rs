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

//! Configuration of the Nemotron-H native MTP drafter
//! (`model_type: "nemotron_h_mtp"`, issue #3260).
//!
//! Mirrors upstream `NemotronHMTPConfig`
//! (`mlx_vlm/speculative/drafters/nemotron_h_mtp/config.py`): a `block_size`
//! plus a `text_config` that is the target's Nemotron-H text config. The
//! head's layer stack is not the target's: it comes from
//! `mtp_hybrid_override_pattern`, or from `mtp_layers_block_type`
//! (`["attention", "moe"]` on Nemotron 3.5 Super VL), and may hold only
//! attention (`*`) and MoE (`E`) blocks.

use serde_json::{Map, Value};

use mlxcel_core::drafter::{DrafterError, NEMOTRON_H_MTP_MODEL_TYPE};

use super::nemotron_h::{BlockType, NEMOTRON_H_BLOCK_NAMES, NemotronHConfig};

/// The one head depth upstream implements (`num_nextn_predict_layers`).
const SUPPORTED_MTP_DEPTH: u64 = 1;

/// Upstream `NemotronHMTPConfig.block_size` default: the bonus plus one
/// draft. The round loop honors a larger requested `--draft-block-size` by
/// running the same module recursively.
const DEFAULT_BLOCK_SIZE: usize = 2;

/// Largest accepted `block_size`; mirrors the other block drafters
/// (`raon_dflash2::MAX_BLOCK_SIZE`). A larger value would size the per-round
/// draft loop and verify block from an unchecked config field.
const MAX_BLOCK_SIZE: usize = 16;

#[derive(Debug, Clone)]
pub struct NemotronHMtpConfig {
    /// Total verify-round budget including the bonus token.
    pub block_size: usize,
    /// The target text config with `hybrid_override_pattern` replaced by the
    /// head's own pattern, so the target's block builder and expert stacking
    /// run on the head's layers.
    pub text: NemotronHConfig,
    /// The head's blocks in order, `*` and `E` only.
    pub block_types: Vec<BlockType>,
}

impl NemotronHMtpConfig {
    /// Parse a split drafter directory's `config.json`.
    pub fn from_json(full: &Value) -> Result<Self, String> {
        let object = full
            .as_object()
            .ok_or_else(|| "NemotronHMtpConfig: config.json must be a JSON object".to_string())?;
        let model_type = object
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or(NEMOTRON_H_MTP_MODEL_TYPE);
        if model_type != NEMOTRON_H_MTP_MODEL_TYPE {
            return Err(format!(
                "NemotronHMtpConfig: model_type must be {NEMOTRON_H_MTP_MODEL_TYPE:?}, got \
                 {model_type:?}"
            ));
        }
        let text = object
            .get("text_config")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                "NemotronHMtpConfig.text_config must be set: the head is sized from the target \
                 text config"
                    .to_string()
            })?;
        let block_size = match object.get("block_size") {
            None | Some(Value::Null) => DEFAULT_BLOCK_SIZE,
            Some(value) => value
                .as_u64()
                .filter(|size| (2..=MAX_BLOCK_SIZE as u64).contains(size))
                .map(|size| size as usize)
                .ok_or_else(|| {
                    format!("NemotronHMtpConfig.block_size must be an integer in 2..={MAX_BLOCK_SIZE}, got {value}")
                })?,
        };
        Self::from_text(text, block_size)
    }

    /// Derive the embedded head's config from a target checkpoint's
    /// `config.json` (`nemotron_h_omni` / `nemotron_h_nano_omni`, whose text
    /// config sits under `text_config` or `llm_config`, or a `nemotron_h`
    /// text checkpoint, whose root is the text config).
    pub fn from_target_json(full: &Value) -> Result<Self, String> {
        let object = full
            .as_object()
            .ok_or_else(|| "NemotronHMtpConfig: config.json must be a JSON object".to_string())?;
        let text = ["text_config", "llm_config"]
            .iter()
            .find_map(|key| object.get(*key).and_then(Value::as_object))
            .unwrap_or(object);
        Self::from_text(text, DEFAULT_BLOCK_SIZE)
    }

    fn from_text(text: &Map<String, Value>, block_size: usize) -> Result<Self, String> {
        let depth = text
            .get("num_nextn_predict_layers")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if depth != SUPPORTED_MTP_DEPTH {
            return Err(format!(
                "Nemotron-H MTP requires text_config.num_nextn_predict_layers = \
                 {SUPPORTED_MTP_DEPTH}, got {}",
                text.get("num_nextn_predict_layers")
                    .map_or_else(|| "no value".to_string(), Value::to_string)
            ));
        }
        let pattern = head_pattern(text)?;

        let mut head = text.clone();
        head.remove("layers_block_type");
        head.remove("layer_types");
        head.insert(
            "hybrid_override_pattern".to_string(),
            Value::Array(
                pattern
                    .iter()
                    .map(|code| Value::String(code.clone()))
                    .collect(),
            ),
        );
        let mut config: NemotronHConfig = serde_json::from_value(Value::Object(head))
            .map_err(|e| format!("NemotronHMtpConfig.text_config: {e}"))?;
        config
            .post_init()
            .map_err(|e| format!("NemotronHMtpConfig.text_config: {e}"))?;
        let block_types = pattern
            .iter()
            .map(|code| BlockType::from_str(code))
            .collect();
        Ok(Self {
            block_size,
            text: config,
            block_types,
        })
    }

    /// Read `<dir>/config.json` of a split `nemotron_h_mtp` drafter.
    pub fn from_dir(path: &std::path::Path) -> Result<Self, DrafterError> {
        Self::from_json(&read_config(path)?).map_err(DrafterError::Config)
    }

    /// Read `<dir>/config.json` of a target checkpoint that keeps its head.
    pub fn from_target_dir(path: &std::path::Path) -> Result<Self, DrafterError> {
        Self::from_target_json(&read_config(path)?).map_err(DrafterError::Config)
    }

    pub fn hidden_size(&self) -> usize {
        self.text.hidden_size
    }

    pub fn vocab_size(&self) -> usize {
        self.text.vocab_size
    }
}

/// The head's layer pattern as single-character codes: upstream
/// `NemotronHMTPConfig.layer_pattern`. Anything but attention and MoE is
/// refused, naming the field the pattern came from.
fn head_pattern(text: &Map<String, Value>) -> Result<Vec<String>, String> {
    let (field, pattern): (&str, Vec<String>) = match (
        text.get("mtp_hybrid_override_pattern")
            .filter(|v| !v.is_null()),
        text.get("mtp_layers_block_type").filter(|v| !v.is_null()),
    ) {
        (Some(Value::String(pattern)), _) => (
            "mtp_hybrid_override_pattern",
            pattern.chars().map(|c| c.to_string()).collect(),
        ),
        (Some(Value::Array(items)), _) => (
            "mtp_hybrid_override_pattern",
            items
                .iter()
                .map(|item| {
                    item.as_str().map(str::to_string).ok_or_else(|| {
                        format!(
                            "text_config.mtp_hybrid_override_pattern must hold strings, got {item}"
                        )
                    })
                })
                .collect::<Result<_, _>>()?,
        ),
        (Some(other), _) => {
            return Err(format!(
                "text_config.mtp_hybrid_override_pattern must be a string or a list, got {other}"
            ));
        }
        (None, Some(Value::Array(items))) => (
            "mtp_layers_block_type",
            items
                .iter()
                .map(|item| {
                    let name = item.as_str().unwrap_or_default();
                    NEMOTRON_H_BLOCK_NAMES
                        .iter()
                        .find(|(word, _)| *word == name)
                        .map(|(_, code)| (*code).to_string())
                        .ok_or_else(|| {
                            format!("text_config.mtp_layers_block_type names no block: {item}")
                        })
                })
                .collect::<Result<_, _>>()?,
        ),
        (None, Some(other)) => {
            return Err(format!(
                "text_config.mtp_layers_block_type must be a list, got {other}"
            ));
        }
        (None, None) => {
            return Err(
                "Nemotron-H MTP requires text_config.mtp_hybrid_override_pattern or \
                 text_config.mtp_layers_block_type to describe the head's layers"
                    .to_string(),
            );
        }
    };
    if pattern.is_empty() {
        return Err(format!("text_config.{field} is empty"));
    }
    if let Some(code) = pattern
        .iter()
        .find(|code| !matches!(code.as_str(), "*" | "E"))
    {
        return Err(format!(
            "text_config.{field} holds {code:?}: a Nemotron-H MTP head has attention (*) and MoE \
             (E) layers only, got {pattern:?}"
        ));
    }
    Ok(pattern)
}

fn read_config(path: &std::path::Path) -> Result<Value, DrafterError> {
    let cfg_path = path.join("config.json");
    let raw = std::fs::read_to_string(&cfg_path).map_err(|e| DrafterError::ConfigIo {
        path: cfg_path.display().to_string(),
        source: e,
    })?;
    // The transformers export writes a bare `Infinity` in `time_step_limit`.
    let raw = crate::models::sanitize_config_json(&raw);
    serde_json::from_str(&raw).map_err(|e| DrafterError::ConfigParse {
        path: cfg_path.display().to_string(),
        source: e,
    })
}
