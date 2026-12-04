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

//! The `d1_*` keys of an LFM3 d1 checkpoint's `config.json`.
//!
//! Ported from mlx-vlm's `d1_lfm3_vl/config.py`. A key left out or set to
//! `null` takes the reference runner's default. Only `set` attention is
//! accepted: the causal and state modes are not trained by the published
//! checkpoints and would silently produce wrong answers.

use serde_json::Value;

/// The most questions `set` packs after one state when a checkpoint records
/// none (`d1_set_size`).
pub(crate) const DEFAULT_SET_SIZE: usize = 4;
/// The largest group a checkpoint records.
pub(crate) const TRAINED_SET_SIZE: usize = 128;
/// Default picture area cap, before the checkpoint's own resize.
pub(crate) const DEFAULT_VISION_MAX_PIXELS: u64 = 1024 * 1024;
/// How a box edge is read off its distribution (typed reads, out of scope).
pub(crate) const EDGE_READS: [&str; 2] = ["median", "interp"];
/// Prompt versions the checkpoints were trained with.
pub(crate) const PROMPTS: [u32; 2] = [1, 2];

/// The d1 keys, validated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct D1Config {
    /// `d1_set_size`: questions packed after one state, 2 to 128.
    pub(crate) set_size: usize,
    /// `d1_codes`: 1 writes `00`, `01`, ...; 2 writes `A`..`Z` then `AA`, ...
    pub(crate) codes: u32,
    /// `d1_numbers`: typed reads use the tokenizer's own numbers. Validated
    /// at load; the typed reads themselves are out of scope here.
    #[allow(dead_code)]
    pub(crate) numbers: bool,
    /// `d1_vision_max_pixels`: picture area cap before preprocessing.
    pub(crate) vision_max_pixels: u64,
    /// `d1_box_edges`: how a box edge is read (`median` or `interp`).
    /// Validated at load; box reads are out of scope here.
    #[allow(dead_code)]
    pub(crate) box_edges: String,
    /// `d1_prompt`: the prompt version the checkpoint was trained with.
    /// Validated at load; it only changes the typed reads' rendering.
    #[allow(dead_code)]
    pub(crate) prompt: u32,
}

fn present<'a>(config: &'a Value, key: &str) -> Option<&'a Value> {
    config.get(key).filter(|value| !value.is_null())
}

fn invalid(key: &str, expected: &str, value: &Value) -> String {
    format!("{key} must be {expected}, got {value}")
}

impl D1Config {
    /// Parse and validate the d1 keys. Absent or `null` keys take the
    /// reference defaults; any other unusable value fails with the key, the
    /// expectation and the value.
    pub(crate) fn from_config(config: &Value) -> Result<Self, String> {
        let attention = match present(config, "d1_attention") {
            None => "causal".to_string(),
            Some(Value::String(text)) => text.clone(),
            Some(other) => {
                return Err(invalid("d1_attention", "a string", other));
            }
        };
        if attention != "set" {
            return Err(format!(
                "d1 on this build reads `set` attention checkpoints, not d1_attention={attention:?}"
            ));
        }

        let set_size = match present(config, "d1_set_size") {
            None => DEFAULT_SET_SIZE,
            Some(value) => match value.as_u64() {
                Some(size) if (2..=TRAINED_SET_SIZE as u64).contains(&size) => size as usize,
                _ => {
                    return Err(format!(
                        "d1_set_size must be a whole number from 2 to {TRAINED_SET_SIZE}, got {value}"
                    ));
                }
            },
        };

        let codes = match present(config, "d1_codes") {
            None => 1,
            Some(value) => match value.as_u64() {
                Some(scheme @ (1 | 2)) => scheme as u32,
                _ => return Err(invalid("d1_codes", "1 or 2", value)),
            },
        };

        let numbers = match present(config, "d1_numbers") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(other) => return Err(invalid("d1_numbers", "a boolean", other)),
        };

        let vision_max_pixels = match present(config, "d1_vision_max_pixels") {
            None => DEFAULT_VISION_MAX_PIXELS,
            Some(value) => match value.as_u64() {
                Some(pixels) if pixels > 0 => pixels,
                _ => {
                    return Err(invalid(
                        "d1_vision_max_pixels",
                        "a positive whole number",
                        value,
                    ));
                }
            },
        };

        let box_edges = match present(config, "d1_box_edges") {
            None => "median".to_string(),
            Some(Value::String(text)) if EDGE_READS.contains(&text.as_str()) => text.clone(),
            Some(value) => {
                return Err(format!(
                    "d1_box_edges is one of {}, not {value}",
                    EDGE_READS
                        .iter()
                        .map(|edge| format!("\"{edge}\""))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
        };

        let prompt = match present(config, "d1_prompt") {
            None => 1,
            Some(value) => match value.as_u64() {
                Some(version) if PROMPTS.iter().any(|&known| u64::from(known) == version) => {
                    version as u32
                }
                _ => return Err(invalid("d1_prompt", "1 or 2", value)),
            },
        };

        Ok(Self {
            set_size,
            codes,
            numbers,
            vision_max_pixels,
            box_edges,
            prompt,
        })
    }

    /// The picture area cap, overridable through `D1_VISION_MAX_PIXELS` as in
    /// the reference runner.
    pub(crate) fn vision_max_pixels(&self) -> u64 {
        std::env::var("D1_VISION_MAX_PIXELS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|&pixels| pixels > 0)
            .unwrap_or(self.vision_max_pixels)
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
