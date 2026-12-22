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

//! `dit/config.json` of ACE-Music.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::diffusion::guidance::ApgParams;
use crate::models::qwen3_5::Qwen35Config;
use crate::models::qwen3_5_sequence_tower::check_supported;
use crate::models::qwen3_next::Quantization;

use super::refiner::REFINED_LAYERS;

/// Precision the two text encoders and their embedding tables run in.
///
/// The checkpoint stores BF16. Upstream packs both encoders to the precision
/// of the language model it runs (MLX affine, group size 64) and keeps the
/// backbone in BF16, so pass the precision of the `lm/` in use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextEncoderPrecision {
    Bf16,
    Bits8,
    Bits4,
}

impl TextEncoderPrecision {
    pub(super) fn quantization(self) -> Option<Quantization> {
        let bits = match self {
            Self::Bf16 => return None,
            Self::Bits8 => 8,
            Self::Bits4 => 4,
        };
        Some(Quantization {
            group_size: 64,
            bits,
        })
    }
}

#[derive(Debug, Deserialize)]
struct RawConfig {
    patch_size: i64,
    tower: Value,
    text_tower: Value,
    sampler: Sampler,
}

#[derive(Debug, Deserialize)]
struct Sampler {
    guidance_mode: String,
    shift: f64,
    apg_momentum: f64,
    apg_eta: f64,
    apg_norm_threshold: f64,
    cfg_interval_start: f64,
    cfg_interval_end: f64,
}

/// The parts of the config the DiT reads. `sampler.num_steps` is not among
/// them: the checkpoint says 50, upstream runs 15.
#[derive(Debug, Clone)]
pub(super) struct DitConfig {
    pub backbone: Qwen35Config,
    pub text: Qwen35Config,
    pub shift: f64,
    momentum: f64,
    eta: f64,
    norm_threshold: f64,
}

fn stack_config(mut value: Value, name: &str) -> Result<Qwen35Config> {
    let fields = value
        .as_object_mut()
        .with_context(|| format!("{name} must be a JSON object"))?;
    // The backbone entry has no vocabulary and names no architecture.
    for (key, default) in [("model_type", json!("qwen3_5")), ("vocab_size", json!(0))] {
        fields.entry(key).or_insert(default);
    }
    let config = serde_json::from_value(value).with_context(|| format!("invalid {name}"))?;
    // Here and not only when the tower is built: the refiner, which loads
    // first, already divides by these values.
    check_supported(&config)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("invalid {name}"))?;
    Ok(config)
}

impl DitConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("unsupported {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        let raw: RawConfig = serde_json::from_str(&crate::models::sanitize_config_json(text))?;
        if raw.patch_size != 1 {
            bail!("patch_size must be 1, got {}", raw.patch_size);
        }
        let s = raw.sampler;
        if s.guidance_mode != "apg" {
            bail!(
                "sampler.guidance_mode must be \"apg\", got {:?}",
                s.guidance_mode
            );
        }
        if s.cfg_interval_start != 0.0 || s.cfg_interval_end != 1.0 {
            bail!(
                "the guidance interval must be [0, 1), got [{}, {})",
                s.cfg_interval_start,
                s.cfg_interval_end
            );
        }
        for (name, value, positive) in [
            ("shift", s.shift, true),
            ("apg_momentum", s.apg_momentum, false),
            ("apg_eta", s.apg_eta, false),
            ("apg_norm_threshold", s.apg_norm_threshold, true),
        ] {
            // They are used in float32, where a finite f64 may not be.
            let used = value as f32;
            if !used.is_finite() || (positive && used <= 0.0) {
                let range = if positive {
                    "finite and positive in float32"
                } else {
                    "finite in float32"
                };
                bail!("sampler.{name} must be {range}, got {value}");
            }
        }
        let config = Self {
            backbone: stack_config(raw.tower, "tower")?,
            text: stack_config(raw.text_tower, "text_tower")?,
            shift: s.shift,
            momentum: s.apg_momentum,
            eta: s.apg_eta,
            norm_threshold: s.apg_norm_threshold,
        };
        config.check_refined_layers()?;
        Ok(config)
    }

    /// The refiner reads one row of the hidden width per token, split into the
    /// query heads of the layer it sits on.
    fn check_refined_layers(&self) -> Result<()> {
        let c = &self.backbone;
        if c.num_hidden_layers < REFINED_LAYERS {
            bail!(
                "tower.num_hidden_layers must be at least {REFINED_LAYERS}, got {}",
                c.num_hidden_layers
            );
        }
        let head_dim = c
            .head_dim
            .context("tower.head_dim is required by the refiner")?;
        for (name, heads, dim) in [
            ("attention", c.num_attention_heads, head_dim),
            (
                "linear attention",
                c.linear_num_key_heads,
                c.linear_key_head_dim,
            ),
        ] {
            if heads.checked_mul(dim) != Some(c.hidden_size) {
                bail!(
                    "the {name} queries of the tower ({heads} heads of {dim}) must span hidden_size {}",
                    c.hidden_size
                );
            }
        }
        Ok(())
    }

    pub fn guidance(&self, scale: f64) -> ApgParams {
        ApgParams {
            momentum: self.momentum,
            eta: self.eta,
            norm_threshold: self.norm_threshold,
            scale,
        }
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
pub(super) mod tests;
