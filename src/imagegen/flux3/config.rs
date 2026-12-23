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

//! FLUX.3 package configuration and layout.
//!
//! A port of `Flux3Config.from_dict`, `is_flux3_config` and
//! `validate_dimensions` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/config.py>
//! and of `validate_model_layout` in `flux3/download.py`. The root
//! `config.json` is BFL's package description, not a transformers config: it
//! names no `model_type`, so the probe recognizes it with [`is_flux3_config`]
//! before any other rule runs.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde_json::Value;

/// The reference encoder truncates prompts at this many tokens, chat tokens
/// included, whatever `text_encoder.max_tokens` says.
pub const MAX_TEXT_TOKENS: usize = 4096;
/// Smallest and largest output side, in pixels.
pub const MIN_IMAGE_SIDE: u32 = 64;
pub const MAX_IMAGE_SIDE: u32 = 4096;
/// Output sides must be multiples of this.
pub const SIZE_MULTIPLE: u32 = 16;

/// Upstream `is_flux3_config`: a `dit` object whose `in_channels` names the
/// `image`, `image_cond` and `text` modes, and a `model` starting with
/// `flux-3-image`.
#[must_use]
pub fn is_flux3_config(metadata: &Value) -> bool {
    let Some(dit) = metadata.get("dit").and_then(Value::as_object) else {
        return false;
    };
    let modes = dit.get("in_channels").and_then(Value::as_object);
    let has_modes = modes.is_some_and(|m| {
        ["image", "image_cond", "text"]
            .iter()
            .all(|k| m.contains_key(*k))
    });
    has_modes
        && metadata
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(|m| m.starts_with("flux-3-image"))
}

/// Upstream `validate_dimensions`: both sides multiples of 16 in `[64, 4096]`.
pub fn validate_dimensions(width: u32, height: u32) -> Result<()> {
    if [width, height].iter().any(|&v| {
        !(MIN_IMAGE_SIDE..=MAX_IMAGE_SIDE).contains(&v) || !v.is_multiple_of(SIZE_MULTIPLE)
    }) {
        bail!(
            "FLUX.3 width and height must be multiples of {SIZE_MULTIPLE} in \
             [{MIN_IMAGE_SIDE}, {MAX_IMAGE_SIDE}], got {width}x{height}"
        );
    }
    Ok(())
}

/// Per-mode input widths of the transformer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InChannels {
    pub image: i32,
    pub image_cond: i32,
    pub text: i32,
}

/// `Flux3Config`: the transformer, conditioner and sampler settings.
#[derive(Debug, Clone, PartialEq)]
pub struct Flux3Config {
    pub hidden: i32,
    pub heads: i32,
    /// Early blocks per stream.
    pub depth: usize,
    /// Joint single-stream blocks.
    pub depth_single: usize,
    pub mlp_ratio: f64,
    pub axes_dim: Vec<i32>,
    pub theta: f32,
    pub in_channels: InChannels,
    pub image_rope_scale: f32,
    /// Distilled flow map (Klein): a target-time embedding and no CFG.
    pub flow_map: bool,
    /// 1-based Qwen3-VL layers whose hidden states are concatenated.
    pub text_layers: Vec<usize>,
    pub pad_multiple: usize,
    /// `min(text_encoder.max_tokens, 4096)`.
    pub max_tokens: usize,
    pub default_steps: u32,
    pub default_guidance: f32,
    /// Shift of the sampling schedule.
    pub alpha: f64,
}

impl Default for Flux3Config {
    fn default() -> Self {
        Self {
            hidden: 3072,
            heads: 24,
            depth: 5,
            depth_single: 28,
            mlp_ratio: 3.0,
            axes_dim: vec![32, 32, 32, 32],
            theta: 10000.0,
            in_channels: InChannels {
                image: 128,
                image_cond: 128,
                text: 20480,
            },
            image_rope_scale: 0.5,
            flow_map: true,
            text_layers: vec![4, 8, 12, 16, 20, 24, 28, 32],
            pad_multiple: 80,
            max_tokens: MAX_TEXT_TOKENS,
            default_steps: 16,
            default_guidance: 1.0,
            alpha: 6.93,
        }
    }
}

fn int_field(map: &serde_json::Map<String, Value>, key: &str, path: &str) -> Result<Option<i64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .map(Some)
            .with_context(|| format!("FLUX.3 config.json `{path}` must be an integer, got {v}")),
    }
}

fn float_field(map: &serde_json::Map<String, Value>, key: &str, path: &str) -> Result<Option<f64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .with_context(|| format!("FLUX.3 config.json `{path}` must be a number, got {v}")),
    }
}

fn positive(value: i64, path: &str) -> Result<i64> {
    if value < 1 {
        bail!("FLUX.3 config.json `{path}` must be positive, got {value}");
    }
    Ok(value)
}

impl Flux3Config {
    /// Upstream `Flux3Config.from_dict` plus `__post_init__`, with every
    /// refusal naming the key it rejects.
    pub fn from_value(metadata: &Value) -> Result<Self> {
        let empty = serde_json::Map::new();
        if let Some(q) = metadata.get("quantization")
            && !is_empty_json(q)
        {
            bail!(
                "FLUX.3 config.json `quantization` is set ({q}); only the root bf16 package is \
                 supported"
            );
        }
        let dit = match metadata.get("dit") {
            None => &empty,
            Some(Value::Object(map)) => map,
            Some(v) => bail!("FLUX.3 config.json `dit` must be an object, got {v}"),
        };
        match dit.get("out_modes") {
            None | Some(Value::Null) => {}
            Some(Value::Array(modes)) => {
                if let Some(bad) = modes.iter().find(|m| m.as_str() != Some("image")) {
                    bail!(
                        "FLUX.3 config.json `dit.out_modes` lists {bad}; only the `image` output \
                         mode is supported"
                    );
                }
            }
            Some(v) => bail!("FLUX.3 config.json `dit.out_modes` must be a list, got {v}"),
        }
        if let Some(v) = dit.get("vec_in_dim")
            && !v.is_null()
        {
            bail!(
                "FLUX.3 config.json `dit.vec_in_dim` is {v}; vector conditioning is not supported"
            );
        }

        let mut config = Self::default();
        if let Some(v) = int_field(dit, "hidden", "dit.hidden")? {
            config.hidden = i32::try_from(positive(v, "dit.hidden")?)?;
        }
        if let Some(v) = int_field(dit, "heads", "dit.heads")? {
            config.heads = i32::try_from(positive(v, "dit.heads")?)?;
        }
        if let Some(v) = int_field(dit, "depth", "dit.depth")? {
            config.depth =
                usize::try_from(v).context("FLUX.3 config.json `dit.depth` is negative")?;
        }
        if let Some(v) = int_field(dit, "depth_single", "dit.depth_single")? {
            config.depth_single =
                usize::try_from(v).context("FLUX.3 config.json `dit.depth_single` is negative")?;
        }
        if let Some(v) = float_field(dit, "mlp_ratio", "dit.mlp_ratio")? {
            config.mlp_ratio = v;
        }
        if let Some(v) = dit.get("axes_dim").filter(|v| !v.is_null()) {
            config.axes_dim = v
                .as_array()
                .and_then(|a| {
                    a.iter()
                        .map(|x| x.as_i64().and_then(|x| i32::try_from(x).ok()))
                        .collect::<Option<Vec<_>>>()
                })
                .with_context(|| {
                    format!("FLUX.3 config.json `dit.axes_dim` must be a list of integers, got {v}")
                })?;
        }
        if let Some(v) = float_field(dit, "theta", "dit.theta")? {
            config.theta = v as f32;
        }
        if let Some(v) = dit.get("in_channels").filter(|v| !v.is_null()) {
            let map = v.as_object().with_context(|| {
                format!("FLUX.3 config.json `dit.in_channels` must be an object, got {v}")
            })?;
            let mode = |key: &str, default: i32| -> Result<i32> {
                match int_field(map, key, &format!("dit.in_channels.{key}"))? {
                    None => Ok(default),
                    Some(v) => Ok(i32::try_from(positive(
                        v,
                        &format!("dit.in_channels.{key}"),
                    )?)?),
                }
            };
            config.in_channels = InChannels {
                image: mode("image", config.in_channels.image)?,
                image_cond: mode("image_cond", config.in_channels.image_cond)?,
                text: mode("text", config.in_channels.text)?,
            };
        }
        if let Some(v) = float_field(dit, "image_rope_scale", "dit.image_rope_scale")? {
            config.image_rope_scale = v as f32;
        }
        match dit.get("flow_map") {
            None | Some(Value::Null) => {}
            Some(Value::Bool(b)) => config.flow_map = *b,
            Some(v) => bail!("FLUX.3 config.json `dit.flow_map` must be true or false, got {v}"),
        }

        let text = match metadata.get("text_encoder") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(v) => bail!("FLUX.3 config.json `text_encoder` must be an object, got {v}"),
        };
        if let Some(v) = text.get("layers").filter(|v| !v.is_null()) {
            config.text_layers = v
                .as_array()
                .and_then(|a| {
                    a.iter()
                        .map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok()))
                        .collect::<Option<Vec<_>>>()
                })
                .with_context(|| {
                    format!(
                        "FLUX.3 config.json `text_encoder.layers` must be a list of layer \
                         numbers, got {v}"
                    )
                })?;
        }
        if let Some(v) = int_field(text, "pad_multiple", "text_encoder.pad_multiple")? {
            config.pad_multiple = usize::try_from(positive(v, "text_encoder.pad_multiple")?)?;
        }
        if let Some(v) = int_field(text, "max_tokens", "text_encoder.max_tokens")? {
            let v = usize::try_from(positive(v, "text_encoder.max_tokens")?)?;
            config.max_tokens = v.min(MAX_TEXT_TOKENS);
        }

        let sampler = match metadata.get("sampler") {
            None | Some(Value::Null) => &empty,
            Some(Value::Object(map)) => map,
            Some(v) => bail!("FLUX.3 config.json `sampler` must be an object, got {v}"),
        };
        if let Some(v) = int_field(sampler, "steps", "sampler.steps")? {
            config.default_steps = u32::try_from(positive(v, "sampler.steps")?)?;
        }
        if let Some(v) = float_field(sampler, "guidance", "sampler.guidance")? {
            config.default_guidance = v as f32;
        }
        if let Some(v) = float_field(sampler, "alpha", "sampler.alpha")? {
            config.alpha = v;
        }
        config.validate()?;
        Ok(config)
    }

    /// `__post_init__` plus the checks the loader and sampler rely on.
    pub fn validate(&self) -> Result<()> {
        if self.hidden % self.heads != 0
            || self.axes_dim.iter().sum::<i32>() != self.hidden / self.heads
        {
            bail!(
                "FLUX.3 config.json `dit.axes_dim` {:?} must sum to the attention head dimension \
                 ({} / {})",
                self.axes_dim,
                self.hidden,
                self.heads
            );
        }
        if self.axes_dim.iter().any(|&d| d <= 0 || d % 2 != 0) {
            bail!(
                "FLUX.3 config.json `dit.axes_dim` {:?} must hold positive even sizes",
                self.axes_dim
            );
        }
        if !(self.mlp_ratio.is_finite() && self.mlp_ratio > 0.0) || self.mlp_hidden() < 1 {
            bail!(
                "FLUX.3 config.json `dit.mlp_ratio` must be positive, got {}",
                self.mlp_ratio
            );
        }
        if !(self.theta.is_finite() && self.theta > 0.0) {
            bail!(
                "FLUX.3 config.json `dit.theta` must be positive, got {}",
                self.theta
            );
        }
        if !self.image_rope_scale.is_finite() {
            bail!(
                "FLUX.3 config.json `dit.image_rope_scale` must be finite, got {}",
                self.image_rope_scale
            );
        }
        if self.text_layers.is_empty() || self.text_layers.contains(&0) {
            bail!(
                "FLUX.3 config.json `text_encoder.layers` must list layer numbers from 1, got {:?}",
                self.text_layers
            );
        }
        if !(self.default_guidance.is_finite() && self.default_guidance >= 0.0) {
            bail!(
                "FLUX.3 config.json `sampler.guidance` must be finite and non-negative, got {}",
                self.default_guidance
            );
        }
        if !(self.alpha.is_finite() && self.alpha > 0.0) {
            bail!(
                "FLUX.3 config.json `sampler.alpha` must be positive, got {}",
                self.alpha
            );
        }
        Ok(())
    }

    /// Read `<dir>/config.json`, refusing a package that is not FLUX.3.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let text = crate::models::sanitize_config_json(&text);
        let metadata: Value = serde_json::from_str(&text)
            .with_context(|| format!("cannot parse {}", path.display()))?;
        if !is_flux3_config(&metadata) {
            bail!("Not a FLUX.3 model package: {}", dir.display());
        }
        Self::from_value(&metadata)
    }

    /// Width of the SwiGLU hidden layer: `int(hidden * mlp_ratio)`.
    #[must_use]
    pub fn mlp_hidden(&self) -> i32 {
        (f64::from(self.hidden) * self.mlp_ratio) as i32
    }

    /// Attention head width.
    #[must_use]
    pub fn head_dim(&self) -> i32 {
        self.hidden / self.heads
    }

    /// The deepest tapped text layer: later layers are never loaded.
    #[must_use]
    pub fn last_text_layer(&self) -> usize {
        self.text_layers.iter().copied().max().unwrap_or(0)
    }

    /// `flux3-klein` for a flow map, `flux3-klein-base` otherwise.
    #[must_use]
    pub fn variant(&self) -> &'static str {
        if self.flow_map {
            "flux3-klein"
        } else {
            "flux3-klein-base"
        }
    }
}

/// Python truthiness of a JSON value, for `if metadata.get("quantization")`.
fn is_empty_json(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// Files a FLUX.3 package needs, as upstream `validate_model_layout` lists them.
pub struct Flux3Layout {
    pub root: PathBuf,
    pub transformer: PathBuf,
    pub vae: PathBuf,
    pub text_encoder: PathBuf,
}

impl Flux3Layout {
    /// Check every required file and report all the missing ones at once.
    pub fn from_dir(root: &Path) -> Result<Self> {
        let text_encoder = root.join("text_encoder");
        let has_shard = std::fs::read_dir(&text_encoder)
            .map(|entries| {
                entries
                    .filter_map(|e| e.ok())
                    .any(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            })
            .unwrap_or(false);
        let mut missing: Vec<&str> = Vec::new();
        for (path, label) in [
            ("model.safetensors", "model.safetensors"),
            ("ae.safetensors", "ae.safetensors"),
            ("text_encoder/config.json", "text_encoder/config.json"),
            ("text_encoder/tokenizer.json", "text_encoder/tokenizer.json"),
        ] {
            if !root.join(path).is_file() {
                missing.push(label);
            }
        }
        if !has_shard {
            missing.push("text_encoder/*.safetensors");
        }
        if !missing.is_empty() {
            bail!(
                "Missing FLUX.3 files under {}: {}",
                root.display(),
                missing.join(", ")
            );
        }
        Ok(Self {
            root: root.to_path_buf(),
            transformer: root.join("model.safetensors"),
            vae: root.join("ae.safetensors"),
            text_encoder,
        })
    }
}

#[cfg(test)]
#[path = "config_tests.rs"]
mod tests;
