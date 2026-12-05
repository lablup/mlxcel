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

//! The draft LoRA of Nemotron-Labs-Diffusion's self-speculative decoding.
//!
//! The checkpoint ships `linear_spec_lora/adapter_model.safetensors`, a PEFT
//! LoRA on every layer's `o_proj`
//! (`base_model.model.encoder.layers.{i}.self_attn.o_proj.lora_{A,B}.weight`).
//! The draft forward adds `scale * ((x @ A^T) @ B^T)` to each `o_proj`
//! output; the verify forward and the autoregressive path never see it, so
//! the adapter is kept beside the weights and not fused. A port of mlx-vlm's
//! `DraftLoRALinear` and `load_linear_spec_lora`.
//!
//! The server-wide runtime LoRA (`crate::lora`) is not reused: its
//! `adapter_config.json` is mlx-lm's nested layout, not PEFT's top-level `r`
//! / `lora_alpha`, and it stages its terms at weight load, which cannot be on
//! for one forward and off for the next.

use std::path::{Path, PathBuf};

use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use serde_json::Value;

/// The adapter directory inside the checkpoint.
pub const ADAPTER_DIR: &str = "linear_spec_lora";
/// The adapter weights inside [`ADAPTER_DIR`].
pub const ADAPTER_FILE: &str = "adapter_model.safetensors";
/// The adapter's PEFT config inside [`ADAPTER_DIR`].
pub const ADAPTER_CONFIG: &str = "adapter_config.json";

/// The fields of PEFT's `adapter_config.json` the draft LoRA depends on.
#[derive(Debug, Clone, Deserialize)]
pub struct PeftLoraConfig {
    pub r: usize,
    pub lora_alpha: f32,
    #[serde(default)]
    pub target_modules: Value,
    #[serde(default)]
    pub use_rslora: bool,
    #[serde(default)]
    pub use_dora: bool,
}

impl PeftLoraConfig {
    /// Refuse what the draft forward does not implement.
    fn validate(&self) -> Result<(), String> {
        if self.r == 0 {
            return Err("r must be positive".to_string());
        }
        if i32::try_from(self.r).is_err() {
            return Err(format!("r = {} does not fit in 32 bits", self.r));
        }
        if !self.lora_alpha.is_finite() || self.lora_alpha <= 0.0 {
            return Err(format!(
                "lora_alpha must be finite and positive, got {}",
                self.lora_alpha
            ));
        }
        if self.use_rslora {
            return Err("use_rslora = true is not supported".to_string());
        }
        if self.use_dora {
            return Err("use_dora = true is not supported".to_string());
        }
        let targets: Vec<&str> = match &self.target_modules {
            Value::String(name) => vec![name.as_str()],
            Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if targets != ["o_proj"] {
            return Err(format!(
                "target_modules {:?} is not supported (expected [\"o_proj\"])",
                self.target_modules
            ));
        }
        Ok(())
    }
}

/// Dtype, output width and input width of an `o_proj`. A quantized linear
/// reports its scales' dtype, as the reference's `DraftLoRALinear` does.
pub(super) fn o_proj_layout(linear: &UnifiedLinear) -> Result<(i32, i32, i32), String> {
    if let UnifiedLinear::Regular(dense) = linear {
        let shape = mlxcel_core::array_shape(&dense.weight);
        return Ok((mlxcel_core::array_dtype(&dense.weight), shape[0], shape[1]));
    }
    let weight = linear
        .as_quantized_weight()
        .ok_or("o_proj is neither a dense nor a quantized linear")?;
    if weight.bits <= 0 {
        return Err(format!(
            "o_proj quantization reports {} bits per weight",
            weight.bits
        ));
    }
    let shape = mlxcel_core::array_shape(&weight.weight);
    Ok((
        mlxcel_core::array_dtype(&weight.scales),
        shape[0],
        shape[1] * 32 / weight.bits,
    ))
}

/// The draft LoRA: per layer `A^T` `[in, r]` and `B^T` `[r, out]` in the
/// `o_proj` dtype, and the scale `lora_alpha / r`.
pub struct NldDraftLora {
    layers: Vec<(UniquePtr<MlxArray>, UniquePtr<MlxArray>)>,
    scale: f32,
}

impl NldDraftLora {
    /// The adapter weights path under a checkpoint directory.
    pub fn adapter_path(model_dir: &Path) -> PathBuf {
        model_dir.join(ADAPTER_DIR).join(ADAPTER_FILE)
    }

    /// Load the adapter of `model_dir` for a decoder whose `o_proj` layouts
    /// (see [`o_proj_layout`]) are `layouts`, one per layer.
    pub(super) fn load(model_dir: &Path, layouts: &[(i32, i32, i32)]) -> Result<Self, String> {
        let dir = model_dir.join(ADAPTER_DIR);
        let weights_path = Self::adapter_path(model_dir);
        let missing = |what: &str| {
            format!(
                "Nemotron-Labs-Diffusion self-speculative decoding needs the draft LoRA at {}: {what}",
                weights_path.display()
            )
        };
        if !dir.is_dir() {
            return Err(missing("the linear_spec_lora directory is missing"));
        }
        if !weights_path.is_file() {
            return Err(missing("the file is missing"));
        }
        let config_path = dir.join(ADAPTER_CONFIG);
        let config = std::fs::read_to_string(&config_path)
            .map_err(|e| missing(&format!("cannot read {}: {e}", config_path.display())))?;
        let config: PeftLoraConfig = serde_json::from_str(&config)
            .map_err(|e| missing(&format!("cannot parse {}: {e}", config_path.display())))?;
        let weights = mlxcel_core::weights::load_safetensors(&weights_path)
            .map_err(|e| missing(&format!("cannot load it: {e}")))?;
        Self::from_weights(&weights, &config, layouts).map_err(|e| missing(&e))
    }

    /// Build from PEFT-keyed adapter weights.
    pub(super) fn from_weights(
        weights: &WeightMap,
        config: &PeftLoraConfig,
        layouts: &[(i32, i32, i32)],
    ) -> Result<Self, String> {
        config.validate()?;
        let rank = i32::try_from(config.r)
            .map_err(|_| format!("r = {} does not fit in 32 bits", config.r))?;
        let mut layers = Vec::with_capacity(layouts.len());
        for (index, &(dt, out_dim, in_dim)) in layouts.iter().enumerate() {
            let prefix = format!("base_model.model.encoder.layers.{index}.self_attn.o_proj");
            let fetch = |name: &str, want: [i32; 2]| {
                let key = format!("{prefix}.{name}.weight");
                let tensor = weights
                    .get(&key)
                    .ok_or_else(|| format!("the adapter has no tensor {key}"))?;
                let shape = mlxcel_core::array_shape(tensor);
                if shape != want {
                    return Err(format!(
                        "{key} has shape {shape:?}, expected {want:?} for r = {rank}"
                    ));
                }
                // Stored as PEFT's `[out, in]`; the draft multiplies on the right.
                let transposed = mlxcel_core::transpose_axes(tensor, &[1, 0]);
                let cast = mlxcel_core::astype(&transposed, dt);
                mlxcel_core::eval(&cast);
                Ok(cast)
            };
            let a = fetch("lora_A", [rank, in_dim])?;
            let b = fetch("lora_B", [out_dim, rank])?;
            layers.push((a, b));
        }
        Ok(Self {
            layers,
            scale: config.lora_alpha / config.r as f32,
        })
    }

    /// The scale `lora_alpha / r`.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// `y + astype(scale * ((x @ A^T.astype(x)) @ B^T.astype(x)), y.dtype)`
    /// for layer `index`, where `y` is `o_proj(x)`.
    pub(super) fn apply(&self, index: usize, x: &MlxArray, y: &MlxArray) -> UniquePtr<MlxArray> {
        let (a, b) = &self.layers[index];
        let dt = mlxcel_core::array_dtype(x);
        let a = mlxcel_core::astype(a, dt);
        let b = mlxcel_core::astype(b, dt);
        let z = mlxcel_core::matmul(&mlxcel_core::matmul(x, &a), &b);
        let z = mlxcel_core::multiply(&z, &mlxcel_core::full_f32(&[], self.scale, dt));
        mlxcel_core::add(y, &mlxcel_core::astype(&z, mlxcel_core::array_dtype(y)))
    }
}
