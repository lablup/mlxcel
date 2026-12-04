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

//! FLUX.3 weight loading.
//!
//! A port of `load_transformer` and `load_vae` in
//! <https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/flux3/weights.py>.
//! The transformer is the root `model.safetensors` under BFL's names, loaded
//! strictly and cast to bf16. The autoencoder is `ae.safetensors`, also under
//! BFL's names; its architecture is the FLUX.2 VAE, so instead of a second
//! implementation its tensors are renamed to the Diffusers names
//! [`Flux2Vae`] reads (`vae/config.json` in the published package declares
//! `AutoencoderKLFlux2`), the 1x1 attention convolutions become the linear
//! projections Diffusers stores, `num_batches_tracked` is dropped, and the
//! VAE runs in f32.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{UniquePtr, dtype};

use super::config::Flux3Config;
use super::transformer::Flux3Transformer;
use crate::imagegen::{Flux2Vae, Flux2VaeConfig};

/// Load `model.safetensors` strictly, as `compute_dtype`.
pub fn load_transformer(
    path: &Path,
    config: &Flux3Config,
    compute_dtype: i32,
) -> Result<Flux3Transformer> {
    let raw = mlxcel_core::weights::load_safetensors(path)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("cannot load FLUX.3 transformer weights {}", path.display()))?;
    Flux3Transformer::from_weights(config.clone(), raw, compute_dtype)
}

/// The Diffusers name of an `ae.safetensors` tensor, `Ok(None)` for one the
/// VAE does not use (`num_batches_tracked`). `levels` is the number of
/// resolution levels (4); BFL numbers the decoder's levels from the output
/// side, Diffusers from the input side.
pub fn bfl_vae_key(key: &str, levels: usize) -> Result<Option<String>> {
    if key.ends_with(".num_batches_tracked") {
        return Ok(None);
    }
    let parts: Vec<&str> = key.split('.').collect();
    let unknown = || anyhow::anyhow!("unknown FLUX.3 autoencoder tensor {key}");
    let resnet = |rest: &[&str]| -> String {
        let mut rest: Vec<&str> = rest.to_vec();
        if rest.first() == Some(&"nin_shortcut") {
            rest[0] = "conv_shortcut";
        }
        rest.join(".")
    };
    let mapped = match parts.as_slice() {
        ["bn", rest @ ..] => format!("bn.{}", rest.join(".")),
        ["encoder", "quant_conv", rest @ ..] => format!("quant_conv.{}", rest.join(".")),
        ["decoder", "post_quant_conv", rest @ ..] => format!("post_quant_conv.{}", rest.join(".")),
        [
            side @ ("encoder" | "decoder"),
            name @ ("conv_in" | "conv_out"),
            rest @ ..,
        ] => {
            format!("{side}.{name}.{}", rest.join("."))
        }
        [side @ ("encoder" | "decoder"), "norm_out", rest @ ..] => {
            format!("{side}.conv_norm_out.{}", rest.join("."))
        }
        [
            side @ ("encoder" | "decoder"),
            "mid",
            block @ ("block_1" | "block_2"),
            rest @ ..,
        ] => {
            let index = if *block == "block_1" { 0 } else { 1 };
            format!("{side}.mid_block.resnets.{index}.{}", resnet(rest))
        }
        [
            side @ ("encoder" | "decoder"),
            "mid",
            "attn_1",
            name,
            rest @ ..,
        ] => {
            let name = match *name {
                "norm" => "group_norm",
                "q" => "to_q",
                "k" => "to_k",
                "v" => "to_v",
                "proj_out" => "to_out.0",
                _ => return Err(unknown()),
            };
            format!("{side}.mid_block.attentions.0.{name}.{}", rest.join("."))
        }
        ["encoder", "down", level, "block", j, rest @ ..] => {
            format!("encoder.down_blocks.{level}.resnets.{j}.{}", resnet(rest))
        }
        ["encoder", "down", level, "downsample", "conv", rest @ ..] => {
            format!(
                "encoder.down_blocks.{level}.downsamplers.0.conv.{}",
                rest.join(".")
            )
        }
        [
            "decoder",
            "up",
            level,
            kind @ ("block" | "upsample"),
            rest @ ..,
        ] => {
            let level: usize = level.parse().map_err(|_| unknown())?;
            if level >= levels {
                return Err(unknown());
            }
            let flipped = levels - 1 - level;
            match (*kind, rest) {
                ("block", [j, rest @ ..]) => {
                    format!("decoder.up_blocks.{flipped}.resnets.{j}.{}", resnet(rest))
                }
                ("upsample", ["conv", rest @ ..]) => {
                    format!(
                        "decoder.up_blocks.{flipped}.upsamplers.0.conv.{}",
                        rest.join(".")
                    )
                }
                _ => return Err(unknown()),
            }
        }
        _ => return Err(unknown()),
    };
    Ok(Some(mapped))
}

/// Rename `ae.safetensors` tensors to Diffusers names; the attention's 1x1
/// convolution kernels `[C, C, 1, 1]` become `[C, C]` linear weights.
pub fn bfl_vae_to_diffusers(raw: WeightMap, levels: usize) -> Result<WeightMap> {
    let mut out = WeightMap::new();
    for (key, value) in raw {
        let Some(name) = bfl_vae_key(&key, levels)? else {
            continue;
        };
        let is_attention_proj = name.contains(".attentions.0.to_") && name.ends_with(".weight");
        let shape = mlxcel_core::array_shape(&value);
        let value: UniquePtr<_> = if is_attention_proj && shape.len() == 4 {
            if shape[2] != 1 || shape[3] != 1 {
                bail!("FLUX.3 autoencoder tensor {key} is not a 1x1 kernel: {shape:?}");
            }
            mlxcel_core::reshape(&value, &[shape[0], shape[1]])
        } else {
            value
        };
        if out.insert(name.clone(), value).is_some() {
            bail!("two FLUX.3 autoencoder tensors map to {name}");
        }
    }
    Ok(out)
}

/// Load `ae.safetensors` as the FLUX.2 VAE (with its encoder) in f32.
pub fn load_vae(path: &Path) -> Result<Flux2Vae> {
    let raw = mlxcel_core::weights::load_safetensors(path)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("cannot load FLUX.3 autoencoder {}", path.display()))?;
    let config = Flux2VaeConfig::default();
    let weights = bfl_vae_to_diffusers(raw, config.block_out_channels.len())?;
    Flux2Vae::from_raw_weights(config, weights, true, dtype::FLOAT32)
}

#[cfg(test)]
#[path = "weights_tests.rs"]
mod tests;
