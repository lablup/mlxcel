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

//! The Muse Glimmer 1.5 INT4 DFlash2 drafter
//! (`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant`, issue #4133).
//!
//! The drafter is a `DFlash2DraftModel` whose 36 linears ship in the 1.5
//! release's packed `fractional_q4` layout (4-bit codes, FP16 scale and
//! fractional zero point per 256 weights), the format of the 1.5 INT4 target
//! (issue #4129). Core's DFlash2 loader reads dense and MLX affine
//! checkpoints only, so this crate converts the packed modules with the
//! target's converter ([`convert_fractional_q4_weights`], bit-exact MLX affine
//! 4-bit in groups of 128) and hands core the converted map under an affine
//! `quantization` block. The selector, convolutions and norms are BF16 and
//! pass through.

use std::path::Path;

use mlxcel_core::drafter::DrafterError;
use mlxcel_core::drafter::raon_dflash2::sanitize::sanitize_weights;
use mlxcel_core::drafter::raon_dflash2::{RaonDFlash2Config, RaonDFlash2Drafter};
use serde_json::{Value, json};

use super::muse_glimmer_fractional_q4::{
    MLX_GROUP_SIZE, check_packed_quantization, convert_fractional_q4_weights,
    declares_fractional_q4,
};

/// Whether `path` holds a DFlash2 drafter in the packed `fractional_q4`
/// layout.
///
/// Used by: `models::drafter_loader::load_drafter`.
pub(crate) fn is_fractional_q4_dflash2_dir(path: &Path) -> bool {
    read_config(path).is_ok_and(|config| {
        RaonDFlash2Config::is_raon_dflash2_config(&config) && declares_fractional_q4(&config)
    })
}

fn read_config(path: &Path) -> Result<Value, DrafterError> {
    let config_path = path.join("config.json");
    let text = mlxcel_core::weights::read_regular_file_bounded(
        &config_path,
        mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
    )
    .map_err(|e| DrafterError::ConfigIo {
        path: config_path.display().to_string(),
        source: std::io::Error::other(e),
    })?;
    let text = crate::models::sanitize_config_json(&text);
    serde_json::from_str(&text).map_err(|source| DrafterError::ConfigParse {
        path: config_path.display().to_string(),
        source,
    })
}

/// The config with its `fractional_q4` block replaced by the MLX affine
/// layout [`convert_fractional_q4_weights`] produces.
///
/// # Errors
/// [`DrafterError::LoadFailed`] when the block is not the release's packed
/// 4-bit, group-256 layout.
pub(crate) fn affine_config(mut config: Value) -> Result<Value, DrafterError> {
    check_packed_quantization(&config).map_err(|e| DrafterError::LoadFailed {
        reason: format!("Muse Glimmer DFlash2 drafter: {e}"),
    })?;
    let root = config
        .as_object_mut()
        .ok_or_else(|| DrafterError::LoadFailed {
            reason: "Muse Glimmer DFlash2 drafter config.json is not an object".to_string(),
        })?;
    root.remove("quantization_config");
    root.insert(
        "quantization".to_string(),
        json!({"group_size": MLX_GROUP_SIZE, "bits": 4, "mode": "affine"}),
    );
    Ok(config)
}

/// Load the packed `fractional_q4` DFlash2 drafter at `path`.
///
/// # Errors
/// [`DrafterError`] naming an unreadable config, a layout this loader does
/// not convert, or a tensor the drafter cannot use.
///
/// Used by: `models::drafter_loader::load_drafter`.
pub(crate) fn load_fractional_q4_dflash2(path: &Path) -> Result<RaonDFlash2Drafter, DrafterError> {
    let failed = |reason: String| DrafterError::LoadFailed { reason };
    let json = affine_config(read_config(path)?)?;
    let config = RaonDFlash2Config::from_json(&json).map_err(failed)?;
    let weights = mlxcel_core::weights::load_weights_from_dir(path).map_err(failed)?;
    let mut weights = convert_fractional_q4_weights(weights)
        .map_err(|e| failed(format!("Muse Glimmer DFlash2 drafter: {e}")))?;
    sanitize_weights(&mut weights, &config).map_err(failed)?;
    RaonDFlash2Drafter::from_weights(&weights, config)
}

#[cfg(test)]
#[path = "muse_glimmer_dflash2_tests.rs"]
mod tests;
