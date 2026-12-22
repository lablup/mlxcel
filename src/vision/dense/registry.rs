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

//! Dense-prediction family registry.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::predictor::DensePredictor;

pub type FamilyLoader = fn(&Path) -> Result<Box<dyn DensePredictor>>;

/// One checkpoint `model_type` to predictor-constructor mapping.
#[derive(Debug, Clone, Copy)]
pub struct DenseFamily {
    pub model_type: &'static str,
    /// Whether this family accepts text and box prompts through `mlxcel predict`.
    pub supports_prompts: bool,
    pub supports_sidecars: bool,
    pub load: FamilyLoader,
}

/// Families this build can execute. Model implementation issues add rows here.
pub static FAMILIES: &[DenseFamily] = &[
    DenseFamily {
        model_type: "sam3d_body",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::sam3d_body::load,
    },
    DenseFamily {
        model_type: "sam3d_objects",
        supports_prompts: false,
        supports_sidecars: true,
        load: super::sam3d_objects::load,
    },
    DenseFamily {
        model_type: "idol",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::idol::load,
    },
    DenseFamily {
        model_type: "dinov2",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::dinov2::Dinov2Predictor::load,
    },
    DenseFamily {
        model_type: "dinov2_with_registers",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::dinov2::Dinov2Predictor::load,
    },
    DenseFamily {
        model_type: "moge3",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::moge3::load,
    },
    DenseFamily {
        model_type: "sapiens2",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::sapiens2::load,
    },
    DenseFamily {
        model_type: "video_depth_anything",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::video_depth_anything::load,
    },
    DenseFamily {
        model_type: "depth_pro_2",
        supports_prompts: false,
        supports_sidecars: false,
        load: super::depth_pro_2::load,
    },
    DenseFamily {
        model_type: "sam3_video",
        supports_prompts: true,
        supports_sidecars: false,
        load: super::sam3::load,
    },
    DenseFamily {
        model_type: "sam3",
        supports_prompts: true,
        supports_sidecars: false,
        load: super::sam3::load,
    },
    DenseFamily {
        model_type: "sam3.1_video",
        supports_prompts: true,
        supports_sidecars: false,
        load: super::sam3_1::load,
    },
    DenseFamily {
        model_type: "sam3.1",
        supports_prompts: true,
        supports_sidecars: false,
        load: super::sam3_1::load,
    },
];

/// Dense checkpoint types recognized even before their model ports land.
pub const KNOWN_MODEL_TYPES: &[&str] = &[
    "depth_pro_2",
    "dinov2",
    "dinov2_with_registers",
    "idol",
    "moge3",
    "sam3",
    "sam3_video",
    "sam3.1",
    "sam3.1_video",
    "sam3d_objects",
    "sam3d_body",
    "sapiens2",
    "video_depth_anything",
];

pub fn is_dense_model_type(model_type: &str) -> bool {
    KNOWN_MODEL_TYPES.contains(&model_type.to_ascii_lowercase().as_str())
}

/// Dense configuration files are small metadata, with a fixed 8 MiB read ceiling.
/// Read through one stable handle and enforce the limit again if the file grows.
pub(super) fn read_checkpoint_config<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    use std::io::Read;
    const LIMIT: u64 = 8 * 1024 * 1024;
    let config_path = path.join("config.json");
    let file = std::fs::File::open(&config_path)
        .with_context(|| format!("read {}", config_path.display()))?;
    let metadata = file.metadata()?;
    anyhow::ensure!(metadata.is_file(), "dense config must be a regular file");
    anyhow::ensure!(metadata.len() <= LIMIT, "dense config exceeds 8 MiB limit");
    let mut raw = Vec::new();
    raw.try_reserve_exact(usize::try_from(metadata.len())?)
        .context("reserve dense config")?;
    file.take(LIMIT + 1)
        .read_to_end(&mut raw)
        .with_context(|| format!("read {}", config_path.display()))?;
    anyhow::ensure!(
        raw.len() as u64 <= LIMIT,
        "dense config exceeds 8 MiB limit"
    );
    serde_json::from_slice(&crate::models::sanitize_config_json_bytes(&raw))
        .with_context(|| format!("parse {}", config_path.display()))
}

fn checkpoint_model_type(path: &Path) -> Result<String> {
    let config_path = path.join("config.json");
    let config: Value = read_checkpoint_config(path)?;
    // `speridlabs/idol` publishes no `model_type`; its network layout names it.
    if super::idol::is_idol_config(&config) {
        return Ok("idol".into());
    }
    config
        .get("model_type")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .ok_or_else(|| anyhow::anyhow!("model_type not found in {}", config_path.display()))
}

pub fn resolve_family<'a>(path: &Path, families: &'a [DenseFamily]) -> Result<&'a DenseFamily> {
    let model_type = checkpoint_model_type(path)?;
    if !is_dense_model_type(&model_type) {
        bail!("checkpoint model_type `{model_type}` is not a recognized dense-prediction family");
    }
    families
        .iter()
        .find(|family| family.model_type == model_type)
        .ok_or_else(|| {
            anyhow::anyhow!("dense-prediction family {model_type} is not supported by this build")
        })
}

pub fn load_dense_model(path: &Path) -> Result<Box<dyn DensePredictor>> {
    load_dense_model_from(path, FAMILIES)
}

pub fn load_dense_model_from(
    path: &Path,
    families: &[DenseFamily],
) -> Result<Box<dyn DensePredictor>> {
    (resolve_family(path, families)?.load)(path)
}

#[cfg(test)]
#[path = "registry_tests.rs"]
mod tests;
