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

//! Config, weight loading and target pairing checks for the Mellum MTP
//! drafter ([`crate::models::mellum_mtp_drafter`], issue #3263).
//!
//! Two sources share one config shape: a `mellum` target checkpoint whose
//! root config is the text config and which keeps the head under `mtp.*`, and
//! a split `mellum_mtp` directory (upstream `MellumMTPSplitter`) whose
//! `text_config` is the target's and whose tensors are already stripped of
//! the `mtp.` prefix.

use std::path::Path;

use mlxcel_core::drafter::{DrafterError, MELLUM_MTP_MODEL_TYPE, NATIVE_MTP_TENSOR_PREFIX};
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::weights::WeightMap;
use serde_json::Value;

use crate::models::mellum::{ModelArgs, stack_experts};

/// The head's one layer, after the `mtp.` prefix is stripped.
pub(crate) const LAYER_PREFIX: &str = "layers.0";

/// Field naming the head's depth in the target's config.
const DEPTH_FIELD: &str = "num_nextn_predict_layers";

/// Largest verify width the Mellum MTP head accepts, from a split config's
/// `block_size` or a CLI / server `--draft-block-size`. Matches the other
/// MTP-style drafters' cap and bounds the per-round allocations.
pub const MAX_BLOCK_SIZE: usize = 16;

/// Refuse a verify width above [`MAX_BLOCK_SIZE`], naming where it came from.
pub fn check_block_size(block_size: usize, source: &str) -> Result<(), String> {
    if block_size > MAX_BLOCK_SIZE {
        return Err(format!(
            "{MELLUM_MTP_MODEL_TYPE} drafter: {source} {block_size} exceeds the maximum block \
             size {MAX_BLOCK_SIZE}"
        ));
    }
    Ok(())
}

/// Every tensor the head reads starts with one of these.
const KNOWN_ROOTS: [&str; 5] = [
    "fc.",
    "pre_fc_norm_embedding.",
    "pre_fc_norm_hidden.",
    "norm.",
    "layers.0.",
];

/// The drafter's config: the target's text config plus the verify width.
#[derive(Debug, Clone)]
pub struct MellumMtpConfig {
    /// The parsed config file, for the load-time dtype policy.
    pub raw: Value,
    text: ModelArgs,
    /// Upstream `ModelConfig.block_size`: the depth plus one (2).
    pub block_size: usize,
}

impl MellumMtpConfig {
    /// From a `mellum` target checkpoint's root config.
    pub fn from_target_dir(path: &Path) -> Result<Self, DrafterError> {
        let raw = read_config(path)?;
        let block_size = check_depth(&raw, path)? + 1;
        let text = parse_text(&raw, path)?;
        Ok(Self {
            raw,
            text,
            block_size,
        })
    }

    /// From a split `mellum_mtp` directory: `text_config` carries the
    /// target's config, `block_size` the verify width (default 2).
    pub fn from_split_dir(path: &Path) -> Result<Self, DrafterError> {
        let raw = read_config(path)?;
        let text_value = raw.get("text_config").cloned().ok_or_else(|| {
            DrafterError::Config(format!(
                "{MELLUM_MTP_MODEL_TYPE} drafter at {}: config.json has no text_config",
                path.display()
            ))
        })?;
        check_depth(&text_value, path)?;
        let text = parse_text(&text_value, path)?;
        let block_size = raw
            .get("block_size")
            .and_then(Value::as_u64)
            .map_or(2, |n| usize::try_from(n).unwrap_or(usize::MAX));
        check_block_size(block_size, "config block_size").map_err(DrafterError::Config)?;
        Ok(Self {
            raw,
            text,
            block_size,
        })
    }

    /// The target's text config.
    pub fn text(&self) -> &ModelArgs {
        &self.text
    }

    /// The config the head's one layer is built from: upstream
    /// `replace(text, num_hidden_layers=1, layer_types=[layer_types[0]])`.
    pub fn layer_args(&self) -> ModelArgs {
        let mut args = self.text.clone();
        args.num_hidden_layers = 1;
        args.layer_types.truncate(1);
        if let Some(types) = args.mlp_layer_types.as_mut() {
            types.truncate(1);
        }
        args
    }
}

fn read_config(path: &Path) -> Result<Value, DrafterError> {
    let cfg_path = path.join("config.json");
    let bytes = std::fs::read(&cfg_path).map_err(|e| DrafterError::ConfigIo {
        path: cfg_path.display().to_string(),
        source: e,
    })?;
    serde_json::from_slice(&crate::models::sanitize_config_json_bytes(&bytes)).map_err(|e| {
        DrafterError::ConfigParse {
            path: cfg_path.display().to_string(),
            source: e,
        }
    })
}

fn parse_text(value: &Value, path: &Path) -> Result<ModelArgs, DrafterError> {
    let text: ModelArgs =
        serde_json::from_value(value.clone()).map_err(|e| DrafterError::ConfigParse {
            path: path.join("config.json").display().to_string(),
            source: e,
        })?;
    if text.layer_types.is_empty() {
        return Err(DrafterError::Config(format!(
            "{MELLUM_MTP_MODEL_TYPE} drafter at {}: layer_types is empty, so the head's layer \
             type (layer_types[0]) is undefined",
            path.display()
        )));
    }
    Ok(text)
}

/// Upstream requires exactly one prediction layer; refuse any other depth by
/// the field's name.
fn check_depth(text: &Value, path: &Path) -> Result<usize, DrafterError> {
    match text.get(DEPTH_FIELD).and_then(Value::as_u64) {
        Some(1) => Ok(1),
        other => Err(DrafterError::Config(format!(
            "{MELLUM_MTP_MODEL_TYPE} drafter at {}: {DEPTH_FIELD} = {}, but the Mellum MTP head \
             runs exactly one prediction layer ({DEPTH_FIELD} = 1)",
            path.display(),
            other.map_or_else(|| "missing".to_string(), |n| n.to_string()),
        ))),
    }
}

/// Upstream `sanitize`: strip the `mtp.` prefix, then stack the layer's
/// per-expert projections into `switch_mlp` as the target's sanitize does.
/// The norms are kept as stored: no `+1` shift.
pub fn sanitize_weights(weights: &mut WeightMap, args: &ModelArgs) -> Result<(), String> {
    let keys: Vec<String> = weights.keys().cloned().collect();
    for key in keys {
        if let Some(stripped) = key.strip_prefix(NATIVE_MTP_TENSOR_PREFIX) {
            let stripped = stripped.to_string();
            let value = weights.remove(&key).expect("key just enumerated");
            weights.insert(stripped, value);
        }
    }
    if weights.contains_key(&format!("{LAYER_PREFIX}.mlp.experts.0.up_proj.weight")) {
        crate::models::switch_layers::with_stack_cache(weights, |weights, materialized| {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                stack_experts(weights, LAYER_PREFIX, proj, args.num_experts, materialized)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Sanitize, then apply the target loader's load-time dtype policy so the
/// head runs in the target's activation dtype.
fn prepare_weights(weights: &mut WeightMap, config: &MellumMtpConfig) -> Result<(), DrafterError> {
    sanitize_weights(weights, config.text())
        .map_err(|reason| DrafterError::WeightLoad { reason })?;
    if crate::models::sanitize::bf16_to_f16_at_load(
        config.text().quantization.is_some(),
        Some(&config.raw),
    ) {
        let _ = crate::models::sanitize::convert_bf16_weights(weights);
    }
    Ok(())
}

/// Config and prepared weights of a split `mellum_mtp` directory.
pub fn load_split_dir(path: &Path) -> Result<(MellumMtpConfig, WeightMap), DrafterError> {
    let config = MellumMtpConfig::from_split_dir(path)?;
    let mut weights = mlxcel_core::weights::load_weights_from_dir(path)
        .map_err(|reason| DrafterError::WeightLoad { reason })?;
    prepare_weights(&mut weights, &config)?;
    Ok((config, weights))
}

/// Config and prepared head weights of a `mellum` target checkpoint. Only
/// `mtp.*` tensors are loaded, and with an index only their shards are
/// opened.
pub fn load_target_dir(path: &Path) -> Result<(MellumMtpConfig, WeightMap), DrafterError> {
    let config = MellumMtpConfig::from_target_dir(path)?;
    let mut weights = mlxcel_core::weights::load_weights_from_dir_index_filtered(
        path,
        mlxcel_core::drafter::is_native_mtp_tensor_name,
    )
    .map_err(|reason| DrafterError::WeightLoad { reason })?;
    if weights.is_empty() {
        return Err(DrafterError::NoEmbeddedMtpHead {
            path: path.display().to_string(),
        });
    }
    let resident_bytes: usize = weights.values().map(|w| mlxcel_core::array_nbytes(w)).sum();
    tracing::info!(
        drafter = %path.display(),
        tensors = weights.len(),
        resident_gib = format!("{:.2}", resident_bytes as f64 / f64::from(1u32 << 30)),
        "mellum_mtp drafter: loading the target checkpoint's bundled mtp.* head"
    );
    prepare_weights(&mut weights, &config)?;
    Ok((config, weights))
}

/// Tensors no module reads are logged, not refused: a stray auxiliary tensor
/// must not turn a working drafter into a load error.
pub(crate) fn warn_unknown_keys(weights: &WeightMap) {
    let mut unknown: Vec<&String> = weights
        .keys()
        .filter(|key| !KNOWN_ROOTS.iter().any(|root| key.starts_with(root)))
        .collect();
    if unknown.is_empty() {
        return;
    }
    unknown.sort();
    let shown: Vec<&str> = unknown.iter().take(5).map(|s| s.as_str()).collect();
    tracing::warn!(
        count = unknown.len(),
        first = ?shown,
        "mellum_mtp drafter: tensors no module reads were left in the checkpoint"
    );
}

/// The target's hidden size and vocabulary must equal the head's: the head
/// consumes the target's hidden and proposes ids the target verifies
/// (upstream `validate_target_compatibility`). Each refusal names the field.
pub(crate) fn validate_target(
    text: &ModelArgs,
    target: &dyn LanguageModel,
) -> Result<(), DrafterError> {
    let expected_hidden = text.hidden_size as i32;
    let sentinel = mlxcel_core::from_slice_i32(&[0_i32], &[1, 1]);
    let embedded = target
        .embed_tokens(&sentinel)
        .ok_or(DrafterError::TargetMissingFeature {
            feature: "embed_tokens",
        })?;
    let target_hidden = mlxcel_core::array_shape(&embedded)
        .last()
        .copied()
        .unwrap_or(0);
    if target_hidden != expected_hidden {
        return Err(DrafterError::BindFailed {
            reason: format!(
                "{MELLUM_MTP_MODEL_TYPE} drafter is incompatible with this target: drafter \
                 hidden_size = {expected_hidden} but the target's hidden size = {target_hidden}; \
                 pair the head with the checkpoint it was trained with"
            ),
        });
    }
    let drafter_vocab = text.vocab_size as i32;
    let zero_hidden = mlxcel_core::zeros(&[1, 1, target_hidden], mlxcel_core::dtype::FLOAT32);
    let logits = match target.lm_head_module() {
        Some(lm) => lm.forward(&zero_hidden),
        None => match target.embed_tokens_module() {
            Some(embed) => embed.as_linear(&zero_hidden),
            None => return Ok(()),
        },
    };
    let target_vocab = mlxcel_core::array_shape(&logits)
        .last()
        .copied()
        .unwrap_or(0);
    if target_vocab != drafter_vocab {
        return Err(DrafterError::BindFailed {
            reason: format!(
                "{MELLUM_MTP_MODEL_TYPE} drafter vocabulary is incompatible with this target: \
                 drafter vocab_size = {drafter_vocab} but the target vocabulary = {target_vocab}"
            ),
        });
    }
    Ok(())
}
