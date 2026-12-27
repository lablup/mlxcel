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

//! DeepSeek-OCR loaders. V1: SAM + CLIP towers, linear projector,
//! `image_newline` / `view_separator`. V2: SAM (896-channel compressor) + Qwen2
//! query resampler, linear projector, `view_separator`. Both feed the shared
//! DeepSeek MoE text decoder.

use anyhow::Result;
use serde_json::json;
use std::path::Path;

use crate::LoadedModel;
use crate::models;
use crate::vision;
use crate::vision::encoders::deepseekocr_clip::{ClipConfig, ClipEncoder};
use crate::vision::encoders::deepseekocr_qwen2::{Qwen2Resampler, Qwen2ResamplerConfig};
use crate::vision::encoders::deepseekocr_sam::{SamConfig, SamEncoder};
use crate::vision::processors::deepseekocr::DeepSeekOcrProcessor;
use crate::vision::unlimited_ocr::UnlimitedOcrVlModel;
use crate::vision::unlimited_ocr_dash::{DashParams, is_dash_config};
use crate::vision::unlimited_ocr_dash_attention::DashRouter;
use mlxcel_core::layers::UnifiedLinear;
use mlxcel_core::weights::WeightMap;

use super::{load_vlm_weights_common, read_sanitized_vlm_config, strip_language_model_prefix};

const IMAGE_TOKEN_ID: i32 = 128815;
const N_EMBED: i32 = 1280;

fn is_param_or_sidecar(key: &str, base: &str) -> bool {
    key == base || key == format!("{base}.scales") || key == format!("{base}.biases")
}

fn rename_param_or_sidecar(key: &str, source: &str, target: &str) -> Option<String> {
    if key == source {
        Some(target.to_string())
    } else if key == format!("{source}.scales") {
        Some(format!("{target}.scales"))
    } else if key == format!("{source}.biases") {
        Some(format!("{target}.biases"))
    } else {
        None
    }
}

fn load_required_vector(
    weights: &WeightMap,
    key: &str,
    width: i32,
    group_size: i32,
    bits: i32,
    missing: &str,
) -> Result<mlxcel_core::UniquePtr<mlxcel_core::MlxArray>> {
    if !weights.contains_key(key) && !weights.contains_key(&format!("{key}.scales")) {
        anyhow::bail!("{missing}");
    }
    crate::vision::weights::load_dense_param(weights, key, &[width], Some((group_size, bits)))
        .map_err(anyhow::Error::msg)
}

/// Rename the misspelled `view_seperator` and strip a leading `model.` from the
/// vision / projector keys (layout B). Layout A keys are already canonical, so
/// this is a no-op there.
fn remap_deepseekocr_weights(weights: WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (k, v) in weights {
        let key = if let Some(key) =
            rename_param_or_sidecar(&k, "model.view_seperator", "view_separator")
                .or_else(|| rename_param_or_sidecar(&k, "view_seperator", "view_separator"))
        {
            key
        } else if let Some(rest) = k.strip_prefix("model.") {
            if rest.starts_with("sam_model.")
                || rest.starts_with("vision_model.")
                || rest.starts_with("projector.")
                || is_param_or_sidecar(rest, "image_newline")
                || is_param_or_sidecar(rest, "view_separator")
            {
                rest.to_string()
            } else {
                k
            }
        } else {
            k
        };
        out.insert(key, v);
    }
    out
}

/// Build the shared DeepSeek v1 text-decoder args out of a DeepSeek-OCR-family
/// `config.json`.
///
/// All three loaders in this file need the identical two-step fixup, because
/// their `language_config` sub-config declares neither a `model_type` nor a
/// `quantization` block: default the former to `"deepseek"`, and inherit the
/// root block for the latter unless the sub-config declared one of its own.
///
/// It lives in one function rather than inline at each call site because of
/// issue #975. The inheritance was already written three times and already
/// correct three times, but `deepseek::ModelArgs` had no nested `quantization`
/// field, so serde dropped the inherited block on all three and
/// `args.group_size()` / `args.bits()` returned the hardcoded `64` / `4` for
/// every DeepSeek-OCR checkpoint no matter what it declared. A single funnel
/// with a test over it makes that failure mode reproducible without a
/// checkpoint on disk, and keeps the three from drifting apart.
///
/// `family` names the caller in the parse error so the message still points at
/// the right loader.
///
/// Used by: load_deepseekocr_vlm, load_unlimited_ocr_vlm, load_deepseekocr_2_vlm
fn deepseekocr_language_args(
    full_config: &serde_json::Value,
    family: &str,
) -> Result<models::deepseek::ModelArgs> {
    let mut lc = full_config
        .get("language_config")
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing language_config in {} config", family))?;
    if let Some(obj) = lc.as_object_mut() {
        obj.entry("model_type".to_string())
            .or_insert_with(|| json!("deepseek"));
        if !obj.contains_key("quantization")
            && let Some(q) = full_config.get("quantization")
        {
            obj.insert("quantization".to_string(), q.clone());
        }
    }
    serde_json::from_value(lc)
        .map_err(|e| anyhow::anyhow!("Failed to parse {} language_config: {}", family, e))
}

/// The CLIP encoder-layer eps a checkpoint declares in
/// `vision_config.layer_norm_eps`, if any. mlx-vlm builds `VisionConfig` with
/// `from_dict`, so a declared value overrides the dataclass default; the
/// released DeepSeek-OCR and Unlimited-OCR checkpoints declare none. A value
/// that is not a positive finite number is ignored.
fn declared_clip_layer_norm_eps(full_config: &serde_json::Value) -> Option<f32> {
    let eps = full_config
        .get("vision_config")?
        .get("layer_norm_eps")?
        .as_f64()?;
    (eps.is_finite() && eps > 0.0).then_some(eps as f32)
}

/// The CLIP encoder configuration [`load_deepseekocr_vlm`] builds: the
/// DeepSeek-OCR encoder layers normalize at eps 1e-5 (mlx-vlm
/// `deepseekocr/config.py` `VisionConfig.layer_norm_eps` since c6a0d788, and
/// the checkpoint's own `deepencoder.py`), which is the [`ClipConfig`] default,
/// unless `vision_config.layer_norm_eps` declares another value.
fn deepseekocr_clip_config(full_config: &serde_json::Value) -> ClipConfig {
    let base = ClipConfig::default();
    ClipConfig {
        layer_norm_eps: declared_clip_layer_norm_eps(full_config).unwrap_or(base.layer_norm_eps),
        ..base
    }
}

/// The CLIP encoder configuration [`load_unlimited_ocr_vlm`] builds. The
/// released Unlimited-OCR encoder layers normalize at the PyTorch default eps
/// 1e-5 (mlx-vlm `unlimited_ocr/config.py`, #3235). Neither
/// `baidu/Unlimited-OCR` nor `mlx-community/Unlimited-OCR-4bit` declares
/// `vision_config.layer_norm_eps`, so the upstream default is hardcoded and a
/// declared value overrides it, as in mlx-vlm. The default now equals
/// DeepSeek-OCR's; it stays explicit because each follows its own upstream
/// `config.py`.
fn unlimited_ocr_clip_config(full_config: &serde_json::Value) -> ClipConfig {
    ClipConfig {
        layer_norm_eps: declared_clip_layer_norm_eps(full_config).unwrap_or(1e-5),
        ..ClipConfig::default()
    }
}

pub(crate) fn load_deepseekocr_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let args = deepseekocr_language_args(&full_config, "DeepSeek-OCR")?;
    let (gs, bits) = (args.group_size(), args.bits());

    let weights = remap_deepseekocr_weights(load_vlm_weights_common(model_path, None)?);

    let sam =
        SamEncoder::from_weights_with_quant(&weights, "sam_model", SamConfig::default(), gs, bits)
            .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR SAM encoder: {}", e))?;
    let clip = ClipEncoder::from_weights(
        &weights,
        "vision_model",
        deepseekocr_clip_config(&full_config),
        gs,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR CLIP encoder: {}", e))?;
    let projector = UnifiedLinear::from_weights(&weights, "projector.layers", gs, bits)
        .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR projector: {}", e))?;
    let image_newline = load_required_vector(
        &weights,
        "image_newline",
        N_EMBED,
        gs,
        bits,
        "Missing image_newline",
    )?;
    let view_separator = load_required_vector(
        &weights,
        "view_separator",
        N_EMBED,
        gs,
        bits,
        "Missing view_separator",
    )?;

    // The text backbone consumes the `model.*` / `lm_head` keys (layout A ships
    // them under `language_model.`); the vision keys are already loaded by ref.
    let mut text_weights = strip_language_model_prefix(weights);
    let text_model =
        models::deepseek::DeepSeekModel::build_from_checkpoint(&mut text_weights, &args)
            .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR text model: {}", e))?;

    let vlm = vision::deepseekocr::DeepSeekOcrVlModel {
        text_model,
        sam,
        clip,
        projector,
        image_newline,
        view_separator,
        processor: DeepSeekOcrProcessor::default(),
        image_token_id: IMAGE_TOKEN_ID,
        eos_token_id: 1,
        n_embed: N_EMBED,
    };
    Ok(LoadedModel::DeepSeekOcrVLM(vlm))
}

const DEFAULT_SLIDING_WINDOW: i32 = 128;

/// Ring-cache window for Unlimited-OCR, from `language_config.sliding_window_size`.
///
/// Read off the untouched `full_config` rather than the args struct because
/// `deepseek::ModelArgs` has no field for it. Clamped to at least 1 so a
/// checkpoint declaring 0 or a negative window does not produce a degenerate
/// cache.
fn unlimited_ocr_sliding_window(full_config: &serde_json::Value) -> i32 {
    full_config
        .get("language_config")
        .and_then(|lc| lc.get("sliding_window_size"))
        .and_then(|v| v.as_i64())
        .map(|v| v as i32)
        .unwrap_or(DEFAULT_SLIDING_WINDOW)
        .max(1)
}

/// Load a DASH router as dense parameters, preserving the checkpoint's
/// projection dtype (the router performs its normalization in f32).
fn load_dash_router(
    weights: &WeightMap,
    layer: usize,
    index_dim: i32,
    hidden_size: i32,
    quant: (i32, i32),
) -> Result<DashRouter> {
    let load = |suffix: &str, shape: &[i32]| {
        let key = format!("model.layers.{layer}.self_attn.dash_router.{suffix}");
        vision::weights::load_dense_param(weights, &key, shape, Some(quant))
            .map_err(anyhow::Error::msg)
    };
    let projection = [index_dim, hidden_size];
    Ok(DashRouter {
        q_proj: load("q_proj.weight", &projection)?,
        k_proj: load("k_proj.weight", &projection)?,
        q_norm: load("q_norm.weight", &[index_dim])?,
        k_norm: load("k_norm.weight", &[index_dim])?,
        head_cls: load("head_cls", &[index_dim])?,
    })
}

/// Load `baidu/Unlimited-OCR`. The vision + text stack is the DeepSeek-OCR V1
/// layout (SAM + CLIP + linear projector + DeepSeek MoE decoder) shipped under
/// the same layout-B `model.*` prefixes, so it loads exactly like
/// [`load_deepseekocr_vlm`]; the raw checkpoint stores MoE experts per-expert
/// (`experts.{idx}`) rather than pre-stacked, which the DeepSeek `SwitchLinear`
/// loader now folds in transparently. The Unlimited-OCR-specific steps are the
/// processor's higher crop limit and either a v1 ring sliding decode cache or
/// v2 DASH attention with checkpoint-provided page coordinates and routers.
pub(crate) fn load_unlimited_ocr_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let args = deepseekocr_language_args(&full_config, "Unlimited-OCR")?;
    let dash = if is_dash_config(&full_config) {
        Some(
            DashParams::from_config(&full_config, args.num_hidden_layers, args.head_dim())
                .map_err(anyhow::Error::msg)?,
        )
    } else {
        None
    };
    let (gs, bits) = (args.group_size(), args.bits());

    let weights = remap_deepseekocr_weights(load_vlm_weights_common(model_path, None)?);

    let sam =
        SamEncoder::from_weights_with_quant(&weights, "sam_model", SamConfig::default(), gs, bits)
            .map_err(|e| anyhow::anyhow!("Failed to load Unlimited-OCR SAM encoder: {}", e))?;
    // v2 ships the same CLIP encoder as v1: the checkpoint's own
    // `deepencoder.py` keeps `quick_gelu` and `layernorm_epsilon = 1e-5`, and
    // mlx-vlm main uses that encoder for both generations. The erf GELU and
    // 1e-6 epsilon of the older DASH commit 5061bd7f predate the #3235
    // encoder fixes and are not a v2 difference.
    let clip = ClipEncoder::from_weights(
        &weights,
        "vision_model",
        unlimited_ocr_clip_config(&full_config),
        gs,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load Unlimited-OCR CLIP encoder: {}", e))?;
    let projector = UnifiedLinear::from_weights(&weights, "projector.layers", gs, bits)
        .map_err(|e| anyhow::anyhow!("Failed to load Unlimited-OCR projector: {}", e))?;
    let image_newline = load_required_vector(
        &weights,
        "image_newline",
        N_EMBED,
        gs,
        bits,
        "Missing image_newline",
    )?;
    let view_separator = load_required_vector(
        &weights,
        "view_separator",
        N_EMBED,
        gs,
        bits,
        "Missing view_separator",
    )?;

    let mut text_weights = strip_language_model_prefix(weights);
    if dash.is_some() {
        text_weights.retain(|key, _| !key.contains(".self_attn.indexer."));
    }
    let text_model =
        models::deepseek::DeepSeekModel::build_from_checkpoint(&mut text_weights, &args)
            .map_err(|e| anyhow::anyhow!("Failed to load Unlimited-OCR text model: {}", e))?;

    let inner = vision::deepseekocr::DeepSeekOcrVlModel {
        text_model,
        sam,
        clip,
        projector,
        image_newline,
        view_separator,
        processor: DeepSeekOcrProcessor::unlimited_ocr(&full_config),
        image_token_id: dash
            .as_ref()
            .map_or(IMAGE_TOKEN_ID, |params| params.image_token_id),
        eos_token_id: 1,
        n_embed: N_EMBED,
    };
    let vlm = match dash {
        Some(params) => {
            let routers = (0..args.num_hidden_layers)
                .map(|layer| {
                    load_dash_router(
                        &text_weights,
                        layer,
                        params.index_dim,
                        args.hidden_size as i32,
                        (gs, bits),
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            UnlimitedOcrVlModel::new_dash(inner, params, routers)
        }
        None => UnlimitedOcrVlModel::new(inner, unlimited_ocr_sliding_window(&full_config)),
    };
    Ok(LoadedModel::UnlimitedOcrVLM(vlm))
}

/// V2 key remap on top of V1's rules: fold the layout-B `qwen2_model` nesting
/// (`model.qwen2_model.model.model.*` and the `query_*` banks) into the
/// canonical `vision_model.qwen2_encoder.*`, and normalize the query banks to
/// their bare (no `.weight`) names. A no-op on the already-canonical layout A.
fn remap_deepseekocr_2_weights(weights: WeightMap) -> WeightMap {
    let mut out = WeightMap::new();
    for (k, v) in weights {
        let mut key = if let Some(key) =
            rename_param_or_sidecar(&k, "model.view_seperator", "view_separator")
                .or_else(|| rename_param_or_sidecar(&k, "view_seperator", "view_separator"))
        {
            key
        } else if let Some(rest) = k.strip_prefix("model.qwen2_model.model.model.") {
            format!("vision_model.qwen2_encoder.{rest}")
        } else if let Some(rest) = k.strip_prefix("model.qwen2_model.") {
            format!("vision_model.qwen2_encoder.{rest}")
        } else if let Some(rest) = k.strip_prefix("model.") {
            if rest.starts_with("sam_model.")
                || rest.starts_with("vision_model.")
                || rest.starts_with("projector.")
                || is_param_or_sidecar(rest, "view_separator")
            {
                rest.to_string()
            } else {
                k
            }
        } else {
            k
        };
        if key == "vision_model.qwen2_encoder.query_1024.weight" {
            key = "vision_model.qwen2_encoder.query_1024".to_string();
        } else if key == "vision_model.qwen2_encoder.query_768.weight" {
            key = "vision_model.qwen2_encoder.query_768".to_string();
        }
        out.insert(key, v);
    }
    out
}

pub(crate) fn load_deepseekocr_2_vlm(model_path: &Path) -> Result<LoadedModel> {
    let (_config_str, full_config) = read_sanitized_vlm_config(model_path)?;

    let args = deepseekocr_language_args(&full_config, "DeepSeek-OCR 2")?;
    let (gs, bits) = (args.group_size(), args.bits());

    let weights = remap_deepseekocr_2_weights(load_vlm_weights_common(model_path, None)?);

    let sam = SamEncoder::from_weights_with_quant(
        &weights,
        "sam_model",
        SamConfig {
            final_out_chans: 896,
            ..SamConfig::default()
        },
        gs,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR 2 SAM encoder: {}", e))?;
    let resampler = Qwen2Resampler::from_weights(
        &weights,
        "vision_model.qwen2_encoder",
        Qwen2ResamplerConfig::default(),
        gs,
        bits,
    )
    .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR 2 query resampler: {}", e))?;
    let projector = UnifiedLinear::from_weights(&weights, "projector.layers", gs, bits)
        .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR 2 projector: {}", e))?;
    let view_separator = load_required_vector(
        &weights,
        "view_separator",
        N_EMBED,
        gs,
        bits,
        "Missing view_separator",
    )?;

    let mut text_weights = strip_language_model_prefix(weights);
    let text_model =
        models::deepseek::DeepSeekModel::build_from_checkpoint(&mut text_weights, &args)
            .map_err(|e| anyhow::anyhow!("Failed to load DeepSeek-OCR 2 text model: {}", e))?;

    let vlm = vision::deepseekocr_2::DeepSeekOcr2VlModel {
        text_model,
        sam,
        resampler,
        projector,
        view_separator,
        processor: DeepSeekOcrProcessor::v2(),
        image_token_id: IMAGE_TOKEN_ID,
        eos_token_id: 1,
        n_embed: N_EMBED,
    };
    Ok(LoadedModel::DeepSeekOcr2VLM(vlm))
}

#[cfg(test)]
#[path = "vlm_deepseekocr_tests.rs"]
mod tests;
