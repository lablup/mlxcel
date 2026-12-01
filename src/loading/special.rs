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

//! Special-case weight loading strategies.
//!
//! These families diverge from the standard config-backed path because they
//! need owned weights, extra sanitization, or architecture-specific config
//! reshaping before model construction.

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use std::path::Path;

use crate::LoadedModel;
use crate::model_metadata;
use crate::models::{self, ModelType};

fn copy_weight_map(weights: &WeightMap) -> WeightMap {
    weights
        .iter()
        .map(|(key, value)| (key.clone(), mlxcel_core::copy(value)))
        .collect()
}

macro_rules! load_owned_model_from_config {
    ($config_str:expr, $weights:expr, $args_ty:ty, $builder:path, $wrap:expr) => {{
        let args: $args_ty = super::parse_model_config($config_str)?;
        let owned = copy_weight_map($weights);
        let model = $builder(args, owned).map_err(|err| anyhow::anyhow!("{}", err))?;
        ($wrap)(model)
    }};
}

pub(crate) fn qwen35_text_config(config: &serde_json::Value) -> Result<serde_json::Value> {
    let mut text_config = config
        .get("text_config")
        .cloned()
        .unwrap_or_else(|| config.clone());

    if text_config.get("quantization").is_none() && config.get("quantization").is_some() {
        let text_config_obj = text_config.as_object_mut().ok_or_else(|| {
            anyhow::anyhow!("Failed to merge quantization into non-object text_config")
        })?;
        text_config_obj.insert("quantization".to_string(), config["quantization"].clone());
    }

    // An FP8 release declares `quantization_config` and no `quantization`; the
    // weights are converted to MLX-native mxfp8 at load, so the config has to
    // say so before the model constructor reads it.
    if let Some(detected) =
        models::fp8_checkpoint_quantization(config).map_err(|error| anyhow::anyhow!("{error}"))?
    {
        models::merge_fp8_quantization(&mut text_config, detected)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    // Neither does an NVFP4 export from ModelOpt or compressed-tensors, whose
    // repacked linears keep 16-element blocks.
    models::merge_modelopt_nvfp4_quantization(&mut text_config, config, None)
        .map_err(|error| anyhow::anyhow!("{error}"))?;

    Ok(text_config)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn adapter_loading_unsupported_message(model_type: ModelType) -> Option<&'static str> {
    model_metadata::adapter_loading_unsupported_message(model_type)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpecialWeightLoaderKind {
    Qwen35,
    Gemma3n,
    OwnedConfig,
    NemotronH,
    KimiLinear,
    KimiK3,
    Inkling,
    Longcat,
    LongcatSparse,
    Rwkv7,
    Z1t,
    Lfm3Audio,
}

fn special_weight_loader_kind(model_type: ModelType) -> Option<SpecialWeightLoaderKind> {
    match model_type {
        ModelType::Qwen35 | ModelType::Qwen35Moe => Some(SpecialWeightLoaderKind::Qwen35),
        ModelType::Gemma3n => Some(SpecialWeightLoaderKind::Gemma3n),
        ModelType::Mamba
        | ModelType::Mamba2
        | ModelType::Jamba
        | ModelType::FalconH1
        | ModelType::Lfm2
        | ModelType::Lfm3
        | ModelType::Lfm2Moe
        | ModelType::Plamo2
        | ModelType::GraniteMoeHybrid
        | ModelType::NemotronNAS
        | ModelType::RecurrentGemma => Some(SpecialWeightLoaderKind::OwnedConfig),
        ModelType::NemotronH => Some(SpecialWeightLoaderKind::NemotronH),
        ModelType::KimiLinear => Some(SpecialWeightLoaderKind::KimiLinear),
        ModelType::KimiK3 => Some(SpecialWeightLoaderKind::KimiK3),
        ModelType::Inkling => Some(SpecialWeightLoaderKind::Inkling),
        ModelType::LongcatFlash | ModelType::LongcatFlashNgram => {
            Some(SpecialWeightLoaderKind::Longcat)
        }
        ModelType::LongcatFlashSparse => Some(SpecialWeightLoaderKind::LongcatSparse),
        ModelType::Rwkv7 => Some(SpecialWeightLoaderKind::Rwkv7),
        ModelType::Z1t => Some(SpecialWeightLoaderKind::Z1t),
        ModelType::Lfm3Audio => Some(SpecialWeightLoaderKind::Lfm3Audio),
        _ => None,
    }
}

pub(crate) fn try_load_special_model_from_weights(
    model_type: ModelType,
    model_path: &Path,
    config_str: &str,
    weights: &mut WeightMap,
) -> Result<Option<LoadedModel>> {
    let Some(kind) = special_weight_loader_kind(model_type) else {
        return Ok(None);
    };

    Ok(Some(match kind {
        SpecialWeightLoaderKind::Qwen35 => {
            let value: serde_json::Value = super::parse_model_config(config_str)?;
            let mut text_config = qwen35_text_config(&value)?;
            // A Prism Hadamard pack declares its rotated-module manifest at the
            // top level. Parse it before the text config so the pack's tied
            // output is reflected in the parsed config, and hand it to the
            // model constructor so adapter loads rotate and unclaimed paths
            // fail here instead of decoding in the wrong basis.
            let hadamard = mlxcel_core::hadamard::manifest_from_config(&value)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            if hadamard.is_some() {
                let tied_output =
                    value.get("tied_output").and_then(|flag| flag.as_bool()) == Some(true);
                let object = text_config.as_object_mut().ok_or_else(|| {
                    anyhow::anyhow!("Qwen3.5 Prism pack text config must be a JSON object")
                })?;
                if tied_output {
                    object.insert(
                        "tie_word_embeddings".to_string(),
                        serde_json::Value::Bool(true),
                    );
                } else if !object.contains_key("tie_word_embeddings")
                    && let Some(tie) = value.get("tie_word_embeddings")
                {
                    object.insert("tie_word_embeddings".to_string(), tie.clone());
                }
            }
            let args: models::qwen3_5::Qwen35Config = serde_json::from_value(text_config)
                .map_err(|err| anyhow::anyhow!("Failed to parse config: {}", err))?;
            args.validate_supported()?;
            let owned = copy_weight_map(weights);
            let fp8 = models::fp8_checkpoint_quantization(&value)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let owned = models::requantize_fp8_weights(owned, fp8)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let owned = models::qwen3_5::sanitize_moe_weights(owned, &args)
                .map_err(|error| anyhow::anyhow!("{error}"))?;
            let model =
                models::Qwen35Model::from_weights_with_hadamard(&owned, &args, hadamard.as_ref())
                    .map_err(|err| anyhow::anyhow!("{}", err))?;
            if model_type == ModelType::Qwen35Moe {
                LoadedModel::Qwen35Moe(model)
            } else {
                LoadedModel::Qwen35(model)
            }
        }
        SpecialWeightLoaderKind::Gemma3n => {
            let top_args: models::gemma3n::ModelArgs = super::parse_model_config(config_str)?;
            let config = top_args.text_args();
            let language_model = models::gemma3n::Gemma3nLanguageModel::from_weights(
                weights,
                &config,
                models::gemma3n::text_only_language_model_prefix(weights),
            )
            .map_err(|err| anyhow::anyhow!("{}", err))?;
            LoadedModel::Gemma3n(models::Gemma3nModel {
                language_model,
                config,
            })
        }
        SpecialWeightLoaderKind::OwnedConfig => match model_type {
            ModelType::Mamba => load_owned_model_from_config!(
                config_str,
                weights,
                models::mamba::MambaConfig,
                models::MambaModel::from_weights,
                LoadedModel::Mamba
            ),
            ModelType::Mamba2 => load_owned_model_from_config!(
                config_str,
                weights,
                models::mamba2::Mamba2Config,
                models::Mamba2Model::from_weights,
                LoadedModel::Mamba2
            ),
            ModelType::Jamba => load_owned_model_from_config!(
                config_str,
                weights,
                models::jamba::JambaConfig,
                models::JambaModel::from_weights,
                LoadedModel::Jamba
            ),
            ModelType::FalconH1 => load_owned_model_from_config!(
                config_str,
                weights,
                models::falcon_h1::ModelArgs,
                models::FalconH1Model::from_weights,
                LoadedModel::FalconH1
            ),
            ModelType::Lfm2 => load_owned_model_from_config!(
                config_str,
                weights,
                models::lfm2::ModelArgs,
                models::Lfm2Model::from_weights,
                LoadedModel::Lfm2
            ),
            ModelType::Lfm3 => load_owned_model_from_config!(
                config_str,
                weights,
                models::lfm3::Lfm3Args,
                models::Lfm3Model::from_weights,
                LoadedModel::Lfm3
            ),
            ModelType::Lfm2Moe => load_owned_model_from_config!(
                config_str,
                weights,
                models::lfm2::ModelArgs,
                models::Lfm2Model::from_weights,
                LoadedModel::Lfm2Moe
            ),
            ModelType::Plamo2 => load_owned_model_from_config!(
                config_str,
                weights,
                models::plamo2::ModelArgs,
                models::Plamo2Model::from_weights,
                LoadedModel::Plamo2
            ),
            ModelType::GraniteMoeHybrid => load_owned_model_from_config!(
                config_str,
                weights,
                models::granitemoehybrid::ModelArgs,
                models::GraniteMoeHybridModel::from_weights,
                LoadedModel::GraniteMoeHybrid
            ),
            ModelType::NemotronNAS => load_owned_model_from_config!(
                config_str,
                weights,
                models::nemotron_nas::NemotronNASConfig,
                models::NemotronNASModel::from_weights,
                LoadedModel::NemotronNAS
            ),
            ModelType::RecurrentGemma => {
                let args: models::recurrent_gemma::GriffinConfig =
                    super::parse_model_config(config_str)?;
                let owned = copy_weight_map(weights);
                let mut model = models::GriffinModel::from_weights(args, owned)
                    .map_err(|err| anyhow::anyhow!("{}", err))?;
                model.set_eos_token_ids(super::read_eos_token_ids(model_path));
                LoadedModel::RecurrentGemma(model)
            }
            _ => unreachable!(
                "owned-config helper called for non-owned model: {:?}",
                model_type
            ),
        },
        SpecialWeightLoaderKind::NemotronH => {
            let mut args: models::nemotron_h::NemotronHConfig =
                super::parse_model_config(config_str)?;
            args.post_init()
                .map_err(|e| anyhow::anyhow!("NemotronH config post_init failed: {e}"))?;
            let pattern = args.hybrid_override_pattern.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "NemotronH: hybrid_override_pattern must be set \
                     (directly or via layers_block_type)"
                )
            })?;
            let block_types: Vec<models::nemotron_h::BlockType> = pattern
                .iter()
                .map(|name| models::nemotron_h::BlockType::from_str(name))
                .collect();
            let owned = copy_weight_map(weights);
            let owned = models::NemotronHModel::sanitize_weights(owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let model = models::NemotronHModel::from_weights(args, owned, block_types)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            LoadedModel::NemotronH(model)
        }
        SpecialWeightLoaderKind::KimiLinear => {
            let args: models::kimi_linear::KimiLinearConfig =
                super::parse_model_config(config_str)?;
            let mut owned = copy_weight_map(weights);
            owned = models::KimiLinearModel::sanitize_weights(owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let mut model = models::KimiLinearModel::from_weights(&owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            model.set_eos_token_ids(super::read_eos_token_ids(model_path));
            LoadedModel::KimiLinear(model)
        }
        SpecialWeightLoaderKind::KimiK3 => {
            // The top-level config: `text_config` is nested, and the top-level
            // `eos_token_id` is the stop token.
            let config = models::kimi_k3::KimiK3Config::from_json_str(config_str)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let mut owned = copy_weight_map(weights);
            owned = models::KimiK3Model::sanitize_weights(owned, &config.text_config)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let mut model = models::KimiK3Model::from_weights(&owned, &config.text_config)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            model.set_eos_token_ids(config.eos_token_ids());
            model.set_eos_token_ids(super::read_eos_token_ids(model_path));
            LoadedModel::KimiK3(model)
        }
        SpecialWeightLoaderKind::Inkling => {
            let args =
                models::inkling::InklingConfig::from_json_with_sidecar(model_path, config_str)
                    .map_err(|err| anyhow::anyhow!("{}", err))?;
            let owned = copy_weight_map(weights);
            let model = models::InklingModel::from_weights(args, owned)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            LoadedModel::Inkling(model)
        }
        SpecialWeightLoaderKind::Longcat => {
            let args: models::longcat_flash_ngram::LongcatFlashNgramConfig =
                super::parse_model_config(config_str)?;
            let mut owned = copy_weight_map(weights);
            owned = models::longcat_flash_ngram::sanitize_weights(owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let model = models::LongcatFlashNgramModel::from_weights(&owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            if model_type == ModelType::LongcatFlashNgram {
                LoadedModel::LongcatFlashNgram(model)
            } else {
                LoadedModel::LongcatFlash(model)
            }
        }
        SpecialWeightLoaderKind::LongcatSparse => {
            let args: models::longcat_flash_sparse::LongcatFlashSparseConfig =
                super::parse_model_config(config_str)?;
            let owned = copy_weight_map(weights);
            let owned = models::longcat_flash_sparse::sanitize_weights(owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            let model = models::LongcatFlashSparseModel::from_weights(&owned, &args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            LoadedModel::LongcatFlashSparse(model)
        }
        SpecialWeightLoaderKind::Rwkv7 => {
            let args: models::rwkv7::Rwkv7Config = super::parse_model_config(config_str)?;
            let mut model = models::Rwkv7::from_weights(weights, args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            model.set_eos_token_ids(super::read_eos_token_ids(model_path));
            LoadedModel::Rwkv7(model)
        }
        SpecialWeightLoaderKind::Lfm3Audio => {
            let config = models::Lfm3AudioConfig::parse(config_str)
                .map_err(|err| anyhow::anyhow!("{err}"))?;
            let owned = copy_weight_map(weights);
            let model =
                models::Lfm3AudioModel::from_weights(config, owned, model_path.to_path_buf())
                    .map_err(|err| anyhow::anyhow!("{err}"))?;
            LoadedModel::Lfm3Audio(model)
        }
        SpecialWeightLoaderKind::Z1t => {
            let args: models::z1t::Z1tConfig = super::parse_model_config(config_str)?;
            let mut model = models::Z1t::from_weights(weights, args)
                .map_err(|err| anyhow::anyhow!("{}", err))?;
            model.set_eos_token_ids(super::read_eos_token_ids(model_path));
            LoadedModel::Z1t(model)
        }
    }))
}

#[cfg(test)]
#[path = "special_tests.rs"]
mod tests;
