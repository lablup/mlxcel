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

//! Shared VLM loading router and helper utilities.
//!
//! This module owns the common config/weight helpers used by family-specific
//! VLM loaders. Real construction logic stays in sibling `vlm_<family>.rs`
//! modules so this file can remain a router plus a small toolbox.
//!
//! Families:
//! - `vlm_gemma.rs`: Gemma3 / Gemma3n
//! - `vlm_llava.rs`: LLaVA / Bunny
//! - `vlm_pixtral.rs`: Pixtral / Mistral3
//! - `vlm_cohere_compass.rs`: Cohere Compass / North-Micro-Vision
//! - `vlm_qwen.rs`: Qwen2 / 2.5 / 3 / 3.5-VL
//! - `vlm_siglip.rs`: Aya Vision / PaliGemma
//! - `vlm_special.rs`: Llama4 / MiniCPM-o / Phi4MM / Phi4-SigLIP / Phi3V / Molmo2

use anyhow::Result;
use mlxcel_core::weights::WeightMap;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::path::Path;

use crate::LoadedModel;
use crate::models;
use crate::vision;
use models::sanitize_config_json;

#[path = "vlm_cohere_compass.rs"]
mod cohere_compass;
#[path = "vlm_deepseek_v41.rs"]
mod deepseek_v41;
#[path = "vlm_deepseek_vl2.rs"]
mod deepseek_vl2;
#[path = "vlm_deepseekocr.rs"]
mod deepseekocr;
#[path = "vlm_dots_ocr.rs"]
mod dots_ocr;
#[path = "vlm_ernie4_5_vl.rs"]
mod ernie4_5_vl;
#[path = "vlm_falcon_ocr.rs"]
mod falcon_ocr;
#[path = "vlm_fastvlm.rs"]
mod fastvlm;
#[path = "vlm_florence2.rs"]
mod florence2;
#[path = "vlm_gemma.rs"]
mod gemma;
#[path = "vlm_gemma_unified.rs"]
mod gemma_unified;
#[path = "vlm_glm5_next.rs"]
mod glm5_next_loader;
#[path = "vlm_got_ocr.rs"]
mod got_ocr;
#[path = "vlm_granite4_vision.rs"]
mod granite4_vision;
#[path = "vlm_granite_docling.rs"]
mod granite_docling;
#[path = "vlm_granite_vision.rs"]
mod granite_vision;
#[path = "vlm_hunyuan_vl.rs"]
mod hunyuan_vl;
#[path = "vlm_idefics2.rs"]
mod idefics2;
#[path = "vlm_inkling.rs"]
mod inkling;
#[path = "vlm_inkling2.rs"]
mod inkling2;
#[path = "vlm_internvl.rs"]
mod internvl;
#[path = "vlm_jina_vlm.rs"]
mod jina_vlm;
#[path = "vlm_kimi_k3.rs"]
mod kimi_k3_loader;
#[path = "vlm_kimi_vl.rs"]
mod kimi_vl_loader;
#[path = "vlm_lfm2_vl.rs"]
mod lfm2_vl;
#[path = "vlm_lfm3_vl.rs"]
mod lfm3_vl;
// LFM3-Omni composes the LFM3-VL loader's sanitize chain and d1 guard rather
// than copying them (issue #3216).
pub(crate) use self::lfm3_vl::{
    is_lfm3_d1_config, load_lfm3_vl_decision, sanitize_lfm3_vl_weights,
    validate_lfm3_vl_quantization,
};
#[path = "vlm_lfm3_omni.rs"]
mod lfm3_omni;
pub(crate) use self::lfm3_omni::load_lfm3_omni;
pub(crate) use self::lfm3_omni::load_lfm3_omni_decision;
#[path = "vlm_llava.rs"]
mod llava;
#[path = "vlm_llmjp_vl.rs"]
mod llmjp_vl;
#[path = "vlm_locateanything.rs"]
mod locateanything;
#[path = "vlm_mage_vl.rs"]
mod mage_vl;
#[path = "vlm_mimo_v2.rs"]
mod mimo_v2;
#[path = "vlm_minimax_m3_vl.rs"]
mod minimax_m3_vl;
#[path = "vlm_mllama.rs"]
mod mllama;
#[cfg(feature = "xla-backend")]
#[path = "vlm_molmo_xla.rs"]
mod molmo_xla;
#[path = "vlm_muse_glimmer.rs"]
mod muse_glimmer;
#[path = "vlm_nemotron_h_nano_omni.rs"]
mod nemotron_h_nano_omni;
#[path = "vlm_nemotron_parse.rs"]
mod nemotron_parse;
#[path = "vlm_oxr.rs"]
mod oxr;
#[path = "vlm_paddleocr.rs"]
mod paddleocr;
#[path = "vlm_pixtral.rs"]
mod pixtral;
#[path = "vlm_plamo2_vl.rs"]
mod plamo2_vl;
#[path = "vlm_qwen.rs"]
mod qwen;
#[path = "vlm_qwen3_vision.rs"]
mod qwen3_vision;
#[path = "vlm_qwen4_exp.rs"]
mod qwen4_exp;
#[path = "vlm_qwen_image_policy.rs"]
pub(crate) mod qwen_image_policy;
#[path = "vlm_siglip.rs"]
mod siglip;
#[path = "vlm_smolvlm.rs"]
mod smolvlm;
#[path = "vlm_special.rs"]
mod special;
#[path = "vlm_step3p7.rs"]
mod step3p7;
#[path = "vlm_youtu_vl.rs"]
mod youtu_vl_loader;

pub(crate) use cohere_compass::load_cohere_compass_vlm;
pub(crate) use deepseek_v41::load_deepseek_v41_vlm;
pub(crate) use deepseek_vl2::{deepseek_vl2_language_config, load_deepseek_vl2_vlm};
pub(crate) use deepseekocr::{
    load_deepseekocr_2_vlm, load_deepseekocr_vlm, load_unlimited_ocr_vlm,
};
pub(crate) use dots_ocr::load_dots_ocr_vl;
pub(crate) use ernie4_5_vl::load_ernie4_5_moe_vlm;
pub(crate) use falcon_ocr::load_falcon_ocr_vl;
pub(crate) use fastvlm::load_fastvlm_vlm;
pub(crate) use florence2::load_florence2_vlm;
#[cfg(feature = "xla-iree")]
pub(crate) use gemma::load_gemma3_iree_host_preprocessor;
#[cfg(feature = "xla-reference-diagnostics")]
pub use gemma::run_gemma3_eager_mlx_iree_prepared_boundary;
pub(crate) use gemma::{load_gemma3_vlm, load_gemma3n_vlm, load_gemma4_vlm};
pub(crate) use gemma_unified::load_gemma4_unified;
pub(crate) use glm5_next_loader::load_glm5_next_vlm;
pub(crate) use got_ocr::load_got_ocr_vlm;
pub(crate) use granite_docling::load_granite_docling_vlm;
pub(crate) use granite_vision::load_granite_vision_vlm;
pub(crate) use granite4_vision::load_granite4_vision_vlm;
pub(crate) use hunyuan_vl::load_hunyuan_vlm;
pub(crate) use idefics2::load_idefics2_vlm;
pub(crate) use inkling::load_inkling_vlm;
pub(crate) use inkling2::load_inkling2_vlm;
pub(crate) use internvl::load_internvl_vlm;
pub(crate) use jina_vlm::load_jina_vlm;
pub(crate) use kimi_k3_loader::load_kimi_k3_vlm;
pub(crate) use kimi_vl_loader::load_kimi_vl_vlm;
pub(crate) use lfm2_vl::load_lfm2_vl;
pub(crate) use lfm3_vl::load_lfm3_vl;
#[cfg(feature = "xla-iree")]
pub(crate) use llava::load_llava_iree_host_preprocessor;
pub(crate) use llava::{
    load_llava_bunny_vlm, load_llava_host_preprocessor, load_llava_onevision_vlm, load_llava_vlm,
};
pub(crate) use llmjp_vl::load_llmjp_vl;
pub(crate) use locateanything::load_locateanything_vlm;
pub(crate) use mage_vl::load_mage_vl;
pub(crate) use mimo_v2::load_mimo_v2_vlm;
pub(crate) use minimax_m3_vl::load_minimax_m3_vl;
pub(crate) use mllama::load_mllama_vlm;
#[cfg(feature = "xla-backend")]
pub(crate) use molmo_xla::load_molmo_host_preprocessor;
#[cfg(feature = "xla-iree")]
pub(crate) use molmo_xla::load_molmo_iree_host_preprocessor;
pub(crate) use muse_glimmer::{
    load_muse_glimmer_text, load_muse_glimmer_text_model, load_muse_glimmer_vlm,
};
pub(crate) use nemotron_h_nano_omni::load_nemotron_h_nano_omni_vlm;
pub(crate) use nemotron_parse::{load_nemotron_parse_v35, load_nemotron_parse_vlm};
pub(crate) use oxr::load_oxr_vl;
pub(crate) use paddleocr::load_paddleocr_vl;
pub(crate) use pixtral::{load_mistral3_vlm, load_pixtral_vlm};
pub(crate) use plamo2_vl::load_plamo2_vl;
pub(crate) use qwen::{
    load_glm_ocr, load_glm4v, load_glm4v_moe, load_qwen2_5_vl, load_qwen2_vl, load_qwen3_5_moe_vlm,
    load_qwen3_5_vlm, load_qwen3_omni_moe, load_qwen3_vl, load_qwen3_vl_moe,
    load_sensenova_loop_vlm,
};
#[cfg(feature = "xla-iree")]
pub(crate) use qwen::{
    load_qwen2_5_vl_iree_host_preprocessor, load_qwen2_vl_iree_host_preprocessor,
    load_qwen3_vl_iree_host_preprocessor,
};
pub(crate) use qwen4_exp::load_qwen4_exp_vlm;
// Public (re-exported at the crate root): the CLI loads the speech stack
// lazily, outside the LoadedModel dispatch.
pub use qwen::load_qwen3_omni_speech;
pub(crate) use siglip::{load_aya_vision_vlm, load_paligemma_vlm};
pub(crate) use smolvlm::load_smolvlm_vlm;
#[cfg(any(feature = "xla-diagnostics", feature = "xla-diagnostics-cpu"))]
pub use special::{
    Molmo2XlaVisionReference, Molmo2XlaVisionReferenceProjection, Molmo2XlaVisionReferenceStage,
    load_molmo2_xla_vision_reference,
};
#[cfg(feature = "xla-iree")]
pub(crate) use special::{
    Phi4MMXlaVisionComponents, load_molmo2_xla_text_embeddings, load_phi4mm_xla_media_components,
    load_phi4mm_xla_text_embeddings,
};
pub(crate) use special::{
    load_llama4_vlm, load_minicpmo_vlm, load_minicpmv4_6_vlm, load_molmo_point_vlm, load_molmo_vlm,
    load_molmo2_vlm, load_moondream2_vlm, load_moondream3_vlm, load_phi3_vlm, load_phi4_siglip_vlm,
    load_phi4mm_vlm,
};
pub(crate) use step3p7::load_step3p7_vl;
#[cfg(feature = "xla-iree")]
pub(crate) use youtu_vl_loader::load_youtu_vl_iree_host_preprocessor;
pub(crate) use youtu_vl_loader::load_youtu_vl_vlm;

pub(super) fn read_sanitized_vlm_config(model_path: &Path) -> Result<(String, Value)> {
    let config_path = model_path.join("config.json");
    let config_str = mlxcel_core::weights::read_regular_file_bounded(
        &config_path,
        mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
    )
    .map_err(|e| anyhow::anyhow!("Failed to read config.json: {}", e))?;
    let config_str = sanitize_config_json(&config_str);
    let full_config: Value = parse_vlm_config(&config_str, "config")?;
    Ok((config_str, full_config))
}

fn parse_vlm_config<T: DeserializeOwned>(config_str: &str, label: &str) -> Result<T> {
    serde_json::from_str(config_str)
        .map_err(|e| anyhow::anyhow!("Failed to parse {}: {}", label, e))
}

fn parse_required_vlm_subconfig<T: DeserializeOwned>(
    full_config: &Value,
    key: &str,
    label: &str,
) -> Result<T> {
    let value = full_config
        .get(key)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("Missing {} in config.json", key))?;
    serde_json::from_value(value).map_err(|e| anyhow::anyhow!("Failed to parse {}: {}", label, e))
}

pub(super) fn require_object_mut<'a>(
    value: &'a mut Value,
    label: &str,
) -> Result<&'a mut serde_json::Map<String, Value>> {
    value
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("Expected {} to be a JSON object", label))
}

/// Consolidated VLM weight load entry point with optional
/// Axis A "weight-load surgery" hook.
///
/// All `src/loading/vlm_*.rs` family loaders funnel through this
/// function with `transform = None` by default. It reads safetensors,
/// applies Apple Silicon bf16 → f16 conversion for non-quantized
/// models, then invokes the optional
/// [`mlxcel_core::weights::WeightTransform`] hook.
///
/// When `transform` is `None`, behavior is bit-exact identical to the
/// pre-refactor `load_vlm_weights` path: no observable change to any
/// VLM load flow.
///
/// The bf16 → f16 conversion happens **before** the transform so
/// transforms operate on the final-precision tensors (consistent with
/// the text path in [`crate::models::load_text_weights`], where
/// transforms also see post-sanitization, pre-precision weights — for
/// VLMs the basic sanitization step is the family-specific weight
/// remap which runs in the caller after we return). Surgery operations
/// inspecting dtype therefore see the dtype the model graph will see.
///
/// ## Active-pipeline fallback
///
/// When the explicit `transform` argument is `None` *and* the
/// `surgery` feature is enabled *and* the CLI has installed an active
/// pipeline via `crate::surgery::set_active_pipeline(...)`, the
/// installed pipeline is used as the transform. This is the integration
/// glue for `mlxcel generate --surgery foo.yaml` and
/// `mlxcel serve --surgery foo.yaml` on the VLM load path.
///
/// When no surgery is active (the default), the snapshot lookup
/// returns `None` and the call site falls through the existing
/// `if let Some(transform) = transform` arm exactly as before.
///
/// Used by: all VLM family loaders in src/loading/vlm_*.rs
/// (gemma, llava, nemotron_h_nano_omni, pixtral, qwen, qwen4_exp, siglip,
/// special, youtu_vl)
pub(crate) fn load_vlm_weights_common(
    model_path: &Path,
    transform: Option<&dyn mlxcel_core::weights::WeightTransform>,
) -> Result<WeightMap> {
    let mut weights = mlxcel_core::weights::load_weights_from_dir(model_path)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    merge_optiq_vision_sidecar(model_path, &mut weights, |_| true)?;
    finish_vlm_weights_common(model_path, &mut weights, transform, true)?;

    Ok(weights)
}

/// Filtered variant of [`load_vlm_weights_common`] for optional sub-stacks
/// (for example Qwen3-Omni speech output) that live in the same checkpoint but
/// must not retain the entire text/vision weight map while loading.
///
/// Used by: Qwen3-Omni speech-output loader (`load_qwen3_omni_speech`), Muse
/// Glimmer (VLM, text serving and `MuseGlimmerTextModel::load`), MiMo-V2,
/// Granite Docling.
pub(crate) fn load_vlm_weights_common_filtered<F>(
    model_path: &Path,
    transform: Option<&dyn mlxcel_core::weights::WeightTransform>,
    keep: F,
) -> Result<WeightMap>
where
    F: FnMut(&str) -> bool,
{
    let mut keep = keep;
    let mut weights = mlxcel_core::weights::load_weights_from_dir_filtered(model_path, &mut keep)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    merge_optiq_vision_sidecar(model_path, &mut weights, keep)?;
    finish_vlm_weights_common(model_path, &mut weights, transform, true)?;

    Ok(weights)
}

/// [`load_vlm_weights_common_filtered`] through the safetensors index: only
/// the shards the index maps a kept tensor to are opened, so a small head
/// stored beside a large target is read without touching the target's shards.
/// The dtype policy and the NVFP4 tensor-scale resolution are the full
/// loader's, so the head lands in the dtype the target runs in.
///
/// Used by: the Nemotron-H MTP drafter (`NemotronHMtpDraftModel`, issue #3260).
pub(crate) fn load_vlm_weights_common_index_filtered<F>(
    model_path: &Path,
    keep: F,
) -> Result<WeightMap>
where
    F: FnMut(&str) -> bool,
{
    let mut weights = mlxcel_core::weights::load_weights_from_dir_index_filtered(model_path, keep)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    finish_vlm_weights_common(model_path, &mut weights, None, true)?;

    Ok(weights)
}

/// Filtered canonical-checkpoint loader for host data paired with a backend
/// that reads the checkpoint directly.
///
/// Unlike [`load_vlm_weights_common_filtered`], this path deliberately ignores
/// the process-global surgery fallback. The paired backend therefore cannot
/// observe raw checkpoint tensors while host preprocessing observes transformed
/// tensors. Explicit transformations are not accepted on this boundary.
pub(crate) fn load_vlm_weights_common_filtered_canonical<F>(
    model_path: &Path,
    keep: F,
) -> Result<WeightMap>
where
    F: FnMut(&str) -> bool,
{
    let mut weights = mlxcel_core::weights::load_weights_from_dir_filtered(model_path, keep)
        .map_err(|e| anyhow::anyhow!("{}", e))?;
    finish_vlm_weights_common(model_path, &mut weights, None, false)?;

    Ok(weights)
}

/// Load the OptiQ vision sidecar into `weights`.
///
/// mlx-community OptiQ conversions (`mlx-community/LFM2.5-VL-3B-OptiQ-4bit`,
/// `mlx-community/Muse-Glimmer-30B-OptiQ-4bit`) keep the dense vision tower in
/// a sidecar under a subdirectory, named by `optiq_vision.sidecar`, while the
/// text tower stays in the top-level shards (Blaizzy/mlx-vlm#2092, #2118).
/// The shard loader only reads top-level shard files, so the sidecar is merged
/// here. A tensor already loaded from a top-level shard wins (#2384).
fn merge_optiq_vision_sidecar<F>(
    model_path: &Path,
    weights: &mut WeightMap,
    mut keep: F,
) -> Result<()>
where
    F: FnMut(&str) -> bool,
{
    let Ok((_, config)) = read_sanitized_vlm_config(model_path) else {
        return Ok(());
    };
    let Some(rel) =
        mlxcel_core::weights::optiq_vision_sidecar_path(&config).map_err(anyhow::Error::msg)?
    else {
        return Ok(());
    };
    let path = model_path.join(&rel);
    if !path.is_file() {
        // Not fatal here: a text-only load never reads the vision tensors,
        // and a VLM load that needs them fails on the first missing tensor.
        tracing::warn!(
            "config.json declares the OptiQ vision sidecar {}, but {} is missing; \
             re-download the checkpoint if the vision tower fails to load",
            rel.display(),
            path.display()
        );
        return Ok(());
    }
    let sidecar = mlxcel_core::weights::load_safetensors_filtered(&path, |key| {
        !weights.contains_key(key) && keep(key)
    })
    .map_err(|e| anyhow::anyhow!("{}", e))?;
    for (key, value) in sidecar {
        weights.entry(key).or_insert(value);
    }
    Ok(())
}

fn finish_vlm_weights_common(
    model_path: &Path,
    weights: &mut WeightMap,
    transform: Option<&dyn mlxcel_core::weights::WeightTransform>,
    allow_active_pipeline: bool,
) -> Result<()> {
    // Load-time dtype policy is owned by `models::bf16_to_f16_at_load`; see its
    // doc comment for the hardware rule and the measurements behind it. Do not
    // re-derive it here: this site used to own a copy, and the copy is why every
    // VLM family stayed on bf16 under CUDA after the text path gained an opt-in.
    let vlm_config = read_sanitized_vlm_config(model_path).ok().map(|(_, c)| c);
    // The text loader's predicate, so both loaders give a checkpoint the same
    // load dtype (issue #4451).
    let is_quantized = vlm_config
        .as_ref()
        .is_some_and(crate::models::config_has_quantization_metadata);
    if crate::models::bf16_to_f16_at_load(is_quantized, vlm_config.as_ref()) {
        {
            let had_bf16 = if is_gemma3n_model(model_path) {
                crate::models::convert_bf16_weights_with_keep(
                    weights,
                    crate::models::gemma3n_bf16_key,
                )
            } else if vlm_config
                .as_ref()
                .is_some_and(crate::models::sensenova_loop::is_sensenova_loop_config)
            {
                // The mHC routers are cast bf16 -> f32 by the SenseNova
                // loader; through f16 first would flush small router weights
                // (#3217). The released checkpoint already ships them f32.
                crate::models::convert_bf16_weights_with_keep(
                    weights,
                    crate::models::sensenova_loop::is_mhc_key,
                )
            } else if vlm_config.as_ref().is_some_and(is_minicpm_ocr) {
                crate::models::convert_bf16_weights_with_keep(
                    weights,
                    crate::models::qwen3_5::is_shifted_norm,
                )
            } else if vlm_config
                .as_ref()
                .is_some_and(crate::models::per_tensor_fp8_declared)
            {
                // A per-tensor FP8 scale is read from its BF16 value and never
                // through f16 (issue #3239): the released checkpoint's scalars
                // sit at 1.35e-4 to 4.8e-4, and anything below about 6.1e-5
                // becomes an f16 subnormal whose value moves by more than the
                // 1% the scale itself carries. The declaration counts as
                // quantization, so only a policy that converts quantized
                // checkpoints reaches this arm (issue #4451).
                crate::models::convert_bf16_weights_with_keep(
                    weights,
                    crate::models::is_per_tensor_fp8_sidecar,
                )
            } else {
                crate::models::convert_bf16_weights(weights)
            };
            if had_bf16 {
                crate::models::warn_bf16_precision();
            }
        }
    }

    // mlx-lm's per-expert NVFP4 tensor scales, resolved against the config on
    // the file's own key names before any family remap, as `load_text_weights`
    // does (issues #2351, #2444). The filtered loaders end here too, so a
    // flagged plane outside the filter is skipped. Without a readable config
    // this still refuses a checkpoint that ships the loader's own resolved key.
    crate::models::switch_layers::apply_native_global_scale_flags_to_subset(
        weights,
        vlm_config.as_ref(),
    )
    .map_err(|e| anyhow::anyhow!("{}", e))?;

    // Axis A weight-load surgery hook. Invoked with the
    // parsed config.json so transforms can inspect quantization or
    // structural metadata. When both `transform` and the active
    // surgery slot are absent, the hook is bypassed entirely and the
    // load path matches the earlier baseline bit-for-bit.
    //
    // Resolution order mirrors `load_text_weights`:
    //   1. Explicit `transform` argument (test fixtures, programmatic).
    //   2. CLI-installed active pipeline (--surgery flag).
    //   3. Baseline — no transform applied.
    #[cfg(feature = "surgery")]
    let active_pipeline = (allow_active_pipeline && transform.is_none())
        .then(crate::surgery::snapshot_active_pipeline)
        .flatten();
    #[cfg(not(feature = "surgery"))]
    let _ = allow_active_pipeline;
    // Without `surgery` the `None` arm collapses to `None` and clippy calls the
    // match needless. Taking that suggestion would delete the active-pipeline
    // resolution from the default build, where `surgery` is on, so the lint is
    // silenced for the builds that see the collapsed shape instead.
    #[cfg_attr(not(feature = "surgery"), allow(clippy::needless_match))]
    let resolved_transform: Option<&dyn mlxcel_core::weights::WeightTransform> = match transform {
        Some(t) => Some(t),
        None => {
            #[cfg(feature = "surgery")]
            {
                active_pipeline
                    .as_deref()
                    .map(|p: &crate::surgery::SurgeryPipeline| {
                        p as &dyn mlxcel_core::weights::WeightTransform
                    })
            }
            #[cfg(not(feature = "surgery"))]
            {
                None
            }
        }
    };
    if let Some(transform) = resolved_transform {
        let cfg = mlxcel_core::weights::read_regular_file_bounded(
            &model_path.join("config.json"),
            mlxcel_core::weights::MAX_CONFIG_JSON_BYTES,
        )
        .ok()
        .map(|s| crate::models::sanitize_config_json(&s))
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .unwrap_or(serde_json::Value::Null);
        transform
            .apply(weights, &cfg)
            .map_err(|e| anyhow::anyhow!("{}", e))?;
    }

    crate::models::annotate_dense_fp4_execution(weights, vlm_config.as_ref(), Some(model_path))
        .map_err(|e| anyhow::anyhow!("{}", e))?;

    Ok(())
}

/// Match detection's case-insensitive model type in both dtype policy and graph construction.
fn is_minicpm_ocr(config: &Value) -> bool {
    config["model_type"]
        .as_str()
        .is_some_and(|kind| kind.eq_ignore_ascii_case("minicpm_ocr"))
}

fn is_gemma3n_model(model_path: &Path) -> bool {
    let Ok((_, config)) = read_sanitized_vlm_config(model_path) else {
        return false;
    };
    config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|model_type| model_type == "gemma3n")
        || config
            .get("text_config")
            .and_then(|text_config| text_config.get("model_type"))
            .and_then(Value::as_str)
            .is_some_and(|model_type| model_type == "gemma3n" || model_type == "gemma3n_text")
}

pub(super) fn read_optional_model_json(model_path: &Path, file_name: &str) -> Option<Value> {
    let path = model_path.join(file_name);
    let json = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&json).ok()
}

pub(super) fn strip_language_model_prefix(raw_weights: WeightMap) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        let new_key = if let Some(stripped) = key.strip_prefix("language_model.") {
            stripped.to_string()
        } else {
            key
        };
        weights.insert(new_key, value);
    }
    weights
}

trait QwenVisionConfigExt {
    fn quant_group_size(&self) -> i32;
    fn quant_bits(&self) -> i32;
    fn set_quant_group_size(&mut self, value: i32);
    fn set_quant_bits(&mut self, value: i32);
    fn patch_size(&self) -> usize;
    fn temporal_patch_size(&self) -> usize;
    fn spatial_merge_size(&self) -> usize;
}

impl QwenVisionConfigExt for vision::encoders::qwen2_vl::Qwen2VLVisionConfig {
    fn quant_group_size(&self) -> i32 {
        self.quant_group_size
    }

    fn quant_bits(&self) -> i32 {
        self.quant_bits
    }

    fn set_quant_group_size(&mut self, value: i32) {
        self.quant_group_size = value;
    }

    fn set_quant_bits(&mut self, value: i32) {
        self.quant_bits = value;
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
    }

    fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }
}

impl QwenVisionConfigExt for vision::encoders::qwen2_5_vl::Qwen25VLVisionConfig {
    fn quant_group_size(&self) -> i32 {
        self.quant_group_size
    }

    fn quant_bits(&self) -> i32 {
        self.quant_bits
    }

    fn set_quant_group_size(&mut self, value: i32) {
        self.quant_group_size = value;
    }

    fn set_quant_bits(&mut self, value: i32) {
        self.quant_bits = value;
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
    }

    fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }
}

impl QwenVisionConfigExt for vision::encoders::qwen3_vl::Qwen3VLVisionConfig {
    fn quant_group_size(&self) -> i32 {
        self.quant_group_size
    }

    fn quant_bits(&self) -> i32 {
        self.quant_bits
    }

    fn set_quant_group_size(&mut self, value: i32) {
        self.quant_group_size = value;
    }

    fn set_quant_bits(&mut self, value: i32) {
        self.quant_bits = value;
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
    }

    fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }
}

impl QwenVisionConfigExt for vision::encoders::glm4v::Glm4vVisionConfig {
    fn quant_group_size(&self) -> i32 {
        self.quant_group_size
    }

    fn quant_bits(&self) -> i32 {
        self.quant_bits
    }

    fn set_quant_group_size(&mut self, value: i32) {
        self.quant_group_size = value;
    }

    fn set_quant_bits(&mut self, value: i32) {
        self.quant_bits = value;
    }

    fn patch_size(&self) -> usize {
        self.patch_size
    }

    fn temporal_patch_size(&self) -> usize {
        self.temporal_patch_size
    }

    fn spatial_merge_size(&self) -> usize {
        self.spatial_merge_size
    }
}

fn inherit_qwen_vision_quantization<T: QwenVisionConfigExt>(
    vision_config: &mut T,
    full_config: &Value,
) {
    if (vision_config.quant_group_size() == 0 || vision_config.quant_bits() == 0)
        && let Some(q) = full_config.get("quantization")
    {
        vision_config.set_quant_group_size(
            q.get("group_size").and_then(|v| v.as_i64()).unwrap_or(64) as i32,
        );
        vision_config.set_quant_bits(q.get("bits").and_then(|v| v.as_i64()).unwrap_or(4) as i32);
    }
}

trait QwenTextQuantizationExt {
    fn has_quantization(&self) -> bool;
    fn set_quantization_from_value(&mut self, value: &Value);
}

impl QwenTextQuantizationExt for models::qwen3_vl::Qwen3VLConfig {
    fn has_quantization(&self) -> bool {
        self.quantization.is_some()
    }

    fn set_quantization_from_value(&mut self, value: &Value) {
        self.quantization = serde_json::from_value(value.clone()).ok();
    }
}

impl QwenTextQuantizationExt for models::qwen3_vl_moe::Qwen3VLMoeConfig {
    fn has_quantization(&self) -> bool {
        self.quantization.is_some()
    }

    fn set_quantization_from_value(&mut self, value: &Value) {
        self.quantization = serde_json::from_value(value.clone()).ok();
    }
}

impl QwenTextQuantizationExt for models::glm4v::Glm4vTextConfig {
    fn has_quantization(&self) -> bool {
        self.quantization.is_some()
    }

    fn set_quantization_from_value(&mut self, value: &Value) {
        self.quantization = serde_json::from_value(value.clone()).ok();
    }
}

fn inherit_qwen_text_quantization<T: QwenTextQuantizationExt>(
    text_config: &mut T,
    full_config: &Value,
) {
    if !text_config.has_quantization()
        && let Some(q) = full_config.get("quantization")
    {
        text_config.set_quantization_from_value(q);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QwenVisionTokenIds {
    image_token_id: i32,
    video_token_id: i32,
    vision_start_token_id: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Qwen35VlmVariant {
    Dense,
    Moe,
    /// SenseNova-Loop (#3217): the dense Qwen 3.5 VLM with a looped,
    /// mHC-routed decoder installed on its text model.
    SenseNovaLoop,
}

fn qwen_vl_token_ids(
    full_config: &Value,
    defaults: QwenVisionTokenIds,
) -> anyhow::Result<QwenVisionTokenIds> {
    Ok(QwenVisionTokenIds {
        image_token_id: qwen_vl_token_id_or_default(
            full_config,
            "image_token_id",
            defaults.image_token_id,
        )?,
        video_token_id: qwen_vl_token_id_or_default(
            full_config,
            "video_token_id",
            defaults.video_token_id,
        )?,
        vision_start_token_id: qwen_vl_token_id_or_default(
            full_config,
            "vision_start_token_id",
            defaults.vision_start_token_id,
        )?,
    })
}

fn qwen_vl_token_id_or_default(
    full_config: &Value,
    field: &str,
    default: i32,
) -> anyhow::Result<i32> {
    let Some(raw) = full_config.get(field).and_then(|v| v.as_i64()) else {
        return Ok(default);
    };
    let id = i32::try_from(raw).map_err(|_| {
        anyhow::anyhow!(
            "Qwen-family config.json has `{field}={raw}`, which does not fit in a 32-bit token id"
        )
    })?;
    if id < 0 {
        anyhow::bail!(
            "Qwen-family config.json has `{field}={id}`, but token ids must be non-negative"
        );
    }
    Ok(id)
}

/// `image_token_id` for the Qwen3.5 VLM family, used only when the config
/// omits the key. Every published checkpoint in the family supplies it.
const QWEN35_IMAGE_TOKEN_ID: i64 = 248056;

/// `video_token_id` for the Qwen3.5 VLM family, used only when the config
/// omits the key. Every published checkpoint in the family supplies it.
const QWEN35_VIDEO_TOKEN_ID: i64 = 248057;

/// Resolve the vision token ids for a Qwen3.5-family VLM.
///
/// Unlike [`qwen_vl_token_ids`], `vision_start_token_id` has **no default**
/// here. mlxcel used to fall back to the Qwen3.5-era constant 248045, which
/// is wrong for every shipped checkpoint in the family: Qwen3.5-0.8B through
/// Qwen3.5-27B, the Qwen3.5/3.6 MoE builds, and Qwen3.8-27B all declare
/// `vision_start_token_id: 248053`. A wrong start id does not fail loudly. It
/// mis-segments the vision spans that drive MRoPE position assignment, so the
/// model reads the image at the wrong positions and degrades quietly.
/// Requiring the key turns that into a load-time error.
///
/// `image_token_id` and `video_token_id` keep their defaults: those constants
/// do match every shipped checkpoint, and both ids are still checked against
/// the checkpoint vocabulary before the model is accepted.
///
/// `vocab_size` bounds all three ids: each is required to be non-negative and
/// below the checkpoint's own vocabulary. Without this, an out-of-range value
/// (or one large enough to overflow `i32` in the old truncating `as i32`
/// cast) reproduces the exact silent-misassignment failure this function was
/// written to close: `vision_start_token_id: 1099511627776` (2^40) used to
/// truncate to 0 and `vision_start_token_id: -5` used to load unchanged, both
/// with no diagnostic.
fn qwen35_vl_token_ids(
    full_config: &Value,
    vocab_size: usize,
) -> anyhow::Result<QwenVisionTokenIds> {
    let vision_start_raw = full_config
        .get("vision_start_token_id")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Qwen3.5-family config.json is missing `vision_start_token_id`. mlxcel does not \
                 default it for this family: the Qwen3.5-era constant 248045 is wrong for every \
                 published checkpoint (they use 248053), and a wrong start id silently \
                 mis-segments vision spans in MRoPE position assignment instead of failing. Add \
                 `vision_start_token_id` to config.json."
            )
        })?;
    let vision_start_token_id =
        qwen35_vl_token_id_in_range("vision_start_token_id", vision_start_raw, vocab_size)?;

    let image_token_id = match full_config.get("image_token_id").and_then(|v| v.as_i64()) {
        Some(raw) => qwen35_vl_token_id_in_range("image_token_id", raw, vocab_size)?,
        None => qwen35_vl_token_id_in_range(
            "image_token_id default",
            QWEN35_IMAGE_TOKEN_ID,
            vocab_size,
        )?,
    };
    let video_token_id = match full_config.get("video_token_id").and_then(|v| v.as_i64()) {
        Some(raw) => qwen35_vl_token_id_in_range("video_token_id", raw, vocab_size)?,
        None => qwen35_vl_token_id_in_range(
            "video_token_id default",
            QWEN35_VIDEO_TOKEN_ID,
            vocab_size,
        )?,
    };

    Ok(QwenVisionTokenIds {
        image_token_id,
        video_token_id,
        vision_start_token_id,
    })
}

/// Convert a raw `i64` vision token id from `config.json` into a validated
/// `i32`, rejecting anything that would previously have been silently
/// truncated by `as i32` or that falls outside the checkpoint's own
/// vocabulary.
///
/// `field` names the offending key in the error text.
fn qwen35_vl_token_id_in_range(field: &str, raw: i64, vocab_size: usize) -> anyhow::Result<i32> {
    let id = i32::try_from(raw).map_err(|_| {
        anyhow::anyhow!(
            "Qwen3.5-family config.json has `{field}={raw}`, which does not fit in a 32-bit \
             token id. mlxcel used to truncate values like this with a lossy `as i32` cast \
             instead of failing, which silently mis-segments vision spans in MRoPE position \
             assignment."
        )
    })?;
    if id < 0 || (id as usize) >= vocab_size {
        anyhow::bail!(
            "Qwen3.5-family config.json has `{field}={id}`, which is outside the checkpoint's \
             vocabulary (vocab_size={vocab_size}). An out-of-range vision token id silently \
             mis-segments vision spans in MRoPE position assignment instead of failing loudly, so \
             mlxcel rejects it at load time."
        );
    }
    Ok(id)
}

fn wrap_qwen35_vlm(vlm: vision::Qwen35VLModel, variant: Qwen35VlmVariant) -> LoadedModel {
    match variant {
        Qwen35VlmVariant::Dense => LoadedModel::Qwen35VLM(vlm),
        Qwen35VlmVariant::Moe => LoadedModel::Qwen35MoeVLM(vlm),
        Qwen35VlmVariant::SenseNovaLoop => LoadedModel::SenseNovaLoopVLM(vlm),
    }
}

fn qwen_vl_processor<T: QwenVisionConfigExt>(
    model_path: &Path,
    vision_config: &T,
) -> anyhow::Result<vision::processors::qwen2_vl::Qwen2VLProcessor> {
    let video_config = qwen_video_processor_config(model_path)?;
    Ok(vision::processors::qwen2_vl::Qwen2VLProcessor::new(
        vision_config.patch_size(),
        vision_config.temporal_patch_size(),
        vision_config.spatial_merge_size(),
    )
    .with_video_config(video_config))
}

fn qwen_vl_processor_with_norm<T: QwenVisionConfigExt>(
    model_path: &Path,
    vision_config: &T,
    mean: [f32; 3],
    std: [f32; 3],
) -> anyhow::Result<vision::processors::qwen2_vl::Qwen2VLProcessor> {
    let video_config = qwen_video_processor_config(model_path)?;
    let processor = vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
        vision_config.patch_size(),
        vision_config.temporal_patch_size(),
        vision_config.spatial_merge_size(),
        mean,
        std,
    )
    .with_video_config(video_config);
    // Every caller here is a Qwen3-VL-generation checkpoint whose sidecars
    // state their own pixel bounds and resampler; HF resizes against those,
    // and so does the XLA host preprocessor (#3290).
    qwen_image_policy::QwenImageResizePolicy::read(model_path)
        .and_then(|policy| policy.apply(processor))
        .map_err(anyhow::Error::msg)
}

fn qwen_video_processor_config(
    model_path: &Path,
) -> anyhow::Result<vision::processors::qwen2_vl::QwenVideoProcessorConfig> {
    let processor_config = read_optional_model_json(model_path, "processor_config.json");
    vision::processors::qwen2_vl::QwenVideoProcessorConfig::from_processor_config(
        processor_config.as_ref(),
    )
    .map_err(anyhow::Error::msg)
}

fn rewrite_qwen3_vl_weight_key(key: String, moe_experts: bool) -> String {
    let new_key = if key.starts_with("model.language_model.") {
        key.replacen("model.language_model.", "model.", 1)
    } else if key.starts_with("model.visual.") {
        key.replacen("model.visual.", "vision_tower.", 1)
    } else if key.starts_with("language_model.") {
        key.replacen("language_model.", "", 1)
    } else {
        key
    };

    if moe_experts && new_key.contains(".mlp.experts.") {
        if let Some((_, after_experts)) = new_key.rsplit_once(".mlp.experts.") {
            // Numbered banks must reach the shared loader intact. Only the
            // packed projection aliases belong under switch_mlp.
            if after_experts
                .split_once('.')
                .is_some_and(|(slot, _)| slot.parse::<usize>().is_ok())
            {
                new_key
            } else if !after_experts.contains('.') {
                format!(
                    "{}.weight",
                    new_key.replace(".mlp.experts.", ".mlp.switch_mlp.")
                )
            } else {
                new_key.replace(".mlp.experts.", ".mlp.switch_mlp.")
            }
        } else {
            new_key
        }
    } else {
        new_key
    }
}

fn remap_qwen3_vl_weights(raw_weights: WeightMap, moe_experts: bool) -> WeightMap {
    let mut weights = WeightMap::new();
    for (key, value) in raw_weights {
        weights.insert(rewrite_qwen3_vl_weight_key(key, moe_experts), value);
    }
    weights
}

#[cfg(test)]
#[path = "vlm_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "vlm_qwen_text_only_tests.rs"]
mod qwen_text_only_tests;

#[cfg(test)]
#[path = "vlm_qwen35_modelopt_tests.rs"]
mod qwen35_modelopt_tests;

#[cfg(all(test, feature = "xla-iree"))]
#[path = "vlm_phi4mm_margin_tests.rs"]
mod phi4mm_margin_tests;
