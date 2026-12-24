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

//! `mlxcel prepare-expert-stream`: write the contiguous expert file SSD expert
//! streaming reads automatically when present (issue #2882).

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use clap::Args;
use mlxcel::models::qwen4_exp::stream::source::write_contiguous_file;
use serde_json::Value;

/// Arguments for `mlxcel prepare-expert-stream`.
#[derive(Args, Debug)]
pub(crate) struct PrepareExpertStreamArgs {
    /// `qwen4_exp` checkpoint directory; the file is written inside it.
    #[arg(short, long, value_name = "PATH")]
    pub(crate) model: PathBuf,
}

pub(crate) fn run_prepare_expert_stream(args: PrepareExpertStreamArgs) -> Result<()> {
    let path = args.model.join("config.json");
    let config: Value = serde_json::from_slice(&mlxcel::models::sanitize_config_json_bytes(
        &std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?,
    ))
    .with_context(|| format!("parsing {}", path.display()))?;
    let (layers, num_experts) = stream_dimensions(&config, &args.model)?;
    let report =
        write_contiguous_file(&args.model, layers, num_experts).map_err(|error| anyhow!(error))?;
    println!(
        "Wrote {} ({:.2} GiB for {} layers), verified against the checkpoint.",
        report.path.display(),
        report.bytes as f64 / (1u64 << 30) as f64,
        report.layers,
    );
    Ok(())
}

/// The layer and expert counts the contiguous file is laid out by, or the
/// refusal for a checkpoint outside the `qwen4_exp` family. The family test
/// is the loader's own (`stream_geometry`), so the two cannot disagree about
/// which checkpoints stream.
fn stream_dimensions(config: &Value, model: &std::path::Path) -> Result<(usize, usize)> {
    if !mlxcel_core::drafter::config_is_qwen4_exp_family(config) {
        bail!(
            "{} is not a qwen4_exp-family checkpoint (model_type must be one of {:?})",
            model.display(),
            mlxcel_core::drafter::QWEN4_EXP_FAMILY_MODEL_TYPES
        );
    }
    if mlxcel::models::qwen4_exp::fp8::declares_fp8(config) {
        bail!(
            "{} stores FP8 experts, which are requantized to mxfp8 at load; a contiguous expert \
             file would hold the raw E4M3 bytes, so expert streaming is not available for it",
            model.display()
        );
    }
    if mlxcel::models::qwen4_exp::modelopt::declares_modelopt(config) {
        bail!(
            "{} stores ModelOpt NVFP4 experts, which are repacked at load; a contiguous expert \
             file would hold the raw E2M1 codes without their scales, so expert streaming is not \
             available for it",
            model.display()
        );
    }
    mlxcel::models::qwen4_exp::stream::stream_geometry(config).ok_or_else(|| {
        anyhow!(
            "{}/config.json has no num_hidden_layers / num_experts",
            model.display()
        )
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::stream_dimensions;

    /// Every `qwen4_exp` family spelling is accepted (issue #3767); the
    /// released `qwen4_moe` sizes come back as the file's layout.
    #[test]
    fn every_family_model_type_is_accepted() {
        let model = std::path::Path::new("ckpt");
        for model_type in mlxcel_core::drafter::QWEN4_EXP_FAMILY_MODEL_TYPES {
            let config = json!({
                "model_type": model_type,
                "text_config": {"num_hidden_layers": 40, "num_experts": 256},
            });
            assert_eq!(
                stream_dimensions(&config, model).unwrap(),
                (40, 256),
                "{model_type}"
            );
        }
    }

    #[test]
    fn another_family_is_refused_by_name() {
        let config = json!({
            "model_type": "qwen3_5_moe",
            "text_config": {"num_hidden_layers": 40, "num_experts": 256},
        });
        let error = stream_dimensions(&config, std::path::Path::new("ckpt")).unwrap_err();
        assert!(error.to_string().contains("qwen4_exp-family"), "{error}");
        assert!(error.to_string().contains("qwen4_moe"), "{error}");
    }

    /// The FP8 build's expert bytes are E4M3, not the packed experts a slot
    /// expects, so the file is refused by name (issue #3768).
    #[test]
    fn an_fp8_checkpoint_is_refused_by_name() {
        let config = json!({
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": 40, "num_experts": 256},
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        });
        let error = stream_dimensions(&config, std::path::Path::new("ckpt")).unwrap_err();
        assert!(error.to_string().contains("FP8"), "{error}");
    }

    /// A ModelOpt pack's expert bytes are E2M1 codes whose scales sit in
    /// separate tensors, so the file is refused by name (issue #4163).
    #[test]
    fn a_modelopt_checkpoint_is_refused_by_name() {
        let config = json!({
            "model_type": "qwen4_moe",
            "text_config": {"num_hidden_layers": 40, "num_experts": 256},
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts":
                        {"quant_algo": "NVFP4", "group_size": 16},
                },
            },
        });
        let error = stream_dimensions(&config, std::path::Path::new("ckpt")).unwrap_err();
        assert!(error.to_string().contains("ModelOpt NVFP4"), "{error}");
    }
}
