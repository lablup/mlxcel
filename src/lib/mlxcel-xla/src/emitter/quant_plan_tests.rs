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

//! The OpenXLA quantization gate (issue #4193): which declared quantizations
//! load, which are refused by name, and how a header resolves per tensor.

use serde_json::json;

use super::*;

/// The `quantization_config` blocks of gemma-4-31b-it-nvfp4,
/// qwen3-30b-a3b-nvfp4 (both ModelOpt) and qwen3.8-27b-fp8, trimmed.
fn hugging_face_configs() -> [(&'static str, Value); 3] {
    [
        (
            "modelopt",
            json!({"model_type": "gemma4", "quantization_config":
                {"quant_method": "modelopt", "quant_algo": "NVFP4", "producer": {}}}),
        ),
        (
            "modelopt",
            json!({"model_type": "qwen3_moe", "quantization_config":
                {"quant_method": "modelopt", "quant_algo": "NVFP4"}}),
        ),
        (
            "fp8",
            json!({"model_type": "qwen3_5", "quantization_config":
                {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]}}),
        ),
    ]
}

#[test]
fn hugging_face_quant_methods_are_refused_by_name() {
    for (method, config) in hugging_face_configs() {
        let err = parse_quantization(&config).expect_err("refused");
        assert!(err.contains(&format!("{method:?}")), "{err}");
        assert!(err.contains("OpenXLA"), "{err}");
        // The full config reader refuses before any family reader runs, so
        // the reason names the quant method rather than the model type.
        let err = Config::from_json_str(&config.to_string()).expect_err("refused");
        assert!(err.contains(method), "{err}");
    }
}

#[test]
fn modes_without_a_decoder_are_refused_and_mlx_modes_load() {
    let err = parse_quantization(&json!({"quantization":
        {"bits": 8, "group_size": 32, "mode": "mxfp8"}}))
    .expect_err("mxfp8");
    assert!(err.contains("mxfp8"), "{err}");
    // A per-module mxfp8 override is refused the same way.
    assert!(
        parse_quantization(&json!({"quantization": {"bits": 4, "group_size": 64,
            "model.layers.0.mlp.down_proj": {"bits": 8, "group_size": 32, "mode": "mxfp8"}}}))
        .is_err()
    );
    // An unknown mode fails closed with its name.
    let err = parse_quantization(&json!({"quantization":
        {"bits": 4, "group_size": 64, "mode": "optiq"}}))
    .expect_err("unknown");
    assert!(err.contains("optiq"), "{err}");

    let nvfp4 = parse_quantization(&json!({"quantization":
        {"bits": 4, "group_size": 16, "mode": "nvfp4"}}))
    .unwrap()
    .unwrap();
    assert_eq!(nvfp4.mode(), QuantMode::Nvfp4);
    assert!(!nvfp4.is_affine());
    let affine = parse_quantization(&json!({"quantization": {"bits": 4, "group_size": 64}}))
        .unwrap()
        .unwrap();
    assert_eq!(affine, QuantConfig::affine(4, 64));
    assert!(affine.is_affine());
    assert_eq!(parse_quantization(&json!({})), Ok(None));
}

#[test]
fn affine_only_readers_refuse_block_float_by_name() {
    let err = parse_affine_quantization(
        &json!({"quantization": {"bits": 4, "group_size": 32, "mode": "mxfp4"}}),
        "Gemma3n",
    )
    .expect_err("affine only");
    assert!(err.contains("Gemma3n") && err.contains("mxfp4"), "{err}");
    assert!(
        parse_affine_quantization(
            &json!({"quantization": {"bits": 4, "group_size": 64}}),
            "Gemma3n"
        )
        .unwrap()
        .is_some()
    );
}

/// An NVFP4 plane needs its `.global_scale` sidecar exactly when the config
/// flags it, as on the MLX path.
#[test]
fn header_resolution_enforces_the_global_scale_flag() {
    let quant = parse_quantization(&json!({"quantization": {
        "bits": 4, "group_size": 16, "mode": "nvfp4",
        "model.layers.0.mlp.switch_mlp.up_proj":
            {"bits": 4, "group_size": 16, "mode": "nvfp4", "global_scale": true},
    }}))
    .unwrap()
    .unwrap();
    let t = |dtype: &str, shape: &[usize]| (dtype.to_string(), shape.to_vec());
    let expert = "model.layers.0.mlp.switch_mlp.up_proj";
    let dense = "model.layers.0.self_attn.q_proj";
    let mut header = HashMap::from([
        (format!("{expert}.scales"), t("U8", &[64, 1024, 128])),
        (format!("{expert}.global_scale"), t("F32", &[64])),
        (format!("{dense}.scales"), t("U8", &[2048, 128])),
    ]);
    let spec =
        resolve_header_tensor(quant.plan(), &header, expert, &[64, 1024, 256], None).unwrap();
    assert!(spec.global_scale && spec.mode == QuantMode::Nvfp4);
    assert!(
        !resolve_header_tensor(quant.plan(), &header, dense, &[2048, 256], None)
            .unwrap()
            .global_scale
    );
    // An undeclared sidecar is refused, as is a declared one that is missing.
    header.insert(format!("{dense}.global_scale"), t("F32", &[1]));
    assert!(resolve_header_tensor(quant.plan(), &header, dense, &[2048, 256], None).is_err());
    header.remove(&format!("{expert}.global_scale"));
    assert!(resolve_header_tensor(quant.plan(), &header, expert, &[64, 1024, 256], None).is_err());
}

/// A stacked expert bank stored one tensor per expert, with its companions in
/// the same per-expert form, resolves through the header as the loader
/// restacks it (#4191), and a root-wrapped name resolves through its root.
#[test]
fn header_resolution_restacks_per_expert_tensors() {
    let quant = parse_quantization(&json!({"quantization": {"bits": 4, "group_size": 64}}))
        .unwrap()
        .unwrap();
    let t = |dtype: &str, shape: &[usize]| (dtype.to_string(), shape.to_vec());
    let mut header = HashMap::new();
    for e in 0..2 {
        let p = format!("model.layers.0.mlp.experts.{e}.up_proj");
        header.insert(format!("{p}.weight"), t("U32", &[1024, 256]));
        header.insert(format!("{p}.scales"), t("BF16", &[1024, 32]));
        header.insert(format!("{p}.biases"), t("BF16", &[1024, 32]));
    }
    let stacked = "model.layers.0.mlp.switch_mlp.up_proj.weight";
    let (name, (dtype, shape)) = header_checkpoint_tensor(
        &header,
        crate::checkpoint_root::CheckpointRoot::IDENTITY,
        stacked,
        Some(2),
    )
    .unwrap()
    .expect("the per-expert tensors restack");
    assert_eq!((name.as_str(), dtype.as_str()), (stacked, "U32"));
    assert_eq!(shape, [2, 1024, 256]);
    let prefix = stacked.strip_suffix(".weight").unwrap();
    let spec = resolve_header_tensor(quant.plan(), &header, prefix, &shape, Some(2)).unwrap();
    assert_eq!(
        (spec.mode, spec.bits, spec.group_size),
        (QuantMode::Affine, 4, 64)
    );
    // A config expert count the checkpoint does not hold is refused by name.
    assert!(
        header_checkpoint_tensor(
            &header,
            crate::checkpoint_root::CheckpointRoot::IDENTITY,
            stacked,
            Some(3),
        )
        .is_err()
    );
    // Experts that disagree on shape cannot stack.
    header.insert(
        "model.layers.0.mlp.experts.1.up_proj.scales".to_string(),
        t("BF16", &[1024, 16]),
    );
    assert!(resolve_header_tensor(quant.plan(), &header, prefix, &shape, Some(2)).is_err());
}

/// A uniform 3/5/6-bit export must leave the packed paths (the MoE bank takes
/// them by default off Metal) and dequantize at load.
#[test]
fn packed_paths_take_only_word_aligned_affine_widths() {
    for bits in [1, 2, 4, 8] {
        assert_eq!(QuantConfig::affine(bits, 64).check_packed_width(), Ok(()));
    }
    for bits in [3, 5, 6] {
        assert!(QuantConfig::affine(bits, 64).check_packed_width().is_err());
    }
}
