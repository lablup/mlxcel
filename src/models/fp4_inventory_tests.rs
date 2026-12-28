// Copyright 2026 Lablup Inc.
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
//! Tests of the FP4 inventory on header-only checkpoints (issue #4587).

use mlxcel_core::fp4_capability::{
    MX_DENSE_SM121, MX_DENSE_SYMBOL, NV_GATED_SM100A, NV_GATED_SYMBOL, NV_GROUPED_SM121,
    NV_GROUPED_SYMBOL,
};
use serde_json::json;

use super::*;

/// Write shards that hold only a header; a reader that touched tensor data
/// would run past the end of the file.
fn checkpoint(tensors: &[(String, &str, Vec<u64>)]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let header: serde_json::Map<String, Value> = tensors
        .iter()
        .map(|(name, dtype, shape)| {
            (
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}),
            )
        })
        .collect();
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    dir
}

/// A ModelOpt NVFP4 projection: byte-packed weight, float block scales.
fn nv(prefix: &str, output: u64, reduction: u64) -> Vec<(String, &'static str, Vec<u64>)> {
    vec![
        (
            format!("{prefix}.weight"),
            "U8",
            vec![output, reduction / 2],
        ),
        (
            format!("{prefix}.weight_scale"),
            "F16",
            vec![output, reduction / 16],
        ),
        (format!("{prefix}.input_scale"), "F32", vec![]),
    ]
}

/// A stacked MLX MXFP4 expert projection.
fn mx(prefix: &str, output: u64, reduction: u64) -> Vec<(String, &'static str, Vec<u64>)> {
    vec![
        (
            format!("{prefix}.weight"),
            "U32",
            vec![32, output, reduction / 8],
        ),
        (
            format!("{prefix}.scales"),
            "U8",
            vec![32, output, reduction / 32],
        ),
    ]
}

fn modelopt(model_type: &str, ignore: &[&str]) -> Value {
    let fp4 = json!({"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16});
    json!({"model_type": model_type, "quantization_config": {
        "quant_method": "modelopt", "quant_algo": "NVFP4",
        "config_groups": {"group_0": {
            "weights": fp4, "input_activations": fp4, "targets": ["Linear"]
        }},
        "ignore": ignore,
    }})
}

fn device(major: u32, minor: u32) -> Option<Fp4DeviceCapabilities> {
    Some(Fp4DeviceCapabilities {
        index: 0,
        compute_capability: (major, minor),
    })
}

const SM121: Fp4BuildCapabilities = Fp4BuildCapabilities {
    compiled_targets: NV_GROUPED_SM121 | MX_DENSE_SM121,
    kernel_symbols: NV_GROUPED_SYMBOL | MX_DENSE_SYMBOL,
};

fn verdicts(groups: &[Fp4Group]) -> Vec<(Fp4Operation, bool, usize)> {
    groups
        .iter()
        .map(|g| (g.operation, g.verdict.is_ok(), g.projections))
        .collect()
}

#[test]
fn weight_only_mxfp4_experts_are_eligible_and_affine_layers_are_not_listed() {
    let mut tensors = Vec::new();
    for layer in 0..2 {
        for leaf in ["gate_proj", "up_proj", "down_proj"] {
            tensors.extend(mx(
                &format!("model.layers.{layer}.mlp.experts.{leaf}"),
                2880,
                2880,
            ));
        }
        let q = format!("model.layers.{layer}.self_attn.q_proj");
        tensors.push((format!("{q}.weight"), "U32", vec![4096, 360]));
        tensors.push((format!("{q}.scales"), "BF16", vec![4096, 45]));
    }
    let dir = checkpoint(&tensors);
    let affine = json!({"group_size": 64, "bits": 4, "mode": "affine"});
    let config = json!({"model_type": "gpt_oss", "quantization": {
        "group_size": 32, "bits": 4, "mode": "mxfp4",
        "model.layers.0.self_attn.q_proj": affine,
        "model.layers.1.self_attn.q_proj": affine,
    }});
    let groups = fp4_inventory(dir.path(), &config, SM121, device(12, 1)).unwrap();
    assert_eq!(verdicts(&groups), [(Fp4Operation::RoutedMoe, true, 6)]);
    assert_eq!(
        groups[0].verdict,
        Ok(Fp4KernelVariant::MxGroupedMoeBlackwellCutlass)
    );
    assert_eq!(groups[0].layers, BTreeSet::from([0, 1]));
}

#[test]
fn unsupported_backends_name_the_missing_piece() {
    let dir = checkpoint(&mx("model.layers.0.mlp.experts.up_proj", 2880, 2880));
    let config = json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}});
    let none = Fp4BuildCapabilities {
        compiled_targets: 0,
        kernel_symbols: 0,
    };
    for (build, device, why) in [
        (none, None, Fp4UnavailableReason::NonCuda),
        (none, device(12, 1), Fp4UnavailableReason::KernelNotCompiled),
        (SM121, device(9, 0), Fp4UnavailableReason::UnsupportedDevice),
        (
            Fp4BuildCapabilities {
                kernel_symbols: 0,
                ..SM121
            },
            device(12, 1),
            Fp4UnavailableReason::MissingSymbol,
        ),
    ] {
        let groups = fp4_inventory(dir.path(), &config, build, device).unwrap();
        assert_eq!(groups[0].verdict, Err(Fp4Ineligible::Kernel(why)));
    }
}

const EXPERT_LEAVES: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Two calibrated NVFP4 experts in each of `layers`.
fn nv_experts(layers: std::ops::Range<u32>) -> Vec<(String, &'static str, Vec<u64>)> {
    let mut tensors = Vec::new();
    for layer in layers {
        for expert in 0..2 {
            for leaf in EXPERT_LEAVES {
                let (output, reduction) = match leaf {
                    "down_proj" => (2048, 768),
                    _ => (768, 2048),
                };
                tensors.extend(nv(
                    &format!("model.layers.{layer}.mlp.experts.{expert}.{leaf}"),
                    output,
                    reduction,
                ));
            }
        }
    }
    tensors
}

/// Operation, verdict and size of every group, in a stable order.
fn summary(
    tensors: &[(String, &'static str, Vec<u64>)],
    config: &Value,
) -> Vec<(&'static str, Result<Fp4KernelVariant, Fp4Ineligible>, usize)> {
    let dir = checkpoint(tensors);
    let mut found: Vec<_> = fp4_inventory(dir.path(), config, SM121, device(12, 1))
        .unwrap()
        .iter()
        .map(|g| (g.operation.as_str(), g.verdict, g.projections))
        .collect();
    found.sort_by_key(|(op, verdict, _)| (*op, format!("{verdict:?}")));
    found
}

const ROUTED: Result<Fp4KernelVariant, Fp4Ineligible> = Ok(Fp4KernelVariant::NvGroupedMoeBlackwell);

#[test]
fn every_exclusion_has_its_reason() {
    let mut tensors = nv_experts(0..1);
    tensors.extend(nv("model.layers.0.self_attn.q_proj", 4096, 2048));
    tensors.extend(nv("model.layers.0.mlp.gate", 128, 2048));
    tensors.extend(nv("model.embed_tokens", 1024, 2048));
    tensors.extend(nv("lm_head", 1024, 2048));
    assert_eq!(
        summary(&tensors, &modelopt("qwen3_moe", &["lm_head"])),
        [
            ("dense", Err(Fp4Ineligible::Embedding), 1),
            (
                "dense",
                Err(Fp4Ineligible::Kernel(
                    Fp4UnavailableReason::UnsupportedActivation
                )),
                1
            ),
            (
                "dense",
                Err(Fp4Ineligible::Policy(Fp4PlanReason::Excluded)),
                1
            ),
            ("dense", Err(Fp4Ineligible::RoutingScore), 1),
            ("routed_moe", ROUTED, 6),
        ]
    );
}

#[test]
fn one_unusable_expert_plane_keeps_its_whole_layer_on_w4a16() {
    let config = modelopt("qwen3_moe", &[]);
    let without = |suffix: &str| {
        let mut tensors = nv_experts(0..2);
        tensors.retain(|(name, ..)| !name.contains(suffix));
        tensors
    };
    assert_eq!(
        summary(
            &without("layers.1.mlp.experts.1.up_proj.input_scale"),
            &config
        ),
        [
            ("routed_moe", Err(Fp4Ineligible::IncompleteExperts), 5),
            ("routed_moe", Err(Fp4Ineligible::MissingCalibration), 1),
            ("routed_moe", ROUTED, 6),
        ]
    );
    assert_eq!(
        summary(&without("layers.1.mlp.experts.1.up_proj"), &config),
        [
            ("routed_moe", Err(Fp4Ineligible::IncompleteExperts), 5),
            ("routed_moe", ROUTED, 6),
        ]
    );
}

#[test]
fn routed_nvfp4_needs_a_family_that_calls_the_adapter() {
    let tensors = nv_experts(0..1);
    assert_eq!(
        summary(&tensors, &modelopt("qwen4_moe", &[])),
        [("routed_moe", Err(Fp4Ineligible::UnroutedFamily), 6)]
    );
    let mut nested = modelopt("internvl_chat", &[]);
    nested["llm_config"] = json!({"model_type": "qwen3_moe"});
    assert_eq!(summary(&tensors, &nested), [("routed_moe", ROUTED, 6)]);
}

#[test]
fn undeclared_and_inverted_calibration_counts() {
    // Weights are declared and activations are not, but the scales are there.
    let weight_only = json!({
        "model_type": "qwen3_moe",
        "quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    });
    let mut tensors = nv_experts(0..1);
    assert_eq!(summary(&tensors, &weight_only), [("routed_moe", ROUTED, 6)]);

    // compressed-tensors stores the inverse under another name.
    for (name, ..) in &mut tensors {
        if name.ends_with(".weight") {
            *name = name.replace(".weight", ".weight_packed");
        }
        *name = name.replace(".input_scale", ".input_global_scale");
    }
    assert_eq!(
        summary(&tensors, &modelopt("qwen3_moe", &[])),
        [("routed_moe", ROUTED, 6)]
    );
}

#[test]
fn layers_of_other_towers_are_not_decoder_layers() {
    assert_eq!(layer_index("model.layers.7.mlp.up_proj"), Some(7));
    assert_eq!(layer_index("model.language_model.layers.7.mlp"), Some(7));
    assert_eq!(layer_index("mtp.layers.0.mlp.up_proj"), None);
    assert_eq!(layer_index("model.vision_tower.layers.3.fc1"), None);
    assert_eq!(layer_index("lm_head"), None);
}

#[test]
fn only_the_gemma4_mlp_uses_the_gated_kernel() {
    let dir = checkpoint(&nv(
        "model.language_model.layers.0.mlp.gate_proj",
        21504,
        5376,
    ));
    let sm100 = Fp4BuildCapabilities {
        compiled_targets: NV_GATED_SM100A,
        kernel_symbols: NV_GATED_SYMBOL,
    };
    let judge = |model_type: &str, build, device| {
        let config = modelopt(model_type, &[]);
        verdicts(&fp4_inventory(dir.path(), &config, build, device).unwrap())
    };
    assert_eq!(
        judge("gemma4", sm100, device(10, 0)),
        [(Fp4Operation::GatedMlp, true, 1)]
    );
    assert_eq!(
        judge("gemma4", SM121, device(12, 1)),
        [(Fp4Operation::GatedMlp, false, 1)]
    );
    assert_eq!(
        judge("qwen3", sm100, device(10, 0)),
        [(Fp4Operation::Dense, false, 1)]
    );
}

#[test]
fn a_plane_packed_in_another_format_is_not_eligible() {
    let dir = checkpoint(&mx("model.layers.0.mlp.experts.up_proj", 2880, 2880));
    let config = json!({"quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}});
    let groups = fp4_inventory(dir.path(), &config, SM121, device(12, 1)).unwrap();
    assert_eq!(groups[0].verdict, Err(Fp4Ineligible::PackedLayout));
}

#[test]
fn checkpoints_without_fp4_are_empty_and_broken_ones_are_errors() {
    let dir = checkpoint(&mx("model.layers.0.mlp.experts.up_proj", 2880, 2880));
    let inventory = |dir: &Path, config: &Value| fp4_inventory(dir, config, SM121, device(12, 1));
    // The loaders infer an undeclared format from the packed shape.
    let undeclared = json!({"quantization": {"group_size": 32, "bits": 4}});
    for config in [undeclared, json!({})] {
        let groups = inventory(dir.path(), &config).unwrap();
        assert_eq!(verdicts(&groups), [(Fp4Operation::RoutedMoe, true, 1)]);
    }
    let affine = checkpoint(&[
        (
            "model.layers.0.mlp.up_proj.weight".into(),
            "U32",
            vec![2880, 360],
        ),
        (
            "model.layers.0.mlp.up_proj.scales".into(),
            "BF16",
            vec![2880, 90],
        ),
    ]);
    assert_eq!(inventory(affine.path(), &json!({})), Ok(vec![]));

    let mxfp4 = json!({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}});
    let empty = tempfile::tempdir().unwrap();
    assert!(inventory(empty.path(), &mxfp4).is_err(), "no weights");
    std::fs::write(empty.path().join("model.safetensors"), b"garbage").unwrap();
    assert!(inventory(empty.path(), &mxfp4).is_err(), "no header");
}
