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

use super::*;
use mlxcel_core::fp4_policy::{Fp4ActivationScheme::*, Fp4Exclusion::*, Fp4Format::*};
use serde_json::json;

fn projection(config: &Value, prefix: &str) -> Fp4Projection {
    Fp4CheckpointMetadata::from_config(Some(config))
        .unwrap()
        .projection(prefix, Fp4Operation::Dense)
        .unwrap()
}

#[test]
fn modelopt_static_metadata_matches_original_and_rewritten_namespaces() {
    let fp4 = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
    let config = json!({"quantization_config":{
        "quant_method":"modelopt","quant_algo":"NVFP4",
        "config_groups":{"group_0":{"weights":fp4,"input_activations":fp4,"targets":["Linear"]}},
        "ignore":["model.language_model.layers.0.self_attn*"],
        "exclude_modules":["lm_head"]
    }});
    for prefix in [
        "model.language_model.layers.1.mlp.gate_proj",
        "language_model.model.layers.1.mlp.gate_proj",
        "model.layers.1.mlp.gate_proj",
    ] {
        let got = projection(&config, prefix);
        assert_eq!(got.weight_format, Some(NvFp4), "{prefix}");
        assert_eq!(got.activation, Static(NvFp4), "{prefix}");
        assert_eq!(got.exclusion, Included, "{prefix}");
    }
    assert_eq!(
        projection(&config, "language_model.model.layers.0.self_attn.q_proj").exclusion,
        Excluded
    );
    assert_eq!(projection(&config, "lm_head").exclusion, Excluded);
}

#[test]
fn generated_mlx_weight_map_does_not_erase_vendor_activation_metadata() {
    let fp4 = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
    let config = json!({
        "quantization":{"group_size":16,"bits":4,"mode":"nvfp4"},
        "quantization_config":{
            "quant_method":"modelopt","quant_algo":"NVFP4",
            "config_groups":{"group_0":{"weights":fp4,"input_activations":fp4,"targets":["Linear"]}}
        }
    });
    assert_eq!(
        projection(&config, "model.layers.0.mlp.gate_proj").activation,
        Static(NvFp4)
    );
}

#[test]
fn whole_checkpoint_w4a16_overrides_stale_static_calibration() {
    let fp4 = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
    let config = json!({"quantization_config":{
        "quant_method":"modelopt","quant_algo":"W4A16_NVFP4",
        "config_groups":{"group_0":{"weights":fp4,"input_activations":fp4,"targets":["Linear"]}}
    }});
    let projection = projection(&config, "model.layers.0.mlp.gate_proj");
    assert_eq!(projection.activation, WeightOnly);
    assert!(projection.compatible);
}

#[test]
fn dynamic_and_weight_only_declarations_never_invent_static_calibration() {
    let config = json!({"quantization_config":{
        "quant_method":"compressed-tensors","format":"nvfp4-pack-quantized",
        "config_groups":{
            "dynamic":{"format":"nvfp4-pack-quantized","weights":{"num_bits":4,"type":"float","group_size":16},"input_activations":{"dynamic":"local","num_bits":4,"type":"float","group_size":16},"targets":["model.layers.0.mlp"]},
            "weight_only":{"format":"nvfp4-pack-quantized","weights":{"num_bits":4,"type":"float","group_size":16},"targets":["model.layers.1.mlp"]}
        }
    }});
    assert_eq!(
        projection(&config, "model.layers.0.mlp.gate_proj").activation,
        Dynamic(NvFp4)
    );
    assert_eq!(
        projection(&config, "model.layers.1.mlp.gate_proj").activation,
        WeightOnly
    );
}

#[test]
fn compressed_tensors_non_fp4_groups_are_ignored() {
    for format in ["pack-quantized", "mixed-precision"] {
        let config = json!({"quantization_config":{
            "quant_method":"compressed-tensors","format":format,
            "config_groups":{"group_0":{
                "format":format,
                "weights":{"num_bits":4,"type":"float","group_size":16},
                "targets":["Linear"]
            }}
        }});
        let projection = projection(&config, "model.layers.0.mlp.gate_proj");
        assert_eq!(projection.weight_format, None, "{format}");
        assert_eq!(projection.activation, WeightOnly, "{format}");
        assert!(projection.compatible, "{format}");
    }
}

#[test]
fn compressed_tensors_malformed_fp4_weight_metadata_is_rejected() {
    let config = json!({"quantization_config":{
        "quant_method":"compressed-tensors","format":"nvfp4-pack-quantized",
        "config_groups":{"group_0":{
            "format":"nvfp4-pack-quantized",
            "weights":{"num_bits":8,"type":"float","group_size":16},
            "targets":["Linear"]
        }}
    }});
    let error = Fp4CheckpointMetadata::from_config(Some(&config)).unwrap_err();
    assert!(error.contains("declares FP4"), "{error}");
    assert!(error.contains("bits Some(8)"), "{error}");
}

#[test]
fn compressed_tensors_static_and_dynamic_format_mismatches_fail_closed() {
    for dynamic in [json!(false), json!("local")] {
        let config = json!({"quantization_config":{
            "quant_method":"compressed-tensors","format":"nvfp4-pack-quantized",
            "config_groups":{"group_0":{
                "format":"nvfp4-pack-quantized",
                "weights":{"num_bits":4,"type":"float","group_size":16},
                "input_activations":{
                    "dynamic":dynamic,"num_bits":4,"type":"float","group_size":32
                },
                "targets":["Linear"]
            }}
        }});
        let projection = projection(&config, "model.layers.0.mlp.gate_proj");
        assert_eq!(projection.weight_format, Some(NvFp4));
        assert_eq!(
            projection.activation,
            if dynamic == json!(false) {
                Static(MxFp4)
            } else {
                Dynamic(MxFp4)
            }
        );
        assert!(!projection.compatible, "{dynamic}");
    }
}

#[test]
fn a_targeted_group_does_not_quantize_an_undeclared_layer() {
    let config = json!({"quantization_config":{
        "quant_method":"modelopt","quant_algo":"NVFP4",
        "config_groups":{"only_layer_zero":{
            "weights":{"num_bits":4,"type":"float","group_size":16},
            "input_activations":{"dynamic":false,"num_bits":4,"type":"float","group_size":16},
            "targets":["model.layers.0.mlp"]
        }}
    }});
    assert_eq!(
        projection(&config, "model.layers.0.mlp.gate_proj").weight_format,
        Some(NvFp4)
    );
    let missing = projection(&config, "model.layers.1.mlp.gate_proj");
    assert_eq!(missing.weight_format, None);
    assert_eq!(missing.activation, WeightOnly);
}

#[test]
fn mixed_precision_is_resolved_per_projection_and_w4a16_wins_locally() {
    let fp4 = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
    let config = json!({"quantization_config":{
        "quant_method":"modelopt_fp4","quant_algo":"MIXED_PRECISION",
        "config_groups":{"group_0":{"weights":fp4,"input_activations":fp4,"targets":["Linear"]}},
        "quantized_layers":{
            "model.layers.0.self_attn.q_proj":{"quant_algo":"W4A16_NVFP4","group_size":16},
            "model.layers.0.self_attn.k_proj":{"quant_algo":"NVFP4","group_size":16},
            "model.layers.0.self_attn.v_proj":{"quant_algo":"FP8"}
        }
    }});
    assert_eq!(
        projection(&config, "model.layers.0.self_attn.q_proj").activation,
        WeightOnly
    );
    assert_eq!(
        projection(&config, "model.layers.0.self_attn.k_proj").activation,
        Static(NvFp4)
    );
    assert_eq!(
        projection(&config, "model.layers.0.self_attn.v_proj").weight_format,
        None
    );
}

#[test]
fn mlx_mxfp4_is_weight_only_and_affine_overrides_do_not_inherit_it() {
    let config = json!({
        "quantization":{"group_size":32,"bits":4,"mode":"mxfp4",
            "model.layers.0.self_attn.q_proj":{"group_size":64,"bits":4,"mode":"affine"},
            "model.layers.0.mlp.router":{"group_size":64,"bits":8}
        },
        "quantization_config":{"group_size":32,"bits":4,"mode":"mxfp4",
            "model.layers.0.self_attn.q_proj":{"group_size":64,"bits":4,"mode":"affine"},
            "model.layers.0.mlp.router":{"group_size":64,"bits":8}
        }
    });
    let experts = projection(&config, "model.layers.0.mlp.experts.gate_up_proj");
    assert_eq!(experts.weight_format, Some(MxFp4));
    assert_eq!(experts.activation, WeightOnly);
    assert_eq!(
        projection(&config, "model.layers.0.self_attn.q_proj").weight_format,
        None
    );
    assert_eq!(
        projection(&config, "model.layers.0.mlp.router").weight_format,
        None
    );
}

#[test]
fn conflicting_activation_metadata_fails_closed_but_weight_conflicts_are_errors() {
    let static_nv = json!({"dynamic":false,"num_bits":4,"type":"float","group_size":16});
    let dynamic_nv = json!({"dynamic":true,"num_bits":4,"type":"float","group_size":16});
    let config = json!({
        "quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"a":{"weights":static_nv,"input_activations":static_nv,"targets":["Linear"]}}},
        "text_config":{"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"b":{"weights":dynamic_nv,"input_activations":dynamic_nv,"targets":["Linear"]}}}}
    });
    let activation_conflict = projection(&config, "model.layers.0.mlp.gate_proj");
    assert!(!activation_conflict.compatible);

    let conflict = json!({"quantization_config":{"quant_method":"compressed-tensors","config_groups":{
        "nv":{"format":"nvfp4-pack-quantized","weights":{"num_bits":4,"type":"float","group_size":16},"targets":["Linear"]},
        "mx":{"format":"mxfp4-pack-quantized","weights":{"num_bits":4,"type":"float","group_size":32},"targets":["Linear"]}
    }}});
    let error = Fp4CheckpointMetadata::from_config(Some(&conflict))
        .unwrap()
        .projection("model.layers.0.mlp.gate_proj", Fp4Operation::Dense)
        .unwrap_err();
    assert!(error.contains("conflicting FP4 weight metadata"), "{error}");
}

#[test]
fn malformed_weight_metadata_is_rejected_while_bad_activation_is_incompatible() {
    let bad_weight = json!({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"g":{"weights":{"num_bits":4,"type":"float","group_size":32},"targets":["Linear"]}}}});
    let error = Fp4CheckpointMetadata::from_config(Some(&bad_weight)).unwrap_err();
    assert!(error.contains("conflicts with group_size"), "{error}");

    let bad_activation = json!({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"g":{
        "weights":{"num_bits":4,"type":"float","group_size":16},
        "input_activations":{"dynamic":false,"num_bits":4,"type":"float","group_size":32},
        "targets":["Linear"]
    }}}});
    let bad_activation = projection(&bad_activation, "model.layers.0.mlp.gate_proj");
    assert_eq!(bad_activation.activation, Static(MxFp4));
    assert!(!bad_activation.compatible);
}

#[test]
fn invalid_regex_is_a_contextual_metadata_error() {
    let config = json!({"quantization_config":{"quant_method":"modelopt","quant_algo":"NVFP4","config_groups":{"g":{"weights":{"num_bits":4,"type":"float","group_size":16},"targets":["re:("]}}}});
    let error = Fp4CheckpointMetadata::from_config(Some(&config)).unwrap_err();
    assert!(error.contains("invalid FP4 metadata pattern"), "{error}");
}
