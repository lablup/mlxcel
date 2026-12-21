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

/// `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` `config.json`, reduced.
fn packed_config() -> Value {
    json!({
        "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "is_causal": false,
        "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
        "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": 202048, "num_target_layers": 52, "sliding_window": 2048,
        "use_sliding_window": true,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                        "sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": 16, "mask_token_id": 201818,
            "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16
        },
        "quantization_config": {
            "quant_method": "fractional_q4", "bits": 4, "group_size": 256, "format": "packed"
        }
    })
}

#[test]
fn the_packed_block_becomes_the_converted_affine_layout() {
    let config = affine_config(packed_config()).expect("the release's layout converts");
    assert!(config.get("quantization_config").is_none());
    let parsed = RaonDFlash2Config::from_json(&config).expect("core reads the rewritten config");
    assert_eq!(parsed.linear_quant(), (MLX_GROUP_SIZE, 4));
}

#[test]
fn another_packed_layout_is_refused_by_name() {
    let mut config = packed_config();
    config["quantization_config"]["group_size"] = json!(128);
    let err = affine_config(config).expect_err("group 128 is not the release's");
    assert!(err.to_string().contains("groups of 256"), "{err}");
}

#[test]
fn only_a_packed_dflash2_directory_takes_this_loader() {
    let write = |config: &Value| {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
        dir
    };
    let packed = write(&packed_config());
    assert!(is_fractional_q4_dflash2_dir(packed.path()));

    let mut mlx = packed_config();
    mlx.as_object_mut()
        .expect("object")
        .remove("quantization_config");
    mlx["quantization"] = json!({"group_size": 64, "bits": 4});
    let mlx = write(&mlx);
    assert!(!is_fractional_q4_dflash2_dir(mlx.path()));

    let target = write(&json!({
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}
    }));
    assert!(!is_fractional_q4_dflash2_dir(target.path()));
}
