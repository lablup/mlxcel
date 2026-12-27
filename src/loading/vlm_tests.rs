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

use super::{
    QwenVisionTokenIds, inherit_qwen_vision_quantization, load_vlm_weights_common,
    load_vlm_weights_common_filtered, qwen_vl_token_ids, qwen35_vl_token_ids, require_object_mut,
    rewrite_qwen3_vl_weight_key,
};
use crate::vision::encoders::qwen3_vl::Qwen3VLVisionConfig;
use serde_json::json;

#[test]
fn inherit_qwen_vision_quantization_uses_top_level_defaults() {
    let mut vision_config: Qwen3VLVisionConfig = serde_json::from_value(json!({
        "hidden_size": 1536
    }))
    .unwrap();
    let full_config = json!({
        "quantization": {
            "group_size": 128,
            "bits": 8
        }
    });

    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    assert_eq!(vision_config.quant_group_size, 128);
    assert_eq!(vision_config.quant_bits, 8);
}

#[test]
fn inherit_qwen_vision_quantization_preserves_existing_values() {
    let mut vision_config: Qwen3VLVisionConfig = serde_json::from_value(json!({
        "hidden_size": 1536,
        "quant_group_size": 32,
        "quant_bits": 6
    }))
    .unwrap();
    let full_config = json!({
        "quantization": {
            "group_size": 128,
            "bits": 8
        }
    });

    inherit_qwen_vision_quantization(&mut vision_config, &full_config);

    assert_eq!(vision_config.quant_group_size, 32);
    assert_eq!(vision_config.quant_bits, 6);
}

#[test]
fn rewrite_qwen3_vl_weight_key_rewrites_language_and_visual_prefixes() {
    assert_eq!(
        rewrite_qwen3_vl_weight_key(
            "model.language_model.layers.0.self_attn.q_proj.weight".into(),
            false
        ),
        "model.layers.0.self_attn.q_proj.weight"
    );
    assert_eq!(
        rewrite_qwen3_vl_weight_key("model.visual.blocks.0.attn.qkv.weight".into(), false),
        "vision_tower.blocks.0.attn.qkv.weight"
    );
    assert_eq!(
        rewrite_qwen3_vl_weight_key("language_model.lm_head.weight".into(), false),
        "lm_head.weight"
    );
}

#[test]
fn rewrite_qwen3_vl_weight_key_preserves_numbered_experts() {
    for leaf in ["weight", "scales", "biases", "global_scale"] {
        let bank = format!("layers.0.mlp.experts.3.up_proj.{leaf}");
        assert_eq!(
            rewrite_qwen3_vl_weight_key(format!("model.language_model.{bank}"), true),
            format!("model.{bank}")
        );
    }
}

#[test]
fn rewrite_qwen3_vl_weight_key_sanitizes_moe_expert_weights() {
    assert_eq!(
        rewrite_qwen3_vl_weight_key(
            "model.language_model.layers.0.mlp.experts.up_proj".into(),
            true
        ),
        "model.layers.0.mlp.switch_mlp.up_proj.weight"
    );
    assert_eq!(
        rewrite_qwen3_vl_weight_key(
            "model.language_model.layers.0.mlp.experts.up_proj.weight".into(),
            true
        ),
        "model.layers.0.mlp.switch_mlp.up_proj.weight"
    );
}

#[test]
fn require_object_mut_rejects_non_object_values() {
    let mut value = json!(7);
    let err = require_object_mut(&mut value, "test config")
        .unwrap_err()
        .to_string();
    assert!(err.contains("Expected test config to be a JSON object"));
}

#[test]
fn qwen_vl_token_ids_applies_defaults_and_overrides() {
    let defaults = QwenVisionTokenIds {
        image_token_id: 10,
        video_token_id: 11,
        vision_start_token_id: 12,
    };

    let ids = qwen_vl_token_ids(
        &json!({
            "image_token_id": 20,
            "vision_start_token_id": 22
        }),
        defaults,
    )
    .unwrap();

    assert_eq!(
        ids,
        QwenVisionTokenIds {
            image_token_id: 20,
            video_token_id: 11,
            vision_start_token_id: 22,
        }
    );
}

/// The older Qwen VL families still resolve their token ids through
/// [`qwen_vl_token_ids`] with per-family defaults, and #1163 must not change
/// that. The `vision_start_token_id` requirement is scoped to the Qwen3.5
/// family, where the historical default was stale.
///
/// The default triples below are exactly the ones the loaders pass in
/// `src/loading/vlm_qwen.rs`, and they match the shipped checkpoints
/// (`qwen2-vl-2b-4bit`, `qwen2.5-vl-3b-4bit`, `qwen3-vl-4b-4bit` all declare
/// 151652).
#[test]
fn older_qwen_vl_families_still_resolve_token_ids_from_defaults() {
    let qwen_vl = QwenVisionTokenIds {
        image_token_id: 151655,
        video_token_id: 151656,
        vision_start_token_id: 151652,
    };
    let glm4v = QwenVisionTokenIds {
        image_token_id: 151363,
        video_token_id: 151364,
        vision_start_token_id: 151339,
    };

    for (family, defaults) in [
        ("qwen2_vl", qwen_vl),
        ("qwen2_5_vl", qwen_vl),
        ("qwen3_vl", qwen_vl),
        ("qwen3_vl_moe", qwen_vl),
        ("glm4v", glm4v),
    ] {
        // A config that omits every id must still load, from the defaults.
        assert_eq!(
            qwen_vl_token_ids(&json!({}), defaults).unwrap(),
            defaults,
            "{family}: an empty config must fall back to the family defaults"
        );

        // A config that supplies them must win over the defaults.
        let overridden = qwen_vl_token_ids(
            &json!({
                "image_token_id": 7,
                "video_token_id": 8,
                "vision_start_token_id": 9
            }),
            defaults,
        )
        .unwrap();
        assert_eq!(
            overridden,
            QwenVisionTokenIds {
                image_token_id: 7,
                video_token_id: 8,
                vision_start_token_id: 9,
            },
            "{family}: explicit ids must be read from the config"
        );
    }
}

#[test]
fn qwen_vl_token_ids_rejects_negative_and_overflowing_config_ids() {
    let defaults = QwenVisionTokenIds {
        image_token_id: 151655,
        video_token_id: 151656,
        vision_start_token_id: 151652,
    };

    let negative = qwen_vl_token_ids(&json!({ "video_token_id": -1 }), defaults)
        .expect_err("negative Qwen-family token ids must not load");
    assert!(
        negative.to_string().contains("video_token_id"),
        "error must name the invalid field, got: {negative}"
    );

    let overflow = qwen_vl_token_ids(
        &json!({ "vision_start_token_id": 1_099_511_627_776i64 }),
        defaults,
    )
    .expect_err("overflowing Qwen-family token ids must not load");
    assert!(
        overflow.to_string().contains("vision_start_token_id"),
        "error must name the invalid field, got: {overflow}"
    );
}

/// The Qwen3.5 family requires `vision_start_token_id` from the config. The
/// removed 248045 default was stale for every shipped checkpoint in the
/// family, and a wrong start id mis-segments MRoPE vision spans silently
/// rather than failing.
#[test]
fn qwen35_vl_token_ids_requires_vision_start_from_config() {
    let err = qwen35_vl_token_ids(
        &json!({
            "image_token_id": 248056,
            "video_token_id": 248057
        }),
        248320,
    )
    .expect_err("a Qwen3.5 config without vision_start_token_id must not load");
    let message = err.to_string();
    assert!(
        message.contains("vision_start_token_id"),
        "error must name the missing key, got: {message}"
    );
    assert!(
        message.contains("248045"),
        "error must name the stale default it replaces, got: {message}"
    );
}

/// Pinned to the published `config.json` of `mlx-community/Qwen3.8-27B-4bit`
/// and `mlx-community/Qwen3.5-27B-4bit`, which agree on all three ids.
#[test]
fn qwen35_vl_token_ids_read_the_published_checkpoint_ids() {
    let ids = qwen35_vl_token_ids(
        &json!({
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054
        }),
        248320,
    )
    .expect("the published Qwen3.8-27B config supplies vision_start_token_id");

    assert_eq!(
        ids,
        QwenVisionTokenIds {
            image_token_id: 248056,
            video_token_id: 248057,
            // Not the old 248045 default.
            vision_start_token_id: 248053,
        }
    );
}

/// `image_token_id` and `video_token_id` keep their defaults for this family:
/// those constants do match every shipped checkpoint.
#[test]
fn qwen35_vl_token_ids_default_only_the_image_and_video_ids() {
    let ids = qwen35_vl_token_ids(&json!({ "vision_start_token_id": 248053 }), 248320)
        .expect("vision_start_token_id alone is enough to load");
    assert_eq!(
        ids,
        QwenVisionTokenIds {
            image_token_id: 248056,
            video_token_id: 248057,
            vision_start_token_id: 248053,
        }
    );
}

#[test]
fn qwen35_vl_token_ids_range_checks_default_image_and_video_ids() {
    let err = qwen35_vl_token_ids(&json!({ "vision_start_token_id": 248053 }), 248056)
        .expect_err("default image/video ids beyond vocab_size must not load");

    assert!(
        err.to_string().contains("image_token_id default"),
        "error must name the default token id field, got: {err}"
    );
}

/// `vision_start_token_id` used to be cast from `i64` to `i32` with a
/// silently truncating `as i32`. `2^40` (1099511627776) truncates to 0 under
/// that cast and used to load with no diagnostic, reproducing exactly the
/// silent-misassignment failure `qwen35_vl_token_ids` exists to close.
#[test]
fn qwen35_vl_token_ids_rejects_an_overflowing_vision_start() {
    let err = qwen35_vl_token_ids(
        &json!({ "vision_start_token_id": 1_099_511_627_776i64 }),
        248320,
    )
    .expect_err("a vision_start_token_id that overflows i32 must not load");
    let message = err.to_string();
    assert!(
        message.contains("vision_start_token_id") && message.contains("1099511627776"),
        "error must name the key and the offending value, got: {message}"
    );
}

/// A negative id used to pass through the old unchecked cast unchanged; it is
/// not a valid index into the checkpoint's vocabulary.
#[test]
fn qwen35_vl_token_ids_rejects_a_negative_vision_start() {
    let err = qwen35_vl_token_ids(&json!({ "vision_start_token_id": -5 }), 248320)
        .expect_err("a negative vision_start_token_id must not load");
    assert!(
        err.to_string().contains("vision_start_token_id"),
        "error must name the offending key, got: {err}"
    );
}

/// An id that fits in `i32` and is non-negative but exceeds the checkpoint's
/// own vocabulary is still a wrong start id: it mis-segments MRoPE vision
/// spans just as surely as an overflowing or negative one.
#[test]
fn qwen35_vl_token_ids_rejects_a_vision_start_beyond_vocab_size() {
    let err = qwen35_vl_token_ids(&json!({ "vision_start_token_id": 300_000 }), 248320)
        .expect_err("a vision_start_token_id past vocab_size must not load");
    assert!(
        err.to_string().contains("vocab_size"),
        "error must name the vocabulary bound, got: {err}"
    );
}

/// `image_token_id` and `video_token_id` get the same range treatment as
/// `vision_start_token_id`, not just presence-checking.
#[test]
fn qwen35_vl_token_ids_range_checks_image_and_video_ids_too() {
    let err = qwen35_vl_token_ids(
        &json!({ "vision_start_token_id": 248053, "image_token_id": -1 }),
        248320,
    )
    .expect_err("a negative image_token_id must not load");
    assert!(
        err.to_string().contains("image_token_id"),
        "error must name image_token_id, got: {err}"
    );

    let err = qwen35_vl_token_ids(
        &json!({ "vision_start_token_id": 248053, "video_token_id": 9_999_999_999i64 }),
        248320,
    )
    .expect_err("an overflowing video_token_id must not load");
    assert!(
        err.to_string().contains("video_token_id"),
        "error must name video_token_id, got: {err}"
    );
}

/// Write `config` and one F32 safetensors shard of `tensors` (name, shape)
/// into a fresh model directory.
fn write_tiny_vlm_checkpoint(
    config: &serde_json::Value,
    tensors: &[(&str, &[i64])],
) -> tempfile::TempDir {
    let tensors: Vec<_> = tensors
        .iter()
        .map(|&(name, shape)| {
            let count: i64 = shape.iter().product();
            let data = (0..count)
                .flat_map(|i| (1.0_f32 + i as f32).to_le_bytes())
                .collect();
            (name, "F32", shape, data)
        })
        .collect();
    write_vlm_checkpoint_bytes(config, &tensors)
}

/// Write `config` and one safetensors shard of `tensors` (name, safetensors
/// dtype, shape, little-endian data) into a fresh model directory.
fn write_vlm_checkpoint_bytes(
    config: &serde_json::Value,
    tensors: &[(&str, &str, &[i64], Vec<u8>)],
) -> tempfile::TempDir {
    use std::io::Write;
    let dir = tempfile::tempdir().expect("temp dir");
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let mut data: Vec<u8> = Vec::new();
    let mut header = serde_json::Map::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let header = serde_json::to_string(&header).unwrap();
    let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.write_all(&data).unwrap();
    dir
}

/// bf16 1.0, little-endian.
const BF16_ONE: [u8; 2] = [0x80, 0x3f];

/// A `quantization_config` counts as quantization at both levels, as it does
/// for the text loader (issue #4451), and the bf16 weights then keep their
/// dtype. An unquantized checkpoint still follows the platform's policy.
#[test]
fn quantization_config_keeps_vlm_bf16_weights_at_load() {
    use mlxcel_core::dtype;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let nvfp4 = json!({"quant_method": "modelopt", "quant_algo": "NVFP4"});
    let unquantized = if crate::models::bf16_to_f16_at_load(false, None) {
        dtype::FLOAT16
    } else {
        dtype::BFLOAT16
    };
    let quantized = if crate::models::bf16_to_f16_at_load(true, None) {
        dtype::FLOAT16
    } else {
        dtype::BFLOAT16
    };
    for (config, is_quantized) in [
        (json!({"model_type": "llava"}), false),
        (
            json!({"model_type": "llava", "quantization_config": nvfp4}),
            true,
        ),
        (
            json!({"model_type": "llava", "text_config": {"quantization_config": nvfp4}}),
            true,
        ),
        (
            json!({"model_type": "llava", "quantization": {"group_size": 64, "bits": 4}}),
            true,
        ),
        (
            json!({"model_type": "llava",
                   "text_config": {"quantization": {"group_size": 64, "bits": 4}}}),
            true,
        ),
    ] {
        let norm = "language_model.model.norm.weight";
        let dir = write_vlm_checkpoint_bytes(&config, &[(norm, "BF16", &[2], BF16_ONE.repeat(2))]);
        let weights = load_vlm_weights_common(dir.path(), None).expect("loads");
        assert_eq!(
            mlxcel_core::array_dtype(&weights[norm]),
            if is_quantized { quantized } else { unquantized },
            "{config}"
        );
    }
}

/// A per-tensor FP8 VLM declares only `quantization_config`, so it now counts
/// as quantized and skips the bf16 to f16 conversion with its FP8 arm. Its
/// scale still arrives as bf16, and the rewritten projection computes
/// `e4m3 * scale` in the dtype of the activation.
#[test]
fn a_per_tensor_fp8_vlm_keeps_its_scale_and_its_output() {
    use mlxcel_core::dtype;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let config = json!({
        "model_type": "mistral3",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": null}
    });
    let proj = "language_model.model.layers.0.mlp.up_proj";
    let weight = format!("{proj}.weight");
    let scale_key = format!("{proj}.weight_scale_inv");
    let norm = "language_model.model.norm.weight";
    // E4M3 0x38 is 1.0. bf16 0x3580 is 2^-20, an f16 subnormal; 0x35c0 is 1.5
    // times that.
    let dir = write_vlm_checkpoint_bytes(
        &config,
        &[
            (&weight, "F8_E4M3", &[4, 32], vec![0x38; 4 * 32]),
            (&scale_key, "BF16", &[], vec![0xc0, 0x35]),
            (norm, "BF16", &[32], BF16_ONE.repeat(32)),
        ],
    );
    let mut weights = load_vlm_weights_common(dir.path(), None).expect("loads");
    assert_eq!(
        mlxcel_core::array_dtype(&weights[&scale_key]),
        dtype::BFLOAT16
    );
    crate::models::rewrite_per_tensor_fp8(&mut weights).expect("rewrite");
    let layer = mlxcel_core::layers::UnifiedLinear::from_weights(&weights, proj, 32, 8)
        .expect("the rewritten projection loads");
    layer.check_shape(proj, 32, 4).expect("its logical shape");
    let x = mlxcel_core::ones(&[1, 32], dtype::FLOAT32);
    let y = mlxcel_core::astype(&layer.forward(&x), dtype::FLOAT32);
    mlxcel_core::eval(&y);
    // 32 weights of 1.0 at the scale 1.5 * 2^-20.
    let want = 32.0 * 1.5 * 2f32.powi(-20);
    for got in mlxcel_core::utils::array_to_vec_f32(&y) {
        assert!((got - want).abs() <= want * 1e-3, "{got}, not {want}");
    }
}

/// `native_global_scale` is the loader's own name for a resolved NVFP4 tensor
/// scale, so a VLM checkpoint that ships it is refused, as the text path
/// refuses it (issue #2444). Before, the VLM loaders never ran the flag pass.
#[test]
fn vlm_common_loader_refuses_a_shipped_native_global_scale() {
    let key = "language_model.model.layers.0.mlp.switch_mlp.gate_proj.native_global_scale";
    let dir = write_tiny_vlm_checkpoint(&json!({"model_type": "llava"}), &[(key, &[2])]);
    let err = load_vlm_weights_common(dir.path(), None)
        .err()
        .expect("a shipped resolved key must be refused")
        .to_string();
    assert!(err.contains(key), "the error must name the key: {err}");
}

/// A flagged per-expert `.global_scale` under `text_config.quantization` is
/// resolved to the key `SwitchLinear` hands to `gather_qmm`.
#[test]
fn vlm_common_loader_resolves_a_flagged_global_scale() {
    let path = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let config = json!({
        "model_type": "llava",
        "text_config": {"quantization": {path: {"group_size": 16, "bits": 4, "global_scale": true}}}
    });
    let weight = format!("{path}.weight");
    let scale = format!("{path}.global_scale");
    let dir = write_tiny_vlm_checkpoint(&config, &[(&weight, &[2, 1, 1]), (&scale, &[2])]);
    let weights = load_vlm_weights_common(dir.path(), None).expect("flagged scale resolves");
    assert!(weights.contains_key(&format!("{path}.native_global_scale")));
    assert!(!weights.contains_key(&scale));
}

/// The filtered loaders end in the same flag pass, and a flagged plane the
/// filter left out is skipped rather than reported as an incomplete export. A
/// flagged plane inside the filter without its scale still fails.
#[test]
fn vlm_filtered_loader_skips_flagged_planes_outside_the_filter() {
    let path = "language_model.model.layers.0.mlp.switch_mlp.gate_proj";
    let config = json!({
        "model_type": "llava",
        "quantization": {path: {"group_size": 16, "bits": 4, "global_scale": true}}
    });
    let weight = format!("{path}.weight");
    let scale = format!("{path}.global_scale");
    let dir = write_tiny_vlm_checkpoint(
        &config,
        &[
            (&weight, &[2, 1, 1]),
            (&scale, &[2]),
            ("talker.norm.weight", &[2]),
        ],
    );
    let weights =
        load_vlm_weights_common_filtered(dir.path(), None, |name| name.starts_with("talker."))
            .expect("a flagged plane outside the filter is not an incomplete export");
    assert!(weights.contains_key("talker.norm.weight"));

    let err = load_vlm_weights_common_filtered(dir.path(), None, |name| name != scale)
        .err()
        .expect("a loaded flagged plane without its scale must fail")
        .to_string();
    assert!(err.contains(&scale), "the error must name the scale: {err}");
}
