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

use super::ModelType;
use super::detection::{detect_hunyuan_model_type, detect_text_or_vlm, has_vision_config};
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn has_vision_config_detects_vlm_configs() {
    assert!(has_vision_config(
        &json!({ "vision_config": { "hidden_size": 1024 } })
    ));
    assert!(!has_vision_config(&json!({ "vision_config": {} })));
    assert!(!has_vision_config(&json!({ "text_config": {} })));
}

#[test]
fn detect_text_or_vlm_prefers_vlm_when_vision_config_exists() {
    let vlm = detect_text_or_vlm(
        &json!({ "vision_config": { "hidden_size": 1024 } }),
        ModelType::Gemma3,
        ModelType::Gemma3VLM,
    );
    let text = detect_text_or_vlm(&json!({}), ModelType::Gemma3, ModelType::Gemma3VLM);

    assert_eq!(vlm, ModelType::Gemma3VLM);
    assert_eq!(text, ModelType::Gemma3);
}

#[test]
fn detect_hunyuan_model_type_uses_num_experts() {
    assert_eq!(
        detect_hunyuan_model_type(&json!({ "num_experts": 4 })),
        ModelType::HunyuanMoe
    );
    assert_eq!(
        detect_hunyuan_model_type(&json!({ "num_experts": 1 })),
        ModelType::HunyuanV1Dense
    );
    assert_eq!(
        detect_hunyuan_model_type(&json!({})),
        ModelType::HunyuanV1Dense
    );
}

fn temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mlxcel_detection_test_{name}_{nanos}"))
}

#[test]
fn minicpmv47_detects_dense_and_moe_as_ordered_frame_vlms() {
    for text_type in ["qwen3_5_text", "qwen3_5_moe_text"] {
        let model_dir = tempfile::tempdir().unwrap();
        fs::write(
            model_dir.path().join("config.json"),
            json!({
                "model_type": "minicpmv4_7",
                "architectures": ["MiniCPMV4_7ForConditionalGeneration"],
                "text_config": {"model_type": text_type}
            })
            .to_string(),
        )
        .unwrap();
        let family = super::detection::get_model_type(model_dir.path()).unwrap();
        assert_eq!(family, ModelType::MiniCPMV47VLM);
        assert!(!super::detection::model_type_has_native_video(family));
    }
}

#[test]
fn inkling_model_type_aliases_are_detected() {
    for model_type in ["inkling_mm_model", "inkling"] {
        let model_dir = temp_path(model_type);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            serde_json::to_vec(&json!({
                "architectures": ["InklingForConditionalGeneration"],
                "model_type": model_type,
                "text_config": {"model_type": "inkling_text"}
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            super::detection::get_model_type(&model_dir).unwrap(),
            ModelType::Inkling
        );
        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn isolated_inkling_mtp_download_is_not_a_standalone_model() {
    use std::io::Write;

    let model_dir = temp_path("inkling_mtp_only");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        json!({
            "model_type": "inkling_mm_model",
            "text_config": {"model_type": "inkling"},
            "mtp_config": {"num_nextn_predict_layers": 3}
        })
        .to_string(),
    )
    .unwrap();
    let name = "model.mtp.layers.0.embed_norm.weight";
    let mut header =
        format!("{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}");
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut file = fs::File::create(model_dir.join("mtp.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.write_all(&1.0_f32.to_le_bytes()).unwrap();
    let error = super::detection::get_model_type(&model_dir).unwrap_err();
    assert!(error.to_string().contains("isolated Inkling MTP drafter"));
    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn deepseek_v4_model_type_is_detected() {
    let model_dir = temp_path("deepseek_v4");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "deepseek_v4",
            "architectures": ["DeepseekV4ForCausalLM"],
            "vocab_size": 129280,
            "hidden_size": 4096,
            "num_hidden_layers": 43
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::DeepSeekV4);

    fs::remove_dir_all(model_dir).unwrap();
}

/// Hy4 (#2354) is detected from its `model_type`, and the registry that
/// `mlxcel arch` prints carries it as a MoE text family.
#[test]
fn hy_v4_model_type_is_detected_and_registered() {
    let model_dir = temp_path("hy_v4");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "hy_v4",
            "architectures": ["HYV4ForCausalLM"],
            "vocab_size": 120832,
            "hidden_size": 6144,
            "num_hidden_layers": 78
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::HyV4);
    assert_eq!(detected.registry_id(), "hy_v4");
    let registry = super::registry::build_architecture_registry("test");
    assert!(registry.families.iter().any(|family| family.id == "hy_v4"));

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn whisper_model_type_is_detected() {
    let model_dir = temp_path("whisper_asr");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "whisper",
            "num_mel_bins": 80,
            "d_model": 384,
            "encoder_attention_heads": 6,
            "encoder_layers": 4,
            "decoder_attention_heads": 6,
            "decoder_layers": 4,
            "vocab_size": 51865
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Whisper);

    fs::remove_dir_all(model_dir).unwrap();
}

/// PLaMo 2.1 VL (`plamo2vl`) routes to its VLM loader, while the text-only
/// `plamo2` checkpoint keeps the PLaMo 2 route (issue #1380).
#[test]
fn plamo2vl_model_type_is_detected_and_plamo2_is_unchanged() {
    let cases = [
        (
            "plamo2vl",
            r#"{
                "model_type": "plamo2vl",
                "architectures": ["Plamo2VLForCausalLM"],
                "text_config": {"hidden_size": 2048, "num_hidden_layers": 32, "vocab_size": 100032},
                "vision_config": {"model_type": "", "vision_encoder_hidden_size": 1152, "image_token_id": 100002}
            }"#,
            ModelType::Plamo2VLM,
        ),
        (
            "plamo2",
            r#"{"model_type": "plamo2", "hidden_size": 2048, "num_hidden_layers": 16, "vocab_size": 100000}"#,
            ModelType::Plamo2,
        ),
    ];
    for (name, config, expected) in cases {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), config).unwrap();
        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, expected, "{name}");
        fs::remove_dir_all(model_dir).unwrap();
    }
}

/// Nemotron-Parse keeps its geometry under `encoder` / `decoder` sub-configs
/// and ships an empty `vision_config`; detection keys off the top-level
/// `model_type` alone (issue #1369).
#[test]
fn nemotron_parse_model_type_is_detected() {
    let model_dir = temp_path("nemotron_parse_vlm");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "nemotron_parse",
            "architectures": ["NemotronParseForConditionalGeneration"],
            "is_encoder_decoder": true,
            "image_size": [2048, 1664],
            "decoder": {"model_type": "nemotron_parse_text", "d_model": 1024},
            "encoder": {"patch_size": 16, "max_resolution": 2048},
            "vision_config": {}
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::NemotronParseVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn nemotron_voicechat_model_type_is_detected() {
    // The VoiceChat checkpoint nests a `nemotron_h` text_config; detection
    // must route on the top-level `nemotron_voicechat` value (issue #1374).
    let model_dir = temp_path("nemotron_voicechat");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "nemotron_voicechat",
            "architectures": ["NemotronVoiceChatForConditionalGeneration"],
            "text_config": {
                "model_type": "nemotron_h",
                "hidden_size": 4480,
                "hybrid_override_pattern": "M-M*"
            },
            "audio_config": {"output_dim": 4480},
            "tts_config": {"hidden_size": 1152},
            "codec_config": {"sample_rate": 22050}
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::NemotronVoiceChat);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn nemotron_h_omni_routes_to_the_omni_vlm() {
    // Nemotron 3.5 Super VL declares `nemotron_h_omni` at the top level and
    // nests the Nemotron-H decoder under `llm_config`. Both Nano Omni and
    // Super VL load through the same Omni VLM path.
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.json"),
        json!({
            "model_type": "nemotron_h_omni",
            "architectures": ["NemotronH_Omni_Reasoning_V3"],
            "llm_config": {"model_type": "nemotron_h"},
            "vision_config": {"model_type": "radio_v2_5_h"}
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        super::detection::get_model_type(dir.path()).unwrap(),
        ModelType::NemotronHNanoOmniVLM
    );
}

#[test]
fn florence2_model_type_is_detected() {
    // Florence-2 declares `model_type: "florence2"` at the top level. The
    // real checkpoint's `vision_config.model_type` is an empty string, so
    // detection must key off the top-level value alone (a `vision_config`
    // is present but never consulted for this family).
    let model_dir = temp_path("florence2_vlm");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "florence2",
            "architectures": ["Florence2ForConditionalGeneration"],
            "is_encoder_decoder": true,
            "projection_dim": 768,
            "text_config": {
                "model_type": "florence2_language",
                "d_model": 768,
                "encoder_layers": 6,
                "decoder_layers": 6,
                "vocab_size": 51289
            },
            "vision_config": {
                "model_type": "",
                "dim_embed": [128, 256, 512, 1024]
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Florence2VLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn muse_glimmer_model_type_is_detected() {
    let model_dir = temp_path("muse_glimmer_vlm");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "image_token_id": 200092,
            "video_token_id": 200091,
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
                "vocab_size": 202048
            },
            "vision_config": {
                "model_type": "muse_glimmer_vision_model"
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::MuseGlimmerVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

/// The Glimmer 1.5 packed INT4 release (`quant_method: "fractional_q4"`)
/// carries its vision tower, so it detects as the VLM like 1.0 (#4130; it
/// loaded text-only under #4129).
#[test]
fn muse_glimmer_1_5_packed_release_detects_as_the_vlm() {
    let model_dir = temp_path("muse_glimmer_1_5");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": {"model_type": "muse_glimmer_text", "num_hidden_layers": 52},
            "vision_config": {"model_type": "muse_glimmer_vision"},
            "quantization_config": {
                "quant_method": "fractional_q4",
                "format": "packed",
                "bits": 4,
                "group_size": 256
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::MuseGlimmerVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

/// `microsoft/Mage-VL-Cowork` is a Mage-VL checkpoint that declares
/// `model_type: "llava_onevision2"` at the top level and in its vision
/// config (mlx-vlm#2636).
#[test]
fn llava_onevision2_detects_as_mage_vl() {
    let model_dir = temp_path("llava_onevision2");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "llava_onevision2",
            "image_token_id": 151655,
            "text_config": {
                "model_type": "qwen3",
                "hidden_size": 2560,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936
            },
            "vision_config": {
                "model_type": "llava_onevision2",
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "patch_size": 16,
                "temporal_patch_size": 1,
                "layer_norm_type": "layer_norm"
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::MageVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn gpt2_model_type_is_detected() {
    // GPT-2 configs use the original OpenAI field names (`n_embd` / `n_head` /
    // `n_layer`), so detection must key off `model_type` alone.
    let model_dir = temp_path("gpt2_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "n_embd": 768,
            "n_head": 12,
            "n_layer": 12,
            "n_positions": 1024,
            "n_ctx": 1024,
            "layer_norm_epsilon": 1e-05,
            "vocab_size": 50257,
            "activation_function": "gelu_new"
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Gpt2);

    fs::remove_dir_all(model_dir).unwrap();
}

const KIMI_K3_CONFIG_WITH_VISION: &str = r#"{
    "model_type": "kimi_k3",
    "architectures": ["KimiK3ForConditionalGeneration"],
    "media_placeholder_token_id": 163605,
    "text_config": {
        "model_type": "kimi_linear",
        "hidden_size": 7168,
        "num_hidden_layers": 93,
        "hidden_act": "situ"
    },
    "vision_config": {
        "patch_size": 14,
        "vt_hidden_size": 1024
    }
}"#;

#[test]
fn kimi_k3_with_vision_config_but_no_vision_weights_is_the_text_backbone() {
    // `config.json` carries `vision_config`, but the index lists no
    // `vision_tower.*` tensor: a text-only export. Detection must not route
    // it to the VLM loader, which would fail on the missing tower.
    let model_dir = temp_path("kimi_k3_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), KIMI_K3_CONFIG_WITH_VISION).unwrap();
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{"weight_map": {"language_model.model.embed_tokens.weight": "model-00001-of-00002.safetensors"}}"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::KimiK3);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn kimi_k3_with_vision_config_and_vision_tower_weights_is_the_vlm() {
    // The published layout (#1342): `vision_config` plus `vision_tower.*` and
    // `mm_projector.*` tensors in the index.
    let model_dir = temp_path("kimi_k3_vlm");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), KIMI_K3_CONFIG_WITH_VISION).unwrap();
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{"weight_map": {
            "language_model.model.embed_tokens.weight": "model-00094-of-000096.safetensors",
            "mm_projector.proj.0.weight": "model-00095-of-000096.safetensors",
            "vision_tower.patch_embed.proj.weight": "model-00096-of-000096.safetensors"
        }}"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::KimiK3VLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn kimi_k3_without_vision_config_is_the_text_backbone_even_with_tower_weights() {
    // A config stripped of `vision_config` cannot build the tower, so the
    // tensors alone do not make it a VLM.
    let model_dir = temp_path("kimi_k3_no_vision_config");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "kimi_k3",
            "text_config": {"model_type": "kimi_linear", "hidden_size": 7168, "num_hidden_layers": 93}
        }"#,
    )
    .unwrap();
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{"weight_map": {"vision_tower.patch_embed.proj.weight": "model-00096-of-000096.safetensors"}}"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::KimiK3);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn raon1_mini_model_type_is_detected() {
    // The vendor MLX export shares the model_type; detection still routes it
    // here so `Raon1MiniConfig` can refuse it by name (#3225, #3437).
    for (name, extra) in [
        ("raon1_mini", json!({})),
        (
            "raon1_mini_vendor",
            json!({ "raon_fused_mhc_decode": true }),
        ),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        let mut config = json!({
            "model_type": "raon1_mini",
            "architectures": ["Raon1MiniForCausalLM"],
        });
        for (k, v) in extra.as_object().unwrap() {
            config[k] = v.clone();
        }
        fs::write(
            model_dir.join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::Raon1Mini, "{name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn raon1_nano_model_type_is_detected() {
    // The bf16 release and its MLX export (`raon_weight_format: mlx`, an
    // affine `quantization` block) share the model_type (#3438).
    let release: serde_json::Value =
        serde_json::from_str(include_str!("raon1_nano_config_fixture.json")).unwrap();
    let mut mlx = release.clone();
    mlx["raon_weight_format"] = json!("mlx");
    mlx["model_file"] = json!("raon_mlx_model.py");
    mlx["quantization"] =
        json!({"bits": 4, "embedding_bits": 4, "group_size": 64, "mode": "affine", "gptq": true});
    for (name, config) in [("raon1_nano", release), ("raon1_nano_mlx", mlx)] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::Raon1Nano, "{name}");
        assert_eq!(detected.registry_id(), "raon1_nano", "{name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn nemochonk_model_types_are_detected_as_text() {
    // The image tower in the config must not route it to a Mistral VLM, and a
    // layout that does not load is refused by the loader, by name (#4663).
    for name in ["mistral_large5", "mistral5", "nemochonk"] {
        let model_dir = temp_path(&format!("detect_{name}"));
        fs::create_dir_all(&model_dir).unwrap();
        let config = json!({
            "model_type": name,
            "text_config": {"model_type": name},
            "vision_config": {"model_type": "pixtral"},
        });
        fs::write(model_dir.join("config.json"), config.to_string()).unwrap();
        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::Mistral5, "{name}");
        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn gpt_bigcode_model_type_is_detected() {
    // GPT-BigCode reuses GPT-2's config field names and its `architectures`
    // entry starts with the same `GPT` prefix, so detection must key off
    // `model_type` alone and must not fall through to the `gpt2` arm.
    let model_dir = temp_path("gpt_bigcode_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "gpt_bigcode",
            "architectures": ["GPTBigCodeForCausalLM"],
            "n_embd": 2048,
            "n_head": 16,
            "n_inner": 8192,
            "n_layer": 24,
            "n_positions": 2048,
            "layer_norm_epsilon": 1e-05,
            "vocab_size": 49280,
            "multi_query": true,
            "activation_function": "gelu_pytorch_tanh"
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::GptBigCode);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn gear_model_type_is_detected() {
    // Gear is its own `model_type`; `architectures` is `GearForCausalLM`.
    assert_eq!(
        detect_config(
            "gear",
            json!({
                "model_type": "gear",
                "architectures": ["GearForCausalLM"]
            })
        ),
        ModelType::Gear
    );
}

#[test]
fn gptj_model_type_is_detected() {
    assert_eq!(
        detect_config("gptj", json!({ "model_type": "gptj" })),
        ModelType::GptJ
    );
}

#[test]
fn glm_model_type_is_detected_apart_from_glm4() {
    // `GlmForCausalLM` (GLM-4-9B `-hf`, GLM-Edge) says `glm`; it is not the
    // `glm4` block with the two extra post-norms.
    assert_eq!(
        detect_config(
            "glm",
            json!({
                "model_type": "glm",
                "architectures": ["GlmForCausalLM"],
                "num_attention_heads": 32,
                "num_key_value_heads": 2
            }),
        ),
        ModelType::Glm
    );
    assert_eq!(
        detect_config(
            "glm4-not-glm",
            json!({ "model_type": "glm4", "architectures": ["Glm4ForCausalLM"] })
        ),
        ModelType::Glm4
    );
}

#[test]
fn granitemoe_model_type_is_detected_apart_from_granite_and_the_hybrid() {
    let detected = detect_config(
        "granitemoe",
        json!({
            "model_type": "granitemoe",
            "architectures": ["GraniteMoeForCausalLM"],
            "num_local_experts": 32,
            "num_experts_per_tok": 8
        }),
    );
    assert_eq!(detected, ModelType::GraniteMoe);
    assert_eq!(
        detect_config("granite", json!({ "model_type": "granite" })),
        ModelType::Granite
    );
    assert_eq!(
        detect_config(
            "granitemoehybrid",
            json!({ "model_type": "granitemoehybrid" })
        ),
        ModelType::GraniteMoeHybrid
    );

    // GraniteMoeShared adds a shared expert this port does not load, so it must
    // stay unsupported rather than load as `granitemoe` without that expert.
    let model_dir = temp_path("granitemoeshared");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        json!({
            "model_type": "granitemoeshared",
            "architectures": ["GraniteMoeSharedForCausalLM"],
            "num_local_experts": 32,
            "num_experts_per_tok": 8,
            "shared_intermediate_size": 1024
        })
        .to_string(),
    )
    .unwrap();
    let err = super::detection::get_model_type(&model_dir)
        .unwrap_err()
        .to_string();
    fs::remove_dir_all(model_dir).unwrap();
    assert!(err.contains("Unsupported model type"), "{err}");
    assert!(err.contains("granitemoeshared"), "{err}");
}

#[test]
fn gpt_neox_model_type_is_detected() {
    // GPT-NeoX shares the `GPT` prefix in `architectures` with GPT-2 and
    // GPT-BigCode but uses the modern `hidden_size` / `num_attention_heads`
    // config naming, so detection must key off `model_type` alone and must not
    // fall through to either GPT-2-lineage arm.
    let model_dir = temp_path("gpt_neox_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "gpt_neox",
            "architectures": ["GPTNeoXForCausalLM"],
            "hidden_size": 2048,
            "num_attention_heads": 8,
            "num_hidden_layers": 16,
            "intermediate_size": 8192,
            "max_position_embeddings": 2048,
            "layer_norm_eps": 1e-05,
            "vocab_size": 50304,
            "rotary_emb_base": 10000,
            "rotary_pct": 0.25,
            "use_parallel_residual": true,
            "tie_word_embeddings": false,
            "hidden_act": "gelu"
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::GptNeoX);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn helium_model_type_is_detected() {
    // Helium's config is field-for-field a Llama config apart from `model_type`
    // and the smaller `rms_norm_eps`, so detection must key off `model_type`
    // alone and must not fall through to the Llama arm. The two decode
    // differently: Helium rotates interleaved RoPE pairs, Llama split-half ones.
    let model_dir = temp_path("helium_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "helium",
            "architectures": ["HeliumForCausalLM"],
            "hidden_size": 2560,
            "num_attention_heads": 20,
            "num_key_value_heads": 20,
            "num_hidden_layers": 24,
            "intermediate_size": 7040,
            "head_dim": 128,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-08,
            "rope_theta": 100000.0,
            "attention_bias": false,
            "mlp_bias": false,
            "tie_word_embeddings": false,
            "vocab_size": 48000
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Helium);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn arcee_dense_model_type_is_detected() {
    // AFM-4.5B (`arcee`) is the dense Arcee family. It must not resolve to
    // AFMoE (`afmoe`) or fall through to the SwiGLU Llama arm (#1719).
    let model_dir = temp_path("arcee_dense_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "arcee",
            "architectures": ["ArceeForCausalLM"],
            "hidden_act": "relu2",
            "hidden_size": 2560,
            "num_attention_heads": 20,
            "num_key_value_heads": 4,
            "num_hidden_layers": 36,
            "intermediate_size": 18432,
            "head_dim": 128,
            "vocab_size": 128005
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Arcee);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn k2_horizon_model_type_is_detected() {
    // K2-Horizon loads on the shared Llama decoder, but through its own config
    // translation so `K2HorizonConfig::validate` can refuse the grouped-norm
    // and MoE variants; it must not fall through to the plain Llama arm.
    let model_dir = temp_path("k2_horizon_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "k2_horizon",
            "architectures": ["K2HorizonForCausalLM"],
            "hidden_size": 1536,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_hidden_layers": 28,
            "intermediate_size": 5120,
            "head_dim": 64,
            "layernorm_num_groups": 1,
            "rope_parameters": {"rope_type": "yarn", "factor": 16.0},
            "rope_theta": 1000000.0,
            "vocab_size": 64256
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::K2Horizon);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn xing4_0_model_type_is_detected() {
    // Xing4.0 reuses the DeepSeek-V3 decoder but wraps it in a hyper-connection
    // stream, so it must route to its own model, not the `deepseek_v3` arm.
    let model_dir = temp_path("xing4_0_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "xing4_0",
            "architectures": ["Xing4_0ForCausalLM"],
            "hidden_size": 3584,
            "num_hidden_layers": 40,
            "hc_mult": 4,
            "vocab_size": 131072
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Xing40);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn fastvlm_model_type_is_detected() {
    for model_type in ["fastvlm", "llava_qwen2"] {
        let model_dir = temp_path(&format!("fastvlm_{model_type}"));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                "model_type": "{model_type}",
                "hidden_size": 896,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "mm_projector_type": "mlp2x_gelu",
                "vision_config": {{ "image_size": 1024 }}
            }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::FastVLM, "for model_type {model_type}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn llava_qwen2_hyphen_stays_bunny() {
    // The hyphenated `llava-qwen2` is the Bunny family and must not route to
    // FastVLM (which owns the underscore `llava_qwen2`).
    let model_dir = temp_path("llava_qwen2_hyphen");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{ "model_type": "llava-qwen2", "hidden_size": 896 }"#,
    )
    .unwrap();
    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::LlavaBunnyVLM);
    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn qwen3_omni_moe_model_type_is_detected() {
    let model_dir = temp_path("qwen3_omni_moe");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "qwen3_omni_moe",
            "thinker_config": {
                "text_config": { "num_hidden_layers": 48, "hidden_size": 2048 },
                "vision_config": { "depth": 27 },
                "audio_config": { "d_model": 1280 }
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Qwen3OmniMoe);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn cohere_compass_model_type_is_detected() {
    let model_dir = temp_path("cohere_compass");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "cohere_compass",
            "image_token_id": 255031,
            "video_token_id": 255032,
            "vision_start_token_id": 255028,
            "text_config": {
                "model_type": "cohere_compass_text",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "vocab_size": 262144
            },
            "vision_config": {
                "model_type": "cohere_compass_vision",
                "depth": 27,
                "hidden_size": 1152
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::CohereCompassVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn hunyuan_vl_model_type_is_detected() {
    let model_dir = temp_path("hunyuan_vl");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "hunyuan_vl",
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vision_config": { "hidden_size": 1152, "num_hidden_layers": 27 }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::HunyuanVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn ernie4_5_moe_vl_model_type_is_detected() {
    let model_dir = temp_path("ernie4_5_moe_vl");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "ernie4_5_moe_vl",
            "hidden_size": 2560,
            "num_hidden_layers": 28,
            "num_attention_heads": 20,
            "moe_num_experts": [64, 64],
            "vision_config": { "depth": 32, "embed_dim": 1280 }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Ernie45MoeVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn deepseek_and_unlimited_ocr_detect_original_and_converted_configs() {
    use ModelType::{DeepSeekOcrVLM, UnlimitedOcrVLM};

    for (model_type, architecture, expected) in [
        ("deepseekocr", "DeepseekOCRForCausalLM", DeepSeekOcrVLM),
        ("deepseek_vl_v2", "DeepseekOCRForCausalLM", DeepSeekOcrVLM),
        ("unlimited-ocr", "UnlimitedOCRForCausalLM", UnlimitedOcrVLM),
        ("unlimited_ocr", "UnlimitedOCRForCausalLM", UnlimitedOcrVLM),
    ] {
        let config = json!({ "model_type": model_type, "architectures": [architecture] });
        assert_eq!(detect_config(model_type, config), expected, "{model_type}");
    }
}

#[test]
fn deepseek_vl2_requires_an_exact_wrapper_match_to_route_to_ocr() {
    for config in [
        json!({ "model_type": "deepseek_vl_v2" }),
        json!({ "model_type": "deepseek_vl_v2", "architectures": ["DeepseekOCRForCausalLMV2"] }),
        json!({
            "model_type": "deepseek_vl_v2",
            "architectures": ["DeepseekVLV2ForCausalLM", "DeepseekOCRForCausalLM"]
        }),
        json!({
            "model_type": "deepseek_vl_v2",
            "text_config": { "architectures": ["DeepseekOCRForCausalLM"] }
        }),
        json!({ "model_type": "deepseek_vl2", "architectures": ["DeepseekOCRForCausalLM"] }),
    ] {
        assert_eq!(
            detect_config("vl2", config.clone()),
            ModelType::DeepSeekVL2,
            "{config}"
        );
    }
}

#[test]
fn deepseek_vl2_model_type_is_detected() {
    let model_dir = temp_path("deepseek_vl2");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "deepseek_vl_v2",
            "architectures": ["DeepseekVLV2ForCausalLM"],
            "tile_tag": "2D",
            "global_view_pos": "head",
            "candidate_resolutions": [[384, 384]],
            "language_config": { "model_type": "deepseek_v2", "hidden_size": 2048 },
            "vision_config": { "model_type": "vision", "width": 1152, "layers": 27, "patch_size": 14 },
            "projector_config": { "model_type": "mlp_projector" }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::DeepSeekVL2);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn mllama_model_type_is_detected() {
    // Llama 3.2 Vision: a `mllama` checkpoint must resolve to the VLM route
    // instead of erroring with "Unsupported model type".
    let model_dir = temp_path("llama_3_2_vision");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "mllama",
            "image_token_index": 128256,
            "text_config": {
                "model_type": "mllama",
                "hidden_size": 4096,
                "num_hidden_layers": 40,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "cross_attention_layers": [3, 8, 13, 18, 23, 28, 33, 38]
            },
            "vision_config": {
                "image_size": 560,
                "patch_size": 14,
                "hidden_size": 1280,
                "num_hidden_layers": 32,
                "num_global_layers": 8
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::MllamaVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn cohere2_moe_model_type_is_detected() {
    // A `cohere2_moe` checkpoint must resolve to the Command MoE runtime instead
    // of erroring with "Unsupported model type", and must not collide with the
    // dense `cohere2` arm.
    let model_dir = temp_path("cohere2_moe");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "cohere2_moe",
            "hidden_size": 1024,
            "head_dim": 128,
            "num_hidden_layers": 36,
            "num_attention_heads": 64,
            "num_key_value_heads": 8,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "moe_num_shared_experts": 4,
            "vocab_size": 256000
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Cohere2Moe);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn mellum_model_type_is_detected() {
    let model_dir = temp_path("mellum_code");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "mellum",
            "architectures": ["MellumForCausalLM"],
            "hidden_size": 2304,
            "head_dim": 128,
            "num_hidden_layers": 28,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "num_experts": 64,
            "vocab_size": 98304
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Mellum);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn ricursive_model_type_is_detected() {
    assert_eq!(
        detect_config(
            "ricursive",
            json!({ "model_type": "ricursive", "architectures": ["RicursiveForCausalLM"] })
        ),
        ModelType::Ricursive
    );
}

#[test]
fn limite_model_type_is_detected() {
    let model_dir = temp_path("limite_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "limite",
            "architectures": ["LimiteForCausalLM"],
            "hidden_size": 1280,
            "num_hidden_layers": 48,
            "vocab_size": 151680
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Limite);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn laguna_model_type_is_detected() {
    let model_dir = temp_path("laguna_code");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "laguna",
            "architectures": ["LagunaForCausalLM"],
            "hidden_size": 2048,
            "head_dim": 128,
            "num_hidden_layers": 40,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "num_experts": 256,
            "vocab_size": 100352
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Laguna);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn gemma4_detection_stays_on_text_route_without_vision_weights() {
    let model_dir = temp_path("gemma4_text_route");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "gemma4",
            "vision_config": {},
            "text_config": { "model_type": "gemma4_text" }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Gemma4);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn gemma4_detection_uses_vlm_route_when_vision_weights_exist() {
    let model_dir = temp_path("gemma4_vlm_route");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "gemma4",
            "vision_config": {},
            "text_config": { "model_type": "gemma4_text" }
        }"#,
    )
    .unwrap();
    fs::write(
        model_dir.join("model.safetensors.index.json"),
        r#"{
            "weight_map": {
                "vision_tower.encoder.layers.0.input_layernorm.weight": "model-00001-of-00001.safetensors"
            }
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Gemma4VLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn gemma4_detection_uses_vlm_route_for_nvfp4_prefixed_vision_weights() {
    // ModelOpt NVFP4 exports nest the vision front-end under a leading
    // `model.` (`model.vision_tower.` / `model.embed_vision.`) instead of the
    // MLX-community unprefixed `vision_tower.` / `embed_vision.` keys. Both
    // prefixed forms must also route to Gemma4VLM so `normalize_nvfp4_keys`
    // gets a chance to strip the prefix later (issue #749).
    for weight_key in [
        "model.vision_tower.encoder.layers.0.input_layernorm.weight",
        "model.embed_vision.embedding_projection.weight",
    ] {
        let model_dir = temp_path(&format!(
            "gemma4_vlm_route_nvfp4_{}",
            weight_key.replace(['.', '/'], "_")
        ));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            r#"{
                "model_type": "gemma4",
                "vision_config": {},
                "text_config": { "model_type": "gemma4_text" }
            }"#,
        )
        .unwrap();
        fs::write(
            model_dir.join("model.safetensors.index.json"),
            format!(
                r#"{{
                    "weight_map": {{
                        "{weight_key}": "model-00001-of-00001.safetensors"
                    }}
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(
            detected,
            ModelType::Gemma4VLM,
            "for weight key {weight_key}"
        );

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn idefics3_smolvlm_instruct_model_type_is_detected() {
    // SmolVLM-Instruct ships as an Idefics3 checkpoint: top-level
    // `model_type: "idefics3"` (`Idefics3ForConditionalGeneration`) with a Llama
    // `text_config` and a SigLIP-style `vision_config` that is itself tagged
    // `idefics3`. It must resolve to the SmolVLM runtime instead of erroring with
    // "Unsupported model type: idefics3". Config shape mirrors the released
    // HuggingFaceTB/SmolVLM-Instruct config.json.
    let model_dir = temp_path("smolvlm_instruct_idefics3");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "architectures": ["Idefics3ForConditionalGeneration"],
            "model_type": "idefics3",
            "image_token_id": 49153,
            "image_seq_len": 81,
            "scale_factor": 3,
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "llama",
                "hidden_size": 2048,
                "intermediate_size": 8192,
                "num_hidden_layers": 24,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                "head_dim": 64,
                "rms_norm_eps": 1e-05,
                "rope_theta": 273768.0,
                "vocab_size": 49155,
                "tie_word_embeddings": false
            },
            "vision_config": {
                "model_type": "idefics3",
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 27,
                "num_attention_heads": 16,
                "patch_size": 14,
                "image_size": 384
            },
            "vocab_size": 49155
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::SmolVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn lfm2_vl_model_type_is_detected_both_spellings() {
    // LFM2-VL ships model_type "lfm2-vl" (hyphen); the underscore alias must also
    // resolve. Both map to the LFM2-VL runtime, not "Unsupported model type".
    for mt in ["lfm2-vl", "lfm2_vl"] {
        let model_dir = temp_path(&format!("lfm2_vl_{}", mt.replace('-', "_")));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "model_type": "{mt}",
                    "image_token_index": 396,
                    "downsample_factor": 2,
                    "text_config": {{ "model_type": "lfm2", "hidden_size": 1024, "num_hidden_layers": 16 }},
                    "vision_config": {{ "model_type": "siglip2_vision_model", "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12, "patch_size": 16, "num_patches": 256 }}
                }}"#
            ),
        )
        .unwrap();
        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::Lfm2VL, "spelling {mt}");
    }
}

/// Text-only Youtu-LLM ships under two vendor labels: `youtu` on
/// `tencent/Youtu-LLM-2B` and `youtu_llm` on one community conversion. Both
/// must reach the Youtu MLA decoder rather than the unsupported-model arm.
#[test]
fn youtu_llm_model_type_is_detected_for_both_vendor_labels() {
    for mt in ["youtu", "youtu_llm"] {
        let model_dir = temp_path(&format!("youtu_llm_{mt}"));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "model_type": "{mt}",
                    "architectures": ["YoutuForCausalLM"],
                    "vocab_size": 128256,
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "num_hidden_layers": 32,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 16,
                    "kv_lora_rank": 512,
                    "q_lora_rank": 1536,
                    "qk_rope_head_dim": 64,
                    "qk_nope_head_dim": 128,
                    "v_head_dim": 128,
                    "rope_theta": 1600000,
                    "rope_interleave": true,
                    "tie_word_embeddings": true
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::YoutuLLM, "label {mt}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

/// `mlx-community/Youtu-LLM-2B-4bit` relabels itself `deepseek_v2` so mlx-lm
/// can load it, while keeping `architectures: ["YoutuForCausalLM"]` and an
/// `auto_map` that points at the vendor's own modules. It stays on the
/// DeepSeek-V2 route anyway.
///
/// This is a guard against re-adding an architecture-string split to the
/// `deepseek_v2` arm. #1371 first added one, on the belief that the DeepSeek-V2
/// decoder mishandled that export. Greedy decode of the real checkpoint through
/// both decoders, against an mlx-lm `deepseek_v2` oracle on the same weights,
/// showed otherwise: on a chat-templated prompt the DeepSeek-V2 route matches
/// the oracle for all 32 tokens, and on a raw prompt it matches for 18. A split
/// would move working checkpoints onto a different decoder for no gain, so the
/// label decides the route and only the two vendor labels are new.
#[test]
fn deepseek_v2_label_keeps_the_deepseek_v2_route() {
    let cases: [(&str, Option<&str>); 3] = [
        ("deepseek_v2_youtu_relabel", Some("YoutuForCausalLM")),
        ("deepseek_v2_genuine", Some("DeepseekV2ForCausalLM")),
        ("deepseek_v2_no_architectures", None),
    ];

    for (name, architecture) in cases {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        let architectures = match architecture {
            Some(arch) => format!(r#""architectures": ["{arch}"],"#),
            None => String::new(),
        };
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "model_type": "deepseek_v2",
                    {architectures}
                    "vocab_size": 102400,
                    "hidden_size": 2048,
                    "num_hidden_layers": 27,
                    "num_attention_heads": 16,
                    "kv_lora_rank": 512,
                    "qk_rope_head_dim": 64,
                    "qk_nope_head_dim": 128,
                    "v_head_dim": 128
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::DeepSeekV2, "case {name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn llava_onevision_qwen2_config_selects_native_video_family() {
    let model_dir = temp_path("llava_onevision");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{"architectures":["LlavaOnevisionForConditionalGeneration"],"model_type":"llava_onevision","text_config":{"model_type":"qwen2","hidden_size":896},"vision_config":{"model_type":"siglip_vision_model","image_size":384,"patch_size":14}}"#,
    ).unwrap();
    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::LlavaOnevisionVLM);
    assert!(super::detection::model_type_has_native_video(detected));
    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn docling_families_use_their_checkpoint_architecture() {
    for (model_type, expected) in [
        ("granite_docling", ModelType::GraniteDoclingVLM),
        ("idefics3", ModelType::SmolVLM),
    ] {
        let directory = tempfile::tempdir().unwrap();
        fs::write(
            directory.path().join("config.json"),
            json!({
                "model_type": model_type,
                "image_token_id": 100337,
                "text_config": {"hidden_size": 1024},
                "vision_config": {"image_size": 512, "patch_size": 16}
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            super::detection::get_model_type(directory.path()).unwrap(),
            expected
        );
    }
}

#[test]
fn granite_vision_model_type_is_detected() {
    // MLX conversions ship `model_type: "granite_vision"`.
    let model_dir = temp_path("granite_vision");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "granite_vision",
            "image_token_index": 49155,
            "vision_feature_layer": [-24, -20, -12, -1],
            "text_config": {"model_type": "granite", "hidden_size": 2048},
            "vision_config": {"model_type": "siglip_vision_model", "num_hidden_layers": 27,
                "hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
                "patch_size": 14}
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::GraniteVisionVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn llava_next_with_granite_text_routes_to_granite_vision() {
    // The original IBM checkpoint ships `llava_next` + a `granite` text config.
    let model_dir = temp_path("llava_next_granite");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "llava_next",
            "image_token_index": 49155,
            "text_config": {"model_type": "granite", "hidden_size": 2048},
            "vision_config": {"model_type": "siglip_vision_model", "num_hidden_layers": 27,
                "hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
                "patch_size": 14}
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::GraniteVisionVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn llava_next_without_granite_stays_llava() {
    // A vanilla LLaVA-Next (llama/mistral/qwen2 text) must still route to LLaVA.
    let model_dir = temp_path("llava_next_vanilla");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "llava_next",
            "text_config": {"model_type": "llama", "hidden_size": 4096},
            "vision_config": {"model_type": "clip_vision_model"}
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::LlavaVLM);

    fs::remove_dir_all(model_dir).unwrap();
}

// =============================================================================
// DFlash speculative drafter rejection (#1168)
// =============================================================================

/// `config.json` of the published `qwen3.5-27b-dflash` drafter, trimmed to the
/// fields detection reads. The point of the fixture is that `model_type` says
/// `qwen3`: without the structural DFlash arm this routes to `ModelType::Qwen3`
/// and then to `Qwen3Model::load`, which dies on
/// `Weight not found: model.embed_tokens.weight`.
const DFLASH_DRAFTER_CONFIG: &str = r#"{
    "architectures": ["DFlashDraftModel"],
    "auto_map": {"AutoModel": "dflash.DFlashDraftModel"},
    "block_size": 16,
    "dflash_config": {"mask_token_id": 248070, "target_layer_ids": [1, 16, 31, 46, 61]},
    "hidden_size": 5120,
    "model_type": "qwen3",
    "num_hidden_layers": 5,
    "num_target_layers": 64,
    "vocab_size": 248320
}"#;

// `mlx-community/gemma-4-12B-it-assistant` declares
// `model_type: gemma4_unified_assistant`. Served as `-m` it used to fail with
// "Unsupported model type: gemma4_unified_assistant", which hides that the
// checkpoint is a drafter and that `--draft-model` is the flag that takes it.
#[test]
fn mtp_drafters_are_rejected_as_standalone_models_with_a_draft_model_hint() {
    for model_type in [
        "gemma4_unified_assistant",
        "gemma4_assistant",
        "qwen3_5_mtp",
        "Gemma4_Unified_Assistant",
    ] {
        let model_dir = temp_path(&format!("mtp_drafter_{model_type}"));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(r#"{{"model_type": "{model_type}", "text_config": {{"model_type": "gemma4_text"}}}}"#),
        )
        .unwrap();

        let error = super::detection::get_model_type(&model_dir)
            .expect_err("an MTP drafter is not a standalone model")
            .to_string();

        assert!(
            error.contains("MTP speculative drafter"),
            "{model_type}: the error must name the real problem, got: {error}",
        );
        assert!(
            error.contains("--draft-model"),
            "{model_type}: the error must point at --draft-model, got: {error}",
        );
        assert!(
            !error.contains("Unsupported model type"),
            "{model_type}: got the generic error: {error}",
        );
        let _ = fs::remove_dir_all(&model_dir);
    }
}

#[test]
fn dflash_drafter_is_rejected_as_a_standalone_model() {
    let model_dir = temp_path("dflash_drafter");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), DFLASH_DRAFTER_CONFIG).unwrap();

    let error = super::detection::get_model_type(&model_dir)
        .expect_err("a DFlash drafter is not a standalone model")
        .to_string();

    assert!(
        error.contains("DFlash-family speculative drafter"),
        "the error must name the real problem, got: {error}",
    );
    assert!(
        error.contains("--draft-model"),
        "the error must point at the flag that does take a drafter, got: {error}",
    );
    assert!(
        !error.contains("Weight not found"),
        "the weight-lookup symptom must not be what a user sees, got: {error}",
    );

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn dflash_drafter_is_rejected_on_either_marker_alone() {
    for (name, config) in [
        (
            "architectures_only",
            r#"{"architectures": ["DFlashDraftModel"], "model_type": "qwen3"}"#,
        ),
        (
            "dflash_config_only",
            r#"{"model_type": "qwen3", "dflash_config": {"mask_token_id": 248070}}"#,
        ),
        // The LFM2 DSpark drafters (issue #1339) declare their own
        // architecture name and are the same kind of object: a backbone with
        // no embed_tokens and no lm_head, bound to a target at load.
        (
            "dspark_architecture_only",
            r#"{"architectures": ["Lfm2DSparkDraftModel"], "model_type": "qwen3"}"#,
        ),
        // The OpenBMB DSpark drafters (issue #3261) declare `model_type:
        // qwen3` and no `dflash_config`; without their architecture marker
        // the directory would route to `Qwen3Model::load`.
        (
            "openbmb_dspark_architecture_only",
            r#"{"architectures": ["Qwen3DSparkModel"], "model_type": "qwen3"}"#,
        ),
        // The Red Hat Speculators DSpark drafters keep `model_type` under
        // `transformer_layer_config` and are marked at the root.
        (
            "speculators_dspark_marker",
            r#"{"architectures": ["DSparkDraftModel"], "speculators_model_type": "dspark",
                "transformer_layer_config": {"model_type": "qwen3"}}"#,
        ),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), config).unwrap();

        let error = super::detection::get_model_type(&model_dir)
            .expect_err("marker alone is sufficient")
            .to_string();
        assert!(
            error.contains("DFlash-family speculative drafter"),
            "{name}: {error}"
        );

        fs::remove_dir_all(model_dir).unwrap();
    }
}

/// `config.json` of the published `poolside/Laguna-XS-2.1-DFlash` drafter,
/// trimmed to the fields detection reads. Its `model_type` is the target's
/// own `laguna`, so without the structural DFlash arm it would route to
/// `ModelType::Laguna` and die on the missing `model.embed_tokens.weight`
/// (#1351).
const LAGUNA_DFLASH_DRAFTER_CONFIG: &str = r#"{
    "architectures": ["DFlashLagunaForCausalLM"],
    "model_type": "laguna",
    "hidden_size": 2048,
    "num_hidden_layers": 5,
    "sliding_window": 512,
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                    "sliding_attention", "sliding_attention"],
    "gating": "per-head",
    "draft_vocab_size": 100352,
    "vocab_size": 100352,
    "dflash_config": {"block_size": 16, "mask_token_id": 12, "num_target_layers": 40,
                      "target_layer_ids": [1, 13, 25, 33, 39], "causal": true},
    "num_experts": 0
}"#;

#[test]
fn laguna_dflash_drafter_is_rejected_as_a_standalone_model() {
    let model_dir = temp_path("laguna_dflash_drafter");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), LAGUNA_DFLASH_DRAFTER_CONFIG).unwrap();

    let error = super::detection::get_model_type(&model_dir)
        .expect_err("a Laguna DFlash drafter is not a standalone model")
        .to_string();
    assert!(
        error.contains("DFlash-family speculative drafter")
            && error.contains("Laguna DFlash")
            && error.contains("--draft-model"),
        "the error must name the drafter family and the flag that takes it, got: {error}",
    );

    // The architecture marker alone is enough: an export that drops the
    // nested block still must not reach the Laguna loader.
    let arch_only = temp_path("laguna_dflash_arch_only");
    fs::create_dir_all(&arch_only).unwrap();
    fs::write(
        arch_only.join("config.json"),
        r#"{"architectures": ["DFlashLagunaForCausalLM"], "model_type": "laguna"}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(&arch_only)
        .expect_err("architecture marker alone is sufficient")
        .to_string();
    assert!(
        error.contains("DFlash-family speculative drafter"),
        "{error}"
    );

    fs::remove_dir_all(model_dir).unwrap();
    fs::remove_dir_all(arch_only).unwrap();
}

#[test]
fn ordinary_qwen3_full_model_still_detects_as_qwen3() {
    // Non-regression control for the classic `--draft-model` path: a small
    // Qwen 3 full model used as a classic drafter carries neither DFlash
    // marker and must keep loading exactly as before. It resolves to
    // `DrafterKind::Dflash` by default, which is why the rejection above keys
    // on checkpoint structure and not on the resolved drafter kind.
    let model_dir = temp_path("ordinary_qwen3_drafter");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": 1024,
            "num_hidden_layers": 28
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Qwen3);

    fs::remove_dir_all(model_dir).unwrap();
}

// ---------------------------------------------------------------------------
// Embedding detection (#1353): encoder-only `model_type`, embedding
// `architectures[0]`, `modules.json` Pooling entry, `1_Pooling/config.json`,
// and the negative cases that must keep routing to the generators.
// ---------------------------------------------------------------------------

/// Write `config.json` plus any extra files (relative path, contents) into a
/// fresh temp checkpoint directory and run detection on it.
fn detect_layout(
    name: &str,
    config: &serde_json::Value,
    extra_files: &[(&str, &str)],
) -> anyhow::Result<ModelType> {
    let model_dir = temp_path(name);
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), config.to_string()).unwrap();
    for (relative, contents) in extra_files {
        let path = model_dir.join(relative);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, contents).unwrap();
    }
    let result = super::detection::get_model_type(&model_dir);
    fs::remove_dir_all(model_dir).unwrap();
    result
}

const POOLING_MODULES: &str = r#"[
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
    {"idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}
]"#;

const LOGIT_SCORE_MODULES: &str = r#"[
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_LogitScore", "type": "custom.LogitScore"}
]"#;

#[test]
fn mistral_contrastive_detects_from_model_type_alone() {
    let family = detect_layout(
        "mistral_contrastive",
        &json!({"model_type": "mistral_contrastive"}),
        &[],
    )
    .unwrap();
    assert_eq!(family, ModelType::MistralContrastive);
}

/// `ibm-granite/granite-embedding-748m-vision-r2` ships a multi-vector
/// Sentence Transformers pipeline (`modules.json` with a CLS `Pooling` and a
/// `2_Dense` token projection); either signal, or the `model_type` alone,
/// routes it to the Granite Embedding Vision family.
#[test]
fn granite_embedding_vision_detects_with_and_without_its_pipeline_files() {
    let config = json!({
        "model_type": "modernvbertr2_granite_naflex_qformer",
        "architectures": ["ModernVBertGraniteNaflexQformerModel"],
    });
    let modules = r#"[
        {"idx": 0, "name": "0", "path": "", "type": "query_preprocessing.GraniteVisionTransformer"},
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.base.modules.dense.Dense"}
    ]"#;
    let pooling = r#"{"embedding_dimension": 768, "pooling_mode": "cls"}"#;
    for files in [
        &[][..],
        &[
            ("modules.json", modules),
            ("1_Pooling/config.json", pooling),
        ][..],
    ] {
        let family = detect_layout("granite_embedding_vision", &config, files).unwrap();
        assert_eq!(family, ModelType::GraniteEmbeddingVision);
    }
}

#[test]
fn encoder_only_model_types_detect_as_embedding_without_pooling_files() {
    let cases = [
        ("bert", "BertForMaskedLM", ModelType::Bert),
        (
            "xlm-roberta",
            "XLMRobertaForMaskedLM",
            ModelType::XlmRoberta,
        ),
        ("modernbert", "ModernBertForMaskedLM", ModelType::ModernBert),
        ("siglip", "SiglipModel", ModelType::SiglipText),
    ];
    for (model_type, arch, expected) in cases {
        let detected = detect_layout(
            &format!("encoder_{model_type}"),
            &json!({"model_type": model_type, "architectures": [arch], "hidden_size": 8}),
            &[],
        )
        .unwrap();
        assert_eq!(detected, expected, "{model_type}");
    }
}

#[test]
fn embedding_architectures_route_generator_model_types_to_embedding_variants() {
    let cases = [
        ("llama", "LlamaBidirectionalModel", ModelType::LlamaBidirec),
        (
            "llama_nemotron_vl",
            "LlamaNemotronVLModel",
            ModelType::LlamaNemotronVLEmbedding,
        ),
        ("lfm2", "Lfm2BidirectionalModel", ModelType::Lfm2Embedding),
        // LFM2.5-Encoder ships no `1_Pooling`, so only the architecture marks it.
        (
            "lfm2",
            "Lfm2BidirectionalForMaskedLM",
            ModelType::Lfm2Embedding,
        ),
        ("idefics3", "ColIdefics3", ModelType::ColIdefics3),
        ("qwen2_5_vl", "ColQwen2_5", ModelType::ColQwen25),
        ("qwen2_5_vl", "ColQwen2ForRetrieval", ModelType::ColQwen25),
        ("siglip", "SiglipTextModel", ModelType::SiglipText),
        ("bert", "BertModel", ModelType::Bert),
        ("xlm-roberta", "XLMRobertaModel", ModelType::XlmRoberta),
        ("modernbert", "ModernBertModel", ModelType::ModernBert),
    ];
    for (model_type, arch, expected) in cases {
        let detected = detect_layout(
            &format!("arch_{arch}"),
            &json!({"model_type": model_type, "architectures": [arch], "hidden_size": 8}),
            &[],
        )
        .unwrap();
        assert_eq!(detected, expected, "{arch}");
    }
}

#[test]
fn gemma3_text_model_is_embedding_only_with_bidirectional_attention() {
    let bidirectional = detect_layout(
        "embeddinggemma",
        &json!({
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextModel"],
            "use_bidirectional_attention": true,
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(bidirectional, ModelType::Gemma3Embedding);

    let causal = detect_layout(
        "gemma3_text_causal",
        &json!({
            "model_type": "gemma3_text",
            "architectures": ["Gemma3TextModel"],
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(causal, ModelType::Gemma3);
}

#[test]
fn ministral3_model_is_embedding_only_when_not_causal() {
    let bidirectional = detect_layout(
        "ministral3_embed",
        &json!({
            "model_type": "ministral3",
            "architectures": ["Ministral3Model"],
            "is_causal": false,
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(bidirectional, ModelType::Ministral3Embedding);

    let causal = detect_layout(
        "ministral3_causal",
        &json!({
            "model_type": "ministral3",
            "architectures": ["Ministral3ForCausalLM"],
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(causal, ModelType::Ministral3);
}

/// Nemotron 3.5 Decision declares `ministral3` too: both exports (the BF16
/// one with `auto_map`, the NVFP4 one with the architecture alone) are
/// refused with the decision entry points, while Nemotron-3-Embed and the
/// plain generator keep their routes (#4162).
#[test]
fn nemotron_decision_is_refused_with_the_decision_entry_points() {
    let bf16 = json!({
        "model_type": "ministral3",
        "architectures": ["NemotronForDecision"],
        "auto_map": {"AutoModel": "modeling_nemotron_decision.NemotronForDecision"},
        "is_causal": false,
        "hidden_size": 8
    });
    let nvfp4 = json!({
        "model_type": "ministral3",
        "architectures": ["NemotronForDecision"],
        "is_causal": false,
        "hidden_size": 8
    });
    for (name, config) in [
        ("nemotron_decision_bf16", bf16),
        ("nemotron_decision_nvfp4", nvfp4),
    ] {
        let error = detect_layout(name, &config, &[]).unwrap_err().to_string();
        assert!(
            error.contains(
                "nemotron_decision is a decision model; use `mlxcel decide` or `mlxcel-server --decision-model`"
            ),
            "{name}: {error}"
        );
    }

    let embed = detect_layout(
        "nemotron_embed_still_embeds",
        &json!({
            "model_type": "ministral3",
            "architectures": ["Ministral3Model"],
            "is_causal": false,
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(embed, ModelType::Ministral3Embedding);
    let generator = detect_layout(
        "ministral3_still_generates",
        &json!({
            "model_type": "ministral3",
            "architectures": ["Ministral3ForCausalLM"],
            "hidden_size": 8
        }),
        &[],
    )
    .unwrap();
    assert_eq!(generator, ModelType::Ministral3);
}

#[test]
fn modules_json_pooling_entry_routes_qwen3_to_qwen3_embedding() {
    let detected = detect_layout(
        "qwen3_modules_pooling",
        &json!({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 8}),
        &[("modules.json", POOLING_MODULES)],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3Embedding);
}

#[test]
fn one_pooling_config_routes_qwen3_and_qwen3_vl_to_embedding_variants() {
    let detected = detect_layout(
        "qwen3_one_pooling",
        &json!({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 8}),
        &[(
            "1_Pooling/config.json",
            r#"{"pooling_mode_lasttoken": true}"#,
        )],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3Embedding);

    let detected = detect_layout(
        "qwen3_vl_one_pooling",
        &json!({"model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"]}),
        &[(
            "1_Pooling/config.json",
            r#"{"pooling_mode_lasttoken": true}"#,
        )],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3VLEmbedding);
}

#[test]
fn qwen3_for_causal_lm_without_pooling_layout_stays_qwen3() {
    let detected = detect_layout(
        "qwen3_plain",
        &json!({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "hidden_size": 8}),
        &[],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3);
}

#[test]
fn sequence_classification_checkpoints_are_never_embedding() {
    // A reranker keeps its generator routing even with a pooling layout.
    let detected = detect_layout(
        "qwen3_reranker",
        &json!({
            "model_type": "qwen3",
            "architectures": ["Qwen3ForSequenceClassification"],
            "hidden_size": 8
        }),
        &[("modules.json", POOLING_MODULES)],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3);
}

#[test]
fn cross_encoder_checkpoints_detect_as_the_reranker_family() {
    // #1356: a one-label `ForSequenceClassification` export on one of the
    // three encoder families is a reranker, so `-m <checkpoint>` can serve
    // `/v1/rerank` without `--reranker-model`. A pooling layout does not turn
    // it back into an embedder.
    for (model_type, architecture) in [
        ("bert", "BertForSequenceClassification"),
        ("xlm-roberta", "XLMRobertaForSequenceClassification"),
        ("xlm_roberta", "XLMRobertaForSequenceClassification"),
        ("modernbert", "ModernBertForSequenceClassification"),
    ] {
        let detected = detect_layout(
            &format!("cross_encoder_{model_type}"),
            &json!({
                "model_type": model_type,
                "architectures": [architecture],
                "hidden_size": 8,
            }),
            &[("modules.json", POOLING_MODULES)],
        )
        .unwrap_or_else(|err| panic!("{model_type}: {err}"));
        assert_eq!(detected, ModelType::SequenceClassifier, "{model_type}");
    }
}

#[test]
fn a_classifier_on_an_unported_family_keeps_its_generator_routing() {
    // Only the three encoder families have a cross-encoder head port. A
    // classifier on anything else must not be claimed by the reranker family;
    // it stays on the existing dispatch, which is what reports it.
    let err = detect_layout(
        "deberta_classifier",
        &json!({
            "model_type": "deberta-v2",
            "architectures": ["DebertaV2ForSequenceClassification"],
            "hidden_size": 8,
        }),
        &[],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("Unsupported model type"), "{err}");
    assert!(err.contains("deberta-v2"), "{err}");
}

#[test]
fn modules_json_with_only_logit_score_does_not_trigger_embedding() {
    let detected = detect_layout(
        "qwen3_vl_reranker",
        &json!({"model_type": "qwen3_vl", "architectures": ["Qwen3VLForConditionalGeneration"]}),
        &[("modules.json", LOGIT_SCORE_MODULES)],
    )
    .unwrap();
    assert_eq!(detected, ModelType::Qwen3VL);
}

#[test]
fn embedding_layout_with_unknown_family_is_reported_not_misrouted() {
    let err = detect_layout(
        "mpnet_pooling",
        &json!({"model_type": "mpnet", "architectures": ["MPNetModel"], "hidden_size": 8}),
        &[(
            "1_Pooling/config.json",
            r#"{"pooling_mode_mean_tokens": true}"#,
        )],
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("embedding checkpoint"), "{err}");
    assert!(err.contains("mpnet"), "{err}");
}

/// The published IQuest-Coder config, verbatim apart from the keys detection
/// never reads. All three sizes (7B / 14B / 40B) differ only in
/// `num_hidden_layers`.
fn iquest_coder_config() -> serde_json::Value {
    json!({
        "architectures": ["IQuestCoderForCausalLM"],
        "model_type": "iquestcoder",
        "attention_bias": false,
        "bos_token_id": 1,
        "clip_qkv": serde_json::Value::Null,
        "eos_token_id": [2, 75864, 75869],
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "intermediate_size": 27648,
        "max_position_embeddings": 131072,
        "max_window_layers": 0,
        "mlp_bias": false,
        "num_attention_heads": 40,
        "num_hidden_layers": 14,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_scaling": serde_json::Value::Null,
        "rope_theta": 500000.0,
        "sliding_window": serde_json::Value::Null,
        "tie_word_embeddings": false,
        "use_sliding_window": false,
        "vocab_size": 76800
    })
}

fn detect_iquest_coder(name: &str, config: serde_json::Value) -> anyhow::Result<ModelType> {
    let model_dir = temp_path(name);
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), config.to_string()).unwrap();
    let detected = super::detection::get_model_type(&model_dir);
    fs::remove_dir_all(model_dir).unwrap();
    detected
}

#[test]
fn iquestcoder_model_type_is_detected() {
    assert_eq!(
        detect_iquest_coder("iquestcoder", iquest_coder_config()).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn iquestcoder_with_a_qkv_clamp_is_refused_at_load() {
    let mut config = iquest_coder_config();
    config["clip_qkv"] = json!(8.0);
    let error = detect_iquest_coder("iquestcoder_clip", config).unwrap_err();
    assert!(
        error.to_string().contains("clip_qkv"),
        "unexpected error: {error}"
    );
}

#[test]
fn iquestcoder_with_the_sliding_window_enabled_is_refused_at_load() {
    let mut config = iquest_coder_config();
    config["use_sliding_window"] = json!(true);
    config["sliding_window"] = json!(4096);
    let error = detect_iquest_coder("iquestcoder_window", config).unwrap_err();
    assert!(
        error.to_string().contains("sliding-window"),
        "unexpected error: {error}"
    );
}

#[test]
fn iquestcoder_with_a_window_size_but_the_switch_off_still_routes() {
    // `sliding_window` alone is inert: the vendor decoder reads it only when
    // `use_sliding_window` is set, so a config that carries the size without
    // the switch is still a plain causal model.
    let mut config = iquest_coder_config();
    config["sliding_window"] = json!(4096);
    assert_eq!(
        detect_iquest_coder("iquestcoder_window_off", config).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn iquestcoder_with_no_layer_reaching_the_window_still_routes() {
    // The window starts at `max_window_layers`; when that is past the last
    // layer no layer ever windows, which is the vendor's own condition.
    let mut config = iquest_coder_config();
    config["use_sliding_window"] = json!(true);
    config["sliding_window"] = json!(4096);
    config["max_window_layers"] = json!(14);
    assert_eq!(
        detect_iquest_coder("iquestcoder_window_unreached", config).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn the_llama_and_mistral_labels_keep_the_plain_llama_route() {
    // The IQuest arm is additive: neither existing label may drift onto the
    // new variant on the strength of the config geometry alone.
    for model_type in ["llama", "mistral"] {
        let mut config = iquest_coder_config();
        config["model_type"] = json!(model_type);
        config["architectures"] = json!(["LlamaForCausalLM"]);
        assert_eq!(
            detect_iquest_coder(&format!("plain_{model_type}"), config).unwrap(),
            ModelType::Llama
        );
    }
}

#[test]
fn an_iquestcoder_checkpoint_relabelled_llama_still_routes_to_iquest_coder() {
    // Relabelling `model_type` to `llama` is how this family is made loadable
    // by a stack that will not run its `auto_map` code. The decoder is the same
    // either way, so the point of following `architectures` here is that the
    // config guards keep applying.
    let mut config = iquest_coder_config();
    config["model_type"] = json!("llama");
    assert_eq!(
        detect_iquest_coder("relabelled_llama", config).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn relabelling_to_llama_does_not_escape_the_config_guards() {
    let mut config = iquest_coder_config();
    config["model_type"] = json!("llama");
    config["clip_qkv"] = json!(8.0);
    let error = detect_iquest_coder("relabelled_llama_clip", config).unwrap_err();
    assert!(
        error.to_string().contains("clip_qkv"),
        "unexpected error: {error}"
    );
}

#[test]
fn a_sliding_window_written_as_a_float_or_a_string_is_still_refused() {
    // The vendor tests `sliding_window is not None`, so any spelling is live.
    // Reading it through `as_u64` would answer `None` for these and let the
    // checkpoint through into a full-attention decode.
    for window in [json!(4096.0), json!("4096"), json!(true)] {
        let mut config = iquest_coder_config();
        config["use_sliding_window"] = json!(true);
        config["sliding_window"] = window.clone();
        let error = detect_iquest_coder("iquestcoder_window_typed", config).unwrap_err();
        assert!(
            error.to_string().contains("sliding-window"),
            "window {window} was accepted: {error}"
        );
    }
}

#[test]
fn a_truthy_non_boolean_use_sliding_window_is_still_refused() {
    let mut config = iquest_coder_config();
    config["use_sliding_window"] = json!(1);
    config["sliding_window"] = json!(4096);
    let error = detect_iquest_coder("iquestcoder_window_truthy", config).unwrap_err();
    assert!(
        error.to_string().contains("sliding-window"),
        "unexpected error: {error}"
    );
}

#[test]
fn an_unreadable_layer_count_does_not_open_the_sliding_window_guard() {
    // `num_hidden_layers` is what decides whether any layer reaches the
    // window, so an absent one has to mean "assume one does".
    let mut config = iquest_coder_config();
    config["use_sliding_window"] = json!(true);
    config["sliding_window"] = json!(4096);
    config["max_window_layers"] = json!(14);
    config.as_object_mut().unwrap().remove("num_hidden_layers");
    let error = detect_iquest_coder("iquestcoder_window_no_layers", config).unwrap_err();
    assert!(
        error.to_string().contains("sliding-window"),
        "unexpected error: {error}"
    );
}

#[test]
fn llmjpvl_model_type_is_detected_for_both_released_backbones() {
    // One `model_type` covers two checkpoints whose decoders differ, and the
    // decoder config sits under `llm_config` rather than `text_config`, so a
    // detector keyed on `text_config` would not see a backbone at all. Both
    // must route to the LLM-jp-VL runtime instead of erroring with
    // "Unsupported model type: llmjpvl". Config shapes mirror the released
    // llm-jp/llm-jp-4-vl-9B-beta and llm-jp/Jagle-VL-2.2B-Jagle-FineVision.
    for (name, backbone, hidden, layers, image_pad) in [
        ("llmjp_4vl_9b", "llama", 4096, 32, 14),
        ("jagle_vl_2p2b", "qwen3", 2048, 28, 151655),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "architectures": ["LLMjpVLModel"],
                    "model_type": "llmjpvl",
                    "downsample_ratio": 0.5,
                    "force_image_size": 512,
                    "img_context_token_id": {image_pad},
                    "max_dynamic_patch": 12,
                    "min_dynamic_patch": 1,
                    "ps_version": "v2",
                    "select_layer": -1,
                    "template": "llmjp4_harmony",
                    "use_thumbnail": true,
                    "llm_config": {{
                        "model_type": "{backbone}",
                        "hidden_size": {hidden},
                        "num_hidden_layers": {layers}
                    }},
                    "vision_config": {{
                        "model_type": "siglip_vision_model",
                        "hidden_size": 1152,
                        "intermediate_size": 4304,
                        "num_hidden_layers": 27,
                        "num_attention_heads": 16,
                        "patch_size": 16,
                        "image_size": 512,
                        "layer_norm_eps": 1e-06,
                        "hidden_act": "gelu_pytorch_tanh"
                    }}
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::LlmJpVLM, "{name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn mage_vl_model_type_is_detected_with_and_without_vision() {
    // Mage-VL (#1365) keeps `MageVLM` even for a vision-stripped config: its
    // decoder is nested under `text_config` with `language_model.*` keys,
    // which the flat `qwen3` text route cannot read, so the loader (not the
    // detector) drops the tower, as the Qwen2-VL family does (#1367).
    for (name, vision) in [
        (
            "mage_vl_full",
            json!({"model_type": "mage_vl_vision", "hidden_size": 1024}),
        ),
        ("mage_vl_stripped", json!({})),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        let config = json!({
            "architectures": ["MageVLForConditionalGeneration"],
            "model_type": "mage_vl",
            "image_token_id": 151655,
            "text_config": {"model_type": "qwen3", "hidden_size": 2560, "num_hidden_layers": 36},
            "vision_config": vision,
        });
        fs::write(model_dir.join("config.json"), config.to_string()).unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::MageVLM, "{name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

#[test]
fn got_model_type_is_detected_for_both_released_layouts() {
    // GOT-OCR 2.0 writes its `model_type` in upper case (`"GOT"`), so this
    // depends on the lowercase normalization the detector applies before
    // matching; a raw comparison would miss it and the loader would report
    // "Unsupported model type: GOT".
    //
    // The two shapes below are the released `config.json` files. The 4-bit MLX
    // conversion adds a `quantization` block and an *empty* `vision_config`,
    // which must not route the checkpoint anywhere else, and the original
    // carries no `vision_config` at all even though it is a VLM: GOT's tower
    // geometry is fixed in `got_vision_b.py` rather than configured.
    for (name, extra) in [
        ("got_ocr2_original", ""),
        (
            "got_ocr2_4bit",
            r#""vision_config": {}, "quantization": {"group_size": 64, "bits": 4},"#,
        ),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "architectures": ["GOTQwenForCausalLM"],
                    "model_type": "GOT",
                    {extra}
                    "hidden_size": 1024,
                    "num_hidden_layers": 24,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 16,
                    "intermediate_size": 2816,
                    "rms_norm_eps": 1e-06,
                    "rope_theta": 1000000.0,
                    "max_position_embeddings": 32768,
                    "vocab_size": 151860,
                    "tie_word_embeddings": true,
                    "use_sliding_window": false,
                    "bos_token_id": 151643,
                    "eos_token_id": 151643,
                    "image_token_len": 256,
                    "im_start_token": 151857,
                    "im_end_token": 151858,
                    "im_patch_token": 151859,
                    "use_im_start_end": true
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::GotOcrVLM, "{name}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

// IQuest-Coder Loop (`iquestloopcoder`).

/// The published IQuest-Coder Loop config, verbatim apart from the keys
/// detection never reads. `num_hidden_layers` is the real 80.
fn iquest_loop_coder_config() -> serde_json::Value {
    json!({
        "architectures": ["IQuestLoopCoderForCausalLM"],
        "model_type": "iquestloopcoder",
        "attention_bias": false,
        "attention_dropout": 0.0,
        "eos_token_id": [2, 75864, 75869],
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "intermediate_size": 27648,
        "loop_num": 2,
        "loop_window_size": 64,
        "max_position_embeddings": 131072,
        "mlp_bias": false,
        "num_attention_heads": 40,
        "num_hidden_layers": 80,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000.0,
        "tie_word_embeddings": false,
        "vocab_size": 76800
    })
}

fn detect_iquest_loop_coder(name: &str, config: serde_json::Value) -> anyhow::Result<ModelType> {
    let model_dir = temp_path(name);
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), config.to_string()).unwrap();
    let detected = super::detection::get_model_type(&model_dir);
    fs::remove_dir_all(model_dir).unwrap();
    detected
}

#[test]
fn iquestloopcoder_model_type_is_detected() {
    assert_eq!(
        detect_iquest_loop_coder("iquestloopcoder", iquest_loop_coder_config()).unwrap(),
        ModelType::IQuestLoopCoder
    );
}

#[test]
fn iquestloopcoder_is_not_confused_with_iquestcoder() {
    // The two architecture strings differ only by an infix, and the two routes
    // are entirely different decoders, so an equality test rather than a
    // substring test is what keeps them apart.
    assert_eq!(
        detect_iquest_loop_coder("iquestloopcoder_distinct", iquest_loop_coder_config()).unwrap(),
        ModelType::IQuestLoopCoder
    );
    assert_eq!(
        detect_iquest_coder("iquestcoder_distinct", iquest_coder_config()).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn iquestloopcoder_relabelled_llama_still_routes_to_the_loop_decoder() {
    // Relabelling to `llama` is how this family is made loadable by stacks that
    // will not run its `auto_map` code. Falling through to the plain Llama arm
    // would run the stack once instead of twice and never read a single
    // `gate_projections` tensor, which still produces fluent output.
    let mut config = iquest_loop_coder_config();
    config["model_type"] = json!("llama");
    assert_eq!(
        detect_iquest_loop_coder("iquestloopcoder_relabelled", config).unwrap(),
        ModelType::IQuestLoopCoder
    );
}

#[test]
fn iquestloopcoder_with_an_unsupported_loop_num_is_refused_at_load() {
    for loop_num in [1, 3, 4] {
        let mut config = iquest_loop_coder_config();
        config["loop_num"] = json!(loop_num);
        let error = detect_iquest_loop_coder("iquestloopcoder_loop_num", config).unwrap_err();
        assert!(
            error.to_string().contains("loop_num"),
            "unexpected error for loop_num {loop_num}: {error}"
        );
    }
}

#[test]
fn iquestloopcoder_with_an_unreadable_loop_num_is_refused_at_load() {
    // Fail closed: a `loop_num` this guard cannot read must not be treated as
    // the default 2. Presence, not JSON type, is what decides.
    for spelling in [json!("3"), json!(3.5), json!(true)] {
        let mut config = iquest_loop_coder_config();
        config["loop_num"] = spelling.clone();
        let error = detect_iquest_loop_coder("iquestloopcoder_loop_num_type", config).unwrap_err();
        assert!(
            error.to_string().contains("loop_num"),
            "unexpected error for loop_num {spelling}: {error}"
        );
    }
}

#[test]
fn iquestloopcoder_without_loop_num_takes_the_vendor_default() {
    // The vendor config class defaults `loop_num` to 2, so an omitted key must
    // load rather than being refused.
    let mut config = iquest_loop_coder_config();
    config.as_object_mut().unwrap().remove("loop_num");
    assert_eq!(
        detect_iquest_loop_coder("iquestloopcoder_no_loop_num", config).unwrap(),
        ModelType::IQuestLoopCoder
    );
}

#[test]
fn iquestloopcoder_architecture_beats_an_iquestcoder_model_type() {
    // The likelier relabel than `llama`: someone marks the Loop checkpoint as
    // its non-loop sibling. That arm routes to the shared Llama decoder, which
    // would run the 80-layer stack once instead of twice and never read a
    // `gate_projections` tensor, so the architecture string has to win.
    let mut config = iquest_loop_coder_config();
    config["model_type"] = json!("iquestcoder");
    assert_eq!(
        detect_iquest_loop_coder("iquestloopcoder_as_iquestcoder", config).unwrap(),
        ModelType::IQuestLoopCoder
    );
}

#[test]
fn iquestloopcoder_architecture_beats_any_model_type_spelling() {
    for spelling in ["mistral", "qwen2", "iquest_loop_coder", "something-else"] {
        let mut config = iquest_loop_coder_config();
        config["model_type"] = json!(spelling);
        assert_eq!(
            detect_iquest_loop_coder("iquestloopcoder_spelling", config).unwrap(),
            ModelType::IQuestLoopCoder,
            "model_type {spelling:?} must not outrank the Loop architecture string"
        );
    }
}

#[test]
fn iquestcoder_architecture_is_untouched_by_the_loop_guard() {
    // The sibling must keep routing to its own decoder; the two architecture
    // strings differ only by an infix and are compared for exact equality.
    let mut config = iquest_coder_config();
    config["model_type"] = json!("llama");
    assert_eq!(
        detect_iquest_coder("iquestcoder_as_llama", config).unwrap(),
        ModelType::IQuestCoder
    );
}

#[test]
fn nanochat_model_type_is_detected() {
    // nanochat declares `NanoChatForCausalLM` and a Llama-like config
    // (`num_key_value_heads`, `rope_theta`), so detection must key off
    // `model_type` alone. Both MLX conversions and the transformers export use it.
    let model_dir = temp_path("nanochat_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "nanochat",
            "architectures": ["NanoChatForCausalLM"],
            "hidden_size": 1280,
            "num_attention_heads": 10,
            "num_hidden_layers": 20,
            "intermediate_size": 5120,
            "vocab_size": 65536,
            "logits_soft_cap": 15.0
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::NanoChat);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn talkie_model_type_is_detected() {
    // Talkie declares `TalkieForCausalLM` with a Llama-like config, so
    // detection must key off `model_type` alone.
    let model_dir = temp_path("talkie_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "talkie",
            "architectures": ["TalkieForCausalLM"],
            "hidden_size": 5120,
            "head_dim": 128,
            "num_attention_heads": 40,
            "num_hidden_layers": 40,
            "intermediate_size": 13696,
            "vocab_size": 65540,
            "rope_theta": 1000000.0,
            "eos_token_id": [65535, 65536]
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Talkie);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn lille_130m_model_type_is_detected() {
    // The published `model_type` has a hyphen; the underscore spelling is
    // accepted too, and `LilleForCausalLM` is not consulted.
    for (name, model_type) in [
        ("lille_hyphen", "lille-130m"),
        ("lille_underscore", "lille_130m"),
        ("lille_upper", "Lille-130M"),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            format!(
                r#"{{
                    "model_type": "{model_type}",
                    "architectures": ["LilleForCausalLM"],
                    "n_embd": 640,
                    "n_head": 10,
                    "n_kv_heads": 2,
                    "n_layer": 24,
                    "vocab_size": 32768,
                    "block_size": 512
                }}"#
            ),
        )
        .unwrap();

        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, ModelType::Lille130m, "{model_type}");

        fs::remove_dir_all(model_dir).unwrap();
    }
}

/// Write `config` to a fresh model dir and detect it.
fn detect_config(name: &str, config: serde_json::Value) -> ModelType {
    let model_dir = temp_path(name);
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), config.to_string()).unwrap();
    let detected = super::detection::get_model_type(&model_dir).unwrap();
    fs::remove_dir_all(model_dir).unwrap();
    detected
}

/// `model_type` spellings that upstream mlx-lm's `MODEL_REMAPPING` (and
/// mlx-vlm's text-only Qwen 3.5 exports) accept, each verified against a live
/// config (#2384).
#[test]
fn upstream_model_type_aliases_are_detected() {
    for (model_type, architecture, expected) in [
        ("kimi_k2", "DeepseekV3ForCausalLM", ModelType::DeepSeekV3),
        (
            "joyai_llm_flash",
            "DeepseekV3ForCausalLM",
            ModelType::DeepSeekV3,
        ),
        ("minimax_m2", "MiniMaxM2ForCausalLM", ModelType::MiniMax),
        ("xverse", "XverseForCausalLM", ModelType::Llama),
        ("qwen3_5_text", "Qwen3_5ForCausalLM", ModelType::Qwen35),
        (
            "qwen3_5_moe_text",
            "Qwen3_5MoeForCausalLM",
            ModelType::Qwen35Moe,
        ),
    ] {
        let detected = detect_config(
            model_type,
            json!({
                "model_type": model_type,
                "architectures": [architecture],
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 128
            }),
        );
        assert_eq!(detected, expected, "{model_type}");
    }
}

/// The text-only Qwen 3.5 spellings skip the VLM weight probe: even a stray
/// `vision_config` keeps them on the text model.
#[test]
fn qwen3_5_text_aliases_never_route_to_the_vlm() {
    for (model_type, expected) in [
        ("qwen3_5_text", ModelType::Qwen35),
        ("qwen3_5_moe_text", ModelType::Qwen35Moe),
    ] {
        let detected = detect_config(
            &format!("{model_type}_vision"),
            json!({"model_type": model_type, "vision_config": {"depth": 2}}),
        );
        assert_eq!(detected, expected, "{model_type}");
    }
}

/// Qwen3.8-Flash-Next has no text-only release: `qwen4_exp` is always the
/// VLM, which the CLI and server also treat as natively video-capable.
#[test]
fn qwen4_exp_detects_as_the_vlm_with_native_video() {
    let detected = detect_config(
        "qwen4_exp",
        json!({
            "model_type": "qwen4_exp",
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "text_config": {"model_type": "qwen4_exp_text"},
            "vision_config": {"depth": 2}
        }),
    );
    assert_eq!(detected, ModelType::Qwen4ExpVLM);
    assert!(super::detection::model_type_has_native_video(detected));
    assert!(super::detection::model_type_is_vision_capable(detected));
}

/// `xverse` shares the `llama` arm, so the IQuest-Coder guards run on it
/// exactly as on a `llama` relabel: the same IQuest config gets the same
/// verdict under either spelling.
#[test]
fn xverse_alias_still_runs_the_iquest_guards() {
    let verdict = |model_type: &str| {
        let model_dir = temp_path(&format!("{model_type}_iquest"));
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(
            model_dir.join("config.json"),
            json!({
                "model_type": model_type,
                "architectures": ["IQuestCoderForCausalLM"],
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "clip_qkv": 8.0
            })
            .to_string(),
        )
        .unwrap();
        let detected = super::detection::get_model_type(&model_dir).map_err(|e| e.to_string());
        fs::remove_dir_all(model_dir).unwrap();
        detected
    };
    let xverse = verdict("xverse").expect_err("an active clip_qkv must be refused");
    let llama = verdict("llama").expect_err("an active clip_qkv must be refused");
    assert!(xverse.contains("clip_qkv"), "{xverse}");
    assert!(llama.contains("clip_qkv"), "{llama}");
}

/// A flat text-only Muse Glimmer config (no `vision_config`, the mlx-lm
/// layout of ml-explore/mlx-lm#1710) detects as the text model; the nested
/// VLM config keeps detecting as the VLM (#2384).
#[test]
fn flat_muse_glimmer_config_detects_as_the_text_model() {
    let detected = detect_config(
        "muse_glimmer_flat",
        json!({
            "model_type": "muse_glimmer",
            "hidden_size": 6656,
            "num_hidden_layers": 52,
            "vocab_size": 202048
        }),
    );
    assert_eq!(detected, ModelType::MuseGlimmer);
}
#[test]
fn dense_checkpoint_redirects_generate_to_predict() {
    for model_type in [
        "depth_pro_2",
        "moge3",
        "sapiens2",
        "sam3",
        "sam3_video",
        "sam3.1",
        "sam3.1_video",
    ] {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            format!(r#"{{"model_type":"{model_type}"}}"#),
        )
        .unwrap();
        let error = super::detection::get_model_type(dir.path())
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            format!("dense prediction checkpoint ({model_type}): use `mlxcel predict`")
        );
    }
}

#[test]
fn idol_checkpoint_without_model_type_redirects_to_predict() {
    // `speridlabs/idol` has no `model_type`; its network layout names it.
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"denoiser":{"name":"LatentSeqMMFlowModel","args":{}},"decoder_gs":{},"image_encoders":{}}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(dir.path())
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        "dense prediction checkpoint (idol): use `mlxcel predict`"
    );
    // Without the IDOL keys the missing `model_type` is still reported.
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"denoiser":{"name":"LatentSeqMMFlowModel"}}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(dir.path())
        .unwrap_err()
        .to_string();
    assert!(error.contains("model_type not found"), "{error}");
}

#[test]
fn indic_ocr_ocr_stage_routes_to_the_qwen35_vlm_loader() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "indic_ocr",
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "text_config": {"model_type": "qwen3_5_text"},
            "vision_config": {"hidden_size": 1024},
            "vocab_size": 262157,
            "image_token_id": 262155,
            "video_token_id": 262156,
            "vision_start_token_id": 262153
        }))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(
        super::detection::get_model_type(directory.path()).unwrap(),
        ModelType::Qwen35VLM
    );
}

#[test]
fn indic_ocr_root_points_at_the_page_pipeline() {
    let directory = tempfile::TempDir::new().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "indic_ocr",
            "stages": {
                "layout": {"config": "weights/layout/config.json"},
                "ocr": {"config": "weights/ocr/config.json"}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let error = super::detection::get_model_type(directory.path())
        .unwrap_err()
        .to_string();
    assert!(error.contains("page pipeline"), "{error}");
}

/// Decider-2b is a decision model: `mlxcel generate` names the decision
/// entry points instead of the generic unsupported-type error (#2359).
#[test]
fn decider2_is_refused_with_the_decision_entry_points() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "decider2", "architectures": ["Qwen3_5ForCausalLM"]}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(directory.path())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "decider2 is a decision model; use `mlxcel decide` or `mlxcel-server --decision-model`"
        ),
        "{error}"
    );
}

/// Clef is a decision model: `mlxcel generate` names the decision entry
/// points instead of the generic unsupported-type error (#2365).
#[test]
fn clef_is_refused_with_the_decision_entry_points() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "clef", "architectures": ["Qwen3_5ForConditionalGeneration"]}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(directory.path())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "clef is a decision model; use `mlxcel decide` or `mlxcel-server --decision-model`"
        ),
        "{error}"
    );
}

/// Laya is a decision model: `mlxcel generate` names the decision entry
/// points instead of the generic unsupported-type error (#2363).
#[test]
fn laya_is_refused_with_the_decision_entry_points() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "laya", "head_layers": 2}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(directory.path())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "laya is a decision model; use `mlxcel decide` or `mlxcel-server --decision-model`"
        ),
        "{error}"
    );
}

/// d1-omni is a decision model too (#2368).
#[test]
fn d1_omni_is_refused_with_the_decision_entry_points() {
    let directory = tempfile::tempdir().unwrap();
    fs::write(
        directory.path().join("config.json"),
        r#"{"model_type": "d1_omni", "architectures": ["D1OmniModel"]}"#,
    )
    .unwrap();
    let error = super::detection::get_model_type(directory.path())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(
            "d1_omni is a decision model; use `mlxcel decide` or `mlxcel-server --decision-model`"
        ),
        "{error}"
    );
}

#[test]
fn longcat_flash_sparse_is_detected_with_and_without_model_type() {
    // The original `meituan-longcat/LongCat-Flash-Lite-Sparse` config omits
    // `model_type` (#2362), so its `LongcatCausalLM` architecture decides; the
    // mlx-community conversions declare `longcat_flash_sparse`. The n-gram
    // variant keeps its own type.
    for (name, config, want) in [
        (
            "longcat_sparse_hf",
            r#"{"architectures": ["LongcatCausalLM"], "attention_method": "LSA"}"#,
            ModelType::LongcatFlashSparse,
        ),
        (
            "longcat_sparse_mlx",
            r#"{"model_type": "longcat_flash_sparse", "architectures": ["LongcatCausalLM"], "vision_config": {}}"#,
            ModelType::LongcatFlashSparse,
        ),
        (
            "longcat_ngram",
            r#"{"model_type": "longcat_flash_ngram", "architectures": ["LongcatFlashNgramForCausalLM"]}"#,
            ModelType::LongcatFlashNgram,
        ),
    ] {
        let model_dir = temp_path(name);
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), config).unwrap();
        let detected = super::detection::get_model_type(&model_dir).unwrap();
        assert_eq!(detected, want, "{name}");
        fs::remove_dir_all(model_dir).unwrap();
    }

    // Another architecture with no `model_type` still reports the missing key.
    let model_dir = temp_path("longcat_other_arch");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{"architectures": ["LongcatFlashForCausalLM"]}"#,
    )
    .unwrap();
    let err = super::detection::get_model_type(&model_dir).unwrap_err();
    assert!(err.to_string().contains("model_type"), "{err}");
    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn nanbeige_model_type_is_detected() {
    // Nanbeige4.2 is a Llama-shaped config plus loop fields; detection must
    // route it to the looped decoder, not to plain Llama.
    let model_dir = temp_path("nanbeige_text");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        r#"{
            "model_type": "nanbeige",
            "architectures": ["NanbeigeForCausalLM"],
            "hidden_size": 3072,
            "head_dim": 128,
            "num_attention_heads": 48,
            "num_key_value_heads": 8,
            "num_hidden_layers": 22,
            "intermediate_size": 10752,
            "vocab_size": 166144,
            "num_loops": 2,
            "loop_loss_weights": [],
            "enable_depth_attention": null
        }"#,
    )
    .unwrap();

    let detected = super::detection::get_model_type(&model_dir).unwrap();
    assert_eq!(detected, ModelType::Nanbeige);

    fs::remove_dir_all(model_dir).unwrap();
}

#[test]
fn minicpm_ocr_checkpoint_routes_to_ocr() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.json"),
        json!({
            "model_type": "minicpm_ocr",
            "architectures": ["MiniCPMOcrForConditionalGeneration"],
            "text_config": {"model_type":"qwen3_5_text"},
            "vision_config": {"model_type":"minicpm_ocr_vision"}
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        format!(
            "{:?}",
            super::detection::get_model_type(dir.path()).unwrap()
        ),
        "MiniCPMOcrVLM"
    );
}

#[test]
fn oxr_detects_original_and_converted_configs() {
    for (text, vision) in [
        ("llm_config", "vit_config"),
        ("text_config", "vision_config"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            json!({
                "model_type": "oxr", "architectures": ["OXR"],
                (text): {"model_type": "qwen3"}, (vision): {"model_type": "siglip2_navit"}
            })
            .to_string(),
        )
        .unwrap();
        let family = super::detection::get_model_type(dir.path()).unwrap();
        assert_eq!(family, ModelType::OxrVL);
    }
}

#[test]
fn nemotron_parse_v35_raw_and_converted_detection() {
    for config in [
        r#"{"model_type":"nemotron_parse","architectures":["Other","RadioMBartPrefixForCausalLM"]}"#,
        r#"{"model_type":"nemotron_parse_v3_5","text_config":{}}"#,
    ] {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("config.json"), config).unwrap();
        let family = super::detection::get_model_type(dir.path()).unwrap();
        assert_eq!(format!("{family:?}"), "NemotronParseV35VLM");
    }
}

#[test]
fn internvl_hf_detection_uses_hf_layout() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("config.json"),
        json!({
            "architectures": ["InternVLForConditionalGeneration"], "model_type": "internvl",
            "vision_config": {"model_type": "internvl_vision"},
            "text_config": {"model_type": "qwen3"}
        })
        .to_string(),
    )
    .unwrap();
    assert_eq!(
        super::detection::get_model_type(dir.path()).unwrap(),
        ModelType::InternVLHfVLM
    );
}

#[test]
fn olmo_hybrid_model_type_is_detected() {
    let model_dir = temp_path("olmo_hybrid");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&json!({
            "model_type": "olmo_hybrid",
            "architectures": ["OlmoHybridForCausalLM"],
            "hidden_size": 3840,
            "num_hidden_layers": 32
        }))
        .unwrap(),
    )
    .unwrap();

    assert_eq!(
        super::detection::get_model_type(&model_dir).unwrap(),
        ModelType::OlmoHybrid
    );
    fs::remove_dir_all(model_dir).unwrap();
}

/// Issue #3767: the released `Qwen/Qwen4-35B-A3B` `config.json` (revision
/// `c06f0c19d9411aba77f8d5948f69ae825c7161cb`) and the text-only mlx-lm
/// conversion's (`mlx-community/Qwen4-35B-A3B-4bit-text`, revision
/// `a273992c21ffb7ce7fdfd67c360a6497d5bb364f`, which has no `vision_config`)
/// both detect as the `qwen4_exp` model type.
#[test]
fn qwen4_moe_released_configs_detect_as_the_qwen4_exp_model_type() {
    for (name, config) in [
        (
            "qwen4_moe_official",
            include_str!("../../tests/fixtures/qwen4_moe/Qwen4-35B-A3B.config.json"),
        ),
        (
            "qwen4_moe_4bit_text",
            include_str!("../../tests/fixtures/qwen4_moe/Qwen4-35B-A3B-4bit-text.config.json"),
        ),
    ] {
        let config: serde_json::Value = serde_json::from_str(config).unwrap();
        assert_eq!(config["model_type"], "qwen4_moe", "{name}");
        assert_eq!(
            config["text_config"]["model_type"], "qwen4_moe_text",
            "{name}"
        );
        assert_eq!(
            detect_config(name, config),
            ModelType::Qwen4ExpVLM,
            "{name}"
        );
    }
}

/// Every spelling in the shared alias list detects, including a text-only
/// export that declares `qwen4_moe_text` at the top level.
#[test]
fn every_qwen4_exp_family_model_type_detects() {
    for model_type in mlxcel_core::drafter::QWEN4_EXP_FAMILY_MODEL_TYPES {
        assert_eq!(
            detect_config(
                &format!("family_{model_type}"),
                json!({"model_type": model_type, "text_config": {}})
            ),
            ModelType::Qwen4ExpVLM,
            "{model_type}"
        );
    }
}

/// The published GLM-5.3-Flash 4-bit config (issue #2403) routes to the
/// GLM-5 Next VLM, which takes native video.
#[test]
fn glm5_3_flash_config_detects_glm5_next_with_native_video() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/glm5_next/glm5_3_flash_config.json");
    let directory = tempfile::tempdir().unwrap();
    fs::copy(&fixture, directory.path().join("config.json")).unwrap();
    let detected = super::detection::get_model_type(directory.path()).unwrap();
    assert_eq!(detected, ModelType::Glm5NextVLM);
    assert!(super::detection::model_type_has_native_video(detected));
    assert!(super::detection::model_type_is_vision_capable(detected));

    let full: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&fixture).unwrap()).unwrap();
    let mut config =
        crate::models::glm5_next::Glm5NextTextConfig::from_value(full["text_config"].clone())
            .expect("text config");
    config.quantization = full.get("quantization").cloned();
    assert_eq!(config.num_hidden_layers, 45);
    use crate::models::glm5_next::Glm5NextMixer;
    assert_eq!(config.mixer(0), Glm5NextMixer::Linear);
    assert_eq!(config.mixer(3), Glm5NextMixer::SparseFull);
    assert_eq!(
        config.quantization_for("model.layers.3.mlp.switch_mlp.down_proj"),
        (64, 5)
    );
    assert_eq!(
        config.quantization_for("model.layers.3.mlp.shared_experts.up_proj"),
        (64, 6)
    );
    assert_eq!(
        config.quantization_for("model.layers.3.self_attn.o_proj"),
        (64, 4)
    );
}

/// ACE-Music (#3938): its language model declares `qwen3_5` and differs from a
/// plain Qwen 3.5 checkpoint only by the `loop/config.json` beside the
/// weights. Loading it as plain Qwen 3.5 runs the 24 physical layers once
/// each and produces wrong output without an error.
#[test]
fn qwen3_5_directory_with_a_loop_config_is_not_plain_qwen3_5() {
    let dir = tempfile::tempdir().expect("model dir");
    fs::create_dir(dir.path().join("loop")).expect("loop dir");
    fs::write(
        dir.path().join("loop/config.json"),
        r#"{"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-6}"#,
    )
    .expect("loop config");
    // No vision tensor, as released: this is what routes it to the text model.
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map": {"language_model.model.norm.weight": "model.safetensors"}}"#,
    )
    .expect("index");
    for config in [
        // The released shape: a vision_config and no vision tensors.
        json!({"model_type": "qwen3_5", "vision_config": {"depth": 24},
            "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 24}}),
        json!({"model_type": "qwen3_5", "num_hidden_layers": 24}),
        json!({"model_type": "qwen3_5_text", "num_hidden_layers": 24}),
    ] {
        fs::write(dir.path().join("config.json"), config.to_string()).expect("config");
        let detected = super::get_model_type(dir.path()).expect("detected");
        assert_ne!(detected, ModelType::Qwen35, "{config}");
        assert_ne!(detected, ModelType::Qwen35VLM, "{config}");
    }
}

#[test]
fn minicpm5_moe_model_type_is_detected() {
    assert_eq!(
        detect_config(
            "minicpm5-moe-detect",
            json!({
                "model_type": "minicpm5_moe",
                "architectures": ["MiniCPM5MoEForCausalLM"]
            })
        ),
        ModelType::MiniCPM5Moe
    );
}

#[cfg(unix)]
#[test]
fn checkpoint_has_weight_prefix_does_not_open_a_fifo() {
    use std::os::unix::ffi::OsStrExt;
    let dir = tempfile::tempdir().unwrap();
    let fifo = dir.path().join("model.safetensors");
    let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: `name` is a valid NUL-terminated path for the whole call.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    // On another thread, so a regression fails instead of hanging.
    let (tx, rx) = std::sync::mpsc::channel();
    let path = dir.path().to_path_buf();
    std::thread::spawn(move || {
        tx.send(super::detection::checkpoint_has_weight_prefix(
            &path,
            "model.visual.",
        ))
    });
    let result = rx.recv_timeout(std::time::Duration::from_secs(10));
    assert!(
        !result.expect("blocked on the FIFO"),
        "a FIFO must read as no such prefix"
    );
}

#[test]
fn get_model_type_refuses_a_config_padded_past_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let mut text = json!({
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
    })
    .to_string();
    let limit = mlxcel_core::weights::MAX_CONFIG_JSON_BYTES as usize;
    text.push_str(&" ".repeat(limit + 1 - text.len()));
    fs::write(dir.path().join("config.json"), text).unwrap();
    assert!(
        super::detection::get_model_type(dir.path()).is_err(),
        "a config past the limit must be refused"
    );
}

#[test]
fn a_safetensors_header_padded_to_the_limit_is_refused_by_detection() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("model.safetensors");
    let limit = mlxcel_core::weights::MAX_SAFETENSORS_HEADER_BYTES as usize;
    let mut body = br#"{"model.visual.weight":{"dtype":"F32","shape":[1]}}"#.to_vec();
    body.resize(limit, b' ');
    let mut bytes = (body.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&body);
    fs::write(&file, bytes).unwrap();
    assert!(
        !super::detection::checkpoint_has_weight_prefix(dir.path(), "model.visual."),
        "a header at the limit must read as no such prefix"
    );
}
