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

// `expect_err` requires Debug on the Ok payload, which MLX arrays do not
// implement; these are all error-path assertions.
#![allow(clippy::err_expect)]

use mlxcel_core::weights::WeightMap;
use serde_json::json;

use super::*;
use crate::models::embedding_test_support::{ids_array, local_checkpoint, mlx_test_guard, to_vec};
use crate::multimodal::lfm3_vl_prompt::{expand_lfm3_vl_image_tokens, expand_lfm3_vl_video_tokens};
use crate::multimodal::video::SampledVideo;
use crate::tokenizer::MlxcelTokenizer;
use crate::vision::lfm3_vl::Lfm3VlPixels;
use crate::vision::processors::lfm3_vl::group_seconds;
use image::{DynamicImage, Rgb, RgbImage};
use mlxcel_core as mx;
use mx::generate::LanguageModel;

fn tensor(shape: &[i32]) -> mlxcel_core::UniquePtr<mlxcel_core::MlxArray> {
    let count = shape.iter().product::<i32>().max(1) as usize;
    mlxcel_core::from_slice_f32(&vec![0.5; count], shape)
}

fn shape_of(weights: &WeightMap, key: &str) -> Vec<i32> {
    mlxcel_core::array_shape(weights.get(key).unwrap_or_else(|| panic!("missing {key}")))
}

#[test]
fn hf_layout_is_renamed_and_both_conv_weights_transposed() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "model.language_model.layers.0.conv.conv.weight".into(),
        tensor(&[8, 1, 3]),
    );
    weights.insert(
        "model.vision_tower.layers.0.conv.spatial_conv.weight".into(),
        tensor(&[8, 1, 3, 3]),
    );
    weights.insert(
        "model.vision_tower.patchifier.weight".into(),
        tensor(&[1024, 1536]),
    );
    weights.insert(
        "model.multi_modal_projector.linear_1.weight".into(),
        tensor(&[4096, 4096]),
    );
    weights.insert("lm_head.weight".into(), tensor(&[128000, 2048]));

    let out = sanitize_lfm3_vl_weights(weights, true).unwrap();
    assert_eq!(
        shape_of(&out, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&out, "vision_tower.layers.0.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    assert!(out.contains_key("vision_tower.patchifier.weight"));
    assert!(out.contains_key("multi_modal_projector.linear_1.weight"));
    assert!(!out.contains_key("language_model.lm_head.weight"));
    assert!(!out.contains_key("model.vision_tower.patchifier.weight"));
}

#[test]
fn sanitize_is_idempotent_on_an_mlx_layout() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert(
        "language_model.model.layers.0.conv.conv.weight".into(),
        tensor(&[8, 3, 1]),
    );
    weights.insert(
        "vision_tower.layers.1.conv.spatial_conv.weight".into(),
        tensor(&[8, 3, 3, 1]),
    );
    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        tensor(&[128000, 512]),
    );
    let once = sanitize_lfm3_vl_weights(weights, true).unwrap();
    assert_eq!(
        shape_of(&once, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&once, "vision_tower.layers.1.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    let twice = sanitize_lfm3_vl_weights(once, true).unwrap();
    assert_eq!(
        shape_of(&twice, "language_model.model.layers.0.conv.conv.weight"),
        vec![8, 3, 1]
    );
    assert_eq!(
        shape_of(&twice, "vision_tower.layers.1.conv.spatial_conv.weight"),
        vec![8, 3, 3, 1]
    );
    assert!(twice.contains_key("language_model.model.embed_tokens.weight"));
}

#[test]
fn untied_lm_head_is_kept_under_the_language_model_prefix() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert("lm_head.weight".into(), tensor(&[16, 8]));
    let out = sanitize_lfm3_vl_weights(weights, false).unwrap();
    assert_eq!(shape_of(&out, "language_model.lm_head.weight"), vec![16, 8]);
}

#[test]
fn duplicate_keys_after_renaming_are_rejected() {
    let _guard = mlx_test_guard();
    let mut weights = WeightMap::new();
    weights.insert("lm_head.weight".into(), tensor(&[16, 8]));
    weights.insert("language_model.lm_head.weight".into(), tensor(&[16, 8]));
    let err = sanitize_lfm3_vl_weights(weights, false)
        .err()
        .expect("expected an error");
    assert!(err.contains("duplicate"), "{err}");
}

#[test]
fn fp8_and_nvfp4_quantization_fail_with_a_named_error() {
    let fp8 = json!({"quantization_config": {"quant_method": "fp8"}});
    let err = validate_lfm3_vl_quantization(&fp8)
        .err()
        .expect("expected an error");
    assert!(err.contains("fp8"), "{err}");
    let nvfp4 = json!({"quantization": {"mode": "nvfp4"}});
    let err = validate_lfm3_vl_quantization(&nvfp4)
        .err()
        .expect("expected an error");
    assert!(err.contains("nvfp4"), "{err}");
    let affine = json!({"quantization": {"group_size": 64, "bits": 8, "mode": "affine"}});
    validate_lfm3_vl_quantization(&affine).unwrap();
    validate_lfm3_vl_quantization(&json!({})).unwrap();
}

#[test]
fn d1_architectures_and_auto_map_are_detected() {
    let by_arch = json!({
        "model_type": "lfm3_vl",
        "architectures": ["D1Model"]
    });
    assert!(is_lfm3_d1_config(&by_arch));
    let by_auto_map = json!({
        "model_type": "lfm3_vl",
        "auto_map": {"AutoModel": "modeling_d1_lfm3_vl.D1Model"}
    });
    assert!(is_lfm3_d1_config(&by_auto_map));
    let generator = json!({
        "model_type": "lfm3_vl",
        "architectures": ["Lfm3VlForConditionalGeneration"],
        "auto_map": {"AutoModel": "modeling_lfm3_vl.Lfm3VlModel"}
    });
    assert!(!is_lfm3_d1_config(&generator));
}

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/lfm3_vl")
        .join(name)
}

fn reference_video() -> SampledVideo {
    let frames = (0..8)
        .map(|i| {
            DynamicImage::ImageRgb8(RgbImage::from_fn(96, 64, |x, y| {
                Rgb([
                    (x * 2 + 13 * i) as u8,
                    (y * 3 + i) as u8,
                    (x + y + i * 17) as u8,
                ])
            }))
        })
        .collect();
    SampledVideo {
        frames,
        frame_indices: (0..8).collect(),
        source_fps: 2.,
        total_frames: 8,
    }
}

fn assert_close(label: &str, actual: &mx::MlxArray, expected: &mx::MlxArray, logits: bool) {
    let (actual, expected) = (to_vec(actual), to_vec(expected));
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().all(|v| v.is_finite()));
    let scale = expected.iter().map(|v| v.abs()).fold(0., f32::max);
    let max_abs = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    let error = max_abs / scale;
    eprintln!(
        "{label}: {} values, max abs diff={max_abs}, relative L-infinity error={error}",
        actual.len()
    );
    assert!(error < 1e-4, "{label}: {error}");
    if logits {
        let top = |values: &[f32]| {
            let mut ids: Vec<_> = (0..values.len()).collect();
            ids.sort_unstable_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
            ids.truncate(20);
            ids
        };
        assert_eq!(top(&actual), top(&expected), "{label} top 20");
    }
}

fn prompts() -> Value {
    serde_json::from_slice(&std::fs::read(fixture("prompts.json")).unwrap()).unwrap()
}

fn encode(tokenizer: &MlxcelTokenizer, text: &str) -> Result<Vec<i32>> {
    Ok(tokenizer
        .encode(text, false)?
        .into_iter()
        .map(|id| id as i32)
        .collect())
}

fn image_prompt(
    model: &vision::Lfm3VlModel,
    tokenizer: &MlxcelTokenizer,
    record: &Value,
    image: &DynamicImage,
) -> (Vec<i32>, Lfm3VlPixels) {
    let mut ids = encode(tokenizer, record["rendered"].as_str().unwrap()).unwrap();
    let (pixel_values, grid_thw) = model
        .processor
        .preprocess_images(std::slice::from_ref(image))
        .unwrap();
    expand_lfm3_vl_image_tokens(
        &mut ids,
        model.image_token_id,
        &grid_thw,
        model.spatial_merge_size,
    )
    .unwrap();
    (
        ids,
        Lfm3VlPixels {
            pixel_values,
            grid_thw,
        },
    )
}

fn video_prompt(
    model: &vision::Lfm3VlModel,
    tokenizer: &MlxcelTokenizer,
    record: &Value,
    video: SampledVideo,
) -> (Vec<i32>, Lfm3VlPixels) {
    let mut ids = encode(tokenizer, record["rendered"].as_str().unwrap()).unwrap();
    let seconds = group_seconds(
        &video.frame_indices,
        video.source_fps,
        model.processor.temporal_patch_size(),
    );
    let (pixel_values, grid_thw) = model.processor.preprocess_videos(&[video.frames]).unwrap();
    expand_lfm3_vl_video_tokens(
        &mut ids,
        model.video_token_id,
        model.vision_start_token_id,
        model.vision_end_token_id,
        model.spatial_merge_size,
        &grid_thw,
        &[seconds],
        |s| encode(tokenizer, s),
    )
    .unwrap();
    (
        ids,
        Lfm3VlPixels {
            pixel_values,
            grid_thw,
        },
    )
}

#[test]
#[ignore = "requires the original LiquidAI/LFM3-VL-2B checkpoint"]
fn real_f32_image_and_video() {
    let _guard = mlx_test_guard();
    let dir = local_checkpoint("LiquidAI/LFM3-VL-2B").unwrap();
    let LoadedModel::Lfm3VL(model) = load_lfm3_vl_with(&dir, || {
        let mut weights = mx::weights::load_weights_from_dir(&dir).map_err(anyhow::Error::msg)?;
        for value in weights.values_mut() {
            *value = mx::astype(value, mx::dtype::FLOAT32);
        }
        Ok(weights)
    })
    .unwrap() else {
        panic!("expected LFM3-VL");
    };
    let tokenizer = crate::tokenizer::load_tokenizer(&dir).unwrap();
    let refs = mx::weights::load_safetensors(fixture("reference.safetensors")).unwrap();
    let prompts = prompts();
    let image = image::open(fixture("code.png")).unwrap();
    for (kind, (ids, pixels)) in [
        (
            "image",
            image_prompt(&model, &tokenizer, &prompts["image"], &image),
        ),
        (
            "video",
            video_prompt(&model, &tokenizer, &prompts["video"], reference_video()),
        ),
    ] {
        assert_eq!(
            ids,
            serde_json::from_value::<Vec<i32>>(prompts[kind]["ids"].clone()).unwrap()
        );
        assert_eq!(
            pixels.grid_thw,
            serde_json::from_value::<Vec<(i32, i32, i32)>>(prompts[kind]["grid"].clone()).unwrap()
        );
        let tower = model
            .vision_tower
            .forward(&pixels.pixel_values, &pixels.grid_thw)
            .unwrap();
        let projected = model.projector.forward(&tower).unwrap();
        for (part, actual) in [("tower", tower), ("projector", projected)] {
            let key = format!("{kind}.{part}");
            assert_close(&key, &actual, &refs[&key], false);
        }
        let input = ids_array(&ids, 1, ids.len() as i32);
        let merged = model
            .get_input_embeddings(
                &input,
                (kind == "image").then_some(&pixels),
                (kind == "video").then_some(&pixels),
            )
            .unwrap();
        let mut caches = model.make_caches();
        let row = model
            .last_row_logits(
                &input,
                Some(&merged.inputs_embeds),
                None,
                &mut caches,
                None,
                ids.len() - 1,
            )
            .unwrap();
        let key = format!("{kind}.logits");
        assert_close(&key, &row, &refs[&key], true);
        model.text_model.reset_runtime_state();
    }
}

#[test]
#[ignore = "requires LiquidAI/LFM3-VL-2B-MLX-8bit"]
fn real_eight_bit_greedy() {
    let _guard = mlx_test_guard();
    let dir = local_checkpoint("LiquidAI/LFM3-VL-2B-MLX-8bit").unwrap();
    let LoadedModel::Lfm3VL(model) = load_lfm3_vl(&dir).unwrap() else {
        panic!("expected LFM3-VL");
    };
    let tokenizer = crate::tokenizer::load_tokenizer(&dir).unwrap();
    let image = image::open(fixture("code.png")).unwrap();
    let prompts = prompts();
    let record = &prompts["image"];
    for record in [record, &record["direct"]] {
        let (tokens, pixels) = image_prompt(&model, &tokenizer, record, &image);
        assert_eq!(
            tokens,
            serde_json::from_value::<Vec<i32>>(record["ids"].clone()).unwrap()
        );
        let mut ids = ids_array(&tokens, 1, tokens.len() as i32);
        let merged = model
            .get_input_embeddings(&ids, Some(&pixels), None)
            .unwrap();
        let mut caches = model.make_caches();
        let mut greedy = Vec::new();
        for step in 0..32 {
            let emb = (step == 0).then_some(merged.inputs_embeds.as_ref().unwrap());
            let pos = if step == 0 { tokens.len() - 1 } else { 0 };
            let row = model
                .last_row_logits(&ids, emb, None, &mut caches, None, pos)
                .unwrap();
            let next = mx::item_i32(&mx::argmax(&row, -1, false));
            greedy.push(next);
            if model.eos_token_ids().contains(&next) {
                break;
            }
            ids = ids_array(&[next], 1, 1);
        }
        assert_eq!(
            greedy,
            serde_json::from_value::<Vec<i32>>(record["greedy"].clone()).unwrap()
        );
        eprintln!("matched greedy trace: {} model steps", greedy.len());
        model.text_model.reset_runtime_state();
    }
}
