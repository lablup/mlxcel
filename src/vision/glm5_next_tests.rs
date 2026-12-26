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

//! GLM-5 Next vision tower parity and feature scatter (issue #2403).
//!
//! The tower runs the fixture checkpoint's `model.visual.*` weights
//! (`tests/fixtures/glm5_next/`, written by
//! `tests/fixtures/generate_glm5_next_fixture.py` from mlx-vlm `466069f5`).

use std::path::PathBuf;

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde_json::Value;

use super::{Glm5NextMediaTokenIds, Glm5NextVLModel, media_positions};
use crate::models::glm5_next::Glm5NextTextConfig;
use crate::models::glm5_next::sanitize::sanitize_weights;
use crate::vision::encoders::glm5_next::{Glm5NextVisionConfig, Glm5NextVisionEncoder};

const TOLERANCE: f32 = 2e-3;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next")
}

fn runtime() -> (impl Sized, impl Sized) {
    let guard = crate::models::embedding_test_support::mlx_test_guard();
    (guard, crate::initialize_runtime())
}

fn config() -> Value {
    let text = std::fs::read_to_string(fixture_dir().join("config.json")).expect("config.json");
    serde_json::from_str(&text).expect("parse config.json")
}

fn weights() -> WeightMap {
    let text = Glm5NextTextConfig::from_value(config()["text_config"].clone()).expect("text");
    let raw = mlxcel_core::weights::load_safetensors(fixture_dir().join("model.safetensors"))
        .expect("model.safetensors");
    sanitize_weights(raw, &text, 3).expect("sanitize")
}

fn expected() -> WeightMap {
    mlxcel_core::weights::load_safetensors(fixture_dir().join("expected.safetensors"))
        .expect("expected.safetensors")
}

fn encoder() -> Glm5NextVisionEncoder {
    let vision: Glm5NextVisionConfig =
        serde_json::from_value(config()["vision_config"].clone()).expect("vision_config");
    Glm5NextVisionEncoder::from_weights(&weights(), &vision, "visual").expect("tower")
}

fn to_f32(x: &MlxArray) -> Vec<f32> {
    let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&x);
    mlxcel_core::utils::array_to_vec_f32(&x)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "element count");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn run(
    tower: &Glm5NextVisionEncoder,
    pixels: &MlxArray,
    grids: &[(i32, i32, i32)],
) -> UniquePtr<MlxArray> {
    tower.check_grid(pixels, grids).expect("grid");
    tower.forward_with_grid(pixels, grids).hidden_states
}

/// (e) A 2-frame clip is one temporal group of a 4x4 patch grid.
#[test]
fn vision_tower_matches_the_reference_on_a_two_frame_clip() {
    let _rt = runtime();
    let exp = expected();
    let tower = encoder();
    let grids = Glm5NextVLModel::video_grid(&[(1, 4, 4)]);
    let got = run(&tower, exp.get("vis.pixels_2f").unwrap(), &grids);
    assert_eq!(mlxcel_core::array_shape(&got), vec![4, 32]);
    let diff = max_abs_diff(&to_f32(&got), &to_f32(exp.get("vis.out_2f").unwrap()));
    assert!(diff < TOLERANCE, "2-frame clip: max diff {diff}");
    // An image of the same grid runs the same tower.
    let diff = max_abs_diff(&to_f32(&got), &to_f32(exp.get("vis.out_image").unwrap()));
    assert!(diff < TOLERANCE, "image grid: max diff {diff}");
}

/// Two temporal groups attend separately (one `[1, h, w]` grid each).
#[test]
fn vision_tower_matches_the_reference_on_a_four_frame_clip() {
    let _rt = runtime();
    let exp = expected();
    let tower = encoder();
    let grids = Glm5NextVLModel::video_grid(&[(2, 4, 6)]);
    assert_eq!(grids, vec![(1, 4, 6), (1, 4, 6)]);
    let got = run(&tower, exp.get("vis.pixels_4f").unwrap(), &grids);
    let diff = max_abs_diff(&to_f32(&got), &to_f32(exp.get("vis.out_4f").unwrap()));
    assert!(diff < TOLERANCE, "4-frame clip: max diff {diff}");
}

#[test]
fn check_grid_refuses_a_row_count_mismatch() {
    let _rt = runtime();
    let exp = expected();
    let tower = encoder();
    let err = tower
        .check_grid(exp.get("vis.pixels_2f").unwrap(), &[(1, 4, 6)])
        .expect_err("16 rows for a 24-patch grid");
    assert!(err.contains("16") && err.contains("24"), "{err}");
}

#[test]
fn media_positions_split_image_and_video_placeholders() {
    let t = Glm5NextMediaTokenIds::default();
    let ids = [
        1,
        t.image_start,
        t.image,
        t.image,
        t.image_end,
        t.video_start,
        t.image_start,
        t.image,
        t.image_end,
        7,
        t.image_start,
        t.image,
        t.image_end,
        t.video_end,
        t.image,
    ];
    let (images, videos) = media_positions(&ids, &t);
    assert_eq!(images, vec![2, 3, 14]);
    assert_eq!(videos, vec![7, 11]);
}

pub(crate) fn fixture_vlm() -> Glm5NextVLModel {
    let cfg = config();
    let text_config = Glm5NextTextConfig::from_value(cfg["text_config"].clone()).expect("text");
    let w = weights();
    let id = |key: &str| cfg[key].as_i64().expect("token id") as i32;
    Glm5NextVLModel {
        text: crate::models::Glm5NextModel::from_weights(&w, &text_config).expect("text model"),
        vision: encoder(),
        processor: Default::default(),
        tokens: Glm5NextMediaTokenIds {
            image: id("image_token_id"),
            video: id("video_token_id"),
            image_start: id("image_start_token_id"),
            image_end: id("image_end_token_id"),
            video_start: id("video_start_token_id"),
            video_end: id("video_end_token_id"),
        },
    }
}

#[test]
fn merge_features_scatters_rows_and_names_both_counts_on_a_mismatch() {
    let _rt = runtime();
    let vlm = fixture_vlm();
    let t = vlm.tokens;
    let ids = vec![
        3,
        t.image_start,
        t.image,
        t.image,
        t.image_end,
        t.video_start,
        t.image_start,
        t.image,
        t.image_end,
        t.video_end,
        4,
    ];
    let hidden = 32;
    let image_rows: Vec<f32> = (0..2 * hidden).map(|i| i as f32).collect();
    let video_rows: Vec<f32> = (0..hidden).map(|i| -(i as f32)).collect();
    let image = mlxcel_core::from_slice_f32(&image_rows, &[2, hidden as i32]);
    let video = mlxcel_core::from_slice_f32(&video_rows, &[1, hidden as i32]);
    let merged = vlm
        .merge_features(&ids, Some(&image), Some(&video))
        .expect("counts match");
    let got = to_f32(&merged.inputs_embeds);
    assert_eq!(&got[2 * hidden..4 * hidden], &image_rows[..]);
    assert_eq!(&got[7 * hidden..8 * hidden], &video_rows[..]);
    let text = to_f32(
        &vlm.text
            .embed_tokens
            .forward(&mlxcel_core::from_slice_i32(&[3], &[1, 1])),
    );
    assert_eq!(&got[..hidden], &text[..]);

    let Err(err) = vlm.merge_features(&ids, Some(&video), Some(&video)) else {
        panic!("2 image placeholders, 1 image row");
    };
    assert!(
        err.contains("2 image placeholder") && err.contains("1 image feature"),
        "{err}"
    );
    let Err(err) = vlm.merge_features(&ids, Some(&image), None) else {
        panic!("1 video placeholder, no video rows");
    };
    assert!(
        err.contains("1 video placeholder") && err.contains("0 video feature"),
        "{err}"
    );
}
