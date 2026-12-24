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

//! Glimmer 1.5 vision encoder parity against the ExecuTorch reference (issue
//! #4130).
//!
//! `tests/fixtures/muse_glimmer_1_5/vision_reference.json` holds the output
//! of the reference encoder (ExecuTorch 3c0b0e2a0c
//! `examples/models/muse-glimmer/model/vision_tower.py`, inputs from
//! `vision/precompute.py` with `pos_emb_ij=True`, weights from the release's
//! mmproj GGUF, run in FP32) for two non-square synthetic images; `SOURCE.md`
//! next to it records how it was produced. The test runs the same images
//! through mlxcel's processor, packed tower and fusion from the safetensors
//! release, and also checks that the 1.0 `xy` position order would miss the
//! reference.

use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbImage};
use serde::Deserialize;

use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::vision::processors::muse_glimmer::MuseGlimmerImageProcessor;

const MODEL_DIR: &str = "muse-glimmer-1.5-30b-int4";
const FIXTURE: &str = "tests/fixtures/muse_glimmer_1_5/vision_reference.json";
/// Bound on the projection error of every row, see [`agreement`].
const PROJECTION_TOLERANCE: f64 = 1e-4;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
pub(super) struct Case {
    pub(super) height: u32,
    pub(super) width: u32,
    pub(super) grid: [i32; 3],
    hidden: usize,
    /// Every output row's dot products with [`projection`] 0..4.
    pub(super) row_projections: Vec<[f32; 4]>,
    sampled_rows: Vec<SampledRow>,
}

#[derive(Deserialize)]
struct SampledRow {
    row: usize,
    values: Vec<f32>,
}

/// The integer RGB pattern the reference script also draws.
pub(super) fn glimmer15_image(height: u32, width: u32) -> DynamicImage {
    let image = RgbImage::from_fn(width, height, |x, y| {
        let r = x * 255 / (width - 1);
        let g = y * 255 / (height - 1);
        let b = ((x / 28 + y / 20) % 3) * 90 + (x * y) % 37;
        image::Rgb([r as u8, g as u8, b as u8])
    });
    DynamicImage::ImageRgb8(image)
}

fn model_dir() -> Option<PathBuf> {
    model_dir_named(MODEL_DIR)
}

pub(super) fn model_dir_named(name: &str) -> Option<PathBuf> {
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models");
    let dir = [models.join("mlx").join(name), models.join(name)]
        .into_iter()
        .find(|dir| dir.join("config.json").exists());
    if dir.is_none() {
        let reason = format!(
            "{name}: model directory not found under {}",
            models.display()
        );
        if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
            panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
        }
        eprintln!("Skipping {reason}");
    }
    dir
}

pub(super) fn keep_vision_weight(key: &str) -> bool {
    matches!(
        classify_muse_weight_key(key),
        Some(
            MuseWeightRoot::VisionTower
                | MuseWeightRoot::VisionAdapter
                | MuseWeightRoot::VisionProjection
        )
    )
}

/// The 1.5 vision tower, fusion and processor, loaded the way
/// `load_muse_glimmer_vlm_model` loads them, without the text decoder.
fn load_vision(dir: &Path) -> (MuseGlimmerConfig, WeightMap, MuseGlimmerImageProcessor) {
    let config = parse_muse_glimmer_config(dir).unwrap();
    assert!(config.text_config.numerics.is_glimmer_1_5());
    assert!(config.vision_config.use_ij_pos_encoding);
    let weights = normalize_muse_glimmer_weights(
        load_vlm_weights_common_filtered(dir, None, keep_vision_weight).unwrap(),
    )
    .unwrap();
    let weights =
        convert_glimmer_15_vision_weights(weights, config.vision_config.num_hidden_layers).unwrap();
    let processor = MuseGlimmerImageProcessor::from_model_dir(dir, &config.vision_config).unwrap();
    (config, weights, processor)
}

fn encode(
    config: &MuseGlimmerConfig,
    weights: &WeightMap,
    processor: &MuseGlimmerImageProcessor,
    image: &DynamicImage,
) -> (Vec<f32>, (i32, i32, i32)) {
    let tower =
        MuseGlimmerVisionTower::from_packed_weights(weights, &config.vision_config).unwrap();
    let fusion = MuseGlimmerVisionFusion::from_weights(weights, config).unwrap();
    let (pixels, grid) = processor.preprocess_with_grid(std::slice::from_ref(image));
    let features = tower.forward(&pixels, &grid).unwrap();
    let projected = fusion.forward(&features, &grid).unwrap();
    let projected = mlxcel_core::astype(&projected, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&projected);
    let values = mlxcel_core::array_to_raw_bytes(&projected)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (values, grid[0])
}

/// Fixed projection `k` of the output width, shared with the fixture script:
/// `((j * (2k + 3) + k) % 11 - 5) / 5`. The perception norm leaves every row
/// at the same RMS, so row norms carry no signal; four projections per row
/// check every row over the full width.
fn projection(k: usize, hidden: usize) -> Vec<f64> {
    (0..hidden)
        .map(|j| (((j * (2 * k + 3) + k) % 11) as f64 - 5.0) / 5.0)
        .collect()
}

pub(super) struct Agreement {
    /// Worst `|have - want| / (|row| * |projection|)` over rows and projections.
    pub(super) worst_projection: f64,
    pub(super) worst_cosine: f64,
    worst_abs: f32,
}

pub(super) fn agreement(case: &Case, values: &[f32]) -> Agreement {
    let projections: Vec<Vec<f64>> = (0..4).map(|k| projection(k, case.hidden)).collect();
    let mut worst_projection = 0f64;
    for (row, want) in case.row_projections.iter().enumerate() {
        let row_values = &values[row * case.hidden..(row + 1) * case.hidden];
        let row_norm = row_values
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        for (p, &want) in projections.iter().zip(want) {
            let have: f64 = row_values
                .iter()
                .zip(p)
                .map(|(&v, &w)| f64::from(v) * w)
                .sum();
            let p_norm = p.iter().map(|w| w * w).sum::<f64>().sqrt();
            worst_projection =
                worst_projection.max((have - f64::from(want)).abs() / (row_norm * p_norm));
        }
    }
    let mut worst_cosine = 1f64;
    let mut worst_abs = 0f32;
    for sampled in &case.sampled_rows {
        let have = &values[sampled.row * case.hidden..][..sampled.values.len()];
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&a, &b) in have.iter().zip(&sampled.values) {
            dot += f64::from(a) * f64::from(b);
            na += f64::from(a) * f64::from(a);
            nb += f64::from(b) * f64::from(b);
            worst_abs = worst_abs.max((a - b).abs());
        }
        worst_cosine = worst_cosine.min(dot / (na.sqrt() * nb.sqrt()));
    }
    Agreement {
        worst_projection,
        worst_cosine,
        worst_abs,
    }
}

#[test]
#[ignore = "loads models/muse-glimmer-1.5-30b-int4; run with --ignored"]
fn glimmer_15_vision_encoder_matches_the_reference_on_non_square_images() {
    let _guard = mlx_test_guard();
    let Some(dir) = model_dir() else {
        return;
    };
    let fixture: Fixture = serde_json::from_str(
        &std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)).unwrap(),
    )
    .unwrap();
    let (config, weights, processor) = load_vision(&dir);
    let mut xy_config = config.clone();
    xy_config.vision_config.use_ij_pos_encoding = false;
    let dump = std::env::var_os("MLXCEL_GLIMMER15_DUMP_DIR").map(PathBuf::from);

    for case in &fixture.cases {
        let image = glimmer15_image(case.height, case.width);
        let (values, grid) = encode(&config, &weights, &processor, &image);
        assert_eq!(
            [grid.0, grid.1, grid.2],
            case.grid,
            "{}x{}",
            case.height,
            case.width
        );
        assert_eq!(values.len(), case.row_projections.len() * case.hidden);
        if let Some(dump) = &dump {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(
                dump.join(format!("mlxcel_{}x{}.f32", case.height, case.width)),
                bytes,
            )
            .unwrap();
        }
        let ij = agreement(case, &values);
        eprintln!(
            "{}x{} ij: worst projection error {:.2e}, worst sampled cosine {:.8}, worst abs {:.3e}",
            case.height, case.width, ij.worst_projection, ij.worst_cosine, ij.worst_abs
        );
        assert!(
            ij.worst_projection < PROJECTION_TOLERANCE,
            "rows drift: {}",
            ij.worst_projection
        );
        assert!(
            ij.worst_cosine > 0.99999,
            "sampled rows drift: {}",
            ij.worst_cosine
        );

        // The 1.0 order misplaces the position table on a non-square grid.
        let (xy_values, _) = encode(&xy_config, &weights, &processor, &image);
        let xy = agreement(case, &xy_values);
        eprintln!(
            "{}x{} xy: worst projection error {:.2e}, worst sampled cosine {:.8}",
            case.height, case.width, xy.worst_projection, xy.worst_cosine
        );
        assert!(
            xy.worst_cosine < ij.worst_cosine
                && 1.0 - xy.worst_cosine > 10.0 * (1.0 - ij.worst_cosine),
            "the xy order must miss the reference: ij {} xy {}",
            ij.worst_cosine,
            xy.worst_cosine
        );
    }
}

fn read_fixture(path: &str) -> Fixture {
    serde_json::from_str(
        &std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap(),
    )
    .unwrap()
}

pub(super) fn to_f32(array: &mlxcel_core::MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, mlxcel_core::dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Multi-image prompts (issue #4131): both fixture images encoded in one tower
/// call match the reference image by image, so images do not attend across
/// each other.
#[test]
#[ignore = "loads models/muse-glimmer-1.5-30b-int4; run with --ignored"]
fn glimmer_15_multi_image_batch_matches_each_image_alone() {
    let _guard = mlx_test_guard();
    let Some(dir) = model_dir() else {
        return;
    };
    let fixture = read_fixture(FIXTURE);
    let (config, weights, processor) = load_vision(&dir);
    let images: Vec<_> = fixture
        .cases
        .iter()
        .map(|case| glimmer15_image(case.height, case.width))
        .collect();
    let tower =
        MuseGlimmerVisionTower::from_packed_weights(&weights, &config.vision_config).unwrap();
    let fusion = MuseGlimmerVisionFusion::from_weights(&weights, &config).unwrap();
    let (pixels, grids) = processor.preprocess_with_grid(&images);
    let features = fusion
        .forward(&tower.forward(&pixels, &grids).unwrap(), &grids)
        .unwrap();
    let values = to_f32(&features);
    let mut offset = 0;
    for case in &fixture.cases {
        let len = case.row_projections.len() * case.hidden;
        let got = agreement(case, &values[offset..offset + len]);
        eprintln!(
            "batched {}x{}: worst projection error {:.2e}",
            case.height, case.width, got.worst_projection
        );
        assert!(got.worst_projection < PROJECTION_TOLERANCE);
        assert!(got.worst_cosine > 0.99999);
        offset += len;
    }
    assert_eq!(offset, values.len());
}

const VIDEO_FIXTURE: &str = "tests/fixtures/muse_glimmer_1_5/video_pair_reference.json";

/// The second synthetic frame: the image pattern shifted right by `shift`.
pub(super) fn shifted_frame(height: u32, width: u32, shift: u32) -> DynamicImage {
    let image = RgbImage::from_fn(width, height, |x, y| {
        let xs = x + shift;
        let r = xs * 255 / (width - 1 + shift);
        let g = y * 255 / (height - 1);
        let b = ((xs / 28 + y / 20) % 3) * 90 + (xs * y) % 37;
        image::Rgb([r as u8, g as u8, b as u8])
    });
    DynamicImage::ImageRgb8(image)
}

/// One video pair (issue #4131) against the reference's
/// `precompute_video_inputs` + encoder (FP32, `enable_video`): both frames in
/// the two temporal slots, 2x2 pooling, then the image fusion.
#[test]
#[ignore = "loads models/muse-glimmer-1.5-30b-int4; run with --ignored"]
fn glimmer_15_video_pair_matches_the_reference() {
    use crate::vision::muse_glimmer_vlm_video::pool_2x2_mean;
    use crate::vision::processors::muse_glimmer_video::MuseGlimmerVideoProcessor;

    let _guard = mlx_test_guard();
    let Some(dir) = model_dir() else {
        return;
    };
    let fixture = read_fixture(VIDEO_FIXTURE);
    let case = &fixture.cases[0];
    let (config, weights, processor) = load_vision(&dir);
    let video = MuseGlimmerVideoProcessor::from_model_dir(&dir, &processor)
        .unwrap()
        .unwrap();
    let (h, w) = (case.height, case.width);
    assert_eq!(video.frame_size(h, w), (h, w));
    let values = video.pair_pixel_values(
        &processor,
        &shifted_frame(h, w, 0),
        &shifted_frame(h, w, 7),
        h,
        w,
    );
    let (gh, gw) = ((h / 14) as i32, (w / 14) as i32);
    let pixels = mlxcel_core::from_slice_f32(&values, &[gh * gw, 2 * 3 * 14 * 14]);
    let tower =
        MuseGlimmerVisionTower::from_packed_weights(&weights, &config.vision_config).unwrap();
    let fusion = MuseGlimmerVisionFusion::from_weights(&weights, &config).unwrap();
    let pooled = pool_2x2_mean(&tower.forward(&pixels, &[(1, gh, gw)]).unwrap(), gh, gw).unwrap();
    let features = fusion.forward(&pooled, &[(1, gh / 2, gw / 2)]).unwrap();
    let values = to_f32(&features);
    assert_eq!(values.len(), case.row_projections.len() * case.hidden);
    assert_eq!(case.row_projections.len(), video.pair_tokens(h, w));
    let got = agreement(case, &values);
    eprintln!(
        "video pair {w}x{h}: worst projection error {:.2e}, worst sampled cosine {:.8}",
        got.worst_projection, got.worst_cosine
    );
    assert!(got.worst_projection < PROJECTION_TOLERANCE);
    assert!(got.worst_cosine > 0.99999);
}
