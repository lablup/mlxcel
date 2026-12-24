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

//! Glimmer 1.0 video parity against transformers (issue #4323).
//!
//! `tests/fixtures/muse_glimmer/video_reference.json` holds what transformers
//! fe275240 produces for four-frame synthetic clips: the resized pixel levels
//! of its video processor, and the FP32 projected features of the released
//! checkpoint's vision tower for both pairs of a 448x252 clip, encoded there as
//! one `[2, 18, 32]` grid. `SOURCE.md` next to it records how it was produced.

use serde::Deserialize;

use super::glimmer_15_parity_tests::{
    Case, agreement, keep_vision_weight, model_dir_named, shifted_frame, to_f32,
};
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::vision::processors::muse_glimmer::MuseGlimmerImageProcessor;
use crate::vision::processors::muse_glimmer_video::MuseGlimmerVideoProcessor;
use crate::vision::processors::muse_glimmer_video::tests::glimmer_10;

const FIXTURE: &str = include_str!("../../tests/fixtures/muse_glimmer/video_reference.json");
const PATCH_DIM: usize = 2 * 3 * 14 * 14;

#[derive(Deserialize)]
struct Fixture {
    /// The two pairs of the 448x252 clip.
    cases: Vec<Case>,
    resized: Vec<ResizedClip>,
}

/// A clip the processor resizes: 8-bit levels of sampled patch rows.
#[derive(Deserialize)]
struct ResizedClip {
    height: u32,
    width: u32,
    grid: [u32; 3],
    pairs: Vec<ResizedPair>,
}

#[derive(Deserialize)]
struct ResizedPair {
    rows: Vec<ResizedRow>,
}

#[derive(Deserialize)]
struct ResizedRow {
    row: usize,
    levels: Vec<i32>,
}

#[test]
fn glimmer_10_video_preprocessing_matches_transformers() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let image = MuseGlimmerImageProcessor::from_vision_config(&Default::default());
    let video = glimmer_10();
    for clip in &fixture.resized {
        let (h, w) = video.frame_size(clip.height, clip.width);
        assert_eq!([clip.pairs.len() as u32, h / 14, w / 14], clip.grid);
        let (mut worst, mut total, mut count) = (0f32, 0f64, 0usize);
        for (index, pair) in clip.pairs.iter().enumerate() {
            let shift = index as u32 * 14;
            let values = video.pair_pixel_values(
                &image,
                &shifted_frame(clip.height, clip.width, shift),
                &shifted_frame(clip.height, clip.width, shift + 7),
                h,
                w,
            );
            for row in &pair.rows {
                assert_eq!(row.levels.len(), PATCH_DIM);
                let have = &values[row.row * PATCH_DIM..][..PATCH_DIM];
                for (&value, &want) in have.iter().zip(&row.levels) {
                    let off = ((value * 0.5 + 0.5) * 255.0 - want as f32).abs();
                    worst = worst.max(off);
                    total += f64::from(off);
                    count += 1;
                }
            }
        }
        let mean = total / count as f64;
        eprintln!(
            "{}x{}: worst {worst:.3} levels, mean {mean:.4}",
            clip.width, clip.height
        );
        // transformers resizes with PIL's Lanczos, which clamps to 8 bits
        // between the horizontal and vertical passes; the `image` crate keeps
        // floats. The two part by more than one level only where a hard edge
        // overshoots (0.14% of these frames' values).
        assert!(worst < 10.0 && mean < 0.1, "worst {worst}, mean {mean}");
    }
}

#[test]
#[ignore = "loads the vision tower of models/muse-glimmer-30b; run with --ignored"]
fn glimmer_10_video_pairs_match_transformers() {
    let _guard = mlx_test_guard();
    let Some(dir) = model_dir_named("muse-glimmer-30b") else {
        return;
    };
    let fixture: Fixture = serde_json::from_str(FIXTURE).unwrap();
    let config = parse_muse_glimmer_config(&dir).unwrap();
    assert!(!config.text_config.numerics.is_glimmer_1_5());
    let image = MuseGlimmerImageProcessor::from_model_dir(&dir, &config.vision_config).unwrap();
    let video = MuseGlimmerVideoProcessor::from_model_dir(&dir, &image)
        .unwrap()
        .unwrap();
    assert_eq!(video, glimmer_10());
    let weights = normalize_muse_glimmer_weights(
        load_vlm_weights_common_filtered(&dir, None, keep_vision_weight).unwrap(),
    )
    .unwrap();
    // The reference ran in FP32. FP32 copies of the bf16 weights check the
    // method; the weights as loaded add only bf16 rounding.
    let wide: WeightMap = weights
        .iter()
        .map(|(key, value)| {
            let value = mlxcel_core::astype(value, mlxcel_core::dtype::FLOAT32);
            (key.clone(), value)
        })
        .collect();
    let encoders = [
        ("fp32", &wide, 1e-4, 0.99999),
        ("as loaded", &weights, 2e-2, 0.999),
    ]
    .map(|(name, weights, projection, cosine)| {
        let tower = MuseGlimmerVisionTower::from_weights(weights, &config.vision_config).unwrap();
        let fusion = MuseGlimmerVisionFusion::from_weights(weights, &config).unwrap();
        (name, tower, fusion, projection, cosine)
    });
    for (index, case) in fixture.cases.iter().enumerate() {
        let (h, w) = (case.height, case.width);
        assert_eq!(video.frame_size(h, w), (h, w));
        assert_eq!(video.pair_tokens(h, w), case.row_projections.len());
        let shift = index as u32 * 14;
        let values = video.pair_pixel_values(
            &image,
            &shifted_frame(h, w, shift),
            &shifted_frame(h, w, shift + 7),
            h,
            w,
        );
        let [t, gh, gw] = case.grid;
        let pixels = mlxcel_core::from_slice_f32(&values, &[gh * gw, PATCH_DIM as i32]);
        let grid = [(t, gh, gw)];
        for (name, tower, fusion, projection, cosine) in &encoders {
            let features = fusion
                .forward(&tower.forward(&pixels, &grid).unwrap(), &grid)
                .unwrap();
            let got = agreement(case, &to_f32(&features));
            eprintln!(
                "pair {index} {name}: worst projection error {:.2e}, worst sampled cosine {:.8}",
                got.worst_projection, got.worst_cosine
            );
            assert!(got.worst_projection < *projection, "{name}");
            assert!(got.worst_cosine > *cosine, "{name}");
        }
    }
}
