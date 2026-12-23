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
use image::{Rgb, RgbImage};

const GLIMMER_15_VIDEO: &str = r#"{
  "image_processor": {"patch_size": 14, "merge_size": 2, "temporal_patch_size": 2,
                      "max_image_tokens": 4096},
  "video_processor": {"fps": 2.0, "num_frames": 600, "max_video_frame_tokens": 256,
                      "merge_size": 2, "patch_size": 14, "temporal_patch_size": 2,
                      "video_compression_ratio": 4}
}"#;

fn image_processor() -> MuseGlimmerImageProcessor {
    MuseGlimmerImageProcessor::from_vision_config(&Default::default())
}

fn processor_from(config: &str) -> Result<Option<MuseGlimmerVideoProcessor>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), config).unwrap();
    MuseGlimmerVideoProcessor::from_model_dir(dir.path(), &image_processor())
}

fn glimmer_15() -> MuseGlimmerVideoProcessor {
    processor_from(GLIMMER_15_VIDEO).unwrap().unwrap()
}

#[test]
fn only_a_declared_1_5_video_processor_enables_video() {
    let video = glimmer_15();
    assert_eq!((video.cell, video.max_pair_tokens()), (56, 256));
    // Glimmer 1.0 ships an image processor only.
    assert_eq!(
        processor_from(r#"{"image_processor": {"patch_size": 14}}"#).unwrap(),
        None
    );
    let other = GLIMMER_15_VIDEO.replace(
        r#""video_compression_ratio": 4"#,
        r#""video_compression_ratio": 2"#,
    );
    assert!(processor_from(&other).unwrap_err().contains("compression"));
    let dir = tempfile::tempdir().unwrap();
    assert!(!muse_glimmer_supports_video(dir.path()));
    std::fs::write(dir.path().join("processor_config.json"), GLIMMER_15_VIDEO).unwrap();
    assert!(muse_glimmer_supports_video(dir.path()));
}

/// Expected indices are the reference's `sample_pairs` formula
/// (`max(2, int(min(600, n, 2 * d)) / 2 * 2)` samples at `k * (n - 1) /
/// (samples - 1)`) run in Python for these clips.
#[test]
fn sampling_follows_the_reference_pair_rule() {
    let video = glimmer_15();
    assert_eq!(
        video.sample_indices(30, 3.0).unwrap(),
        vec![0, 5, 11, 17, 23, 29]
    );
    assert_eq!(video.sample_indices(7, 0.7).unwrap(), vec![0, 6]);
    assert_eq!(video.sample_indices(1, 0.04).unwrap(), vec![0, 0]);
    let long = video.sample_indices(18_000, 600.0).unwrap();
    assert_eq!(long.len(), 600);
    assert_eq!((long[0], long[599]), (0, 17_999));
    assert!(
        video
            .sample_indices(18_001, 600.0)
            .unwrap_err()
            .contains("18000")
    );
    assert!(video.sample_indices(0, 1.0).is_err());
    assert!(video.sample_indices(10, f64::NAN).is_err());
}

#[test]
fn pairs_carry_the_reference_timestamp_labels() {
    let indices = [0, 5, 11, 17, 23, 29];
    let pairs = MuseGlimmerVideoProcessor::pairs(&indices, 30, 3.0);
    let labels: Vec<_> = pairs.iter().map(|p| p.timestamp.as_str()).collect();
    assert_eq!(labels, ["Time: 0.0s", "Time: 1.1s", "Time: 2.3s"]);
    assert_eq!((pairs[1].first, pairs[1].second), (11, 17));
}

/// The 16:9 case is the reference README's 1176x672; the rest are its
/// `compute_grid_size` with 56-pixel cells under 256 cells.
#[test]
fn frames_share_the_reference_56_pixel_grid() {
    let video = glimmer_15();
    for ((h, w), want) in [
        ((1080, 1920), (672, 1176)),
        ((336, 448), (336, 448)),
        ((480, 640), (504, 672)),
        ((2160, 3840), (672, 1176)),
    ] {
        assert_eq!(video.frame_size(h, w), want, "{w}x{h}");
    }
    assert_eq!(video.pair_tokens(672, 1176), 12 * 21);
}

#[test]
fn a_pair_fills_both_temporal_slots_in_order() {
    let video = glimmer_15();
    let image = image_processor();
    let solid =
        |value: u8| image::DynamicImage::ImageRgb8(RgbImage::from_pixel(56, 56, Rgb([value; 3])));
    let rows = video.pair_pixel_values(&image, &solid(255), &solid(0), 56, 56);
    let patch_dim = 2 * 3 * 14 * 14;
    assert_eq!(rows.len(), 16 * patch_dim);
    let first = &rows[..patch_dim];
    assert!(first[..patch_dim / 2].iter().all(|&v| v == 1.0));
    assert!(first[patch_dim / 2..].iter().all(|&v| v == -1.0));
}
