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

/// The `video_processor` block of `meta-models/Muse-Glimmer-30B`, verbatim.
const GLIMMER_10_VIDEO: &str = r#"{
  "video_processor": {
    "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
    "do_sample_frames": true, "fps": 2.0, "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5], "max_video_frame_tokens": 144, "merge_size": 2,
    "num_frames": 96, "patch_size": 14, "resample": 1, "rescale_factor": 0.00392156862745098,
    "return_metadata": true, "temporal_patch_size": 2,
    "video_processor_type": "MuseGlimmerVideoProcessor"
  }
}"#;

const GLIMMER_10_CONFIG: &str =
    r#"{"model_type": "muse_glimmer", "vision_config": {"model_type": "muse_glimmer_vision"}}"#;

fn image_processor() -> MuseGlimmerImageProcessor {
    MuseGlimmerImageProcessor::from_vision_config(&Default::default())
}

fn processor_from(config: &str) -> Result<Option<MuseGlimmerVideoProcessor>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), config).unwrap();
    MuseGlimmerVideoProcessor::from_model_dir(dir.path(), &image_processor())
}

fn processor_with_config(
    processor: &str,
    config: &str,
) -> Result<Option<MuseGlimmerVideoProcessor>, String> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("processor_config.json"), processor).unwrap();
    std::fs::write(dir.path().join("config.json"), config).unwrap();
    MuseGlimmerVideoProcessor::from_model_dir(dir.path(), &image_processor())
}

/// The released 1.0 processor, read the way the loader reads it.
pub(crate) fn glimmer_10() -> MuseGlimmerVideoProcessor {
    processor_with_config(GLIMMER_10_VIDEO, GLIMMER_10_CONFIG)
        .unwrap()
        .unwrap()
}

fn glimmer_15() -> MuseGlimmerVideoProcessor {
    processor_from(GLIMMER_15_VIDEO).unwrap().unwrap()
}

#[test]
fn only_a_declared_1_5_video_processor_enables_video() {
    let video = glimmer_15();
    assert_eq!((video.cell, video.max_pair_tokens()), (56, 256));
    // An MLX conversion that ships an image processor only.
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

/// Expected sizes are transformers' `smart_resize(h, w, 28, 144)` at
/// fe275240 (issue #4323).
#[test]
fn the_released_1_0_processor_uses_the_28_pixel_grid_without_compression() {
    let video = glimmer_10();
    assert_eq!((video.compression_ratio, video.cell), (1, 28));
    assert_eq!((video.fps, video.num_frames), (2.0, 96));
    assert_eq!(video.max_pair_tokens(), 144);
    for ((h, w), want, tokens) in [
        ((360, 640), (252, 448), 144),
        ((720, 1280), (252, 448), 144),
        ((224, 224), (224, 224), 64),
        ((480, 640), (280, 364), 130),
        ((1280, 720), (448, 252), 144),
    ] {
        let size = video.frame_size(h, w);
        assert_eq!(size, want, "{w}x{h}");
        assert_eq!(video.pair_tokens(size.0, size.1), tokens, "{w}x{h}");
    }
    // The clip limit is the checkpoint's 96 frames, not 1.5's 600.
    assert_eq!(video.sample_indices(3000, 100.0).unwrap().len(), 96);
    // Fields 1.0 leaves out take its class defaults, not 1.5's.
    let bare = r#"{"video_processor": {"video_processor_type": "MuseGlimmerVideoProcessor"}}"#;
    let bare = processor_with_config(bare, GLIMMER_10_CONFIG)
        .unwrap()
        .unwrap();
    assert_eq!((bare.num_frames, bare.max_frame_tokens), (96, 144));
}

/// 1.0 and 1.5 name the same processor class, so the model config settles a
/// missing ratio: 1.5 keeps the method it always had, 1.0 gets its own.
#[test]
fn a_missing_ratio_follows_the_recognized_version() {
    let undeclared_15 = GLIMMER_15_VIDEO.replace(
        r#""temporal_patch_size": 2,
                      "video_compression_ratio": 4"#,
        r#""temporal_patch_size": 2"#,
    );
    assert!(!undeclared_15.contains("video_compression_ratio"));
    for config in [
        r#"{"model_type": "muse_glimmer",
            "quantization_config": {"quant_method": "fractional_q4"}}"#,
        r#"{"model_type": "muse_glimmer", "vision_config": {"use_ij_pos_encoding": true}}"#,
    ] {
        let video = processor_with_config(&undeclared_15, config).unwrap();
        assert_eq!(video, Some(glimmer_15()), "{config}");
        let named = processor_with_config(GLIMMER_10_VIDEO, config).unwrap();
        assert_eq!(named.map(|v| (v.compression_ratio, v.cell)), Some((4, 56)));
    }
    let video = processor_with_config(GLIMMER_10_VIDEO, GLIMMER_10_CONFIG).unwrap();
    assert_eq!(video.map(|v| (v.compression_ratio, v.cell)), Some((1, 28)));
}

#[test]
fn a_missing_ratio_of_an_unknown_version_is_refused() {
    for (config, why) in [
        (r#"{"model_type": "qwen2_vl"}"#, "qwen2_vl"),
        ("{", "not readable"),
    ] {
        let err = processor_with_config(GLIMMER_10_VIDEO, config).unwrap_err();
        assert!(
            err.contains("video_compression_ratio") && err.contains(why),
            "{config}: {err}"
        );
    }
    assert!(processor_from(GLIMMER_10_VIDEO).is_err());
    let other = GLIMMER_10_VIDEO.replace("MuseGlimmerVideoProcessor", "OtherVideoProcessor");
    let err = processor_with_config(&other, GLIMMER_10_CONFIG).unwrap_err();
    assert!(err.contains("OtherVideoProcessor"), "{err}");
}

#[test]
fn a_malformed_or_unsupported_ratio_is_refused_by_name() {
    for ratio in ["null", "\"4\"", "4.0", "-1", "0", "2", "16", "true"] {
        let processor = GLIMMER_10_VIDEO.replace(
            r#""fps": 2.0"#,
            &format!(r#""fps": 2.0, "video_compression_ratio": {ratio}"#),
        );
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("processor_config.json"), processor).unwrap();
        std::fs::write(dir.path().join("config.json"), GLIMMER_10_CONFIG).unwrap();
        assert!(!muse_glimmer_supports_video(dir.path()), "{ratio}");
        let reason = muse_glimmer_video_refusal(dir.path()).unwrap();
        assert!(
            reason.contains("video_compression_ratio") && reason.contains(ratio),
            "{ratio}: {reason}"
        );
    }
    // An oversized value is cut in the message.
    let huge = GLIMMER_10_VIDEO.replace(
        r#""fps": 2.0"#,
        &format!(
            r#""fps": 2.0, "video_compression_ratio": "{}""#,
            "x".repeat(100_000)
        ),
    );
    assert!(processor_from(&huge).unwrap_err().len() < 400);
    // A declared 1 is Glimmer 1.0's method spelled out.
    let one = GLIMMER_10_VIDEO.replace(
        r#""fps": 2.0"#,
        r#""fps": 2.0, "video_compression_ratio": 1"#,
    );
    assert_eq!(processor_from(&one).unwrap().unwrap(), glimmer_10());
}
