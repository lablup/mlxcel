// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use image::{ImageBuffer, Luma, Rgb, RgbImage, Rgba};
use serde_json::json;

use super::*;

fn preset(name: &str) -> DepthPro2Config {
    let (preset, decoder, cross) = match name {
        "S" => ("vit_small_patch16_dinov3", 64, vec![5, 7, 9, 11]),
        "H" => (
            "vit_huge_plus_patch16_dinov3",
            256,
            vec![11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31],
        ),
        _ => unreachable!(),
    };
    let taps = if name == "S" {
        vec![2, 5, 8, 11]
    } else {
        vec![7, 15, 23, 31]
    };
    DepthPro2Config {
        backbone_preset: preset.into(),
        reassembled_blocks: taps,
        cross_frame_blocks: cross,
        dim_decoder: decoder,
        fov: true,
        ..Default::default()
    }
}

fn normalized(rgb: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|c| (rgb[c] - IMAGENET_MEAN[c]) / IMAGENET_STD[c])
}

#[test]
fn preprocessing_scales_8_bit_and_keeps_floats() {
    let rgb = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([255, 0, 128])));
    let expected = normalized([1.0, 0.0, 128.0 / 255.0]);
    assert_eq!(preprocess(&[rgb]).unwrap(), expected);

    // Floats are taken as is, even outside [0, 1], as upstream does.
    let float = DynamicImage::ImageRgb32F(ImageBuffer::from_pixel(1, 1, Rgb([0.25, 1.5, -0.5])));
    assert_eq!(preprocess(&[float]).unwrap(), normalized([0.25, 1.5, -0.5]));

    // 16-bit images keep their full range.
    let deep = DynamicImage::ImageRgb16(ImageBuffer::from_pixel(1, 1, Rgb([65535, 0, 32768])));
    let values = preprocess(&[deep]).unwrap();
    let expected = normalized([1.0, 0.0, 32768.0 / 65535.0]);
    for (value, expected) in values.iter().zip(expected) {
        assert!((value - expected).abs() < 1e-6);
    }
}

#[test]
fn preprocessing_drops_alpha_and_expands_gray() {
    let rgba = DynamicImage::ImageRgba8(ImageBuffer::from_pixel(1, 1, Rgba([10, 20, 30, 0])));
    let rgb = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([10, 20, 30])));
    assert_eq!(preprocess(&[rgba]).unwrap(), preprocess(&[rgb]).unwrap());
    let gray = DynamicImage::ImageLuma8(ImageBuffer::from_pixel(1, 1, Luma([51])));
    let value = 51.0 / 255.0;
    assert_eq!(preprocess(&[gray]).unwrap(), normalized([value; 3]));
}

#[test]
fn preprocessing_concatenates_frames_and_rejects_non_finite_pixels() {
    let a = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 1, Rgb([0, 0, 0])));
    let b = DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 1, Rgb([255, 255, 255])));
    let values = preprocess(&[a, b]).unwrap();
    assert_eq!(values.len(), 2 * 2 * 3);
    assert_eq!(&values[6..9], &normalized([1.0; 3]));
    let nan = DynamicImage::ImageRgb32F(ImageBuffer::from_pixel(1, 1, Rgb([f32::NAN, 0.0, 0.0])));
    assert!(preprocess(&[nan]).is_err());
}

#[test]
fn every_frame_of_a_video_must_share_one_size() {
    let frame = |w, h| DynamicImage::ImageRgb8(RgbImage::new(w, h));
    assert_eq!(frame_size(&[frame(4, 3)]).unwrap(), (3, 4));
    assert_eq!(frame_size(&[frame(4, 3), frame(4, 3)]).unwrap(), (3, 4));
    let message = frame_size(&[frame(4, 3), frame(3, 4)])
        .unwrap_err()
        .to_string();
    assert!(message.contains("same shape"), "{message}");
    assert!(frame_size(&[]).is_err());
}

#[test]
fn metric_depth_divides_the_focal_length_by_width_times_inverse_depth() {
    let depth = metric_depth(&[0.5, 2.0, 0.0], 1200.0, 100);
    assert_eq!(depth[0], 1200.0 / (100.0 * 0.5));
    assert_eq!(depth[1], 1200.0 / (100.0 * 2.0));
    // Zero inverse depth is infinitely far.
    assert_eq!(depth[2], f32::INFINITY);
}

#[test]
fn working_set_budget_accepts_photos_and_short_clips() {
    let small = preset("S");
    let huge = preset("H");
    // Single images: the smallest input, a 1080p frame, a 4K frame and a
    // 12 MP phone photo in both orientations, with the focal pass.
    for size in [
        (1, 1),
        (1080, 1920),
        (2160, 3840),
        (3024, 4032),
        (4032, 3024),
    ] {
        check_budget(&small, 1, 1, 0, 1, size).unwrap();
    }
    check_budget(&huge, 1, 1, 0, 1, (1080, 1920)).unwrap();
    // The default 16-frame window at 1080p fits the S trunk.
    check_budget(&small, 32, 16, 0, 16, (1080, 1920)).unwrap();
    // Extreme aspect ratios pad one side only.
    check_budget(&small, 1, 1, 0, 1, (1, 10_000)).unwrap();
    check_budget(&small, 1, 1, 0, 1, (10_000, 1)).unwrap();
}

#[test]
fn working_set_budget_rejects_what_would_not_fit() {
    let huge = preset("H");
    // H+ with a 16-frame joint window at 1080p, a 4K still or a 12 MP still
    // is refused with advice instead of exhausting device memory.
    let message = check_budget(&huge, 16, 16, 0, 16, (1080, 1920))
        .unwrap_err()
        .to_string();
    assert!(message.contains("`window`"), "{message}");
    assert!(check_budget(&huge, 1, 1, 0, 1, (3024, 4032)).is_err());
    assert!(check_budget(&huge, 1, 1, 0, 1, (2160, 3840)).is_err());
    // Streaming keeps a ring of keys and values per cross-frame block.
    assert!(check_budget(&huge, 16, 1, 16, 16, (1080, 1920)).is_err());
    check_budget(&huge, 16, 1, 2, 2, (1080, 1920)).unwrap();
    // Too many frames for the host output.
    let message = check_budget(&preset("S"), 64, 1, 0, 0, (1080, 1920))
        .unwrap_err()
        .to_string();
    assert!(message.contains("--max-frames"), "{message}");
    // Sizes that overflow are errors, not panics.
    assert!(check_budget(&huge, usize::MAX, 1, 0, 0, (1080, 1920)).is_err());
    assert!(model_working_values(&huge, 1, 0, (usize::MAX / 2, 4)).is_err());
    assert!(focal_working_values(usize::MAX, (1080, 1920)).is_err());
}

#[test]
fn working_set_counts_the_trunk_and_the_decoder_as_separate_phases() {
    let small = preset("S");
    // At 12 MP the full-resolution head dominates: the estimate is the taps
    // plus the head, not the head plus the trunk's attention score blocks.
    let (height, width) = (3040, 4032);
    let tokens = (height / PATCH_SIZE) * (width / PATCH_SIZE) + PREFIX_TOKENS;
    let decode = 4 * tokens * 384 + height * width * (64 * 3 / 2 + 128);
    assert_eq!(
        model_working_values(&small, 1, 0, (3024, 4032)).unwrap(),
        decode
    );
    // At 480x640 the trunk with its score blocks dominates instead.
    let tokens = 30 * 40 + PREFIX_TOKENS;
    let trunk = tokens * 384 * (5 + 3 + 4 + 2) + 3 * MAX_SCORE_VALUES;
    assert_eq!(
        model_working_values(&small, 1, 0, (480, 640)).unwrap(),
        trunk
    );
    // The cache lives through both phases and is added to either.
    let cache = 2 * 4 * 3 * tokens * 384;
    assert_eq!(
        model_working_values(&small, 1, 3, (480, 640)).unwrap(),
        trunk + cache
    );
}

#[test]
fn working_set_budget_covers_the_focal_pass() {
    let small = preset("S");
    // Unbuffered streaming runs the model one frame at a time, but the focal
    // estimator sees the whole first window at once. 400 frames of 512x512
    // fit the model and its ring but not the estimator's batch.
    check_budget(&small, 400, 1, 400, 0, (512, 512)).unwrap();
    let message = check_budget(&small, 400, 1, 400, 400, (512, 512))
        .unwrap_err()
        .to_string();
    assert!(message.contains("400 frames"), "{message}");
    // No estimator, no focal pass; one frame is small.
    assert_eq!(focal_working_values(0, (3024, 4032)).unwrap(), 0);
    let one = focal_working_values(1, (3024, 4032)).unwrap();
    assert!(one > 3024 * 4032 * 3 && one < MAX_MODEL_WORKING_VALUES / 2);
    // Wide inputs are centre-cropped before the estimator's trunk.
    let wide = focal_working_values(1, (40, 128)).unwrap();
    let tokens = 2 * 2 + PREFIX_TOKENS;
    let trunk = tokens * 384 * (5 + 3 + 4 + 2) + 3 * MAX_SCORE_VALUES;
    assert_eq!(wide, 40 * 128 * 3 + 32 * 96 * 3 + trunk);
}

#[test]
fn working_set_grows_with_the_window_and_resolution() {
    let small = preset("S");
    let one = model_working_values(&small, 1, 0, (480, 640)).unwrap();
    let four = model_working_values(&small, 4, 0, (480, 640)).unwrap();
    let larger = model_working_values(&small, 1, 0, (960, 1280)).unwrap();
    let ring = model_working_values(&small, 1, 4, (480, 640)).unwrap();
    assert!(one < four && one < larger && one < ring);
}

#[test]
fn image_outputs_carry_focal_metadata_but_no_stream_settings() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let options = PredictOptions::parse(json!({}).as_object().unwrap()).unwrap();
    let focal = Focal {
        f_px: 100.0,
        angles: Some(vec![[60.0, 45.0]]),
    };
    let output = outputs(vec![vec![1.0, 0.5]], false, (1, 2), focal, &options, 1).unwrap();
    assert_eq!(mlxcel_core::array_shape(&output.tensors["depth"]), [1, 2]);
    assert_eq!(
        mlxcel_core::array_shape(&output.tensors["inverse_depth"]),
        [1, 2]
    );
    assert_eq!(
        mlxcel_core::utils::array_to_vec_f32(&output.tensors["depth"]),
        [50.0, 100.0]
    );
    assert_eq!(output.meta["focallength_px"], json!(100.0));
    assert_eq!(output.meta["focal_source"], json!("estimated"));
    assert_eq!(output.meta["fov_degrees"], json!([[60.0, 45.0]]));
    assert!(!output.meta.contains_key("mode"));
}

#[test]
fn video_outputs_record_the_stream_settings() {
    let options =
        PredictOptions::parse(json!({"window": 4, "overlap": 2}).as_object().unwrap()).unwrap();
    let focal = Focal {
        f_px: 10.0,
        angles: None,
    };
    let output = outputs(vec![vec![1.0], vec![2.0]], true, (1, 1), focal, &options, 2).unwrap();
    assert_eq!(
        mlxcel_core::array_shape(&output.tensors["depth"]),
        [2, 1, 1]
    );
    assert_eq!(output.meta["focal_source"], json!("f_px"));
    assert!(!output.meta.contains_key("fov_degrees"));
    assert_eq!(output.meta["mode"], json!("buffered"));
    assert_eq!(
        (
            output.meta["window"].clone(),
            output.meta["overlap"].clone()
        ),
        (json!(4), json!(2))
    );
    let nan = outputs(
        vec![vec![f32::NAN]],
        false,
        (1, 1),
        Focal {
            f_px: 1.0,
            angles: None,
        },
        &options,
        1,
    );
    assert!(nan.is_err());
}
