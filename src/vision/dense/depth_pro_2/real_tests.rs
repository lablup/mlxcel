// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

//! Opt-in parity against mlx-vlm on the published checkpoints.
//!
//! `MLXCEL_TEST_DEPTH_PRO_2_ROOT` names a directory holding the pinned
//! checkpoints listed in `tests/fixtures/depth_pro_2/README.md`. The inputs are
//! crops of the DAVIS frames already used by Video Depth Anything, and the
//! references are mlx-vlm's float32 CPU outputs on the same crops.

use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbImage};
use safetensors::{Dtype, SafeTensors};
use serde_json::{Map, Value, json};

use super::*;
use crate::vision::dense::{DenseInput, DenseOutput};

const REFERENCE: &str = "tests/fixtures/depth_pro_2/reference.safetensors";
const FRAMES: &str = "tests/fixtures/video_depth_anything/davis_40_frames.safetensors";

fn fixture(path: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap()
}

fn checkpoint(name: &str) -> PathBuf {
    let root = std::env::var_os("MLXCEL_TEST_DEPTH_PRO_2_ROOT")
        .expect("set MLXCEL_TEST_DEPTH_PRO_2_ROOT to the pinned Depth Pro 2 checkpoints");
    let path = PathBuf::from(root).join(name);
    assert!(path.is_dir(), "missing checkpoint {}", path.display());
    path
}

/// DAVIS `car-turn` frames cropped to `rows` x `columns`.
fn frames(
    count: usize,
    rows: std::ops::Range<usize>,
    columns: std::ops::Range<usize>,
) -> Vec<DynamicImage> {
    let bytes = fixture(FRAMES);
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let tensor = tensors.tensor("frames_nhwc_u8").unwrap();
    assert_eq!(tensor.shape(), [40, 96, 128, 3]);
    let data = tensor.data();
    (0..count)
        .map(|frame| {
            let mut crop = Vec::with_capacity(rows.len() * columns.len() * 3);
            for row in rows.clone() {
                let start = ((frame * 96 + row) * 128 + columns.start) * 3;
                crop.extend_from_slice(&data[start..start + columns.len() * 3]);
            }
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(columns.len() as u32, rows.len() as u32, crop).unwrap(),
            )
        })
        .collect()
}

/// The still image: frame 0, 90x120, a multiple of 32 on neither side.
fn still() -> DenseInput {
    DenseInput::Image(frames(1, 0..90, 0..120).remove(0))
}

/// The clip: frames 0-5, 40x128, wide enough that the focal input is cropped.
fn clip() -> DenseInput {
    DenseInput::Video {
        frames: frames(6, 28..68, 0..128),
        fps: 12.0,
    }
}

/// `image` with rows and columns swapped, as NumPy's `transpose(1, 0, 2)`.
fn transposed(image: DynamicImage) -> DenseInput {
    let rgb = image.to_rgb8();
    DenseInput::Image(DynamicImage::ImageRgb8(RgbImage::from_fn(
        rgb.height(),
        rgb.width(),
        |x, y| *rgb.get_pixel(y, x),
    )))
}

fn reference(key: &str) -> Vec<f32> {
    let bytes = fixture(REFERENCE);
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let tensor = tensors
        .tensor(key)
        .unwrap_or_else(|_| panic!("reference {key}"));
    assert_eq!(tensor.dtype(), Dtype::F32);
    tensor
        .data()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn relative_rms(actual: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let (error, norm) = actual
        .iter()
        .zip(expected)
        .fold((0.0f64, 0.0f64), |(e, n), (&a, &b)| {
            let delta = f64::from(a) - f64::from(b);
            (e + delta * delta, n + f64::from(b) * f64::from(b))
        });
    (error / norm.max(f64::MIN_POSITIVE)).sqrt()
}

fn predict(path: &Path, input: &DenseInput, opts: Value) -> DenseOutput {
    let predictor = DepthPro2Predictor::load(path).unwrap();
    let opts: Map<String, Value> = opts.as_object().unwrap().clone();
    predictor.predict(input, &opts).unwrap()
}

fn tensor(output: &DenseOutput, name: &str) -> Vec<f32> {
    mlxcel_core::utils::array_to_vec_f32(&output.tensors[name])
}

fn focal(output: &DenseOutput) -> f32 {
    output.meta["focallength_px"].as_f64().unwrap() as f32
}

/// Inverse depth, focal length and metric depth against one reference case.
fn assert_case(output: &DenseOutput, case: &str, frames: usize, tolerance: f64) {
    let inverse = tensor(output, "inverse_depth");
    let expected = reference(&format!("{case}.inverse_depth"));
    let plane = expected.len() / frames;
    for frame in 0..frames {
        let range = frame * plane..(frame + 1) * plane;
        let rms = relative_rms(&inverse[range.clone()], &expected[range]);
        eprintln!("{case} frame {frame} inverse depth relative RMS {rms:.3e}");
        assert!(
            rms < tolerance,
            "{case} frame {frame}: {rms} >= {tolerance}"
        );
    }
    let expected_focal = reference(&format!("{case}.focallength_px"))[0];
    let relative =
        (f64::from(focal(output)) - f64::from(expected_focal)).abs() / f64::from(expected_focal);
    eprintln!(
        "{case} focal {} vs {expected_focal}: relative {relative:.3e}",
        focal(output)
    );
    assert!(relative < 1e-3, "{case} focal relative error {relative}");
    let width = output.tensors["depth"]
        .as_ref()
        .map(mlxcel_core::array_shape)
        .unwrap();
    let width = *width.last().unwrap() as usize;
    assert_eq!(
        tensor(output, "depth"),
        metric_depth(&inverse, focal(output), width)
    );
}

#[test]
fn metric_depth_reproduces_the_upstream_formula() {
    // Upstream's own depth for the reference image, zero inverse depth
    // (infinite depth) included, from its own inverse depth and focal length.
    let inverse = reference("s.image.inverse_depth");
    let focal = reference("s.image.focallength_px")[0];
    let expected = reference("s.image.depth");
    assert!(inverse.contains(&0.0));
    let depth = metric_depth(&inverse, focal, 120);
    assert_eq!(depth.len(), expected.len());
    for (actual, expected) in depth.iter().zip(&expected) {
        assert!(
            actual == expected || (actual - expected).abs() <= 1e-6 * expected.abs(),
            "{actual} vs {expected}"
        );
    }
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn small_image_matches_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let output = predict(
        &checkpoint("DepthPro2-S"),
        &still(),
        json!({"task": "depth"}),
    );
    assert_eq!(
        mlxcel_core::array_shape(&output.tensors["depth"]),
        [90, 120]
    );
    assert_case(&output, "s.image", 1, 1e-4);
    assert_eq!(output.meta["focal_source"], json!("estimated"));
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn small_portrait_stills_match_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // W < H: the focal length comes from the horizontal angle (index 0, the
    // one upstream's crop restoration scales by the width ratio). The tall
    // still is also centre-cropped vertically before the estimator, so its
    // vertical angle is restored.
    let path = checkpoint("DepthPro2-S");
    for (case, input, shape) in [
        (
            "s.portrait",
            transposed(frames(1, 0..90, 0..120).remove(0)),
            [120, 90],
        ),
        (
            "s.portrait_tall",
            transposed(frames(1, 28..68, 0..128).remove(0)),
            [128, 40],
        ),
    ] {
        let output = predict(&path, &input, json!({}));
        assert_eq!(mlxcel_core::array_shape(&output.tensors["depth"]), shape);
        assert_case(&output, case, 1, 1e-4);
        let angles: Vec<f32> = output.meta["fov_degrees"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        let expected = reference(&format!("{case}.fov_degrees"));
        assert_eq!(angles.len(), expected.len());
        for (actual, expected) in angles.iter().zip(&expected) {
            let relative = (actual - expected).abs() / expected.abs();
            eprintln!("{case} angle {actual} vs {expected}: relative {relative:.3e}");
            assert!(relative < 1e-3, "{case}: angle {actual} vs {expected}");
        }
    }
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn small_buffered_clip_matches_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let opts = json!({"task": "depth", "window": 4, "overlap": 2});
    let output = predict(&checkpoint("DepthPro2-S"), &clip(), opts);
    assert_eq!(
        mlxcel_core::array_shape(&output.tensors["depth"]),
        [6, 40, 128]
    );
    assert_case(&output, "s.clip_buffered", 6, 1e-3);
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn small_unbuffered_clip_matches_mlx_vlm() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let opts = json!({"task": "depth", "window": 4, "mode": "unbuffered"});
    let output = predict(&checkpoint("DepthPro2-S"), &clip(), opts);
    assert_case(&output, "s.clip_unbuffered", 6, 1e-3);
    assert_eq!(output.meta["mode"], json!("unbuffered"));
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn given_focal_length_skips_the_estimator() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let output = predict(&checkpoint("DepthPro2-S"), &still(), json!({"f_px": 1200}));
    assert_eq!(focal(&output), 1200.0);
    assert_eq!(output.meta["focal_source"], json!("f_px"));
    let inverse = tensor(&output, "inverse_depth");
    assert!(relative_rms(&inverse, &reference("s.image.inverse_depth")) < 1e-4);
    assert_eq!(
        tensor(&output, "depth"),
        metric_depth(&inverse, 1200.0, 120)
    );
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn every_preset_matches_its_image_reference() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (name, case) in [
        ("DepthPro2-B", "b.image"),
        ("DepthPro2-L", "l.image"),
        ("DepthPro2-H", "h.image"),
    ] {
        let output = predict(&checkpoint(name), &still(), json!({}));
        assert_case(&output, case, 1, 1e-4);
    }
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT"]
fn pytorch_layout_checkpoint_with_standalone_focal_matches_the_conversion() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    // apple/DepthPro2-S stores PyTorch kernels and no focal estimator.
    let apple = checkpoint("apple-DepthPro2-S");
    let predictor = DepthPro2Predictor::load(&apple).unwrap();
    let message = predictor
        .predict(&still(), &Map::new())
        .err()
        .map(|error| error.to_string())
        .unwrap();
    assert!(
        message.contains("focal_checkpoint") && message.contains("f_px"),
        "{message}"
    );
    let focal_dir = checkpoint("DepthPro2-focal");
    let opts = json!({"focal_checkpoint": focal_dir.to_str().unwrap()});
    let output = predict(&apple, &still(), opts);
    assert_case(&output, "s.image", 1, 1e-4);
}

/// DAVIS frame 0 resized to `height` x `width`, repeated `frames` times.
fn resized(frames: usize, height: u32, width: u32) -> DenseInput {
    let frame = self::frames(1, 0..96, 0..128).remove(0);
    let frame = frame.resize_exact(width, height, image::imageops::FilterType::Triangle);
    if frames == 1 {
        DenseInput::Image(frame)
    } else {
        DenseInput::Video {
            frames: vec![frame; frames],
            fps: 12.0,
        }
    }
}

#[test]
#[ignore = "requires MLXCEL_TEST_DEPTH_PRO_2_ROOT; prints the measured device peak"]
fn working_set_estimate_bounds_the_measured_peak() {
    // `PRESET:FRAMESxHEIGHTxWIDTH` (resized DAVIS frames) or `PRESET:fixture.png`,
    // comma separated; the focal estimator runs as in a default prediction.
    let cases = std::env::var("MLXCEL_TEST_DEPTH_PRO_2_PEAK_CASES")
        .unwrap_or_else(|_| "S:1x480x640,S:1x1080x1920,S:4x480x640,H:1x480x640".into());
    for case in cases.split(',') {
        let (preset, spec) = case.split_once(':').unwrap();
        let (input, frames, size) = if spec.ends_with(".png") {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures")
                .join(spec);
            let image = image::open(path).unwrap();
            let size = (image.height() as usize, image.width() as usize);
            (DenseInput::Image(image), 1, size)
        } else {
            let dims: Vec<usize> = spec
                .split('x')
                .map(|value| value.parse().unwrap())
                .collect();
            (
                resized(dims[0], dims[1] as u32, dims[2] as u32),
                dims[0],
                (dims[1], dims[2]),
            )
        };
        let path = checkpoint(&format!("DepthPro2-{preset}"));
        let config: DepthPro2Config =
            crate::vision::dense::registry::read_checkpoint_config(&path).unwrap();
        let predictor = DepthPro2Predictor::load(&path).unwrap();
        let opts = json!({"window": frames, "overlap": 0});
        // The focal pass over the same frames runs first, as in `infer`.
        let estimate = model_working_values(&config, frames, 0, size)
            .unwrap()
            .max(focal_working_values(frames, size).unwrap());
        let mut seconds = Vec::new();
        let mut peak = 0;
        // The first run also materializes the lazily loaded weights, so only
        // the later runs measure the prediction's own working set.
        for run in 0..3 {
            mlxcel_core::clear_memory_cache();
            let base = mlxcel_core::get_active_memory();
            mlxcel_core::reset_peak_memory();
            let started = std::time::Instant::now();
            let output = predictor
                .predict(&input, opts.as_object().unwrap())
                .unwrap();
            seconds.push(started.elapsed().as_secs_f64());
            drop(output);
            if run > 0 {
                peak = peak.max(mlxcel_core::get_peak_memory().saturating_sub(base));
            }
        }
        let ratio = peak as f64 / (estimate as f64 * 4.0);
        eprintln!(
            "peak {preset} {spec}: measured {:.3} GiB, estimate {:.3} GiB, ratio {ratio:.3}, seconds {seconds:.3?}",
            peak as f64 / f64::from(1u32 << 30),
            estimate as f64 * 4.0 / f64::from(1u32 << 30)
        );
        assert!(
            ratio <= 1.0,
            "{case}: the estimate is below the measured peak"
        );
        drop(predictor);
        mlxcel_core::clear_memory_cache();
    }
}
