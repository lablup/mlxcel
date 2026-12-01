// Copyright 2025-2026 Lablup Inc.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn geometry(height: usize, width: usize) -> FocalGeometry {
    focal_geometry(height, width).unwrap()
}

#[test]
fn focal_length_uses_the_horizontal_angle_for_portrait_frames() {
    // [horizontal, vertical]; a 90 degree angle has tan(45) = 1.
    let angles = [[90.0, 60.0]];
    let portrait = focal_length_from_fov(&angles, 200, 100).unwrap();
    assert!((portrait - 50.0).abs() < 1e-4, "{portrait}");
    let landscape = focal_length_from_fov(&[[60.0, 90.0]], 100, 200).unwrap();
    assert!((landscape - 50.0).abs() < 1e-4, "{landscape}");
    // Square frames are not portrait, so they use the vertical angle.
    let square = focal_length_from_fov(&[[60.0, 90.0]], 100, 100).unwrap();
    assert!((square - 50.0).abs() < 1e-4, "{square}");
}

#[test]
fn focal_median_takes_the_lower_middle_frame_for_even_counts() {
    let frames =
        |vertical: &[f32]| -> Vec<[f32; 2]> { vertical.iter().map(|&v| [0.0, v]).collect() };
    let focal = |angle: f32| 0.5 * 100.0 / (angle * (std::f64::consts::PI / 360.0) as f32).tan();
    let even = focal_length_from_fov(&frames(&[80.0, 40.0, 20.0, 60.0]), 100, 200).unwrap();
    assert_eq!(even, focal(40.0));
    let odd = focal_length_from_fov(&frames(&[30.0, 10.0, 20.0]), 100, 200).unwrap();
    assert_eq!(odd, focal(20.0));
    let one = focal_length_from_fov(&frames(&[50.0]), 100, 200).unwrap();
    assert_eq!(one, focal(50.0));
    assert!(focal_length_from_fov(&[], 100, 200).is_err());
    assert!(focal_length_from_fov(&frames(&[f32::NAN]), 100, 200).is_err());
}

#[test]
fn focal_geometry_matches_upstream_resize_and_crop() {
    // 90x120: short side 64, sides round to 64 and 96, no crop.
    assert_eq!(
        geometry(90, 120),
        FocalGeometry {
            resize: (64, 96),
            crop: None
        }
    );
    // 40x128: 32x96 exceeds 1.7778:1, so the width is centre-cropped to 32.
    assert_eq!(
        geometry(40, 128),
        FocalGeometry {
            resize: (32, 96),
            crop: Some(((32, 32), (0, 32)))
        }
    );
    // Portrait crops the height.
    assert_eq!(
        geometry(128, 40),
        FocalGeometry {
            resize: (96, 32),
            crop: Some(((32, 32), (32, 0)))
        }
    );
    // A 4000x6000 photo goes to the 512 short-side cap.
    assert_eq!(
        geometry(4000, 6000),
        FocalGeometry {
            resize: (512, 768),
            crop: None
        }
    );
    // 16:9 at 1080p stays under the crop ratio.
    assert_eq!(geometry(1080, 1920).resize, (512, 896));
    assert_eq!(geometry(1080, 1920).crop, None);
}

#[test]
fn focal_geometry_rounds_ties_to_even_like_python() {
    // 80 / 32 = 2.5 rounds to 2 (64), not 3 (96).
    assert_eq!(geometry(64, 80).resize, (64, 64));
    // 112 / 32 = 3.5 rounds to 4 (128), which then exceeds 1.7778 * 64.
    assert_eq!(
        geometry(64, 112),
        FocalGeometry {
            resize: (64, 128),
            crop: Some(((64, 96), (0, 16)))
        }
    );
}

#[test]
fn focal_geometry_handles_tiny_and_extreme_frames() {
    assert_eq!(geometry(1, 1).resize, (32, 32));
    // Anything under 32 px is upsampled to the 32 px minimum short side.
    assert_eq!(geometry(31, 31).resize, (32, 32));
    // 1x10000 keeps its aspect through the resize, then crops to 32x32.
    let extreme = geometry(1, 10_000);
    assert_eq!(extreme.resize, (32, 320_000));
    assert_eq!(extreme.crop, Some(((32, 32), (0, 159_984))));
    assert!(focal_geometry(0, 10).is_err());
    assert!(focal_geometry(10, 0).is_err());
}

#[test]
fn sincos_positions_lay_out_sine_cosine_per_axis() {
    let values = sincos_positions(2, 2, 8).unwrap();
    assert_eq!(values.len(), 4 * 8);
    // Two frequencies, pi and pi * 2 ** 7; the first cell sits at (-0.25, -0.25).
    let pi = std::f32::consts::PI;
    let expected = [
        (-0.25 * pi).sin(),
        (-0.25 * pi * 128.0).sin(),
        (-0.25 * pi).cos(),
        (-0.25 * pi * 128.0).cos(),
    ];
    for (index, value) in expected.iter().enumerate() {
        assert!((values[index] - value).abs() < 1e-5);
        assert!((values[4 + index] - value).abs() < 1e-5);
    }
    // Normalized by the longer side: a 1x3 grid's row sits at y = 0.
    let row = sincos_positions(1, 3, 4).unwrap();
    assert_eq!(&row[..2], &[0.0, 1.0]);
    assert!(sincos_positions(2, 2, 6).is_err());
}
