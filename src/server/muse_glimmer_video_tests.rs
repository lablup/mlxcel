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

//! Muse Glimmer video decode: one request budget for every clip, the
//! decode-time downscale keeps the clip's frame size, and decoded frames move
//! into their pairs (issue #4131).
//!
//! The ffmpeg test is `#[ignore]` for the reason `multimodal::video_tests`
//! documents. Run it with
//! `MLXCEL_TEST_VIDEO=1 cargo test --lib server::muse_glimmer_video -- --include-ignored`.

use std::path::{Path, PathBuf};

use image::{DynamicImage, RgbImage};

use super::*;
use crate::multimodal::video::{VIDEO_DECODE_BUDGET_EXCEEDED, VideoSource};
use crate::test_support::video_gate::{skip_or_fail_video_fixture, video_capability_available};

fn processor() -> MuseGlimmerVideoProcessor {
    MuseGlimmerVideoProcessor {
        fps: 2.0,
        num_frames: 600,
        max_frame_tokens: 256,
        compression_ratio: 4,
        cell: 56,
        patch_size: 14,
        image_max_tokens: 1024,
    }
}

/// Glimmer 1.0: no compression, 28-pixel cells, 144 tokens per pair.
fn processor_1_0() -> MuseGlimmerVideoProcessor {
    MuseGlimmerVideoProcessor {
        num_frames: 96,
        max_frame_tokens: 144,
        compression_ratio: 1,
        cell: 28,
        image_max_tokens: 4096,
        ..processor()
    }
}

fn frame(value: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, image::Rgb([value; 3])))
}

fn pair(first: usize, second: usize) -> MuseGlimmerVideoPair {
    MuseGlimmerVideoPair {
        first,
        second,
        timestamp: format!("Time: {first}s"),
    }
}

#[test]
fn pixel_target_sits_above_the_largest_pair_frame() {
    let processor = processor();
    let ceiling = (processor.max_pair_tokens() * processor.cell * processor.cell) as u64;
    let Some(target) = muse_glimmer_pixel_target(&processor).max_frame_pixels(600) else {
        panic!("Glimmer must set a per-frame pixel target");
    };
    assert!(target >= ceiling, "target {target} below ceiling {ceiling}");
}

#[test]
fn downscaled_frames_keep_the_clip_frame_size() {
    let processor = processor();
    let geometry = MuseGlimmerGeometry(&processor);
    let budget = VideoDecodeBudget::for_server_request(usize::MAX);
    let control =
        DecodeControl::new(&budget, muse_glimmer_pixel_target(&processor)).with_geometry(&geometry);
    for (width, height) in [
        (3840, 2160),
        (4096, 4096),
        (4095, 17),
        (2160, 3840),
        (1920, 1080),
    ] {
        let (w, h) = control.decoded_dims(600, width, height);
        assert!(u64::from(w) * u64::from(h) <= u64::from(width) * u64::from(height));
        assert_eq!(
            processor.frame_size(h, w),
            processor.frame_size(height, width),
            "{width}x{height} decoded at {w}x{h} changed the pair frame size"
        );
    }
    // A 4K source decodes well below its 8.3 Mpx.
    let (w, h) = control.decoded_dims(600, 3840, 2160);
    assert!(u64::from(w) * u64::from(h) < 3840 * 2160 / 2, "{w}x{h}");
}

/// 1.0's smaller frames put its decode target at 0.23 Mpx, so ordinary clips
/// are downscaled while decoding and must still land on their own grid.
#[test]
fn downscaled_1_0_frames_keep_the_clip_frame_size() {
    let processor = processor_1_0();
    let geometry = MuseGlimmerGeometry(&processor);
    let budget = VideoDecodeBudget::for_server_request(usize::MAX);
    let target = muse_glimmer_pixel_target(&processor);
    let ceiling = (144 * 28 * 28) as u64;
    assert!(target.max_frame_pixels(96).is_some_and(|px| px >= ceiling));
    let control = DecodeControl::new(&budget, target).with_geometry(&geometry);
    for (width, height) in [
        (640, 360),
        (640, 480),
        (1280, 720),
        (1920, 1080),
        (1080, 1920),
        (3840, 2160),
        (4095, 17),
    ] {
        let (w, h) = control.decoded_dims(96, width, height);
        assert_eq!(
            processor.frame_size(h, w),
            processor.frame_size(height, width),
            "{width}x{height} decoded at {w}x{h} changed the pair frame size"
        );
    }
}

#[test]
fn assemble_pairs_moves_frames_and_refuses_a_short_decode() {
    let frames = vec![frame(0), frame(1), frame(2), frame(3)];
    let pairs = assemble_pairs(frames, &[0, 3, 6, 9], &[pair(0, 3), pair(6, 9)])
        .expect("every sampled frame decoded");
    let firsts: Vec<u8> = pairs
        .iter()
        .flat_map(|(a, b, _)| [a.to_rgb8()[(0, 0)][0], b.to_rgb8()[(0, 0)][0]])
        .collect();
    assert_eq!(firsts, vec![0, 1, 2, 3]);
    assert_eq!(pairs[1].2, "Time: 6s");

    // A one-frame clip samples [0, 0]: the frame fills both slots.
    let single = assemble_pairs(vec![frame(7)], &[0], &[pair(0, 0)]).expect("one frame, one pair");
    assert_eq!(single.len(), 1);

    // The probe promised frame 9, but the decoder stopped after frame 6.
    let short = assemble_pairs(
        vec![frame(0), frame(1), frame(2)],
        &[0, 3, 6],
        &[pair(0, 3), pair(6, 9)],
    );
    let Err(err) = short else {
        panic!("a short decode must be refused");
    };
    assert!(err.to_string().contains("ended before frame 9"), "{err}");
    assert!(assemble_pairs(vec![frame(0)], &[0, 3], &[pair(0, 3)]).is_err());
}

const CLIP_W: u32 = 64;
const CLIP_H: u32 = 48;

/// A 3 s, 10 fps clip: 30 frames, so Glimmer samples `min(600, 30, 3 * 2)` = 6.
fn synthetic_clip(test_name: &str) -> Option<(PathBuf, PathBuf)> {
    if !video_capability_available(test_name) {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("mlxcel-glimmer-video-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).ok()?;
    let clip = dir.join("clip.mp4");
    let ok = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!("testsrc2=size={CLIP_W}x{CLIP_H}:rate=10"))
        .args(["-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&clip)
        .status()
        .is_ok_and(|status| status.success());
    if !ok {
        let _ = std::fs::remove_dir_all(&dir);
        skip_or_fail_video_fixture(test_name, "ffmpeg could not encode the libx264 clip");
        return None;
    }
    Some((dir, clip))
}

fn resolved(clip: &Path) -> ResolvedVideo {
    ResolvedVideo {
        source: VideoSource::from_path(clip.to_path_buf()).into(),
        fps: None,
        temp_guard: None,
    }
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn every_clip_of_a_request_charges_one_budget() {
    let name = "every_clip_of_a_request_charges_one_budget";
    let Some((dir, clip)) = synthetic_clip(name) else {
        return;
    };
    let processor = processor();
    let per_clip = 6 * (CLIP_W * CLIP_H) as usize * 4;

    let one = VideoDecodeBudget::for_server_request(per_clip);
    let decoded = decode_muse_glimmer_videos(&processor, &[resolved(&clip)], &one)
        .expect("one clip fits its budget");
    assert_eq!(decoded[0].pairs.len(), 3);

    let budget = VideoDecodeBudget::for_server_request(per_clip * 2 - 1);
    let result =
        decode_muse_glimmer_videos(&processor, &[resolved(&clip), resolved(&clip)], &budget);
    let _ = std::fs::remove_dir_all(&dir);
    let Err(err) = result else {
        panic!("two clips over the request budget decoded");
    };
    assert!(
        err.to_string().contains(VIDEO_DECODE_BUDGET_EXCEEDED),
        "{err}"
    );
    assert_eq!(budget.used(), per_clip, "the refused clip reserves nothing");
}
