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

//! Request-wide decoded-video budget and decode-time downscale (#3879).

use std::path::{Path, PathBuf};
use std::process::Command;

use super::*;
use crate::test_support::video_gate::{skip_or_fail_video_fixture, video_capability_available};

#[test]
fn scaled_frame_dims_keeps_aspect_and_never_upscales() {
    assert_eq!(scaled_frame_dims(1920, 1080, None), (1920, 1080));
    assert_eq!(scaled_frame_dims(64, 48, Some(448 * 448)), (64, 48));
    let (w, h) = scaled_frame_dims(1920, 1080, Some(448 * 448));
    assert!(u64::from(w) * u64::from(h) <= 448 * 448, "{w}x{h}");
    assert_eq!((w, h), (597, 336));
    // A one-pixel ceiling still yields a decodable frame.
    assert_eq!(scaled_frame_dims(1920, 1080, Some(1)), (1, 1));
    // Extreme aspect ratios keep the short edge at one pixel.
    let (w, h) = scaled_frame_dims(4096, 2, Some(100));
    assert!(u64::from(w) * u64::from(h) <= 100 && h >= 1, "{w}x{h}");
}

#[test]
fn frame_pixel_target_divides_a_clip_budget_over_aligned_frames() {
    assert_eq!(FramePixelTarget::NONE.max_frame_pixels(10), None);
    assert_eq!(
        FramePixelTarget::per_frame(1000).max_frame_pixels(10),
        Some(1000)
    );
    let clip = FramePixelTarget::per_clip(1200, 2);
    assert_eq!(clip.max_frame_pixels(3), Some(300), "3 frames pad to 4");
    assert_eq!(clip.max_frame_pixels(4), Some(300));
    assert_eq!(clip.max_frame_pixels(1), Some(600), "1 frame pads to 2");
    assert_eq!(
        FramePixelTarget::per_clip(1, 2).max_frame_pixels(8),
        Some(1)
    );
}

#[test]
fn budget_is_shared_across_clones_and_refuses_without_reserving() {
    let budget = VideoDecodeBudget::for_server_request(1000);
    let shared = budget.clone();
    assert_eq!(budget.reserve(Path::new("a.mp4"), 2, 10, 10).unwrap(), 800);
    let err = shared
        .reserve(Path::new("/srv/secret/b.mp4"), 1, 10, 10)
        .unwrap_err();
    assert_eq!(budget.used(), 800, "a refused clip reserves nothing");
    let message = err.to_string();
    assert!(
        message.starts_with(VIDEO_DECODE_BUDGET_EXCEEDED),
        "{message}"
    );
    assert!(message.contains("1200 bytes"), "{message}");
    assert!(message.contains("1000-byte limit"), "{message}");
    assert!(message.contains("1 frame(s) decoded at 10x10"), "{message}");
    assert!(message.contains(MAX_VIDEO_DECODE_BYTES_FLAG), "{message}");
    assert!(!message.contains("secret"), "no server path: {message}");

    // An overflowing request is refused, not wrapped.
    let err = budget
        .reserve(Path::new("huge.mp4"), usize::MAX, u32::MAX, u32::MAX)
        .unwrap_err();
    assert!(matches!(
        err,
        VideoError::DecodeBudgetExceeded {
            requested_bytes: u64::MAX,
            ..
        }
    ));
}

#[test]
fn decode_control_charges_the_scaled_size() {
    let budget = VideoDecodeBudget::new(usize::MAX, "hint");
    let control = DecodeControl::new(&budget, FramePixelTarget::per_frame(448 * 448));
    assert_eq!(
        control.plan(Path::new("x.mp4"), 3, 1920, 1080).unwrap(),
        (597, 336)
    );
    assert_eq!(budget.used(), 3 * 597 * 336 * 4);
    assert_eq!(
        DecodeControl::UNBOUNDED
            .plan(Path::new("x.mp4"), 3, 1920, 1080)
            .unwrap(),
        (1920, 1080)
    );
}

#[test]
fn frame_extraction_scales_after_selecting() {
    let args = frame_extraction_args("eq(n\\,0)", Some((597, 336)));
    assert_eq!(
        args.get(1).map(String::as_str),
        Some(
            "select='eq(n\\,0)',setpts=N/FRAME_RATE/TB,\
             scale=w='if(gte(iw\\,ih)\\,597\\,336)':h='if(gte(iw\\,ih)\\,336\\,597)':flags=area"
        ),
        "the scale filter must follow the selection so only kept frames are scaled"
    );
    assert_eq!(
        budget::scale_filter_size((1920, 1080), (1920, 1080)),
        None,
        "a frame that keeps its size adds no scale filter"
    );
}

/// Encode a 1 s, 4 fps `testsrc2` clip of `width x height`.
fn make_clip(width: u32, height: u32) -> Option<PathBuf> {
    let path = std::env::temp_dir().join(format!(
        "mlxcel-video-budget-{width}x{height}-{}.mp4",
        uuid::Uuid::new_v4()
    ));
    let ok = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "lavfi", "-i"])
        .arg(format!("testsrc2=size={width}x{height}:rate=4"))
        .args(["-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&path)
        .status()
        .is_ok_and(|status| status.success());
    ok.then_some(path)
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn a_1080p_clip_decodes_within_the_pixel_target_and_is_charged_scaled() {
    let name = "a_1080p_clip_decodes_within_the_pixel_target_and_is_charged_scaled";
    if !video_capability_available(name) {
        return;
    }
    let Some(path) = make_clip(1920, 1080) else {
        skip_or_fail_video_fixture(name, "could not create the 1920x1080 test video");
        return;
    };
    let source = VideoSource::from_path(path.clone());
    let limits = VideoLimits::default();
    let target = FramePixelTarget::per_frame(448 * 448);
    let (w, h) = scaled_frame_dims(1920, 1080, Some(448 * 448));
    let frames = 4usize;
    let scaled_bytes = frames * (w * h) as usize * DECODED_BYTES_PER_PIXEL;
    let source_bytes = frames * 1920 * 1080 * DECODED_BYTES_PER_PIXEL;
    let load = |budget: &VideoDecodeBudget| {
        load_video_source_sampled_controlled(
            &source,
            None,
            Some(frames),
            FrameSamplingPolicy::default(),
            &limits,
            DecodeControl::new(budget, target),
        )
    };

    // A budget sized for the scaled frames, far below the source-size cost,
    // admits the clip: the check uses the decoded size.
    let budget = VideoDecodeBudget::for_server_request(scaled_bytes);
    assert!(scaled_bytes < source_bytes / 10);
    let sampled = load(&budget).expect("the scaled clip fits its budget");
    assert_eq!(sampled.frames.len(), frames);
    for frame in &sampled.frames {
        assert_eq!((frame.width(), frame.height()), (w, h));
        assert!(u64::from(frame.width()) * u64::from(frame.height()) <= 448 * 448);
    }
    assert_eq!(budget.used(), scaled_bytes);

    // One byte less is refused before ffmpeg runs.
    let budget = VideoDecodeBudget::for_server_request(scaled_bytes - 1);
    let err = load(&budget)
        .map(|sampled| sampled.frames.len())
        .unwrap_err();
    assert!(
        matches!(err, VideoError::DecodeBudgetExceeded { width, height, .. } if (width, height) == (w, h)),
        "{err:?}"
    );

    let _ = std::fs::remove_file(&path);
}

/// Encode a 1 s clip of `width x height` tagged with a 90 degree display
/// rotation, so ffmpeg delivers `height x width` frames.
fn make_rotated_clip(width: u32, height: u32) -> Option<PathBuf> {
    let plain = make_clip(width, height)?;
    let rotated = plain.with_extension("rot.mp4");
    let ok = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-display_rotation", "90", "-i"])
        .arg(&plain)
        .args(["-c", "copy"])
        .arg(&rotated)
        .status()
        .is_ok_and(|status| status.success());
    let _ = std::fs::remove_file(&plain);
    ok.then_some(rotated)
}

#[test]
#[ignore = "needs ffmpeg 6.0+ on PATH; run `make verify-test-video`"]
fn a_rotated_clip_downscales_in_its_display_orientation() {
    let name = "a_rotated_clip_downscales_in_its_display_orientation";
    if !video_capability_available(name) {
        return;
    }
    let Some(path) = make_rotated_clip(1920, 1080) else {
        skip_or_fail_video_fixture(name, "could not create the rotated 1920x1080 test video");
        return;
    };
    let source = VideoSource::from_path(path.clone());
    let budget = VideoDecodeBudget::for_server_request(usize::MAX);
    let sampled = load_video_source_sampled_controlled(
        &source,
        None,
        Some(2),
        FrameSamplingPolicy::default(),
        &VideoLimits::default(),
        DecodeControl::new(&budget, FramePixelTarget::per_frame(448 * 448)),
    )
    .expect("the rotated clip decodes");
    // The probe reports the coded 1920x1080; the frames arrive portrait and
    // must keep that aspect instead of being squashed to 597x336.
    for frame in &sampled.frames {
        assert_eq!((frame.width(), frame.height()), (336, 597));
    }
    assert_eq!(budget.used(), 2 * 597 * 336 * DECODED_BYTES_PER_PIXEL);
    let _ = std::fs::remove_file(&path);
}

fn png_bytes(image: &DynamicImage) -> Vec<u8> {
    let mut bytes = Vec::new();
    image
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("encode a test PNG");
    bytes
}

fn extract_message(result: Result<Vec<DynamicImage>, VideoError>) -> String {
    match result {
        Err(VideoError::Extract { message, .. }) => message,
        other => panic!("expected an Extract error, got {other:?}"),
    }
}

#[test]
fn the_png_reader_refuses_frames_beyond_the_plan() {
    let frame = png_bytes(&DynamicImage::new_rgb8(4, 4));
    let stream = [frame.clone(), frame].concat();
    let path = Path::new("/synthetic/extra.png");
    let message = extract_message(split_png_stream(stream.as_slice(), path, 1, 1 << 20, 16));
    assert!(message.contains("more than the 1 planned"), "{message}");
    assert_eq!(
        split_png_stream(stream.as_slice(), path, 2, 1 << 20, 16)
            .expect("two planned frames are accepted")
            .len(),
        2
    );
}

#[test]
fn the_png_reader_refuses_a_frame_larger_than_planned() {
    let stream = png_bytes(&DynamicImage::new_rgb8(8, 8));
    let path = Path::new("/synthetic/large.png");
    let message = extract_message(split_png_stream(stream.as_slice(), path, 1, 1 << 20, 63));
    assert!(message.contains("8x8 frame"), "{message}");
    assert_eq!(
        png_frame_dimensions(&stream),
        Some((8, 8)),
        "the header is read without decoding"
    );
    assert_eq!(
        split_png_stream(stream.as_slice(), path, 1, 1 << 20, 64)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn the_png_reader_narrows_16_bit_frames_to_the_charged_bytes() {
    let path = Path::new("/synthetic/deep.png");
    for (deep, alpha) in [
        (DynamicImage::new_rgb16(4, 4), false),
        (DynamicImage::new_rgba16(4, 4), true),
    ] {
        let frames = split_png_stream(png_bytes(&deep).as_slice(), path, 1, 1 << 20, 16).unwrap();
        let color = frames[0].color();
        assert!(usize::from(color.bytes_per_pixel()) <= DECODED_BYTES_PER_PIXEL);
        assert_eq!(color.has_alpha(), alpha);
    }
}

#[test]
fn frame_extraction_decodes_the_probed_stream() {
    let args = frame_extraction_args("eq(n\\,0)", None);
    let map_at = args
        .iter()
        .position(|arg| arg == "-map")
        .expect("extraction must pin the stream it decodes");
    assert_eq!(args.get(map_at + 1).map(String::as_str), Some("0:v:0"));
}

fn ffmpeg_ok(args: &[&str], output: &Path) -> bool {
    Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error"])
        .args(args)
        .arg(output)
        .status()
        .is_ok_and(|status| status.success())
}

/// A container whose probed first stream is tiny but whose default stream is
/// large must decode the tiny stream: the probe caps and the budget were
/// computed for it.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn a_larger_default_stream_is_not_decoded_in_place_of_the_probed_one() {
    let name = "a_larger_default_stream_is_not_decoded_in_place_of_the_probed_one";
    if !video_capability_available(name) {
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "mlxcel-video-budget-two-streams-{}.mp4",
        uuid::Uuid::new_v4()
    ));
    let built = ffmpeg_ok(
        &[
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x32:rate=4",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=512x512:rate=4",
            "-t",
            "1",
            "-map",
            "0:v",
            "-map",
            "1:v",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-disposition:v:0",
            "0",
            "-disposition:v:1",
            "default",
        ],
        &path,
    );
    if !built {
        skip_or_fail_video_fixture(name, "could not create the two-stream test video");
        return;
    }
    let source = VideoSource::from_path(path.clone());
    let frames = 2usize;
    let budget = VideoDecodeBudget::for_server_request(frames * 32 * 32 * DECODED_BYTES_PER_PIXEL);
    let sampled = load_video_source_sampled_controlled(
        &source,
        None,
        Some(frames),
        FrameSamplingPolicy::default(),
        &VideoLimits::default(),
        DecodeControl::new(&budget, FramePixelTarget::NONE),
    )
    .expect("the probed stream fits its budget");
    for frame in &sampled.frames {
        assert_eq!((frame.width(), frame.height()), (32, 32));
    }
    let _ = std::fs::remove_file(&path);
}

/// A resolution change mid-stream re-initializes ffmpeg's filter graph, which
/// restarts `select`'s frame counter and emits the planned indices again. The
/// extra frames must be refused, not appended past the charged count.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn a_mid_stream_resolution_change_cannot_return_extra_frames() {
    let name = "a_mid_stream_resolution_change_cannot_return_extra_frames";
    if !video_capability_available(name) {
        return;
    }
    let stem = std::env::temp_dir().join(format!(
        "mlxcel-video-budget-reinit-{}",
        uuid::Uuid::new_v4()
    ));
    let parts = [stem.with_extension("a.ts"), stem.with_extension("b.ts")];
    let joined = stem.with_extension("ts");
    let encode = |size: &str, out: &Path| {
        ffmpeg_ok(
            &[
                "-f",
                "lavfi",
                "-i",
                &format!("testsrc2=size={size}:rate=4"),
                "-t",
                "2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ],
            out,
        )
    };
    let built = encode("32x32", &parts[0])
        && encode("256x256", &parts[1])
        && std::fs::read(&parts[0])
            .and_then(|a| Ok([a, std::fs::read(&parts[1])?].concat()))
            .and_then(|bytes| std::fs::write(&joined, bytes))
            .is_ok();
    if !built {
        skip_or_fail_video_fixture(name, "could not create the concatenated test video");
        return;
    }
    let source = VideoSource::from_path(joined.clone());
    match extract_frames_single_pass(&source, &[0, 3], &VideoLimits::default(), (32, 32), None) {
        Ok(frames) => {
            assert!(frames.len() <= 2, "{} frames for 2 planned", frames.len());
            for frame in &frames {
                assert!(frame.width() * frame.height() <= 32 * 32);
            }
        }
        Err(VideoError::Extract { message, .. }) => {
            assert!(
                message.contains("planned"),
                "unexpected extraction error: {message}"
            );
        }
        Err(other) => panic!("unexpected error: {other:?}"),
    }
    for path in parts.iter().chain([&joined]) {
        let _ = std::fs::remove_file(path);
    }
}
