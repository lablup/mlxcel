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

//! Every server family's video decode honors the request budget (#3879).
//!
//! The decode tests shell out to ffmpeg, so they are `#[ignore]` for the
//! reason `multimodal::video_tests` documents: an early return on a host
//! without ffmpeg would count as a pass. Run them with
//! `MLXCEL_TEST_VIDEO=1 cargo test --lib server::video_decode -- --include-ignored`.

use std::path::{Path, PathBuf};

use super::*;
use crate::multimodal::video::{
    MAX_VIDEO_DECODE_BYTES_FLAG, VIDEO_DECODE_BUDGET_EXCEEDED, VideoSource,
};
use crate::test_support::video_gate::{skip_or_fail_video_fixture, video_capability_available};
use crate::vision::processors::lfm3_vl::Lfm3VlVideoConfig;

const CLIP_W: u32 = 64;
const CLIP_H: u32 = 48;

/// Bytes of one decoded frame of the synthetic clip.
const ONE_FRAME: usize = (CLIP_W * CLIP_H) as usize * 4;

/// Encode a 3 s, 10 fps `testsrc2` clip into a fresh temp directory.
fn synthetic_clip(test_name: &str) -> Option<(PathBuf, PathBuf)> {
    if !video_capability_available(test_name) {
        return None;
    }
    let dir = std::env::temp_dir().join(format!("mlxcel-video-budget-{}", uuid::Uuid::new_v4()));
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
        fps: Some(2.0),
        temp_guard: None,
    }
}

/// Below one decoded frame, so every family's first clip is refused.
fn tight_budget() -> VideoDecodeBudget {
    VideoDecodeBudget::for_server_request(ONE_FRAME - 1)
}

fn ample_budget() -> VideoDecodeBudget {
    VideoDecodeBudget::for_server_request(1 << 30)
}

#[track_caller]
fn assert_budget_refusal<T>(result: Result<T>) {
    let Err(err) = result else {
        panic!("the budget is below one frame, yet the clip decoded");
    };
    let message = err.to_string();
    assert!(message.contains(VIDEO_DECODE_BUDGET_EXCEEDED), "{message}");
    assert!(message.contains(MAX_VIDEO_DECODE_BYTES_FLAG), "{message}");
    assert!(
        message.contains(&format!("{}-byte limit", ONE_FRAME - 1)),
        "{message}"
    );
}

fn lfm3_processor() -> Lfm3VlProcessor {
    Lfm3VlProcessor::new(16, 2, 2, 4096, 1_048_576, Lfm3VlVideoConfig::default())
}

/// Run `body` against a fresh clip, cleaning the directory afterwards.
fn with_clip(test_name: &str, body: impl FnOnce(&[ResolvedVideo])) {
    let Some((dir, clip)) = synthetic_clip(test_name) else {
        return;
    };
    let videos = [resolved(&clip)];
    body(&videos);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn glm5_next_video_path_honors_the_budget() {
    with_clip("glm5_next_video_path_honors_the_budget", |videos| {
        let processor = Glm5NextProcessor::default();
        let knobs = VideoFrameKnobs::default();
        assert_budget_refusal(decode_glm5_next_clips(
            &processor,
            videos,
            knobs,
            &tight_budget(),
        ));
        // `--video-num-frames` takes the shared sampler; it is budgeted too.
        let exact = VideoFrameKnobs {
            num_frames: Some(4),
            min_frames: None,
        };
        assert_budget_refusal(decode_glm5_next_clips(
            &processor,
            videos,
            exact,
            &tight_budget(),
        ));
        let budget = ample_budget();
        let clips = decode_glm5_next_clips(&processor, videos, knobs, &budget).unwrap();
        assert_eq!(budget.used(), clips[0].frames.len() * ONE_FRAME);
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn kimi_vl_video_path_honors_the_budget() {
    with_clip("kimi_vl_video_path_honors_the_budget", |videos| {
        let processor = KimiVLProcessor::default_config();
        let knobs = VideoFrameKnobs::default();
        assert_budget_refusal(decode_kimi_vl_videos(
            &processor,
            videos,
            knobs,
            &tight_budget(),
        ));
        let budget = ample_budget();
        let clips = decode_kimi_vl_videos(&processor, videos, knobs, &budget).unwrap();
        assert_eq!(budget.used(), clips[0].len() * ONE_FRAME);
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn qwen_vl_video_path_honors_the_budget() {
    with_clip("qwen_vl_video_path_honors_the_budget", |videos| {
        let processor = Qwen2VLProcessor::new(14, 2, 2);
        let knobs = VideoFrameKnobs::default();
        assert_budget_refusal(decode_qwen_vl_videos(
            &processor,
            videos,
            knobs,
            &tight_budget(),
        ));
        let budget = ample_budget();
        let clips = decode_qwen_vl_videos(&processor, videos, knobs, &budget).unwrap();
        assert_eq!(budget.used(), clips[0].frames.len() * ONE_FRAME);
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn lfm3_vl_video_path_honors_the_budget() {
    with_clip("lfm3_vl_video_path_honors_the_budget", |videos| {
        let processor = lfm3_processor();
        let knobs = VideoFrameKnobs::default();
        assert_budget_refusal(decode_lfm3_clips(
            &processor,
            videos,
            knobs,
            &tight_budget(),
            "LFM3-VL",
        ));
        let budget = ample_budget();
        let clips = decode_lfm3_clips(&processor, videos, knobs, &budget, "LFM3-VL").unwrap();
        assert_eq!(budget.used(), clips[0].frames.len() * ONE_FRAME);
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn lfm3_omni_video_path_honors_the_budget() {
    // LFM3-Omni decodes through its inner LFM3-VL processor (`omni.processor.vl()`).
    with_clip("lfm3_omni_video_path_honors_the_budget", |videos| {
        let processor = lfm3_processor();
        let exact = VideoFrameKnobs {
            num_frames: Some(4),
            min_frames: None,
        };
        let result = decode_lfm3_clips(&processor, videos, exact, &tight_budget(), "LFM3-Omni");
        let message = format!("{:?}", result.as_ref().map(|clips| clips.len()));
        assert!(message.contains("LFM3-Omni"), "{message}");
        assert_budget_refusal(result);
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn gemma4_video_path_honors_the_budget() {
    // The Gemma 4 VLM arm clamps the knobs to its processor cap, then decodes
    // at source size through `decode_request_videos`.
    with_clip("gemma4_video_path_honors_the_budget", |videos| {
        let knobs = VideoFrameKnobs::default().clamped_to_processor_cap(32);
        assert_budget_refusal(decode_request_videos(
            videos,
            knobs,
            &tight_budget(),
            FramePixelTarget::NONE,
        ));
    });
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH"]
fn decode_request_videos_charges_one_budget_for_every_clip() {
    // Gemma 4 Unified (with and without audio) and LLaVA OneVision decode
    // through this helper. Each clip fits on its own; the pair does not.
    with_clip(
        "decode_request_videos_charges_one_budget_for_every_clip",
        |videos| {
            let knobs = VideoFrameKnobs {
                num_frames: Some(4),
                min_frames: None,
            };
            let per_clip = 4 * ONE_FRAME;
            let one = VideoDecodeBudget::for_server_request(per_clip);
            decode_request_videos(videos, knobs, &one, FramePixelTarget::NONE)
                .expect("one clip fits");

            let path = videos[0].source.canonical_path();
            let two = [resolved(path), resolved(path)];
            let budget = VideoDecodeBudget::for_server_request(per_clip * 2 - 1);
            assert_budget_refusal_at(
                decode_request_videos(&two, knobs, &budget, FramePixelTarget::NONE),
                per_clip * 2 - 1,
            );
            assert_eq!(budget.used(), per_clip, "the refused clip reserves nothing");
        },
    );
}

#[track_caller]
fn assert_budget_refusal_at<T>(result: Result<T>, allowed: usize) {
    let Err(err) = result else {
        panic!("over budget, yet the clips decoded");
    };
    let message = err.to_string();
    assert!(message.contains(VIDEO_DECODE_BUDGET_EXCEEDED), "{message}");
    assert!(
        message.contains(&format!("{allowed}-byte limit")),
        "{message}"
    );
    assert!(message.contains(MAX_VIDEO_DECODE_BYTES_FLAG), "{message}");
}

#[test]
fn family_pixel_targets_sit_above_each_processor_ceiling() {
    // Kimi-VL: 4096 patches of 14x14, doubled.
    assert_eq!(
        kimi_vl_pixel_target(&KimiVLProcessor::default_config()).max_frame_pixels(8),
        Some(2 * 4096 * 14 * 14)
    );
    // GLM-5 Next: 240000 tokens of 2 * 28 * 28 pixels over the aligned
    // frames, doubled. 2048 frames is the checkpoint's `max_frames`.
    let glm = glm5_next_pixel_target(&Glm5NextProcessor::default());
    assert_eq!(glm.max_frame_pixels(2048), Some(2 * 240_000 * 1568 / 2048));
    assert_eq!(glm.max_frame_pixels(3), Some(2 * 240_000 * 1568 / 4));
    // LFM3: the video `max_pixels` over the temporally aligned frames, doubled.
    let lfm3 = lfm3_pixel_target(&lfm3_processor());
    assert_eq!(
        lfm3.max_frame_pixels(10),
        Some(2 * Lfm3VlVideoConfig::default().max_pixels as u64 / 10)
    );
}

/// Source sizes the layout tests sweep: common landscape and portrait
/// resolutions plus off-ratio sizes near rounding boundaries.
const LAYOUT_SIZES: &[(u32, u32)] = &[
    (1920, 1080),
    (1080, 1920),
    (3840, 2160),
    (2160, 3840),
    (2560, 1440),
    (1280, 720),
    (1631, 1835),
    (957, 2099),
    (826, 1864),
    (761, 2143),
    (4096, 4096),
];

#[track_caller]
fn assert_downscale_keeps_layout(
    name: &str,
    geometry: &dyn FrameGeometry,
    target: FramePixelTarget,
) {
    let budget = ample_budget();
    for frames in [4usize, 33, 257, 2048] {
        for &(w, h) in LAYOUT_SIZES {
            let control = DecodeControl::new(&budget, target).with_geometry(geometry);
            let (dw, dh) = control.decoded_dims(frames, w, h);
            assert!(dw <= w && dh <= h, "{name} upscaled {w}x{h} to {dw}x{dh}");
            for (sw, sh, cw, ch) in [(w, h, dw, dh), (h, w, dh, dw)] {
                assert_eq!(
                    geometry.layout(frames, sw, sh),
                    geometry.layout(frames, cw, ch),
                    "{name}: {frames} frames of {sw}x{sh} decoded at {cw}x{ch} change the layout"
                );
            }
        }
    }
}

#[test]
fn downscaled_frames_keep_every_family_layout() {
    let kimi = KimiVLProcessor::default_config();
    assert_downscale_keeps_layout(
        "Kimi-VL",
        &KimiVlGeometry(&kimi),
        kimi_vl_pixel_target(&kimi),
    );
    for qwen in [
        Qwen2VLProcessor::new(14, 2, 2),
        Qwen2VLProcessor::new(14, 2, 2).with_pixel_bounds(3136, 1_003_520),
    ] {
        assert_downscale_keeps_layout(
            "Qwen-VL",
            &QwenVlGeometry(&qwen),
            qwen_vl_pixel_target(&qwen),
        );
    }
    let glm = Glm5NextProcessor::default();
    assert_downscale_keeps_layout(
        "GLM-5 Next",
        &Glm5NextGeometry(&glm),
        glm5_next_pixel_target(&glm),
    );
    let lfm3 = lfm3_processor();
    assert_downscale_keeps_layout("LFM3", &Lfm3Geometry(&lfm3), lfm3_pixel_target(&lfm3));
}

#[test]
fn kimi_vl_1080p_downscale_keeps_the_moonvit_grid() {
    // The plain 2x-ceiling area target lands 1920x1080 at 1689x950, which
    // MoonViT crops to 43x24 merged blocks instead of the source's 42x24.
    let kimi = KimiVLProcessor::default_config();
    let target = kimi_vl_pixel_target(&kimi);
    let budget = ample_budget();
    let naive = DecodeControl::new(&budget, target).decoded_dims(8, 1920, 1080);
    assert_eq!(naive, (1689, 950));
    assert_ne!(
        kimi.cropped_size(1689, 950),
        kimi.cropped_size(1920, 1080),
        "the area target alone moves the grid"
    );
    let geometry = KimiVlGeometry(&kimi);
    let (w, h) = DecodeControl::new(&budget, target)
        .with_geometry(&geometry)
        .decoded_dims(8, 1920, 1080);
    assert!(w < 1920 && h < 1080, "1080p still downscales: {w}x{h}");
    assert_eq!(kimi.cropped_size(w as usize, h as usize), (1176, 672));
    assert_eq!(kimi.cropped_size(1920, 1080), (1176, 672));
}
