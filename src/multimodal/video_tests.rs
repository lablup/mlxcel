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

use std::path::Path;
use std::process::Command;

use super::*;
use crate::test_support::video_gate::{skip_or_fail_video_fixture, video_capability_available};

// Every test below that shells out to ffmpeg carries
//
//     #[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
//
// rather than inspecting PATH and returning early. Stable libtest counts an
// early return as a pass, so before #1172 a host with no ffmpeg reported
// `34 passed; 0 failed` while a host with ffmpeg reported `31 passed;
// 3 failed`, and the broken host was the one that looked healthy. `#[ignore]`
// is resolved at compile time and is the only skip that reaches the summary
// line. The `video_capability_available` gate then makes the opt-in run fail
// loudly when `MLXCEL_TEST_VIDEO=1` is set but ffmpeg is missing, so the
// exercising run cannot silently degrade back into a no-op either.

// ─── Extension detection ─────────────────────────────────────────────────────

#[test]
fn is_video_file_recognises_common_extensions() {
    assert!(is_video_file(Path::new("clip.mp4")));
    assert!(is_video_file(Path::new("clip.MP4")));
    assert!(is_video_file(Path::new("/data/clip.mov")));
    assert!(is_video_file(Path::new("/data/clip.webm")));
    assert!(is_video_file(Path::new("/data/clip.mkv")));
    assert!(is_video_file(Path::new("/data/clip.avi")));
    assert!(is_video_file(Path::new("/data/clip.m4v")));
}

#[test]
fn is_video_file_rejects_images_and_other_files() {
    assert!(!is_video_file(Path::new("photo.jpg")));
    assert!(!is_video_file(Path::new("photo.png")));
    assert!(!is_video_file(Path::new("photo.webp")));
    assert!(!is_video_file(Path::new("notes.txt")));
    assert!(!is_video_file(Path::new("/data/clip")));
    assert!(!is_video_file(Path::new("/data/")));
}

#[test]
fn pair_adjacent_frames_spacing_and_adjacency() {
    let plan = pair_adjacent_frame_indices(10, 4).unwrap();
    assert_eq!(plan.anchors, vec![0, 3, 5, 8]);
    assert_eq!(plan.pairs, vec![[0, 1], [3, 4], [5, 6], [8, 9]]);

    let odd = pair_adjacent_frame_indices(3, 16).unwrap();
    assert_eq!(odd.anchors, vec![0, 2]);
    assert_eq!(odd.pairs, vec![[0, 1], [2, 2]]);

    let minimum = pair_adjacent_frame_indices(10, 1).unwrap();
    assert_eq!(minimum.anchors, vec![0, 8]);
    assert_eq!(minimum.pairs, vec![[0, 1], [8, 9]]);

    let single = pair_adjacent_frame_indices(1, 16).unwrap();
    assert_eq!(single.pairs, vec![[0, 0], [0, 0]]);
}

#[test]
fn inkling_pair_budget_is_request_wide_but_clip_local() {
    let budgets = allocate_inkling_pair_budgets(&[5, 8, 3], 10).unwrap();
    assert_eq!(budgets, vec![4, 3, 3]);
    assert_eq!(budgets.iter().sum::<usize>(), 10);

    let clips = [
        pair_adjacent_frame_indices(12, budgets[0]).unwrap(),
        pair_adjacent_frame_indices(20, budgets[1]).unwrap(),
        pair_adjacent_frame_indices(8, budgets[2]).unwrap(),
    ];
    assert!(clips.iter().all(|clip| {
        clip.pairs
            .iter()
            .all(|pair| pair[1] == pair[0] + 1 || pair[0] == pair[1])
    }));

    let too_many =
        allocate_inkling_pair_budgets(&[2; INKLING_MAX_VIDEO_CLIPS + 1], 16).unwrap_err();
    assert!(too_many.to_string().contains("at most 8 clips"));
}

#[test]
fn inkling_decode_budget_caps_pixel_bytes_before_decode() {
    let at_cap = inkling_decoded_pixel_bytes(4096, 4096, 8).unwrap();
    assert_eq!(at_cap, INKLING_MAX_DECODED_PIXEL_BYTES);
    let over_cap = inkling_decoded_pixel_bytes(4096, 4096, 9).unwrap();
    assert!(over_cap > INKLING_MAX_DECODED_PIXEL_BYTES);
    assert_eq!(INKLING_MAX_DECODED_FRAMES, 32);

    assert_eq!(
        validate_decoded_video_budget(
            Path::new("dense.mp4"),
            4096,
            4096,
            8,
            DEFAULT_MAX_DECODED_VIDEO_BYTES,
        )
        .unwrap(),
        DEFAULT_MAX_DECODED_VIDEO_BYTES
    );
    let error = validate_decoded_video_budget(
        Path::new("dense.mp4"),
        4096,
        4096,
        9,
        DEFAULT_MAX_DECODED_VIDEO_BYTES,
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("reduce --max-frames or --target-fps"),
        "{error}"
    );
}

#[test]
fn inkling_timestamps_use_actual_source_indices_after_sampling_cap() {
    let source_fps = 30.0;
    let sampled_count = 768;
    let sampled_source_indices = uniform_indices(18_000, sampled_count);
    let plan = pair_adjacent_frame_indices(sampled_count, 4).unwrap();
    let final_anchor = *plan.anchors.last().unwrap();
    let final_source_index = sampled_source_indices[*plan.pairs.last().unwrap().first().unwrap()];
    let actual_seconds = final_source_index as f64 / source_fps;
    let requested_fps_seconds = final_anchor as f64 / 2.0;
    assert!((599.0..600.0).contains(&actual_seconds));
    assert!(actual_seconds - requested_fps_seconds > 200.0);
}

#[test]
fn timestamped_pair_messages_layout() {
    let parts = timestamped_pair_messages("Describe the motion.", &[0.0, 1.5]);
    assert_eq!(
        parts,
        vec![
            InklingVideoPromptPart::Text(
                "Here is a video as a sequence of frames in chronological order.".into(),
            ),
            InklingVideoPromptPart::Text("frame at t=0.0s:".into()),
            InklingVideoPromptPart::Image,
            InklingVideoPromptPart::Text("frame at t=1.5s:".into()),
            InklingVideoPromptPart::Image,
            InklingVideoPromptPart::Text("Describe the motion.".into()),
        ]
    );
}

// ─── smart_nframes ───────────────────────────────────────────────────────────

#[test]
fn smart_nframes_uniform_default_fps_two() {
    // 240 frames at 30 fps with target fps 2.0 => 240/30*2 = 16 frames.
    let n = smart_nframes(240, 30.0, Some(2.0), None).unwrap();
    assert_eq!(n, 16);
    assert!(n.is_multiple_of(FRAME_FACTOR));
}

#[test]
fn smart_nframes_clamps_to_min_frames() {
    // Very short video at low fps: clamp upward to FPS_MIN_FRAMES = 4.
    let n = smart_nframes(8, 30.0, Some(0.1), None).unwrap();
    assert_eq!(n, FPS_MIN_FRAMES);
}

#[test]
fn smart_nframes_clamps_to_max_frames() {
    // Long video at very high target fps: clamp to FPS_MAX_FRAMES = 768
    // when total_frames >= 768.
    let n = smart_nframes(10_000, 30.0, Some(60.0), None).unwrap();
    assert_eq!(n, FPS_MAX_FRAMES);
}

#[test]
fn smart_nframes_policy_rejects_instead_of_clamping_when_requested() {
    let err = smart_nframes_with_policy(
        10_000,
        30.0,
        Some(60.0),
        None,
        FrameSamplingPolicy {
            min_frames: FPS_MIN_FRAMES,
            max_frames: FPS_MAX_FRAMES,
            frame_factor: FRAME_FACTOR,
            reject_over_max: true,
            keep_all_without_target_fps: false,
        },
    )
    .unwrap_err();

    assert!(matches!(
        err,
        VideoError::SampledFramesTooMany {
            requested_frames: 10_000,
            max_frames: FPS_MAX_FRAMES,
        }
    ));
}

#[test]
fn smart_nframes_policy_uses_caller_frame_factor_for_minimum() {
    let err = smart_nframes_with_policy(
        3,
        30.0,
        Some(2.0),
        None,
        FrameSamplingPolicy {
            min_frames: 4,
            max_frames: 16,
            frame_factor: 4,
            reject_over_max: true,
            keep_all_without_target_fps: false,
        },
    )
    .unwrap_err();

    assert!(
        err.to_string().contains("need at least 4"),
        "error must use the policy frame factor, got: {err}"
    );
}

#[test]
fn smart_nframes_policy_can_keep_all_frames_without_an_fps_target() {
    let policy = FrameSamplingPolicy {
        min_frames: 1,
        max_frames: 32,
        frame_factor: 1,
        reject_over_max: false,
        keep_all_without_target_fps: true,
    };
    assert_eq!(
        smart_nframes_with_policy(3, 6.0, None, None, policy).unwrap(),
        3
    );
    assert_eq!(
        smart_nframes_with_policy(48, 6.0, None, None, policy).unwrap(),
        32
    );
    assert_eq!(
        smart_nframes_with_policy(48, 6.0, Some(2.0), None, policy).unwrap(),
        16
    );
}

// ─── VideoFrameKnobs (#2399) ────────────────────────────────────────────────

#[test]
fn video_frame_knobs_default_keep_the_historical_policy() {
    // `None`/`None` must be byte-identical to a plain `load_video_source`
    // call, so an unflagged server behaves exactly as before #2399.
    let knobs = VideoFrameKnobs::default();
    assert_eq!(
        knobs,
        VideoFrameKnobs {
            num_frames: None,
            min_frames: None
        }
    );
    assert_eq!(knobs.sampling_policy(), FrameSamplingPolicy::default());
    assert_eq!(
        knobs.apply_to(FrameSamplingPolicy::default()),
        FrameSamplingPolicy::default()
    );
}

#[test]
fn video_frame_knobs_min_frames_raises_the_sampling_policy_floor() {
    let knobs = VideoFrameKnobs {
        num_frames: None,
        min_frames: Some(12),
    };
    assert_eq!(knobs.sampling_policy().min_frames, 12);
    // Everything else stays at the historical Gemma/Kimi default.
    assert_eq!(
        knobs.sampling_policy(),
        FrameSamplingPolicy {
            min_frames: 12,
            ..FrameSamplingPolicy::default()
        }
    );
}

#[test]
fn video_frame_knobs_min_frames_never_lowers_a_checkpoint_floor() {
    // Qwen-VL derives its policy from `processor_config.json`; a knob below
    // that checkpoint's own minimum must not shrink it, or a checkpoint that
    // requires more frames would be handed fewer than it can encode.
    let checkpoint = FrameSamplingPolicy {
        min_frames: 8,
        max_frames: 64,
        frame_factor: 2,
        reject_over_max: true,
        keep_all_without_target_fps: false,
    };
    let lowered = VideoFrameKnobs {
        num_frames: None,
        min_frames: Some(4),
    }
    .apply_to(checkpoint);
    assert_eq!(lowered, checkpoint);

    let raised = VideoFrameKnobs {
        num_frames: None,
        min_frames: Some(16),
    }
    .apply_to(checkpoint);
    assert_eq!(raised.min_frames, 16);
    // The checkpoint's own bounds and flags survive the overlay.
    assert_eq!(raised.max_frames, 64);
    assert_eq!(raised.frame_factor, 2);
    assert!(raised.reject_over_max);
}

#[test]
fn video_frame_knobs_num_frames_rounds_to_the_frame_factor() {
    // `--video-num-frames` is an exact count, but it still has to be a
    // multiple of the frame factor or the patchifier's pooling breaks.
    let knobs = VideoFrameKnobs {
        num_frames: Some(7),
        min_frames: None,
    };
    let policy = knobs.sampling_policy();
    assert_eq!(
        smart_nframes_with_policy(40, 30.0, None, knobs.num_frames, policy).unwrap(),
        8
    );
}

#[test]
fn video_frame_knobs_num_frames_wins_over_the_fps_target() {
    // Both knobs can be set at once: the exact count replaces fps sampling
    // and the floor still applies to the resolution.
    let knobs = VideoFrameKnobs {
        num_frames: Some(16),
        min_frames: Some(4),
    };
    let policy = knobs.sampling_policy();
    assert_eq!(
        smart_nframes_with_policy(300, 30.0, Some(60.0), knobs.num_frames, policy).unwrap(),
        16
    );
}

#[test]
fn video_frame_knobs_min_frames_raises_the_fps_sampling_floor() {
    // 300 frames at 30 fps is a 10 s clip, so 1 fps asks for 10 frames. The
    // `--video-min-frames 16` floor raises that to 16 before the max-frames
    // cap is applied, which is the whole point of the flag: a slow fps target
    // on a short clip must not collapse to a handful of frames.
    assert_eq!(
        smart_nframes_with_policy(300, 30.0, Some(1.0), None, FrameSamplingPolicy::default())
            .unwrap(),
        10
    );
    let knobs = VideoFrameKnobs {
        num_frames: None,
        min_frames: Some(16),
    };
    let policy = knobs.sampling_policy();
    assert_eq!(policy.min_frames, 16);
    assert_eq!(
        smart_nframes_with_policy(300, 30.0, Some(1.0), None, policy).unwrap(),
        16
    );
}

#[test]
fn video_frame_knobs_num_frames_stays_exact_above_the_min_frames_floor() {
    // `--video-num-frames` is an exact count: the floor shapes fps sampling
    // only, so an explicit 8 with `--video-min-frames 16` decodes 8 rather
    // than silently inflating the count the caller pinned.
    let knobs = VideoFrameKnobs {
        num_frames: Some(8),
        min_frames: Some(16),
    };
    let policy = knobs.sampling_policy();
    assert_eq!(
        smart_nframes_with_policy(300, 30.0, None, knobs.num_frames, policy).unwrap(),
        8
    );
    // Drop the exact count and the same clip resolves to the floor instead.
    assert_eq!(
        smart_nframes_with_policy(300, 30.0, Some(1.0), None, policy).unwrap(),
        16
    );
}

#[test]
fn video_frame_knobs_num_frames_out_of_range_errors_before_decoding() {
    // `--video-num-frames` is validated inside `smart_nframes_with_policy`,
    // which every decode path calls before it touches ffmpeg. That is what
    // lets `load_video_source_frames_fallback` report an out-of-range count as
    // `VideoError::Extract` against the caller's canonical path (and the HTTP
    // layer map it to a 400) instead of spending the decode first (#2399).
    let case = |requested: usize| {
        let knobs = VideoFrameKnobs {
            num_frames: Some(requested),
            min_frames: None,
        };
        smart_nframes_with_policy(300, 30.0, None, knobs.num_frames, knobs.sampling_policy())
    };

    // Zero rounds to zero, which is below the frame factor.
    let err = case(0).expect_err("a zero frame count must be refused");
    assert!(
        matches!(err, VideoError::Extract { .. }),
        "expected VideoError::Extract, got {err:?}"
    );
    assert!(
        err.to_string().contains("out of range"),
        "the message must name the range, got {err}"
    );

    // A count above the clip's own frame total is equally out of range, so a
    // caller can never be handed a padded or duplicated sample. (301 would
    // round half to even down to 300, which fits, as in the reference.)
    let err = case(303).expect_err("an over-long frame count must be refused");
    assert!(
        matches!(err, VideoError::Extract { .. }),
        "expected VideoError::Extract, got {err:?}"
    );
    assert!(
        err.to_string().contains("out of range"),
        "the message must name the range, got {err}"
    );
}

#[test]
fn video_frame_knobs_clamped_to_a_processor_cap_keeps_min_frames() {
    // The Gemma 4 VLM processor takes no target count, so `process_videos`
    // resamples whatever it is handed down to its own `video_num_frames`. A
    // larger `--video-num-frames` therefore has to be clamped before decode,
    // and the floor must survive the clamp so `--video-min-frames` still
    // reaches the sampler (#2399).
    let knobs = VideoFrameKnobs {
        num_frames: Some(64),
        min_frames: Some(8),
    };
    assert_eq!(
        knobs.clamped_to_processor_cap(32),
        VideoFrameKnobs {
            num_frames: Some(32),
            min_frames: Some(8)
        }
    );
    // At or below the cap nothing changes, so a caller can detect a clamp by
    // comparing `num_frames` before and after.
    assert_eq!(knobs.clamped_to_processor_cap(64), knobs);
    assert_eq!(knobs.clamped_to_processor_cap(128), knobs);
    // An unflagged request stays unflagged: the clamp must not turn `None`
    // into a sampled count the caller never asked for.
    assert_eq!(
        VideoFrameKnobs::default().clamped_to_processor_cap(32),
        VideoFrameKnobs::default()
    );
}

#[test]
fn keep_all_policy_uses_a_consecutive_prefix_above_the_cap() {
    let total = 100;
    let kept = 64;
    let policy = FrameSamplingPolicy {
        min_frames: 1,
        max_frames: kept,
        frame_factor: 1,
        reject_over_max: false,
        keep_all_without_target_fps: true,
    };
    let consecutive = frame_indices_with_policy(total, kept, None, policy);
    assert_eq!(consecutive, (0..64).collect::<Vec<_>>());
    assert_ne!(consecutive, uniform_indices(total, kept));
    assert_eq!(
        frame_indices_with_policy(total, kept, Some(12.0), policy),
        uniform_indices(total, kept)
    );
}

#[test]
fn smart_nframes_clamps_to_total_frames() {
    // Total frames < FPS_MAX_FRAMES — output cannot exceed total.
    let n = smart_nframes(20, 30.0, Some(100.0), None).unwrap();
    assert_eq!(n, 20);
}

#[test]
fn smart_nframes_explicit_nframes_rounds_to_factor() {
    // Caller supplies an odd target — round to the nearest even.
    let n = smart_nframes(40, 30.0, None, Some(7)).unwrap();
    assert_eq!(n, 8);
}

#[test]
fn smart_nframes_explicit_nframes_breaks_ties_to_even_like_python_round() {
    // mlx-vlm `_round(n) = round(n / frame_factor) * frame_factor` with
    // Python's half-to-even `round`: 5 / 2 = 2.5 -> 2, 9 / 2 = 4.5 -> 4.
    assert_eq!(smart_nframes(40, 30.0, None, Some(5)).unwrap(), 4);
    assert_eq!(smart_nframes(40, 30.0, None, Some(9)).unwrap(), 8);
    // Odd ties round up under both rules: 3 / 2 = 1.5 -> 2.
    assert_eq!(smart_nframes(40, 30.0, None, Some(3)).unwrap(), 4);
    // A 5-frame clip asked for all 5 frames samples 4, as the reference does,
    // instead of rounding to 6 and rejecting the request.
    assert_eq!(smart_nframes(5, 30.0, None, Some(5)).unwrap(), 4);
}

#[test]
fn smart_nframes_explicit_nframes_out_of_range_errors() {
    // Caller asks for more frames than exist.
    assert!(smart_nframes(10, 30.0, None, Some(20)).is_err());
}

#[test]
fn smart_nframes_total_below_factor_errors() {
    assert!(smart_nframes(1, 30.0, Some(2.0), None).is_err());
}

#[test]
fn smart_nframes_invalid_target_fps_errors() {
    assert!(smart_nframes(40, 30.0, Some(0.0), None).is_err());
    assert!(smart_nframes(40, 30.0, Some(-1.0), None).is_err());
}

#[test]
fn smart_nframes_handles_zero_video_fps_gracefully() {
    // ffprobe occasionally reports 0 fps for streams with metadata gaps.
    // The fallback path should still produce a sensible frame count
    // (treats fps as 1.0 internally).
    let n = smart_nframes(60, 0.0, Some(2.0), None).unwrap();
    assert!(n >= FRAME_FACTOR);
    assert!(n <= 60);
    assert!(n.is_multiple_of(FRAME_FACTOR));
}

// ─── load_video error paths (no ffmpeg needed) ───────────────────────────────

#[test]
fn load_video_missing_file_errors() {
    let path = Path::new("/non/existent/video.mp4");
    let err = load_video(path, Some(2.0), None).unwrap_err();
    match err {
        VideoError::FileNotFound(p) => assert_eq!(p, path),
        VideoError::FfmpegMissing => {
            // On systems without ffmpeg the missing-binary error wins
            // — acceptable for this graceful-degradation contract.
        }
        other => panic!("expected FileNotFound or FfmpegMissing, got {other:?}"),
    }
}

#[test]
fn load_video_without_ffmpeg_returns_clear_error() {
    // This test exercises the graceful-degradation path that fires when
    // `ffmpeg` is not on PATH. We can only assert the precise error
    // shape on systems where ffmpeg is genuinely missing.
    if ffmpeg_available() {
        return;
    }
    let path = Path::new("/tmp/does-not-exist.mp4");
    let err = load_video(path, None, None).unwrap_err();
    // `matches!` alone is an expression, not a check. Written bare it
    // evaluated to a discarded `bool` and asserted nothing, so this test could
    // not have failed on any host.
    assert!(
        matches!(err, VideoError::FfmpegMissing),
        "expected FfmpegMissing on a host without ffmpeg, got {err:?}"
    );
}

// ─── PNG stream splitter unit test ───────────────────────────────────────────

#[test]
fn find_subsequence_locates_needle() {
    let haystack = b"hello world IEND goodbye";
    let needle = b"IEND";
    assert_eq!(find_subsequence(haystack, needle), Some(12));
}

#[test]
fn find_subsequence_returns_none_when_absent() {
    let haystack = b"hello world";
    let needle = b"IEND";
    assert_eq!(find_subsequence(haystack, needle), None);
}

#[test]
fn find_subsequence_handles_empty_needle() {
    let haystack = b"hello";
    assert_eq!(find_subsequence(haystack, b""), Some(0));
}

// ─── TempFile drop guard ─────────────────────────────────────────────────────

#[test]
fn temp_file_drop_removes_file() {
    let path = std::env::temp_dir().join("mlxcel-test-tempfile-drop.tmp");
    std::fs::write(&path, b"test content").expect("write temp file");
    assert!(path.exists(), "file should exist before drop");

    let guard = TempFile::new(path.clone());
    drop(guard);

    assert!(!path.exists(), "file should be removed after TempFile drop");
}

#[test]
fn temp_file_drop_survives_nonexistent_file() {
    // TempFile::drop should not panic when the file has already been removed.
    let path = std::env::temp_dir().join("mlxcel-test-tempfile-missing.tmp");
    // Deliberately do NOT create the file.
    let guard = TempFile::new(path.clone());
    drop(guard); // Must not panic.
    assert!(!path.exists());
}

#[test]
fn temp_file_drop_on_panic_cleanup() {
    let path = std::env::temp_dir().join("mlxcel-test-tempfile-panic.tmp");
    std::fs::write(&path, b"should be deleted").expect("write temp file");
    assert!(path.exists(), "file should exist before panic");

    // Clone the path so we can check it after the catch_unwind.
    let path_clone = path.clone();

    let result = std::panic::catch_unwind(move || {
        let _guard = TempFile::new(path.clone());
        panic!("simulated panic to test TempFile cleanup");
    });

    // The catch_unwind should have caught the panic.
    assert!(result.is_err(), "catch_unwind should have caught the panic");

    // The TempFile guard should have fired Drop during unwinding.
    assert!(
        !path_clone.exists(),
        "TempFile should have cleaned up the file even after a panic"
    );
}

// ─── PrivateTempDir (issue #1766) ────────────────────────────────────────────

#[test]
fn private_temp_dir_keeps_files_inside_and_refuses_overwrites() {
    let dir = PrivateTempDir::create("mlxcel-test-private-dir").expect("create private dir");
    let root = dir.path().to_path_buf();
    assert_ne!(root, std::env::temp_dir(), "a fresh directory, not TMPDIR");

    let written = dir.write_file("frame.png", b"bytes").expect("plain name");
    assert_eq!(written.parent(), Some(root.as_path()));
    assert_eq!(std::fs::read(&written).unwrap(), b"bytes");

    // A name that is not a plain file name would place the file somewhere
    // else, and an existing entry is never reused or truncated.
    for name in [
        "../escape.png",
        "nested/frame.png",
        "/abs.png",
        "..",
        ".",
        "",
    ] {
        let err = dir
            .write_file(name, b"x")
            .expect_err("only plain file names are accepted");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{name:?}");
    }
    let err = dir
        .write_file("frame.png", b"other")
        .expect_err("an existing file is not overwritten");
    assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&written).unwrap(), b"bytes");

    drop(dir);
    assert!(
        !root.exists(),
        "the directory and its files go with the guard"
    );
}

#[test]
fn private_temp_dir_refuses_a_prefix_that_is_not_a_plain_name() {
    // The prefix becomes the leading part of the directory's own name. A
    // separator or `..` in it would create the directory somewhere other than
    // directly under the temp directory, such as inside a directory another
    // local user made in a shared `/tmp`.
    for prefix in ["other-user/frames", "../frames", "/abs", "..", ".", ""] {
        let err = PrivateTempDir::create(prefix).expect_err("only plain prefixes are accepted");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{prefix:?}");
    }
    let dir = PrivateTempDir::create("mlxcel-test-plain-prefix").expect("a plain prefix works");
    assert_eq!(dir.path().parent(), Some(std::env::temp_dir().as_path()));
}

// ─── Extraction flag contract (no ffmpeg needed) ─────────────────────────────

/// The frame-rate mode flag must be `-fps_mode`, never `-vsync`.
///
/// ffmpeg 5.0 deprecated `-vsync` and ffmpeg 8 removed it, so a build newer
/// than that rejects the argument list outright and every video input path
/// fails before decoding a frame (#1172). This assertion runs on any host,
/// with or without ffmpeg installed, because the whole point of #1172 is that
/// the hosts running the suite were the ones without ffmpeg. The live decode
/// tests below cover the behaviour; this one covers the spelling.
#[test]
fn frame_extraction_uses_fps_mode_not_the_removed_vsync() {
    let args = frame_extraction_args("eq(n\\,0)+eq(n\\,5)", None);

    assert!(
        !args.iter().any(|arg| arg == "-vsync"),
        "-vsync was removed in ffmpeg 8 and makes ffmpeg reject the whole argument list; \
         args were {args:?}"
    );

    let fps_mode_at = args
        .iter()
        .position(|arg| arg == "-fps_mode")
        .expect("frame extraction must pass -fps_mode");
    assert_eq!(
        args.get(fps_mode_at + 1).map(String::as_str),
        Some("vfr"),
        "-fps_mode must be followed by its value"
    );
}

/// The select expression stays shallow however many frames are requested.
///
/// ffmpeg 9 rejects a flat `eq(n\,0)+eq(n\,1)+...` chain longer than 100
/// terms, so `frame_select_expr` groups the sum as a balanced tree. This holds
/// the shape (every index present once, nesting logarithmic) without ffmpeg;
/// `load_video_extracts_more_than_one_hundred_frames` covers a real decode.
#[test]
fn frame_select_expr_is_a_balanced_or_of_every_index() {
    assert_eq!(frame_select_expr(&[]), "");
    assert_eq!(frame_select_expr(&[7]), "eq(n\\,7)");
    assert_eq!(frame_select_expr(&[0, 5]), "(eq(n\\,0)+eq(n\\,5))");
    assert_eq!(
        frame_select_expr(&[0, 5, 9]),
        "(eq(n\\,0)+(eq(n\\,5)+eq(n\\,9)))"
    );

    let indices: Vec<usize> = (0..768).map(|i| i * 3).collect();
    let expr = frame_select_expr(&indices);
    for idx in &indices {
        assert_eq!(
            expr.matches(&format!("eq(n\\,{idx})")).count(),
            1,
            "index {idx} must appear exactly once"
        );
    }
    let mut depth = 0usize;
    let mut max_depth = 0usize;
    for ch in expr.chars() {
        match ch {
            '(' => {
                depth += 1;
                max_depth = max_depth.max(depth);
            }
            ')' => depth -= 1,
            _ => {}
        }
    }
    assert_eq!(depth, 0, "parentheses must balance");
    // eq(...) adds one level; the grouping adds ceil(log2(768)) = 10.
    assert!(
        max_depth <= 11,
        "nesting must stay logarithmic, got {max_depth}"
    );
}

/// The rest of the extraction argument list is a behavioural contract too: the
/// PNG-over-stdout pipeline in `split_png_stream` only works because of this
/// exact combination, so a change here has to be deliberate.
#[test]
fn frame_extraction_args_carry_the_png_pipe_contract() {
    let args = frame_extraction_args("eq(n\\,0)", None);

    assert_eq!(
        args.first().map(String::as_str),
        Some("-vf"),
        "the select filter must lead the output arguments"
    );
    assert_eq!(
        args.get(1).map(String::as_str),
        Some("select='eq(n\\,0)',setpts=N/FRAME_RATE/TB"),
        "the select expression must be embedded verbatim, with the comma escaped"
    );
    assert_eq!(
        args.last().map(String::as_str),
        Some("-"),
        "output must go to stdout"
    );
    for expected in ["-f", "image2pipe", "-vcodec", "png"] {
        assert!(
            args.iter().any(|arg| arg == expected),
            "missing {expected} from the PNG pipe contract; args were {args:?}"
        );
    }
}

// ─── Resolution / duration cap tests (require ffmpeg) ────────────────────────

/// Create a minimal synthetic video file via ffmpeg. Returns the temp path.
/// The video has the given `width`, `height`, frame rate, and total `duration_sec`.
/// Uses a color source (`lavfi testsrc2`) to avoid needing any input file.
fn make_test_video(
    width: u32,
    height: u32,
    fps: u32,
    duration_sec: f64,
) -> Option<std::path::PathBuf> {
    if !ffmpeg_available() {
        return None;
    }
    let path = std::env::temp_dir().join(format!(
        "mlxcel-test-video-{width}x{height}-{fps}fps-{duration_sec}s.mp4"
    ));
    // Remove a leftover from a previous run if present.
    let _ = std::fs::remove_file(&path);

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc2=size={width}x{height}:rate={fps}"),
            "-t",
            &format!("{duration_sec:.3}"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&path)
        .status()
        .ok()?;

    if status.success() { Some(path) } else { None }
}

/// More than 100 frames decode in one pass (ffmpeg 9 rejected the flat
/// select chain the extractor used to build for this, see
/// `frame_select_expr_is_a_balanced_or_of_every_index`).
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_extracts_more_than_one_hundred_frames() {
    if !video_capability_available("load_video_extracts_more_than_one_hundred_frames") {
        return;
    }
    let video_path = match make_test_video(64, 48, 30, 5.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_extracts_more_than_one_hundred_frames",
                "could not create the 64x48 30fps 5s test video",
            );
            return;
        }
    };
    let frames = load_video(&video_path, Some(30.0), None);
    let _ = std::fs::remove_file(&video_path);

    let frames = frames.expect("a 150-frame extraction must succeed");
    assert!(
        frames.len() > 100,
        "expected about 150 frames from 5 s at 30 fps, got {}",
        frames.len()
    );
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_rejects_oversized_resolution() {
    if !video_capability_available("load_video_rejects_oversized_resolution") {
        return;
    }

    // Synthesize a 100x100 video (well within defaults), then set a tiny
    // cap via environment variable to trigger the rejection.
    let video_path = match make_test_video(100, 100, 5, 2.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_rejects_oversized_resolution",
                "could not create the 100x100 test video",
            );
            return;
        }
    };

    // Inject a tiny pixel cap (50×50 = 2500) via VideoLimits so the test never
    // touches the process-global environment (issue #103).
    let limits = VideoLimits {
        max_pixels: 2500,
        ..VideoLimits::default()
    };
    let result = load_video_with_limits(&video_path, Some(2.0), None, &limits);

    // Clean up the temp video.
    let _ = std::fs::remove_file(&video_path);

    match result {
        Err(VideoError::ResolutionTooLarge {
            width,
            height,
            pixels,
            max_pixels,
        }) => {
            assert_eq!(width, 100, "width should match");
            assert_eq!(height, 100, "height should match");
            assert_eq!(pixels, 10_000, "pixels should be width*height");
            assert_eq!(max_pixels, 2500, "max_pixels should match the injected cap");
        }
        Err(other) => panic!("expected ResolutionTooLarge, got: {other:?}"),
        Ok(_) => panic!("expected ResolutionTooLarge error, but load_video succeeded"),
    }
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_rejects_overlong_duration() {
    if !video_capability_available("load_video_rejects_overlong_duration") {
        return;
    }

    // Synthesize a short 4-second video and set a 2-second cap.
    let video_path = match make_test_video(64, 64, 5, 4.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_rejects_overlong_duration",
                "could not create the 64x64 4-second test video",
            );
            return;
        }
    };

    // Inject a 2-second cap via VideoLimits so the test never touches the
    // process-global environment (issue #103).
    let limits = VideoLimits {
        max_duration_sec: 2.0,
        ..VideoLimits::default()
    };
    let result = load_video_with_limits(&video_path, Some(2.0), None, &limits);

    let _ = std::fs::remove_file(&video_path);

    match result {
        Err(VideoError::DurationTooLong {
            seconds,
            max_seconds,
        }) => {
            assert!(
                seconds > 2.0,
                "reported duration {seconds:.2}s should exceed the cap"
            );
            assert_eq!(
                max_seconds, 2.0,
                "max_seconds should match the injected cap"
            );
        }
        Err(other) => panic!("expected DurationTooLong, got: {other:?}"),
        Ok(_) => panic!("expected DurationTooLong error, but load_video succeeded"),
    }
}

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_single_pass_produces_correct_frame_count() {
    // Verify that the single-pass implementation produces the expected
    // number of frames for a short synthetic video. This is the key
    // regression test for the single-pass refactor, and the test that
    // catches a rejected extraction flag: #1172's `-vsync` removal surfaced
    // here first, as an `Extract` error carrying ffmpeg's
    // "Unrecognized option" complaint.
    if !video_capability_available("load_video_single_pass_produces_correct_frame_count") {
        return;
    }

    // 10 seconds at 10 fps = 100 frames source. With target fps 2 =>
    // smart_nframes(100, 10.0, Some(2.0), None) = 100/10*2 = 20 frames.
    let video_path = match make_test_video(64, 64, 10, 10.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_single_pass_produces_correct_frame_count",
                "could not create the 64x64 10fps 10s test video",
            );
            return;
        }
    };

    let frames = load_video(&video_path, Some(2.0), None);
    let _ = std::fs::remove_file(&video_path);

    let frames = frames.expect("load_video should succeed for a valid test video");
    assert!(!frames.is_empty(), "should have decoded at least one frame");
    // All frames should have the correct dimensions.
    for frame in &frames {
        assert_eq!(frame.width(), 64, "frame width should match source");
        assert_eq!(frame.height(), 64, "frame height should match source");
    }
    // Frame count should be a multiple of FRAME_FACTOR.
    assert!(
        frames.len().is_multiple_of(FRAME_FACTOR),
        "frame count {} is not a multiple of FRAME_FACTOR={}",
        frames.len(),
        FRAME_FACTOR
    );
}

// ─── Fail-closed sentinel tests (no ffmpeg needed) ───────────────────────────

/// When ffprobe does not return a `width` field, `apply_probe_caps` must
/// default to `u32::MAX` so the resolution cap trips instead of silently
/// passing a 0×0 video through.
#[test]
fn probe_video_missing_width_trips_resolution_cap() {
    use std::path::Path;
    // nb_frames=4 so we don't fall into the "can't determine frame count" branch.
    // height=100, width=None — should be treated as u32::MAX.
    let path = Path::new("/synthetic/missing-width.mp4");
    let result = apply_probe_caps(
        path,
        Some(4),
        30.0,
        None, // width missing
        Some(100),
        Some(10.0),
        &VideoLimits::default(),
    );
    match result {
        Err(VideoError::ResolutionTooLarge {
            width,
            height,
            pixels,
            max_pixels,
        }) => {
            assert_eq!(width, u32::MAX, "sentinel width should be u32::MAX");
            assert_eq!(height, 100);
            // saturating_mul: u32::MAX as u64 * 100 should not overflow
            assert_eq!(pixels, (u32::MAX as u64).saturating_mul(100));
            assert!(pixels > max_pixels, "sentinel pixels should exceed the cap");
        }
        Err(other) => panic!("expected ResolutionTooLarge, got: {other:?}"),
        Ok(_) => panic!("expected ResolutionTooLarge but probe caps passed"),
    }
}

/// When ffprobe does not return a `height` field, `apply_probe_caps` must
/// default to `u32::MAX` so the resolution cap trips.
#[test]
fn probe_video_missing_height_trips_resolution_cap() {
    use std::path::Path;
    let path = Path::new("/synthetic/missing-height.mp4");
    let result = apply_probe_caps(
        path,
        Some(4),
        30.0,
        Some(100),
        None, // height missing
        Some(10.0),
        &VideoLimits::default(),
    );
    match result {
        Err(VideoError::ResolutionTooLarge { width, height, .. }) => {
            assert_eq!(width, 100);
            assert_eq!(height, u32::MAX, "sentinel height should be u32::MAX");
        }
        Err(other) => panic!("expected ResolutionTooLarge, got: {other:?}"),
        Ok(_) => panic!("expected ResolutionTooLarge but probe caps passed"),
    }
}

/// When ffprobe does not return a `duration` field, `apply_probe_caps` must
/// default to +∞ so the duration cap trips instead of silently accepting the
/// video with duration 0.
#[test]
fn probe_video_missing_duration_trips_duration_cap() {
    use std::path::Path;
    // Small resolution so resolution cap does not trip first.
    // nb_frames=4 so frame count is deterministic.
    let path = Path::new("/synthetic/missing-duration.mp4");
    let result = apply_probe_caps(
        path,
        Some(4),
        30.0,
        Some(100),
        Some(100),
        None, // duration missing
        &VideoLimits::default(),
    );
    match result {
        Err(VideoError::DurationTooLong {
            seconds,
            max_seconds,
        }) => {
            assert!(
                seconds.is_infinite(),
                "missing duration should default to +∞, got {seconds}"
            );
            assert_eq!(max_seconds, DEFAULT_MAX_DURATION_SEC);
        }
        Err(other) => panic!("expected DurationTooLong, got: {other:?}"),
        Ok(_) => panic!("expected DurationTooLong but probe caps passed"),
    }
}

/// Verify that saturating_mul prevents u32::MAX * u32::MAX from overflowing
/// to 0 (which would silently bypass the resolution cap).
#[test]
fn probe_video_both_dimensions_missing_saturates_not_overflows() {
    use std::path::Path;
    let path = Path::new("/synthetic/missing-both-dims.mp4");
    let result = apply_probe_caps(
        path,
        Some(4),
        30.0,
        None, // width missing
        None, // height missing
        Some(10.0),
        &VideoLimits::default(),
    );
    match result {
        Err(VideoError::ResolutionTooLarge {
            pixels, max_pixels, ..
        }) => {
            // With saturating_mul, u32::MAX as u64 * u32::MAX as u64 yields
            // 18_446_744_065_119_617_025 (no overflow wrapping to 0).
            // The critical property is that pixels > max_pixels so the cap fires.
            // If wrapping mul were used instead, the result would be 1 (overflow)
            // and the guard would not trip.
            assert!(
                pixels > max_pixels,
                "sentinel pixels {pixels} must exceed the cap {max_pixels}"
            );
            assert!(
                pixels > 0,
                "saturating_mul must not wrap to 0; got pixels={pixels}"
            );
            // Confirm the exact product so any future arithmetic change is caught.
            assert_eq!(
                pixels,
                (u32::MAX as u64).saturating_mul(u32::MAX as u64),
                "pixels should equal (u32::MAX as u64).saturating_mul(u32::MAX as u64)"
            );
        }
        Err(other) => panic!("expected ResolutionTooLarge, got: {other:?}"),
        Ok(_) => panic!("saturating_mul overflow: sentinel 0 bypassed resolution cap"),
    }
}

// ─── PNG frame size cap tests ─────────────────────────────────────────────────

/// A stream that never emits IEND must be rejected once the per-frame byte
/// cap is reached, not after exhausting all input.
#[test]
fn split_png_stream_rejects_oversized_frame() {
    use std::path::Path;

    // Feed 2 KiB of random-ish bytes with no IEND marker, with a tiny 1 KiB cap
    // passed directly (no env mutation, issue #103) so the function must reject
    // before reading all 2 KiB rather than allocating 256 MiB.
    let bogus: Vec<u8> = (0u8..=255).cycle().take(2048).collect();
    let path = Path::new("/synthetic/no-iend.png");
    let result = split_png_stream(bogus.as_slice(), path, 1, 1024, u64::MAX);

    match result {
        Err(VideoError::Extract { message, .. }) => {
            assert!(
                message.contains("PNG frame exceeded"),
                "error message should mention PNG frame cap; got: {message}"
            );
        }
        Err(other) => panic!("expected Extract error for oversized frame, got: {other:?}"),
        Ok(_) => panic!("expected rejection of stream without IEND, but got frames"),
    }
}

/// `VideoLimits::from_raw` parses overrides and falls back to the compile-time
/// defaults — exercised purely (no process env touched, issue #103).
#[test]
fn video_limits_from_raw_parses_overrides_and_falls_back() {
    let defaults = VideoLimits::default();

    let parsed = VideoLimits::from_raw(Some("2500"), Some("2"), Some("1024"));
    assert_eq!(parsed.max_pixels, 2500);
    assert_eq!(parsed.max_duration_sec, 2.0);
    assert_eq!(parsed.max_png_frame_bytes, 1024);

    // Missing or unparseable values fall back to the defaults.
    let fallback = VideoLimits::from_raw(None, Some("not-a-number"), None);
    assert_eq!(fallback.max_pixels, defaults.max_pixels);
    assert_eq!(fallback.max_duration_sec, defaults.max_duration_sec);
    assert_eq!(fallback.max_png_frame_bytes, defaults.max_png_frame_bytes);
}

// ─── VideoSource fd path through ffmpeg ──────────────────────────

/// Verify `load_video_source` works against an opened file descriptor passed
/// via `/dev/fd/N`. This is the primary smoke test for the
/// fd-based pipeline: ffmpeg/ffprobe must accept `/dev/fd/N` as an input
/// path on the project's supported platforms (Linux + macOS) and produce
/// the same decoded frames as the path variant.
///
/// The test:
/// 1. Synthesises a small video via `make_test_video`.
/// 2. Opens it as `OwnedFd`.
/// 3. Wraps it in `VideoSource::Fd`.
/// 4. Calls `load_video_source` and asserts a non-empty frame vector.
///
/// The test is `#[ignore]` so a machine without ffmpeg reports it as ignored
/// rather than passed, matching the pattern used by the resolution / duration
/// cap tests in this file.
#[cfg(unix)]
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_source_fd_variant_decodes_via_dev_fd_n() {
    if !video_capability_available("load_video_source_fd_variant_decodes_via_dev_fd_n") {
        return;
    }

    // Synthesise a 64x64 video of 2 seconds at 5 fps = 10 source frames.
    let video_path = match make_test_video(64, 64, 5, 2.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_source_fd_variant_decodes_via_dev_fd_n",
                "could not create the 64x64 2-second test video",
            );
            return;
        }
    };

    // Open the file as OwnedFd and wrap in VideoSource::Fd.
    let std_file = std::fs::File::open(&video_path).expect("open synthetic video");
    let owned_fd = std::os::fd::OwnedFd::from(std_file);
    let canonical = std::fs::canonicalize(&video_path).expect("canonicalise synthetic video");
    let source = VideoSource::from_fd(owned_fd, canonical.clone());

    // Decode via the fd path.
    let frames_result = load_video_source(&source, Some(2.0), None);
    let _ = std::fs::remove_file(&video_path);

    let frames = frames_result.expect(
        "load_video_source must succeed against /dev/fd/N; if this fails the runtime ffmpeg \
         build does not honor /dev/fd/N as an input — investigate the ffmpeg version on the \
         host or fall back to a different fd-passing strategy",
    );
    assert!(
        !frames.is_empty(),
        "fd-based extraction must produce at least one frame"
    );
    for frame in &frames {
        assert_eq!(frame.width(), 64, "frame width should match source");
        assert_eq!(frame.height(), 64, "frame height should match source");
    }
}

/// Verify the fd path produces the same frame count as the path-based
/// variant for the same source video. This guards against regressions
/// where ffmpeg behaves differently on `/dev/fd/N` than on a regular
/// path (e.g., partial decode, different sampling).
#[cfg(unix)]
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn load_video_source_fd_variant_matches_path_variant_frame_count() {
    if !video_capability_available("load_video_source_fd_variant_matches_path_variant_frame_count")
    {
        return;
    }

    // 10 fps * 4 s = 40 source frames.
    let video_path = match make_test_video(48, 48, 10, 4.0) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "load_video_source_fd_variant_matches_path_variant_frame_count",
                "could not create the 48x48 10fps 4s test video",
            );
            return;
        }
    };

    // Decode with explicit default limits so this parity test is independent of
    // the ambient environment (issue #103). `Some(5.0)` is the target FPS, not a
    // duration cap; the shared default limits keep fd and path on equal footing
    // for the frame-count comparison.
    let limits = VideoLimits::default();

    // Path-based decode (baseline).
    let path_frames = load_video_with_limits(&video_path, Some(5.0), None, &limits)
        .expect("path-based load_video must succeed for synthetic video");

    // Fd-based decode (the path).
    let std_file = std::fs::File::open(&video_path).expect("open synthetic video");
    let owned_fd = std::os::fd::OwnedFd::from(std_file);
    let canonical = std::fs::canonicalize(&video_path).expect("canonicalise");
    let source = VideoSource::from_fd(owned_fd, canonical);
    let fd_frames = load_video_source_with_limits(&source, Some(5.0), None, &limits)
        .expect("fd-based load_video_source must succeed for the same synthetic video");

    let _ = std::fs::remove_file(&video_path);

    assert_eq!(
        fd_frames.len(),
        path_frames.len(),
        "fd-based extraction must produce the same frame count as path-based extraction; \
         differing counts suggest ffmpeg interprets /dev/fd/N differently"
    );
    for (idx, (fd_frame, path_frame)) in fd_frames.iter().zip(path_frames.iter()).enumerate() {
        assert_eq!(
            fd_frame.width(),
            path_frame.width(),
            "frame {idx}: fd vs path width mismatch"
        );
        assert_eq!(
            fd_frame.height(),
            path_frame.height(),
            "frame {idx}: fd vs path height mismatch"
        );
    }
}

/// Lower-level safety net: even before invoking ffmpeg, the
/// `VideoSource::ffmpeg_input` of an fd-backed source must produce a path
/// of the form `/dev/fd/<integer>` that the underlying kernel resolves to
/// the open file description we hold. This test does not invoke ffmpeg —
/// it opens `/dev/fd/N` from Rust and asserts the bytes match the
/// original file.
#[cfg(unix)]
#[test]
fn video_source_fd_dev_fd_n_resolves_to_owned_file_description() {
    use std::io::Read;
    use std::os::fd::AsRawFd;

    let path = std::env::temp_dir().join(format!("mlxcel-devfd-test-{}.mp4", uuid::Uuid::new_v4()));
    let payload: &[u8] =
        b"DEV-FD-N PAYLOAD: this exact byte string must round-trip through /dev/fd/N";
    std::fs::write(&path, payload).expect("write fixture");

    let std_file = std::fs::File::open(&path).expect("open fixture");
    let owned_fd = std::os::fd::OwnedFd::from(std_file);
    let raw = owned_fd.as_raw_fd();
    let source = VideoSource::from_fd(owned_fd, path.clone());

    // Sanity: ffmpeg_input renders the /dev/fd/N path we expect.
    let dev_fd_path = format!("/dev/fd/{raw}");
    {
        // Use the same private accessor that ffmpeg consumes via
        // configure_child + Command::arg.
        let computed = source_ffmpeg_input_for_test(&source);
        assert_eq!(
            computed,
            std::path::PathBuf::from(&dev_fd_path),
            "ffmpeg_input must render the /dev/fd/N path"
        );
    }

    // Open the dev-fd path and read it. The kernel must route this
    // through the same OFD as the OwnedFd.
    let mut reader = std::fs::File::open(&dev_fd_path)
        .expect("/dev/fd/N must be openable; this is the kernel-level guarantee on Linux + macOS");
    let mut buf = Vec::new();
    reader.read_to_end(&mut buf).expect("read /dev/fd/N");
    assert_eq!(
        buf, payload,
        "bytes read via /dev/fd/N must match the original fixture; this is the \
         /dev/fd/N kernel contract that the fix relies on"
    );

    drop(source); // closes the OwnedFd
    let _ = std::fs::remove_file(&path);
}

/// Tiny test-only accessor for `VideoSource::ffmpeg_input` so the
/// `video_source_fd_dev_fd_n_resolves_to_owned_file_description` test
/// can compare the rendered path. Mirrors the private call used by
/// `probe_video` / `extract_frames_single_pass`.
#[cfg(unix)]
fn source_ffmpeg_input_for_test(source: &VideoSource) -> std::path::PathBuf {
    use std::os::fd::AsRawFd;
    match source {
        VideoSource::Path(p) => p.clone(),
        VideoSource::Fd { fd, .. } => {
            std::path::PathBuf::from(format!("/dev/fd/{}", fd.as_raw_fd()))
        }
    }
}

// ─── Benchmark placeholder (manual only) ─────────────────────────────────────

/// Performance benchmark for single-pass extraction. Marked `#[ignore]` so
/// it is skipped in CI but can be run manually with:
///
/// ```sh
/// cargo test --profile test-fast --lib -- multimodal::video::tests::bench_single_pass_768_frames --ignored --nocapture
/// ```
///
/// Use an optimized profile: PNG decoding in a debug build alone takes about
/// 3 s for these 768 frames (M3 Ultra), against about 400 ms under `test-fast`.
///
/// The test synthesises a video large enough to drive ~768 frame extraction
/// and asserts the wall time is below 500 ms. The assertion is intentionally
/// generous; on developer hardware the single-pass path typically completes
/// in well under 300 ms for a short lavfi source.
/// Ignored for a different reason than the correctness tests above: this one
/// asserts a wall-clock bound, so it is a measurement rather than a gate and a
/// loaded machine would make it flaky. `make verify-test-video` passes
/// `--skip bench_single_pass_768_frames` for exactly that reason, so
/// `--include-ignored` does not sweep it into the correctness run.
#[test]
#[ignore = "wall-clock benchmark, not a gate; run by hand with --ignored --nocapture"]
fn bench_single_pass_768_frames() {
    if !video_capability_available("bench_single_pass_768_frames") {
        return;
    }

    // ~12.8 s at 60 fps = 768 frames source; target fps 60 => all frames.
    let video_path = match make_test_video(320, 240, 60, 12.9) {
        Some(p) => p,
        None => {
            skip_or_fail_video_fixture(
                "bench_single_pass_768_frames",
                "could not create the 320x240 60fps 12.9s test video",
            );
            return;
        }
    };

    let start = std::time::Instant::now();
    let frames = load_video(&video_path, Some(60.0), None);
    let elapsed = start.elapsed();

    let _ = std::fs::remove_file(&video_path);

    let frames = frames.expect("benchmark load_video should succeed");
    eprintln!(
        "bench_single_pass_768_frames: {} frames in {:.1}ms",
        frames.len(),
        elapsed.as_millis()
    );
    assert!(
        elapsed.as_millis() < 500,
        "single-pass extraction took {}ms; expected < 500ms",
        elapsed.as_millis()
    );
}

// ─── Content-preservation tests (require ffmpeg) ─────────────────────────────
//
// These tests verify that load_video preserves pixel content, not
// just shape. They catch:
//   - Wrong color channel order (BGR vs RGB)
//   - Wrong sample timing (off-by-one in frame indexing)
//   - Frame content corruption / silent truncation
//
// Each frame has a known color incremented by a deterministic formula so that
// the expected per-frame channel means can be computed independently and
// compared against the decoded output.

/// Synthesize a "color increment" video where each frame is a solid color that
/// increments per frame. Frame i has color (r, g, b) = (5*i, 4*i, 3*i) clamped
/// to [0, 255]. Per-frame PNGs are written to a temp dir and encoded to MP4
/// via ffmpeg. Returns the path to the MP4 or None when ffmpeg is unavailable.
fn synth_color_increment_video(
    out: &std::path::Path,
    frames: usize,
    fps: u32,
    width: u32,
    height: u32,
) -> bool {
    use image::{ImageBuffer, Rgb};
    use std::path::PathBuf;

    if !ffmpeg_available() {
        return false;
    }

    // Create temp directory for per-frame PNGs.
    // Unique per call: tests synthesizing the same frame count and rate run in
    // parallel, and a shared directory let one call delete the other's PNGs
    // before ffmpeg read them.
    let tmp_dir = std::env::temp_dir().join(format!(
        "mlxcel-synth-color-{fps}fps-{frames}f-{}",
        uuid::Uuid::new_v4()
    ));
    if let Err(e) = std::fs::create_dir_all(&tmp_dir) {
        // Diagnostic only. The caller decides skip vs fail via
        // `skip_or_fail_video_fixture`.
        eprintln!("fixture: could not create temp dir: {e}");
        return false;
    }

    // Write one solid-color PNG per frame.
    for i in 0..frames {
        let r = (i * 5).min(255) as u8;
        let g = (i * 4).min(255) as u8;
        let b = (i * 3).min(255) as u8;
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(width, height, Rgb([r, g, b]));
        let frame_path: PathBuf = tmp_dir.join(format!("frame_{i:03}.png"));
        if img.save(&frame_path).is_err() {
            eprintln!("fixture: could not save frame {i}");
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return false;
        }
    }

    // Encode all PNGs to an MP4 via ffmpeg.
    let pattern = tmp_dir.join("frame_%03d.png");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            &fps.to_string(),
            "-i",
        ])
        .arg(&pattern)
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(out)
        .status()
        .ok();

    let _ = std::fs::remove_dir_all(&tmp_dir);

    status.map(|s| s.success()).unwrap_or(false)
}

/// Synthesize a "moving square" video where an 8x8 white square on a black
/// background moves diagonally one pixel per frame in both x and y. Frame
/// index can be inferred from the square's top-left corner position.
fn synth_moving_square_video(
    out: &std::path::Path,
    frames: usize,
    fps: u32,
    width: u32,
    height: u32,
) -> bool {
    use image::{ImageBuffer, Luma};

    if !ffmpeg_available() {
        return false;
    }

    // Unique per call: tests synthesizing the same frame count and rate run in
    // parallel, and a shared directory let one call delete the other's PNGs
    // before ffmpeg read them.
    let tmp_dir = std::env::temp_dir().join(format!(
        "mlxcel-synth-square-{fps}fps-{frames}f-{}",
        uuid::Uuid::new_v4()
    ));
    if let Err(e) = std::fs::create_dir_all(&tmp_dir) {
        // Diagnostic only. The caller decides skip vs fail via
        // `skip_or_fail_video_fixture`.
        eprintln!("fixture: could not create temp dir: {e}");
        return false;
    }

    const SQUARE_SIZE: u32 = 8;

    for i in 0..frames {
        let mut img: ImageBuffer<Luma<u8>, Vec<u8>> = ImageBuffer::new(width, height);
        // Square moves diagonally; clamp so it stays on screen.
        let sx = (i as u32).min(width.saturating_sub(SQUARE_SIZE));
        let sy = (i as u32).min(height.saturating_sub(SQUARE_SIZE));
        for dy in 0..SQUARE_SIZE {
            for dx in 0..SQUARE_SIZE {
                img.put_pixel(sx + dx, sy + dy, Luma([255u8]));
            }
        }
        let frame_path = tmp_dir.join(format!("frame_{i:03}.png"));
        if img.save(&frame_path).is_err() {
            eprintln!("fixture: could not save moving-square frame {i}");
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return false;
        }
    }

    let pattern = tmp_dir.join("frame_%03d.png");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            &fps.to_string(),
            "-i",
        ])
        .arg(&pattern)
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(out)
        .status()
        .ok();

    let _ = std::fs::remove_dir_all(&tmp_dir);

    status.map(|s| s.success()).unwrap_or(false)
}

/// Compute the per-channel mean of an RGB image as (mean_r, mean_g, mean_b).
fn rgb_channel_means(img: &image::DynamicImage) -> (f64, f64, f64) {
    let rgb = img.to_rgb8();
    let (w, h) = (rgb.width() as u64, rgb.height() as u64);
    let total_pixels = w * h;
    if total_pixels == 0 {
        return (0.0, 0.0, 0.0);
    }
    let (mut sum_r, mut sum_g, mut sum_b) = (0u64, 0u64, 0u64);
    for pix in rgb.pixels() {
        sum_r += pix[0] as u64;
        sum_g += pix[1] as u64;
        sum_b += pix[2] as u64;
    }
    (
        sum_r as f64 / total_pixels as f64,
        sum_g as f64 / total_pixels as f64,
        sum_b as f64 / total_pixels as f64,
    )
}

/// Test that load_video preserves per-frame color increments across the
/// sampled frames. This catches both wrong-frame-index and wrong-channel-order
/// bugs because both the frame timing and the exact channel values are verified.
///
/// Tolerance of ±15 accounts for YUV420 chroma subsampling and H.264 codec
/// rounding. YUV420 chroma is shared across 2x2 pixel blocks, which can shift
/// individual channel values by up to ~10 counts; we add a few counts of slack.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn extract_frames_preserves_color_increment_per_frame() {
    if !video_capability_available("extract_frames_preserves_color_increment_per_frame") {
        return;
    }

    // 50 frames at 10 fps = 5-second video. Colors increment per frame:
    // frame i → (5*i, 4*i, 3*i) clamped to 255.
    const TOTAL_FRAMES: usize = 50;
    const VIDEO_FPS: u32 = 10;
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;

    let video_path = std::env::temp_dir().join("mlxcel-test-color-increment.mp4");
    let _ = std::fs::remove_file(&video_path);
    if !synth_color_increment_video(&video_path, TOTAL_FRAMES, VIDEO_FPS, WIDTH, HEIGHT) {
        skip_or_fail_video_fixture(
            "extract_frames_preserves_color_increment_per_frame",
            "could not synthesize the color-increment video",
        );
        return;
    }

    // Request 25 frames from a 50-frame, 10-fps video (target fps = 5.0).
    // The sampled frame indices are linspace(0, 49, 25).round() =
    // [0, 2, 4, 6, ..., 48] — every even source frame.
    let frames = load_video(&video_path, Some(5.0), None);
    let _ = std::fs::remove_file(&video_path);

    // A decode error is a failure, never a skip. This arm used to `return`,
    // and that is why the suite stayed green through #1172: ffmpeg rejected
    // the argument list, `load_video` returned `Extract { "Unrecognized
    // option 'vsync'" }`, and this test reported the swallowed error as a
    // pass. Only availability problems may skip; a video that will not decode
    // is the bug these assertions exist to catch.
    let frames = frames.expect(
        "load_video must succeed for the synthetic color-increment video; a decode error here \
         means the extraction command itself is broken, not that the host is unequipped",
    );

    assert!(!frames.is_empty(), "should have decoded at least one frame");

    // Compute the expected source-frame indices for the sampled frames.
    // uniform_indices(50, 25) → linspace(0, 49, 25).round() =
    // [0, 2, ..., 24, 27, ..., 49]; numpy rounds the 24.5 at i = 12 to 24.
    let expected_indices: Vec<usize> = (0..frames.len())
        .map(|i| {
            let last = (TOTAL_FRAMES - 1) as f64;
            let step = last / (frames.len() as f64 - 1.0);
            (i as f64 * step).round_ties_even() as usize
        })
        .collect();

    // Tolerance: YUV420 + H.264 codec round-trip ≤ ±15 per channel.
    const TOLERANCE: f64 = 15.0;

    for (frame_idx, (frame, &src_idx)) in frames.iter().zip(expected_indices.iter()).enumerate() {
        let expected_r = (src_idx * 5).min(255) as f64;
        let expected_g = (src_idx * 4).min(255) as f64;
        let expected_b = (src_idx * 3).min(255) as f64;

        let (mean_r, mean_g, mean_b) = rgb_channel_means(frame);

        assert!(
            (mean_r - expected_r).abs() <= TOLERANCE,
            "frame {frame_idx} (src_idx {src_idx}): R channel mean {mean_r:.1} != expected {expected_r:.1} (tolerance ±{TOLERANCE})"
        );
        assert!(
            (mean_g - expected_g).abs() <= TOLERANCE,
            "frame {frame_idx} (src_idx {src_idx}): G channel mean {mean_g:.1} != expected {expected_g:.1} (tolerance ±{TOLERANCE})"
        );
        assert!(
            (mean_b - expected_b).abs() <= TOLERANCE,
            "frame {frame_idx} (src_idx {src_idx}): B channel mean {mean_b:.1} != expected {expected_b:.1} (tolerance ±{TOLERANCE})"
        );
    }
}

/// The sampled loader reports the source index of every returned frame and
/// the probed container frame rate, which is what the Qwen3-VL per-group video
/// timestamps are computed from (#2402).
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn sampled_loader_reports_source_indices_and_fps() {
    if !video_capability_available("sampled_loader_reports_source_indices_and_fps") {
        return;
    }

    const TOTAL_FRAMES: usize = 50;
    const VIDEO_FPS: u32 = 10;
    let video_path = std::env::temp_dir().join("mlxcel-test-sampled-indices.mp4");
    let _ = std::fs::remove_file(&video_path);
    if !synth_color_increment_video(&video_path, TOTAL_FRAMES, VIDEO_FPS, 64, 64) {
        skip_or_fail_video_fixture(
            "sampled_loader_reports_source_indices_and_fps",
            "could not synthesize the color-increment video",
        );
        return;
    }

    let source = VideoSource::from_path(video_path.clone());
    let sampled = load_video_source_sampled_with_policy(
        &source,
        Some(5.0),
        None,
        FrameSamplingPolicy::default(),
        &VideoLimits::default(),
    );
    let _ = std::fs::remove_file(&video_path);
    let sampled = sampled.expect("the sampled loader must decode the synthetic video");

    assert!(!sampled.frames.is_empty());
    assert_eq!(
        sampled.frames.len(),
        sampled.frame_indices.len(),
        "every returned frame needs its source index"
    );
    assert!(
        (sampled.source_fps - f64::from(VIDEO_FPS)).abs() < 0.01,
        "source fps {} should be the container's {VIDEO_FPS}",
        sampled.source_fps
    );
    assert!(
        sampled
            .frame_indices
            .windows(2)
            .all(|pair| pair[0] <= pair[1]),
        "indices must be in source order, got {:?}",
        sampled.frame_indices
    );
    assert!(sampled.frame_indices.iter().all(|&idx| idx < TOTAL_FRAMES));
    // The probed frame count travels with the sample, so the achieved rate
    // (#3234) is the frames kept over the clip's 5 seconds.
    assert_eq!(sampled.total_frames, TOTAL_FRAMES);
    let sampled_fps = sampled.sampled_fps().expect("a decoded clip has a rate");
    let expected_fps = sampled.frames.len() as f64 / TOTAL_FRAMES as f64 * sampled.source_fps;
    assert!(
        (sampled_fps - expected_fps).abs() < 1e-9,
        "sampled fps {sampled_fps} != {expected_fps}"
    );
    // Frame i of the color-increment clip has R = 5 * i (clamped), so the
    // reported index must agree with the decoded pixels, not just the plan.
    for (frame, &idx) in sampled.frames.iter().zip(&sampled.frame_indices) {
        let (mean_r, _, _) = rgb_channel_means(frame);
        let expected_r = (idx * 5).min(255) as f64;
        assert!(
            (mean_r - expected_r).abs() <= 15.0,
            "index {idx}: decoded R {mean_r:.1} != expected {expected_r:.1}"
        );
    }
}

fn sampled_clip(sampled_frames: usize, total_frames: usize, source_fps: f64) -> SampledVideo {
    SampledVideo {
        frames: (0..sampled_frames)
            .map(|_| DynamicImage::new_rgb8(2, 2))
            .collect(),
        frame_indices: (0..sampled_frames).collect(),
        source_fps,
        total_frames,
    }
}

/// `sampled_fps` is transformers' `VideoMetadata.sampled_fps`:
/// `len(frames_indices) / total_num_frames * fps`. Eight frames kept from a
/// 120-frame clip at 30 fps (4 s) are 2 frames per second.
#[test]
fn sampled_fps_matches_transformers_definition() {
    assert_eq!(sampled_clip(8, 120, 30.0).sampled_fps().unwrap(), 2.0);
    // It is the achieved rate, not the requested one: 16 frames fixed by a
    // `num_frames` request over the same clip are 4 fps.
    assert_eq!(sampled_clip(16, 120, 30.0).sampled_fps().unwrap(), 4.0);

    let no_frames = sampled_clip(0, 120, 30.0).sampled_fps().unwrap_err();
    assert!(
        no_frames.to_string().contains("no sampled frames"),
        "got: {no_frames}"
    );
    let no_source_frames = sampled_clip(8, 0, 30.0).sampled_fps().unwrap_err();
    assert!(
        no_source_frames.to_string().contains("zero source frames"),
        "got: {no_source_frames}"
    );
    for source_fps in [0.0, -30.0, f64::NAN, f64::INFINITY] {
        assert!(
            sampled_clip(8, 120, source_fps).sampled_fps().is_err(),
            "source fps {source_fps} must not give a sampled fps"
        );
    }
}

/// Test that load_video returns frames with the correct RGB channel order (not
/// BGR). Synthesizes a 1-second video where every frame is the same solid color
/// (R=200, G=100, B=50) and asserts center-pixel channel layout after decoding.
///
/// Tolerance of ±15 accounts for YUV420 chroma subsampling and codec rounding.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn extract_frames_preserves_channel_order() {
    if !video_capability_available("extract_frames_preserves_channel_order") {
        return;
    }

    // Solid-color video: R=200, G=100, B=50 — all three channels differ so
    // any channel-order permutation (e.g., BGR) is distinguishable.
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;
    const TARGET_R: u8 = 200;
    const TARGET_G: u8 = 100;
    const TARGET_B: u8 = 50;
    const TOLERANCE: i32 = 15;

    // Write a single-color 1-second video (10 fps, 10 frames all identical).
    let tmp_dir = std::env::temp_dir().join("mlxcel-synth-channel-order");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    use image::{ImageBuffer, Rgb};
    for i in 0..10usize {
        let img: ImageBuffer<Rgb<u8>, Vec<u8>> =
            ImageBuffer::from_pixel(WIDTH, HEIGHT, Rgb([TARGET_R, TARGET_G, TARGET_B]));
        let fp = tmp_dir.join(format!("frame_{i:03}.png"));
        img.save(&fp).expect("save channel-order test frame");
    }

    let video_path = std::env::temp_dir().join("mlxcel-test-channel-order.mp4");
    let _ = std::fs::remove_file(&video_path);
    let status = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-framerate", "10", "-i"])
        .arg(tmp_dir.join("frame_%03d.png"))
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(&video_path)
        .status()
        .ok();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    if !status.map(|s| s.success()).unwrap_or(false) {
        skip_or_fail_video_fixture(
            "extract_frames_preserves_channel_order",
            "could not synthesize the channel-order video",
        );
        return;
    }

    // Load 2 frames from the 1-second / 10-fps video (target fps = 2).
    let frames = load_video(&video_path, Some(2.0), None);
    let _ = std::fs::remove_file(&video_path);

    // A decode error is a failure, never a skip. See the equivalent comment in
    // `extract_frames_preserves_color_increment_per_frame`.
    let frames = frames.expect(
        "load_video must succeed for the synthetic channel-order video; a decode error here \
         means the extraction command itself is broken, not that the host is unequipped",
    );

    assert!(!frames.is_empty(), "should have decoded at least one frame");

    for (idx, frame) in frames.iter().enumerate() {
        let rgb = frame.to_rgb8();
        let cx = rgb.width() / 2;
        let cy = rgb.height() / 2;
        let pixel = rgb.get_pixel(cx, cy);

        let r = pixel[0] as i32;
        let g = pixel[1] as i32;
        let b = pixel[2] as i32;

        assert!(
            (r - TARGET_R as i32).abs() <= TOLERANCE,
            "frame {idx} center pixel: R={r} expected ~{TARGET_R} (±{TOLERANCE}). \
             If G or B is closer to {TARGET_R} the channel order is wrong (BGR)."
        );
        assert!(
            (g - TARGET_G as i32).abs() <= TOLERANCE,
            "frame {idx} center pixel: G={g} expected ~{TARGET_G} (±{TOLERANCE})"
        );
        assert!(
            (b - TARGET_B as i32).abs() <= TOLERANCE,
            "frame {idx} center pixel: B={b} expected ~{TARGET_B} (±{TOLERANCE})"
        );
    }
}

/// Test that load_video places the bright square in the expected pixel region
/// for each sampled frame. The square's position encodes the source frame index,
/// so this test catches off-by-one frame-indexing bugs.
///
/// The moving-square video has 20 frames at 10 fps (2 seconds). The square
/// moves from the top-left at frame 0 diagonally to (19, 19) at frame 19.
/// We sample all 20 frames (target fps = 10) and verify that the brightest
/// region of each frame overlaps the expected 8x8 window.
#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn extract_frames_preserves_moving_square_position() {
    if !video_capability_available("extract_frames_preserves_moving_square_position") {
        return;
    }

    // 2-second video at 10 fps = 20 source frames.
    const TOTAL_FRAMES: usize = 20;
    const VIDEO_FPS: u32 = 10;
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 64;
    const SQUARE_SIZE: u32 = 8;

    let video_path = std::env::temp_dir().join("mlxcel-test-moving-square.mp4");
    let _ = std::fs::remove_file(&video_path);
    if !synth_moving_square_video(&video_path, TOTAL_FRAMES, VIDEO_FPS, WIDTH, HEIGHT) {
        skip_or_fail_video_fixture(
            "extract_frames_preserves_moving_square_position",
            "could not synthesize the moving-square video",
        );
        return;
    }

    // Sample all 20 frames (target fps = 10 matches source fps).
    let frames = load_video(&video_path, Some(10.0), None);
    let _ = std::fs::remove_file(&video_path);

    // A decode error is a failure, never a skip. See the equivalent comment in
    // `extract_frames_preserves_color_increment_per_frame`.
    let frames = frames.expect(
        "load_video must succeed for the synthetic moving-square video; a decode error here \
         means the extraction command itself is broken, not that the host is unequipped",
    );

    assert!(!frames.is_empty(), "should have decoded at least one frame");

    // Expected source-frame indices for the sampled frames.
    let expected_indices: Vec<usize> = (0..frames.len())
        .map(|i| {
            let last = (TOTAL_FRAMES - 1) as f64;
            let step = if frames.len() > 1 {
                last / (frames.len() as f64 - 1.0)
            } else {
                0.0
            };
            (i as f64 * step).round() as usize
        })
        .collect();

    // For each sampled frame, find the pixel with maximum luminance and check
    // that it falls inside the expected 8x8 square window (±2 pixels slack for
    // H.264 blocking artifacts near the square edge).
    const POSITION_TOLERANCE: i32 = 4; // pixels; H.264 DCT blocks are 4x4

    for (frame_idx, (frame, &src_idx)) in frames.iter().zip(expected_indices.iter()).enumerate() {
        let rgb = frame.to_rgb8();

        // Expected top-left corner of the white square (clamped to stay in frame).
        let expected_sx = (src_idx as u32).min(WIDTH.saturating_sub(SQUARE_SIZE));
        let expected_sy = (src_idx as u32).min(HEIGHT.saturating_sub(SQUARE_SIZE));

        // Find the pixel with the maximum luminance in the decoded frame.
        let mut max_luma = 0u32;
        let mut max_px = 0u32;
        let mut max_py = 0u32;
        for y in 0..rgb.height() {
            for x in 0..rgb.width() {
                let p = rgb.get_pixel(x, y);
                // BT.601 luminance approximation: Y ≈ 0.299R + 0.587G + 0.114B
                // Using integer math: (299*R + 587*G + 114*B) / 1000
                let luma = 299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32;
                if luma > max_luma {
                    max_luma = luma;
                    max_px = x;
                    max_py = y;
                }
            }
        }

        // The brightest pixel must lie within the expected 8x8 window (plus
        // POSITION_TOLERANCE pixels of slack on each side for codec artifacts).
        let in_x_range =
            (max_px as i32 - expected_sx as i32).abs() <= SQUARE_SIZE as i32 + POSITION_TOLERANCE;
        let in_y_range =
            (max_py as i32 - expected_sy as i32).abs() <= SQUARE_SIZE as i32 + POSITION_TOLERANCE;

        assert!(
            in_x_range && in_y_range,
            "frame {frame_idx} (src {src_idx}): brightest pixel at ({max_px},{max_py}) \
             but expected square window starts at ({expected_sx},{expected_sy}); \
             frame index or position is wrong"
        );
    }
}

// ─── Fallback subsampling (issue #1322) ──────────────────────────────────────

/// Distinct 1x1 frames whose single pixel encodes the frame index, so a test
/// can assert which frames survived rather than only how many.
fn indexed_frames(count: usize) -> Vec<DynamicImage> {
    (0..count)
        .map(|index| {
            let mut buffer = image::RgbImage::new(1, 1);
            let index = u8::try_from(index).expect("fixture frame count fits in u8");
            buffer.put_pixel(0, 0, image::Rgb([index, 0, 0]));
            DynamicImage::ImageRgb8(buffer)
        })
        .collect()
}

fn frame_indices(frames: &[DynamicImage]) -> Vec<u8> {
    frames
        .iter()
        .map(|frame| frame.to_rgb8().get_pixel(0, 0)[0])
        .collect()
}

#[test]
fn subsample_evenly_keeps_first_and_last() {
    // The endpoints carry the change the caller is asking about: a clip whose
    // first and last frame were dropped answers a question about a shorter
    // clip than the one that was sent.
    let kept = subsample_evenly(indexed_frames(20), 5);
    let indices = frame_indices(&kept);
    assert_eq!(indices.len(), 5);
    assert_eq!(indices.first().copied(), Some(0));
    assert_eq!(indices.last().copied(), Some(19));
}

#[test]
fn subsample_evenly_identity_when_under_cap() {
    for count in [1usize, 7, 16] {
        let kept = subsample_evenly(indexed_frames(count), 16);
        assert_eq!(
            frame_indices(&kept),
            (0..count as u8).collect::<Vec<_>>(),
            "a clip that sampled to {count} frame(s) must pass through untouched under a cap of 16"
        );
    }
}

/// numpy's `np.linspace(0, T - 1, n).round()` rounds half to even, so a tie
/// samples the even neighbour: `np.linspace(0, 5, 3).round()` is `[0, 2, 5]`
/// and `np.linspace(0, 49, 25).round()` puts 24.5 on 24.
#[test]
fn frame_indices_round_ties_to_even_like_numpy() {
    assert_eq!(uniform_indices(6, 3), vec![0, 2, 5]);
    assert_eq!(evenly_spaced_indices(6, 3), vec![0, 2, 5]);
    assert_eq!(uniform_indices(50, 25)[12], 24);
    assert_eq!(evenly_spaced_indices(50, 25)[12], 24);
    // Non-ties are unchanged.
    assert_eq!(uniform_indices(12, 4), vec![0, 4, 7, 11]);
}

/// Inkling's anchor formula is `round(i * (padded - 2) / (pairs - 1))` with
/// Python's `round` (half to even): 12 frames in 5 pairs give anchors at
/// 0, 2.5, 5, 7.5, 10, which round to 0, 2, 5, 8, 10.
#[test]
fn pair_adjacent_frame_anchors_round_ties_to_even() {
    let plan = pair_adjacent_frame_indices(12, 5).unwrap();
    assert_eq!(plan.anchors, vec![0, 2, 5, 8, 10]);
    assert_eq!(plan.pairs, vec![[0, 1], [2, 3], [5, 6], [8, 9], [10, 11]]);
}

#[test]
fn subsample_evenly_indices_match_formula() {
    // round(i * (sampled - 1) / (max - 1)) for sampled = 37, max = 16.
    assert_eq!(
        evenly_spaced_indices(37, 16),
        vec![0, 2, 5, 7, 10, 12, 14, 17, 19, 22, 24, 26, 29, 31, 34, 36]
    );
    let kept = subsample_evenly(indexed_frames(37), 16);
    assert_eq!(
        frame_indices(&kept),
        vec![0, 2, 5, 7, 10, 12, 14, 17, 19, 22, 24, 26, 29, 31, 34, 36]
    );
}

#[test]
fn subsample_evenly_indices_are_strictly_increasing() {
    // The splice in `apply_video_frame_expansion` consumes the kept indices in
    // order, so a duplicate would silently drop a frame. The step is at least
    // 1 whenever the cap is below the sampled count, which is what makes that
    // safe; pin it rather than trusting the arithmetic.
    for len in [3usize, 17, 37, 200, 768] {
        for max in [2usize, 3, 8, 16] {
            let indices = evenly_spaced_indices(len, max);
            // Under the cap the whole clip is kept, which is the identity case
            // `subsample_evenly` short-circuits on.
            let expected = max.min(len);
            assert_eq!(indices.len(), expected, "len={len} max={max}");
            assert!(
                indices.windows(2).all(|pair| pair[0] < pair[1]),
                "len={len} max={max} produced repeated indices: {indices:?}"
            );
            assert_eq!(indices[expected - 1], len - 1, "len={len} max={max}");
        }
    }
}

#[test]
fn frames_to_png_round_trips_every_frame_in_order() {
    let encoded = frames_to_png(&indexed_frames(4)).expect("PNG encoding of 1x1 frames");
    assert_eq!(encoded.len(), 4);
    for (index, bytes) in encoded.iter().enumerate() {
        assert_eq!(&bytes[..8], PNG_SIGNATURE, "frame {index} is not a PNG");
        let decoded = image::load_from_memory(bytes).expect("frame decodes back");
        assert_eq!(decoded.to_rgb8().get_pixel(0, 0)[0], index as u8);
    }
}

// ─── load_video_source_frames_at (caller-side sampler, Clef) ─────────────────

#[test]
#[ignore = "needs ffmpeg 5.0+ on PATH; run `make verify-test-video`"]
fn source_frames_at_decodes_the_sampler_picks_and_rejects_bad_ones() {
    let name = "source_frames_at_decodes_the_sampler_picks_and_rejects_bad_ones";
    if !video_capability_available(name) {
        return;
    }
    let Some(path) = make_test_video(64, 48, 5, 2.0) else {
        skip_or_fail_video_fixture(name, "could not create the 64x48 test video");
        return;
    };
    let source = VideoSource::from_path(path.clone());
    let limits = VideoLimits::default();

    // The sampler sees the probed total and its picks come back in order.
    let seen = std::cell::Cell::new(0usize);
    let sampled = load_video_source_frames_at(&source, &limits, None, |total| {
        seen.set(total);
        Ok(vec![0, total / 2, total - 1])
    })
    .expect("valid picks decode");
    assert!(seen.get() >= 8, "probed total {}", seen.get());
    assert_eq!(sampled.frames.len(), 3);
    assert_eq!(
        sampled.frame_indices,
        vec![0, seen.get() / 2, seen.get() - 1]
    );

    // Empty, out-of-order, and past-the-end picks are refused before decoding.
    for bad in [vec![], vec![3, 1], vec![usize::MAX]] {
        let result = load_video_source_frames_at(&source, &limits, None, |_| Ok(bad.clone()))
            .map(|video| video.frames.len());
        assert!(
            matches!(result, Err(VideoError::Extract { .. })),
            "{bad:?} -> {result:?}"
        );
    }

    // A sampler error is returned unchanged and never reaches ffmpeg.
    let result = load_video_source_frames_at(&source, &limits, None, |_| {
        Err(VideoError::Extract {
            path: std::path::PathBuf::from("sampler"),
            message: "no".to_string(),
        })
    })
    .map(|video| video.frames.len());
    assert!(matches!(result, Err(VideoError::Extract { ref message, .. }) if message == "no"));

    // The decoded-bytes budget is charged at the source resolution.
    let result = load_video_source_frames_at(&source, &limits, Some(64 * 48 * 4 * 2), |_| {
        Ok(vec![0, 1, 2])
    })
    .map(|video| video.frames.len());
    assert!(result.is_err(), "3 frames exceed a 2-frame budget");
    let result = load_video_source_frames_at(&source, &limits, Some(64 * 48 * 4 * 3), |_| {
        Ok(vec![0, 1, 2])
    })
    .map(|video| video.frames.len());
    assert!(result.is_ok(), "3 frames fit a 3-frame budget: {result:?}");

    let _ = std::fs::remove_file(&path);
}
