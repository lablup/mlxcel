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

//! Generic VLM video utilities (perf follow-up).
//!
//! Translates the upstream Python https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/video_generate.py pipeline into
//! Rust so that any vision-language model can accept `--video` inputs through
//! the same code path used by `--image`. The module is intentionally
//! decoder-agnostic at the Rust level: frame extraction is delegated to the
//! `ffmpeg` system binary via a subprocess. We chose subprocess over the
//! `ffmpeg-next` Rust binding because:
//!
//! - `ffmpeg-next` requires `libavcodec` / `libavformat` dev headers at build
//!   time, which complicates Linux + CUDA CI containers and introduces a
//!   non-trivial system dependency.
//! - The runtime binary `ffmpeg` ships on every macOS Apple Silicon
//!   developer machine via Homebrew and on every standard Linux GPU image,
//!   so the deployment surface is already covered.
//! - We only need uniform frame sampling (no per-codec hot path), so the
//!   subprocess overhead is amortised across all frames in a single invocation.
//!
//! ## Single-pass extraction
//!
//! [`load_video`] now invokes `ffmpeg` exactly **once** per video, streaming
//! all sampled frames as a concatenated PNG sequence through stdout
//! (`-f image2pipe -vcodec png`). The PNG frame boundaries are detected by
//! parsing the PNG file format: each PNG begins with the 8-byte signature
//! `\x89PNG\r\n\x1a\n` and ends with the 12-byte IEND chunk. The parser
//! accumulates bytes until it sees a complete PNG and then decodes it in
//! place before moving on to the next frame. Peak memory during extraction
//! is bounded by approximately one decoded frame at a time.
//!
//! ## Resolution and duration caps
//!
//! Before decoding, [`probe_video`] checks:
//!
//! - `MLXCEL_VIDEO_MAX_PIXELS` (default `16_777_216` = 4096×4096): rejects
//!   source videos whose `width × height` exceeds the cap.
//! - `MLXCEL_VIDEO_MAX_DURATION_SEC` (default `600`): rejects videos whose
//!   FFprobe-reported duration exceeds the cap.
//!
//! Both caps are checked after the ffprobe call and before any ffmpeg decode
//! work starts. Rejection surfaces as [`VideoError::ResolutionTooLarge`] or
//! [`VideoError::DurationTooLong`] with the measured and allowed values
//! embedded in the message.
//!
//! ## Runtime requirements
//!
//! Both `ffmpeg` and `ffprobe` must be on PATH at runtime, and must be
//! **ffmpeg 5.0 (2022) or newer**. They are not build-time dependencies.
//! Missing binaries produce a clear error via [`VideoError::FfmpegMissing`] /
//! [`VideoError::FfprobeMissing`].
//!
//! The 5.0 floor comes from the frame-rate mode flag. 5.0 introduced
//! `-fps_mode` and deprecated `-vsync`; ffmpeg 8 removed `-vsync`. Since
//! `-fps_mode` is accepted by every release from 5.0 onward, the extraction
//! command uses it unconditionally (see `FPS_MODE_ARG`) instead of probing
//! or parsing a version string. Nothing else in this module depends on a
//! version-gated ffmpeg feature, so 5.0 is the whole requirement.
//!
//! ## Drop guard for temp files
//!
//! Callers that create temp files for HTTP-fetched or base64-inline video
//! (currently in `src/server/media.rs`) should wrap the path in
//! [`TempFile`], which implements `Drop` with `fs::remove_file`. This
//! ensures cleanup even when the frame extraction panics partway through.
//! The single-pass implementation in this module does not write any temp
//! files itself, so no Drop guard is needed here.
//!
//! The module surfaces four primitives:
//!
//! - [`smart_nframes`] — uniform-sample target frame count per upstream
//!   [`smart_nframes`](https://github.com/Blaizzy/mlx-vlm) heuristics.
//! - [`load_video`] — decode a video file, sample frames, return a
//!   `Vec<DynamicImage>` ready for the existing image-tower preprocess.
//! - [`load_videos`] — multi-video convenience wrapper.
//! - [`is_video_file`] — extension-based detection (mp4/mov/webm/mkv/...).
//! - [`TempFile`] — RAII drop guard for transient temp-file paths.
//!
//! When `ffmpeg` is not present on the runtime PATH, [`load_video`] returns
//! a clear error so callers can degrade gracefully or surface a
//! configuration message to the user.
//!
//! ## Test gating
//!
//! Tests that exercise the subprocess path are gated by
//! [`ffmpeg_available`], but that gate is not a plain skip. It routes through
//! `crate::test_support::video_gate`, which turns the skip into a hard
//! failure when `MLXCEL_TEST_VIDEO=1` is set. Before #1172 these tests simply
//! printed a line and returned, so they counted as passing and a host without
//! `ffmpeg` reported the same all-green result as a host that had genuinely
//! decoded video. That is how a flag rejection which broke every video path
//! in the runtime survived in `main`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd};

use image::DynamicImage;

#[path = "video_budget.rs"]
mod budget;
pub use budget::{
    DECODED_BYTES_PER_PIXEL, DEFAULT_MAX_REQUEST_VIDEO_DECODE_BYTES, DecodeControl, FrameGeometry,
    FramePixelTarget, MAX_VIDEO_DECODE_BYTES_FLAG, VIDEO_DECODE_BUDGET_EXCEEDED, VideoDecodeBudget,
    decoded_frame_bytes, scaled_frame_dims,
};

/// Default FPS target when callers do not specify `--fps`. Mirrors the
/// upstream Python `FPS = 2.0` constant.
pub const DEFAULT_FPS: f64 = 2.0;

/// Frame count must be an even multiple — vision towers downstream pair
/// frames. Mirrors upstream `FRAME_FACTOR = 2`.
pub const FRAME_FACTOR: usize = 2;

/// Lower bound on sampled frame count (mirrors upstream `FPS_MIN_FRAMES`).
pub const FPS_MIN_FRAMES: usize = 4;

/// Upper bound on sampled frame count (mirrors upstream `FPS_MAX_FRAMES`).
pub const FPS_MAX_FRAMES: usize = 768;

/// Default cap on the number of frames the server and CLI keep when a video is
/// substituted with ordered still images because the loaded checkpoint has no
/// native video path (issue #1322).
///
/// Sixteen is also `DEFAULT_MAX_IMAGES_PER_REQUEST`, so a video-only request
/// fits the per-request image budget without an operator raising it.
pub const DEFAULT_FALLBACK_MAX_FRAMES: usize = 16;

/// Floor on `--video-max-frames`. One frame cannot show a change over time,
/// which is the whole point of sending the clip, so the fallback keeps at
/// least the first and the last sampled frame.
pub const MIN_FALLBACK_MAX_FRAMES: usize = 2;

/// Request-wide pair budget used by Inkling's generic video fallback.
pub const INKLING_MAX_VIDEO_PAIRS: usize = 16;

/// At two mandatory pairs per clip, more than eight clips cannot fit inside
/// Inkling's request-wide 16-pair budget.
pub const INKLING_MAX_VIDEO_CLIPS: usize = INKLING_MAX_VIDEO_PAIRS / 2;

/// No more than two unique decoded frames are required per selected pair.
pub const INKLING_MAX_DECODED_FRAMES: usize = INKLING_MAX_VIDEO_PAIRS * 2;

/// Conservative per-request cap for decoded frame storage (RGBA worst case).
pub const DEFAULT_MAX_DECODED_VIDEO_BYTES: usize = 512 * 1024 * 1024;

/// Inkling uses the shared decoded-video storage cap.
pub const INKLING_MAX_DECODED_PIXEL_BYTES: usize = DEFAULT_MAX_DECODED_VIDEO_BYTES;

/// One semantic part of Inkling's timestamped video prompt.
#[derive(Debug, Clone, PartialEq)]
pub enum InklingVideoPromptPart {
    Text(String),
    Image,
}

/// Index plan for one clip's adjacent Inkling frame pairs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjacentFramePairPlan {
    pub anchors: Vec<usize>,
    pub pairs: Vec<[usize; 2]>,
    pub padded_frame_count: usize,
}

/// Select evenly spaced sampled-frame indices without cloning image buffers.
///
/// Odd frame counts conceptually repeat the final frame. The reference keeps
/// at least two pairs even when the request budget is smaller, so a one-frame
/// clip produces two identical `[0, 0]` pairs. The reference formula's Python
/// `round` rounds half to even: 12 frames in 5 pairs anchor at 2.5 -> 2.
pub fn pair_adjacent_frame_indices(
    frame_count: usize,
    max_pairs: usize,
) -> Result<AdjacentFramePairPlan, VideoError> {
    if frame_count == 0 {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: "Inkling video pairing requires at least one decoded frame".into(),
        });
    }
    let padded_frame_count = frame_count + usize::from(!frame_count.is_multiple_of(2));
    let pair_count = 2.max(max_pairs.min(padded_frame_count / 2));
    let last_anchor = padded_frame_count - 2;
    let denominator = pair_count.saturating_sub(1).max(1) as f64;
    let anchors = (0..pair_count)
        .map(|index| {
            ((index as f64 * last_anchor as f64 / denominator).round_ties_even() as usize)
                .min(last_anchor)
        })
        .collect::<Vec<_>>();
    let pairs = anchors
        .iter()
        .map(|&anchor| {
            [
                anchor.min(frame_count - 1),
                (anchor + 1).min(frame_count - 1),
            ]
        })
        .collect();
    Ok(AdjacentFramePairPlan {
        anchors,
        pairs,
        padded_frame_count,
    })
}

/// Distribute one request-wide pair budget across clips without crossing clip
/// boundaries. Every clip receives the reference minimum of two pairs, then
/// remaining pairs are assigned round-robin up to each clip's capacity.
pub fn allocate_inkling_pair_budgets(
    capacities: &[usize],
    max_pairs: usize,
) -> Result<Vec<usize>, VideoError> {
    if capacities.is_empty() {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: "Inkling video preparation requires at least one clip".into(),
        });
    }
    if capacities.len() > INKLING_MAX_VIDEO_CLIPS || capacities.len().saturating_mul(2) > max_pairs
    {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!(
                "Inkling accepts at most {} clips within its {max_pairs}-pair request budget",
                INKLING_MAX_VIDEO_CLIPS
            ),
        });
    }
    let normalized = capacities
        .iter()
        .map(|&capacity| capacity.max(2))
        .collect::<Vec<_>>();
    let mut allocated = vec![2; capacities.len()];
    let mut remaining = max_pairs - allocated.len() * 2;
    while remaining > 0 {
        let mut progressed = false;
        for (budget, &capacity) in allocated.iter_mut().zip(&normalized) {
            if *budget < capacity {
                *budget += 1;
                remaining -= 1;
                progressed = true;
                if remaining == 0 {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }
    Ok(allocated)
}

fn inkling_decoded_pixel_bytes(width: u32, height: u32, frames: usize) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(4)?
        .checked_mul(frames)
}

/// Build the chronological text/image part layout used for Inkling video.
pub fn timestamped_pair_messages(
    user_text: &str,
    timestamps: &[f64],
) -> Vec<InklingVideoPromptPart> {
    let mut parts = Vec::with_capacity(timestamps.len().saturating_mul(2).saturating_add(2));
    parts.push(InklingVideoPromptPart::Text(
        "Here is a video as a sequence of frames in chronological order.".into(),
    ));
    for timestamp in timestamps {
        parts.push(InklingVideoPromptPart::Text(format!(
            "frame at t={timestamp:.1}s:"
        )));
        parts.push(InklingVideoPromptPart::Image);
    }
    parts.push(InklingVideoPromptPart::Text(user_text.to_string()));
    parts
}

/// Frame sampling policy for callers that need checkpoint-specific video
/// bounds. The default preserves the historical Gemma/Kimi behavior: clamp to
/// the global `[FPS_MIN_FRAMES, FPS_MAX_FRAMES]` window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSamplingPolicy {
    pub min_frames: usize,
    pub max_frames: usize,
    pub frame_factor: usize,
    pub reject_over_max: bool,
    /// Keep every source frame up to `max_frames` when no FPS is requested.
    pub keep_all_without_target_fps: bool,
}

impl Default for FrameSamplingPolicy {
    fn default() -> Self {
        Self {
            min_frames: FPS_MIN_FRAMES,
            max_frames: FPS_MAX_FRAMES,
            frame_factor: FRAME_FACTOR,
            reject_over_max: false,
            keep_all_without_target_fps: false,
        }
    }
}

/// Frame-count knobs shared by every native-video decode path (issue #2399).
///
/// `--video-num-frames` replaces `--video-fps` sampling with an exact frame
/// count; `--video-min-frames` raises the floor the sampler starts from. One
/// `Copy` bundle keeps every CLI and worker helper that forwards the knobs from
/// growing two `Option<usize>` parameters each, and centralises the
/// [`FrameSamplingPolicy`] they imply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[must_use]
pub struct VideoFrameKnobs {
    /// Exact frame count replacing fps sampling (`--video-num-frames`).
    pub num_frames: Option<usize>,
    /// Sampling floor applied before the max-frames cap (`--video-min-frames`).
    pub min_frames: Option<usize>,
}

impl VideoFrameKnobs {
    /// The sampling policy these knobs imply: the requested floor, everything
    /// else at the historical Gemma/Kimi default.
    pub fn sampling_policy(self) -> FrameSamplingPolicy {
        self.apply_to(FrameSamplingPolicy::default())
    }

    /// Apply these knobs to a checkpoint-provided policy, keeping that
    /// checkpoint's own bounds and factor.
    ///
    /// `--video-min-frames` only ever raises the floor: a lower value than the
    /// checkpoint's own minimum would let a checkpoint that requires more
    /// frames receive fewer, so the engine-side minimum wins.
    pub fn apply_to(self, policy: FrameSamplingPolicy) -> FrameSamplingPolicy {
        match self.min_frames {
            Some(min_frames) => FrameSamplingPolicy {
                min_frames: min_frames.max(policy.min_frames),
                ..policy
            },
            None => policy,
        }
    }

    /// Clamp [`Self::num_frames`] to a native-video processor's own frame cap.
    ///
    /// A processor that takes no target count (the Gemma 4 VLM's
    /// `process_videos`, whose cap is `DEFAULT_VIDEO_NUM_FRAMES` = 32 for the
    /// shipped checkpoint) resamples whatever it is handed down to its own
    /// `video_num_frames`. A larger `--video-num-frames` therefore cannot be
    /// honored on that arm: decoding the extra frames only to drop them is
    /// ffmpeg time and peak memory spent on frames nothing ever encodes.
    ///
    /// The clamp lives here rather than at the call site so the resulting
    /// frame count is assertable without a checkpoint, a GPU or a decoder
    /// (issue #2399). A request at or below `cap` is returned unchanged, so a
    /// caller can detect a clamp by comparing [`Self::num_frames`].
    pub fn clamped_to_processor_cap(self, cap: usize) -> Self {
        Self {
            num_frames: self.num_frames.map(|requested| requested.min(cap)),
            ..self
        }
    }

    /// Decode `source` with these knobs, resolving the resource caps from the
    /// environment exactly as [`load_video_source`] does, charging `control`'s
    /// budget and downscaling to its pixel target (#3879).
    pub fn load_source(
        self,
        source: &VideoSource,
        target_fps: Option<f64>,
        control: DecodeControl<'_>,
    ) -> Result<Vec<DynamicImage>, VideoError> {
        load_video_source_sampled_controlled(
            source,
            target_fps,
            self.num_frames,
            self.sampling_policy(),
            &VideoLimits::from_env(),
            control,
        )
        .map(|sampled| sampled.frames)
    }
}

/// Default cap on source-video pixel count (width × height). Env var
/// `MLXCEL_VIDEO_MAX_PIXELS` overrides. Default = 4096 × 4096 = 16 777 216.
const DEFAULT_MAX_PIXELS: u64 = 4096 * 4096;

/// Default cap on source-video duration in seconds. Env var
/// `MLXCEL_VIDEO_MAX_DURATION_SEC` overrides. Default = 600 s (10 min).
const DEFAULT_MAX_DURATION_SEC: f64 = 600.0;

/// Default per-frame size cap for the PNG stream splitter. A single PNG frame
/// larger than this is almost certainly a malformed or malicious stream.
/// Env var `MLXCEL_VIDEO_MAX_PNG_FRAME_BYTES` overrides.
/// Default = 256 MiB.
const DEFAULT_MAX_PNG_FRAME_BYTES: usize = 256 * 1024 * 1024;

/// Resource caps for video decoding (resolution, duration, per-PNG-frame size).
///
/// Resolved once from the environment at the public entry point via
/// [`VideoLimits::from_env`] and threaded through the probe/extract path, so the
/// decode hot path never reads process-global `std::env`. This lets tests inject
/// explicit caps instead of calling `std::env::set_var`, which mutates the
/// process-global environment and races across the threaded test runner (and is
/// `unsafe` for exactly that reason) — see issue #103.
#[derive(Debug, Clone, Copy)]
pub struct VideoLimits {
    /// Max source pixel count (width × height).
    pub max_pixels: u64,
    /// Max source duration in seconds.
    pub max_duration_sec: f64,
    /// Max bytes accumulated for a single PNG frame before the stream is
    /// rejected as malformed.
    pub max_png_frame_bytes: usize,
}

impl Default for VideoLimits {
    /// The compile-time defaults (`DEFAULT_MAX_*`), used when the corresponding
    /// env var is unset or unparseable.
    fn default() -> Self {
        Self {
            max_pixels: DEFAULT_MAX_PIXELS,
            max_duration_sec: DEFAULT_MAX_DURATION_SEC,
            max_png_frame_bytes: DEFAULT_MAX_PNG_FRAME_BYTES,
        }
    }
}

impl VideoLimits {
    /// Resolve caps from `MLXCEL_VIDEO_MAX_{PIXELS,DURATION_SEC,PNG_FRAME_BYTES}`,
    /// each falling back to its compile-time default on a missing or unparseable
    /// value. This is the single place these env vars are read.
    pub fn from_env() -> Self {
        Self::from_raw(
            std::env::var("MLXCEL_VIDEO_MAX_PIXELS").ok().as_deref(),
            std::env::var("MLXCEL_VIDEO_MAX_DURATION_SEC")
                .ok()
                .as_deref(),
            std::env::var("MLXCEL_VIDEO_MAX_PNG_FRAME_BYTES")
                .ok()
                .as_deref(),
        )
    }

    /// Pure parser shared by [`from_env`](Self::from_env): maps already-fetched
    /// env strings to caps, falling back to the defaults. Kept env-free so it is
    /// unit-testable without mutating the process environment.
    fn from_raw(
        pixels: Option<&str>,
        duration_sec: Option<&str>,
        png_frame_bytes: Option<&str>,
    ) -> Self {
        let defaults = Self::default();
        Self {
            max_pixels: pixels
                .and_then(|v| v.parse().ok())
                .unwrap_or(defaults.max_pixels),
            max_duration_sec: duration_sec
                .and_then(|v| v.parse().ok())
                .unwrap_or(defaults.max_duration_sec),
            max_png_frame_bytes: png_frame_bytes
                .and_then(|v| v.parse().ok())
                .unwrap_or(defaults.max_png_frame_bytes),
        }
    }
}

/// PNG file format constants used by the single-pass stream splitter.
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNG_IEND_CHUNK_LEN: usize = 12; // 4-byte length + 4-byte "IEND" + 4-byte CRC

/// Recognised video extensions for [`is_video_file`]. Lowercased.
const VIDEO_EXTENSIONS: &[&str] = &[
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".mpg", ".mpeg",
];

/// Errors surfaced by the video pipeline.
#[derive(Debug, thiserror::Error)]
pub enum VideoError {
    /// `ffmpeg` is not on PATH. Callers can fall back gracefully.
    #[error("ffmpeg binary not found on PATH; install ffmpeg to enable video inputs")]
    FfmpegMissing,
    /// `ffprobe` is not on PATH (ships with ffmpeg).
    #[error("ffprobe binary not found on PATH; install ffmpeg to enable video inputs")]
    FfprobeMissing,
    /// Video file does not exist on disk.
    #[error("video file not found: {0}")]
    FileNotFound(PathBuf),
    /// `ffprobe` could not parse the video container.
    #[error("ffprobe failed for {path}: {message}")]
    Probe { path: PathBuf, message: String },
    /// `ffmpeg` failed to extract frames.
    #[error("ffmpeg frame extraction failed for {path}: {message}")]
    Extract { path: PathBuf, message: String },
    /// No frames were decoded (corrupt file or empty stream).
    #[error("no frames decoded from video {0}")]
    EmptyVideo(PathBuf),
    /// Generic I/O failure surfacing from an underlying `Command`.
    #[error("video I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    /// Decoded a frame but the bytes did not parse as a valid image.
    #[error("decoded frame from {path} is not a valid image: {source}")]
    Decode {
        path: PathBuf,
        #[source]
        source: image::ImageError,
    },
    /// Source video resolution exceeds the configured cap.
    ///
    /// Set env var `MLXCEL_VIDEO_MAX_PIXELS` to raise or lower the limit.
    #[error(
        "video source resolution {width}x{height} ({pixels} pixels) exceeds the cap of \
         {max_pixels} pixels (set MLXCEL_VIDEO_MAX_PIXELS to override)"
    )]
    ResolutionTooLarge {
        width: u32,
        height: u32,
        pixels: u64,
        max_pixels: u64,
    },
    /// Source video duration exceeds the configured cap.
    ///
    /// Set env var `MLXCEL_VIDEO_MAX_DURATION_SEC` to raise or lower the limit.
    #[error(
        "video duration {seconds:.1}s exceeds the cap of {max_seconds:.1}s \
         (set MLXCEL_VIDEO_MAX_DURATION_SEC to override)"
    )]
    DurationTooLong { seconds: f64, max_seconds: f64 },
    /// The caller requested fail-closed frame sampling and the unclamped
    /// requested sample count exceeds the model's declared maximum.
    #[error(
        "video sampling requested {requested_frames} frame(s), exceeding max_frames={max_frames}; \
         lower --fps or use a shorter clip"
    )]
    SampledFramesTooMany {
        requested_frames: usize,
        max_frames: usize,
    },
    /// The request's decoded frames would exceed its decoded-video byte budget
    /// ([`VideoDecodeBudget`], #3879). Raised after sampling is planned and
    /// before ffmpeg starts. The message starts with
    /// [`VIDEO_DECODE_BUDGET_EXCEEDED`] and names no path, so the server can
    /// return it to the client as a 400.
    #[error(
        "video decode budget exceeded: {frames} frame(s) decoded at {width}x{height} bring the \
         request to {requested_bytes} bytes, over the {allowed_bytes}-byte limit; {hint}"
    )]
    DecodeBudgetExceeded {
        path: PathBuf,
        frames: usize,
        width: u32,
        height: u32,
        requested_bytes: u64,
        allowed_bytes: u64,
        hint: &'static str,
    },
}

// ─── RAII drop guard ────────────────────────────────────────────────────────

/// Panic-safe RAII guard that deletes a temporary file when dropped.
///
/// Construct with [`TempFile::new`] after the file has been created. The
/// guard is intentionally transparent — callers borrow the inner path via
/// [`TempFile::path`] to pass it to `ffmpeg` or other callers, then let
/// the guard go out of scope (or be dropped explicitly) when done.
///
/// If `fs::remove_file` fails on drop a warning is emitted but the error is
/// otherwise swallowed — temp-file cleanup failure is not fatal.
///
/// # Example
/// ```no_run
/// use std::path::PathBuf;
/// use mlxcel::multimodal::video::TempFile;
///
/// let tmp = TempFile::new(PathBuf::from("/tmp/mlxcel-video-abc123.mp4"));
/// let path = tmp.path(); // borrow to ffmpeg
/// // drop(tmp) removes the file, even if earlier code panicked.
/// ```
#[derive(Debug)]
pub struct TempFile {
    path: PathBuf,
}

impl TempFile {
    /// Wrap an already-created temporary file path in the guard.
    #[must_use]
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    /// Borrow the inner path for passing to subprocesses or I/O functions.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_file(&self.path) {
            // Only warn if the file still exists — it may have been cleaned up
            // already by an earlier success path.
            if self.path.exists() {
                tracing::warn!("TempFile: failed to remove {:?}: {}", self.path, err);
            }
        }
    }
}

/// RAII guard for a private per-run directory under the system temp
/// directory: created mode 0700 on Unix, and removed together with everything
/// in it when the guard drops (issue #1766).
///
/// [`TempFile`] guards one file and leaves its mode to whoever created it. The
/// CLI video-frames fallback writes a whole clip's worth of decoded frames, and
/// a default-mode file in a shared `/tmp` (0644 minus umask) lets any local
/// user read the frames of a private clip for as long as the run lasts. The
/// 0700 directory keeps other users out, and [`Self::write_file`] creates each
/// file 0600 as well, so neither layer depends on the other holding.
///
/// Built on `std` rather than the `tempfile` crate, which is a dev-dependency
/// only.
///
/// Used by: `commands::generate::CliVideoFrames` (CLI video-frames fallback)
/// and `server::media` (native-video data URI and HTTP materialization).
#[derive(Clone, Debug)]
pub struct PrivateTempDir {
    inner: std::sync::Arc<PrivateTempDirInner>,
}

#[derive(Debug)]
struct PrivateTempDirInner {
    path: PathBuf,
}

impl PrivateTempDir {
    /// Create `<system temp dir>/<prefix>-<uuid>`.
    ///
    /// # Errors
    /// Refuses a `prefix` that is not a plain file name, since a separator or
    /// `..` would put the directory somewhere other than directly under the
    /// temp directory, possibly inside a directory another user controls.
    /// Otherwise returns the I/O error from creating the directory. The create
    /// is exclusive, so an entry already at that path, a planted symlink
    /// included, is an error rather than something to reuse.
    pub fn create(prefix: &str) -> io::Result<Self> {
        require_plain_file_name(prefix)?;
        let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(&path)?;
        Ok(Self {
            inner: std::sync::Arc::new(PrivateTempDirInner { path }),
        })
    }

    /// Borrow the directory path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// Write `bytes` to a new file called `name` inside the directory, created
    /// mode 0600 on Unix, and return its path.
    ///
    /// # Errors
    /// Refuses a `name` that is not a plain file name (a separator, `..`, or
    /// an absolute path would place the file outside the directory), refuses
    /// to overwrite an existing entry, and otherwise returns the I/O error
    /// from creating or writing the file.
    pub fn write_file(&self, name: &str, bytes: &[u8]) -> io::Result<PathBuf> {
        use std::io::Write as _;

        require_plain_file_name(name)?;
        let path = self.path().join(name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(&path)?.write_all(bytes)?;
        Ok(path)
    }
}

impl Drop for PrivateTempDirInner {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.path)
            && self.path.exists()
        {
            tracing::warn!("PrivateTempDir: failed to remove {:?}: {}", self.path, err);
        }
    }
}

/// Refuse anything but a single, plain path component: no separator, no `.`
/// or `..`, no root, not empty. `Path::join` replaces the base outright for an
/// absolute component, so a name that fails this check could land anywhere.
fn require_plain_file_name(name: &str) -> io::Result<()> {
    if Path::new(name).file_name().and_then(|file| file.to_str()) == Some(name) {
        Ok(())
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name:?} is not a plain file name"),
        ))
    }
}

// ─── VideoSource: TOCTOU-safe video handle ─────────────────────

/// A video input that can be safely passed to `ffmpeg` / `ffprobe` without
/// re-opening by path.
///
/// On Unix, the [`VideoSource::Fd`] variant carries an owned read-only file
/// descriptor produced by [`crate::server::media::extract_chat_video_paths`]
/// after canonicalisation, allowlist prefix checks, regular-file stats, and
/// extension filtering have all succeeded. The fd is then surrendered to
/// ffmpeg via `/dev/fd/N` so ffmpeg never re-opens the underlying path.
/// This closes the TOCTOU window where an attacker with write access inside
/// an allowlisted directory could swap the validated file for a symlink to
/// `/etc/passwd` (or another out-of-sandbox secret) between the resolver's
/// `canonicalize` call and ffmpeg's `open`.
///
/// The [`VideoSource::Path`] variant remains for callers that legitimately
/// need path-based access — most importantly the `mlxcel` CLI, which receives
/// paths from `--video` flags chosen by the operator at the local terminal
/// and is not running in a multi-tenant, untrusted-input setting.
///
/// On non-Unix platforms only the `Path` variant is constructible; the fd
/// path is gated behind `#[cfg(unix)]` because `/dev/fd/N` is a Unix-only
/// kernel interface. This is acceptable because mlxcel server's threat
/// model targets Linux and macOS deployments only.
#[derive(Debug)]
pub enum VideoSource {
    /// A bare filesystem path. Subprocesses re-open this path. Suitable for
    /// trusted-input contexts (CLI arguments, internal callers).
    Path(PathBuf),

    /// An owned read-only file descriptor plus the canonical path it was
    /// opened from (the path is retained for diagnostics only — subprocesses
    /// receive `/dev/fd/N`, never the canonical path). Available on Unix
    /// targets only (Linux, macOS).
    #[cfg(unix)]
    Fd {
        /// The owned read-only file descriptor. Closed when [`VideoSource`]
        /// drops. The fd is opened with `O_CLOEXEC` set on the parent side;
        /// the cloexec flag is cleared inside [`Command::pre_exec`] before
        /// the child execs ffmpeg/ffprobe so the fd is inherited by the
        /// child and `/dev/fd/N` resolves successfully.
        fd: OwnedFd,
        /// Canonical path the fd was opened from. Used solely for error
        /// messages and the resolved-path piece of `(path, fps)` tuples
        /// returned to callers that still need a path-shaped identity. The
        /// path is never opened again.
        canonical: PathBuf,
    },
}

impl VideoSource {
    /// Construct a path-only video source. Used by CLI / non-allowlist
    /// callers and on non-Unix targets.
    #[must_use]
    pub fn from_path(path: PathBuf) -> Self {
        VideoSource::Path(path)
    }

    /// Construct an fd-backed video source from an already-opened
    /// [`OwnedFd`] and its canonical path. Unix only.
    #[cfg(unix)]
    #[must_use]
    pub fn from_fd(fd: OwnedFd, canonical: PathBuf) -> Self {
        VideoSource::Fd { fd, canonical }
    }

    /// Return the canonical path identity of this source.
    ///
    /// For [`VideoSource::Path`] this is the input path verbatim. For the
    /// Unix fd variant this is the canonical path the fd was originally
    /// opened from — used for error messages and as a stable identifier
    /// the rest of the request handler can carry around. **Do not pass
    /// this to a subprocess** when the source is fd-backed: the subprocess
    /// must receive `/dev/fd/N` (see [`VideoSource::ffmpeg_input`]) so it
    /// reads from the validated open file description rather than the
    /// path, which an attacker could have swapped post-resolution.
    #[must_use]
    pub fn canonical_path(&self) -> &Path {
        match self {
            VideoSource::Path(p) => p.as_path(),
            #[cfg(unix)]
            VideoSource::Fd { canonical, .. } => canonical.as_path(),
        }
    }

    /// Return the input string to pass to `ffmpeg -i` / `ffprobe`.
    ///
    /// For [`VideoSource::Path`] this is the path as a [`PathBuf`]. For the
    /// Unix fd variant this is `/dev/fd/N` where `N` is the integer fd. On
    /// Linux the kernel resolves `/dev/fd/N` via the magic-symlink in
    /// `/proc/self/fd`; on macOS `/dev/fd/N` is a built-in special device.
    /// Both yield a new file description bound to the same underlying open
    /// file, so the child ffmpeg process reads the bytes of the file the
    /// parent already validated.
    fn ffmpeg_input(&self) -> PathBuf {
        match self {
            VideoSource::Path(p) => p.clone(),
            #[cfg(unix)]
            VideoSource::Fd { fd, .. } => PathBuf::from(format!("/dev/fd/{}", fd.as_raw_fd())),
        }
    }

    /// Return `true` when this source carries a writable fd whose offset
    /// must be reset before each subprocess. The path-variant has no such
    /// requirement (each subprocess opens the file fresh, with its own
    /// offset).
    #[cfg(unix)]
    fn needs_offset_reset(&self) -> bool {
        matches!(self, VideoSource::Fd { .. })
    }

    /// Reset the file offset of the fd (if any) to 0 before invoking a
    /// subprocess.
    ///
    /// On Linux, opening `/dev/fd/N` from a child process duplicates the
    /// **same open file description** as the parent's master fd (per
    /// `proc(5)`: "the new file descriptor refers to the same OFD as the
    /// corresponding entry in /proc/[pid]/fd, and thus shares the same file
    /// offset"). macOS `/dev/fd/N` follows the same dup-style semantics.
    /// Consequently a previous ffprobe invocation that left the offset at
    /// the end of the moov atom would cause the next ffmpeg invocation to
    /// read from that offset rather than from byte 0.
    ///
    /// We seek the master fd back to 0 in the parent before each spawn so
    /// each ffmpeg/ffprobe child sees the file from the start.
    #[cfg(unix)]
    fn rewind(&self) -> io::Result<()> {
        if let VideoSource::Fd { fd, .. } = self {
            // SAFETY: `lseek` on a valid raw fd is async-signal-safe and
            // does not invalidate the OwnedFd. The fd is still owned by
            // `self`; the libc call only adjusts kernel-side offset state.
            let raw = fd.as_raw_fd();
            let r = unsafe { libc::lseek(raw, 0, libc::SEEK_SET) };
            if r < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }

    /// Configure a [`Command`] so the child can read from this source.
    ///
    /// For [`VideoSource::Path`] this is a no-op — the child receives the
    /// path on the command line and opens it via the normal path-lookup
    /// rules. For the Unix fd variant this installs a `pre_exec` hook
    /// that clears `FD_CLOEXEC` on the inherited fd so the kernel keeps
    /// the fd open across `execve`, and the child can then `open(/dev/fd/N)`
    /// successfully.
    #[cfg(unix)]
    fn configure_child(&self, command: &mut Command) {
        if let VideoSource::Fd { fd, .. } = self {
            use std::os::unix::process::CommandExt;
            let raw_fd = fd.as_raw_fd();
            // SAFETY: This closure is executed in the child process after
            // `fork()` and before `execve()`. In this single-threaded
            // post-fork environment, only async-signal-safe functions may
            // be called (POSIX.1-2017 §2.4.3). The contract is met:
            //
            // 1. `libc::fcntl(F_GETFD)` / `libc::fcntl(F_SETFD, ...)` are
            //    listed in the POSIX async-signal-safe table (they perform a
            //    pure kernel-side fd-flags read/write with no heap interaction).
            //
            // 2. `io::Error::last_os_error()` reads `errno` and stores the
            //    integer value in an `io::Error` struct. Despite the `Error`
            //    wrapper, this particular constructor **does not allocate**:
            //    `io::Error::from_raw_os_error` stores the `i32` inline and
            //    only wraps it in a heap-allocated message on `Display`/`Debug`
            //    formatting, which does not happen in the pre-exec closure.
            //    The return path therefore satisfies the no-malloc constraint.
            //
            // 3. The captured `raw_fd` is a plain `i32` (copy type). No Rust
            //    drop glue runs for it in the child, so there is no risk of a
            //    double-free or destructor calling allocator functions.
            //
            // 4. Only the child's fd table is mutated; `fork` copies the fd
            //    table by value so the parent's `OwnedFd` is unaffected.
            unsafe {
                command.pre_exec(move || {
                    let flags = libc::fcntl(raw_fd, libc::F_GETFD);
                    if flags < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    let new_flags = flags & !libc::FD_CLOEXEC;
                    if libc::fcntl(raw_fd, libc::F_SETFD, new_flags) < 0 {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
    }

    /// Configure a child Command on non-Unix platforms.
    ///
    /// No-op shim so the call sites in [`probe_video`] and
    /// [`extract_frames_single_pass`] do not need explicit cfg gating.
    /// Constructing a [`VideoSource::Fd`] is impossible on non-Unix targets,
    /// so all paths reduce to the path-only variant.
    #[cfg(not(unix))]
    fn configure_child(&self, _command: &mut Command) {}
}

impl From<PathBuf> for VideoSource {
    fn from(path: PathBuf) -> Self {
        VideoSource::Path(path)
    }
}

impl From<&Path> for VideoSource {
    fn from(path: &Path) -> Self {
        VideoSource::Path(path.to_path_buf())
    }
}

// ─── Helper functions ────────────────────────────────────────────────────────

/// Round `value` to the nearest multiple of `factor`. Mirrors
/// `round_by_factor` from `video_generate.py` (mlx-vlm `utils.py` `_round`),
/// whose Python `round` breaks a tie towards the even neighbour: 5 frames at
/// factor 2 is 2.5 multiples and becomes 4, not 6.
#[inline]
fn round_by_factor(value: f64, factor: usize) -> usize {
    let factor_f = factor as f64;
    ((value / factor_f).round_ties_even() as usize) * factor
}

/// Floor `value` to the nearest multiple of `factor` from below. Mirrors
/// `floor_by_factor`.
#[inline]
fn floor_by_factor(value: f64, factor: usize) -> usize {
    let factor_f = factor as f64;
    ((value / factor_f).floor() as usize) * factor
}

/// Ceil `value` to the nearest multiple of `factor` from above. Mirrors
/// `ceil_by_factor`.
#[inline]
fn ceil_by_factor(value: f64, factor: usize) -> usize {
    let factor_f = factor as f64;
    ((value / factor_f).ceil() as usize) * factor
}

/// Return true when `path` has a video file extension.
///
/// Detection is purely extension-based and does not open the file. Used by
/// the CLI to dispatch between image and video preprocessing without a
/// container probe round-trip.
#[must_use]
pub fn is_video_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_lowercase();
    VIDEO_EXTENSIONS.iter().any(|ext| lower.ends_with(ext))
}

/// Compute the number of frames to sample given the source video's frame
/// count and FPS, with optional caller-supplied target FPS / explicit
/// frame count overrides. Mirrors upstream `smart_nframes`.
///
/// Behavior:
/// - When `target_nframes == Some(n)`, returns `round_by_factor(n,
///   FRAME_FACTOR)` clamped to `[FRAME_FACTOR, total_frames]`.
/// - Otherwise computes `total_frames / video_fps * target_fps`, clamps
///   to `[FPS_MIN_FRAMES, min(FPS_MAX_FRAMES, total_frames)]`, then
///   floors to a multiple of `FRAME_FACTOR`.
///
/// # Errors
/// Returns `Err` when:
/// - `total_frames < FRAME_FACTOR` (can't sample at least 2 frames).
/// - The clamped result still does not fit in `[FRAME_FACTOR, total_frames]`.
pub fn smart_nframes(
    total_frames: usize,
    video_fps: f64,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
) -> Result<usize, VideoError> {
    smart_nframes_with_policy(
        total_frames,
        video_fps,
        target_fps,
        target_nframes,
        FrameSamplingPolicy::default(),
    )
}

/// Compute sampled frame count with caller-supplied bounds.
///
/// When `reject_over_max` is true, the requested rounded sample count is
/// rejected instead of clamped whenever it exceeds `max_frames`. This is used
/// by Qwen-VL, whose processor sidecar treats `max_frames` as a named request
/// limit rather than a silent truncation point.
pub fn smart_nframes_with_policy(
    total_frames: usize,
    video_fps: f64,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
) -> Result<usize, VideoError> {
    let frame_factor = policy.frame_factor.max(1);
    if total_frames < frame_factor {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!(
                "video has only {total_frames} frame(s); need at least {frame_factor}"
            ),
        });
    }

    let min_frames = policy.min_frames.max(frame_factor);
    let max_frames = policy.max_frames.max(min_frames);

    if let Some(n) = target_nframes {
        let nframes = round_by_factor(n as f64, frame_factor);
        if policy.reject_over_max && nframes > max_frames {
            return Err(VideoError::SampledFramesTooMany {
                requested_frames: nframes,
                max_frames,
            });
        }
        if nframes < frame_factor || nframes > total_frames {
            return Err(VideoError::Extract {
                path: PathBuf::new(),
                message: format!("nframes={nframes} out of range [{frame_factor}, {total_frames}]"),
            });
        }
        return Ok(nframes);
    }

    let raw = if target_fps.is_none() && policy.keep_all_without_target_fps {
        total_frames as f64
    } else {
        let fps = target_fps.unwrap_or(DEFAULT_FPS);
        if fps <= 0.0 {
            return Err(VideoError::Extract {
                path: PathBuf::new(),
                message: format!("target fps must be > 0; got {fps}"),
            });
        }
        let video_fps_safe = if video_fps > 0.0 { video_fps } else { 1.0 };
        total_frames as f64 / video_fps_safe * fps
    };
    let requested = ceil_by_factor(raw, frame_factor)
        .max(ceil_by_factor(min_frames as f64, frame_factor))
        .min(total_frames);
    if policy.reject_over_max && requested > max_frames {
        return Err(VideoError::SampledFramesTooMany {
            requested_frames: requested,
            max_frames,
        });
    }

    let max_cap = ceil_by_factor(min_frames as f64, frame_factor).max(frame_factor);
    let upper = floor_by_factor(max_frames.min(total_frames) as f64, frame_factor);
    let upper = upper.max(max_cap);

    let bounded = raw
        .max(max_cap as f64)
        .min(upper as f64)
        .min(total_frames as f64);
    let nframes = floor_by_factor(bounded, frame_factor);
    let nframes = nframes.max(frame_factor).min(total_frames);
    if !(frame_factor..=total_frames).contains(&nframes) {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!("nframes={nframes} out of range [{frame_factor}, {total_frames}]"),
        });
    }
    Ok(nframes)
}

/// Return true if `ffmpeg` and `ffprobe` are both invokable. Cached with
/// `OnceLock` so repeated calls do not re-fork.
pub fn ffmpeg_available() -> bool {
    use std::sync::OnceLock;
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let ff = Command::new("ffmpeg")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let fp = Command::new("ffprobe")
            .arg("-version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        ff && fp
    })
}

/// Full metadata returned by [`probe_video`].
///
/// Fields beyond `total_frames` and `fps` are used for cap checks during
/// probing; `width`, `height`, and `duration_sec` are stored for potential
/// caller inspection but are currently only read inside `probe_video` itself.
#[derive(Debug, Clone)]
struct VideoMeta {
    total_frames: usize,
    fps: f64,
    /// Source width in pixels. Used for the resolution cap check.
    #[allow(dead_code)]
    width: u32,
    /// Source height in pixels. Used for the resolution cap check.
    #[allow(dead_code)]
    height: u32,
    /// Source duration in seconds. Used for the duration cap check.
    #[allow(dead_code)]
    duration_sec: f64,
}

/// Probe a video container with `ffprobe`, returning full metadata.
///
/// Rejects inputs whose resolution or duration exceed the configured caps
/// before returning. The caps are read from environment variables once per
/// process:
///
/// - `MLXCEL_VIDEO_MAX_PIXELS` — product of width × height (default 16 777 216)
/// - `MLXCEL_VIDEO_MAX_DURATION_SEC` — duration in seconds (default 600)
///
/// Accepts a [`VideoSource`] so the resolver in `src/server/media.rs` can
/// pass an opened fd instead of the canonical path. The fd
/// path closes the TOCTOU window between the resolver's `canonicalize`
/// and ffmpeg's `open`.
fn probe_video(source: &VideoSource, limits: &VideoLimits) -> Result<VideoMeta, VideoError> {
    let canonical_path = source.canonical_path();
    // For path-variant sources we still verify the path exists; for fd-variant
    // sources the fd was opened by the resolver and the file is guaranteed
    // accessible (we are reading from the open file description, not the path).
    if matches!(source, VideoSource::Path(_)) && !canonical_path.exists() {
        return Err(VideoError::FileNotFound(canonical_path.to_path_buf()));
    }
    // Reset the master fd offset to 0 (no-op for path sources) so ffprobe
    // sees the file from the beginning even if a previous probe invocation
    // had left the offset advanced. See `VideoSource::rewind` for rationale.
    #[cfg(unix)]
    if source.needs_offset_reset()
        && let Err(err) = source.rewind()
    {
        return Err(VideoError::Io {
            path: canonical_path.to_path_buf(),
            source: err,
        });
    }

    let mut cmd = Command::new("ffprobe");
    cmd.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,avg_frame_rate,r_frame_rate,duration,width,height",
        "-of",
        "default=noprint_wrappers=1",
    ])
    .arg(source.ffmpeg_input());
    source.configure_child(&mut cmd);
    crate::server::stop_signals::unblock_in_child(&mut cmd);
    let output = cmd.output().map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            VideoError::FfprobeMissing
        } else {
            VideoError::Io {
                path: canonical_path.to_path_buf(),
                source: err,
            }
        }
    })?;
    if !output.status.success() {
        return Err(VideoError::Probe {
            path: canonical_path.to_path_buf(),
            message: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    let text = String::from_utf8_lossy(&output.stdout);

    let mut nb_frames: Option<usize> = None;
    let mut avg_fps: Option<f64> = None;
    let mut r_fps: Option<f64> = None;
    let mut duration: Option<f64> = None;
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;

    for line in text.lines() {
        let Some((key, raw_value)) = line.split_once('=') else {
            continue;
        };
        let value = raw_value.trim();
        match key.trim() {
            "nb_frames" => {
                if let Ok(n) = value.parse::<usize>() {
                    nb_frames = Some(n);
                }
            }
            "avg_frame_rate" => avg_fps = parse_rational(value),
            "r_frame_rate" => r_fps = parse_rational(value),
            "duration" => {
                if let Ok(d) = value.parse::<f64>() {
                    duration = Some(d);
                }
            }
            "width" => {
                if let Ok(w) = value.parse::<u32>() {
                    width = Some(w);
                }
            }
            "height" => {
                if let Ok(h) = value.parse::<u32>() {
                    height = Some(h);
                }
            }
            _ => {}
        }
    }

    let fps = avg_fps
        .or(r_fps)
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(1.0);

    apply_probe_caps(
        canonical_path,
        nb_frames,
        fps,
        width,
        height,
        duration,
        limits,
    )
}

/// Enforce resolution and duration caps on raw ffprobe field values, returning
/// a validated [`VideoMeta`].
///
/// This function is separated from [`probe_video`] so that unit tests can
/// exercise the fail-closed sentinel behaviour with hand-crafted inputs,
/// without needing a real video file or a real `ffprobe` invocation.
///
/// ## Fail-closed defaults
///
/// - `width` / `height` missing → `u32::MAX` so the pixel cap trips.
/// - `duration` missing or non-finite → `+∞` so the duration cap trips.
///
/// Pixel overflow is prevented by `saturating_mul` so `u32::MAX × u32::MAX`
/// saturates to `u64::MAX` rather than wrapping back to `0`.
fn apply_probe_caps(
    path: &Path,
    nb_frames: Option<usize>,
    fps: f64,
    width: Option<u32>,
    height: Option<u32>,
    duration: Option<f64>,
    limits: &VideoLimits,
) -> Result<VideoMeta, VideoError> {
    // If ffprobe did not report duration, default to +∞ so the duration cap
    // trips immediately rather than silently bypassing the check.
    let duration_sec = duration
        .filter(|d| d.is_finite() && *d > 0.0)
        .unwrap_or(f64::INFINITY);

    // Some containers return nb_frames="N/A". Fall back to duration*fps.
    // When duration_sec is +∞ (missing field) this branch is skipped and the
    // error below fires, but the guard keeps the logic explicit.
    let total_frames = if let Some(n) = nb_frames.filter(|n| *n > 0) {
        n
    } else if duration_sec.is_finite() && duration_sec > 0.0 {
        ((duration_sec * fps).round() as usize).max(1)
    } else {
        return Err(VideoError::Probe {
            path: path.to_path_buf(),
            message: "could not determine frame count from ffprobe".to_string(),
        });
    };

    // If ffprobe did not report width or height, default to u32::MAX so that
    // the pixel cap (default 16M) trips immediately rather than silently
    // bypassing the resolution guard.
    let w = width.unwrap_or(u32::MAX);
    let h = height.unwrap_or(u32::MAX);

    // ── Resolution cap check ─────────────────────────────────────────────
    let max_pixels = limits.max_pixels;
    // Use saturating_mul so that u32::MAX * u32::MAX saturates to u64::MAX
    // instead of overflowing back to 0 and silently bypassing the cap.
    let pixels = (w as u64).saturating_mul(h as u64);
    if pixels > max_pixels {
        return Err(VideoError::ResolutionTooLarge {
            width: w,
            height: h,
            pixels,
            max_pixels,
        });
    }

    // ── Duration cap check ───────────────────────────────────────────────
    let max_duration = limits.max_duration_sec;
    if duration_sec > max_duration {
        return Err(VideoError::DurationTooLong {
            seconds: duration_sec,
            max_seconds: max_duration,
        });
    }

    Ok(VideoMeta {
        total_frames,
        fps,
        width: w,
        height: h,
        duration_sec,
    })
}

/// Parse `"30000/1001"` style rationals returned by ffprobe.
fn parse_rational(value: &str) -> Option<f64> {
    if let Some((num, den)) = value.split_once('/') {
        let num: f64 = num.trim().parse().ok()?;
        let den: f64 = den.trim().parse().ok()?;
        if den.abs() < f64::EPSILON {
            None
        } else {
            Some(num / den)
        }
    } else {
        value.parse().ok()
    }
}

/// Decode a video file and return uniformly-sampled frames as RGB images.
///
/// This function invokes `ffmpeg` exactly **once** per video. Frames are
/// streamed out of ffmpeg's stdout as a concatenated PNG sequence (using
/// `-f image2pipe -vcodec png`). The PNG frame boundaries are detected by
/// the [`split_png_stream`] parser, which reads the stream byte-by-byte
/// looking for PNG IEND chunk terminators. Each decoded [`DynamicImage`] is
/// pushed into the result vector before the next frame is decoded, so peak
/// memory during extraction is approximately one frame at a time.
///
/// Sampling matches the upstream Python pipeline:
/// 1. Probe `total_frames`, `video_fps`, `width`, `height`, and `duration`
///    via `ffprobe`, applying resolution and duration caps.
/// 2. Compute `nframes = smart_nframes(total_frames, video_fps, target_fps, ..)`.
/// 3. Build a `select` filter expression to extract exactly the desired frames.
/// 4. Pipe all selected frames through a single `ffmpeg` invocation.
///
/// # Resolution and duration caps
///
/// The input is rejected early (before any decode work) if:
/// - `width × height > MLXCEL_VIDEO_MAX_PIXELS` (default 16 777 216)
/// - `duration > MLXCEL_VIDEO_MAX_DURATION_SEC` (default 600)
///
/// Both caps are configurable via environment variables.
///
/// # Errors
/// Returns [`VideoError`] when `ffmpeg`/`ffprobe` is missing, the file
/// does not exist, the container cannot be probed, a cap is exceeded, or
/// no frames can be decoded.
///
/// # Async warning
/// This function blocks the calling thread while running `ffprobe` and
/// `ffmpeg` subprocesses and reading their stdout. Callers running inside an
/// async runtime (e.g. Tokio) **must** wrap this call in
/// `tokio::task::spawn_blocking` to avoid starving the executor:
///
/// ```ignore
/// let frames = tokio::task::spawn_blocking(move || {
///     mlxcel::multimodal::video::load_video(&path, target_fps, target_nframes)
/// }).await??;
/// ```
///
/// # Path vs fd input
///
/// This function operates on a [`Path`]. Server callers that source the
/// video from an untrusted user request should instead use
/// [`load_video_source`] with a [`VideoSource::Fd`] produced by the media
/// resolver — that closes the canonicalize → ffmpeg-open TOCTOU window
/// described in `extract_chat_video_paths_with_allowlist`.
pub fn load_video(
    path: &Path,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
) -> Result<Vec<DynamicImage>, VideoError> {
    let source = VideoSource::from_path(path.to_path_buf());
    load_video_source(&source, target_fps, target_nframes)
}

/// Like [`load_video`] but with explicit resource [`VideoLimits`] instead of
/// resolving them from the environment.
pub fn load_video_with_limits(
    path: &Path,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    limits: &VideoLimits,
) -> Result<Vec<DynamicImage>, VideoError> {
    let source = VideoSource::from_path(path.to_path_buf());
    load_video_source_with_limits(&source, target_fps, target_nframes, limits)
}

/// Decode a [`VideoSource`] into uniformly-sampled frames.
///
/// Equivalent to [`load_video`] but accepts a [`VideoSource`] so the
/// fd-backed variant (used by the chat-completion video resolver) can pipe the file through `/dev/fd/N` instead of re-opening the
/// canonical path. See [`VideoSource`] for the security rationale.
pub fn load_video_source(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
) -> Result<Vec<DynamicImage>, VideoError> {
    load_video_source_with_limits(source, target_fps, target_nframes, &VideoLimits::from_env())
}

/// Like [`load_video_source`] but with explicit resource [`VideoLimits`]
/// instead of resolving them from the environment. Lets callers (and tests)
/// pin the caps deterministically; [`load_video_source`] is the env-resolving
/// convenience wrapper over this.
pub fn load_video_source_with_limits(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    limits: &VideoLimits,
) -> Result<Vec<DynamicImage>, VideoError> {
    load_video_source_with_policy(
        source,
        target_fps,
        target_nframes,
        FrameSamplingPolicy::default(),
        limits,
    )
}

/// Like [`load_video_source_with_limits`], with caller-supplied frame sampling
/// bounds.
pub fn load_video_source_with_policy(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
) -> Result<Vec<DynamicImage>, VideoError> {
    load_video_source_with_policy_and_budget(
        source,
        target_fps,
        target_nframes,
        policy,
        limits,
        None,
    )
}

/// Frames sampled from one clip together with the timing needed to place
/// them on the source timeline (#2402).
///
/// `frame_indices[i]` is the source frame index that produced `frames[i]`, and
/// `source_fps` is the probed frame rate of the container. Frame time in
/// seconds is `frame_indices[i] / source_fps`, which stays correct when the
/// sampler resamples a clip at a rate other than the one requested.
/// `total_frames` is the probed frame count of the source clip.
pub struct SampledVideo {
    pub frames: Vec<DynamicImage>,
    pub frame_indices: Vec<usize>,
    pub source_fps: f64,
    pub total_frames: usize,
}

impl SampledVideo {
    /// Frame rate of the sampled frames over the source timeline:
    /// `frame_indices.len() / total_frames * source_fps`.
    ///
    /// This is transformers' `VideoMetadata.sampled_fps`, the value the
    /// Qwen2.5-VL reference processor turns into `second_per_grid_ts`
    /// (Blaizzy/mlx-vlm#2760). It describes the frames that were encoded, so
    /// it differs from the requested fps whenever the sampler rounds the frame
    /// count or a `num_frames` request fixes it.
    ///
    /// Errors when no frame was sampled, when the source frame count is zero,
    /// or when the result is not a positive finite rate.
    pub fn sampled_fps(&self) -> anyhow::Result<f64> {
        if self.frame_indices.is_empty() {
            anyhow::bail!("sampled fps is undefined for a clip with no sampled frames");
        }
        if self.total_frames == 0 {
            anyhow::bail!("sampled fps is undefined for a clip with zero source frames");
        }
        let sampled_fps =
            self.frame_indices.len() as f64 / self.total_frames as f64 * self.source_fps;
        if !sampled_fps.is_finite() || sampled_fps <= 0.0 {
            anyhow::bail!(
                "sampled fps must be positive and finite, got {sampled_fps} from {} sampled \
                 frame(s) of {} at {} fps",
                self.frame_indices.len(),
                self.total_frames,
                self.source_fps
            );
        }
        Ok(sampled_fps)
    }
}

/// Like [`load_video_source_with_policy`], but keeps the source frame indices
/// and the probed frame rate beside the frames.
pub fn load_video_source_sampled_with_policy(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
) -> Result<SampledVideo, VideoError> {
    load_video_source_sampled_with_policy_and_budget(
        source,
        target_fps,
        target_nframes,
        policy,
        limits,
        None,
    )
}

/// Like [`load_video_source_with_policy`], with an optional aggregate budget
/// for decoded frames. The budget uses four bytes per source pixel and is
/// checked after sampling is planned but before ffmpeg starts decoding.
pub fn load_video_source_with_policy_and_budget(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
) -> Result<Vec<DynamicImage>, VideoError> {
    load_video_source_sampled_with_policy_and_budget(
        source,
        target_fps,
        target_nframes,
        policy,
        limits,
        max_decoded_bytes,
    )
    .map(|sampled| sampled.frames)
}

/// Like [`load_video_source_with_policy_and_budget`], returning the sampled
/// frames with their source indices and the probed frame rate.
pub fn load_video_source_sampled_with_policy_and_budget(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
) -> Result<SampledVideo, VideoError> {
    load_video_source_sampled_impl(
        source,
        target_fps,
        target_nframes,
        policy,
        limits,
        max_decoded_bytes,
        DecodeControl::UNBOUNDED,
    )
}

/// Like [`load_video_source_sampled_with_policy`], charging `control`'s
/// request-wide budget and downscaling each frame to its pixel target while
/// ffmpeg decodes (#3879). The budget is reserved at the decoded size, after
/// sampling is planned and before ffmpeg starts.
pub fn load_video_source_sampled_controlled(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
    control: DecodeControl<'_>,
) -> Result<SampledVideo, VideoError> {
    load_video_source_sampled_impl(
        source,
        target_fps,
        target_nframes,
        policy,
        limits,
        None,
        control,
    )
}

fn load_video_source_sampled_impl(
    source: &VideoSource,
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
    control: DecodeControl<'_>,
) -> Result<SampledVideo, VideoError> {
    if !ffmpeg_available() {
        return Err(VideoError::FfmpegMissing);
    }
    let canonical = source.canonical_path().to_path_buf();
    let meta = probe_video(source, limits)?;
    let nframes = smart_nframes_with_policy(
        meta.total_frames,
        meta.fps,
        target_fps,
        target_nframes,
        policy,
    )
    .map_err(|err| match err {
        VideoError::Extract { message, .. } => VideoError::Extract {
            path: canonical.clone(),
            message,
        },
        other => other,
    })?;
    if let Some(max_decoded_bytes) = max_decoded_bytes {
        validate_decoded_video_budget(
            &canonical,
            meta.width,
            meta.height,
            nframes,
            max_decoded_bytes,
        )?;
    }
    let mut indices = frame_indices_with_policy(meta.total_frames, nframes, target_fps, policy);
    // Charge the frames ffmpeg is actually asked for, which is what
    // `extract_frames_single_pass` holds it to.
    let decoded = control.plan(&canonical, indices.len(), meta.width, meta.height)?;
    let frames = extract_frames_single_pass(
        source,
        &indices,
        limits,
        (meta.width, meta.height),
        budget::scale_filter_size((meta.width, meta.height), decoded),
    )?;

    if frames.is_empty() {
        return Err(VideoError::EmptyVideo(canonical));
    }
    // ffmpeg's `select` filter emits frames in source order, so a short read
    // drops the trailing indices rather than interior ones.
    indices.truncate(frames.len());
    Ok(SampledVideo {
        frames,
        frame_indices: indices,
        source_fps: meta.fps,
        total_frames: meta.total_frames,
    })
}

fn frame_indices_with_policy(
    total_frames: usize,
    nframes: usize,
    target_fps: Option<f64>,
    policy: FrameSamplingPolicy,
) -> Vec<usize> {
    if target_fps.is_none() && policy.keep_all_without_target_fps {
        (0..nframes).collect()
    } else {
        uniform_indices(total_frames, nframes)
    }
}

/// Decode the frames a caller-side sampler picks from the probed clip.
///
/// `sampler` receives the probed total frame count and returns the source
/// frame indices to decode, in source order. The decoded-bytes budget, when
/// given, is checked against the source resolution before ffmpeg starts.
/// Probing applies the same resolution and duration caps as every other
/// entry point.
///
/// Used by: `decision::clef` (Clef samples with upstream's
/// `linspace(0, total - 1, count).round()` over every source frame, which no
/// [`FrameSamplingPolicy`] expresses).
pub fn load_video_source_frames_at<F>(
    source: &VideoSource,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
    sampler: F,
) -> Result<SampledVideo, VideoError>
where
    F: FnOnce(usize) -> Result<Vec<usize>, VideoError>,
{
    load_video_source_frames_at_with_fps(source, limits, max_decoded_bytes, |total, _fps| {
        sampler(total)
    })
}

/// [`load_video_source_frames_at`] variant whose sampler also sees the probed
/// source frame rate.
///
/// LFM3-VL's sampling rule (`count = int(total / source_fps * target_fps)`)
/// needs the source rate in the same step that picks the indices, which the
/// total-only form cannot express. Clef keeps using the total-only form.
pub fn load_video_source_frames_at_with_fps<F>(
    source: &VideoSource,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
    sampler: F,
) -> Result<SampledVideo, VideoError>
where
    F: FnOnce(usize, f64) -> Result<Vec<usize>, VideoError>,
{
    load_video_source_frames_at_impl(
        source,
        limits,
        max_decoded_bytes,
        DecodeControl::UNBOUNDED,
        sampler,
    )
}

/// [`load_video_source_frames_at_with_fps`] charging `control`'s request-wide
/// budget and downscaling each frame to its pixel target while ffmpeg decodes
/// (#3879). The budget is reserved at the decoded size for the sampler's
/// frame count, before ffmpeg starts.
pub fn load_video_source_frames_at_controlled<F>(
    source: &VideoSource,
    limits: &VideoLimits,
    control: DecodeControl<'_>,
    sampler: F,
) -> Result<SampledVideo, VideoError>
where
    F: FnOnce(usize, f64) -> Result<Vec<usize>, VideoError>,
{
    load_video_source_frames_at_impl(source, limits, None, control, sampler)
}

fn load_video_source_frames_at_impl<F>(
    source: &VideoSource,
    limits: &VideoLimits,
    max_decoded_bytes: Option<usize>,
    control: DecodeControl<'_>,
    sampler: F,
) -> Result<SampledVideo, VideoError>
where
    F: FnOnce(usize, f64) -> Result<Vec<usize>, VideoError>,
{
    if !ffmpeg_available() {
        return Err(VideoError::FfmpegMissing);
    }
    let canonical = source.canonical_path().to_path_buf();
    let meta = probe_video(source, limits)?;
    let mut indices = sampler(meta.total_frames, meta.fps)?;
    if indices.is_empty()
        || indices.windows(2).any(|pair| pair[0] > pair[1])
        || indices
            .last()
            .is_some_and(|&last| last >= meta.total_frames)
    {
        return Err(VideoError::Extract {
            path: canonical,
            message: "sampled frame indices must be in source order and within the clip"
                .to_string(),
        });
    }
    if let Some(max_decoded_bytes) = max_decoded_bytes {
        validate_decoded_video_budget(
            &canonical,
            meta.width,
            meta.height,
            indices.len(),
            max_decoded_bytes,
        )?;
    }
    let decoded = control.plan(&canonical, indices.len(), meta.width, meta.height)?;
    let frames = extract_frames_single_pass(
        source,
        &indices,
        limits,
        (meta.width, meta.height),
        budget::scale_filter_size((meta.width, meta.height), decoded),
    )?;
    if frames.is_empty() {
        return Err(VideoError::EmptyVideo(canonical));
    }
    indices.truncate(frames.len());
    Ok(SampledVideo {
        frames,
        frame_indices: indices,
        source_fps: meta.fps,
        total_frames: meta.total_frames,
    })
}

fn validate_decoded_video_budget(
    path: &Path,
    width: u32,
    height: u32,
    frames: usize,
    max_decoded_bytes: usize,
) -> Result<usize, VideoError> {
    let decoded_bytes = inkling_decoded_pixel_bytes(width, height, frames).ok_or_else(|| {
        VideoError::Extract {
            path: path.to_path_buf(),
            message: format!(
                "decoded frame budget overflow for {frames} frame(s) at {width}x{height}; reduce --max-frames or --target-fps"
            ),
        }
    })?;
    if decoded_bytes > max_decoded_bytes {
        return Err(VideoError::Extract {
            path: path.to_path_buf(),
            message: format!(
                "{frames} decoded frame(s) at {width}x{height} require {decoded_bytes} bytes, exceeding the {max_decoded_bytes}-byte budget; reduce --max-frames or --target-fps"
            ),
        });
    }
    Ok(decoded_bytes)
}

/// One fd-safe source and its requested sampling rate for Inkling video.
pub struct InklingVideoInput<'a> {
    pub source: &'a VideoSource,
    pub target_fps: f64,
}

/// Selected frame storage and pair indices for one clip.
///
/// `frames` contains only unique source frames selected by at least one pair.
/// Each entry in `pairs` indexes that compact vector, so repeated anchors do
/// not require deep image clones. `timestamps` uses the actual source frame
/// index and probed source FPS, avoiding drift when the generic 768-frame
/// sampling ceiling uniformly resamples a long clip.
pub struct InklingDecodedVideo {
    pub frames: Vec<DynamicImage>,
    pub pairs: Vec<[usize; 2]>,
    pub timestamps: Vec<f64>,
    pub sampled_frame_count: usize,
}

/// Probe, plan, cap, and decode Inkling frame pairs for an entire request.
///
/// All sources are probed and the request-wide decoded-frame and pixel-byte
/// totals are validated before the first ffmpeg decode starts. Pair allocation
/// remains request-wide, but each clip is planned independently so no pair can
/// cross a media boundary and every clip restarts its timestamp origin.
pub fn load_inkling_video_pairs(
    inputs: &[InklingVideoInput<'_>],
    max_pairs: usize,
    limits: &VideoLimits,
) -> Result<Vec<InklingDecodedVideo>, VideoError> {
    if inputs.is_empty()
        || inputs.len() > INKLING_MAX_VIDEO_CLIPS
        || max_pairs > INKLING_MAX_VIDEO_PAIRS
        || inputs.len().saturating_mul(2) > max_pairs
    {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!(
                "Inkling video request must contain 1..={INKLING_MAX_VIDEO_CLIPS} clips within a maximum of {INKLING_MAX_VIDEO_PAIRS} pairs"
            ),
        });
    }
    if !ffmpeg_available() {
        return Err(VideoError::FfmpegMissing);
    }

    let mut metadata = Vec::with_capacity(inputs.len());
    let mut capacities = Vec::with_capacity(inputs.len());
    for input in inputs {
        if !input.target_fps.is_finite() || input.target_fps <= 0.0 {
            return Err(VideoError::Extract {
                path: input.source.canonical_path().to_path_buf(),
                message: "Inkling target FPS must be finite and positive".into(),
            });
        }
        let meta = probe_video(input.source, limits)?;
        let sampled_frame_count = smart_nframes_with_policy(
            meta.total_frames,
            meta.fps,
            Some(input.target_fps),
            None,
            FrameSamplingPolicy::default(),
        )
        .map_err(|error| match error {
            VideoError::Extract { message, .. } => VideoError::Extract {
                path: input.source.canonical_path().to_path_buf(),
                message,
            },
            other => other,
        })?;
        let padded = sampled_frame_count + usize::from(!sampled_frame_count.is_multiple_of(2));
        capacities.push(2.max(padded / 2));
        metadata.push((meta, sampled_frame_count));
    }
    let pair_budgets = allocate_inkling_pair_budgets(&capacities, max_pairs)?;

    struct PlannedClip {
        unique_source_indices: Vec<usize>,
        pair_source_indices: Vec<[usize; 2]>,
        timestamps: Vec<f64>,
        sampled_frame_count: usize,
        source_dims: (u32, u32),
    }

    let mut planned = Vec::with_capacity(inputs.len());
    let mut request_frame_count = 0usize;
    let mut request_pixel_bytes = 0usize;
    for ((meta, sampled_frame_count), &pair_budget) in metadata.iter().zip(&pair_budgets) {
        let sampled_source_indices = uniform_indices(meta.total_frames, *sampled_frame_count);
        let pair_plan = pair_adjacent_frame_indices(*sampled_frame_count, pair_budget)?;
        let pair_source_indices = pair_plan
            .pairs
            .iter()
            .map(|pair| {
                [
                    sampled_source_indices[pair[0]],
                    sampled_source_indices[pair[1]],
                ]
            })
            .collect::<Vec<_>>();
        let unique_source_indices = pair_source_indices
            .iter()
            .flat_map(|pair| pair.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        request_frame_count = request_frame_count
            .checked_add(unique_source_indices.len())
            .ok_or_else(|| VideoError::Extract {
                path: PathBuf::new(),
                message: "Inkling request decoded-frame count overflowed".into(),
            })?;
        let clip_pixel_bytes =
            inkling_decoded_pixel_bytes(meta.width, meta.height, unique_source_indices.len())
                .ok_or_else(|| VideoError::Extract {
                    path: PathBuf::new(),
                    message: "Inkling request decoded pixel-byte count overflowed".into(),
                })?;
        request_pixel_bytes = request_pixel_bytes
            .checked_add(clip_pixel_bytes)
            .ok_or_else(|| VideoError::Extract {
                path: PathBuf::new(),
                message: "Inkling request decoded pixel-byte count overflowed".into(),
            })?;
        let timestamps = pair_source_indices
            .iter()
            .map(|pair| pair[0] as f64 / meta.fps)
            .collect();
        planned.push(PlannedClip {
            unique_source_indices,
            pair_source_indices,
            timestamps,
            sampled_frame_count: *sampled_frame_count,
            source_dims: (meta.width, meta.height),
        });
    }
    if request_frame_count > INKLING_MAX_DECODED_FRAMES {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!(
                "Inkling request selects {request_frame_count} unique frames, exceeding the cap of {INKLING_MAX_DECODED_FRAMES}"
            ),
        });
    }
    if request_pixel_bytes > INKLING_MAX_DECODED_PIXEL_BYTES {
        return Err(VideoError::Extract {
            path: PathBuf::new(),
            message: format!(
                "Inkling request requires {request_pixel_bytes} decoded pixel bytes, exceeding the cap of {INKLING_MAX_DECODED_PIXEL_BYTES}"
            ),
        });
    }

    let mut decoded = Vec::with_capacity(inputs.len());
    for (input, plan) in inputs.iter().zip(planned) {
        let frames = extract_frames_single_pass(
            input.source,
            &plan.unique_source_indices,
            limits,
            plan.source_dims,
            None,
        )?;
        if frames.len() != plan.unique_source_indices.len() {
            return Err(VideoError::Extract {
                path: input.source.canonical_path().to_path_buf(),
                message: format!(
                    "Inkling selected {} unique frames but ffmpeg decoded {}",
                    plan.unique_source_indices.len(),
                    frames.len()
                ),
            });
        }
        let compact_positions = plan
            .unique_source_indices
            .iter()
            .enumerate()
            .map(|(position, &source_index)| (source_index, position))
            .collect::<BTreeMap<_, _>>();
        let pairs = plan
            .pair_source_indices
            .iter()
            .map(|pair| [compact_positions[&pair[0]], compact_positions[&pair[1]]])
            .collect();
        decoded.push(InklingDecodedVideo {
            frames,
            pairs,
            timestamps: plan.timestamps,
            sampled_frame_count: plan.sampled_frame_count,
        });
    }
    Ok(decoded)
}

/// Convenience: load multiple videos by path, returning one frame vector per video.
///
/// Errors short-circuit on the first failure. Callers that need
/// per-video error tolerance should call [`load_video`] in a loop and
/// handle the [`Result`] themselves.
pub fn load_videos(
    paths: &[PathBuf],
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
) -> Result<Vec<Vec<DynamicImage>>, VideoError> {
    let mut all = Vec::with_capacity(paths.len());
    for path in paths {
        all.push(load_video(path, target_fps, target_nframes)?);
    }
    Ok(all)
}

/// Convenience variant of [`load_videos`] that applies caller-supplied frame
/// sampling bounds to every input.
pub fn load_videos_with_policy(
    paths: &[PathBuf],
    target_fps: Option<f64>,
    target_nframes: Option<usize>,
    policy: FrameSamplingPolicy,
) -> Result<Vec<Vec<DynamicImage>>, VideoError> {
    let limits = VideoLimits::from_env();
    let mut all = Vec::with_capacity(paths.len());
    for path in paths {
        let source = VideoSource::Path(path.clone());
        all.push(load_video_source_with_policy(
            &source,
            target_fps,
            target_nframes,
            policy,
            &limits,
        )?);
    }
    Ok(all)
}

/// Indices of the `max_frames` frames [`subsample_evenly`] keeps out of
/// `len` sampled ones.
///
/// Same `round(i * (len - 1) / (max - 1))` spacing [`uniform_indices`] uses
/// (half to even, as numpy's `round` does),
/// exposed separately because the fallback subsamples an already-decoded frame
/// vector rather than choosing what to decode. The result is strictly
/// increasing whenever `max_frames <= len`, because the step is then at
/// least 1.
#[must_use]
pub fn evenly_spaced_indices(len: usize, max_frames: usize) -> Vec<usize> {
    if max_frames == 0 || len == 0 {
        return Vec::new();
    }
    if len <= max_frames {
        return (0..len).collect();
    }
    if max_frames == 1 {
        return vec![0];
    }
    let last = (len - 1) as f64;
    let step = last / (max_frames - 1) as f64;
    (0..max_frames)
        .map(|i| ((i as f64 * step).round_ties_even() as usize).min(len - 1))
        .collect()
}

/// Keep at most `max_frames` evenly spaced frames, always including the first
/// and the last (issue #1322).
///
/// Identity when the clip already sampled to `max_frames` or fewer, so the
/// only clips that lose frames are the ones that would otherwise blow past the
/// per-request image budget. Generic over the element type so a caller can
/// subsample decoded frames or already-encoded PNG buffers with the same
/// spacing.
#[must_use]
pub fn subsample_evenly<T>(frames: Vec<T>, max_frames: usize) -> Vec<T> {
    if max_frames == 0 {
        return Vec::new();
    }
    if frames.len() <= max_frames {
        return frames;
    }
    let keep = evenly_spaced_indices(frames.len(), max_frames);
    let mut keep = keep.into_iter().peekable();
    frames
        .into_iter()
        .enumerate()
        .filter_map(|(index, frame)| {
            if keep.peek() == Some(&index) {
                keep.next();
                Some(frame)
            } else {
                None
            }
        })
        .collect()
}

/// Encode decoded frames as PNG, in order.
///
/// PNG rather than JPEG because the frames are re-decoded by the image path a
/// moment later and a lossy round trip would put artifacts in front of the
/// vision tower that the source clip does not have.
///
/// # Errors
/// Returns [`VideoError::Extract`] when the encoder rejects a frame.
pub fn frames_to_png(frames: &[DynamicImage]) -> Result<Vec<Vec<u8>>, VideoError> {
    frames
        .iter()
        .map(|frame| {
            let mut bytes = Vec::new();
            frame
                .write_to(&mut io::Cursor::new(&mut bytes), image::ImageFormat::Png)
                .map_err(|err| VideoError::Extract {
                    path: PathBuf::new(),
                    message: format!("could not PNG-encode a sampled video frame: {err}"),
                })?;
            Ok(bytes)
        })
        .collect()
}

/// The sentence spliced in front of one clip's frames, so the model reads the
/// images that follow as a single video rather than as unrelated pictures
/// (issue #1322).
///
/// One definition for both fronts, because the CLI and the server have to
/// render the same sentence at the same position for the same clip, or the
/// same question gets two different prompts (issue #1766).
///
/// Used by: `server::chat_request::apply_video_frame_expansion` (HTTP
/// fallback, one sentence per `video_url` part) and
/// `commands::generate::CliVideoFrames::push_clip` (CLI fallback, one sentence
/// per `--video` clip).
#[must_use]
pub fn video_frames_lead_text(frames: usize) -> String {
    format!("Here is a video as a sequence of {frames} frames in chronological order.")
}

/// Decode a clip for the video-to-images fallback, reading only the frames
/// that survive the `max_frames` cap (issue #1322).
///
/// [`load_video_source`] answers `target_fps` with up to [`FPS_MAX_FRAMES`]
/// decoded frames held at once, and the fallback then keeps at most
/// `max_frames` of them. Decoding the rest is peak memory and ffmpeg time
/// spent on frames that are dropped before anything encodes them: at the
/// default caps a 600 s 4096x4096 clip resolves to 768 frames of full-
/// resolution RGB, tens of gigabytes, to keep sixteen. The frames kept here
/// are the same even spread over the whole clip, because a uniform sample of
/// a uniform sample is one.
///
/// Returns the kept frames together with the count `target_fps` alone would
/// have sampled, so the caller can still report "kept of sampled".
///
/// `target_nframes` (#2399) replaces fps sampling with an exact count when set,
/// and `min_frames` raises the sampling floor; both reach
/// [`smart_nframes_with_policy`] before anything is decoded, so an
/// out-of-range `target_nframes` fails here with [`VideoError::Extract`]
/// against the canonical path.
///
/// # Errors
/// The failures [`load_video_source`] returns: ffmpeg missing, an unprobeable
/// container, a resource cap exceeded, or no frame decoded.
pub fn load_video_source_frames_fallback(
    source: &VideoSource,
    target_fps: f64,
    max_frames: usize,
    target_nframes: Option<usize>,
    min_frames: Option<usize>,
    control: DecodeControl<'_>,
) -> Result<(Vec<DynamicImage>, usize), VideoError> {
    if !ffmpeg_available() {
        return Err(VideoError::FfmpegMissing);
    }
    let limits = VideoLimits::from_env();
    let canonical = source.canonical_path().to_path_buf();
    let meta = probe_video(source, &limits)?;
    // The same knob bundle the native-video families use, so both fronts read
    // `--video-num-frames`/`--video-min-frames` through one policy resolver.
    let policy = VideoFrameKnobs {
        num_frames: target_nframes,
        min_frames,
    }
    .sampling_policy();
    let sampled = smart_nframes_with_policy(
        meta.total_frames,
        meta.fps,
        Some(target_fps),
        target_nframes,
        policy,
    )
    .map_err(|err| match err {
        VideoError::Extract { message, .. } => VideoError::Extract {
            path: canonical.clone(),
            message,
        },
        other => other,
    })?;
    let decoded = sampled.min(max_frames.max(MIN_FALLBACK_MAX_FRAMES));
    let indices = uniform_indices(meta.total_frames, decoded);
    let decoded_size = control.plan(&canonical, indices.len(), meta.width, meta.height)?;
    let frames = extract_frames_single_pass(
        source,
        &indices,
        &limits,
        (meta.width, meta.height),
        budget::scale_filter_size((meta.width, meta.height), decoded_size),
    )?;
    if frames.is_empty() {
        return Err(VideoError::EmptyVideo(canonical));
    }
    Ok((frames, sampled))
}

/// Compute `nframes` evenly-spaced frame indices across
/// `[0, total_frames - 1]`. Mirrors the Python `np.linspace(...).round()
/// .astype(int)` call used in `load_video`; numpy's `round` rounds half to
/// even, so `uniform_indices(6, 3)` is `[0, 2, 5]` (2.5 -> 2).
fn uniform_indices(total_frames: usize, nframes: usize) -> Vec<usize> {
    if nframes <= 1 {
        return vec![0];
    }
    let last = total_frames.saturating_sub(1) as f64;
    let step = last / (nframes as f64 - 1.0);
    (0..nframes)
        .map(|i| (i as f64 * step).round_ties_even() as usize)
        .map(|i| i.min(total_frames.saturating_sub(1)))
        .collect()
}

/// Frame-rate mode flag for the extraction invocation.
///
/// ffmpeg 5.0 (2022) introduced `-fps_mode` and deprecated `-vsync` in the
/// same release; ffmpeg 8 removed `-vsync` outright. A build newer than that
/// rejects the old spelling before decoding a single frame:
///
/// ```text
/// Unrecognized option 'vsync'.
/// Error splitting the argument list: Option not found
/// ```
///
/// Because that is an argument-parsing failure, it took down every video
/// input path in the runtime at once (#1172). `-fps_mode` is the spelling
/// every supported ffmpeg accepts, so this is a straight substitution rather
/// than a version-conditional branch. See the "Runtime requirements" section
/// of the module docs for the supported range.
const FPS_MODE_ARG: &str = "-fps_mode";

/// Build the output-side ffmpeg arguments for a frame-extraction run.
///
/// Split out of [`extract_frames_single_pass`] so the flag contract can be
/// asserted without an ffmpeg binary on PATH. The host running the unit tests
/// is frequently not the host that has ffmpeg installed, and #1172 was
/// precisely a case where the flag list was wrong on every host while the
/// suite stayed green, so the spelling needs coverage that does not depend on
/// the subprocess actually being runnable.
///
/// `scale`, when set, appends an ffmpeg `scale` filter after the frame
/// selection so frames are downscaled while they decode (#3879): only the
/// selected frames are scaled, and no full-size frame reaches the PNG pipe.
///
/// `scale` is in the probed (coded) orientation, but ffmpeg applies a
/// container rotation tag before `-vf`, so a portrait phone clip coded as
/// 1920x1080 reaches the filter as 1080x1920. The filter therefore puts the
/// long edge on whichever axis is longer in the frame it receives, instead of
/// squashing a rotated frame into the coded aspect ratio.
///
/// `-map 0:v:0` decodes the stream `probe_video` measured (`-select_streams
/// v:0`). Without it ffmpeg picks the default-disposition or largest video
/// stream, so a container whose first stream is tiny and whose second is huge
/// passed the probe caps and the decode budget at the tiny size (#3879).
fn frame_extraction_args(select_expr: &str, scale: Option<(u32, u32)>) -> Vec<String> {
    let scale_filter = scale
        .map(|(width, height)| {
            let (long, short) = (width.max(height), width.min(height));
            format!(
                ",scale=w='if(gte(iw\\,ih)\\,{long}\\,{short})':\
                 h='if(gte(iw\\,ih)\\,{short}\\,{long})':flags=area"
            )
        })
        .unwrap_or_default();
    vec![
        "-vf".to_string(),
        format!("select='{select_expr}',setpts=N/FRAME_RATE/TB{scale_filter}"),
        FPS_MODE_ARG.to_string(),
        "vfr".to_string(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-f".to_string(),
        "image2pipe".to_string(),
        "-vcodec".to_string(),
        "png".to_string(),
        "-".to_string(),
    ]
}

/// The `select` filter expression that passes exactly the frames at `indices`.
///
/// Each index becomes `eq(n\,i)` (the comma is backslash-escaped because the
/// filter graph parser would otherwise read it as a filter separator), and the
/// terms are summed, which acts as a logical OR. The sum is grouped as a
/// balanced tree, `((a+b)+(c+d))`, instead of a flat `a+b+c+...` chain: ffmpeg
/// 9 parses a flat chain recursively and rejects one longer than 100 terms
/// ("Error while parsing expression"), which failed every extraction of more
/// than 100 frames. The balanced form nests only about `2 * log2(len)` levels.
fn frame_select_expr(indices: &[usize]) -> String {
    fn group(out: &mut String, indices: &[usize]) {
        match indices {
            [] => {}
            [idx] => {
                use std::fmt::Write as _;
                let _ = write!(out, "eq(n\\,{idx})");
            }
            _ => {
                let (left, right) = indices.split_at(indices.len() / 2);
                out.push('(');
                group(out, left);
                out.push('+');
                group(out, right);
                out.push(')');
            }
        }
    }
    let mut out = String::with_capacity(indices.len() * 16);
    group(&mut out, indices);
    out
}

/// Extract the requested frames in a **single** `ffmpeg` invocation.
///
/// Uses the ffmpeg `select` filter to pick exactly the frames at `indices`
/// and pipes the output as a concatenated PNG sequence to stdout. The
/// stdout stream is split into individual PNG files by [`split_png_stream`]
/// and each is decoded in turn by the `image` crate.
///
/// ## Single-pass vs seek approach
///
/// The previous implementation issued one `ffmpeg -ss <ts> -frames:v 1`
/// per frame. At 768 frames the per-fork overhead was ~3.8 s. The
/// `select` filter approach evaluates every frame in the source up to the
/// last requested index (O(last_index)) but issues only one process, so
/// the net win is large for any non-trivial frame count.
///
/// ## Filter expression
///
/// The `select` expression ORs one `eq(n\,i)` per requested 0-based frame
/// index with `+`, grouped as a balanced tree by [`frame_select_expr`].
///
/// ## fd-bearing source support
///
/// Accepts a [`VideoSource`] so the resolver in `src/server/media.rs` can
/// pass an opened fd instead of the canonical path. When the source is
/// fd-backed, the parent's master fd is rewound to offset 0, the
/// `pre_exec` hook clears `FD_CLOEXEC` so the fd is inherited by the
/// ffmpeg child, and ffmpeg opens `/dev/fd/N` (Linux/macOS). This closes
/// the TOCTOU window between the resolver's `canonicalize` and ffmpeg's
/// `open` call.
///
/// ## Holding ffmpeg to the plan
///
/// Callers size their budgets from the probe: `indices.len()` frames of
/// `source_dims`, or of `scale` when set. The stream ffmpeg decodes can still
/// disagree with the probe (a mid-stream resolution change re-initializes the
/// filter graph, which restarts `select`'s frame counter and emits the planned
/// indices again). The reader therefore refuses any frame beyond
/// `indices.len()` and any frame whose header declares more pixels than
/// planned, before decoding it, so decoded memory never exceeds what the
/// caller charged (#3879).
fn extract_frames_single_pass(
    source: &VideoSource,
    indices: &[usize],
    limits: &VideoLimits,
    source_dims: (u32, u32),
    scale: Option<(u32, u32)>,
) -> Result<Vec<DynamicImage>, VideoError> {
    if indices.is_empty() {
        return Ok(Vec::new());
    }

    #[cfg_attr(not(unix), allow(unused_variables))]
    let canonical_path = source.canonical_path().to_path_buf();

    // Reset the master fd offset to 0 (no-op for path sources) so the new
    // ffmpeg invocation reads the file from the beginning even after a
    // previous ffprobe call advanced the offset. See `VideoSource::rewind`
    // for the OFD-sharing rationale.
    #[cfg(unix)]
    if source.needs_offset_reset()
        && let Err(err) = source.rewind()
    {
        return Err(VideoError::Io {
            path: canonical_path,
            source: err,
        });
    }

    let select_expr = frame_select_expr(indices);

    // Spawn ffmpeg with stdout piped; stderr is piped so we can surface
    // error messages on failure.
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-loglevel", "error", "-i"])
        .arg(source.ffmpeg_input())
        .args(frame_extraction_args(&select_expr, scale))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    source.configure_child(&mut cmd);
    crate::server::stop_signals::unblock_in_child(&mut cmd);
    let mut child = cmd.spawn().map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            VideoError::FfmpegMissing
        } else {
            VideoError::Io {
                path: source.canonical_path().to_path_buf(),
                source: err,
            }
        }
    })?;

    // We must read stdout and wait for the process concurrently — if we
    // call child.wait() before draining stdout the process blocks on a
    // full pipe buffer and we deadlock.
    let stdout = child
        .stdout
        .take()
        .expect("stdout was piped but is None — this is a bug");

    let (planned_w, planned_h) = scale.unwrap_or(source_dims);
    let frames = match split_png_stream(
        stdout,
        source.canonical_path(),
        indices.len(),
        limits.max_png_frame_bytes,
        u64::from(planned_w) * u64::from(planned_h),
    ) {
        Ok(frames) => frames,
        Err(err) => {
            // Stop and reap ffmpeg rather than leaving it decoding into a
            // closed pipe and then lingering as a zombie.
            let _ = child.kill();
            let _ = child.wait();
            return Err(err);
        }
    };

    // Collect stderr and wait for the process exit status.
    let output = child.wait_with_output().map_err(|err| VideoError::Io {
        path: source.canonical_path().to_path_buf(),
        source: err,
    })?;

    if !output.status.success() && frames.is_empty() {
        // Only treat non-zero exit as fatal when we got no frames at all.
        // ffmpeg sometimes exits non-zero for harmless reasons (e.g.,
        // stream ended cleanly but signals EIO on stdout close).
        return Err(VideoError::Extract {
            path: source.canonical_path().to_path_buf(),
            message: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    Ok(frames)
}

/// Split a concatenated PNG byte stream into individual frames and decode
/// each one.
///
/// PNG files always start with the 8-byte signature `\x89PNG\r\n\x1a\n`
/// and end with a 12-byte IEND chunk (4-byte zero length + `IEND` + 4-byte
/// CRC). By scanning for IEND we can locate each frame boundary without a
/// full recursive PNG parser.
///
/// The algorithm:
/// 1. Read bytes from `reader` into a rolling buffer.
/// 2. Scan for the IEND terminator sequence (`\x00\x00\x00\x00IEND…CRC`).
///    The IEND chunk is always 12 bytes: 4-byte `0x00000000` length, 4-byte
///    `IEND` type, 4-byte CRC (always `\xaeB`\x82`).
/// 3. When found, everything from the start of the buffer to (and including)
///    the IEND chunk is one complete PNG file. Decode it and push the result.
/// 4. Advance the buffer past the IEND chunk and continue from the next PNG
///    signature.
///
/// The stream is held to the extraction plan: at most `expected_frames`
/// frames, each declaring at most `max_frame_pixels` pixels in its IHDR
/// header, which is checked before the frame is decoded. A frame decoded
/// wider than 8 bits per channel (ffmpeg picks 16-bit PNG for 10-bit sources)
/// is narrowed to 8 bits so it occupies no more than the
/// [`DECODED_BYTES_PER_PIXEL`] the budget charges.
fn split_png_stream<R: Read>(
    mut reader: R,
    path: &Path,
    expected_frames: usize,
    max_png_frame_bytes: usize,
    max_frame_pixels: u64,
) -> Result<Vec<DynamicImage>, VideoError> {
    // IEND chunk bytes: length (4 bytes = 0) + type "IEND" (4) + CRC (4).
    // The CRC of IEND with no data is always 0xAE426082.
    const IEND_MARKER: &[u8] = &[
        0x00, 0x00, 0x00, 0x00, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ];

    // Per-frame accumulation cap (resolved by the caller from `VideoLimits`).
    // A stream that never emits IEND would grow buf without bound; reject it
    // once the cap is exceeded.

    let mut frames = Vec::with_capacity(expected_frames);
    let mut buf: Vec<u8> = Vec::new();

    // Incremental read buffer to avoid a single giant allocation.
    let mut read_chunk = [0u8; 65536];

    loop {
        // Try to read more data. We break on EOF when the buffer is drained.
        let n = match reader.read(&mut read_chunk) {
            Ok(0) => 0,
            Ok(n) => {
                buf.extend_from_slice(&read_chunk[..n]);
                n
            }
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(VideoError::Io {
                    path: path.to_path_buf(),
                    source: e,
                });
            }
        };

        // Reject a frame that has grown beyond the configured cap. This
        // catches malformed or malicious streams that never emit IEND.
        if buf.len() > max_png_frame_bytes {
            return Err(VideoError::Extract {
                path: path.to_path_buf(),
                message: format!(
                    "PNG frame exceeded {max_png_frame_bytes} bytes without an IEND marker; \
                     stream may be malformed (set MLXCEL_VIDEO_MAX_PNG_FRAME_BYTES to override)"
                ),
            });
        }

        // Scan the accumulated buffer for IEND terminators.
        while let Some(iend_pos) = find_subsequence(&buf, IEND_MARKER) {
            let frame_end = iend_pos + PNG_IEND_CHUNK_LEN;
            if frame_end > buf.len() {
                // IEND marker spans into unread territory — wait for more bytes.
                break;
            }
            let png_bytes = buf[..frame_end].to_vec();
            buf.drain(..frame_end);

            // Verify the PNG signature so we don't try to decode garbage.
            if png_bytes.len() < PNG_SIGNATURE.len()
                || &png_bytes[..PNG_SIGNATURE.len()] != PNG_SIGNATURE
            {
                // Skip malformed data and try to recover at the next signature.
                continue;
            }

            if frames.len() >= expected_frames {
                return Err(VideoError::Extract {
                    path: path.to_path_buf(),
                    message: format!(
                        "ffmpeg returned more than the {expected_frames} planned frame(s); \
                         the stream may change resolution mid-clip"
                    ),
                });
            }
            match png_frame_dimensions(&png_bytes) {
                Some((w, h)) if u64::from(w) * u64::from(h) <= max_frame_pixels => {}
                Some((w, h)) => {
                    return Err(VideoError::Extract {
                        path: path.to_path_buf(),
                        message: format!(
                            "ffmpeg returned a {w}x{h} frame, larger than the \
                             {max_frame_pixels}-pixel frame the probe planned"
                        ),
                    });
                }
                None => {
                    return Err(VideoError::Extract {
                        path: path.to_path_buf(),
                        message: "ffmpeg returned a PNG frame without an IHDR header".to_string(),
                    });
                }
            }

            let img = image::load_from_memory(&png_bytes).map_err(|err| VideoError::Decode {
                path: path.to_path_buf(),
                source: err,
            })?;
            frames.push(narrow_to_8bit(img));
        }

        // No more data from ffmpeg — stop reading.
        if n == 0 {
            break;
        }
    }

    Ok(frames)
}

/// Width and height from a PNG's leading IHDR chunk, which the format
/// requires to follow the signature.
fn png_frame_dimensions(png: &[u8]) -> Option<(u32, u32)> {
    let ihdr = png.get(PNG_SIGNATURE.len()..PNG_SIGNATURE.len() + 16)?;
    if &ihdr[4..8] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(ihdr[8..12].try_into().ok()?);
    let height = u32::from_be_bytes(ihdr[12..16].try_into().ok()?);
    Some((width, height))
}

/// `img` at 8 bits per channel when it uses more than
/// [`DECODED_BYTES_PER_PIXEL`] bytes per pixel; otherwise unchanged.
fn narrow_to_8bit(img: DynamicImage) -> DynamicImage {
    let color = img.color();
    if usize::from(color.bytes_per_pixel()) <= DECODED_BYTES_PER_PIXEL {
        img
    } else if color.has_alpha() {
        DynamicImage::ImageRgba8(img.to_rgba8())
    } else {
        DynamicImage::ImageRgb8(img.to_rgb8())
    }
}

/// Return the byte offset of the first occurrence of `needle` in `haystack`,
/// or `None` if not found.
fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

#[cfg(test)]
#[path = "video_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "video_budget_tests.rs"]
mod budget_tests;
