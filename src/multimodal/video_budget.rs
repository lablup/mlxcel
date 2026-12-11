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

//! Request-wide decoded-frame budget and decode-time downscale target (#3879).
//!
//! The probe caps (`MLXCEL_VIDEO_MAX_PIXELS`, `MLXCEL_VIDEO_MAX_DURATION_SEC`)
//! bound the size of one frame and the length of one clip, not their product:
//! 2048 frames of 3840x2160 RGBA is about 68 GB from a single request. This
//! module holds the two pieces that close that gap:
//!
//! - [`VideoDecodeBudget`]: a byte budget shared by every clip of one request.
//!   Each clip reserves `frames * width * height * 4` bytes after sampling is
//!   planned and before ffmpeg starts, so the decoded frames held by one
//!   request never exceed the budget.
//! - [`FramePixelTarget`]: the largest frame a family's processor can use. A
//!   larger source is downscaled by ffmpeg while it decodes (aspect ratio kept,
//!   never upscaled), and the budget is charged at the scaled size.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::VideoError;

/// Default per-request decoded-video budget for the server: 4 GiB, measured
/// after the decode-time downscale.
pub const DEFAULT_MAX_REQUEST_VIDEO_DECODE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Server flag that raises or lowers [`DEFAULT_MAX_REQUEST_VIDEO_DECODE_BYTES`].
pub const MAX_VIDEO_DECODE_BYTES_FLAG: &str = "--max-video-decode-bytes";

/// Leading words of every [`VideoError::DecodeBudgetExceeded`] message. The
/// server worker reports errors as strings, so the HTTP layer keys its
/// 400 classification on this text.
pub const VIDEO_DECODE_BUDGET_EXCEEDED: &str = "video decode budget exceeded";

/// Bytes per decoded pixel charged against the budget (RGBA worst case).
pub const DECODED_BYTES_PER_PIXEL: usize = 4;

/// Bytes `frames` decoded frames of `width x height` occupy, or `None` on
/// overflow.
#[must_use]
pub fn decoded_frame_bytes(width: u32, height: u32, frames: usize) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?
        .checked_mul(DECODED_BYTES_PER_PIXEL)?
        .checked_mul(frames)
}

/// Largest per-frame pixel count a consumer can use.
///
/// `per_frame` is a fixed ceiling (Qwen-VL and Kimi-VL resize every frame
/// under one bound). `per_clip` is a pixel budget shared by every frame of a
/// clip, as GLM-5 Next and LFM3-VL size a clip (`t * h * w <= max`), with the
/// frame count rounded up to the temporal patch size the processor pads to.
/// [`FramePixelTarget::NONE`] decodes at source size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FramePixelTarget {
    per_frame: Option<u64>,
    per_clip: Option<(u64, usize)>,
}

impl FramePixelTarget {
    /// Decode at source resolution.
    pub const NONE: Self = Self {
        per_frame: None,
        per_clip: None,
    };

    /// At most `pixels` pixels per frame.
    #[must_use]
    pub const fn per_frame(pixels: u64) -> Self {
        Self {
            per_frame: Some(pixels),
            per_clip: None,
        }
    }

    /// At most `pixels` pixels summed over the clip's frames, the frame count
    /// rounded up to a multiple of `temporal_align`.
    #[must_use]
    pub const fn per_clip(pixels: u64, temporal_align: usize) -> Self {
        Self {
            per_frame: None,
            per_clip: Some((pixels, temporal_align)),
        }
    }

    /// The per-frame ceiling for a clip of `frames` frames, `None` for no
    /// ceiling. Never below one pixel.
    #[must_use]
    pub fn max_frame_pixels(self, frames: usize) -> Option<u64> {
        let clip = self.per_clip.map(|(pixels, align)| {
            let align = align.max(1);
            let aligned = frames.max(1).div_ceil(align).saturating_mul(align);
            pixels / u64::try_from(aligned).unwrap_or(u64::MAX).max(1)
        });
        match (self.per_frame, clip) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
        .map(|pixels| pixels.max(1))
    }
}

/// The decoded size of a `width x height` frame under `max_pixels`: the
/// source size when it fits, otherwise the largest aspect-preserving size
/// whose area is at most `max_pixels`. Never upscales; each edge is at least 1.
#[must_use]
pub fn scaled_frame_dims(width: u32, height: u32, max_pixels: Option<u64>) -> (u32, u32) {
    let Some(max_pixels) = max_pixels else {
        return (width, height);
    };
    let area = u64::from(width) * u64::from(height);
    if area <= max_pixels || width == 0 || height == 0 {
        return (width, height);
    }
    let scale = (max_pixels as f64 / area as f64).sqrt();
    let mut w = ((f64::from(width) * scale).floor() as u32).clamp(1, width);
    let mut h = ((f64::from(height) * scale).floor() as u32).clamp(1, height);
    // Float rounding can leave the product a pixel over; shave the longer edge.
    while u64::from(w) * u64::from(h) > max_pixels && (w > 1 || h > 1) {
        if w >= h && w > 1 {
            w -= 1;
        } else {
            h -= 1;
        }
    }
    (w, h)
}

/// Decoded-frame byte budget shared by every clip of one request.
///
/// Cloning shares the counter, so a request that decodes its clips on another
/// thread (the chat video-to-frames fallback runs on the blocking pool) still
/// charges one total.
#[derive(Debug, Clone)]
pub struct VideoDecodeBudget {
    allowed: usize,
    used: Arc<AtomicUsize>,
    hint: &'static str,
}

impl VideoDecodeBudget {
    /// A fresh budget of `allowed` bytes; `hint` ends the refusal message and
    /// names the knob that raises the limit.
    #[must_use]
    pub fn new(allowed: usize, hint: &'static str) -> Self {
        Self {
            allowed,
            used: Arc::new(AtomicUsize::new(0)),
            hint,
        }
    }

    /// The server's per-request budget of `allowed` bytes, whose refusal
    /// names [`MAX_VIDEO_DECODE_BYTES_FLAG`].
    #[must_use]
    pub fn for_server_request(allowed: usize) -> Self {
        Self::new(
            allowed,
            "raise --max-video-decode-bytes or request fewer frames (a lower `fps`)",
        )
    }

    /// Bytes this budget allows.
    #[must_use]
    pub fn allowed(&self) -> usize {
        self.allowed
    }

    /// Bytes reserved so far.
    #[must_use]
    pub fn used(&self) -> usize {
        self.used.load(Ordering::Acquire)
    }

    /// Reserve `frames` decoded frames of `width x height`, or refuse without
    /// reserving anything when the request total would exceed the budget.
    pub fn reserve(
        &self,
        path: &Path,
        frames: usize,
        width: u32,
        height: u32,
    ) -> Result<usize, VideoError> {
        let clip_bytes = decoded_frame_bytes(width, height, frames);
        let refuse = |used: usize| {
            let requested = clip_bytes.and_then(|bytes| bytes.checked_add(used));
            VideoError::DecodeBudgetExceeded {
                path: path.to_path_buf(),
                frames,
                width,
                height,
                requested_bytes: requested.map_or(u64::MAX, saturating_u64),
                allowed_bytes: saturating_u64(self.allowed),
                hint: self.hint,
            }
        };
        let Some(clip_bytes) = clip_bytes else {
            return Err(refuse(self.used()));
        };
        self.used
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(clip_bytes)
                    .filter(|total| *total <= self.allowed)
            })
            .map(|_| clip_bytes)
            .map_err(refuse)
    }
}

fn saturating_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// The output layout a family's processor derives from a clip of `frames`
/// frames of `width x height`: its canvas, grid, or content box, in whatever
/// form the processor computes it. `None` means the processor rejects that
/// size.
///
/// A downscale must not change what the processor would build from the
/// full-size frame, and an area target alone cannot promise that: a processor
/// that floors patch counts or rounds to a merge factor reads the aspect ratio
/// of the integer frame size, which the downscale perturbs. With a geometry
/// attached, [`DecodeControl`] only keeps a downscaled size whose layout
/// equals the source's, in both orientations (ffmpeg applies a rotation tag
/// before the scale filter), and otherwise decodes at source size.
pub trait FrameGeometry: std::fmt::Debug + Sync {
    /// The layout for `frames` frames of `width x height`.
    fn layout(&self, frames: usize, width: u32, height: u32) -> Option<[usize; 4]>;
}

/// Pixel-target multipliers, in twentieths, tried when the first downscaled
/// size changes the processor's layout: 1.0x up to 4.0x the target.
const GEOMETRY_SEARCH_STEPS: u64 = 60;

/// How one clip is decoded: the shared byte budget, when any, the downscale
/// target, and the processor layout the downscale must preserve.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeControl<'a> {
    pub budget: Option<&'a VideoDecodeBudget>,
    pub pixel_target: FramePixelTarget,
    pub geometry: Option<&'a dyn FrameGeometry>,
}

impl<'a> DecodeControl<'a> {
    /// No budget and source-size decode: the historical behavior.
    pub const UNBOUNDED: Self = Self {
        budget: None,
        pixel_target: FramePixelTarget::NONE,
        geometry: None,
    };

    /// Charge `budget` and downscale to `pixel_target`.
    #[must_use]
    pub fn new(budget: &'a VideoDecodeBudget, pixel_target: FramePixelTarget) -> Self {
        Self {
            budget: Some(budget),
            pixel_target,
            geometry: None,
        }
    }

    /// Only downscale to a size `geometry` lays out exactly as the source.
    #[must_use]
    pub fn with_geometry(mut self, geometry: &'a dyn FrameGeometry) -> Self {
        self.geometry = Some(geometry);
        self
    }

    /// Resolve the decoded size of `frames` frames of `width x height`, then
    /// reserve them against the budget. Runs after sampling is planned and
    /// before ffmpeg starts.
    pub(super) fn plan(
        self,
        path: &Path,
        frames: usize,
        width: u32,
        height: u32,
    ) -> Result<(u32, u32), VideoError> {
        let (w, h) = self.decoded_dims(frames, width, height);
        if let Some(budget) = self.budget {
            budget.reserve(path, frames, w, h)?;
        }
        Ok((w, h))
    }

    /// The decoded frame size: the source size, the pixel target's downscale,
    /// or (with a geometry) the smallest size at or above the target that
    /// keeps the processor's layout, falling back to the source size.
    #[must_use]
    pub fn decoded_dims(self, frames: usize, width: u32, height: u32) -> (u32, u32) {
        let source = (width, height);
        let Some(max_pixels) = self.pixel_target.max_frame_pixels(frames) else {
            return source;
        };
        let first = scaled_frame_dims(width, height, Some(max_pixels));
        let Some(geometry) = self.geometry else {
            return first;
        };
        if first == source {
            return source;
        }
        let layouts =
            |w: u32, h: u32| (geometry.layout(frames, w, h), geometry.layout(frames, h, w));
        let reference = layouts(width, height);
        if reference.0.is_none() || reference.1.is_none() {
            return source;
        }
        for step in 0..=GEOMETRY_SEARCH_STEPS {
            let pixels = u128::from(max_pixels) * u128::from(20 + step) / 20;
            let candidate = scaled_frame_dims(
                width,
                height,
                Some(u64::try_from(pixels).unwrap_or(u64::MAX)),
            );
            if candidate == source {
                break;
            }
            if layouts(candidate.0, candidate.1) == reference {
                return candidate;
            }
        }
        source
    }
}

/// The scale size to hand ffmpeg, `None` when the frame keeps its source size.
#[must_use]
pub(super) fn scale_filter_size(source: (u32, u32), decoded: (u32, u32)) -> Option<(u32, u32)> {
    (source != decoded).then_some(decoded)
}
