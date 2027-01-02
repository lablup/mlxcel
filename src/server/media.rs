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

//! Shared request-media helpers for server routes.
//!
//! Keeping image-source parsing at the HTTP edge makes it easier to add new
//! request formats without growing individual route handlers. The helpers stay
//! async so local file reads and remote URL fetches do not block Axum workers.

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use futures::StreamExt;
use std::{
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};

use crate::multimodal::video::{PrivateTempDir, VideoSource, is_video_file};

use super::media_net;
use super::media_root;
use super::panic_report::report_join_error;
use super::types::ChatCompletionRequest;
use super::types::request::{InputAudio, VideoUrl};

pub(crate) trait AudioAcquisitionCancellation: Sync {
    fn is_cancelled(&self, bytes_acquired: usize) -> bool;
}

/// The current HTTP preparation path has no disconnect token before scheduler
/// admission. Its cancellation boundary is the request task itself: dropping
/// the Axum handler future drops this acquisition future and any in-flight
/// reqwest byte stream. The explicit probe is reserved for callers that already
/// own a cooperative token. Do not interpret this fallback as a live
/// client-disconnect probe; after acquisition, XLA audio admission uses its
/// request-owned cancellation token at every bounded preprocessing checkpoint.
struct NeverCancelAudioAcquisition;

impl AudioAcquisitionCancellation for NeverCancelAudioAcquisition {
    fn is_cancelled(&self, _bytes_acquired: usize) -> bool {
        false
    }
}

#[derive(Debug, thiserror::Error)]
#[error("media acquisition cancelled after {bytes_acquired} bytes")]
struct MediaAcquisitionCancelled {
    bytes_acquired: usize,
}

/// Resolved video request item produced by
/// [`extract_chat_video_paths_with_allowlist`].
///
/// Carries:
/// * the [`VideoSource`] handle that downstream consumers must pass to
///   [`crate::multimodal::video::load_video_source`]. The fd-backed variant
///   is what closes the TOCTOU race against an attacker swapping the
///   resolved file for a symlink between the resolver's `canonicalize`
///   and ffmpeg's `open`;
/// * the optional per-video FPS override from
///   [`crate::server::types::request::VideoUrl::fps`];
/// * an optional [`PrivateTempDir`] guard that owns the cleanup of any
///   server-allocated temporary file (data-URI decode, HTTP fetch). The
///   guard is held until the response handler drops `ResolvedVideo`.
///
/// **fd lifetime = request lifetime.** On Unix each `ResolvedVideo` holds
/// an open file descriptor for the duration of the request. Operators
/// sizing `--max-queue-depth` (or the equivalent `LLAMA_ARG_*` env var)
/// should account for this: at peak concurrency the process holds up to
/// `max_queue_depth × videos_per_request` additional file descriptors
/// beyond the model and tokenizer fds. Ensure the per-process fd ulimit
/// (`ulimit -n` / `LimitNOFILE`) is large enough — a minimum of 4096 is
/// recommended; 65536 is typical for production deployments.
///
/// `pub(crate)` because every consumer lives inside the `mlxcel` crate.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedVideo {
    /// The video handle the worker thread feeds to ffmpeg/ffprobe. For
    /// `file://` and bare-local-path resolutions on Unix this is the
    /// fd-backed [`VideoSource::Fd`] variant; for data-URI / HTTP fetches
    /// the resolver materialises the bytes to a temp file and then opens
    /// that temp file as an fd. On non-Unix targets every variant collapses
    /// to [`VideoSource::Path`]. Counting and generation can share the
    /// opened source without reopening the path.
    pub(crate) source: std::sync::Arc<VideoSource>,
    /// Per-video FPS override from
    /// [`crate::server::types::request::VideoUrl::fps`].
    pub(crate) fps: Option<f64>,
    /// `Some(PrivateTempDir)` when the resolver allocated a server-owned
    /// private directory and temp file (data URI / HTTP fetch). The guard is
    /// dropped — and the directory removed recursively — when this struct
    /// drops.
    ///
    /// `dead_code` suppression is intentional: the guard is read only for
    /// its `Drop` impl. Any other access path would defeat the point of
    /// the guard.
    #[allow(dead_code)]
    pub(crate) temp_guard: Option<PrivateTempDir>,
}

impl ResolvedVideo {
    /// Borrow the canonical path identity used by diagnostics and
    /// request preparation logging. Subprocesses must still consume the
    /// [`VideoSource`] via [`Self::source`], not the path — passing the
    /// path to ffmpeg would re-introduce the canonicalise → ffmpeg-open
    /// TOCTOU window the fd-based design closed.
    #[allow(dead_code)]
    pub(crate) fn canonical_path(&self) -> &Path {
        self.source.canonical_path()
    }
}

/// Declared and successfully resolved media cardinality for one request.
///
/// The low-level resolver stays tolerant while acquiring URLs/files/data-URIs.
/// HTTP request preparation and XLA admission use both halves to reject a
/// declared image request that would otherwise collapse to fewer raw payloads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MediaRequestMetadata {
    pub(crate) declared_images: usize,
    pub(crate) declared_audio: usize,
    pub(crate) declared_videos: usize,
    pub(crate) resolved_images: usize,
    pub(crate) resolved_audio: usize,
    pub(crate) resolved_videos: usize,
}

/// Named request-boundary error for a declared/resolved media mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub(crate) enum MediaCardinalityError {
    #[error(
        "image resolution cardinality mismatch: {declared} image input(s) declared, {resolved} raw payload(s) resolved; request rejected"
    )]
    ImageMismatch { declared: usize, resolved: usize },
}

impl MediaRequestMetadata {
    #[must_use]
    pub(crate) const fn new(
        declared_images: usize,
        declared_audio: usize,
        declared_videos: usize,
        resolved_images: usize,
        resolved_audio: usize,
        resolved_videos: usize,
    ) -> Self {
        Self {
            declared_images,
            declared_audio,
            declared_videos,
            resolved_images,
            resolved_audio,
            resolved_videos,
        }
    }

    /// Metadata for non-chat/internal callers that already supply raw media.
    ///
    /// These callers have no separate resolution phase, so declaration and
    /// resolution cardinalities are identical and their historical behavior is
    /// unchanged.
    #[must_use]
    pub(crate) const fn from_resolved(images: usize, audio: usize, videos: usize) -> Self {
        Self::new(images, audio, videos, images, audio, videos)
    }

    /// Validate the shared request boundary for every MLX server path.
    ///
    /// Image resolution remains tolerant while URLs/files/data-URIs are being
    /// acquired, but dispatch must not silently turn a declared image request
    /// into a text-only or partial-image request. Audio/video capability
    /// checks stay family-specific because not every worker supports those
    /// modalities yet.
    pub(crate) fn validate_resolved_image_count(self) -> Result<(), MediaCardinalityError> {
        if self.declared_images != self.resolved_images {
            return Err(MediaCardinalityError::ImageMismatch {
                declared: self.declared_images,
                resolved: self.resolved_images,
            });
        }
        Ok(())
    }

    /// Validate the XLA request seam without changing tolerant MLX resolution.
    ///
    /// Video declarations are rejected from the declared count so a failed
    /// resolver cannot erase an unsupported modality. Images and audio require
    /// a one-to-one declaration → raw payload handoff; decoded cardinality is
    /// checked later by their bounded preprocessing workers.
    ///
    /// Called by `media_tests.rs` only. The XLA admission path calls
    /// [`Self::validate_xla_raw_counts_with_audio`] directly because it knows
    /// whether the loaded family supports audio, so this no-audio wrapper is
    /// the test-facing spelling of the same check.
    #[cfg_attr(any(not(feature = "xla-iree"), not(test)), allow(dead_code))]
    pub(crate) fn validate_xla_raw_counts(
        self,
        images: usize,
        audio: usize,
        videos: usize,
    ) -> Result<(), String> {
        self.validate_xla_raw_counts_with_audio(images, audio, videos, false)
    }

    #[cfg_attr(not(feature = "xla-iree"), allow(dead_code))]
    pub(crate) fn validate_xla_raw_counts_with_audio(
        self,
        images: usize,
        audio: usize,
        videos: usize,
        supports_audio: bool,
    ) -> Result<(), String> {
        if self.declared_audio > 0 && !supports_audio {
            return Err(format!(
                "the OpenXLA backend does not support audio input yet ({} declared)",
                self.declared_audio
            ));
        }
        if self.declared_videos > 0 {
            return Err(format!(
                "the OpenXLA backend does not support video input yet ({} declared)",
                self.declared_videos
            ));
        }
        if (
            self.resolved_images,
            self.resolved_audio,
            self.resolved_videos,
        ) != (images, audio, videos)
        {
            return Err(format!(
                "OpenXLA media handoff cardinality changed after resolution: metadata \
                 image/audio/video={}/{}/{}, payloads={images}/{audio}/{videos}",
                self.resolved_images, self.resolved_audio, self.resolved_videos
            ));
        }
        self.validate_resolved_image_count()
            .map_err(|err| format!("OpenXLA {err}"))?;
        if self.declared_audio != self.resolved_audio {
            return Err(format!(
                "OpenXLA audio resolution cardinality mismatch: {} audio input(s) declared, \
                 {} raw payload(s) resolved; refusing text fallback",
                self.declared_audio, self.resolved_audio
            ));
        }
        Ok(())
    }
}

/// Maximum encoded image payload size after base64/HTTP/file resolution: 64 MiB.
///
/// This keeps common VLM uploads well inside the default while bounding the
/// server memory committed before the image decoder can apply format-aware
/// limits.
pub const DEFAULT_MAX_IMAGE_PAYLOAD_SIZE: usize = 64 * 1024 * 1024;

/// Maximum number of image content blocks accepted in one request.
pub const DEFAULT_MAX_IMAGES_PER_REQUEST: usize = 16;

/// Maximum decoded image width accepted by the server image decoder.
pub const DEFAULT_MAX_IMAGE_WIDTH: u32 = 16_384;

/// Maximum decoded image height accepted by the server image decoder.
pub const DEFAULT_MAX_IMAGE_HEIGHT: u32 = 16_384;

/// Maximum image-decoder allocation budget in bytes.
pub const DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInputLimits {
    pub max_payload_bytes: usize,
    pub max_images_per_request: usize,
    pub max_width: u32,
    pub max_height: u32,
    pub max_decode_alloc_bytes: u64,
}

impl Default for ImageInputLimits {
    fn default() -> Self {
        Self {
            max_payload_bytes: DEFAULT_MAX_IMAGE_PAYLOAD_SIZE,
            max_images_per_request: DEFAULT_MAX_IMAGES_PER_REQUEST,
            max_width: DEFAULT_MAX_IMAGE_WIDTH,
            max_height: DEFAULT_MAX_IMAGE_HEIGHT,
            max_decode_alloc_bytes: DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES,
        }
    }
}

impl ImageInputLimits {
    #[must_use]
    pub(crate) fn image_decode_limits(self) -> image::Limits {
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(self.max_width);
        limits.max_image_height = Some(self.max_height);
        limits.max_alloc = Some(self.max_decode_alloc_bytes);
        limits
    }
}

/// Set by b10621's `--no-mmproj` / `--no-mmproj-auto` (issue #1451).
///
/// Upstream's flag leaves the multimodal projector unloaded and every media
/// part in a request is then refused. mlxcel cannot leave the projector
/// unloaded, because it is inside the checkpoint, so it declines the same
/// requests instead. Process-wide, like the image limits below, because it is
/// an operator setting that predates any request.
static MEDIA_ADMISSION_DISABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Record whether the operator disabled multimodal admission.
pub fn configure_media_admission(disabled: bool) {
    MEDIA_ADMISSION_DISABLED.store(disabled, Ordering::Relaxed);
}

/// True when `--no-mmproj` / `--no-mmproj-auto` was passed.
#[must_use]
pub fn media_admission_disabled() -> bool {
    MEDIA_ADMISSION_DISABLED.load(Ordering::Relaxed)
}

/// The b10621 refusal for a media part the loaded server will not consume.
///
/// Upstream's wording is `"<kind> input is not supported - hint: if this is
/// unexpected, you may need to provide the mmproj"`. The leading clause is kept
/// verbatim, because that is what a llama-server client matches on; the hint is
/// replaced, because mlxcel has no separate projector file to provide and
/// telling an operator to attach a GGUF `mmproj` to an MLX checkpoint would be
/// false (issue #1451).
#[must_use]
pub(crate) fn media_kind_refusal(kind: &str, model_id: &str) -> String {
    // Assembled by concatenation rather than as one long literal with escaped
    // line continuations: rustfmt rewrites those continuations into literal
    // runs of spaces, which then appear in the message a client reads.
    let mut message = format!("{kind} input is not supported - hint: ");
    if media_admission_disabled() {
        message.push_str("--no-mmproj disabled multimodal input on this server");
        return message;
    }
    message.push_str(&format!(
        "the loaded checkpoint '{model_id}' has no {kind} tower; "
    ));
    message.push_str("mlxcel loads an integrated MLX VLM checkpoint, so serve one to send ");
    message.push_str(kind);
    message.push_str(" input");
    message
}

/// The refusal for an audio part sent to an Inkling 2 checkpoint, shared by the
/// HTTP boundary and the CLI so every surface says the same thing (issue #3376).
///
/// Inkling 2's checkpoints carry only `model.llm.*` and `model.visual.*`
/// weights and no `audio_config`, and the official chat template raises
/// `Inkling 2 does not accept audio input` for `audio`, `input_audio` and
/// `audio_url` parts. The prefix matches [`media_kind_refusal`]'s
/// `<kind> input is not supported - hint: ` shape so a client matching on it
/// keeps working.
///
/// Used by: `server::startup`, `commands::generate`.
pub const INKLING2_AUDIO_REFUSAL: &str = "audio input is not supported - hint: Inkling 2 has no \
audio encoder; its checkpoints carry only text and vision weights";

/// The refusal for a request that mixes video and audio on a checkpoint whose
/// merge path takes only one of the two.
///
/// Kept byte-for-byte identical to the message request preparation used to
/// bail with before issue #1349 moved the check to the HTTP boundary, because
/// that string is what existing clients match on.
pub(crate) const COMBINED_VIDEO_AUDIO_REFUSAL: &str =
    "Combined video and audio inputs are not supported";

/// Refuse a request whose media parts the loaded checkpoint cannot consume.
///
/// Runs at the HTTP boundary, before any byte of a referenced image or audio
/// file is fetched, so a text-only checkpoint never becomes a fetch proxy
/// either. Returns the first offending modality in a fixed order, then the
/// video+audio *combination* for a checkpoint that takes each modality alone
/// but has no merge path for both (issue #1349). Ordering matters: a text-only
/// checkpoint has to hear "image input is not supported" rather than a
/// combination refusal it could not act on either.
#[must_use]
pub(crate) fn media_capability_rejection(
    request: &ChatCompletionRequest,
    support: crate::server::state::ModelMediaSupport,
    model_id: &str,
) -> Option<crate::server::types::ErrorResponse> {
    let refuse = |kind: &str| {
        // A family with a stated reason for having no audio encoder answers
        // with that sentence instead of the generic per-kind wording
        // (issue #3376). `--no-mmproj` never reaches here with a reason set:
        // `ModelMediaSupport::none()` carries `audio_refusal: None`, so its own
        // hint keeps priority.
        // A checkpoint whose image tower mlxcel cannot run yet says so for an
        // image, and for a video, which would be served as images.
        let reason = match kind {
            "audio" => support.audio_refusal,
            _ => support.image_refusal,
        };
        let message = reason.map_or_else(|| media_kind_refusal(kind, model_id), str::to_string);
        Some(crate::server::types::ErrorResponse::not_supported(message))
    };
    let images = || {
        request
            .messages
            .iter()
            .flat_map(|m| m.content.iter_image_parts())
    };
    if support.single_page_required
        && !matches!(request.messages.as_slice(), [message] if message.role == super::types::Role::User)
    {
        return Some(crate::server::types::ErrorResponse::new(
            "Nemotron 3.5 Parse requires a single user message containing the page and control prompt",
            "invalid_request_error",
        ));
    }
    if support.single_page_required && images().take(2).count() != 1 {
        return Some(crate::server::types::ErrorResponse::new(
            "Nemotron 3.5 Parse requires one page image",
            "invalid_request_error",
        ));
    }
    if !support.image && images().next().is_some() {
        return refuse("image");
    }
    if !support.audio && (!request.audio_inputs().is_empty() || request.has_audio_urls()) {
        return refuse("audio");
    }
    if request.has_audio_urls() {
        // No checkpoint reads an `audio_url` part, so an audio-capable one
        // is told which shape it takes rather than being served silence.
        return Some(crate::server::types::ErrorResponse::new(
            "audio_url content parts are not supported; send audio as an input_audio part",
            "invalid_request_error",
        ));
    }
    if !support.video() && !request.video_urls().is_empty() {
        return refuse("video");
    }
    if !support.video_with_audio
        && !request.video_urls().is_empty()
        && !request.audio_inputs().is_empty()
    {
        // 400 / `invalid_request_error` is what the preparation-level bail
        // mapped to before the check moved here, so `/v1/chat/completions` and
        // `/v1/responses`, which return this `ErrorResponse` verbatim, are
        // byte-identical to the old behaviour. `/v1/messages` cannot reach this
        // branch at all: `AnthropicContentBlock` has no video or audio variant,
        // so a request on that route carries neither. It still reads the
        // combination refusal back out through
        // `is_combined_video_audio_rejection` rather than rendering every
        // rejection as its per-modality 501 (see
        // `routes::anthropic::media_rejection_response`), so the day that
        // schema gains a video block the status is already right.
        return Some(crate::server::types::ErrorResponse::new(
            COMBINED_VIDEO_AUDIO_REFUSAL,
            "invalid_request_error",
        ));
    }
    None
}

/// Whether a [`media_capability_rejection`] result is the video+audio
/// *combination* refusal rather than a per-modality one.
///
/// The distinction is what a client can do about it. A per-modality refusal
/// says the loaded checkpoint has no tower for that modality at all and will
/// never serve it, which is a capability gap. The combination refusal says
/// each modality is fine on its own and only the pair has no merge path, which
/// the client fixes by dropping one of the two parts, so it is a request error.
/// A route that renders capability gaps as `501 not_supported_error` therefore
/// still has to render this one as `400 invalid_request_error`.
///
/// Keyed on the status this module set plus the shared refusal constant, so a
/// route does not have to carry a copy of the string.
///
/// Used by: `server::routes::anthropic`.
#[must_use]
pub(crate) fn is_combined_video_audio_rejection(
    rejection: &crate::server::types::ErrorResponse,
) -> bool {
    rejection.status == axum::http::StatusCode::BAD_REQUEST
        && rejection.error.message == COMBINED_VIDEO_AUDIO_REFUSAL
}

static MAX_IMAGE_PAYLOAD_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_IMAGE_PAYLOAD_SIZE);
static MAX_IMAGES_PER_REQUEST: AtomicUsize = AtomicUsize::new(DEFAULT_MAX_IMAGES_PER_REQUEST);
static MAX_IMAGE_WIDTH: AtomicU32 = AtomicU32::new(DEFAULT_MAX_IMAGE_WIDTH);
static MAX_IMAGE_HEIGHT: AtomicU32 = AtomicU32::new(DEFAULT_MAX_IMAGE_HEIGHT);
static MAX_IMAGE_DECODE_ALLOC_BYTES: AtomicU64 =
    AtomicU64::new(DEFAULT_MAX_IMAGE_DECODE_ALLOC_BYTES);

pub(crate) fn configure_image_input_limits(limits: ImageInputLimits) {
    MAX_IMAGE_PAYLOAD_BYTES.store(limits.max_payload_bytes, Ordering::Relaxed);
    MAX_IMAGES_PER_REQUEST.store(limits.max_images_per_request, Ordering::Relaxed);
    MAX_IMAGE_WIDTH.store(limits.max_width, Ordering::Relaxed);
    MAX_IMAGE_HEIGHT.store(limits.max_height, Ordering::Relaxed);
    MAX_IMAGE_DECODE_ALLOC_BYTES.store(limits.max_decode_alloc_bytes, Ordering::Relaxed);
}

#[must_use]
pub(crate) fn current_image_input_limits() -> ImageInputLimits {
    ImageInputLimits {
        max_payload_bytes: MAX_IMAGE_PAYLOAD_BYTES.load(Ordering::Relaxed),
        max_images_per_request: MAX_IMAGES_PER_REQUEST.load(Ordering::Relaxed),
        max_width: MAX_IMAGE_WIDTH.load(Ordering::Relaxed),
        max_height: MAX_IMAGE_HEIGHT.load(Ordering::Relaxed),
        max_decode_alloc_bytes: MAX_IMAGE_DECODE_ALLOC_BYTES.load(Ordering::Relaxed),
    }
}

/// Default per-request decoded-video budget (`--max-video-decode-bytes`,
/// #3879): 4 GiB of decoded frames, measured after the decode-time downscale.
pub const DEFAULT_MAX_VIDEO_DECODE_BYTES: u64 =
    crate::multimodal::video::DEFAULT_MAX_REQUEST_VIDEO_DECODE_BYTES;

/// Process-wide, like the image limits above: an operator setting resolved at
/// startup and read by the model worker and the video-to-frames fallback,
/// neither of which sees the CLI.
static MAX_VIDEO_DECODE_BYTES: AtomicU64 = AtomicU64::new(DEFAULT_MAX_VIDEO_DECODE_BYTES);

/// Record the operator's `--max-video-decode-bytes`.
pub(crate) fn configure_max_video_decode_bytes(bytes: u64) {
    MAX_VIDEO_DECODE_BYTES.store(bytes, Ordering::Relaxed);
}

/// The configured per-request decoded-video budget in bytes.
#[must_use]
pub(crate) fn current_max_video_decode_bytes() -> u64 {
    MAX_VIDEO_DECODE_BYTES.load(Ordering::Relaxed)
}

/// A fresh decoded-video budget for one request, shared by every clip it
/// carries. Every server video path takes its budget from here.
#[must_use]
pub(crate) fn request_video_decode_budget() -> crate::multimodal::video::VideoDecodeBudget {
    let allowed = usize::try_from(current_max_video_decode_bytes()).unwrap_or(usize::MAX);
    crate::multimodal::video::VideoDecodeBudget::for_server_request(allowed)
}

/// Reject a request before resolution when it declares more images than the
/// configured per-request limit.
pub(crate) fn validate_image_count(count: usize, limits: ImageInputLimits) -> Result<()> {
    if count > limits.max_images_per_request {
        bail!(
            "Too many image inputs: received at least {count}, maximum is {}",
            limits.max_images_per_request
        );
    }
    Ok(())
}

#[cfg(test)]
pub(crate) async fn extract_chat_image_data(request: &ChatCompletionRequest) -> Vec<Vec<u8>> {
    match try_extract_chat_image_data(request).await {
        Ok(images) => images,
        Err(err) => {
            tracing::warn!("Failed to collect request images: {err:#}");
            Vec::new()
        }
    }
}

pub(crate) async fn try_extract_chat_image_data(
    request: &ChatCompletionRequest,
) -> Result<Vec<Vec<u8>>> {
    try_collect_image_data_with_limits(request.image_urls(), current_image_input_limits()).await
}

/// Environment variable holding the comma-separated list of canonical
/// directories permitted to be referenced via `file://` URIs and bare local
/// paths in `video_url` content blocks.
///
/// Empty or unset = fail-closed: every local-filesystem video reference is
/// rejected. Operators must opt in explicitly to enable file uploads.
///
/// closed the canonicalise → ffmpeg-open TOCTOU window by
/// passing an opened fd down to ffmpeg. The startup helper
/// [`scan_insecure_allowlist_dirs`] still flags world- or group-writable
/// allowlist directories because a writable allowlist directory remains
/// a policy red flag — the operator should restrict it to mode 0750 or
/// stricter regardless.
pub(crate) const VIDEO_DIR_ALLOWLIST_ENV: &str = "MLXCEL_VIDEO_DIR_ALLOWLIST";

/// Resolve `video_url` content blocks from a chat request to opened video
/// handles (wired up, hardened).
///
/// For `file://` and bare local paths the path is canonicalised and
/// validated against the directory allowlist from
/// `MLXCEL_VIDEO_DIR_ALLOWLIST`, then **opened read-only with `O_NOFOLLOW`
/// and the fd retained** (Unix only). The fd is what subprocesses ultimately
/// read from — never the path — so the dominant TOCTOU window
/// (canonicalise → allowlist check → metadata → open) is closed at the
/// kernel level. `O_NOFOLLOW` hardens the narrowed
/// metadata→open window further: a symlink swap that occurs in that
/// microsecond gap causes the open to return `ELOOP` rather than silently
/// following the swapped link.
///
/// For `data:video/...;base64,...` and `http(s)://` we materialise the
/// bytes to a temporary file (because `ffmpeg` needs a seekable handle),
/// then open that file as an fd as well. The temp file is unlinked when
/// the [`ResolvedVideo::temp_guard`] drops.
///
/// On non-Unix targets the fd path is unavailable, so the resolver falls
/// back to the path-only variant. The chat-completion server is currently
/// only supported on Linux and macOS; this fallback exists for forward
/// compatibility, not as a current deployment target.
///
/// Stash the returned vector in a struct that lives for the full duration
/// of the request handler — when that struct drops, every fd is closed
/// and every temp file is removed automatically.
/// Resolve video inputs against the allowlist captured at server startup.
///
/// The caller passes [`crate::server::state::AppState::video_dir_allowlist`]
/// so native-video requests and the video-frames fallback share one immutable
/// view. Request handling never re-reads or re-canonicalizes the environment.
///
/// Returns a vector of [`ResolvedVideo`] records — one per `video_url`
/// content block that resolved successfully. Failed resolutions are
/// dropped silently with a `tracing::warn!` (the resolver is fail-closed
/// so the chat handler simply sees an empty `videos` list and short-circuits
/// to a 400 with "no videos to process").
pub(crate) async fn extract_chat_video_paths_with_allowlist(
    request: &ChatCompletionRequest,
    allowlist: &[PathBuf],
) -> Vec<ResolvedVideo> {
    // This runs for every prepared request. Use `has_video_urls` rather than
    // `video_urls().is_empty()`, which would clone every inline data URI just
    // to discover that there is no work.
    if !request.has_video_urls() {
        return Vec::new();
    }
    let mut resolved = Vec::new();
    for video in request.video_urls() {
        if let Some(item) = resolve_video_url(&video, allowlist).await {
            resolved.push(item);
        }
    }
    resolved
}

/// Read [`VIDEO_DIR_ALLOWLIST_ENV`] and canonicalise each entry. Entries
/// that fail to canonicalise (typo, missing directory) are dropped with a
/// warning rather than poisoning the whole list.
///
/// An empty/unset env yields an empty `Vec`, which is the deliberate
/// fail-closed default — no `file://` URI or bare local path can resolve
/// until an operator opts in.
///
/// Synchronous, and it calls the blocking `std::fs::canonicalize`, so keep it
/// off Tokio workers. Startup resolves it once per model load
/// ([`crate::server::startup::resolve_video_request_inputs`]) into
/// `AppState`, which both native-video resolution and the video-frames
/// fallback read (issues #1766 and #1787).
///
/// Deliberately not memoized: tests set the variable and read it back, and
/// the `_with_allowlist` entry points exist so the rest of the tests can
/// inject a list instead.
pub(crate) fn video_dir_allowlist_from_env() -> Vec<PathBuf> {
    let raw = std::env::var(VIDEO_DIR_ALLOWLIST_ENV).unwrap_or_default();
    if raw.trim().is_empty() {
        return Vec::new();
    }
    raw.split(',')
        .filter_map(|entry| {
            let trimmed = entry.trim();
            if trimmed.is_empty() {
                return None;
            }
            match std::fs::canonicalize(trimmed) {
                Ok(canonical) => Some(canonical),
                Err(err) => {
                    tracing::warn!(
                        "{VIDEO_DIR_ALLOWLIST_ENV} entry {trimmed:?} could not be canonicalised: \
                         {err}; dropping from allowlist"
                    );
                    None
                }
            }
        })
        .collect()
}

/// Walk every directory in `allowlist` and return the subset whose Unix
/// permissions allow group or world write access (mode bits `0o022`).
///
/// Used by the server startup hook to surface a `tracing::warn!` when an
/// operator opts into the video-URL feature with a loose-mode directory.
/// The resolver in this module canonicalises, stats, and then **opens**
/// the file, passing the fd down to ffmpeg via `/dev/fd/N`,
/// so the canonicalise → ffmpeg-open TOCTOU race is closed at the kernel
/// level. The startup warning remains as defence-in-depth: a writable
/// upload directory is still an operator-policy red flag (anyone with
/// shell access on the host can drop arbitrary files into the sandbox),
/// and restricting to mode `0750` or stricter is the recommended posture.
///
/// On non-Unix targets the file mode is unavailable, so this function
/// returns an empty `Vec`.
///
/// Returning the offending directories rather than emitting the warning
/// directly keeps the helper unit-testable: tests can construct a
/// world-writable temp directory and assert the helper detects it.
#[must_use]
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) fn scan_insecure_allowlist_dirs(allowlist: &[PathBuf]) -> Vec<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut insecure = Vec::new();
        for dir in allowlist {
            match std::fs::metadata(dir) {
                Ok(meta) => {
                    let mode = meta.permissions().mode();
                    // Group or other write bits (0o020, 0o002) are the
                    // dangerous flags. Owner-only writability (0o200) is fine.
                    if mode & 0o022 != 0 {
                        insecure.push(dir.clone());
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        "Allowlist directory {dir:?} could not be stat'd for the security check: {err}",
                    );
                }
            }
        }
        insecure
    }
    #[cfg(not(unix))]
    {
        let _ = allowlist;
        Vec::new()
    }
}

/// Resolve a single [`VideoUrl`] to a [`ResolvedVideo`] record.
///
/// Returns `None` when the URL is unsupported, the file is missing, the
/// allowlist guard rejects it, or the open(2) syscall fails. The caller
/// drops the failure silently — the chat handler short-circuits with a
/// 400 when `videos` is empty.
pub(crate) async fn resolve_video_url(
    video: &VideoUrl,
    allowlist: &[PathBuf],
) -> Option<ResolvedVideo> {
    let url = &video.url;
    let fps = video.fps;

    if url.starts_with("data:video/") {
        let (path, guard) = decode_video_data_uri(url).await?;
        let source = open_video_source(&path, url).await?;
        return Some(ResolvedVideo {
            source: source.into(),
            fps,
            temp_guard: Some(guard),
        });
    }
    if let Some(path) = url.strip_prefix("file://") {
        let canonical = resolve_local_video_path(path, allowlist).await?;
        let source = open_video_source(&canonical, url).await?;
        return Some(ResolvedVideo {
            source: source.into(),
            fps,
            temp_guard: None,
        });
    }
    if is_http_url(url) {
        let (path, guard) = fetch_remote_video(url).await?;
        let source = open_video_source(&path, url).await?;
        return Some(ResolvedVideo {
            source: source.into(),
            fps,
            temp_guard: Some(guard),
        });
    }
    if let Some(canonical) = resolve_local_video_path(url, allowlist).await {
        let source = open_video_source(&canonical, url).await?;
        return Some(ResolvedVideo {
            source: source.into(),
            fps,
            temp_guard: None,
        });
    }
    tracing::warn!("Unsupported video URL scheme or missing file: {}", url);
    None
}

/// Open `canonical` read-only and wrap the resulting fd in a
/// [`VideoSource`]. On non-Unix targets the resolver falls back to the
/// path-only variant.
///
/// This is the heart of the TOCTOU fix: the resolver opens the
/// file once, retains the fd, and surrenders that fd (via `/dev/fd/N`) to
/// every subsequent ffmpeg/ffprobe invocation. Even if an attacker swaps
/// the underlying path for a symlink to `/etc/passwd` between this open
/// and the ffmpeg spawn, ffmpeg never re-reads the path — it consumes the
/// open file description we already validated.
///
/// On Unix the open is performed with `O_NOFOLLOW` so that a symlink swap
/// that occurs between [`resolve_local_video_path`]'s final `metadata`
/// call and this `open` causes the open to return `ELOOP` rather than
/// silently following the swapped-in symlink. The dominant TOCTOU window
/// (canonicalise → allowlist check → metadata → open) is closed at the
/// kernel level by `O_NOFOLLOW`; the residual window is now a narrow
/// kernel-internal race that requires an attacker to win a
/// compare-and-swap on the dentry simultaneously with the kernel's
/// `namei` walk, which is not feasible in practice.
///
/// The `original_url` parameter is solely for log diagnostics: when the
/// open syscall fails (race window between canonicalise and open, file
/// removed mid-request, etc.) the warning includes the originating URL so
/// operators can tie the failure back to a request body.
async fn open_video_source(canonical: &Path, original_url: &str) -> Option<VideoSource> {
    #[cfg(unix)]
    {
        let open_result = tokio::fs::OpenOptions::new()
            .read(true)
            // O_NOFOLLOW: if `canonical` is itself a symlink when the open
            // syscall reaches it, the kernel returns ELOOP instead of
            // following the link. Combined with the canonicalize + allowlist
            // + metadata checks above, this closes the metadata→open TOCTOU
            // window: a symlink swap that happens after the metadata call
            // causes a hard open failure rather than a silent misdirect.
            // `custom_flags` is available via the std::os::unix::fs::OpenOptionsExt
            // trait, which tokio::fs::OpenOptions delegates to internally.
            .custom_flags(libc::O_NOFOLLOW)
            .open(canonical)
            .await;
        match open_result {
            Ok(file) => {
                // Convert tokio File -> std File -> OwnedFd. The std File
                // owns the underlying OS handle; `into_std()` blocks
                // briefly waiting for any in-flight async I/O on the
                // tokio handle to drain (we issued no I/O yet, so this
                // is effectively a sync conversion).
                let std_file = file.into_std().await;
                let owned_fd = std::os::fd::OwnedFd::from(std_file);
                Some(VideoSource::from_fd(owned_fd, canonical.to_path_buf()))
            }
            Err(err) => {
                tracing::warn!(
                    "Failed to open canonicalised video path {:?} (from URL {}): {err}",
                    canonical,
                    original_url
                );
                None
            }
        }
    }
    #[cfg(not(unix))]
    {
        // No fd-based primitive on non-Unix; fall back to path. The
        // canonicalise / allowlist guards already validated the path,
        // and the residual TOCTOU window is unavoidable on platforms
        // without `/dev/fd/N` or `O_NOFOLLOW`. mlxcel server's threat
        // model targets Linux + macOS deployments, so this code path is
        // forward-compatibility scaffolding rather than an active
        // configuration.
        let _ = original_url;
        Some(VideoSource::from_path(canonical.to_path_buf()))
    }
}

/// Resolve a bare local path or the path component of a `file://` URI to a
/// canonical, allowlisted, regular video file.
///
/// Async-friendly variant (follow-up): uses `tokio::fs::canonicalize` and
/// `tokio::fs::metadata` so a slow disk or NFS mount cannot stall a Tokio
/// worker thread. Each `.await` boundary lets the runtime schedule other
/// requests while the lookup is in flight.
///
/// Rejection rules — every check is fail-closed:
/// * Empty allowlist → reject everything (operator opt-in required).
/// * `canonicalize` failure (missing file, broken symlink, permission) → reject.
/// * Canonical path not under any allowlist directory → reject. Symlinks pointing
///   outside the allowlist canonicalise to their target and are caught by this
///   check.
/// * Resolved target is not a regular file (directory, FIFO, device, socket) → reject.
/// * Filename extension is not in [`crate::multimodal::video::VIDEO_EXTENSIONS`] → reject.
async fn resolve_local_video_path(raw: &str, allowlist: &[PathBuf]) -> Option<PathBuf> {
    if allowlist.is_empty() {
        tracing::warn!(
            "{VIDEO_DIR_ALLOWLIST_ENV} is empty/unset; rejecting local video reference {raw:?}. \
             Set the env var to a comma-separated list of trusted directories to enable file uploads."
        );
        return None;
    }

    let path = Path::new(raw);

    let canonical = match tokio::fs::canonicalize(path).await {
        Ok(p) => p,
        Err(err) => {
            tracing::warn!("Failed to canonicalise video path {raw:?}: {err}");
            return None;
        }
    };

    if !allowlist.iter().any(|dir| canonical.starts_with(dir)) {
        tracing::warn!(
            "Video path {canonical:?} (from {raw:?}) is outside the allowlist; rejecting"
        );
        return None;
    }

    let metadata = match tokio::fs::metadata(&canonical).await {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!("Failed to stat video path {canonical:?}: {err}");
            return None;
        }
    };
    if !metadata.is_file() {
        tracing::warn!("Video path {canonical:?} is not a regular file; rejecting");
        return None;
    }

    if !is_video_file(&canonical) {
        tracing::warn!(
            "Rejecting local video path with unsupported extension: {canonical:?} (from {raw:?})"
        );
        return None;
    }

    Some(canonical)
}

/// Maximum decoded video payload size: 1 GB. Mirrors the audio cap to
/// prevent OOM from extremely large base64 attachments.
pub(crate) const MAX_VIDEO_PAYLOAD_SIZE: usize = 1024 * 1024 * 1024;

async fn decode_video_data_uri(url: &str) -> Option<(PathBuf, PrivateTempDir)> {
    let Some((metadata, encoded_data)) = url.split_once(',') else {
        tracing::warn!("Invalid video data URI format");
        return None;
    };
    if !metadata.ends_with(";base64") {
        tracing::warn!("Unsupported video data URI encoding: {}", metadata);
        return None;
    }
    let bytes = match base64::engine::general_purpose::STANDARD.decode(encoded_data) {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!("Failed to decode base64 video: {}", err);
            return None;
        }
    };
    if bytes.len() > MAX_VIDEO_PAYLOAD_SIZE {
        tracing::warn!(
            "Video payload too large ({} bytes, max {}); rejecting",
            bytes.len(),
            MAX_VIDEO_PAYLOAD_SIZE
        );
        return None;
    }
    write_video_temp_file(bytes, infer_video_extension(metadata)).await
}

/// Fetch a remote video URL with size enforcement applied **incrementally**
/// (hardening).
///
/// Implementation note — buffer-then-check is a DoS vector. `response.bytes()`
/// would read the entire response body into memory before we could enforce
/// `MAX_VIDEO_PAYLOAD_SIZE`. A hostile server could advertise no
/// `Content-Length` (or lie about it) and stream until our process OOMs.
///
/// Instead we use `bytes_stream()` and accumulate into a `Vec<u8>`, checking
/// the length cap after every chunk. The moment the accumulated total exceeds
/// the cap we drop everything and return `None`. This keeps peak memory
/// bounded by `MAX_VIDEO_PAYLOAD_SIZE` regardless of what the remote server
/// does with the wire protocol.
///
/// Connect and total timeouts are configured on the shared client (see
/// [`media_client_builder`]); redirects are followed hop by hop through
/// [`media_net::send_following_redirects`], which re-checks each target.
async fn fetch_remote_video(url: &str) -> Option<(PathBuf, PrivateTempDir)> {
    let client = match http_image_client().await {
        Ok(client) => client,
        Err(err) => {
            tracing::warn!("Failed to build image/media HTTP client: {}", err);
            return None;
        }
    };
    // Same address policy as the image/audio fetch path (issue #1451).
    let parsed = match media_net::ensure_media_url_allowed(url).await {
        Ok(parsed) => parsed,
        Err(err) => {
            err.log_detail(url);
            tracing::warn!("Video URL rejected {}: {}", url, err);
            return None;
        }
    };
    let response = match media_net::send_following_redirects(client, parsed).await {
        Ok(r) => r,
        Err(media_net::MediaSendError::Refused(refusal)) => {
            refusal.log_detail(url);
            tracing::warn!("Video URL rejected {}: {}", url, refusal);
            return None;
        }
        Err(media_net::MediaSendError::Transport(err)) => {
            tracing::warn!("Failed to fetch video URL {}: {}", url, err);
            return None;
        }
        Err(media_net::MediaSendError::BadRedirect { status }) => {
            tracing::warn!(
                "Video URL returned redirect {} without a usable Location header: {}",
                status,
                url
            );
            return None;
        }
        Err(media_net::MediaSendError::DeadlineExceeded { host }) => {
            log_redirect_deadline(&host, url);
            tracing::warn!(
                "Video URL timed out {}: {}",
                url,
                REDIRECT_DEADLINE_EXCEEDED
            );
            return None;
        }
    };
    // The final response's host: after a redirect it differs from the request's.
    if let Some(peer) = response.remote_addr()
        && let Err(err) = media_net::ensure_socket_addr_allowed(
            response.url().host_str().unwrap_or_default(),
            peer,
        )
    {
        err.log_detail(url);
        tracing::warn!("Video URL rejected {}: {}", url, err);
        return None;
    }
    let response = match response.error_for_status() {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!("Video URL returned error status {}: {}", url, err);
            return None;
        }
    };

    // Streaming accumulation with per-chunk size enforcement.
    let mut accumulated: Vec<u8> = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk_result) = stream.next().await {
        let chunk = match chunk_result {
            Ok(c) => c,
            Err(err) => {
                tracing::warn!("Failed to read video response body {}: {}", url, err);
                return None;
            }
        };
        // Reject *before* extending the buffer if the new chunk would exceed
        // the cap; this keeps peak memory bounded by MAX_VIDEO_PAYLOAD_SIZE +
        // one chunk size rather than 2x cap.
        if accumulated.len().saturating_add(chunk.len()) > MAX_VIDEO_PAYLOAD_SIZE {
            tracing::warn!(
                "Remote video too large (>{} bytes after streaming chunk, max {}); rejecting",
                accumulated.len() + chunk.len(),
                MAX_VIDEO_PAYLOAD_SIZE
            );
            // Drop the partial buffer; do not retain partially fetched bytes.
            drop(accumulated);
            return None;
        }
        accumulated.extend_from_slice(&chunk);
    }

    let ext = url
        .rsplit_once('.')
        .map(|(_, ext)| ext.split('?').next().unwrap_or(ext).to_string())
        .unwrap_or_else(|| "mp4".to_string());
    write_video_temp_file(accumulated, sanitize_video_extension(&ext)).await
}

fn infer_video_extension(metadata: &str) -> &str {
    if metadata.contains("video/mp4") {
        "mp4"
    } else if metadata.contains("video/webm") {
        "webm"
    } else if metadata.contains("video/x-matroska") {
        "mkv"
    } else if metadata.contains("video/quicktime") {
        "mov"
    } else {
        "mp4"
    }
}

/// Materialize `bytes` in a private 0700 directory as a create-new 0600 file.
///
/// The blocking closure owns the guard before it writes the first byte. Tokio
/// cannot cancel an already-running `spawn_blocking` task, so this ownership
/// order is what makes handler cancellation safe: if the awaiting request is
/// dropped, the closure finishes and its unclaimed return value immediately
/// drops the guard. Write errors drop it inside the closure as well.
async fn write_video_temp_file(bytes: Vec<u8>, ext: &str) -> Option<(PathBuf, PrivateTempDir)> {
    write_video_temp_file_with_writer(bytes, sanitize_video_extension(ext), |dir, name, bytes| {
        dir.write_file(name, bytes)
    })
    .await
}

async fn write_video_temp_file_with_writer<F>(
    bytes: Vec<u8>,
    ext: &'static str,
    writer: F,
) -> Option<(PathBuf, PrivateTempDir)>
where
    F: FnOnce(&PrivateTempDir, &str, &[u8]) -> io::Result<PathBuf> + Send + 'static,
{
    let result = tokio::task::spawn_blocking(move || {
        let guard = PrivateTempDir::create("mlxcel-video")?;
        let name = format!("clip.{ext}");
        let path = writer(&guard, &name, &bytes)?;
        Ok::<_, io::Error>((path, guard))
    })
    .await;

    match result {
        Ok(Ok(materialized)) => Some(materialized),
        Ok(Err(err)) => {
            tracing::warn!("Failed to write private video temp file: {err}");
            None
        }
        Err(err) => {
            tracing::warn!("Video temp-file task failed: {err}");
            None
        }
    }
}

#[cfg(test)]
pub(crate) async fn write_video_temp_file_for_test<F>(
    bytes: Vec<u8>,
    ext: &'static str,
    writer: F,
) -> Option<(PathBuf, PrivateTempDir)>
where
    F: FnOnce(&PrivateTempDir, &str, &[u8]) -> io::Result<PathBuf> + Send + 'static,
{
    write_video_temp_file_with_writer(bytes, sanitize_video_extension(ext), writer).await
}

fn sanitize_video_extension(ext: &str) -> &'static str {
    match ext.trim_start_matches('.').to_ascii_lowercase().as_str() {
        "mp4" => "mp4",
        "webm" => "webm",
        "mkv" => "mkv",
        "mov" => "mov",
        "avi" => "avi",
        "m4v" => "m4v",
        "mpg" => "mpg",
        "mpeg" => "mpeg",
        _ => "mp4",
    }
}

/// Typed audio acquisition failures. Unlike image resolution, an audio
/// declaration must never disappear and silently become a text request.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub(crate) enum AudioAcquisitionError {
    #[error("too many audio inputs: {actual}, maximum {maximum}")]
    TooMany { actual: usize, maximum: usize },
    #[error("audio clip {clip_index} uses unsupported format {format}; only wav is supported")]
    UnsupportedFormat { clip_index: usize, format: String },
    #[error("audio clip {clip_index} resolved to an empty payload")]
    Empty { clip_index: usize },
    #[error(
        "audio clip {clip_index} exceeds the encoded byte limit: {actual} bytes, maximum {maximum}"
    )]
    PayloadLimit {
        clip_index: usize,
        actual: usize,
        maximum: usize,
    },
    #[error(
        "audio clip {clip_index} base64 input is too large: {encoded_chars} encoded characters, maximum {maximum_encoded_chars}"
    )]
    Base64Limit {
        clip_index: usize,
        encoded_chars: usize,
        maximum_encoded_chars: usize,
    },
    #[error(
        "audio request exceeds the aggregate encoded byte limit: {actual} bytes, maximum {maximum}"
    )]
    RequestPayloadLimit { actual: usize, maximum: usize },
    #[error(
        "audio clip {clip_index} acquisition from {origin} was cancelled after {bytes_acquired} bytes"
    )]
    Cancelled {
        clip_index: usize,
        origin: &'static str,
        bytes_acquired: usize,
    },
    #[error("audio clip {clip_index} acquisition from {origin} failed: {reason}")]
    Source {
        clip_index: usize,
        origin: &'static str,
        reason: String,
    },
}

const DEFAULT_MAX_AUDIO_INPUTS: usize = 16;
/// Absolute acquisition ceiling before a loaded family's stricter policy is
/// available on the model worker. It applies both per clip and across the
/// request so 16 individually-valid clips cannot reserve multiple GiB. The
/// second-stage waveform boundary applies the loaded per-family cap.
const ABSOLUTE_MAX_AUDIO_PAYLOAD_SIZE: usize = 500 * 1024 * 1024;

/// Extract raw audio bytes from chat request audio inputs.
///
/// Supports base64-encoded inline data, `data:audio/...;base64,...` URIs,
/// `file://` paths, bare local paths, and `http(s)` URLs.
///
/// Only WAV format is currently supported. Any failed item rejects the full
/// request, preserving declared cardinality and prompt order.
///
/// This entry point intentionally uses request-task lifetime cancellation, not
/// a cooperative token. Callers that own a token must use
/// [`try_extract_chat_audio_data_with_cancellation`].
pub(crate) async fn try_extract_chat_audio_data(
    request: &ChatCompletionRequest,
) -> std::result::Result<Vec<Vec<u8>>, AudioAcquisitionError> {
    try_extract_chat_audio_data_with_cancellation(request, &NeverCancelAudioAcquisition).await
}

pub(crate) async fn try_extract_chat_audio_data_with_cancellation(
    request: &ChatCompletionRequest,
    cancelled: &dyn AudioAcquisitionCancellation,
) -> std::result::Result<Vec<Vec<u8>>, AudioAcquisitionError> {
    let audio_inputs = request.audio_inputs();
    if audio_inputs.len() > DEFAULT_MAX_AUDIO_INPUTS {
        return Err(AudioAcquisitionError::TooMany {
            actual: audio_inputs.len(),
            maximum: DEFAULT_MAX_AUDIO_INPUTS,
        });
    }
    let mut audio_data = Vec::with_capacity(audio_inputs.len());
    let mut total_bytes = 0usize;
    for (index, input) in audio_inputs.iter().enumerate() {
        // Pass only the remaining aggregate budget into every source reader.
        // URL/content-length and base64 preflights can then reject before a
        // later clip transiently allocates beyond the request ceiling.
        let remaining = ABSOLUTE_MAX_AUDIO_PAYLOAD_SIZE - total_bytes;
        let bytes = read_audio_input(input, index, remaining, cancelled).await?;
        total_bytes =
            checked_audio_request_total(total_bytes, bytes.len(), ABSOLUTE_MAX_AUDIO_PAYLOAD_SIZE)?;
        audio_data.push(bytes);
    }
    Ok(audio_data)
}

/// Acquire the single `audio` clip of a `POST /v1/decisions` request.
///
/// `data` takes every form a chat `input_audio.data` does (data URI, URL,
/// `file://` or bare path under `--media-path`, raw base64) under the same
/// limits. The bytes decide the container, so the declared format is only the
/// one the chat path defaults to.
pub(crate) async fn read_decision_audio(
    data: &str,
) -> std::result::Result<Vec<u8>, AudioAcquisitionError> {
    let input = InputAudio {
        data: data.to_string(),
        format: "wav".to_string(),
    };
    read_audio_input(
        &input,
        0,
        ABSOLUTE_MAX_AUDIO_PAYLOAD_SIZE,
        &NeverCancelAudioAcquisition,
    )
    .await
}

fn checked_audio_request_total(
    current: usize,
    additional: usize,
    maximum: usize,
) -> std::result::Result<usize, AudioAcquisitionError> {
    let actual =
        current
            .checked_add(additional)
            .ok_or(AudioAcquisitionError::RequestPayloadLimit {
                actual: usize::MAX,
                maximum,
            })?;
    if actual > maximum {
        return Err(AudioAcquisitionError::RequestPayloadLimit { actual, maximum });
    }
    Ok(actual)
}

async fn read_audio_input(
    input: &InputAudio,
    clip_index: usize,
    max_payload_bytes: usize,
    cancelled: &dyn AudioAcquisitionCancellation,
) -> std::result::Result<Vec<u8>, AudioAcquisitionError> {
    // b10621's mtmd audio front-end takes wav, mp3 and flac, so the declared
    // format is checked against that set rather than against `wav` alone
    // (#1446). The bytes are the authority on which of the three it actually
    // is: the decoder sniffs the container and refuses one outside the set
    // with its own diagnostic, so a mislabelled clip fails on content, not on
    // a string, exactly as it does upstream.
    if !matches!(
        input.format.to_ascii_lowercase().as_str(),
        "wav" | "wave" | "x-wav" | "mp3" | "mpeg" | "mpga" | "flac"
    ) {
        return Err(AudioAcquisitionError::UnsupportedFormat {
            clip_index,
            format: input.format.clone(),
        });
    }

    let data = &input.data;
    check_audio_cancel(cancelled, clip_index, "input", 0)?;

    // data:audio/...;base64,... URI
    if data.starts_with("data:audio/") {
        let bytes =
            decode_data_uri_with_limit(data, "audio", max_payload_bytes).map_err(|error| {
                AudioAcquisitionError::Source {
                    clip_index,
                    origin: "data URI",
                    reason: error.to_string(),
                }
            })?;
        check_audio_cancel(cancelled, clip_index, "data URI", bytes.len())?;
        return validate_audio_size(bytes, clip_index, max_payload_bytes);
    }

    // file:// prefix, confined to the `--media-path` root (issue #1451).
    if data.starts_with("file://") {
        let bytes = read_confined_bytes_with_limit_cancel(
            data,
            "audio",
            max_payload_bytes,
            Some(cancelled),
        )
        .await
        .map_err(|error| map_audio_acquisition_error(error, clip_index, "file"))?;
        return validate_audio_size(bytes, clip_index, max_payload_bytes);
    }

    // HTTP(S) URL
    if is_http_url(data) {
        let bytes =
            fetch_remote_bytes_with_limit_cancel(data, "audio", max_payload_bytes, Some(cancelled))
                .await
                .map_err(|error| map_audio_acquisition_error(error, clip_index, "URL"))?;
        return validate_audio_size(bytes, clip_index, max_payload_bytes);
    }

    // Bare relative path under the configured `--media-path` root. Without a
    // root, the value falls through to the raw-base64 branch below, which is
    // what b10621 does with a string that is neither a URL nor a data URI.
    if !data.contains("://") && media_root::media_root().is_some() {
        let bytes = read_confined_bytes_with_limit_cancel(
            data,
            "audio",
            max_payload_bytes,
            Some(cancelled),
        )
        .await
        .map_err(|error| map_audio_acquisition_error(error, clip_index, "file"))?;
        return validate_audio_size(bytes, clip_index, max_payload_bytes);
    }

    // Try as raw base64 data
    if data.len() > max_base64_encoded_len(max_payload_bytes) {
        return Err(AudioAcquisitionError::Base64Limit {
            clip_index,
            encoded_chars: data.len(),
            maximum_encoded_chars: max_base64_encoded_len(max_payload_bytes),
        });
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| AudioAcquisitionError::Source {
            clip_index,
            origin: "inline base64",
            reason: error.to_string(),
        })?;
    check_audio_cancel(cancelled, clip_index, "inline base64", bytes.len())?;
    validate_audio_size(bytes, clip_index, max_payload_bytes)
}

fn check_audio_cancel(
    cancelled: &dyn AudioAcquisitionCancellation,
    clip_index: usize,
    source: &'static str,
    bytes_acquired: usize,
) -> std::result::Result<(), AudioAcquisitionError> {
    if cancelled.is_cancelled(bytes_acquired) {
        Err(AudioAcquisitionError::Cancelled {
            clip_index,
            origin: source,
            bytes_acquired,
        })
    } else {
        Ok(())
    }
}

fn map_audio_acquisition_error(
    error: anyhow::Error,
    clip_index: usize,
    source: &'static str,
) -> AudioAcquisitionError {
    if let Some(cancelled) = error.downcast_ref::<MediaAcquisitionCancelled>() {
        AudioAcquisitionError::Cancelled {
            clip_index,
            origin: source,
            bytes_acquired: cancelled.bytes_acquired,
        }
    } else {
        AudioAcquisitionError::Source {
            clip_index,
            origin: source,
            reason: error.to_string(),
        }
    }
}

fn validate_audio_size(
    bytes: Vec<u8>,
    clip_index: usize,
    max_payload_bytes: usize,
) -> std::result::Result<Vec<u8>, AudioAcquisitionError> {
    if bytes.is_empty() {
        return Err(AudioAcquisitionError::Empty { clip_index });
    }
    if bytes.len() > max_payload_bytes {
        return Err(AudioAcquisitionError::PayloadLimit {
            clip_index,
            actual: bytes.len(),
            maximum: max_payload_bytes,
        });
    }
    Ok(bytes)
}

#[cfg(test)]
pub(crate) async fn collect_image_data<I, S>(urls: I) -> Vec<Vec<u8>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    match try_collect_image_data_with_limits(urls, current_image_input_limits()).await {
        Ok(images) => images,
        Err(err) => {
            tracing::warn!("Failed to collect image data: {err:#}");
            Vec::new()
        }
    }
}

pub(crate) async fn try_collect_image_data_with_limits<I, S>(
    urls: I,
    limits: ImageInputLimits,
) -> Result<Vec<Vec<u8>>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut images = Vec::new();

    for (index, url) in urls.into_iter().enumerate() {
        validate_image_count(index + 1, limits)?;
        match try_read_image_url_with_limits(url.as_ref(), limits).await {
            Ok(Some(bytes)) => images.push(bytes),
            Ok(None) => {}
            Err(err) => {
                tracing::warn!("Skipping invalid image input: {err:#}");
            }
        }
    }

    Ok(images)
}

#[cfg(test)]
pub(crate) async fn read_image_url(url: &str) -> Option<Vec<u8>> {
    match try_read_image_url_with_limits(url, current_image_input_limits()).await {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!("Failed to read image URL: {err:#}");
            None
        }
    }
}

/// Fetch and decode one image URL, prefixing every failure with `label`.
///
/// Shared by the embeddings, rerank and image-generation routes so the 400
/// `invalid_request_error` texts stay identical: `{label}: unsupported image
/// URL scheme`, `{label}: failed to read image: {err}`, `{label}: {err}` for a
/// decode failure and `{label}: image decoded to nothing`.
pub(crate) async fn fetch_labeled_image(
    url: &str,
    label: &str,
    limits: ImageInputLimits,
) -> std::result::Result<image::DynamicImage, super::types::ErrorResponse> {
    use super::model_provider::model_worker::decode_request_images_with_limits;
    use super::types::ErrorResponse;

    let invalid = |message: String| ErrorResponse::new(message, "invalid_request_error");
    let bytes = match try_read_image_url_with_limits(url, limits).await {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return Err(invalid(format!("{label}: unsupported image URL scheme"))),
        Err(err) => {
            return Err(invalid(format!("{label}: failed to read image: {err:#}")));
        }
    };
    let mut decoded = decode_request_images_with_limits(&[bytes], limits)
        .map_err(|err| invalid(format!("{label}: {err:#}")))?;
    decoded
        .pop()
        .ok_or_else(|| invalid(format!("{label}: image decoded to nothing")))
}

pub(crate) async fn try_read_image_url_with_limits(
    url: &str,
    limits: ImageInputLimits,
) -> Result<Option<Vec<u8>>> {
    if url.starts_with("data:image/") {
        return decode_data_uri_with_limit(url, "image", limits.max_payload_bytes).map(Some);
    }

    if url.starts_with("file://") {
        // Confined to the `--media-path` root (issue #1451). Before that, this
        // branch opened any absolute path the request named.
        return read_confined_bytes_with_limit(url, "image", limits.max_payload_bytes)
            .await
            .map(Some);
    }

    if is_http_url(url) {
        return fetch_remote_bytes_with_limit(url, "image", limits.max_payload_bytes)
            .await
            .map(Some);
    }

    if !url.contains("://") && media_root::media_root().is_some() {
        // A bare relative path is what an operator who configured
        // `--media-path` writes; it resolves against the same confined root as
        // a `file://` URL and may not leave it.
        return read_confined_bytes_with_limit(url, "image", limits.max_payload_bytes)
            .await
            .map(Some);
    }

    tracing::warn!("Unsupported image URL scheme: {}", url);
    Ok(None)
}

fn decode_data_uri_with_limit(url: &str, kind: &str, max_size: usize) -> Result<Vec<u8>> {
    let Some((metadata, encoded_data)) = url.split_once(',') else {
        bail!("Invalid {kind} data URI format");
    };

    if !metadata.ends_with(";base64") {
        bail!("Unsupported {kind} data URI encoding: {metadata}");
    }

    let max_encoded_len = max_base64_encoded_len(max_size);
    if encoded_data.len() > max_encoded_len {
        bail!(
            "{kind} payload too large: base64 body is {} bytes, maximum decoded size is {} bytes",
            encoded_data.len(),
            max_size
        );
    }

    match base64::engine::general_purpose::STANDARD.decode(encoded_data) {
        Ok(bytes) => validate_payload_size(bytes, kind, max_size),
        Err(err) => Err(anyhow!("Failed to decode base64 {kind}: {err}")),
    }
}

fn max_base64_encoded_len(max_decoded_len: usize) -> usize {
    max_decoded_len.div_ceil(3).saturating_mul(4)
}

fn is_http_url(url: &str) -> bool {
    url.starts_with("http://") || url.starts_with("https://")
}

async fn fetch_remote_bytes_with_limit(url: &str, kind: &str, max_size: usize) -> Result<Vec<u8>> {
    fetch_remote_bytes_with_limit_cancel(url, kind, max_size, None).await
}

async fn fetch_remote_bytes_with_limit_cancel(
    url: &str,
    kind: &str,
    max_size: usize,
    cancelled: Option<&dyn AudioAcquisitionCancellation>,
) -> Result<Vec<u8>> {
    check_media_cancel(cancelled, 0)?;
    // Address policy before the socket opens: scheme, credentials, IP literal,
    // and every address the host name resolves to (issue #1451).
    //
    // Every refusal below reaches the client as `{kind} URL rejected:` plus the
    // policy's generic text; the refused host and its address are logged at
    // debug only (issue #2644).
    let rejected = |err: &media_net::MediaUrlError| media_url_rejected(kind, url, err);
    let parsed = media_net::ensure_media_url_allowed(url)
        .await
        .map_err(|err| rejected(&err))?;
    // Every redirect hop goes through the same policy before it is requested,
    // proxied or not (issue #2693).
    let response = media_net::send_following_redirects(http_image_client().await?, parsed)
        .await
        .map_err(|err| media_send_failure(kind, url, err))?;
    // Post-connect re-check: the peer the request actually reached, before any
    // body byte is read. The client's policy resolver already refuses private
    // addresses at connect time, so this is defence in depth (and the check
    // that sees a proxy's own address when one is configured).
    if let Some(peer) = response.remote_addr() {
        // The final response's host, which differs from the request's after a redirect.
        let final_host = response.url().host_str().unwrap_or_default();
        media_net::ensure_socket_addr_allowed(final_host, peer).map_err(|err| rejected(&err))?;
    }

    // reqwest's error text carries the URL it failed on, which after a
    // redirect is a hop the origin chose; only the client's own `url` is
    // rendered (issue #2728).
    let response = match response.error_for_status() {
        Ok(response) => response,
        Err(err) => bail!(
            "{kind} URL returned error status {url}: {}",
            err.without_url()
        ),
    };

    if let Some(content_length) = response.content_length()
        && content_length > max_size as u64
    {
        bail!(
            "{kind} payload too large: HTTP content-length is {} bytes, maximum is {} bytes",
            content_length,
            max_size
        );
    }

    let mut bytes = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        check_media_cancel(cancelled, bytes.len())?;
        let chunk = chunk
            .map_err(reqwest::Error::without_url)
            .with_context(|| format!("Failed to read {kind} response body {url}"))?;
        if bytes.len().saturating_add(chunk.len()) > max_size {
            bail!(
                "{kind} payload too large: response body exceeded {} bytes",
                max_size
            );
        }
        bytes.extend_from_slice(&chunk);
        check_media_cancel(cancelled, bytes.len())?;
    }
    Ok(bytes)
}

/// Read a local media reference confined to the `--media-path` root.
///
/// Every local read on the request path goes through here (issue #1451):
/// [`media_root::resolve_media_file`] applies b10621's own name validation plus
/// the canonicalize-and-contain rules, and [`media_root::open_confined`] takes
/// the resulting file with `O_NOFOLLOW` so the resolve-to-open window cannot be
/// won by a symlink swap.
async fn read_confined_bytes_with_limit(
    reference: &str,
    kind: &str,
    max_size: usize,
) -> Result<Vec<u8>> {
    read_confined_bytes_with_limit_cancel(reference, kind, max_size, None).await
}

async fn read_confined_bytes_with_limit_cancel(
    reference: &str,
    kind: &str,
    max_size: usize,
    cancelled: Option<&dyn AudioAcquisitionCancellation>,
) -> Result<Vec<u8>> {
    check_media_cancel(cancelled, 0)?;
    let canonical = media_root::resolve_media_file(reference)
        .await
        .map_err(|err| anyhow!("{kind} file rejected: {err}"))?;
    // The size preflight runs against the resolved path, so an oversized file
    // is refused before a single byte is copied into the process.
    match tokio::fs::metadata(&canonical).await {
        Ok(meta) if meta.len() > max_size as u64 => {
            bail!(
                "{kind} payload too large: file {} is {} bytes, maximum is {} bytes",
                canonical.display(),
                meta.len(),
                max_size
            );
        }
        Ok(_) => {}
        Err(err) => bail!("Failed to stat {kind} file {}: {err}", canonical.display()),
    }
    let file = media_root::open_confined(&canonical)
        .await
        .map_err(|err| anyhow!("{kind} file rejected: {err}"))?;
    read_open_file_with_limit(file, &canonical, kind, max_size, cancelled).await
}

/// Stream an already-opened file into memory under a byte cap.
///
/// Split out of the former `read_local_bytes_with_limit_cancel` so the confined
/// resolver can hand over the file descriptor it opened with `O_NOFOLLOW`
/// rather than re-opening the path.
async fn read_open_file_with_limit(
    mut file: tokio::fs::File,
    label: &Path,
    kind: &str,
    max_size: usize,
    cancelled: Option<&dyn AudioAcquisitionCancellation>,
) -> Result<Vec<u8>> {
    use tokio::io::AsyncReadExt;

    let mut bytes = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    loop {
        check_media_cancel(cancelled, bytes.len())?;
        let read = file
            .read(&mut chunk)
            .await
            .with_context(|| format!("Failed to read {kind} file {}", label.display()))?;
        if read == 0 {
            break;
        }
        if bytes.len().saturating_add(read) > max_size {
            bail!("{kind} payload too large: file body exceeded {max_size} bytes");
        }
        bytes.extend_from_slice(&chunk[..read]);
        check_media_cancel(cancelled, bytes.len())?;
    }
    Ok(bytes)
}

fn check_media_cancel(
    cancelled: Option<&dyn AudioAcquisitionCancellation>,
    bytes_acquired: usize,
) -> Result<()> {
    if cancelled.is_some_and(|probe| probe.is_cancelled(bytes_acquired)) {
        return Err(MediaAcquisitionCancelled { bytes_acquired }.into());
    }
    Ok(())
}

/// The client-facing error for a media URL the address policy refused.
///
/// The one place `{kind} URL rejected:` is rendered: the pre-flight check, a
/// redirect hop and the post-connect peer check all come through here, so they
/// read identically. The refused host and address go to the log at `debug`
/// (issue #2644).
fn media_url_rejected(kind: &str, url: &str, err: &media_net::MediaUrlError) -> anyhow::Error {
    err.log_detail(url);
    anyhow!("{kind} URL rejected: {err}")
}

/// Client-facing text for a chain deadline that ran out while a redirect
/// target was being resolved. It names no host (issue #2644).
const REDIRECT_DEADLINE_EXCEEDED: &str =
    "the fetch deadline ran out while resolving a redirect target";

/// Log a redirect hop whose lookup outlived the chain deadline, at `debug`.
fn log_redirect_deadline(host: &str, url: &str) {
    tracing::debug!(
        host = %host,
        url,
        "media redirect hop lookup ran past the fetch deadline"
    );
}

/// The client-facing error for a media fetch that produced no response.
///
/// A policy refusal on any hop renders exactly like the pre-flight refusal
/// through [`media_url_rejected`]. A chain deadline that ran out while a hop
/// was being resolved is reported as a timeout, without the hop's host.
fn media_send_failure(kind: &str, url: &str, err: media_net::MediaSendError) -> anyhow::Error {
    match err {
        media_net::MediaSendError::Refused(refusal) => media_url_rejected(kind, url, &refusal),
        media_net::MediaSendError::DeadlineExceeded { host } => {
            log_redirect_deadline(&host, url);
            anyhow!("Failed to fetch {kind} URL {url}: {REDIRECT_DEADLINE_EXCEEDED}")
        }
        media_net::MediaSendError::Transport(err) => {
            anyhow!("Failed to fetch {kind} URL {url}: {err}")
        }
        media_net::MediaSendError::BadRedirect { status } => {
            anyhow!("{kind} URL returned redirect {status} without a usable Location header")
        }
    }
}

fn validate_payload_size(bytes: Vec<u8>, kind: &str, max_size: usize) -> Result<Vec<u8>> {
    if bytes.len() > max_size {
        bail!(
            "{kind} payload too large: {} bytes, maximum is {} bytes",
            bytes.len(),
            max_size
        );
    }
    Ok(bytes)
}

/// The media client's configuration, without the extra CA certificates.
///
/// Split out of [`http_image_client`] so tests build the same client with a
/// proxy of their own.
pub(super) fn media_client_builder() -> reqwest::ClientBuilder {
    crate::http_tls::client_builder()
        // Total deadline for any single request; the redirect helper narrows
        // it per hop to what is left of the chain's shared deadline.
        .timeout(media_net::MEDIA_FETCH_TIMEOUT)
        // Cap the time spent dialling a hostile or unreachable origin so the
        // request as a whole cannot stall longer than necessary.
        .connect_timeout(Duration::from_secs(5))
        // Redirects are followed by `media_net::send_following_redirects`,
        // which runs the full address policy on every hop before requesting
        // it, proxied or not, and bounds the chain (issues #1451, #2693).
        .redirect(reqwest::redirect::Policy::none())
        // Resolve every name the client dials through the address policy
        // (issue #2644).
        .dns_resolver(std::sync::Arc::new(media_net::PolicyResolver))
}

/// The error of an extra CA certificate task that did not return. The image
/// routes print the whole error chain to the client, so the panic message must
/// not be in any part of it.
fn extra_certs_task_failure(err: &tokio::task::JoinError) -> anyhow::Error {
    anyhow!(report_join_error("extra CA certificate load", err))
        .context("extra CA cert loader task panicked")
}

/// Returns the shared image/media-fetch client, or an error if
/// `MLXCEL_EXTRA_CA_CERTS` is set but invalid.
///
/// A bad `MLXCEL_EXTRA_CA_CERTS` is an operator misconfiguration, not a
/// programmer invariant, so it's surfaced as a normal error to the caller
/// (same as the downloader's client) rather than panicking the request path.
async fn http_image_client() -> Result<&'static reqwest::Client> {
    // `--offline` / `LLAMA_ARG_OFFLINE` promises to prevent network access, so
    // a remote image, audio, or video URL in a request is refused rather than
    // fetched (issue #1434). b10621 has no request-path media fetch of its
    // own, so this adds no divergence; it keeps the flag's promise true for
    // the whole process instead of only for model resolution.
    crate::downloader::ensure_online("remote media URLs referenced by a request")?;

    // `tokio::sync::OnceCell::get_or_try_init` gives true single-flight
    // semantics: concurrent callers that arrive before the first
    // initialization finishes await that *same* attempt and observe its
    // *same* outcome, instead of each redundantly building their own client
    // and racing to publish one. A prior hand-rolled `std::sync::OnceLock`
    // check-then-build version got this wrong in two ways — a racing
    // caller's own transient failure could surface as an error even though
    // a concurrent caller had already (or was about to) succeed, and every
    // racing caller redundantly read+parsed the cert bundle and built a
    // full client only to have all but one discarded.
    static CLIENT: tokio::sync::OnceCell<reqwest::Client> = tokio::sync::OnceCell::const_new();
    CLIENT
        .get_or_try_init(|| async {
            let mut builder = media_client_builder();
            // See `downloader::load_extra_ca_certificates` — this client
            // fetches remote media URLs over the same rustls-tls backend,
            // so it needs the same MLXCEL_EXTRA_CA_CERTS trust anchors to
            // work behind a TLS-inspecting corporate proxy. Loading is a
            // blocking fs::read + PEM parse, so it runs on the blocking
            // pool instead of this async worker thread.
            let extra_certs = tokio::task::spawn_blocking(|| {
                // Serializes with `downloader::tests`' MLXCEL_EXTRA_CA_CERTS
                // mutations. This is the only production path that reads
                // that env var outside of a test-controlled call; cargo
                // test runs every #[test] in one process, so an unguarded
                // read here can race unsynchronized env::set_var calls
                // elsewhere in the same test binary — undefined behavior
                // per Rust 2024's env contract. Held only within this
                // synchronous closure (never across an `.await`, which
                // would make the guard's non-`Send` MutexGuard poison the
                // enclosing future). Compiled out entirely outside test
                // builds.
                #[cfg(test)]
                let _env_guard = crate::test_support::env_lock::env_lock();
                crate::downloader::load_extra_ca_certificates()
            })
            .await
            .map_err(|err| extra_certs_task_failure(&err))??;
            for cert in extra_certs {
                builder = builder.add_root_certificate(cert);
            }
            builder
                .build()
                .context("Failed to create server image/media HTTP client")
        })
        .await
}

#[cfg(test)]
#[path = "media_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "media_temp_tests.rs"]
mod temp_tests;
