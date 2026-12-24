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

//! The generation call every non-streaming route makes (#4307).
//!
//! It runs on a blocking thread, so the handler future stays droppable: hyper
//! drops it when the client's connection closes, and that drop cancels the
//! generation. Calling the provider on the handler's own thread would leave
//! nothing to drop until the answer was already complete.

use std::sync::Arc;

use crate::server::config::ServerGenerateOptions;
use crate::server::media::{MediaRequestMetadata, ResolvedVideo};
use crate::server::model_provider::{CancelOnDrop, GenerationResult};
use crate::server::panic_report::report_join_error;
use crate::server::slots_state::SlotHandle;
use crate::server::{AppState, LiveSettings};

/// What one non-streaming request generates from.
pub(super) struct GenerationInput {
    pub(super) prompt: String,
    pub(super) options: ServerGenerateOptions,
    pub(super) images: Vec<Vec<u8>>,
    pub(super) audio: Vec<Vec<u8>>,
    pub(super) videos: Vec<ResolvedVideo>,
    pub(super) media: MediaRequestMetadata,
}

impl GenerationInput {
    /// A request without media.
    pub(super) fn text(prompt: String, options: ServerGenerateOptions) -> Self {
        Self {
            prompt,
            options,
            images: Vec::new(),
            audio: Vec::new(),
            videos: Vec::new(),
            media: MediaRequestMetadata::default(),
        }
    }
}

/// Generate a full answer, cancelling the generation when this future is
/// dropped before it is ready.
///
/// `slot` is shared with the waiting thread. After a cancel it is released when
/// that thread sees the token, which it polls every 100 ms; the worker itself
/// stops at its next check.
///
/// Used by: the non-streaming chat, completion, native completion, Responses
/// and Messages routes, and the compaction summary.
pub(super) async fn generate_while_connected(
    state: &AppState,
    live: &Arc<LiveSettings>,
    slot: &Arc<SlotHandle>,
    input: GenerationInput,
) -> anyhow::Result<GenerationResult> {
    let provider = state.model_provider.clone();
    let live = live.clone();
    let slot = slot.clone();
    let cancellation = CancelOnDrop::default();
    let cancelled = cancellation.token();
    tokio::task::spawn_blocking(move || {
        provider.generate_with_media_and_videos_declared_live_cancellable(
            input.prompt,
            input.options,
            input.images,
            input.audio,
            input.videos,
            input.media,
            &live,
            cancelled,
            |stats| {
                slot.on_prefill_progress(stats.prompt_tokens, stats.cached_tokens, stats.processed);
            },
        )
    })
    .await
    .unwrap_or_else(|join_err| Err(task_failure(&join_err)))
}

/// The error of a generation task that did not return. The panic message goes
/// to the log only; the client gets a fixed one, as from the other routes that
/// wait on a blocking task.
fn task_failure(join_err: &tokio::task::JoinError) -> anyhow::Error {
    anyhow::anyhow!(report_join_error("generation task", join_err))
}

#[cfg(test)]
#[path = "nonstream_generation_tests.rs"]
mod tests;
