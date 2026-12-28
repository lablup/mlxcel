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

//! Request plumbing shared by the single-stream decode loops: incremental
//! detokenization, stop strings, replacement previews, cancellation and usage.
//!
//! Used by: DiffusionGemma, LLaDA-2 MoE, Nemotron-Labs-Diffusion and MIR. The
//! first and the last produce previews.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use crate::server::anthropic_translator::apply_stop_sequences;
use crate::server::batch::stop_matcher::StopMatcher;
use crate::server::model_provider::model_worker::StreamingDecodeState;
use crate::server::model_provider::{GenerateEvent, StopKind, TokenMeta};
use crate::tokenizer::MlxcelTokenizer;

/// One request of a single-stream decode loop.
pub(super) struct StreamRequest<'a> {
    pub tokenizer: &'a MlxcelTokenizer,
    /// The prompt ids the engine runs, image expansion included. They give
    /// the detokenizer its context and count as prompt tokens.
    pub engine_prompt: &'a [i32],
    pub max_new_tokens: usize,
    /// Text that ends the generation and is not part of it.
    pub stop_sequences: &'a [String],
    /// Send replacement previews every this many engine steps instead of
    /// committed text (`"diffusing": true`).
    pub preview_interval: Option<usize>,
    pub response_tx: &'a mpsc::Sender<GenerateEvent>,
    pub cancelled: &'a AtomicBool,
}

/// How often the engine previews its output, and the receiver: it takes the
/// committed ids followed by the ids still being decoded, and returns `false`
/// to stop.
pub(super) type Snapshots<'a> = (NonZeroUsize, &'a mut dyn FnMut(&[i32]) -> bool);

/// Sends the replacement previews of one request.
struct Previews<'a> {
    request: &'a StreamRequest<'a>,
    /// The prompt, with the ids of the current preview after it.
    ids: Vec<u32>,
    prompt_text: String,
    previous: Option<String>,
}

impl<'a> Previews<'a> {
    fn new(request: &'a StreamRequest<'a>) -> Self {
        let ids: Vec<u32> = request.engine_prompt.iter().map(|&id| id as u32).collect();
        let prompt_text = request.tokenizer.decode(&ids, false).unwrap_or_default();
        Self {
            request,
            ids,
            prompt_text,
            previous: None,
        }
    }

    /// The text of `snapshot`, up to a stop string or an incomplete last
    /// character.
    fn text(&mut self, snapshot: &[i32]) -> String {
        // Decode with prompt context so the first word retains the same
        // leading space as a normal committed-token stream.
        let prompt_len = self.request.engine_prompt.len();
        self.ids.truncate(prompt_len);
        self.ids.extend(snapshot.iter().map(|&id| id as u32));
        let tokenizer = self.request.tokenizer;
        let decoded = tokenizer.decode(&self.ids, false).unwrap_or_default();
        let text = match decoded.strip_prefix(&self.prompt_text) {
            Some(text) => text.to_owned(),
            None => tokenizer
                .decode(&self.ids[prompt_len..], false)
                .unwrap_or_default(),
        };
        let text = apply_stop_sequences(&text, Some(self.request.stop_sequences)).0;
        text.trim_end_matches('\u{FFFD}').to_owned()
    }

    /// Send a preview unless it repeats the last one. Returns whether to go
    /// on.
    fn show(&mut self, snapshot: &[i32]) -> bool {
        let text = self.text(snapshot);
        if self.previous.as_ref() != Some(&text) {
            if !self.send(text.clone()) {
                return false;
            }
            self.previous = Some(text);
        }
        !self.request.cancelled.load(Ordering::Relaxed)
    }

    fn send(&self, text: String) -> bool {
        let meta = TokenMeta {
            diffusion_snapshot: true,
            ..TokenMeta::default()
        };
        self.request
            .response_tx
            .send(GenerateEvent::Token(text, meta))
            .is_ok()
    }
}

/// Serve one request: build the incremental detokenizer, stream committed
/// tokens or previews (polling the cancel flag and aborting on a closed
/// receiver), end at a stop string, drain any byte-fallback tail, and send
/// the usage/timing result.
///
/// The model-specific generation call is supplied as `generate`. It calls
/// `on_token(id) -> keep_going` per committed token, reports previews to the
/// [`Snapshots`] when the request asked for them, and returns the server
/// finish-reason string.
pub(super) fn serve_streaming_request<G>(request: &StreamRequest<'_>, generate: G)
where
    G: FnOnce(&mut dyn FnMut(i32) -> bool, Option<Snapshots<'_>>) -> Result<&'static str, String>,
{
    let StreamRequest {
        tokenizer,
        engine_prompt,
        response_tx,
        cancelled,
        ..
    } = *request;
    let start = Instant::now();
    let mut decode_state = StreamingDecodeState::new(tokenizer, engine_prompt);
    let mut stops = StopMatcher::new(request.stop_sequences.iter().cloned());
    let append_only = request.preview_interval.is_none();
    // Committed text goes out in append-only streams; a preview stream gets
    // it in the finish frame.
    let send = |text: String| {
        !append_only
            || text.is_empty()
            || response_tx
                .send(GenerateEvent::Token(text, TokenMeta::default()))
                .is_ok()
    };

    // The on_token closure borrows `decode_state`; scope it so the borrow ends
    // before the usage result is built from the same state below.
    let result = {
        let mut on_token = |token_id: i32| -> bool {
            if let Some(text) = decode_state.on_token(token_id, tokenizer) {
                let chunk = stops.push(&text);
                if !send(chunk.emit) || chunk.matched.is_some() {
                    return false;
                }
            }
            !cancelled.load(Ordering::Relaxed)
        };
        match request.preview_interval.map(NonZeroUsize::new) {
            None => generate(&mut on_token, None),
            Some(None) => Err("diffusing interval must be positive".to_string()),
            Some(Some(interval)) => {
                let mut previews = Previews::new(request);
                let mut show = |snapshot: &[i32]| previews.show(snapshot);
                let result = generate(&mut on_token, Some((interval, &mut show)));
                // Even a short generation with no interval tick must put committed
                // text in the finish frame. Mark the mode without publishing a preview.
                if result.is_ok() && previews.previous.is_none() {
                    let _ = previews.send(String::new());
                }
                result
            }
        }
    };
    // Read before the tail goes out: a client leaving after this point leaves
    // a finished generation (#4307).
    let ran_to_end = !cancelled.load(Ordering::Relaxed);

    match result {
        Ok(finish_reason) => {
            // Forward the incremental detokenizer's held tail, and the text held
            // as a possible stop string, before Done so streaming clients
            // receive it (issue #633).
            if !stops.has_matched() {
                if let Some(tail) = decode_state.flush(tokenizer) {
                    let _ = send(stops.push(&tail).emit);
                }
                let _ = send(stops.flush());
            }
            let prompt_tokens = engine_prompt.len();
            let max_tokens = request.max_new_tokens.max(1);
            let mut result = match stops.matched().map(str::to_owned) {
                Some(word) => decode_state.finish_stopped_by_word(
                    word,
                    stops.emitted_len(),
                    start,
                    prompt_tokens,
                    max_tokens,
                    0,
                ),
                None => {
                    let mut result =
                        decode_state.finish_with_cache(start, prompt_tokens, max_tokens, 0);
                    result.finish_reason = finish_reason.to_string();
                    // Keep `stop_kind` consistent with the reason the engine
                    // actually reported (issue #1466). `finish_with_cache`
                    // derived it from the token counts, which disagrees when the
                    // engine stops on its own at exactly `max_new_tokens`.
                    result.stop_kind = if result.finish_reason == "length" {
                        StopKind::Limit
                    } else {
                        StopKind::Eos
                    };
                    result
                }
            };
            result.ran_to_end = ran_to_end;
            let _ = response_tx.send(GenerateEvent::Done(result));
        }
        Err(err) => {
            let _ = response_tx.send(GenerateEvent::Error(err));
        }
    }

    // Release the transient denoising allocations before the next request.
    mlxcel_core::clear_memory_cache();
}

#[cfg(test)]
#[path = "diffusion_worker_stream_tests.rs"]
mod tests;
