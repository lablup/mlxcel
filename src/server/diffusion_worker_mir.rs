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

//! Single-stream serving of MIR's model-owned decode modes (#4601): block
//! diffusion and self-speculative decoding.
//!
//! A MIR checkpoint decodes autoregressively in the batched scheduler unless
//! the server was started with `--generation-mode diffusion |
//! linear_speculative`. Then every request runs through
//! [`run_mir_worker_loop`], one at a time. Both modes are greedy, and both
//! answer `diffusing: true` with replacement previews.

use std::sync::mpsc;

use super::nld::nld_finish_reason_str;
use super::{DiffusionServeDefaults, StreamRequest, serve_streaming_request};
use crate::models::DeepSeekV4Model;
use crate::models::mir::{DEFAULT_THRESHOLD, MirGenerateOptions, default_block_length};
use crate::models::nemotron_labs_diffusion::{
    MODE_REFUSAL_ADVICE, NldFinishReason, NldGenerationMode, refuse_sampled_mir_mode,
};
use crate::server::ServerGenerateOptions;
use crate::server::model_provider::{GenerateEvent, ModelRequest, context_exceeded_message};
use crate::server::nld_serve::MirServeOptions;
use crate::tokenizer::MlxcelTokenizer;

/// The block length of every request: the serve flag's, else the default of
/// `mode` for the loaded weights.
fn serve_block_length(
    settings: &MirServeOptions,
    mode: NldGenerationMode,
    quantized: bool,
) -> usize {
    settings
        .block_length
        .unwrap_or_else(|| default_block_length(mode, quantized))
}

/// Build the engine [`MirGenerateOptions`] for one request, or the reason it
/// cannot be served.
///
/// - Steps and threshold: the request's, then the serve flag, then the engine
///   default.
/// - Block length and editing come from the serve flags.
/// - Stop ids: the request's and the model's `generation_config.json` set.
/// - Loop detection: the request's fields, then `MLXCEL_LOOP_DETECTION`, else
///   off.
pub(super) fn mir_options_from_server(
    options: &ServerGenerateOptions,
    mode: NldGenerationMode,
    defaults: &DiffusionServeDefaults,
    settings: &MirServeOptions,
    config_eos: &[i32],
    quantized: bool,
) -> Result<MirGenerateOptions, String> {
    let request = &options.diffusion;
    refuse_sampled_mir_mode(mode, request.temperature)?;
    if options.structured.is_some() {
        return Err(format!(
            "--generation-mode {} does not support constrained output (a response format, a \
             grammar, or a forced tool call); {MODE_REFUSAL_ADVICE}",
            mode.name()
        ));
    }
    let stop_ids = options.sampling.stop_token_ids.iter().chain(config_eos);
    Ok(MirGenerateOptions {
        max_new_tokens: options.max_tokens,
        block_length: serve_block_length(settings, mode, quantized),
        threshold: request
            .diffusion_threshold
            .or(defaults.threshold_override)
            .unwrap_or(DEFAULT_THRESHOLD),
        edit_threshold: settings.edit_threshold,
        max_steps: request
            .max_denoising_steps
            .map(std::num::NonZeroUsize::get)
            .or(defaults.max_denoising_steps),
        extra_eos_token_ids: stop_ids.copied().collect(),
        ignore_eos: options.ignore_eos,
        loop_detection: options.sampling.loop_detection,
        cancel: None,
    })
}

/// Serve MIR block-diffusion or self-speculative generation one request at a
/// time.
///
/// `mode` is the non-`ar` decode mode for every request. `defaults` are the
/// serve-level step, threshold and preview flags at startup; a request carries
/// the live values, which override them. `context` is the bound of
/// `--ctx-size` and `--max-kv-size`, in tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mir_worker_loop(
    model: &DeepSeekV4Model,
    tokenizer: &MlxcelTokenizer,
    request_rx: mpsc::Receiver<ModelRequest>,
    mode: NldGenerationMode,
    defaults: DiffusionServeDefaults,
    settings: MirServeOptions,
    context: Option<usize>,
    config_eos: &[i32],
) {
    let quantized = model.is_quantized();
    tracing::info!(
        "MIR {} worker ready (single-stream, batch-1; block_length={}, steps={:?}, \
         threshold={:?}, edit_threshold={:?}, context={context:?})",
        mode.name(),
        serve_block_length(&settings, mode, quantized),
        defaults.max_denoising_steps,
        defaults.threshold_override,
        settings.edit_threshold,
    );

    for request in request_rx {
        match request {
            // Only the BatchScheduler owns a prompt cache; there is no
            // snapshot state here to warm.
            ModelRequest::PromptCacheWarmup { .. } => {}
            ModelRequest::Shutdown => {
                tracing::info!("MIR worker received shutdown signal");
                break;
            }
            ModelRequest::Generate {
                prompt,
                // This worker tokenizes internally; the dispatch-thread
                // pre-tokenized ids (issue #633) are not used here.
                prompt_token_ids: _,
                options,
                runtime,
                images,
                audio,
                videos,
                media: _,
                queue_reservation,
                response_tx,
                cancelled,
            } => {
                drop(queue_reservation);
                let defaults = runtime.map_or(defaults, |runtime| runtime.diffusion);
                let has_media = !(images.is_empty() && audio.is_empty() && videos.is_empty());
                let prepared = if has_media {
                    Err("MIR is text-only; send a text-only request".to_string())
                } else {
                    mir_options_from_server(
                        &options, mode, &defaults, &settings, config_eos, quantized,
                    )
                    .and_then(|mut engine| {
                        let prompt = encode(tokenizer, &prompt)?;
                        let room = context_room(prompt.len(), context)?;
                        engine.max_new_tokens = engine.max_new_tokens.min(room);
                        Ok((engine, prompt))
                    })
                };
                let (mut engine, prompt_tokens) = match prepared {
                    Ok(prepared) => prepared,
                    Err(message) => {
                        let _ = response_tx.send(GenerateEvent::Error(message));
                        continue;
                    }
                };
                // Polled before every forward pass.
                engine.cancel = Some(cancelled.clone());
                serve_streaming_request(
                    &StreamRequest {
                        tokenizer,
                        engine_prompt: &prompt_tokens,
                        max_new_tokens: engine.max_new_tokens,
                        context_bound: engine.max_new_tokens < options.max_tokens,
                        stop_sequences: options.stop_sequences.as_deref().unwrap_or_default(),
                        preview_interval: options
                            .diffusion
                            .diffusing
                            .then_some(defaults.diffusing_interval),
                        response_tx: &response_tx,
                        cancelled: &cancelled,
                    },
                    |on_token, snapshots| {
                        model
                            .generate_mir(&prompt_tokens, mode, &engine, on_token, snapshots)
                            .map(|stats| {
                                if stats.finish_reason == NldFinishReason::RepetitionLoop {
                                    tracing::info!(
                                        generated = stats.generated_tokens,
                                        "loop detection: ending generation early (repetition loop)"
                                    );
                                }
                                nld_finish_reason_str(stats.finish_reason)
                            })
                    },
                );
            }
        }
    }
}

/// How many tokens may follow a prompt of `prompt` tokens, or the refusal of
/// one that does not fit.
///
/// The rules of `ar` in the batched scheduler: a prompt that fills the context
/// is refused, and a generation stops when one more token would
/// (`ContextBound::stop_due`). `--context-shift` changes neither, in `ar` too:
/// nothing can trim the state of a DeepSeek-V4 sequence. A block may be decoded
/// past the bound; what lies beyond is not emitted.
fn context_room(prompt: usize, context: Option<usize>) -> Result<usize, String> {
    match context {
        None => Ok(usize::MAX),
        Some(max) if prompt >= max => Err(context_exceeded_message(prompt, max)),
        Some(max) => Ok((max - prompt - 1).max(1)),
    }
}

fn encode(tokenizer: &MlxcelTokenizer, prompt: &str) -> Result<Vec<i32>, String> {
    let add_special = !tokenizer.prompt_carries_bos(prompt);
    let ids = tokenizer
        .encode(prompt, add_special)
        .map_err(|err| format!("Tokenization error: {err}"))?;
    if ids.is_empty() {
        return Err("Empty prompt: request has no input tokens to process".to_string());
    }
    Ok(ids.iter().map(|&id| id as i32).collect())
}

#[cfg(test)]
#[path = "diffusion_worker_mir_tests.rs"]
mod tests;
