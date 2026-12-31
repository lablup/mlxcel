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

//! Single-stream serving of Nemotron-Labs-Diffusion's model-owned decode
//! modes (#3792): block diffusion and self-speculative decoding.
//!
//! The family's default mode, `ar`, stays on the batched scheduler. A server
//! started with `--generation-mode diffusion | linear_speculative` (or on a
//! checkpoint whose `default_generation_mode` is one of them) serves every
//! request through [`run_nld_worker_loop`], one at a time, with the same
//! tokenize / stream / cancel / usage plumbing as the LLaDA-2 loop. The mode
//! is fixed at startup; there is no per-request mode field.
//!
//! Committed tokens stream append-only, so a request's `diffusing: true` is
//! ignored (there is no canvas preview), as is `diffusion_sampler`, which
//! names DiffusionGemma's samplers.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;

use super::{DiffusionServeDefaults, StreamRequest, serve_streaming_request};
use crate::models::NemotronLabsDiffusionModel;
use crate::models::nemotron_labs_diffusion::{
    NldFinishReason, NldGenerateOptions, NldGenerationMode, NldSampler,
};
use crate::server::ServerGenerateOptions;
use crate::server::model_provider::{GenerateEvent, ModelRequest};
use crate::server::nld_serve::NldServeOptions;
use crate::tokenizer::MlxcelTokenizer;

/// Error message sent for an image/audio/video request (the model is
/// text-only).
pub(crate) const NLD_MEDIA_UNSUPPORTED_MSG: &str =
    "Nemotron-Labs-Diffusion is text-only; send a text-only request";

/// Whether a request must be rejected for carrying any media input.
pub(crate) fn reject_nld_media(
    image_present: bool,
    audio_present: bool,
    video_present: bool,
) -> Option<&'static str> {
    if image_present || audio_present || video_present {
        Some(NLD_MEDIA_UNSUPPORTED_MSG)
    } else {
        None
    }
}

/// Map an [`NldFinishReason`] to the server's `finish_reason` string. An
/// aborted (client-cancelled) run maps to `"stop"`, matching the diffusion
/// convention.
pub(crate) fn nld_finish_reason_str(reason: NldFinishReason) -> &'static str {
    match reason {
        NldFinishReason::Length => "length",
        NldFinishReason::Stop | NldFinishReason::Aborted | NldFinishReason::RepetitionLoop => {
            "stop"
        }
    }
}

/// The serve-level sampler flags, parsed once when the worker starts.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct NldServeSettings {
    /// `--diffusion-transfer-sampler`; `None` leaves the checkpoint's.
    pub sampler: Option<NldSampler>,
    pub min_threshold: Option<f32>,
    pub scaling_factor: Option<f32>,
    pub num_to_transfer: Option<usize>,
    pub max_transfer_per_step: Option<usize>,
    pub ar_weight: Option<f32>,
}

impl NldServeSettings {
    /// Parse the serve-level flags. Startup already validated the sampler
    /// name, so an error here means the worker was built another way.
    pub(crate) fn from_options(options: &NldServeOptions) -> Result<Self, String> {
        let sampler = match options.sampler.as_deref() {
            Some(name) => NldSampler::parse(name)?,
            None => None,
        };
        Ok(Self {
            sampler,
            min_threshold: options.min_threshold,
            scaling_factor: options.scaling_factor,
            num_to_transfer: options.num_to_transfer,
            max_transfer_per_step: options.max_transfer_per_step,
            ar_weight: options.ar_weight,
        })
    }
}

/// Build the engine [`NldGenerateOptions`] for one request.
///
/// - Steps: the request's `max_denoising_steps`, then the serve flag
///   (`defaults.max_denoising_steps`), then the checkpoint's
///   `default_diffusion_steps` (the engine's `None`).
/// - Threshold: the request's `diffusion_threshold`, then the serve flag when
///   it was given (`defaults.threshold_override`), then the checkpoint's
///   `default_diffusion_threshold`, then 0.9 (the engine's `None`).
/// - The serve-level sampler flags apply to every request.
/// - `config_eos` is the model's `generation_config.json` EOS set, unioned
///   with the request stop ids.
pub(crate) fn nld_options_from_server(
    options: &ServerGenerateOptions,
    defaults: &DiffusionServeDefaults,
    settings: &NldServeSettings,
    config_eos: &[i32],
) -> NldGenerateOptions {
    let request = &options.diffusion;
    let mut extra_eos: Vec<i32> = Vec::new();
    for &id in options.sampling.stop_token_ids.iter().chain(config_eos) {
        if !extra_eos.contains(&id) {
            extra_eos.push(id);
        }
    }
    let base = NldGenerateOptions::default();
    NldGenerateOptions {
        max_new_tokens: options.max_tokens,
        steps: request
            .max_denoising_steps
            .map(std::num::NonZeroUsize::get)
            .or(defaults.max_denoising_steps),
        threshold: request.diffusion_threshold.or(defaults.threshold_override),
        sampler: settings.sampler,
        min_threshold: settings.min_threshold,
        sampling_scaling_factor: settings.scaling_factor,
        num_to_transfer: settings.num_to_transfer.unwrap_or(base.num_to_transfer),
        max_transfer_per_step: settings.max_transfer_per_step,
        ar_weight: settings.ar_weight.unwrap_or(base.ar_weight),
        temperature: options.sampling.temperature,
        top_k: options.sampling.top_k,
        top_p: options.sampling.top_p,
        extra_eos_token_ids: extra_eos,
        ..base
    }
}

/// Check at worker start what the resolved mode needs, so a server that
/// could only fail every request does not come up healthy. Self-speculative
/// decoding needs the draft LoRA, which is otherwise loaded (and a failure
/// cached) on the first request.
pub(crate) fn validate_nld_worker_startup(
    model: &NemotronLabsDiffusionModel,
    mode: NldGenerationMode,
) -> Result<(), String> {
    if mode == NldGenerationMode::LinearSpeculative {
        model.draft_lora()?;
    }
    Ok(())
}

/// Serve Nemotron-Labs-Diffusion block-diffusion or self-speculative
/// generation one request at a time.
///
/// `mode` is the resolved, non-`ar` decode mode for every request.
/// `defaults` are the serve-level step and threshold flags at startup; a
/// request carries the live values, which override them.
pub(crate) fn run_nld_worker_loop(
    model: &NemotronLabsDiffusionModel,
    tokenizer: &MlxcelTokenizer,
    request_rx: mpsc::Receiver<ModelRequest>,
    mode: NldGenerationMode,
    defaults: DiffusionServeDefaults,
    settings: NldServeSettings,
    config_eos: &[i32],
) {
    tracing::info!(
        "Nemotron-Labs-Diffusion {} worker ready (single-stream, batch-1; \
         steps={:?}, threshold={:?}, {settings:?})",
        mode.name(),
        defaults.max_denoising_steps,
        defaults.threshold_override,
    );

    for request in request_rx {
        match request {
            ModelRequest::PromptCacheWarmup { .. } => {
                // Only the BatchScheduler owns a prompt cache; this worker has
                // no snapshot state to warm and silently drops the job.
                continue;
            }
            ModelRequest::Shutdown => {
                tracing::info!("Nemotron-Labs-Diffusion worker received shutdown signal");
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
                let request_defaults = runtime.map(|runtime| runtime.diffusion).unwrap_or(defaults);
                if let Some(msg) =
                    reject_nld_media(!images.is_empty(), !audio.is_empty(), !videos.is_empty())
                {
                    let _ = response_tx.send(GenerateEvent::Error(msg.to_string()));
                    continue;
                }
                handle_nld_request(
                    model,
                    tokenizer,
                    mode,
                    &nld_options_from_server(&options, &request_defaults, &settings, config_eos),
                    options.sampling.seed,
                    options.stop_sequences.as_deref().unwrap_or_default(),
                    &prompt,
                    &response_tx,
                    &cancelled,
                );
            }
        }
    }
}

/// Handle one generation request end to end. All failure paths send a single
/// `GenerateEvent::Error` and return so one bad request never tears down the
/// worker.
#[allow(clippy::too_many_arguments)]
fn handle_nld_request(
    model: &NemotronLabsDiffusionModel,
    tokenizer: &MlxcelTokenizer,
    mode: NldGenerationMode,
    options: &NldGenerateOptions,
    seed: Option<u64>,
    stop_sequences: &[String],
    prompt: &str,
    response_tx: &mpsc::Sender<GenerateEvent>,
    cancelled: &Arc<AtomicBool>,
) {
    let add_special = !tokenizer.prompt_carries_bos(prompt);
    let token_ids = match tokenizer.encode(prompt, add_special) {
        Ok(ids) => ids,
        Err(err) => {
            let _ = response_tx.send(GenerateEvent::Error(format!("Tokenization error: {err}")));
            return;
        }
    };
    let prompt_tokens: Vec<i32> = token_ids.iter().map(|&x| x as i32).collect();
    if prompt_tokens.is_empty() {
        let _ = response_tx.send(GenerateEvent::Error(
            "Empty prompt: request has no input tokens to process".to_string(),
        ));
        return;
    }

    // The engine polls the flag once per denoising step and once per
    // self-speculative round, so a cancelled request stops within one.
    let mut options = options.clone();
    options.cancel = Some(cancelled.clone());
    if let Some(seed) = seed {
        mlxcel_core::random_seed(seed);
    }

    serve_streaming_request(
        &StreamRequest {
            tokenizer,
            engine_prompt: &prompt_tokens,
            max_new_tokens: options.max_new_tokens,
            context_bound: false,
            stop_sequences,
            preview_interval: None,
            response_tx,
            cancelled,
        },
        |on_token, _| {
            let stats = match mode {
                NldGenerationMode::LinearSpeculative => {
                    model.generate_linear_speculative_streaming(&prompt_tokens, &options, on_token)
                }
                _ => model.generate_diffusion_streaming(&prompt_tokens, &options, on_token),
            };
            stats.map(|stats| nld_finish_reason_str(stats.finish_reason))
        },
    );
}
