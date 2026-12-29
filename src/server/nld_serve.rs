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

//! Serve-level options of the model-owned decode modes of
//! Nemotron-Labs-Diffusion (#3792) and MIR (#4601): `--generation-mode
//! diffusion | linear_speculative`.
//!
//! The mode is fixed at startup for the whole server. `ar` (the published
//! checkpoints' default) keeps the batched scheduler; the other two serve one
//! request at a time on the single-stream loop in
//! [`crate::server::diffusion_worker`].

use std::path::Path;

use anyhow::Result;

use crate::distributed::disaggregated::ServingMode;
use crate::models::mir::check_block_length;
use crate::models::nemotron_labs_diffusion::{
    GenerationModeFamily, NldGenerationMode, NldModeRequest, refuse_sampled_mir_mode,
    validate_mode_request,
};

/// The serve-level flags of the decode modes. They apply to every request;
/// `None` leaves the checkpoint (then the reference) default. All but
/// [`Self::mir`] are Nemotron-Labs-Diffusion's block-diffusion sampler.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NldServeOptions {
    /// `--diffusion-transfer-sampler`.
    pub sampler: Option<String>,
    /// `--diffusion-min-threshold`.
    pub min_threshold: Option<f32>,
    /// `--diffusion-scaling-factor`.
    pub scaling_factor: Option<f32>,
    /// `--diffusion-num-to-transfer`.
    pub num_to_transfer: Option<usize>,
    /// `--diffusion-max-transfer-per-step`.
    pub max_transfer_per_step: Option<usize>,
    /// `--ar-weight`.
    pub ar_weight: Option<f32>,
    /// MIR's flags.
    pub mir: MirServeOptions,
}

/// The serve-level flags of MIR's decode modes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MirServeOptions {
    /// `--diffusion-block-length`; unset takes the mode's default.
    pub block_length: Option<usize>,
    /// `--diffusion-edit-threshold`; unset turns editing off.
    pub edit_threshold: Option<f32>,
}

impl NldServeOptions {
    /// The first Nemotron-Labs-Diffusion sampler flag that is set, as the
    /// command line spells it.
    pub fn first_set(&self) -> Option<&'static str> {
        [
            (self.sampler.is_some(), "--diffusion-transfer-sampler"),
            (self.min_threshold.is_some(), "--diffusion-min-threshold"),
            (self.scaling_factor.is_some(), "--diffusion-scaling-factor"),
            (
                self.num_to_transfer.is_some(),
                "--diffusion-num-to-transfer",
            ),
            (
                self.max_transfer_per_step.is_some(),
                "--diffusion-max-transfer-per-step",
            ),
            (self.ar_weight.is_some(), "--ar-weight"),
        ]
        .into_iter()
        .find_map(|(set, flag)| set.then_some(flag))
    }
}

/// The mode a server decodes a Nemotron-Labs-Diffusion or MIR checkpoint in:
/// the `--generation-mode` flag, else the checkpoint's default. `None` for any
/// other checkpoint, or when neither can be read (the load then reports the
/// real error).
///
/// Used by: queue admission (`model_provider`), the model worker, and
/// [`supports_previews`].
pub(crate) fn resolve_serve_mode(
    model_path: &Path,
    generation_mode: Option<&str>,
) -> Option<NldGenerationMode> {
    let family = GenerationModeFamily::of(model_path)?;
    match generation_mode {
        Some(mode) => NldGenerationMode::parse(mode).ok(),
        None => family.default_mode(model_path).ok(),
    }
}

/// Whether a server running `model_path` under `--generation-mode` answers
/// `"diffusing": true` with replacement previews. Every other combination
/// ignores the field and streams committed text.
///
/// Used by: `AppState`, whose WebUI catalog entry reports it.
pub fn supports_previews(model_path: &Path, generation_mode: Option<&str>) -> bool {
    match crate::models::get_model_type(model_path) {
        Ok(crate::models::ModelType::DiffusionGemma) => true,
        Ok(crate::models::ModelType::DeepSeekV4) => resolve_serve_mode(model_path, generation_mode)
            .is_some_and(|mode| mode != NldGenerationMode::Ar),
        _ => false,
    }
}

/// What server startup knows that decides whether a decode mode can be served.
pub(crate) struct NldServeStartup<'a> {
    pub model_path: &'a Path,
    pub generation_mode: Option<&'a str>,
    pub options: &'a NldServeOptions,
    /// Tensor or pipeline parallelism in any form (`--tp-size`,
    /// `--pp-layers`, `--pp-auto`, `--pp-peer`, `--distributed-config`).
    pub parallel: bool,
    pub draft_model: bool,
    /// `--no-batch`: the legacy sequential worker.
    pub no_batch: bool,
    pub serving_mode: ServingMode,
    /// `--max-batch-size`, when given.
    pub max_batch_size: Option<usize>,
    /// `--temp`, when given.
    pub temperature: Option<f32>,
}

/// Refuse, before loading, a `--generation-mode` or sampler flag the server
/// cannot honor: any non-`ar` mode on another model family, with tensor or
/// pipeline parallelism, with a draft model, or on a non-hybrid serving
/// role; a mode's flag outside that mode; and either kind of flag with
/// `--no-batch`, whose legacy worker serves the checkpoint in its default
/// mode with the engine defaults and would drop them silently. MIR's modes
/// also refuse a batch size above one and a non-zero default temperature.
pub(crate) fn validate_startup(startup: &NldServeStartup<'_>) -> Result<()> {
    let resolved = validate_mode_request(
        startup.model_path,
        &NldModeRequest {
            generation_mode: startup.generation_mode,
            sampler_flag: startup.options.first_set(),
            block_length: startup.options.mir.block_length,
            edit_threshold: startup.options.mir.edit_threshold.is_some(),
            parallel: startup.parallel,
            draft_model: startup.draft_model,
        },
    )
    .map_err(|message| anyhow::anyhow!("{message}"))?;
    let Some((family, mode)) = resolved else {
        return Ok(());
    };
    // The legacy worker decodes MIR autoregressively, which is what
    // `--generation-mode ar` asks for.
    let honored = family == GenerationModeFamily::Mir && mode == NldGenerationMode::Ar;
    if startup.no_batch && !honored {
        let flag = match startup.generation_mode {
            Some(_) => Some("--generation-mode"),
            None => startup.options.first_set(),
        };
        if let Some(flag) = flag {
            anyhow::bail!(
                "{flag} is not read by the legacy sequential worker; remove --no-batch (the \
                 diffusion and linear_speculative modes already serve one request at a time)"
            );
        }
    }
    if mode == NldGenerationMode::Ar {
        return Ok(());
    }
    if startup.serving_mode != ServingMode::Hybrid {
        anyhow::bail!(
            "--generation-mode {} serves one request at a time on this node and needs the \
             hybrid serving role; remove --node-role or use --generation-mode ar",
            mode.name()
        );
    }
    if family == GenerationModeFamily::Mir {
        if let Some(size) = startup.max_batch_size.filter(|&size| size > 1) {
            anyhow::bail!(
                "--generation-mode {} serves one request at a time and does not support \
                 --max-batch-size {size}; remove it or use --generation-mode ar",
                mode.name()
            );
        }
        refuse_sampled_mir_mode(mode, startup.temperature).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Refuse at router startup a `--diffusion-block-length` that
/// `--generation-mode` does not take. [`validate_startup`] needs a model, and
/// a router has none yet; without this check it would load a MIR checkpoint
/// and then fail every request.
///
/// Used by: `router_server::run_router_server`.
pub(crate) fn validate_router_block_length(
    generation_mode: Option<&str>,
    options: &NldServeOptions,
) -> Result<()> {
    let mode = generation_mode
        .map(NldGenerationMode::parse)
        .transpose()
        .map_err(anyhow::Error::msg)?
        .filter(|&mode| mode != NldGenerationMode::Ar);
    if let (Some(mode), Some(length)) = (mode, options.mir.block_length) {
        check_block_length(mode, length).map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "nld_serve_tests.rs"]
pub(crate) mod tests;
