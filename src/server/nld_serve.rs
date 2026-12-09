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

//! Serve-level options of Nemotron-Labs-Diffusion's model-owned decode modes
//! (`--generation-mode diffusion | linear_speculative`, #3792).
//!
//! The mode is fixed at startup for the whole server. `ar` (the published
//! checkpoints' default) keeps the batched scheduler; the other two serve one
//! request at a time on the single-stream loop in
//! [`crate::server::diffusion_worker`].

use std::path::Path;

use anyhow::Result;

use crate::distributed::disaggregated::ServingMode;
use crate::models::nemotron_labs_diffusion::{
    NldGenerationMode, NldModeRequest, checkpoint_default_generation_mode, validate_mode_request,
};

/// The serve-level block-diffusion sampler flags. They apply to every
/// request; `None` leaves the checkpoint (then the reference) default.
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
}

impl NldServeOptions {
    /// The first of these flags that is set, as the command line spells it.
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

/// The mode a server decodes a Nemotron-Labs-Diffusion checkpoint in: the
/// `--generation-mode` flag, else the checkpoint's `default_generation_mode`.
/// `None` for any other checkpoint, or when neither can be read (the load
/// then reports the real error).
///
/// Used by: queue admission (`model_provider`) and the model worker.
pub(crate) fn resolve_serve_mode(
    model_path: &Path,
    generation_mode: Option<&str>,
) -> Option<NldGenerationMode> {
    let is_nld = crate::models::get_model_type(model_path).ok()
        == Some(crate::models::ModelType::NemotronLabsDiffusion);
    if !is_nld {
        return None;
    }
    match generation_mode {
        Some(mode) => NldGenerationMode::parse(mode).ok(),
        None => checkpoint_default_generation_mode(model_path).ok(),
    }
}

/// What server startup knows that decides whether a
/// Nemotron-Labs-Diffusion decode mode can be served.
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
}

/// Refuse, before loading, a `--generation-mode` or sampler flag the server
/// cannot honor: any non-`ar` mode on another model family, with tensor or
/// pipeline parallelism, with a draft model, or on a non-hybrid serving
/// role; a sampler flag outside `diffusion` mode; and either kind of flag
/// with `--no-batch`, whose legacy worker serves a Nemotron-Labs-Diffusion
/// checkpoint in its own default mode with the engine defaults and would
/// drop them silently.
pub(crate) fn validate_startup(startup: &NldServeStartup<'_>) -> Result<()> {
    let mode = validate_mode_request(
        startup.model_path,
        &NldModeRequest {
            generation_mode: startup.generation_mode,
            sampler_flag: startup.options.first_set(),
            parallel: startup.parallel,
            draft_model: startup.draft_model,
        },
    )
    .map_err(|message| anyhow::anyhow!("{message}"))?;
    if mode.is_some() && startup.no_batch {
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
    if let Some(mode) = mode.filter(|&mode| mode != NldGenerationMode::Ar)
        && startup.serving_mode != ServingMode::Hybrid
    {
        anyhow::bail!(
            "--generation-mode {} serves one request at a time on this node and needs the \
             hybrid serving role; remove --node-role or use --generation-mode ar",
            mode.name()
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "nld_serve_tests.rs"]
mod tests;
