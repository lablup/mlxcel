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

//! Pre-load validation of a request for Nemotron-Labs-Diffusion's decode
//! modes, shared by `mlxcel generate`/`run` and server startup.

use std::path::Path;

use super::{NldGenerationMode, checkpoint_default_generation_mode};

/// What a command line asks of the Nemotron-Labs-Diffusion decode modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NldModeRequest<'a> {
    /// The `--generation-mode` value, when given.
    pub generation_mode: Option<&'a str>,
    /// The first block-diffusion sampler flag the command line set, as it is
    /// spelled (`--ar-weight`, `--diffusion-transfer-sampler`, ...).
    pub sampler_flag: Option<&'static str>,
    /// Whether tensor or pipeline parallelism is requested.
    pub parallel: bool,
    /// Whether a draft model is requested.
    pub draft_model: bool,
}

/// Refuse, before loading anything, a non-`ar` decode mode or a
/// block-diffusion sampler flag when the checkpoint in `model_dir` is not
/// Nemotron-Labs-Diffusion, when the run asks for a parallel or speculative
/// path the model-owned loops do not take, or when a sampler flag meets a
/// mode that does not read it.
///
/// Returns the mode the run decodes in (the flag, else the checkpoint's
/// `default_generation_mode`) for a Nemotron-Labs-Diffusion checkpoint, and
/// `None` for any other.
///
/// Used by: `mlxcel generate` (`commands::generate_nld`) and server startup
/// (`crate::server::nld_serve`).
pub fn validate_mode_request(
    model_dir: &Path,
    request: &NldModeRequest<'_>,
) -> Result<Option<NldGenerationMode>, String> {
    let flag_mode = request
        .generation_mode
        .map(NldGenerationMode::parse)
        .transpose()?;
    let is_nld = crate::models::get_model_type(model_dir).ok()
        == Some(crate::models::ModelType::NemotronLabsDiffusion);
    if !is_nld {
        if let Some(mode) = flag_mode.filter(|&mode| mode != NldGenerationMode::Ar) {
            return Err(format!(
                "--generation-mode {} is only supported for Nemotron-Labs-Diffusion checkpoints; \
                 DiffusionGemma and LLaDA-2 MoE always decode by diffusion and other models \
                 decode autoregressively",
                mode.name()
            ));
        }
        if let Some(flag) = request.sampler_flag {
            return Err(format!(
                "{flag} is only supported for Nemotron-Labs-Diffusion checkpoints"
            ));
        }
        return Ok(None);
    }
    let mode = match flag_mode {
        Some(mode) => mode,
        None => checkpoint_default_generation_mode(model_dir)?,
    };
    if let Some(flag) = request.sampler_flag
        && mode != NldGenerationMode::Diffusion
    {
        return Err(format!(
            "{flag} only applies with --generation-mode diffusion"
        ));
    }
    if mode != NldGenerationMode::Ar {
        let name = mode.name();
        if request.parallel {
            return Err(format!(
                "--generation-mode {name} does not support tensor or pipeline parallelism"
            ));
        }
        if request.draft_model {
            return Err(format!(
                "--generation-mode {name} does not support a draft model (--draft-model, \
                 --model-draft); the mode already decodes several tokens per forward"
            ));
        }
    }
    Ok(Some(mode))
}
