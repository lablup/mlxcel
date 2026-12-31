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

//! Pre-load validation of a request for the decode modes that
//! Nemotron-Labs-Diffusion and MIR share (`--generation-mode`), used by
//! `mlxcel generate`/`run` and server startup.

use std::path::Path;

use super::{NldGenerationMode, checkpoint_default_generation_mode};
use crate::models::{ModelType, get_model_type, mir};

/// A family whose checkpoints decode in every [`NldGenerationMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerationModeFamily {
    NemotronLabsDiffusion,
    Mir,
}

impl GenerationModeFamily {
    /// The family of the checkpoint in `model_dir`; `None` for every model
    /// with one way to decode.
    pub fn of(model_dir: &Path) -> Option<Self> {
        match get_model_type(model_dir).ok()? {
            ModelType::NemotronLabsDiffusion => Some(Self::NemotronLabsDiffusion),
            ModelType::DeepSeekV4 if mir::is_mir_checkpoint(model_dir) => Some(Self::Mir),
            _ => None,
        }
    }

    /// The mode a checkpoint of this family decodes in without a flag. MIR's
    /// config names none, so it decodes autoregressively.
    pub fn default_mode(self, model_dir: &Path) -> Result<NldGenerationMode, String> {
        match self {
            Self::NemotronLabsDiffusion => checkpoint_default_generation_mode(model_dir),
            Self::Mir => Ok(NldGenerationMode::Ar),
        }
    }
}

/// What a command line asks of the shared decode modes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NldModeRequest<'a> {
    /// The `--generation-mode` value, when given.
    pub generation_mode: Option<&'a str>,
    /// The first block-diffusion sampler flag of Nemotron-Labs-Diffusion the
    /// command line set, as it is spelled (`--ar-weight`,
    /// `--diffusion-transfer-sampler`, ...).
    pub sampler_flag: Option<&'static str>,
    /// MIR's `--diffusion-block-length`, when given.
    pub block_length: Option<usize>,
    /// Whether MIR's `--diffusion-edit-threshold` is set.
    pub edit_threshold: bool,
    /// Whether tensor or pipeline parallelism is requested.
    pub parallel: bool,
    /// Whether a draft model is requested.
    pub draft_model: bool,
}

/// Refuse, before loading anything, a non-`ar` decode mode or one of its
/// flags when the checkpoint in `model_dir` belongs to a family that does not
/// have it, when the run asks for a parallel or speculative path the
/// model-owned loops do not take, or when a flag meets a mode that does not
/// read it.
///
/// Returns the mode a checkpoint of either family decodes in: the flag, else
/// the family's default. `None` means any other checkpoint.
///
/// Used by: `mlxcel generate` (`commands::generate_nld`) and server startup
/// (`crate::server::nld_serve`).
pub fn validate_mode_request(
    model_dir: &Path,
    request: &NldModeRequest<'_>,
) -> Result<Option<(GenerationModeFamily, NldGenerationMode)>, String> {
    let flag_mode = request
        .generation_mode
        .map(NldGenerationMode::parse)
        .transpose()?;
    let family = GenerationModeFamily::of(model_dir);
    if family.is_none()
        && let Some(mode) = flag_mode.filter(|&mode| mode != NldGenerationMode::Ar)
    {
        return Err(format!(
            "--generation-mode {} is only supported for Nemotron-Labs-Diffusion and MIR \
             checkpoints; DiffusionGemma and LLaDA-2 MoE always decode by diffusion and other \
             models, ordinary DeepSeek-V4 checkpoints included, decode autoregressively",
            mode.name()
        ));
    }
    if family != Some(GenerationModeFamily::NemotronLabsDiffusion)
        && let Some(flag) = request.sampler_flag
    {
        return Err(format!(
            "{flag} is only supported for Nemotron-Labs-Diffusion checkpoints"
        ));
    }
    let mir_flag = [
        (request.block_length.is_some(), "--diffusion-block-length"),
        (request.edit_threshold, "--diffusion-edit-threshold"),
    ]
    .into_iter()
    .find_map(|(set, flag)| set.then_some(flag));
    if family != Some(GenerationModeFamily::Mir)
        && let Some(flag) = mir_flag
    {
        return Err(format!("{flag} is only supported for MIR checkpoints"));
    }
    let Some(family) = family else {
        return Ok(None);
    };
    let mode = match flag_mode {
        Some(mode) => mode,
        None => family.default_mode(model_dir)?,
    };
    if mode != NldGenerationMode::Diffusion
        && let Some(flag) = request.sampler_flag.or(request
            .edit_threshold
            .then_some("--diffusion-edit-threshold"))
    {
        return Err(format!(
            "{flag} only applies with --generation-mode diffusion"
        ));
    }
    if mode == NldGenerationMode::Ar {
        if request.block_length.is_some() {
            return Err(
                "--diffusion-block-length only applies with --generation-mode diffusion or \
                 linear_speculative"
                    .to_string(),
            );
        }
        return Ok(Some((family, mode)));
    }
    if let Some(length) = request.block_length {
        mir::check_block_length(mode, length)?;
    }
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
    Ok(Some((family, mode)))
}

/// The advice that ends every refusal of a request the server's decode mode
/// cannot serve. The worker reports errors as text, so the routes recognize
/// the refusal by it and answer 400.
///
/// Used by: [`refuse_sampled_mir_mode`], the MIR request loop, and
/// `server::routes`.
pub const MODE_REFUSAL_ADVICE: &str = "use --generation-mode ar";

/// The error for a MIR canvas mode asked to sample. An unset temperature
/// decodes greedily; one that would be ignored is refused.
///
/// Used by: `mlxcel generate`, server startup, and the MIR request loop.
pub fn refuse_sampled_mir_mode(
    mode: NldGenerationMode,
    temperature: Option<f32>,
) -> Result<(), String> {
    match temperature {
        Some(temperature) if temperature != 0.0 => Err(format!(
            "--generation-mode {} decodes greedily and does not support temperature \
             {temperature}; leave it unset or 0, or {MODE_REFUSAL_ADVICE}",
            mode.name()
        )),
        _ => Ok(()),
    }
}
