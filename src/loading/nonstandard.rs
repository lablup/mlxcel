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

//! Non-standard directory loading paths.
//!
//! These families still load directly from a model directory, but they do not
//! fit the standard config-backed text-model registry.

use anyhow::Result;
use std::fmt::Display;
use std::path::Path;

use crate::LoadedModel;
use crate::model_metadata;
use crate::models::{self, ModelType};

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn is_nonstandard_model_type(model_type: ModelType) -> bool {
    model_metadata::is_nonstandard_model_type(model_type)
}

pub(crate) fn try_load_nonstandard_model_from_dir(
    model_type: ModelType,
    model_path: &Path,
    path_str: &str,
) -> Result<Option<LoadedModel>> {
    Ok(match model_type {
        // Muse Glimmer text-only: a flat mlx-lm config or a checkpoint with no
        // vision tower (#2384).
        ModelType::MuseGlimmer => Some(LoadedModel::MuseGlimmer(super::load_muse_glimmer_text(
            model_path,
        )?)),
        ModelType::Qwen35 => Some(
            super::load_pair_from_dir(path_str, models::Qwen35Model::load)
                .map(LoadedModel::Qwen35)?,
        ),
        ModelType::Qwen35Moe => Some(
            super::load_pair_from_dir(path_str, models::Qwen35Model::load)
                .map(LoadedModel::Qwen35Moe)?,
        ),
        ModelType::AceMusicLM => Some(
            super::load_pair_from_dir(path_str, |dir| {
                models::ace_music_loop::load(Path::new(&dir), None)
            })
            .map(LoadedModel::AceMusicLM)?,
        ),
        ModelType::Gemma3n => {
            Some(load_from_dir(path_str, models::Gemma3nModel::load).map(LoadedModel::Gemma3n)?)
        }
        ModelType::DiffusionGemma => Some(
            load_from_path(model_path, |path| models::DiffusionGemmaModel::load(path))
                .map(LoadedModel::DiffusionGemma)?,
        ),
        ModelType::Llada2Moe => Some(
            load_from_path(model_path, |path| models::Llada2MoeModel::load(path))
                .map(LoadedModel::Llada2Moe)?,
        ),
        ModelType::NemotronLabsDiffusion => Some(
            load_from_path(model_path, |path| {
                models::NemotronLabsDiffusionModel::load(path)
            })
            .map(LoadedModel::NemotronLabsDiffusion)?,
        ),
        ModelType::Mamba => Some(
            super::load_pair_from_dir(path_str, |path| models::MambaModel::load(&path))
                .map(LoadedModel::Mamba)?,
        ),
        ModelType::Mamba2 => Some(
            super::load_pair_from_dir(path_str, |path| models::Mamba2Model::load(&path))
                .map(LoadedModel::Mamba2)?,
        ),
        ModelType::Jamba => Some(
            super::load_pair_from_dir(path_str, |path| models::JambaModel::load(&path))
                .map(LoadedModel::Jamba)?,
        ),
        ModelType::FalconH1 => Some(
            super::load_pair_from_dir(path_str, |path| models::FalconH1Model::load(&path))
                .map(LoadedModel::FalconH1)?,
        ),
        ModelType::Lfm2 => Some(
            super::load_pair_from_dir(path_str, |path| models::Lfm2Model::load(&path))
                .map(LoadedModel::Lfm2)?,
        ),
        ModelType::Lfm3 => Some(
            super::load_pair_from_dir(path_str, |path| models::Lfm3Model::load(&path))
                .map(LoadedModel::Lfm3)?,
        ),
        ModelType::Lfm3Audio => Some(
            super::load_pair_from_dir(path_str, |path| models::Lfm3AudioModel::load(&path))
                .map(LoadedModel::Lfm3Audio)?,
        ),
        ModelType::Lfm2Moe => Some(
            super::load_pair_from_dir(path_str, |path| models::Lfm2Model::load(&path))
                .map(LoadedModel::Lfm2Moe)?,
        ),
        ModelType::Inkling => Some(
            super::load_pair_from_dir(path_str, |path| models::InklingModel::load(&path))
                .map(LoadedModel::Inkling)?,
        ),
        ModelType::Plamo2 => Some(
            super::load_pair_from_dir(path_str, |path| models::Plamo2Model::load(&path))
                .map(LoadedModel::Plamo2)?,
        ),
        ModelType::GraniteMoeHybrid => Some(
            super::load_pair_from_dir(path_str, |path| models::GraniteMoeHybridModel::load(&path))
                .map(LoadedModel::GraniteMoeHybrid)?,
        ),
        ModelType::NemotronH => Some(
            super::load_pair_from_dir(path_str, |path| models::NemotronHModel::load(&path))
                .map(LoadedModel::NemotronH)?,
        ),
        ModelType::NemotronNAS => Some(
            super::load_pair_from_dir(path_str, |path| models::NemotronNASModel::load(&path))
                .map(LoadedModel::NemotronNAS)?,
        ),
        ModelType::KimiLinear => Some(
            super::load_pair_from_dir(path_str, models::KimiLinearModel::load)
                .map(LoadedModel::KimiLinear)?,
        ),
        ModelType::KimiK3 => Some(
            super::load_pair_from_dir(path_str, models::KimiK3Model::load)
                .map(LoadedModel::KimiK3)?,
        ),
        ModelType::LongcatFlash => Some(
            super::load_pair_from_dir(path_str, |path| models::LongcatFlashNgramModel::load(&path))
                .map(LoadedModel::LongcatFlash)?,
        ),
        ModelType::LongcatFlashNgram => Some(
            super::load_pair_from_dir(path_str, |path| models::LongcatFlashNgramModel::load(&path))
                .map(LoadedModel::LongcatFlashNgram)?,
        ),
        ModelType::LongcatFlashSparse => Some(
            super::load_pair_from_dir(path_str, |path| {
                models::LongcatFlashSparseModel::load(&path)
            })
            .map(LoadedModel::LongcatFlashSparse)?,
        ),
        ModelType::YoutuLLM => Some(
            super::load_pair_from_dir(path_str, models::YoutuLanguageModel::load)
                .map(LoadedModel::YoutuLLM)?,
        ),
        ModelType::Rwkv7 => {
            Some(load_from_path(model_path, models::Rwkv7::load).map(LoadedModel::Rwkv7)?)
        }
        ModelType::Z1t => {
            Some(load_from_path(model_path, models::Z1t::load).map(LoadedModel::Z1t)?)
        }
        ModelType::RecurrentGemma => Some(
            super::load_pair_from_dir(path_str, |path| models::GriffinModel::load(&path))
                .map(LoadedModel::RecurrentGemma)?,
        ),
        _ => None,
    })
}

fn load_from_dir<T, E, F>(path_str: &str, load: F) -> Result<T>
where
    F: FnOnce(String) -> std::result::Result<T, E>,
    E: Display,
{
    load(path_str.to_owned()).map_err(|err| anyhow::anyhow!("{}", err))
}

fn load_from_path<T, E, F>(path: &Path, load: F) -> Result<T>
where
    F: FnOnce(&Path) -> std::result::Result<T, E>,
    E: Display,
{
    load(path).map_err(|err| anyhow::anyhow!("{}", err))
}

#[cfg(test)]
#[path = "nonstandard_tests.rs"]
mod tests;
