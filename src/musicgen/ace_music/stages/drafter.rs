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

//! The checkpoint's DSpark drafter: what it has to match, and its weights.
//!
//! The drafter reads the language model's hidden states after five visits,
//! and which five depends on the loop depth: the config lists them for each
//! depth it was trained for. It runs in the dtype it is stored in or quantized
//! at load, since the language model keeps bf16.

use std::collections::BTreeMap;
use std::path::Path;

use mlxcel_core::drafter::dflash::drafter::read_drafter;
use mlxcel_core::drafter::dflash::model::DRAFTER_GROUP_SIZE;
use mlxcel_core::drafter::dflash::restricted::{RestrictedDraft, RestrictedHead};
use mlxcel_core::drafter::dflash::tensors::{check_dspark_dimensions, take_dspark_tensors};
use mlxcel_core::drafter::dflash::{DFlashConfig, DFlashDraftModel};
use mlxcel_core::weights::quantize_matrices_in_place;

use super::SongStage;
use super::draft_options::DraftOptions;
use super::lm::vocabulary;
use super::tokens::TokenIds;
use crate::models::ace_music_loop::LmShape;
use crate::musicgen::stage_draft::{RoundSampling, StageDrafter};

/// The drafter's folder in a checkpoint.
pub(in crate::musicgen::ace_music) const DRAFTER_DIR: &str = "drafter";

/// The drafter's own config, and the visits it reads.
struct Checked {
    config: DFlashConfig,
    taps: Vec<usize>,
}

/// Check from its `config.json` that the drafter in `dir` fits `lm` and can
/// draft as far as `options` ask.
///
/// # Errors
///
/// Names what does not fit.
pub(in crate::musicgen::ace_music) fn check(
    dir: &Path,
    options: &DraftOptions,
    lm: LmShape,
) -> Result<(), String> {
    read_checked(dir, options, lm).map(drop)
}

fn read_checked(dir: &Path, options: &DraftOptions, lm: LmShape) -> Result<Checked, String> {
    let path = dir.join("config.json");
    let named = |error: String| format!("drafter: {error}");
    let unread = |error: &dyn std::fmt::Display| named(format!("{}: {error}", path.display()));
    let text = std::fs::read_to_string(&path).map_err(|error| unread(&error))?;
    let text = crate::models::sanitize_config_json(&text);
    let raw: serde_json::Value = serde_json::from_str(&text).map_err(|error| unread(&error))?;
    let mut config = DFlashConfig::from_json(&raw).map_err(|error| unread(&error))?;
    let taps = taps_of_depth(&raw, lm.depth, lm.visits).map_err(named)?;
    if taps.len() != config.target_layer_ids.len() {
        return Err(named(format!(
            "target_layer_ids_by_depth lists {} visits for depth {}, but the drafter reads {}",
            taps.len(),
            lm.depth,
            config.target_layer_ids.len()
        )));
    }
    if !config.is_dspark() {
        return Err(named("it has no Markov head (markov_rank)".to_string()));
    }
    for (what, found, expected) in [
        ("hidden_size", config.hidden_size, lm.width),
        ("vocab_size", config.vocab_size, lm.vocabulary),
    ] {
        if found != expected {
            return Err(named(format!(
                "its {what} is {found} and the language model's is {expected}"
            )));
        }
    }
    if usize::try_from(config.mask_token_id).map_or(true, |id| id >= config.vocab_size) {
        return Err(named(format!(
            "mask_token_id {} is outside its vocabulary of {}",
            config.mask_token_id, config.vocab_size
        )));
    }
    if options.longest() > config.block_size {
        return Err(named(format!(
            "it drafts at most {} tokens a round, not {}",
            config.block_size,
            options.longest()
        )));
    }
    config.target_layer_ids.clone_from(&taps);
    config.num_target_layers = Some(lm.visits);
    check_dspark_dimensions(&config).map_err(named)?;
    Ok(Checked { config, taps })
}

pub(super) struct LmDrafter {
    pub follower: StageDrafter,
    taps: Vec<usize>,
    pub options: DraftOptions,
    /// A head per stage that drafts.
    heads: Vec<(SongStage, RestrictedHead)>,
}

impl LmDrafter {
    /// # Errors
    ///
    /// When the folder holds no drafter for this language model at this depth,
    /// or drafts fewer tokens than asked.
    pub(super) fn load(
        dir: &Path,
        options: &DraftOptions,
        lm: LmShape,
        ids: &TokenIds,
    ) -> Result<Self, String> {
        let named = |error: String| format!("drafter: {error}");
        let Checked { config, taps } = read_checked(dir, options, lm)?;
        let (_, weights) = read_drafter(dir).map_err(|error| named(error.to_string()))?;
        // A drafter is used without being asked for, so no shape in its files
        // may reach MLX unchecked.
        let mut weights = take_dspark_tensors(weights, &config).map_err(named)?;
        if let Some(bits) = options.bits {
            quantize_matrices_in_place(&mut weights, DRAFTER_GROUP_SIZE, bits).map_err(named)?;
        }
        let mut heads = Vec::new();
        for stage in [SongStage::Plan, SongStage::Score, SongStage::Music] {
            if options.length(stage) > 0 {
                let ranges = vocabulary(stage, ids);
                let head =
                    RestrictedHead::from_weights(&weights, &config, &ranges).map_err(named)?;
                heads.push((stage, head));
            }
        }
        let model = DFlashDraftModel::from_weights(&weights, config).map_err(named)?;
        Ok(Self {
            follower: StageDrafter::new(model).map_err(named)?,
            taps,
            options: options.clone(),
            heads,
        })
    }

    /// The visits whose hidden states the drafter reads.
    pub(super) fn taps(&self) -> &[usize] {
        &self.taps
    }

    /// How many tokens a round of `stage` drafts.
    pub(super) fn length(&self, stage: SongStage) -> usize {
        self.options.length(stage)
    }

    /// [`StageDrafter::propose`] with `stage`'s head.
    pub(super) fn propose(
        &mut self,
        stage: SongStage,
        anchor: i32,
        count: usize,
        round: &RoundSampling<'_>,
    ) -> Result<RestrictedDraft, String> {
        let (_, head) = self
            .heads
            .iter()
            .find(|(of, _)| *of == stage)
            .ok_or("the stage does not draft")?;
        self.follower
            .propose(head, anchor, count, self.options.rule(stage), round)
    }

    /// [`StageDrafter::propose_with`] with `stage`'s head.
    #[cfg(test)]
    pub(super) fn propose_told(
        &mut self,
        stage: SongStage,
        anchor: i32,
        count: usize,
        choose: impl FnMut(usize, &MlxArray) -> UniquePtr<MlxArray>,
    ) -> Result<RestrictedDraft, String> {
        let (_, head) = self
            .heads
            .iter()
            .find(|(of, _)| *of == stage)
            .ok_or("the stage does not draft")?;
        self.follower.propose_with(head, anchor, count, choose)
    }
}

/// The visits the drafter reads at `depth`, from `target_layer_ids_by_depth`.
fn taps_of_depth(
    config: &serde_json::Value,
    depth: usize,
    visits: usize,
) -> Result<Vec<usize>, String> {
    let field = config
        .get("target_layer_ids_by_depth")
        .ok_or("config.json has no target_layer_ids_by_depth")?;
    let by_depth: BTreeMap<usize, Vec<usize>> = serde_json::from_value(field.clone())
        .map_err(|error| format!("target_layer_ids_by_depth: {error}"))?;
    let taps = by_depth.get(&depth).ok_or_else(|| {
        let depths: Vec<String> = by_depth.keys().map(usize::to_string).collect();
        format!(
            "it was not trained for loop depth {depth}, only for {}",
            depths.join(", ")
        )
    })?;
    if taps.is_empty() || !taps.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(format!(
            "the visits {taps:?} of depth {depth} are not strictly increasing"
        ));
    }
    if taps.last().is_some_and(|&last| last >= visits) {
        return Err(format!(
            "the visits {taps:?} of depth {depth} reach past the language model's {visits}"
        ));
    }
    Ok(taps.clone())
}

#[cfg(test)]
use mlxcel_core::{MlxArray, UniquePtr};

#[cfg(test)]
#[path = "drafter_tests.rs"]
mod tests;
