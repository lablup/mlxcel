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

//! What the model worker does with a full-model dispatch (#2757) once the
//! target is loaded: ask the exactness gate (#4426), then load the drafter.

use std::path::Path;
use std::time::Instant;

use mlxcel_core::speculative::full_model_drafter::full_model_pair_problem;

use crate::models::qwen4_exp_token_only_gate::{TokenOnlyExactness, token_only_declined_width};
use crate::server::SpeculativeDispatch;
use crate::{LanguageModel, LoadedModel};

impl SpeculativeDispatch {
    /// The dispatch that will actually run on `target`: [`Self::Disabled`]
    /// for token-only rounds the exactness gate declines, else `self`.
    ///
    /// Used by: the model worker's startup log and
    /// [`load_full_model_drafter`].
    pub(crate) fn gated_for<T: TokenOnlyExactness + ?Sized>(&self, target: &T) -> Self {
        match self.token_only_rounds() {
            Some(rounds) if token_only_declined_width(target, rounds.max_draft).is_some() => {
                Self::Disabled
            }
            _ => self.clone(),
        }
    }
}

/// Load the draft model of a full-model dispatch with `load` and check that it
/// pairs with `target`. `Ok(None)`, without calling `load`, for every other
/// dispatch and for one the exactness gate declines, which the scheduler then
/// turns off.
///
/// An error is a startup failure: the operator asked for a drafter and would
/// otherwise get plain decode with nothing but a debug line saying so.
///
/// Used by: the model worker.
pub(crate) fn load_full_model_drafter<T, E>(
    dispatch: &SpeculativeDispatch,
    target: &T,
    load: impl FnOnce(&Path) -> Result<LoadedModel, E>,
) -> Result<Option<LoadedModel>, String>
where
    T: LanguageModel + TokenOnlyExactness,
    E: std::fmt::Display,
{
    let effective = dispatch.gated_for(target);
    let Some(path) = effective.full_model_draft_path() else {
        return Ok(None);
    };
    let start = Instant::now();
    tracing::info!("Loading full-model drafter from {}", path.display());
    let drafter = load(path).map_err(|err| {
        format!(
            "Failed to load the full-model drafter from {}: {err}",
            path.display()
        )
    })?;
    if let Some(problem) = full_model_pair_problem(target, &drafter) {
        return Err(format!(
            "Refusing the full-model drafter {}: {problem}",
            path.display()
        ));
    }
    let snap = mlxcel_core::memory::snapshot();
    tracing::info!(
        load_seconds = start.elapsed().as_secs_f64(),
        active_bytes = snap.active_bytes,
        "Full-model drafter loaded in {:.3}s (resident after load: {:.2} GB)",
        start.elapsed().as_secs_f64(),
        snap.active_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(Some(drafter))
}
