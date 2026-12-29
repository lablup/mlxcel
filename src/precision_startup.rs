// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Applying a measured FP4 precision selection when a model starts (issue
//! #4593).
//!
//! `mlxcel_core::autotune::precision` finds the entry that fits a checkpoint,
//! a device, a build and the settings. This module decides whether the start
//! at hand may follow it, keeps it in force on the thread that loads and runs
//! the model, and says in one line what happened. `generate` and both server
//! workers go through [`load_with_precision`], so the rules are the same.
//! `docs/tuning-profiles.md` ("Applying an entry") describes them for users.
//!
//! A selection is all or nothing. A start that cannot follow it everywhere,
//! for example because a drafter shares the thread, runs exactly as it would
//! without any entry, and says why when there was an entry to follow.

use std::path::Path;

use mlxcel_core::autotune::precision::{
    AdapterFiles, DigestCache, ExecutionIdentity, KvStorage, PrecisionLookup, PrecisionRefusal,
    PrecisionSelection, ProcessSetup, RefusalReason, WeightHashing, has_entry_for,
    lookup_precision,
};
use mlxcel_core::autotune::profile_file::printable;
use mlxcel_core::fp4_policy::{FP4_MODE_ENV, Fp4Mode, parse_fp4_mode};
use mlxcel_core::fp4_runtime::{InstalledCandidate, install_selection};

use crate::LoadedModel;
use crate::models::nemotron_labs_diffusion::NldGenerationMode;

/// Settings with which an operator chooses an FP4 route. One that is set wins
/// over an entry, also over an entry that was measured with it. The other
/// members of `PRECISION_SETTINGS` do not choose between W4A4 and W4A16, so
/// they only have to equal what the entry was measured with.
pub const FP4_ROUTE_SETTINGS: [&str; 7] = [
    FP4_MODE_ENV,
    "MLXCEL_NVFP4_W4A4_PREFILL",
    "MLXCEL_NVFP4_W4A4_DECODE",
    "MLXCEL_NVFP4_W4A4_MLP",
    "MLXCEL_FUSED_MOE_NVFP4",
    "MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS",
    "MLXCEL_DENSE_ATTN_QUANT",
];

/// Blocker of a start with a separate draft checkpoint: the drafter shares the
/// thread, and the MTP and DFlash round loops run the target outside the
/// engine, which is what tells a forward its phase. Prompt lookup has neither.
pub const DRAFT_MODEL: &str = "a draft model runs beside the target";

/// Blocker of a process that holds only a part of the model, as in pipeline,
/// tensor parallel and disaggregated serving: the entry was measured on the
/// whole one, and peers would have to agree on it.
pub const PARTIAL_MODEL: &str = "this process loads or runs only a part of the model";

/// Blocker of `mlxcel generate --output-audio`: a speech loop runs the model
/// outside the engine, for LFM2.5-Audio all of it.
pub const SPEECH_OUTPUT: &str = "speech output does not run through the text engine";

/// Blocker of a pipeline that runs a text model once per page region.
pub const PAGE_MODEL: &str = "page models do not follow precision entries";

/// What a start is about to load, and how.
#[derive(Debug, Clone)]
pub struct PrecisionStart<'a> {
    pub model_dir: &'a Path,
    /// The adapters fused into the weights, in load order.
    pub adapters: Vec<AdapterFiles>,
    /// The KV storage the start asks for. What it settles on is checked
    /// after the load.
    pub kv: KvStorage,
    /// Why the caller cannot follow a selection, if so.
    pub blocker: Option<&'static str>,
}

/// One line about a start's precision, for the caller to print or log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrecisionNotice {
    /// An entry is in force.
    Applied(String),
    /// An entry for this checkpoint exists and is not used.
    NotApplied(String),
}

impl std::fmt::Display for PrecisionNotice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Applied(text) => write!(f, "precision profile applied: {text}"),
            Self::NotApplied(text) => write!(f, "precision profile not applied: {text}"),
        }
    }
}

/// The selection in force on this thread, or none. Keep it alive until the
/// model is dropped.
#[derive(Default)]
#[must_use = "dropping it ends the selection"]
pub struct PrecisionScope {
    // Dropped first: it restores the thread to no candidate.
    installed: Option<InstalledCandidate>,
    selection: Option<PrecisionSelection>,
}

impl PrecisionScope {
    fn begin(selection: Option<PrecisionSelection>) -> Self {
        Self {
            installed: selection.as_ref().map(install_selection),
            selection,
        }
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.installed.is_some()
    }

    /// What tells KV computed under this selection from any other KV of the
    /// same model, for a cache that outlives the process. `None` without a
    /// selection, so that existing keys stay as they are.
    ///
    /// The fused adapters and their scales are part of it.
    ///
    /// It names the device and the kernels too, because the same candidate
    /// falls back on different launches where the kernels differ.
    #[must_use]
    pub fn cache_key(&self) -> Option<String> {
        let selection = self.selection.as_ref()?;
        let identity = &selection.entry.identity;
        let execution = &identity.execution;
        let mut key = format!(
            "{}|{}|{}",
            selection.candidate,
            execution.device.arch.as_deref().unwrap_or(""),
            execution.build.kernel_sources_sha256
        );
        for adapter in &identity.adapters {
            key.push_str(&format!("|{}:{}", adapter.sha256, adapter.scale));
        }
        Some(key)
    }
}

/// Load a model under the precision entry that fits, or without one.
///
/// `load` may run twice. An entry has to be in force while the weights load,
/// because some layouts are chosen there, but the KV storage and the way the
/// model generates are known only afterwards. When `unsuited` then names a
/// reason against the selection, the model is dropped and loaded again
/// without it, so that nothing the selection did at load survives.
///
/// Used by: the batched and the `--no-batch` server worker, `mlxcel generate`
pub fn load_with_precision<M, E>(
    start: &PrecisionStart<'_>,
    announce: impl Fn(&PrecisionNotice),
    load: impl FnMut() -> Result<M, E>,
    unsuited: impl Fn(&M) -> Option<String>,
) -> (PrecisionScope, Result<M, E>) {
    let (selection, notice) = select(start);
    load_under(selection, notice, announce, load, unsuited)
}

fn load_under<M, E>(
    selection: Option<PrecisionSelection>,
    notice: Option<PrecisionNotice>,
    announce: impl Fn(&PrecisionNotice),
    mut load: impl FnMut() -> Result<M, E>,
    unsuited: impl Fn(&M) -> Option<String>,
) -> (PrecisionScope, Result<M, E>) {
    let scope = PrecisionScope::begin(selection);
    let mut loaded = load();
    let reason = match &loaded {
        Ok(model) if scope.is_active() => unsuited(model),
        _ => None,
    };
    if let Some(reason) = reason {
        drop(loaded);
        drop(scope);
        mlxcel_core::memory::clear_cache();
        announce(&PrecisionNotice::NotApplied(format!(
            "{reason}; loading the model again without it"
        )));
        loaded = load();
        return (PrecisionScope::default(), loaded);
    }
    if let (Some(notice), Ok(_)) = (&notice, &loaded) {
        announce(notice);
    }
    (scope, loaded)
}

/// The entry this start follows, and the line about it.
fn select(start: &PrecisionStart<'_>) -> (Option<PrecisionSelection>, Option<PrecisionNotice>) {
    let blocker = start
        .blocker
        .map(ToString::to_string)
        .or_else(process_blocker);
    if let Some(reason) = blocker {
        return (None, refused(start.model_dir, &reason));
    }
    let setup = ProcessSetup {
        kv: start.kv,
        changes_model_at_load: changes_model_at_load(),
    };
    let execution = match ExecutionIdentity::current(&setup) {
        Ok(execution) => execution,
        Err(e) => return (None, refused(start.model_dir, &e.to_string())),
    };
    judge(lookup_precision(&PrecisionLookup {
        model_dir: start.model_dir,
        adapters: &start.adapters,
        execution: &execution,
        digests: &DigestCache::from_cache_root(),
        hashing: WeightHashing::CachedOnly,
    }))
}

/// A line for a start that did not look for an entry, when there is one.
fn refused(model_dir: &Path, reason: &str) -> Option<PrecisionNotice> {
    has_entry_for(model_dir).then(|| PrecisionNotice::NotApplied(printable(reason)))
}

/// Turn a lookup into a decision and at most one line. Nothing is said when
/// no entry is about this checkpoint, or profiles are off.
fn judge(
    lookup: Result<PrecisionSelection, PrecisionRefusal>,
) -> (Option<PrecisionSelection>, Option<PrecisionNotice>) {
    match lookup {
        Ok(selection) => {
            let line = printable(&format!(
                "{} from {} ({FP4_MODE_ENV}=w4a16 turns it off)",
                selection.candidate, selection.source
            ));
            (Some(selection), Some(PrecisionNotice::Applied(line)))
        }
        Err(refusal) => {
            let about_this_checkpoint = match &refusal.reason {
                RefusalReason::NoEntry
                | RefusalReason::Disabled
                | RefusalReason::UnreadableProfile(_) => false,
                RefusalReason::DifferentCheckpoint(fields) => *fields == ["adapters"],
                _ => true,
            };
            let line = about_this_checkpoint.then(|| {
                let source = refusal
                    .findings
                    .iter()
                    .find(|f| f.reason == refusal.reason)
                    .map(|f| format!(" ({})", f.source))
                    .unwrap_or_default();
                PrecisionNotice::NotApplied(printable(&format!("{refusal}{source}")))
            });
            (None, line)
        }
    }
}

/// Why no start of this process may follow an entry, if so.
fn process_blocker() -> Option<String> {
    if crate::backend::select_backend().name() != "mlx" {
        return Some("this backend does not run the kernels it was measured on".into());
    }
    explicit_route().map(|name| format!("{name} is set, and an explicit setting wins"))
}

/// The first of [`FP4_ROUTE_SETTINGS`] that is set for this process.
#[must_use]
pub fn explicit_route() -> Option<&'static str> {
    operator_route(|name| std::env::var_os(name))
}

/// The first of [`FP4_ROUTE_SETTINGS`] the operator set. `auto` is the default
/// and counts as unset; an empty or misspelled mode selects W4A16 and does
/// not.
fn operator_route(
    read: impl Fn(&'static str) -> Option<std::ffi::OsString>,
) -> Option<&'static str> {
    FP4_ROUTE_SETTINGS
        .into_iter()
        .find(|&name| match read(name) {
            None => false,
            Some(value) if name == FP4_MODE_ENV => {
                parse_fp4_mode(Some(&value)).mode != Fp4Mode::Auto
            }
            Some(_) => true,
        })
}

/// Whether the loaded model will differ from the checkpoint on disk:
/// `--surgery`, or a `--rope-*` or `--yarn-*` override. Both are installed for
/// the process before anything loads.
#[must_use]
pub fn changes_model_at_load() -> bool {
    #[cfg(feature = "surgery")]
    if crate::surgery::snapshot_active_pipeline().is_some() {
        return true;
    }
    crate::models::rope_overrides::installed().is_some()
}

/// A reason against a selection when `model` generates in a loop of its own
/// instead of on the engine, which is what tells a forward its phase.
/// `generation_mode` is `--generation-mode`.
#[must_use]
pub fn own_loop_reason(model: &LoadedModel, generation_mode: Option<&str>) -> Option<String> {
    let asked = generation_mode.and_then(|mode| NldGenerationMode::parse(mode).ok());
    let own_loop = match model {
        LoadedModel::DiffusionGemma(_)
        | LoadedModel::Llada2Moe(_)
        | LoadedModel::Florence2VLM(_)
        | LoadedModel::NemotronParseVLM(_)
        | LoadedModel::PipelineLlama(_) => true,
        LoadedModel::NemotronLabsDiffusion(nld) => {
            asked.unwrap_or_else(|| nld.default_generation_mode()) != NldGenerationMode::Ar
        }
        LoadedModel::DeepSeekV4(mir) if mir.is_mir() => {
            asked.is_some_and(|mode| mode != NldGenerationMode::Ar)
        }
        _ => false,
    };
    own_loop.then(|| "this model does not generate through the text engine here".to_string())
}

#[cfg(test)]
#[path = "precision_startup_tests.rs"]
mod tests;
