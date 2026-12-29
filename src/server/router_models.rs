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

//! Router-mode model pool (llama-server b10621 compatible, issue #1438).
//!
//! b10621's router server discovers models from three sources: its download
//! cache (removable, `POST /models` downloads into it), the `--models-dir`
//! directory, and `--models-preset` INI sections, with name collisions
//! resolved cache < models-dir < preset. It spawns one child llama-server
//! process per loaded model and proxies requests to the child the request's
//! `model` field names. mlxcel serves the same HTTP surface from one
//! process: each pool entry, once loaded, owns a full [`AppState`] plus its
//! axum [`Router`], and the dispatcher forwards the request into that
//! sub-app in-process instead of over a child socket. The state machine
//! mirrors upstream's `UNLOADED -> LOADING -> LOADED` plus the transient
//! `DOWNLOADING` while `POST /models` fetches a repository into the cache (a
//! failed load returns to `unloaded` with a failure recorded, which is
//! b10621's failed shape), `--models-max` bounds the concurrently loaded set
//! with LRU eviction, and `--models-autoload` (plus the per-request
//! `?autoload=` override) loads on demand.
//!
//! Confinement: entry names come only from discovery, the cache store, or
//! operator-authored presets; requests resolve names through the registry (a
//! request can never smuggle a path); a discovered entry whose canonical
//! path escapes the canonical models directory (a symlink pointing outside
//! it) is skipped at scan time; and cache downloads/removals go through the
//! store's sanitized `<owner>/<name>` composition with containment
//! re-asserted before any deletion (see [`super::router_cache`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::Context;
use axum::body::Body;
use futures::StreamExt;

use super::model_provider::WorkerExitObserver;
use super::router_cache::CacheSource;
use super::router_lifecycle::{
    DownloadState, ErrorBody, LifecycleCoordinator, LifecycleSnapshot, ModelEvictionOutcome,
    ModelEvictionReport, ModelLifecycle, ModelLifecycleState, OperationError, OperationKind,
    OperationResult, OperationState, OperationTarget, ProgressBytes, stable_model_identity,
};
use super::router_presets::{PresetCliOverrides, PresetSection, RouterPresets};
use super::{AppState, ChatTemplateProcessor, ModelProvider, ServerStartupConfig};
use crate::server::panic_report::report_join_error;

const ROUTER_DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const ROUTER_WORKER_EXIT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);
const ROUTER_LOAD_READY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);
/// How long the router's `shutdown_all` drain waits for each model worker at
/// process exit (#2738).
///
/// The drain covers every worker in the pool; `ROUTER_WORKER_EXIT_TIMEOUT`
/// bounds one worker's exit observation inside it. Model load has no
/// cancellation point, so a worker still loading when this deadline expires
/// keeps running. `main` then returns while that worker may still free MLX
/// arrays, and a CPU build (the only backend whose allocator is a
/// function-local static) may abort with `pure virtual method called` at
/// exit. The drain logs that it finished with pending resources instead of
/// treating it as a clean exit.
pub const ROUTER_SHUTDOWN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(150);

#[cfg(test)]
type RescanAfterSnapshotHook = Arc<dyn Fn() + Send + Sync + 'static>;
#[cfg(test)]
type ModelActionBeforeExecuteHook = Arc<dyn Fn() + Send + Sync + 'static>;
#[cfg(test)]
type LoadCurrentCheckBeforeReservationHook = Arc<dyn Fn() + Send + Sync + 'static>;
#[cfg(test)]
type LoadAfterReservationHook = Arc<dyn Fn() + Send + Sync + 'static>;
#[cfg(test)]
type ModelAppFactory = Arc<
    dyn Fn(&Path, super::config::ServerConfig) -> anyhow::Result<(AppState, axum::Router)>
        + Send
        + Sync
        + 'static,
>;

/// b10621 `server_model_status` (the subset an in-process pool reaches;
/// `downloaded` is upstream's "erase on next reload" marker, which the
/// in-process pool replaces with an immediate rescan).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterModelStatus {
    Unloaded,
    Loading,
    Loaded,
    Downloading,
}

impl RouterModelStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Unloaded => "unloaded",
            Self::Loading => "loading",
            Self::Loaded => "loaded",
            Self::Downloading => "downloading",
        }
    }
}

/// b10621 `server_model_source`: where an entry came from, which decides
/// `can_remove` (only cache entries are removable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterModelSource {
    Cache,
    ModelsDir,
    Preset,
}

impl RouterModelSource {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cache => "cache",
            Self::ModelsDir => "models_dir",
            Self::Preset => "preset",
        }
    }
}

/// One discovered model.
pub struct RouterModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub source: RouterModelSource,
    /// Preset aliases (b10621 lists them on the model object and resolves
    /// them for request routing).
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub ui_model_id: String,
    pub source_key_hash: String,
    /// Hidden by a preset's `dedup-cache-models` (still resolvable by name).
    pub hidden: bool,
    /// The preset section that shaped this entry, for the `status.preset`
    /// INI block; `None` when no named section applies.
    preset: Option<PresetSection>,
    /// Per-model server config: the router's own CLI config overlaid with
    /// this model's preset (issue #1438).
    config: super::config::ServerConfig,
    state: Mutex<EntryState>,
    lifecycle: Arc<ModelLifecycle>,
    last_used: AtomicI64,
}

#[derive(Default)]
struct EntryState {
    /// The loaded sub-app; `Some` while loading or loaded.
    app: Option<LoadedApp>,
    /// Set when the last load or download failed; cleared by the next
    /// attempt.
    failed: bool,
    /// `Some` while `POST /models` is downloading this entry into the cache.
    download: Option<DownloadInFlight>,
}

struct DownloadInFlight {
    cancel: Arc<AtomicBool>,
    operation_id: String,
    /// b10621 `loaded_info` during a download:
    /// `{"progress": {url: {"done": n, "total": n}}}`.
    progress: serde_json::Value,
}

#[derive(Debug)]
struct DownloadOperationProgressState {
    resolved_revision: String,
    total_bytes: Option<u64>,
    completed_by_url: BTreeMap<String, u64>,
    observed_total_by_url: BTreeMap<String, u64>,
}

impl DownloadOperationProgressState {
    fn new(requested_revision: String) -> Self {
        Self {
            resolved_revision: requested_revision,
            total_bytes: None,
            completed_by_url: BTreeMap::new(),
            observed_total_by_url: BTreeMap::new(),
        }
    }

    fn progress_bytes(&self) -> ProgressBytes {
        let completed_bytes = self
            .completed_by_url
            .values()
            .fold(0u64, |acc, value| acc.saturating_add(*value));
        if let Some(total_bytes) = self.total_bytes {
            return ProgressBytes {
                completed_bytes,
                total_bytes: Some(total_bytes),
                indeterminate: false,
            };
        }
        let all_known = !self.observed_total_by_url.is_empty()
            && self.observed_total_by_url.len() == self.completed_by_url.len()
            && self.observed_total_by_url.values().all(|total| *total > 0);
        let total_bytes = all_known.then(|| {
            self.observed_total_by_url
                .values()
                .fold(0u64, |acc, value| acc.saturating_add(*value))
        });
        ProgressBytes {
            completed_bytes,
            total_bytes,
            indeterminate: total_bytes.is_none(),
        }
    }
}

/// What an unload does with the entry's running background Responses jobs
/// (issue #2901).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackgroundJobsOnUnload {
    /// End them as `failed`: the caller asked for this model to go away.
    Fail,
    /// Back out of the unload: an eviction only ever takes an idle model.
    Refuse,
}

#[derive(Clone)]
struct LoadedApp {
    state: AppState,
    router: axum::Router,
}

impl RouterModelEntry {
    fn status(&self) -> RouterModelStatus {
        let guard = match self.state.lock() {
            Ok(guard) => guard,
            Err(_) => return RouterModelStatus::Unloaded,
        };
        if guard.download.is_some() {
            return RouterModelStatus::Downloading;
        }
        match &guard.app {
            None => RouterModelStatus::Unloaded,
            Some(app) => {
                if app.state.model_provider.is_loaded() {
                    RouterModelStatus::Loaded
                } else if app.state.model_provider.is_chat_unavailable() {
                    // The worker gave up: the b10621 failed shape is
                    // "unloaded" with a failure recorded.
                    RouterModelStatus::Unloaded
                } else {
                    RouterModelStatus::Loading
                }
            }
        }
    }

    fn failed(&self) -> bool {
        let Ok(guard) = self.state.lock() else {
            return false;
        };
        guard.failed
            || guard
                .app
                .as_ref()
                .is_some_and(|app| app.state.model_provider.is_chat_unavailable())
    }

    /// b10621 `is_running`: loading or loaded (a downloading entry is not
    /// running; it has no weights to serve).
    pub fn is_running(&self) -> bool {
        matches!(
            self.status(),
            RouterModelStatus::Loading | RouterModelStatus::Loaded
        )
    }

    pub fn reserves_capacity(&self) -> bool {
        self.lifecycle.reserves_capacity()
    }

    fn worker_exit_observer(&self) -> Option<Arc<WorkerExitObserver>> {
        self.state.lock().ok().and_then(|guard| {
            guard
                .app
                .as_ref()
                .map(|app| app.state.model_provider.worker_exit_observer())
        })
    }

    fn worker_exit_observed(&self) -> bool {
        self.worker_exit_observer()
            .as_ref()
            .map(|observer| observer.observed())
            .unwrap_or(true)
    }

    pub fn is_downloading(&self) -> bool {
        self.state
            .lock()
            .map(|guard| guard.download.is_some())
            .unwrap_or(false)
    }

    fn router(&self) -> Option<axum::Router> {
        self.state
            .lock()
            .ok()?
            .app
            .as_ref()
            .map(|app| app.router.clone())
    }

    /// Observe a loaded provider without routing, admission, autoload or LRU touch.
    #[cfg(feature = "webui")]
    pub(crate) fn runtime_observation_state(&self, expected_revision: u64) -> Option<AppState> {
        let guard = self.state.lock().ok()?;
        if self.hidden || self.lifecycle_revision() != expected_revision {
            return None;
        }
        let app = guard.app.as_ref()?;
        app.state
            .model_provider
            .is_loaded()
            .then(|| app.state.clone())
    }

    pub fn lifecycle_snapshot(&self) -> LifecycleSnapshot {
        self.lifecycle.snapshot()
    }

    /// The loaded sub-app's Responses store; `None` while unloaded or when
    /// the store is disabled (`--responses-store-max-entries 0`).
    fn responses_store(&self) -> Option<Arc<super::responses_store::ResponsesStore>> {
        self.state
            .lock()
            .ok()?
            .app
            .as_ref()
            .and_then(|app| app.state.responses_store.clone())
    }

    /// Background Responses jobs (`background: true`) this entry is still
    /// running. A job holds no request lease once its create call returned,
    /// so `active_requests` does not see it (issue #2901).
    pub fn active_background_jobs(&self) -> usize {
        self.responses_store()
            .map_or(0, |store| store.active_background_jobs())
    }

    /// Whether eviction must leave this entry loaded: a request is in flight
    /// or a background Responses job is still running.
    ///
    /// Used by: both eviction sites in the load path (explicit target and
    /// LRU) and the post-drain recheck of an eviction unload.
    pub fn is_busy_for_eviction(&self) -> bool {
        self.lifecycle_snapshot().active_requests > 0 || self.active_background_jobs() > 0
    }

    /// Whether this entry's Responses store knows `id`. Read-only: no LRU
    /// stamp, no admission, no autoload.
    fn holds_response(&self, id: &str) -> bool {
        self.responses_store()
            .is_some_and(|store| store.contains_response(id))
    }

    pub fn lifecycle_revision(&self) -> u64 {
        self.lifecycle.revision()
    }

    fn download_progress_json(&self) -> Option<serde_json::Value> {
        self.state
            .lock()
            .ok()?
            .download
            .as_ref()
            .map(|d| d.progress.clone())
    }
}

/// Provider-confirmed capability facts projected only after an entry has a loaded provider.
#[derive(Debug, Clone, Copy)]
pub struct RouterCatalogProviderCapabilities {
    pub image_input: bool,
    pub audio_input: bool,
    /// `"diffusing": true` is answered with replacement previews in the mode
    /// the provider runs in.
    pub denoising_previews: bool,
}

impl From<&AppState> for RouterCatalogProviderCapabilities {
    fn from(state: &AppState) -> Self {
        Self {
            image_input: state.media_support.image,
            audio_input: state.media_support.audio,
            denoising_previews: state.denoising_previews,
        }
    }
}

/// Read-only model data projected to WebUI catalog adapters.
#[derive(Debug, Clone)]
pub struct RouterCatalogModel {
    pub name: String,
    pub path: PathBuf,
    pub source: RouterModelSource,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub ui_model_id: String,
    pub source_key_hash: String,
    pub hidden: bool,
    pub removal_blocked_reason: Option<String>,
    pub lifecycle: LifecycleSnapshot,
    pub revision: u64,
    pub generation: u64,
    pub catalog_epoch: u64,
    pub provider_capabilities: Option<RouterCatalogProviderCapabilities>,
}

/// A status snapshot for `GET /models` and the SSE stream.
#[derive(Debug, Clone)]
pub struct RouterModelSnapshot {
    pub name: String,
    pub status: RouterModelStatus,
    pub failed: bool,
    pub vision: bool,
    pub audio: bool,
    pub source: RouterModelSource,
    pub aliases: Vec<String>,
    pub tags: Vec<String>,
    pub hidden: bool,
    /// `{"progress": {...}}` while downloading (b10621 `loaded_info`).
    pub download_info: Option<serde_json::Value>,
    /// The preset section as INI text (b10621 `status.preset`).
    pub preset_ini: Option<String>,
}

/// Model sources the pool reconciles on every rescan (issue #1438).
#[derive(Default)]
pub struct RouterSources {
    /// `--models-dir` discovery root.
    pub models_dir: Option<PathBuf>,
    /// The model cache (mlxcel model store) with its downloader.
    pub cache: Option<CacheSource>,
    /// Parsed `--models-preset` sections.
    pub presets: RouterPresets,
}

/// The pool shared by every router-mode handler.
pub struct RouterPool {
    entries: RwLock<BTreeMap<String, Arc<RouterModelEntry>>>,
    sources: RouterSources,
    /// Template for each per-model [`ServerStartupConfig`]; the router's own
    /// CLI arguments apply to every model (the b10621 base-preset overlay),
    /// and each model's preset section overlays underneath them.
    base_startup: ServerStartupConfig,
    api_keys: super::ApiKeys,
    cli_overrides: PresetCliOverrides,
    pub models_max: usize,
    pub autoload_default: bool,
    events: tokio::sync::broadcast::Sender<serde_json::Value>,
    lifecycle: Arc<LifecycleCoordinator>,
    revision_authority: Arc<AtomicU64>,
    catalog_epoch: AtomicU64,
    /// Serializes model loads so two concurrent autoloads cannot race the
    /// capacity check or contend the accelerator during weight upload.
    load_lock: tokio::sync::Mutex<()>,
    /// Serializes cache writers; additional accepted downloads remain queued
    /// in the bounded operation coordinator until this lock is available.
    download_lock: tokio::sync::Mutex<()>,
    #[cfg(test)]
    rescan_after_snapshot_hook: Mutex<Option<RescanAfterSnapshotHook>>,
    #[cfg(test)]
    model_action_before_execute_hook: Mutex<Option<ModelActionBeforeExecuteHook>>,
    #[cfg(test)]
    load_current_check_before_reservation_hook:
        Mutex<Option<LoadCurrentCheckBeforeReservationHook>>,
    #[cfg(test)]
    load_after_reservation_hook: Mutex<Option<LoadAfterReservationHook>>,
    #[cfg(test)]
    model_app_factory: Mutex<Option<ModelAppFactory>>,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelActionEvictionTarget<'a> {
    pub model_id: &'a str,
    pub expected_revision: u64,
}

impl<'a> ModelActionEvictionTarget<'a> {
    pub fn new(model_id: &'a str, expected_revision: u64) -> Self {
        Self {
            model_id,
            expected_revision,
        }
    }
}

#[derive(Debug, Clone)]
struct OwnedModelActionEvictionTarget {
    model_id: String,
    expected_revision: u64,
}

#[derive(Default)]
struct ModelActionLoadOptions {
    eviction_target: Option<OwnedModelActionEvictionTarget>,
    #[cfg(feature = "webui")]
    profile: Option<super::webui::load_profile::UiLoadProfile>,
}

/// Why a name failed to resolve, load, download, or be removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouterPoolError {
    MissingName,
    NotFound(String),
    NotLoaded,
    LoadFailed(String),
    Capacity(String),
    /// b10621: only cache-sourced models are removable.
    NotRemovable(String),
    /// `POST /models` on a name the pool already has.
    AlreadyExists(String),
    /// A WebUI operation was recorded but rejected before background execution.
    OperationRejected(ErrorBody),
    LoadFailedWithEviction {
        message: String,
        eviction: ModelEvictionReport,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterModelAction {
    Load,
    Unload,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterShutdownReport {
    pub attempted: usize,
    pub completed: Vec<String>,
    pub remaining: Vec<String>,
    pub timed_out: bool,
}

#[derive(Clone)]
struct LoadStartOutcome {
    entry: Arc<RouterModelEntry>,
    eviction: Option<ModelEvictionReport>,
}

#[derive(Debug, Clone)]
struct LoadEntryExpectation {
    model_id: String,
    revision: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SnapshotPhysicalIdentity {
    canonical_path: PathBuf,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn snapshot_physical_identity(path: &Path) -> anyhow::Result<SnapshotPhysicalIdentity> {
    let canonical_path = path
        .canonicalize()
        .with_context(|| format!("failed to canonicalize model snapshot {}", path.display()))?;
    let metadata = std::fs::metadata(&canonical_path)
        .with_context(|| format!("failed to stat model snapshot {}", canonical_path.display()))?;
    if !metadata.is_dir() {
        anyhow::bail!(
            "model snapshot is not a directory: {}",
            canonical_path.display()
        );
    }
    Ok(SnapshotPhysicalIdentity {
        canonical_path,
        #[cfg(unix)]
        dev: {
            use std::os::unix::fs::MetadataExt;
            metadata.dev()
        },
        #[cfg(unix)]
        ino: {
            use std::os::unix::fs::MetadataExt;
            metadata.ino()
        },
    })
}

fn path_tree_overlap(left: &Path, right: &Path) -> bool {
    left.starts_with(right) || right.starts_with(left)
}

#[derive(Clone)]
struct EvictionTarget {
    entry: Arc<RouterModelEntry>,
    expectation: LoadEntryExpectation,
}

impl EvictionTarget {
    fn model_id(&self) -> &str {
        &self.expectation.model_id
    }
}

impl RouterPool {
    pub fn new(
        sources: RouterSources,
        base_startup: ServerStartupConfig,
        api_keys: super::ApiKeys,
        cli_overrides: PresetCliOverrides,
        models_max: usize,
        autoload_default: bool,
    ) -> anyhow::Result<Self> {
        let (events, _) = tokio::sync::broadcast::channel(256);
        let pool = Self {
            entries: RwLock::new(BTreeMap::new()),
            sources,
            base_startup,
            api_keys,
            cli_overrides,
            models_max,
            autoload_default,
            events,
            lifecycle: Arc::new(LifecycleCoordinator::new()),
            revision_authority: Arc::new(AtomicU64::new(1)),
            catalog_epoch: AtomicU64::new(0),
            load_lock: tokio::sync::Mutex::new(()),
            download_lock: tokio::sync::Mutex::new(()),
            #[cfg(test)]
            rescan_after_snapshot_hook: Mutex::new(None),
            #[cfg(test)]
            model_action_before_execute_hook: Mutex::new(None),
            #[cfg(test)]
            load_current_check_before_reservation_hook: Mutex::new(None),
            #[cfg(test)]
            load_after_reservation_hook: Mutex::new(None),
            #[cfg(test)]
            model_app_factory: Mutex::new(None),
        };
        pool.rescan()?;
        Ok(pool)
    }

    #[cfg(test)]
    pub(super) fn set_rescan_after_snapshot_hook(&self, hook: Option<RescanAfterSnapshotHook>) {
        *self
            .rescan_after_snapshot_hook
            .lock()
            .expect("rescan hook mutex poisoned") = hook;
    }

    #[cfg(test)]
    pub(super) fn set_model_action_before_execute_hook(
        &self,
        hook: Option<ModelActionBeforeExecuteHook>,
    ) {
        *self
            .model_action_before_execute_hook
            .lock()
            .expect("model action hook mutex poisoned") = hook;
    }

    #[cfg(test)]
    pub(super) fn set_load_current_check_before_reservation_hook(
        &self,
        hook: Option<LoadCurrentCheckBeforeReservationHook>,
    ) {
        *self
            .load_current_check_before_reservation_hook
            .lock()
            .expect("load current-check hook mutex poisoned") = hook;
    }

    #[cfg(test)]
    pub(super) fn set_load_after_reservation_hook(&self, hook: Option<LoadAfterReservationHook>) {
        *self
            .load_after_reservation_hook
            .lock()
            .expect("load after-reservation hook mutex poisoned") = hook;
    }

    #[cfg(test)]
    pub(super) fn set_model_app_factory_for_tests(&self, factory: Option<ModelAppFactory>) {
        *self
            .model_app_factory
            .lock()
            .expect("model app factory mutex poisoned") = factory;
    }

    /// Build the per-model [`super::config::ServerConfig`] by overlaying the
    /// entry's preset section onto a clone of the router's startup config and
    /// re-running the CLI's own resolution pipeline, so preset keys and CLI
    /// flags resolve identically (per-model `generation_config.json` sampling
    /// defaults included).
    fn build_entry_config(
        &self,
        name: &str,
        path: &Path,
        section: &PresetSection,
    ) -> super::config::ServerConfig {
        let mut startup = self.base_startup.clone();
        startup.model_path = path.to_path_buf();
        super::router_presets::apply_section_to_startup(&mut startup, section, &self.cli_overrides);
        let mut config = super::startup::build_server_config(&startup, self.api_keys.clone());
        // The name a model answers with is its directory name / repo id; the
        // router's own --alias never leaks into models, the b10621
        // preset-strip rule. Preset aliases do apply.
        config.model_alias = Some(name.to_string());
        let mut aliases = vec![name.to_string()];
        aliases.extend(section.aliases.iter().cloned());
        config.model_aliases = aliases;
        config
    }

    fn ui_identity_for(&self, name: &str, source: RouterModelSource) -> (String, String) {
        let (source_key, rank) = match source {
            RouterModelSource::Cache => ("cache:mlxcel-managed-cache-v1".to_string(), 0),
            RouterModelSource::ModelsDir => ("models_dir:primary-redacted-root".to_string(), 1),
            RouterModelSource::Preset => (format!("preset:{name}"), 2),
        };
        stable_model_identity(source.as_str(), rank, &source_key, name)
    }

    fn fresh_lifecycle(&self, download: DownloadState) -> Arc<ModelLifecycle> {
        Arc::new(ModelLifecycle::new_with_revision_authority(
            download,
            self.revision_authority.clone(),
        ))
    }

    /// Scan every source and reconcile the registry (b10621 `load_models`):
    /// cache snapshots, then `--models-dir` directories (overriding cache
    /// names), then preset sections (defining new models or re-sourcing
    /// discovered ones). New names appear as unloaded entries; removed names
    /// drop their entry unless the model is still running or downloading.
    pub fn rescan(&self) -> anyhow::Result<()> {
        // Phase 1: enumerate sources and build replacement entries without
        // holding the registry lock (config building reads the checkpoint's
        // generation_config.json).
        let mut discovered: BTreeMap<String, (PathBuf, RouterModelSource)> = BTreeMap::new();
        if let Some(cache) = &self.sources.cache {
            for (name, path) in cache.list() {
                discovered.insert(name, (path, RouterModelSource::Cache));
            }
        }
        if let Some(dir) = &self.sources.models_dir {
            for (name, path) in discover_models(dir)? {
                discovered.insert(name, (path, RouterModelSource::ModelsDir));
            }
        }
        for (name, section) in &self.sources.presets.models {
            if let Some(path) = &section.model_path {
                if regular_file_exists(&path.join("config.json")) {
                    discovered.insert(name.clone(), (path.clone(), RouterModelSource::Preset));
                } else {
                    tracing::warn!(
                        "router: preset '[{name}]' names a checkpoint without a regular config.json; skipping"
                    );
                }
            } else if let Some(repo) = &section.hf_repo {
                let Some(cache) = &self.sources.cache else {
                    tracing::warn!(
                        "router: preset '[{name}]' names hf-repo '{repo}' but no model cache \
                         is configured; skipping"
                    );
                    continue;
                };
                let path = cache.snapshot_dir(repo);
                if regular_file_exists(&path.join("config.json")) {
                    discovered.insert(name.clone(), (path, RouterModelSource::Preset));
                } else {
                    tracing::warn!(
                        "router: preset '[{name}]' names hf-repo '{repo}', which is not in the \
                         cache; download it first (POST /models or `mlxcel download {repo}`)"
                    );
                }
            } else if let Some((path, _)) = discovered.get(name.as_str()).cloned() {
                // Overlay-only section: the model keeps its discovered path
                // but is re-sourced as preset, upstream's merge rule.
                discovered.insert(name.clone(), (path, RouterModelSource::Preset));
            } else {
                tracing::warn!(
                    "router: preset '[{name}]' names no checkpoint (model= / hf-repo=) and \
                     matches no discovered model"
                );
            }
        }

        // A preset with `dedup-cache-models` hides cache entries that resolve
        // to the snapshot the preset itself serves.
        let mut hidden_names: Vec<String> = Vec::new();
        for (pname, section) in &self.sources.presets.models {
            if !section.dedup_cache_models {
                continue;
            }
            let preset_path = discovered.get(pname.as_str()).map(|(p, _)| p.clone());
            let Some(preset_path) = preset_path else {
                continue;
            };
            for (cname, (cpath, csource)) in &discovered {
                if cname != pname && *csource == RouterModelSource::Cache && *cpath == preset_path {
                    hidden_names.push(cname.clone());
                }
            }
        }

        let existing: BTreeMap<String, Arc<RouterModelEntry>> = self
            .entries
            .read()
            .map_err(|_| anyhow::anyhow!("router pool poisoned"))?
            .clone();

        #[cfg(test)]
        if let Some(hook) = self
            .rescan_after_snapshot_hook
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
        {
            hook();
        }

        let mut rebuilt: BTreeMap<String, Arc<RouterModelEntry>> = BTreeMap::new();
        for (name, (path, source)) in &discovered {
            if let Some(entry) = existing.get(name)
                && (entry.reserves_capacity() || entry.is_downloading())
            {
                // A running model keeps serving its current configuration;
                // source changes apply on its next load (upstream unloads on
                // preset change, which the in-process pool defers to the
                // operator's own unload/load cycle).
                rebuilt.insert(name.clone(), entry.clone());
                continue;
            }
            let section = self.sources.presets.for_model(name);
            let config = self.build_entry_config(name, path, &section);
            let (ui_model_id, source_key_hash) = self.ui_identity_for(name, *source);
            rebuilt.insert(
                name.clone(),
                Arc::new(RouterModelEntry {
                    name: name.clone(),
                    path: path.clone(),
                    source: *source,
                    aliases: section.aliases.clone(),
                    tags: section.tags.clone(),
                    ui_model_id,
                    source_key_hash,
                    hidden: hidden_names.contains(name),
                    preset: self.sources.presets.models.get(name).cloned(),
                    config,
                    state: Mutex::new(EntryState::default()),
                    lifecycle: self.fresh_lifecycle(DownloadState::Complete),
                    last_used: AtomicI64::new(0),
                }),
            );
        }
        // Keep running or downloading entries whose source vanished (or, for
        // downloads, never existed yet).
        for (name, entry) in &existing {
            if !rebuilt.contains_key(name) && (entry.reserves_capacity() || entry.is_downloading())
            {
                rebuilt.insert(name.clone(), entry.clone());
            }
        }

        let mut entries = self
            .entries
            .write()
            .map_err(|_| anyhow::anyhow!("router pool poisoned"))?;
        for (name, current) in entries.iter() {
            if current.reserves_capacity() || current.is_downloading() {
                rebuilt.insert(name.clone(), current.clone());
            }
        }
        *entries = rebuilt;
        drop(entries);
        self.catalog_epoch.fetch_add(1, Ordering::SeqCst);
        self.notify("models_reload", "*", serde_json::Value::Null);
        Ok(())
    }

    /// Subscribe to the model-event stream (`GET /models/sse`).
    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<serde_json::Value> {
        self.events.subscribe()
    }

    /// b10621 `notify_sse` event shape: `{"model", "event"[, "data"]}`.
    fn notify(&self, event: &str, model: &str, data: serde_json::Value) {
        let mut payload = serde_json::json!({ "model": model, "event": event });
        if !data.is_null() {
            payload["data"] = data;
        }
        let _ = self.events.send(payload);
    }

    fn notify_status(&self, entry: &RouterModelEntry) {
        let mut data = serde_json::json!({ "status": entry.status().as_str() });
        if entry.failed() {
            data["failed"] = true.into();
        }
        if let Some(progress) = entry.download_progress_json() {
            // b10621 carries the download progress as the entry's
            // `loaded_info`/`progress` blocks on `status_change`.
            data["info"] = progress;
        }
        self.notify("status_change", &entry.name, data);
    }

    pub fn lifecycle_coordinator(&self) -> Arc<LifecycleCoordinator> {
        self.lifecycle.clone()
    }

    fn notify_lifecycle(&self, entry: &RouterModelEntry) {
        self.lifecycle.publish_model_revision(
            &entry.ui_model_id,
            entry.lifecycle.revision(),
            entry.lifecycle_snapshot(),
        );
    }

    /// Resolve a request's model name (b10621 `router_validate_model`):
    /// resolves through the registry only (name or preset alias), so a path
    /// can never be smuggled in, and enforces the not-loaded refusal when
    /// autoload is off.
    pub fn resolve(
        &self,
        name: &str,
        autoload: bool,
    ) -> Result<Arc<RouterModelEntry>, RouterPoolError> {
        if name.is_empty() {
            return Err(RouterPoolError::MissingName);
        }
        let entry = self
            .lookup(name)
            .ok_or_else(|| RouterPoolError::NotFound(name.to_string()))?;
        if !autoload && !entry.is_running() {
            return Err(RouterPoolError::NotLoaded);
        }
        Ok(entry)
    }

    /// Exact-name lookup (load/unload/delete address models by name only).
    pub fn get(&self, name: &str) -> Option<Arc<RouterModelEntry>> {
        self.entries.read().ok()?.get(name).cloned()
    }

    /// The loaded entry whose Responses store knows `id`, for a retrieve,
    /// delete or cancel request that names no model (issue #2901).
    ///
    /// The probe is in-process and read-only, and it touches only entries
    /// with a loaded sub-app, so `--models-max` bounds it. Ids are random
    /// (`resp_` plus a UUID), so two entries holding the same id is not
    /// expected; if it happens the first entry in name order wins, which
    /// keeps the choice stable across requests.
    pub fn entry_holding_response(&self, id: &str) -> Option<Arc<RouterModelEntry>> {
        self.entries
            .read()
            .ok()?
            .values()
            .find(|entry| entry.holds_response(id))
            .cloned()
    }

    pub fn get_by_model_id(&self, model_id: &str) -> Option<Arc<RouterModelEntry>> {
        self.entries
            .read()
            .ok()?
            .values()
            .find(|entry| entry.ui_model_id == model_id)
            .cloned()
    }

    pub fn config_for_visible_model_id(
        &self,
        model_id: &str,
    ) -> Option<super::config::ServerConfig> {
        self.entries
            .read()
            .ok()?
            .values()
            .find(|entry| !entry.hidden && entry.ui_model_id == model_id)
            .map(|entry| {
                entry
                    .state
                    .lock()
                    .ok()
                    .and_then(|state| state.app.as_ref().map(|app| (*app.state.config).clone()))
                    .unwrap_or_else(|| entry.config.clone())
            })
    }

    fn has_case_alias_entry(&self, name: &str) -> bool {
        self.entries
            .read()
            .map(|entries| {
                entries
                    .keys()
                    .any(|existing| existing.eq_ignore_ascii_case(name))
            })
            .unwrap_or(true)
    }

    fn ensure_no_case_alias_in_registry(
        entries: &BTreeMap<String, Arc<RouterModelEntry>>,
        name: &str,
    ) -> bool {
        !entries
            .keys()
            .any(|existing| existing.eq_ignore_ascii_case(name))
    }

    fn ensure_entry_is_current(
        &self,
        entry: &Arc<RouterModelEntry>,
        expectation: Option<&LoadEntryExpectation>,
    ) -> Result<(), RouterPoolError> {
        let entries = self
            .entries
            .read()
            .map_err(|_| RouterPoolError::LoadFailed("router pool poisoned".into()))?;
        Self::ensure_entry_is_current_in_registry(&entries, entry, expectation)
    }

    fn ensure_entry_is_current_in_registry(
        entries: &BTreeMap<String, Arc<RouterModelEntry>>,
        entry: &Arc<RouterModelEntry>,
        expectation: Option<&LoadEntryExpectation>,
    ) -> Result<(), RouterPoolError> {
        let current = entries.get(&entry.name);
        if !current.is_some_and(|current| Arc::ptr_eq(current, entry)) {
            return Err(RouterPoolError::OperationRejected(stale_catalog_error(
                expectation.map(|e| e.revision),
                entry.lifecycle.revision(),
            )));
        }
        if let Some(expectation) = expectation {
            if entry.ui_model_id != expectation.model_id {
                return Err(RouterPoolError::OperationRejected(stale_catalog_error(
                    Some(expectation.revision),
                    entry.lifecycle.revision(),
                )));
            }
            reject_stale_revision(entry, Some(expectation.revision))?;
        }
        Ok(())
    }

    fn cache_removal_config_block_reason(
        &self,
        entries: &BTreeMap<String, Arc<RouterModelEntry>>,
        entry: &Arc<RouterModelEntry>,
    ) -> Option<String> {
        if entry.source != RouterModelSource::Cache {
            return Some("only managed cache entries can be removed".to_string());
        }
        if entry.hidden {
            return Some("managed cache snapshot is also exposed by a preset alias".to_string());
        }
        if let Some(models_dir) = &self.sources.models_dir
            && path_tree_overlap(&entry.path, models_dir)
        {
            return Some(
                "managed cache snapshot overlaps the configured --models-dir root".to_string(),
            );
        }
        entries.values().find_map(|other| {
            if Arc::ptr_eq(other, entry) || !path_tree_overlap(&entry.path, &other.path) {
                return None;
            }
            if other.source != RouterModelSource::Cache {
                return Some(format!(
                    "managed cache snapshot is also exposed by an overlapping {} entry",
                    other.source.as_str()
                ));
            }
            if other.path != entry.path {
                return Some("managed cache snapshot overlaps another cache entry".to_string());
            }
            (other.reserves_capacity() || other.is_downloading())
                .then(|| "managed cache snapshot is in use by another cache alias".to_string())
        })
    }

    fn entry_idle_for_webui_removal(entry: &RouterModelEntry) -> bool {
        let snapshot = entry.lifecycle_snapshot();
        snapshot.state == ModelLifecycleState::Unloaded
            && snapshot.download != DownloadState::Downloading
            && snapshot.active_requests == 0
            && snapshot.draining_requests == 0
            && !entry.is_downloading()
            && !entry.is_running()
    }

    fn removal_conflict(operation_id: &str, message: impl Into<String>) -> ErrorBody {
        ErrorBody {
            code: "conflict".to_string(),
            message: message.into(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id.to_string()),
        }
    }

    fn removal_unsupported(operation_id: &str, message: impl Into<String>) -> ErrorBody {
        ErrorBody {
            code: "unsupported".to_string(),
            message: message.into(),
            retryable: false,
            field_errors: None,
            operation_id: Some(operation_id.to_string()),
        }
    }

    fn ensure_cache_removal_physical_owner(
        &self,
        entry: &Arc<RouterModelEntry>,
        operation_id: &str,
    ) -> Result<(), ErrorBody> {
        if entry.hidden {
            return Err(Self::removal_unsupported(
                operation_id,
                "managed cache snapshot is also exposed by a preset alias",
            ));
        }
        let target_identity = snapshot_physical_identity(&entry.path).map_err(|_| {
            Self::removal_conflict(
                operation_id,
                "model removal could not verify the managed cache snapshot; refresh and retry",
            )
        })?;
        if let Some(models_dir) = &self.sources.models_dir {
            let models_dir_identity = models_dir.canonicalize().ok();
            match models_dir_identity {
                Some(root) if path_tree_overlap(&target_identity.canonical_path, &root) => {
                    return Err(Self::removal_unsupported(
                        operation_id,
                        "managed cache snapshot overlaps the configured --models-dir root",
                    ));
                }
                Some(_) => {}
                None => {
                    return Err(Self::removal_conflict(
                        operation_id,
                        "model removal could not verify --models-dir does not overlap the cache snapshot",
                    ));
                }
            }
        }
        let entries: Vec<Arc<RouterModelEntry>> = self
            .entries
            .read()
            .map_err(|_| {
                Self::removal_conflict(operation_id, "router pool is unavailable; retry removal")
            })?
            .values()
            .cloned()
            .collect();
        for other in entries {
            if Arc::ptr_eq(&other, entry) {
                continue;
            }
            let same_literal_path = other.path == entry.path;
            let overlap_identity = if same_literal_path {
                Some(target_identity.clone())
            } else {
                match snapshot_physical_identity(&other.path) {
                    Ok(identity) => (identity == target_identity
                        || path_tree_overlap(
                            &target_identity.canonical_path,
                            &identity.canonical_path,
                        ))
                    .then_some(identity),
                    Err(_) if other.source != RouterModelSource::Cache => {
                        return Err(Self::removal_conflict(
                            operation_id,
                            "model removal could not prove a configured model source is disjoint from the cache snapshot",
                        ));
                    }
                    Err(_) => None,
                }
            };
            let Some(overlap_identity) = overlap_identity else {
                continue;
            };
            if other.source != RouterModelSource::Cache {
                return Err(Self::removal_unsupported(
                    operation_id,
                    format!(
                        "managed cache snapshot is also exposed by an overlapping {} entry",
                        other.source.as_str()
                    ),
                ));
            }
            if overlap_identity != target_identity {
                return Err(Self::removal_conflict(
                    operation_id,
                    "managed cache snapshot overlaps another cache entry",
                ));
            }
            if other.reserves_capacity()
                || other.is_downloading()
                || !Self::entry_idle_for_webui_removal(&other)
            {
                return Err(Self::removal_conflict(
                    operation_id,
                    "managed cache snapshot is in use by another model entry",
                ));
            }
        }
        Ok(())
    }

    fn mark_loading_if_current(
        &self,
        entry: &Arc<RouterModelEntry>,
        expectation: Option<&LoadEntryExpectation>,
    ) -> Result<(), RouterPoolError> {
        let entries = self
            .entries
            .read()
            .map_err(|_| RouterPoolError::LoadFailed("router pool poisoned".into()))?;
        Self::ensure_entry_is_current_in_registry(&entries, entry, expectation)?;
        #[cfg(test)]
        if let Some(hook) = self
            .load_current_check_before_reservation_hook
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
        {
            hook();
        }
        entry.lifecycle.mark_loading();
        Ok(())
    }

    /// Name-or-alias lookup (request routing).
    pub fn lookup(&self, name: &str) -> Option<Arc<RouterModelEntry>> {
        let entries = self.entries.read().ok()?;
        if let Some(entry) = entries.get(name) {
            return Some(entry.clone());
        }
        entries
            .values()
            .find(|e| e.aliases.iter().any(|a| a == name))
            .cloned()
    }

    pub fn runtime_model_ids(&self) -> Vec<String> {
        self.entries
            .read()
            .map(|entries| {
                entries
                    .values()
                    .filter(|entry| entry.reserves_capacity() || entry.is_downloading())
                    .map(|entry| entry.ui_model_id.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn snapshot(&self) -> Vec<RouterModelSnapshot> {
        let entries = match self.entries.read() {
            Ok(entries) => entries,
            Err(_) => return Vec::new(),
        };
        entries
            .values()
            .map(|entry| {
                let (vision, audio) = entry
                    .state
                    .lock()
                    .ok()
                    .and_then(|guard| {
                        guard.app.as_ref().map(|app| {
                            (app.state.media_support.image, app.state.media_support.audio)
                        })
                    })
                    .unwrap_or_else(|| {
                        let support = super::startup::detect_model_media_support(&entry.path);
                        (support.image, support.audio)
                    });
                RouterModelSnapshot {
                    name: entry.name.clone(),
                    status: entry.status(),
                    failed: entry.failed(),
                    vision,
                    audio,
                    source: entry.source,
                    aliases: entry.aliases.clone(),
                    tags: entry.tags.clone(),
                    hidden: entry.hidden,
                    download_info: entry.download_progress_json(),
                    preset_ini: entry
                        .preset
                        .as_ref()
                        .map(|section| section.to_ini(&entry.name)),
                }
            })
            .collect()
    }

    pub fn catalog_snapshot(&self) -> Vec<RouterCatalogModel> {
        let entries = match self.entries.read() {
            Ok(entries) => entries,
            Err(_) => return Vec::new(),
        };
        let catalog_epoch = self.catalog_epoch.load(Ordering::SeqCst).max(1);
        entries
            .values()
            .map(|entry| {
                let provider_capabilities = entry.state.lock().ok().and_then(|guard| {
                    guard.app.as_ref().and_then(|app| {
                        app.state
                            .model_provider
                            .is_loaded()
                            .then(|| RouterCatalogProviderCapabilities::from(&app.state))
                    })
                });
                RouterCatalogModel {
                    name: entry.name.clone(),
                    path: entry.path.clone(),
                    source: entry.source,
                    aliases: entry.aliases.clone(),
                    tags: entry.tags.clone(),
                    ui_model_id: entry.ui_model_id.clone(),
                    source_key_hash: entry.source_key_hash.clone(),
                    hidden: entry.hidden,
                    removal_blocked_reason: self.cache_removal_config_block_reason(&entries, entry),
                    lifecycle: entry.lifecycle_snapshot(),
                    revision: entry.lifecycle_revision(),
                    generation: entry.lifecycle.generation(),
                    catalog_epoch,
                    provider_capabilities,
                }
            })
            .collect()
    }

    /// Entries whose preset asked for `load-on-startup`.
    pub fn load_on_startup_names(&self) -> Vec<String> {
        self.sources
            .presets
            .models
            .iter()
            .filter(|(_, section)| section.load_on_startup)
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn running_count(&self) -> usize {
        self.entries
            .read()
            .map(|entries| entries.values().filter(|e| e.reserves_capacity()).count())
            .unwrap_or(0)
    }

    /// Begin loading `name` (b10621 `server_models::load`), evicting the LRU
    /// loaded model first when `--models-max` is reached. Returns without
    /// waiting; [`Self::ensure_ready`] waits.
    pub async fn begin_load(&self, name: &str) -> Result<Arc<RouterModelEntry>, RouterPoolError> {
        self.begin_load_with_policy(name, None, true, None).await
    }

    async fn begin_load_with_policy(
        &self,
        name: &str,
        eviction_target: Option<&str>,
        allow_lru_eviction: bool,
        expected_revision: Option<u64>,
    ) -> Result<Arc<RouterModelEntry>, RouterPoolError> {
        let _permit = self.load_lock.lock().await;
        let entry = self
            .get(name)
            .ok_or_else(|| RouterPoolError::NotFound(name.to_string()))?;
        let expectation = expected_revision.map(|revision| LoadEntryExpectation {
            model_id: entry.ui_model_id.clone(),
            revision,
        });
        let eviction_target = match eviction_target {
            Some(name) => {
                let target = self
                    .get(name)
                    .ok_or_else(|| RouterPoolError::NotFound(name.to_string()))?;
                Some(EvictionTarget {
                    expectation: LoadEntryExpectation {
                        model_id: target.ui_model_id.clone(),
                        revision: target.lifecycle.revision(),
                    },
                    entry: target,
                })
            }
            None => None,
        };
        self.begin_load_entry_locked(
            entry,
            eviction_target.as_ref(),
            allow_lru_eviction,
            expectation.as_ref(),
            None,
        )
        .await
        .map(|outcome| outcome.entry)
    }

    async fn begin_load_entry_locked(
        &self,
        entry: Arc<RouterModelEntry>,
        eviction_target: Option<&EvictionTarget>,
        allow_lru_eviction: bool,
        expectation: Option<&LoadEntryExpectation>,
        load_config: Option<super::config::ServerConfig>,
    ) -> Result<LoadStartOutcome, RouterPoolError> {
        let name = entry.name.clone();
        let _entry_permit = entry.lifecycle.operation_guard().await;
        self.ensure_entry_is_current(&entry, expectation)?;
        if entry.is_downloading() {
            return Err(RouterPoolError::LoadFailed(format!(
                "model '{name}' is still downloading"
            )));
        }
        if entry.is_running() {
            return Ok(LoadStartOutcome {
                entry: entry.clone(),
                eviction: eviction_target.map(|target| ModelEvictionReport {
                    requested_target_id: Some(target.model_id().to_string()),
                    displaced_model_id: None,
                    outcome: ModelEvictionOutcome::NotNeeded,
                    rollbackable: true,
                }),
            });
        }
        if entry.reserves_capacity() {
            return Err(RouterPoolError::Capacity(format!(
                "model '{name}' still owns resources; worker exit has not been observed"
            )));
        }

        let mut eviction_report = eviction_target.map(|target| ModelEvictionReport {
            requested_target_id: Some(target.model_id().to_string()),
            displaced_model_id: None,
            outcome: ModelEvictionOutcome::NotNeeded,
            rollbackable: true,
        });

        // Capacity: evict least-recently-used loaded entries until a slot
        // frees. A pool whose running entries are all still loading cannot be
        // evicted from and refuses the new load instead of thrashing.
        if self.models_max > 0 {
            let mut explicit_victim = eviction_target.cloned();
            while self.running_count() >= self.models_max {
                let unloading_explicit_victim = explicit_victim.is_some();
                let (victim, victim_expectation) = if let Some(target) = explicit_victim.take() {
                    self.ensure_entry_is_current(&target.entry, Some(&target.expectation))
                        .map_err(|err| {
                            retarget_router_error_field(err, "eviction_target_expected_revision")
                        })?;
                    let victim = target.entry.clone();
                    if victim.name == entry.name {
                        return Err(RouterPoolError::Capacity(
                            "eviction target cannot be the model being loaded".to_string(),
                        ));
                    }
                    if victim.is_busy_for_eviction()
                        || victim.lifecycle.state() != ModelLifecycleState::Ready
                    {
                        return Err(RouterPoolError::Capacity(format!(
                            "eviction target '{}' is busy",
                            victim.name
                        )));
                    }
                    (victim, Some(target.expectation.clone()))
                } else if allow_lru_eviction {
                    (
                        self.entries
                            .read()
                            .ok()
                            .and_then(|entries| {
                                entries
                                    .values()
                                    .filter(|e| {
                                        e.status() == RouterModelStatus::Loaded
                                            && !e.is_busy_for_eviction()
                                            && e.lifecycle.state() == ModelLifecycleState::Ready
                                    })
                                    .min_by_key(|e| e.last_used.load(Ordering::Relaxed))
                                    .cloned()
                            })
                            .ok_or_else(|| {
                                RouterPoolError::Capacity(format!(
                                    "models_max ({}) reached and every loaded model is busy",
                                    self.models_max
                                ))
                            })?,
                        None,
                    )
                } else {
                    return Err(RouterPoolError::Capacity(format!(
                        "models_max ({}) reached; provide an explicit eviction target",
                        self.models_max
                    )));
                };
                tracing::info!(
                    "router: evicting model '{}' to load '{}' (models_max {})",
                    victim.name,
                    name,
                    self.models_max
                );
                // An eviction never ends a background job: one admitted after
                // the busy check above makes the unload back out.
                let unload_result = self
                    .unload_entry_with_policy(
                        victim.clone(),
                        victim_expectation.as_ref(),
                        BackgroundJobsOnUnload::Refuse,
                    )
                    .await;
                if unloading_explicit_victim {
                    unload_result.map_err(|err| {
                        retarget_router_error_field(err, "eviction_target_expected_revision")
                    })?;
                } else {
                    unload_result?;
                }
                if let Some(report) = eviction_report.as_mut() {
                    report.displaced_model_id = Some(victim.ui_model_id.clone());
                    report.outcome = ModelEvictionOutcome::Displaced;
                    report.rollbackable = false;
                }
            }
        }

        self.mark_loading_if_current(&entry, expectation)?;
        self.notify_lifecycle(&entry);
        #[cfg(test)]
        if let Some(hook) = self
            .load_after_reservation_hook
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
        {
            hook();
        }

        // Construct the sub-app. The provider constructor returns fast (the
        // weights load on the worker thread), which is what makes `loading`
        // an observable state; the tokenizer and chat-template reads are
        // still filesystem work, so they run on the blocking pool rather
        // than stalling the async runtime.
        let (path, config) = (
            entry.path.clone(),
            load_config.unwrap_or_else(|| entry.config.clone()),
        );
        // Each load gets its own store, built from the router's flags: stored
        // responses and background jobs belong to one loaded instance.
        let responses_store = super::startup::build_responses_store(&self.base_startup);
        #[cfg(test)]
        let factory = self
            .model_app_factory
            .lock()
            .ok()
            .and_then(|guard| guard.clone());
        let built = tokio::task::spawn_blocking(move || {
            #[cfg(test)]
            if let Some(factory) = factory {
                return factory(&path, config);
            }
            build_model_app(&path, config, responses_store)
        })
        .await
        .unwrap_or_else(|join_err| {
            Err(anyhow::anyhow!(report_join_error("model load", &join_err)))
        });
        match built {
            Ok((state, router)) => {
                if let Ok(mut guard) = entry.state.lock() {
                    guard.app = Some(LoadedApp { state, router });
                    guard.failed = false;
                }
                entry
                    .last_used
                    .store(crate::server::clock::unix_millis_now(), Ordering::Relaxed);
                // b10621 emits `model_status` when the instance is placed;
                // the loaded/failed transition later arrives as
                // `status_change` (see `notify_status`).
                self.notify(
                    "model_status",
                    &entry.name,
                    serde_json::json!({ "status": entry.status().as_str() }),
                );
                self.spawn_ready_monitor(entry.clone());
                Ok(LoadStartOutcome {
                    entry: entry.clone(),
                    eviction: eviction_report,
                })
            }
            Err(err) => {
                tracing::warn!(
                    model = %entry.name,
                    ui_model_id = %entry.ui_model_id,
                    error = %format_args!("{err:#}"),
                    "router: failed to construct model app"
                );
                if let Ok(mut guard) = entry.state.lock() {
                    guard.app = None;
                    guard.failed = true;
                }
                entry
                    .lifecycle
                    .mark_failed("model failed to initialize; see server logs", true);
                self.notify_lifecycle(&entry);
                self.notify_status(&entry);
                if let Some(mut eviction) = eviction_report
                    && eviction.displaced_model_id.is_some()
                {
                    eviction.outcome = ModelEvictionOutcome::FailedAfterDisplacement;
                    eviction.rollbackable = false;
                    return Err(RouterPoolError::LoadFailedWithEviction {
                        message: err.to_string(),
                        eviction,
                    });
                }
                Err(RouterPoolError::LoadFailed(err.to_string()))
            }
        }
    }

    fn spawn_ready_monitor(&self, entry: Arc<RouterModelEntry>) {
        let lifecycle = self.lifecycle.clone();
        tokio::spawn(async move {
            loop {
                match entry.status() {
                    RouterModelStatus::Loaded => {
                        if entry.lifecycle.state() == ModelLifecycleState::Loading {
                            entry.lifecycle.mark_ready();
                            lifecycle.publish_model_revision(
                                &entry.ui_model_id,
                                entry.lifecycle.revision(),
                                entry.lifecycle_snapshot(),
                            );
                        }
                        break;
                    }
                    RouterModelStatus::Unloaded => {
                        if entry.lifecycle.state() == ModelLifecycleState::Loading {
                            let observer = entry.worker_exit_observer();
                            let worker_observed = observer
                                .as_ref()
                                .map(|observer| observer.observed())
                                .unwrap_or(true);
                            entry
                                .lifecycle
                                .mark_failed("model worker failed during load", worker_observed);
                            lifecycle.publish_model_revision(
                                &entry.ui_model_id,
                                entry.lifecycle.revision(),
                                entry.lifecycle_snapshot(),
                            );
                            if let Some(observer) = observer
                                && !worker_observed
                            {
                                wait_for_failed_worker_exit(
                                    entry.clone(),
                                    lifecycle.clone(),
                                    observer,
                                )
                                .await;
                            }
                        }
                        break;
                    }
                    RouterModelStatus::Loading => {
                        if entry.lifecycle.state() != ModelLifecycleState::Loading {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    }
                    RouterModelStatus::Downloading => break,
                }
            }
        });
    }

    /// Wait until `name` is loaded (b10621 `ensure_model_ready`), beginning
    /// the load when needed. Bounded by `timeout`.
    pub async fn ensure_ready(
        &self,
        name: &str,
        timeout: std::time::Duration,
    ) -> Result<Arc<RouterModelEntry>, RouterPoolError> {
        let entry = self.begin_load(name).await?;
        self.wait_for_ready_entry(entry, name, timeout).await
    }

    async fn wait_for_ready_entry(
        &self,
        entry: Arc<RouterModelEntry>,
        name: &str,
        timeout: std::time::Duration,
    ) -> Result<Arc<RouterModelEntry>, RouterPoolError> {
        let started = std::time::Instant::now();
        loop {
            match entry.status() {
                RouterModelStatus::Loaded => {
                    entry.lifecycle.mark_ready();
                    self.notify_lifecycle(&entry);
                    self.notify_status(&entry);
                    return Ok(entry.clone());
                }
                RouterModelStatus::Unloaded | RouterModelStatus::Downloading => {
                    let worker_observed = entry.worker_exit_observed();
                    entry
                        .lifecycle
                        .mark_failed(format!("model '{name}' failed to load"), worker_observed);
                    self.notify_lifecycle(&entry);
                    self.notify_status(&entry);
                    return Err(RouterPoolError::LoadFailed(format!(
                        "model '{name}' failed to load"
                    )));
                }
                RouterModelStatus::Loading => {
                    if started.elapsed() > timeout {
                        let message = format!(
                            "model '{name}' did not become ready within {}s",
                            timeout.as_secs()
                        );
                        entry.lifecycle.mark_loading_blocked(message.clone());
                        self.notify_lifecycle(&entry);
                        self.notify_status(&entry);
                        return Err(RouterPoolError::LoadFailed(message));
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                }
            }
        }
    }

    pub async fn shutdown_all(
        self: &Arc<Self>,
        timeout: std::time::Duration,
    ) -> RouterShutdownReport {
        let entries: Vec<_> = self
            .entries
            .read()
            .map(|entries| {
                entries
                    .values()
                    .filter(|entry| entry.reserves_capacity() || entry.is_downloading())
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        for entry in &entries {
            if entry.lifecycle.begin_drain() {
                self.notify_lifecycle(entry);
                self.notify_status(entry);
            }
        }
        let attempted = entries.len();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        for entry in entries {
            let pool = self.clone();
            let name = entry.name.clone();
            let tx = tx.clone();
            tokio::spawn(async move {
                let result = pool.unload(&name).await;
                let _ = tx.send((name, result));
            });
        }
        drop(tx);

        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);
        let mut completed = Vec::new();
        let mut observed = 0usize;
        let mut timed_out = false;
        while observed < attempted {
            tokio::select! {
                message = rx.recv() => {
                    match message {
                        Some((name, Ok(()))) => {
                            observed += 1;
                            completed.push(name);
                        }
                        Some((_name, Err(_))) => {
                            observed += 1;
                        }
                        None => break,
                    }
                }
                _ = &mut deadline => {
                    timed_out = true;
                    break;
                }
            }
        }
        let remaining = self
            .entries
            .read()
            .map(|entries| {
                entries
                    .values()
                    .filter(|entry| entry.reserves_capacity() || entry.is_downloading())
                    .map(|entry| entry.name.clone())
                    .collect()
            })
            .unwrap_or_default();
        RouterShutdownReport {
            attempted,
            completed,
            remaining,
            timed_out,
        }
    }

    /// Startup-pinned profile fields for the canonical runtime report. These
    /// are captured once, not inferred from a running worker's changed values.
    #[cfg(feature = "webui")]
    pub(crate) fn next_load_cli_overrides(&self) -> Vec<String> {
        [
            ("ctx_size", self.cli_overrides.ctx_size),
            ("n_parallel", self.cli_overrides.n_parallel),
            ("kv_cache_mode", self.cli_overrides.kv_cache_mode),
        ]
        .into_iter()
        .filter(|(_, pinned)| *pinned)
        .map(|(name, _)| name.to_string())
        .collect()
    }

    #[cfg(feature = "webui")]
    fn resolve_entry_load_profile(
        &self,
        entry: &RouterModelEntry,
        profile: &super::webui::load_profile::UiLoadProfile,
    ) -> Result<super::config::ServerConfig, super::webui::load_profile::ProfileError> {
        let mut startup = self.base_startup.clone();
        startup.model_path = entry.path.clone();
        let section = self.sources.presets.for_model(&entry.name);
        super::router_presets::apply_section_to_startup(
            &mut startup,
            &section,
            &self.cli_overrides,
        );
        profile.apply(&mut startup, &self.cli_overrides)?;
        let mut config = super::startup::build_server_config(&startup, self.api_keys.clone());
        config.model_alias = entry.config.model_alias.clone();
        config.model_aliases = entry.config.model_aliases.clone();
        Ok(config)
    }

    pub fn submit_model_action(
        self: &Arc<Self>,
        model_id: &str,
        action: RouterModelAction,
        expected_revision: u64,
        idempotency_key: &str,
        eviction_target: Option<ModelActionEvictionTarget<'_>>,
    ) -> Result<super::router_lifecycle::OperationAccepted, RouterPoolError> {
        self.submit_model_action_options(
            model_id,
            action,
            expected_revision,
            idempotency_key,
            ModelActionLoadOptions {
                eviction_target: eviction_target.map(|target| OwnedModelActionEvictionTarget {
                    model_id: target.model_id.to_string(),
                    expected_revision: target.expected_revision,
                }),
                #[cfg(feature = "webui")]
                profile: None,
            },
        )
    }

    #[cfg(feature = "webui")]
    pub(crate) fn submit_model_action_with_profile(
        self: &Arc<Self>,
        model_id: &str,
        action: RouterModelAction,
        expected_revision: u64,
        idempotency_key: &str,
        eviction_target: Option<ModelActionEvictionTarget<'_>>,
        profile: Option<super::webui::load_profile::UiLoadProfile>,
    ) -> Result<super::router_lifecycle::OperationAccepted, RouterPoolError> {
        self.submit_model_action_options(
            model_id,
            action,
            expected_revision,
            idempotency_key,
            ModelActionLoadOptions {
                eviction_target: eviction_target.map(|target| OwnedModelActionEvictionTarget {
                    model_id: target.model_id.to_string(),
                    expected_revision: target.expected_revision,
                }),
                profile: profile.filter(|profile| profile.has_overrides()),
            },
        )
    }

    fn submit_model_action_options(
        self: &Arc<Self>,
        model_id: &str,
        action: RouterModelAction,
        expected_revision: u64,
        idempotency_key: &str,
        options: ModelActionLoadOptions,
    ) -> Result<super::router_lifecycle::OperationAccepted, RouterPoolError> {
        let eviction_target_id = options
            .eviction_target
            .as_ref()
            .map(|target| target.model_id.as_str());
        let eviction_target_expected_revision = options
            .eviction_target
            .as_ref()
            .map(|target| target.expected_revision);
        if eviction_target_expected_revision == Some(0) {
            return Err(RouterPoolError::OperationRejected(ErrorBody {
                code: "invalid_request".to_string(),
                message: "eviction target expected revision must be at least 1".to_string(),
                retryable: false,
                field_errors: Some(vec![super::router_lifecycle::FieldError {
                    field: "eviction_target_expected_revision".to_string(),
                    code: "out_of_range".to_string(),
                    message: "eviction_target_expected_revision must be at least 1".to_string(),
                }]),
                operation_id: None,
            }));
        }
        let kind = match action {
            RouterModelAction::Load => OperationKind::ModelLoad,
            RouterModelAction::Unload => OperationKind::ModelUnload,
        };
        let fingerprint = format!(
            "{kind:?}:{model_id}:{expected_revision}:{}:{}",
            eviction_target_id.unwrap_or(""),
            eviction_target_expected_revision
                .map(|revision| revision.to_string())
                .unwrap_or_default()
        );
        // Request identity includes the profile even when CLI precedence masks a value.
        #[cfg(feature = "webui")]
        let fingerprint = format!("{fingerprint}:{:?}", options.profile);
        let accepted = self
            .lifecycle
            .begin_operation(
                kind,
                OperationTarget::Model {
                    model_id: model_id.to_string(),
                    requested_revision: Some(expected_revision),
                    eviction_target_id: eviction_target_id.map(ToString::to_string),
                    eviction_target_expected_revision,
                },
                Some(idempotency_key),
                fingerprint,
            )
            .map_err(|err| match err {
                OperationError::Conflict { .. } => {
                    RouterPoolError::LoadFailed("conflicting idempotency key".to_string())
                }
                OperationError::TooManyActive => {
                    RouterPoolError::Capacity("too many active lifecycle operations".to_string())
                }
            })?;
        if accepted.idempotent_replay {
            return Ok(accepted);
        }

        let Some(entry) = self.get_by_model_id(model_id) else {
            let error = ErrorBody {
                code: "not_found".to_string(),
                message: "model was not found; refresh the catalog before retrying".to_string(),
                retryable: true,
                field_errors: None,
                operation_id: Some(accepted.operation_id.clone()),
            };
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error),
            );
            return Err(RouterPoolError::NotFound(model_id.to_string()));
        };
        let expectation = LoadEntryExpectation {
            model_id: model_id.to_string(),
            revision: expected_revision,
        };
        if let Err(err) = self.ensure_entry_is_current(&entry, Some(&expectation)) {
            let error = operation_error_for_router_error(&err, accepted.operation_id.clone());
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(match err {
                RouterPoolError::OperationRejected(_) => RouterPoolError::OperationRejected(error),
                other => other,
            });
        }

        #[cfg(feature = "webui")]
        let load_config =
            if let Some(profile) = options.profile.as_ref().filter(|p| p.has_overrides()) {
                let resolved = (|| {
                    if action != RouterModelAction::Load {
                        return Err(super::webui::load_profile::ProfileError::unsupported(
                            "load_profile",
                            "profiles only apply to load actions",
                        ));
                    }
                    self.resolve_entry_load_profile(&entry, profile)
                })();
                match resolved {
                    Ok(config) => Some(config),
                    Err(error) => {
                        let error = ErrorBody {
                        code: "unsupported".to_string(),
                        message:
                            "next-load profile is invalid for this model or startup configuration"
                                .to_string(),
                        retryable: true,
                        operation_id: Some(accepted.operation_id.clone()),
                        field_errors: Some(vec![super::router_lifecycle::FieldError {
                            field: error.field.to_string(),
                            code: error.code.to_string(),
                            message: error.message,
                        }]),
                    };
                        self.lifecycle.update_operation(
                            &accepted.operation_id,
                            OperationState::Failed,
                            None,
                            Some(error.clone()),
                        );
                        return Err(RouterPoolError::OperationRejected(error));
                    }
                }
            } else {
                None
            };
        #[cfg(not(feature = "webui"))]
        let load_config = None;

        let eviction_target = match options.eviction_target.as_ref() {
            Some(requested_target) => match self.get_by_model_id(&requested_target.model_id) {
                Some(target) => {
                    let expectation = LoadEntryExpectation {
                        model_id: target.ui_model_id.clone(),
                        revision: requested_target.expected_revision,
                    };
                    if let Err(err) = self.ensure_entry_is_current(&target, Some(&expectation)) {
                        let error = retarget_field_error(
                            operation_error_for_router_error(&err, accepted.operation_id.clone()),
                            "eviction_target_expected_revision",
                        );
                        self.lifecycle.update_operation(
                            &accepted.operation_id,
                            OperationState::Failed,
                            None,
                            Some(error.clone()),
                        );
                        return Err(match err {
                            RouterPoolError::OperationRejected(_) => {
                                RouterPoolError::OperationRejected(error)
                            }
                            other => other,
                        });
                    }
                    Some(EvictionTarget {
                        expectation,
                        entry: target,
                    })
                }
                None => {
                    let error = ErrorBody {
                        code: "not_found".to_string(),
                        message:
                            "eviction target was not found; refresh the catalog before retrying"
                                .to_string(),
                        retryable: true,
                        field_errors: None,
                        operation_id: Some(accepted.operation_id.clone()),
                    };
                    self.lifecycle.update_operation(
                        &accepted.operation_id,
                        OperationState::Failed,
                        None,
                        Some(error),
                    );
                    return Err(RouterPoolError::NotFound(requested_target.model_id.clone()));
                }
            },
            None => None,
        };

        if let Some(err) = match action {
            RouterModelAction::Load if entry.is_running() => Some(RouterPoolError::LoadFailed(
                format!("model '{}' is already running", entry.name),
            )),
            RouterModelAction::Load if entry.reserves_capacity() => {
                Some(RouterPoolError::Capacity(format!(
                    "model '{}' still owns resources; worker exit has not been observed",
                    entry.name
                )))
            }
            RouterModelAction::Unload if !entry.reserves_capacity() && !entry.is_downloading() => {
                Some(RouterPoolError::NotLoaded)
            }
            _ => None,
        } {
            let error = operation_error_for_router_error(&err, accepted.operation_id.clone());
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error),
            );
            return Err(err);
        }

        let pool = self.clone();
        let operation_id = accepted.operation_id.clone();
        let requested_model_id = model_id.to_string();
        tokio::spawn(async move {
            #[cfg(test)]
            if let Some(hook) = pool
                .model_action_before_execute_hook
                .lock()
                .ok()
                .and_then(|guard| guard.clone())
            {
                hook();
            }

            pool.lifecycle
                .update_operation(&operation_id, OperationState::Running, None, None);
            let expectation = LoadEntryExpectation {
                model_id: requested_model_id.clone(),
                revision: expected_revision,
            };
            let mut eviction: Option<ModelEvictionReport> = None;
            let result = match action {
                RouterModelAction::Load => {
                    let start = {
                        let _permit = pool.load_lock.lock().await;
                        pool.begin_load_entry_locked(
                            entry.clone(),
                            eviction_target.as_ref(),
                            false,
                            Some(&expectation),
                            load_config,
                        )
                        .await
                    };
                    match start {
                        Ok(outcome) => {
                            eviction = outcome.eviction.clone();
                            pool.wait_for_ready_entry(
                                outcome.entry.clone(),
                                &outcome.entry.name,
                                ROUTER_LOAD_READY_TIMEOUT,
                            )
                            .await
                            .map(|_| ())
                        }
                        Err(RouterPoolError::LoadFailedWithEviction {
                            message,
                            eviction: report,
                        }) => {
                            eviction = Some(report);
                            Err(RouterPoolError::LoadFailed(message))
                        }
                        Err(err) => Err(err),
                    }
                }
                RouterModelAction::Unload => {
                    if entry.is_downloading() {
                        pool.unload_with_expected(&entry.name, Some(expected_revision))
                            .await
                    } else {
                        pool.unload_entry_arc_with_expected(entry.clone(), Some(&expectation))
                            .await
                    }
                }
            };
            let lifecycle = entry.lifecycle_snapshot();
            match result {
                Ok(()) => {
                    let revision = entry.lifecycle.revision();
                    let result = match action {
                        RouterModelAction::Load => OperationResult::ModelLoad {
                            model_id: requested_model_id.clone(),
                            revision,
                            lifecycle,
                            eviction,
                        },
                        RouterModelAction::Unload => OperationResult::ModelUnload {
                            model_id: requested_model_id.clone(),
                            revision,
                            lifecycle,
                            eviction: None,
                        },
                    };
                    pool.lifecycle.update_operation(
                        &operation_id,
                        OperationState::Succeeded,
                        Some(result),
                        None,
                    );
                }
                Err(err) => {
                    tracing::warn!(
                        operation_id = %operation_id,
                        model_id = %requested_model_id,
                        error = ?err,
                        "router: WebUI model action failed"
                    );
                    let result = eviction.map(|eviction| OperationResult::ModelLoad {
                        model_id: requested_model_id.clone(),
                        revision: entry.lifecycle.revision(),
                        lifecycle,
                        eviction: Some(eviction),
                    });
                    let error = operation_error_for_router_error(&err, operation_id.clone());
                    pool.lifecycle.update_operation(
                        &operation_id,
                        OperationState::Failed,
                        result,
                        Some(error),
                    );
                }
            }
        });
        Ok(accepted)
    }

    async fn unload_entry(&self, entry: &Arc<RouterModelEntry>) -> Result<(), RouterPoolError> {
        self.unload_entry_arc_with_expected(entry.clone(), None)
            .await
    }

    /// Unload on an explicit request (`POST /models/unload`, the WebUI
    /// unload action, model removal, shutdown): background Responses jobs
    /// still running end `failed`.
    async fn unload_entry_arc_with_expected(
        &self,
        entry: Arc<RouterModelEntry>,
        expectation: Option<&LoadEntryExpectation>,
    ) -> Result<(), RouterPoolError> {
        self.unload_entry_with_policy(entry, expectation, BackgroundJobsOnUnload::Fail)
            .await
    }

    async fn unload_entry_with_policy(
        &self,
        entry: Arc<RouterModelEntry>,
        expectation: Option<&LoadEntryExpectation>,
        background_jobs: BackgroundJobsOnUnload,
    ) -> Result<(), RouterPoolError> {
        let _entry_permit = entry.lifecycle.operation_guard().await;
        self.ensure_entry_is_current(&entry, expectation)?;
        let app = entry.state.lock().ok().and_then(|guard| guard.app.clone());
        let Some(app) = app else {
            return Err(RouterPoolError::NotLoaded);
        };
        let (_, drain_revision) = entry.lifecycle.begin_drain_with_revision().ok_or_else(|| {
            RouterPoolError::LoadFailed("model lifecycle lock poisoned during drain".into())
        })?;
        let drain_expectation = expectation.map(|expected| LoadEntryExpectation {
            model_id: expected.model_id.clone(),
            revision: drain_revision,
        });
        self.notify_lifecycle(&entry);
        self.notify_status(&entry);
        // An explicit unload ends the background Responses jobs now, not
        // after the drain: a client streaming a job's events holds a request
        // lease for as long as the job runs, so the drain would otherwise
        // wait for the job (and time out on a long one). The terminal event
        // closes those streams and releases their leases.
        if background_jobs == BackgroundJobsOnUnload::Fail {
            Self::fail_background_jobs_for_unload(&entry, &app);
        }
        if !entry
            .lifecycle
            .wait_for_zero_active(ROUTER_DRAIN_TIMEOUT)
            .await
        {
            entry.lifecycle.mark_drain_blocked(format!(
                "model '{}' still has active requests after {}s drain timeout",
                entry.name,
                ROUTER_DRAIN_TIMEOUT.as_secs()
            ));
            self.notify_lifecycle(&entry);
            return Err(RouterPoolError::Capacity(format!(
                "model '{}' is still draining active requests",
                entry.name
            )));
        }

        // The caller's revision was checked before our own drain transition.
        // Recheck the owned token and registry identity after the wait: request
        // lease completion preserves it, external lifecycle changes do not.
        // Legacy/shutdown callers supplied no revision precondition: preserve
        // their identity-only cleanup semantics for failed workers.
        self.ensure_entry_is_current(&entry, drain_expectation.as_ref())?;
        // The drain stopped admission and every create call has returned, so
        // the set of background Responses jobs can no longer grow.
        if background_jobs == BackgroundJobsOnUnload::Refuse && entry.active_background_jobs() > 0 {
            // A job was admitted between the eviction's busy check and the
            // drain. Put the entry back in service instead of ending it.
            entry.lifecycle.mark_ready();
            self.notify_lifecycle(&entry);
            self.notify_status(&entry);
            return Err(RouterPoolError::Capacity(format!(
                "model '{}' is busy with background responses",
                entry.name
            )));
        }
        entry.lifecycle.mark_unloading();
        self.notify_lifecycle(&entry);
        // Again before the worker stops, for a job whose create call was
        // still in flight when the drain began. Past this point no job is
        // active, whatever it was doing (queued behind the worker,
        // compacting, generating); the worker exit alone only fails a job
        // that is already generating.
        Self::fail_background_jobs_for_unload(&entry, &app);
        let observer = app.state.model_provider.worker_exit_observer();
        let _ = app.state.model_provider.shutdown_worker();
        let observed =
            tokio::task::spawn_blocking(move || observer.wait_timeout(ROUTER_WORKER_EXIT_TIMEOUT))
                .await
                .unwrap_or(false);
        if !observed {
            tracing::warn!(
                model = %entry.name,
                ui_model_id = %entry.ui_model_id,
                timeout_secs = ROUTER_WORKER_EXIT_TIMEOUT.as_secs(),
                "router: worker exit observation timed out during unload"
            );
            entry.lifecycle.mark_drain_blocked(format!(
                "model '{}' worker exit was not observed within {}s",
                entry.name,
                ROUTER_WORKER_EXIT_TIMEOUT.as_secs()
            ));
            self.notify_lifecycle(&entry);
            return Err(RouterPoolError::Capacity(format!(
                "model '{}' worker exit is still pending",
                entry.name
            )));
        }
        tracing::info!(
            model = %entry.name,
            ui_model_id = %entry.ui_model_id,
            "router: worker exit observed during unload"
        );
        if let Ok(mut guard) = entry.state.lock() {
            guard.app = None;
            guard.failed = false;
        }
        drop(app);
        entry.lifecycle.mark_unloaded();
        self.notify_lifecycle(&entry);
        self.notify_status(&entry);
        Ok(())
    }

    /// End the entry's active background Responses jobs as `failed` and set
    /// their cancellation tokens, so a running generation stops.
    fn fail_background_jobs_for_unload(entry: &RouterModelEntry, app: &LoadedApp) {
        let Some(store) = app.state.responses_store.as_ref() else {
            return;
        };
        let failed = store.fail_active_background(
            "server_error",
            "The model was unloaded before the response finished.",
        );
        if failed > 0 {
            tracing::warn!(
                model = %entry.name,
                jobs = failed,
                "router: unload ended background responses as failed"
            );
        }
    }

    /// Unload `name` (b10621 `server_models::unload` through
    /// `POST /models/unload`). Unloading a downloading model cancels the
    /// download, upstream's own unload-during-download behavior.
    pub async fn unload(&self, name: &str) -> Result<(), RouterPoolError> {
        self.unload_with_expected(name, None).await
    }

    async fn unload_with_expected(
        &self,
        name: &str,
        expected_revision: Option<u64>,
    ) -> Result<(), RouterPoolError> {
        let entry = self
            .get(name)
            .ok_or_else(|| RouterPoolError::NotFound(name.to_string()))?;
        let expectation = expected_revision.map(|revision| LoadEntryExpectation {
            model_id: entry.ui_model_id.clone(),
            revision,
        });
        self.ensure_entry_is_current(&entry, expectation.as_ref())?;
        let cancel_download = entry
            .state
            .lock()
            .ok()
            .and_then(|guard| {
                guard.download.as_ref().map(|download| {
                    download.cancel.store(true, Ordering::Relaxed);
                })
            })
            .is_some();
        if cancel_download {
            let result = self.wait_for_download_stop(&entry).await;
            self.ensure_entry_is_current(&entry, expectation.as_ref())?;
            return result;
        }
        if !entry.reserves_capacity() {
            return Err(RouterPoolError::NotLoaded);
        }
        self.unload_entry_arc_with_expected(entry, expectation.as_ref())
            .await
    }

    async fn wait_for_download_stop(
        &self,
        entry: &RouterModelEntry,
    ) -> Result<(), RouterPoolError> {
        let started = std::time::Instant::now();
        while entry.is_downloading() {
            if started.elapsed() > ROUTER_WORKER_EXIT_TIMEOUT {
                return Err(RouterPoolError::LoadFailed(format!(
                    "model '{}' download did not stop within {}s",
                    entry.name,
                    ROUTER_WORKER_EXIT_TIMEOUT.as_secs()
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        Ok(())
    }

    /// Route a request into `entry`'s sub-app.
    pub async fn dispatch(
        &self,
        entry: &RouterModelEntry,
        request: axum::http::Request<axum::body::Body>,
        stamp_last_used: bool,
    ) -> axum::response::Response {
        use tower::ServiceExt;
        if stamp_last_used {
            entry
                .last_used
                .store(crate::server::clock::unix_millis_now(), Ordering::Relaxed);
        }
        let Some(router) = entry.router() else {
            return super::routes::slots::llama_invalid_request("model is not loaded");
        };
        let lease = match entry.lifecycle.clone().try_request_lease() {
            Ok(lease) => lease,
            Err(message) => return super::routes::slots::llama_invalid_request(message),
        };
        match router.oneshot(request).await {
            Ok(response) => response_with_lease(response, lease),
            Err(err) => match err {},
        }
    }
}

fn retarget_router_error_field(err: RouterPoolError, field: &str) -> RouterPoolError {
    match err {
        RouterPoolError::OperationRejected(error) => {
            RouterPoolError::OperationRejected(retarget_field_error(error, field))
        }
        other => other,
    }
}

fn retarget_field_error(mut error: ErrorBody, field: &str) -> ErrorBody {
    if let Some(field_errors) = error.field_errors.as_mut() {
        for field_error in field_errors {
            field_error.field = field.to_string();
        }
    }
    error
}

fn stale_catalog_error(expected_revision: Option<u64>, current_revision: u64) -> ErrorBody {
    ErrorBody {
        code: "stale_revision".to_string(),
        message: "catalog entry changed; refresh before retrying".to_string(),
        retryable: true,
        field_errors: expected_revision.map(|expected_revision| {
            vec![super::router_lifecycle::FieldError {
                field: "expected_revision".to_string(),
                code: "stale".to_string(),
                message: format!(
                    "expected {expected_revision} but current revision is {current_revision}"
                ),
            }]
        }),
        operation_id: None,
    }
}

fn stale_revision_error(entry: &RouterModelEntry, expected_revision: u64) -> ErrorBody {
    ErrorBody {
        code: "stale_revision".to_string(),
        message: "catalog entry revision changed; refresh before retrying".to_string(),
        retryable: true,
        field_errors: Some(vec![super::router_lifecycle::FieldError {
            field: "expected_revision".to_string(),
            code: "stale".to_string(),
            message: format!(
                "expected {expected_revision} but current revision is {}",
                entry.lifecycle.revision()
            ),
        }]),
        operation_id: None,
    }
}

fn reject_stale_revision(
    entry: &RouterModelEntry,
    expected_revision: Option<u64>,
) -> Result<(), RouterPoolError> {
    if let Some(expected_revision) = expected_revision
        && entry.lifecycle.revision() != expected_revision
    {
        return Err(RouterPoolError::OperationRejected(stale_revision_error(
            entry,
            expected_revision,
        )));
    }
    Ok(())
}

fn operation_begin_error(err: OperationError, operation_id: Option<String>) -> ErrorBody {
    match err {
        OperationError::Conflict {
            operation_id: conflicting,
        } => ErrorBody {
            code: "conflict".to_string(),
            message: "operation idempotency key conflicts with another active operation"
                .to_string(),
            retryable: true,
            field_errors: None,
            operation_id: operation_id.or(conflicting),
        },
        OperationError::TooManyActive => ErrorBody {
            code: "rate_limited".to_string(),
            message: "too many active operations".to_string(),
            retryable: true,
            field_errors: None,
            operation_id,
        },
    }
}

fn operation_error_for_router_error(err: &RouterPoolError, operation_id: String) -> ErrorBody {
    match err {
        RouterPoolError::OperationRejected(error) => {
            let mut error = error.clone();
            if error.operation_id.is_none() {
                error.operation_id = Some(operation_id);
            }
            error
        }
        RouterPoolError::NotFound(_) => ErrorBody {
            code: "not_found".to_string(),
            message: "model was not found; refresh the catalog before retrying".to_string(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id),
        },
        RouterPoolError::NotLoaded => ErrorBody {
            code: "invalid_request".to_string(),
            message: "model is not loaded".to_string(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id),
        },
        RouterPoolError::Capacity(_) => ErrorBody {
            code: "conflict".to_string(),
            message: "model lifecycle capacity is unavailable; refresh and retry".to_string(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id),
        },
        RouterPoolError::LoadFailed(_) | RouterPoolError::LoadFailedWithEviction { .. } => {
            ErrorBody {
                code: "conflict".to_string(),
                message: "model load failed; see server logs".to_string(),
                retryable: true,
                field_errors: None,
                operation_id: Some(operation_id),
            }
        }
        RouterPoolError::MissingName => ErrorBody {
            code: "invalid_request".to_string(),
            message: "model name is required".to_string(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id),
        },
        RouterPoolError::NotRemovable(_) => ErrorBody {
            code: "unsupported".to_string(),
            message: "model is not removable".to_string(),
            retryable: false,
            field_errors: None,
            operation_id: Some(operation_id),
        },
        RouterPoolError::AlreadyExists(_) => ErrorBody {
            code: "conflict".to_string(),
            message: "model already exists".to_string(),
            retryable: true,
            field_errors: None,
            operation_id: Some(operation_id),
        },
    }
}

fn response_with_lease(
    response: axum::response::Response,
    lease: super::router_lifecycle::RequestLease,
) -> axum::response::Response {
    let (parts, body) = response.into_parts();
    let stream = body.into_data_stream();
    let leased = futures::stream::unfold((stream, Some(lease)), |(mut stream, lease)| async move {
        stream.next().await.map(|item| (item, (stream, lease)))
    });
    axum::response::Response::from_parts(parts, Body::from_stream(leased))
}

async fn wait_for_failed_worker_exit(
    entry: Arc<RouterModelEntry>,
    lifecycle: Arc<LifecycleCoordinator>,
    observer: Arc<WorkerExitObserver>,
) {
    while entry.lifecycle.state() == ModelLifecycleState::Failed && !observer.observed() {
        let observer_for_wait = observer.clone();
        let observed = tokio::task::spawn_blocking(move || {
            observer_for_wait.wait_timeout(std::time::Duration::from_secs(1))
        })
        .await
        .unwrap_or(false);
        if observed {
            break;
        }
    }
    if entry.lifecycle.state() == ModelLifecycleState::Failed && observer.observed() {
        if let Ok(mut guard) = entry.state.lock() {
            guard.app = None;
            guard.failed = true;
        }
        entry.lifecycle.mark_worker_exit_observed();
        tracing::info!(
            model = %entry.name,
            ui_model_id = %entry.ui_model_id,
            "router: worker exit observed after failed load"
        );
        lifecycle.publish_model_revision(
            &entry.ui_model_id,
            entry.lifecycle.revision(),
            entry.lifecycle_snapshot(),
        );
    }
}

/// Cache download and removal (issue #1438). Split from the core pool impl
/// so the state machine above stays readable.
impl RouterPool {
    /// Whether a model cache (the mlxcel store) is configured for this pool.
    pub fn has_cache(&self) -> bool {
        self.sources.cache.is_some()
    }

    /// Normalize a requested `POST /models` name into the cache's repo-id
    /// spelling. Errors when no cache is configured or the name cannot form a
    /// valid repository id.
    pub fn normalize_cache_name(&self, name: &str) -> anyhow::Result<String> {
        let cache = self
            .sources
            .cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no model cache is configured"))?;
        cache.normalize_name(name)
    }

    /// Synchronously validate that `repo_id` is fetchable (b10621's metadata
    /// probe before it starts a download). Blocking.
    pub fn validate_cache_repo(&self, repo_id: &str, revision: Option<&str>) -> anyhow::Result<()> {
        let cache = self
            .sources
            .cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no model cache is configured"))?;
        cache.validate(repo_id, revision)
    }

    /// Start downloading `name` into the cache (`POST /models`). The legacy
    /// compatibility facade keeps its wire schema but now uses the same
    /// bounded operation primitive as the WebUI adapter.
    pub fn start_download(self: &Arc<Self>, name: &str) -> Result<(), RouterPoolError> {
        self.submit_download(name, None, None).map(|_| ())
    }

    pub fn submit_download(
        self: &Arc<Self>,
        repo_id: &str,
        revision: Option<&str>,
        idempotency_key: Option<&str>,
    ) -> Result<super::router_lifecycle::OperationAccepted, RouterPoolError> {
        let Some(cache) = &self.sources.cache else {
            return Err(RouterPoolError::LoadFailed(
                "no model cache is configured (set --model-store-root, MLXCEL_MODELS_DIR, or MLXCEL_CACHE_DIR)"
                    .to_string(),
            ));
        };
        let requested_revision = revision.unwrap_or("main").to_string();
        let fingerprint = format!("download:{repo_id}:{requested_revision}");
        if let Some(idempotency_key) = idempotency_key
            && let Some(operation_id) = self
                .lifecycle
                .idempotency_conflict(idempotency_key, &fingerprint)
        {
            return Err(RouterPoolError::OperationRejected(operation_begin_error(
                OperationError::Conflict {
                    operation_id: Some(operation_id),
                },
                None,
            )));
        }
        if let Some(operation) = self
            .lifecycle
            .find_active_download(repo_id, &requested_revision)
        {
            return Ok(super::router_lifecycle::OperationAccepted {
                operation_id: operation.operation_id,
                state: operation.state,
                idempotent_replay: true,
            });
        }
        if self.has_case_alias_entry(repo_id) {
            return Err(RouterPoolError::AlreadyExists(repo_id.to_string()));
        }
        let target = OperationTarget::Download {
            repo_id: repo_id.to_string(),
            revision: Some(requested_revision.clone()),
        };
        let accepted = self
            .lifecycle
            .begin_download_operation(target, idempotency_key, fingerprint)
            .map_err(|err| RouterPoolError::OperationRejected(operation_begin_error(err, None)))?;
        if accepted.idempotent_replay {
            return Ok(accepted);
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let path = cache.snapshot_dir(repo_id);
        let section = PresetSection::default();
        let config = self.build_entry_config(repo_id, &path, &section);
        let (ui_model_id, source_key_hash) =
            self.ui_identity_for(repo_id, RouterModelSource::Cache);
        let entry = Arc::new(RouterModelEntry {
            name: repo_id.to_string(),
            path,
            source: RouterModelSource::Cache,
            aliases: Vec::new(),
            tags: Vec::new(),
            ui_model_id,
            source_key_hash,
            hidden: false,
            preset: None,
            config,
            state: Mutex::new(EntryState {
                app: None,
                failed: false,
                download: Some(DownloadInFlight {
                    cancel: cancel.clone(),
                    operation_id: accepted.operation_id.clone(),
                    progress: serde_json::json!({ "progress": {} }),
                }),
            }),
            lifecycle: self.fresh_lifecycle(DownloadState::Downloading),
            last_used: AtomicI64::new(0),
        });
        {
            let mut entries = self
                .entries
                .write()
                .map_err(|_| RouterPoolError::LoadFailed("router pool poisoned".into()))?;
            if !Self::ensure_no_case_alias_in_registry(&entries, repo_id) {
                self.lifecycle.update_operation(
                    &accepted.operation_id,
                    OperationState::Failed,
                    None,
                    Some(operation_begin_error(
                        OperationError::Conflict { operation_id: None },
                        Some(accepted.operation_id.clone()),
                    )),
                );
                return Err(RouterPoolError::AlreadyExists(repo_id.to_string()));
            }
            entries.insert(entry.name.clone(), entry.clone());
        }
        self.lifecycle
            .register_cancellation(&accepted.operation_id, cancel.clone());
        self.notify_status(&entry);

        let pool = self.clone();
        let task_entry = entry;
        let repo = repo_id.to_string();
        let requested_revision_for_task = requested_revision.clone();
        let revision_for_task = revision.map(str::to_string);
        let operation_id = accepted.operation_id.clone();
        tokio::spawn(async move {
            let _download_permit = pool.download_lock.lock().await;
            if cancel.load(Ordering::Relaxed) {
                pool.finish_download_task(
                    &task_entry,
                    &repo,
                    &operation_id,
                    &requested_revision_for_task,
                    Err(anyhow::Error::new(crate::downloader::DownloadCancelled)),
                    requested_revision_for_task.clone(),
                );
                return;
            }
            pool.lifecycle
                .update_operation(&operation_id, OperationState::Running, None, None);
            let plan_state = Arc::new(Mutex::new(DownloadOperationProgressState::new(
                requested_revision_for_task.clone(),
            )));
            let hooks = crate::downloader::DownloadHooks {
                progress: Some(pool.download_progress_hook(
                    &task_entry,
                    Some(operation_id.clone()),
                    Some(plan_state.clone()),
                )),
                plan: Some(pool.download_plan_hook(&operation_id, plan_state.clone())),
                begin_publish: Some(
                    pool.download_begin_publish_hook(&operation_id, cancel.clone()),
                ),
                cancel: Some(cancel),
            };
            let blocking_pool = pool.clone();
            let blocking_repo = repo.clone();
            let result = tokio::task::spawn_blocking(move || {
                let Some(cache) = &blocking_pool.sources.cache else {
                    return Err(anyhow::anyhow!("no model cache configured"));
                };
                cache.download(&blocking_repo, revision_for_task.as_deref(), hooks)
            })
            .await
            .unwrap_or_else(|join_err| Err(anyhow::anyhow!(join_err.to_string())));
            let resolved_revision = plan_state
                .lock()
                .ok()
                .map(|guard| guard.resolved_revision.clone())
                .unwrap_or_else(|| requested_revision_for_task.clone());
            pool.finish_download_task(
                &task_entry,
                &repo,
                &operation_id,
                &requested_revision_for_task,
                result,
                resolved_revision,
            );
        });
        Ok(accepted)
    }

    fn download_plan_hook(
        self: &Arc<Self>,
        operation_id: &str,
        state: Arc<Mutex<DownloadOperationProgressState>>,
    ) -> Arc<dyn Fn(crate::downloader::DownloadPlan) + Send + Sync> {
        let pool = self.clone();
        let operation_id = operation_id.to_string();
        Arc::new(move |plan| {
            let progress = if let Ok(mut guard) = state.lock() {
                guard.resolved_revision = plan.resolved_revision.clone();
                guard.total_bytes = plan.total_bytes;
                guard.progress_bytes()
            } else {
                ProgressBytes {
                    completed_bytes: 0,
                    total_bytes: plan.total_bytes,
                    indeterminate: plan.total_bytes.is_none(),
                }
            };
            pool.lifecycle.register_download_revision_alias(
                &operation_id,
                &plan.repo_id,
                &plan.resolved_revision,
            );
            pool.lifecycle
                .update_operation_progress(&operation_id, progress);
        })
    }

    fn download_begin_publish_hook(
        self: &Arc<Self>,
        operation_id: &str,
        cancel: Arc<AtomicBool>,
    ) -> Arc<dyn Fn() -> bool + Send + Sync> {
        let pool = self.clone();
        let operation_id = operation_id.to_string();
        Arc::new(move || {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            pool.lifecycle.begin_publish_operation(&operation_id)
        })
    }

    fn finish_download_task(
        self: &Arc<Self>,
        entry: &Arc<RouterModelEntry>,
        repo: &str,
        operation_id: &str,
        requested_revision: &str,
        result: anyhow::Result<()>,
        resolved_revision: String,
    ) {
        let ok = result.is_ok();
        if let Ok(mut guard) = entry.state.lock() {
            guard.download = None;
            guard.failed = !ok;
        }
        let cancelled = result
            .as_ref()
            .err()
            .is_some_and(crate::downloader::is_download_cancelled);
        entry.lifecycle.mark_download_terminal(if ok {
            DownloadState::Complete
        } else if cancelled {
            DownloadState::Incomplete
        } else {
            DownloadState::Failed
        });
        self.notify_lifecycle(entry);
        let terminal_state = if ok {
            OperationState::Succeeded
        } else if cancelled {
            OperationState::Cancelled
        } else {
            OperationState::Failed
        };
        let error = if ok || cancelled {
            None
        } else {
            Some(ErrorBody {
                code: "conflict".to_string(),
                message: "download failed; see server logs".to_string(),
                retryable: true,
                field_errors: None,
                operation_id: Some(operation_id.to_string()),
            })
        };
        let result_body = Some(OperationResult::Download {
            repo_id: repo.to_string(),
            revision: Some(if ok {
                resolved_revision
            } else {
                requested_revision.to_string()
            }),
            model_id: ok.then(|| entry.ui_model_id.clone()),
            download: if ok {
                DownloadState::Complete
            } else if cancelled {
                DownloadState::Incomplete
            } else {
                DownloadState::Failed
            },
        });
        self.lifecycle
            .update_operation(operation_id, terminal_state, result_body, error);
        match &result {
            Ok(()) => tracing::info!("router: download of '{repo}' finished"),
            Err(err) if crate::downloader::is_download_cancelled(err) => {
                tracing::info!("router: download of '{repo}' cancelled");
            }
            Err(err) => tracing::warn!("router: download of '{repo}' failed: {err:#}"),
        }
        self.notify(
            if ok {
                "download_finished"
            } else {
                "download_failed"
            },
            repo,
            serde_json::Value::Null,
        );
        if let Err(err) = self.rescan() {
            tracing::warn!("router: rescan after download of '{repo}' failed: {err:#}");
        }
    }

    /// The per-chunk progress hook: updates the entry's progress block and
    /// forwards a throttled `download_progress` event (unthrottled SSE at
    /// chunk granularity would flood every subscriber).
    fn download_progress_hook(
        self: &Arc<Self>,
        entry: &Arc<RouterModelEntry>,
        operation_id: Option<String>,
        operation_progress: Option<Arc<Mutex<DownloadOperationProgressState>>>,
    ) -> Arc<dyn Fn(&str, u64, u64) + Send + Sync> {
        let pool = self.clone();
        let entry = entry.clone();
        let last_legacy_emit: Mutex<Option<std::time::Instant>> =
            Mutex::new(Some(std::time::Instant::now()));
        Arc::new(move |url: &str, done: u64, total: u64| {
            let snapshot = {
                let Ok(mut guard) = entry.state.lock() else {
                    return;
                };
                let Some(download) = guard.download.as_mut() else {
                    return;
                };
                download.progress["progress"][url] =
                    serde_json::json!({ "done": done, "total": total });
                download.progress.clone()
            };
            let terminal = total > 0 && done >= total;
            let due = {
                let Ok(mut last) = last_legacy_emit.lock() else {
                    return;
                };
                let now = std::time::Instant::now();
                let due = terminal
                    || last.is_none_or(|t| {
                        now.duration_since(t) >= std::time::Duration::from_millis(250)
                    });
                if due {
                    *last = Some(now);
                }
                due
            };
            if let (Some(operation_id), Some(operation_progress)) =
                (operation_id.as_deref(), operation_progress.as_ref())
                && due
                && let Ok(mut guard) = operation_progress.lock()
            {
                guard.completed_by_url.insert(url.to_string(), done);
                if total > 0 {
                    guard.observed_total_by_url.insert(url.to_string(), total);
                }
                let progress_bytes = guard.progress_bytes();
                drop(guard);
                pool.lifecycle
                    .update_operation_progress(operation_id, progress_bytes);
            }
            if due {
                pool.notify("download_progress", &entry.name, snapshot);
            }
        })
    }

    /// Submit a WebUI-safe cache removal. Unlike the compatibility
    /// `DELETE /models` path, this never unloads or cancels implicitly: the
    /// catalog revision must match and the model must be idle, cache-sourced,
    /// and not downloading before deletion starts.
    pub fn submit_cache_removal_by_model_id(
        self: &Arc<Self>,
        model_id: &str,
        expected_revision: u64,
        idempotency_key: &str,
    ) -> Result<super::router_lifecycle::OperationAccepted, RouterPoolError> {
        let target = OperationTarget::Model {
            model_id: model_id.to_string(),
            requested_revision: Some(expected_revision),
            eviction_target_id: None,
            eviction_target_expected_revision: None,
        };
        let fingerprint = format!("model_removal:{model_id}:{expected_revision}");
        let accepted = self
            .lifecycle
            .begin_operation(
                OperationKind::ModelRemoval,
                target,
                Some(idempotency_key),
                fingerprint,
            )
            .map_err(|err| RouterPoolError::OperationRejected(operation_begin_error(err, None)))?;
        if accepted.idempotent_replay {
            return Ok(accepted);
        }
        let Some(entry) = self.get_by_model_id(model_id) else {
            let error = ErrorBody {
                code: "not_found".to_string(),
                message: "model was not found; refresh the catalog before retrying".to_string(),
                retryable: true,
                field_errors: None,
                operation_id: Some(accepted.operation_id.clone()),
            };
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(RouterPoolError::OperationRejected(error));
        };
        let expectation = LoadEntryExpectation {
            model_id: model_id.to_string(),
            revision: expected_revision,
        };
        let entry_permit = match entry.lifecycle.try_operation_guard() {
            Ok(guard) => guard,
            Err(_) => {
                let error = Self::removal_conflict(
                    &accepted.operation_id,
                    "model is busy; unload or wait for current lifecycle work before removing it",
                );
                self.lifecycle.update_operation(
                    &accepted.operation_id,
                    OperationState::Failed,
                    None,
                    Some(error.clone()),
                );
                return Err(RouterPoolError::OperationRejected(error));
            }
        };
        if let Err(err) = self.ensure_entry_is_current(&entry, Some(&expectation)) {
            let error = operation_error_for_router_error(&err, accepted.operation_id.clone());
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(RouterPoolError::OperationRejected(error));
        }
        if entry.source != RouterModelSource::Cache {
            let error = Self::removal_unsupported(
                &accepted.operation_id,
                "only cache-sourced models can be removed from the WebUI",
            );
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(RouterPoolError::OperationRejected(error));
        }
        if !Self::entry_idle_for_webui_removal(&entry) {
            let error = Self::removal_conflict(
                &accepted.operation_id,
                "model is busy; unload or wait for current lifecycle work before removing it",
            );
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(RouterPoolError::OperationRejected(error));
        }
        if let Err(error) = self.ensure_cache_removal_physical_owner(&entry, &accepted.operation_id)
        {
            self.lifecycle.update_operation(
                &accepted.operation_id,
                OperationState::Failed,
                None,
                Some(error.clone()),
            );
            return Err(RouterPoolError::OperationRejected(error));
        }
        entry.lifecycle.mark_operation_busy();
        self.notify_lifecycle(&entry);
        let operation_revision = entry.lifecycle_revision();
        drop(entry_permit);

        let pool = self.clone();
        let operation_id = accepted.operation_id.clone();
        let model_id = model_id.to_string();
        let removal_entry = entry.clone();
        tokio::spawn(async move {
            pool.lifecycle
                .update_operation(&operation_id, OperationState::Running, None, None);
            let expectation = LoadEntryExpectation {
                model_id: model_id.clone(),
                revision: operation_revision,
            };
            let entry = removal_entry;
            let _guard = entry.lifecycle.operation_guard().await;
            if let Err(err) = pool.ensure_entry_is_current(&entry, Some(&expectation)) {
                let error = operation_error_for_router_error(&err, operation_id.clone());
                entry.lifecycle.mark_operation_idle();
                pool.notify_lifecycle(&entry);
                pool.lifecycle.update_operation(
                    &operation_id,
                    OperationState::Failed,
                    None,
                    Some(error),
                );
                return;
            }
            if entry.source != RouterModelSource::Cache {
                let error = Self::removal_unsupported(
                    &operation_id,
                    "only cache-sourced models can be removed from the WebUI",
                );
                entry.lifecycle.mark_operation_idle();
                pool.notify_lifecycle(&entry);
                pool.lifecycle.update_operation(
                    &operation_id,
                    OperationState::Failed,
                    None,
                    Some(error),
                );
                return;
            }
            if !Self::entry_idle_for_webui_removal(&entry) {
                let error = Self::removal_conflict(
                    &operation_id,
                    "model is busy; unload or wait for current lifecycle work before removing it",
                );
                entry.lifecycle.mark_operation_idle();
                pool.notify_lifecycle(&entry);
                pool.lifecycle.update_operation(
                    &operation_id,
                    OperationState::Failed,
                    None,
                    Some(error),
                );
                return;
            }
            if let Err(error) = pool.ensure_cache_removal_physical_owner(&entry, &operation_id) {
                entry.lifecycle.mark_operation_idle();
                pool.notify_lifecycle(&entry);
                pool.lifecycle.update_operation(
                    &operation_id,
                    OperationState::Failed,
                    None,
                    Some(error),
                );
                return;
            }
            let snapshot = entry.lifecycle_snapshot();
            let remove_name = entry.name.clone();
            let remove_pool = pool.clone();
            let remove_name_for_blocking = remove_name.clone();
            let removed = tokio::task::spawn_blocking(move || {
                let Some(cache) = &remove_pool.sources.cache else {
                    anyhow::bail!("no model cache is configured");
                };
                cache.remove(&remove_name_for_blocking)
            })
            .await
            .unwrap_or_else(|join_err| Err(anyhow::anyhow!(join_err.to_string())));
            match removed {
                Ok(()) => {
                    if let Ok(mut entries) = pool.entries.write()
                        && entries
                            .get(&remove_name)
                            .is_some_and(|current| Arc::ptr_eq(current, &entry))
                    {
                        entries.remove(&remove_name);
                    }
                    pool.catalog_epoch.fetch_add(1, Ordering::SeqCst);
                    pool.notify("model_remove", &remove_name, serde_json::Value::Null);
                    pool.lifecycle.update_operation(
                        &operation_id,
                        OperationState::Succeeded,
                        Some(OperationResult::ModelRemoval {
                            model_id: model_id.clone(),
                            revision: entry.lifecycle_revision(),
                            lifecycle: snapshot,
                            eviction: None,
                        }),
                        None,
                    );
                }
                Err(err) => {
                    tracing::warn!(model_id = %model_id, error = %format_args!("{err:#}"), "router: model removal failed");
                    entry.lifecycle.mark_operation_idle();
                    pool.notify_lifecycle(&entry);
                    let error = ErrorBody {
                        code: "conflict".to_string(),
                        message: "model removal failed; see server logs".to_string(),
                        retryable: true,
                        field_errors: None,
                        operation_id: Some(operation_id.clone()),
                    };
                    pool.lifecycle.update_operation(
                        &operation_id,
                        OperationState::Failed,
                        None,
                        Some(error),
                    );
                }
            }
        });
        Ok(accepted)
    }

    /// Remove `name` from the cache (`DELETE /models`, b10621
    /// `server_models::remove`): cancel an in-flight download or stop a
    /// running instance, delete the snapshot from disk (containment-checked
    /// against the store root), drop the entry, and emit `model_remove`.
    pub async fn remove(&self, name: &str) -> Result<(), RouterPoolError> {
        let entry = self
            .get(name)
            .ok_or_else(|| RouterPoolError::NotFound(name.to_string()))?;
        if entry.source != RouterModelSource::Cache {
            return Err(RouterPoolError::NotRemovable(name.to_string()));
        }
        let Some(cache) = &self.sources.cache else {
            return Err(RouterPoolError::NotRemovable(name.to_string()));
        };
        self.ensure_entry_is_current(&entry, None)?;

        let download_operation_id = entry.state.lock().ok().and_then(|guard| {
            guard
                .download
                .as_ref()
                .map(|download| download.operation_id.clone())
        });
        if let Some(operation_id) = download_operation_id {
            tracing::info!("router: cancelling download for model '{name}'");
            let _ = self.lifecycle.cancel_operation(&operation_id);
        }
        // Wait for the download worker to acknowledge the cancel (it clears
        // the download state in its completion block). The method does not
        // report success until the worker-visible state has actually stopped.
        let waited = std::time::Instant::now();
        while entry.is_downloading() {
            if waited.elapsed() > std::time::Duration::from_secs(120) {
                return Err(RouterPoolError::LoadFailed(format!(
                    "model '{name}' download did not stop in time"
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        let still_registered = {
            let entries = self
                .entries
                .read()
                .map_err(|_| RouterPoolError::LoadFailed("router pool poisoned".into()))?;
            match entries.get(name) {
                Some(current) if Arc::ptr_eq(current, &entry) => true,
                Some(_) => {
                    return Err(RouterPoolError::OperationRejected(stale_catalog_error(
                        None,
                        entry.lifecycle.revision(),
                    )));
                }
                None => false,
            }
        };
        if !still_registered && !entry.path.exists() {
            self.notify("model_remove", name, serde_json::Value::Null);
            return Ok(());
        }

        if still_registered && entry.reserves_capacity() {
            tracing::info!("router: stopping model instance '{name}' before removal");
            self.unload_entry(&entry).await?;
        }

        let _entry_permit = entry.lifecycle.operation_guard().await;
        if let Err(error) = self.ensure_cache_removal_physical_owner(&entry, "op_compat_remove") {
            return if error.code == "unsupported" {
                Err(RouterPoolError::NotRemovable(name.to_string()))
            } else {
                Err(RouterPoolError::LoadFailed(error.message))
            };
        }
        {
            let mut entries = self
                .entries
                .write()
                .map_err(|_| RouterPoolError::LoadFailed("router pool poisoned".into()))?;
            match entries.get(name) {
                Some(current) if Arc::ptr_eq(current, &entry) => {
                    if entry.reserves_capacity() || entry.is_downloading() {
                        return Err(RouterPoolError::NotLoaded);
                    }
                    entries.remove(name);
                }
                Some(_) => {
                    return Err(RouterPoolError::OperationRejected(stale_catalog_error(
                        None,
                        entry.lifecycle.revision(),
                    )));
                }
                None => {
                    if entry.reserves_capacity() || entry.is_downloading() {
                        return Err(RouterPoolError::NotLoaded);
                    }
                }
            }
        }
        cache
            .remove(name)
            .map_err(|err| RouterPoolError::LoadFailed(err.to_string()))?;
        self.notify("model_remove", name, serde_json::Value::Null);
        Ok(())
    }
}

/// Build the per-model serving stack: tokenizer, chat template, provider,
/// [`AppState`], and the model's own axum app (without the CORS layer; the
/// router's top level owns CORS so headers are emitted exactly once).
fn build_model_app(
    model_path: &Path,
    config: super::config::ServerConfig,
    responses_store: Option<Arc<super::responses_store::ResponsesStore>>,
) -> anyhow::Result<(AppState, axum::Router)> {
    let tokenizer = crate::tokenizer::load_tokenizer(model_path)?;
    let chat_template = ChatTemplateProcessor::from_model_path(model_path)?.unwrap_or_default();
    let batch_metrics = Arc::new(super::state::BatchMetrics::new());
    let batch_observability = Arc::new(super::batch::BatchObservability::new());
    let provider = ModelProvider::new_with_server_config(
        model_path.to_path_buf(),
        None,
        &config,
        batch_metrics.clone(),
        batch_observability.clone(),
    )?;
    let media_support = super::startup::detect_model_media_support(model_path);
    // This runs on the blocking pool (see the `spawn_blocking` in the loader),
    // so the allowlist canonicalization, its writable-directory warning and
    // the ffmpeg probe happen here once per model load rather than on a
    // request's Tokio worker (issue #1766).
    let video_dir_allowlist = super::startup::resolve_video_request_inputs(media_support);
    let state = AppState::with_observability(
        Arc::new(provider),
        config,
        chat_template,
        tokenizer,
        model_path.to_path_buf(),
        batch_metrics,
        batch_observability,
    )
    .with_media_support(media_support)
    .with_video_dir_allowlist(video_dir_allowlist)
    .with_responses_store(responses_store);
    let router = super::app::create_app_without_cors(state.clone());
    Ok((state, router))
}

/// Discover checkpoint directories directly under `models_dir`.
///
/// A model is a directory containing `config.json`. The name is the
/// directory's file name. An entry whose canonical path escapes the
/// canonical models directory (a symlink pointing outside it) is skipped
/// with a warning: the models directory is the confinement boundary the
/// router promises (#1438).
pub fn discover_models(models_dir: &Path) -> anyhow::Result<BTreeMap<String, PathBuf>> {
    let canonical_root = models_dir.canonicalize().map_err(|e| {
        anyhow::anyhow!(
            "--models-dir {}: cannot open models directory: {e}",
            models_dir.display()
        )
    })?;
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(&canonical_root)? {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(canonical) = path.canonicalize() else {
            continue;
        };
        if !canonical.starts_with(&canonical_root) {
            tracing::warn!(
                "router: skipping '{name}': resolves outside the models directory ({})",
                canonical.display()
            );
            continue;
        }
        if !canonical.is_dir() || !regular_file_exists(&canonical.join("config.json")) {
            continue;
        }
        found.insert(name, canonical);
    }
    Ok(found)
}

fn regular_file_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_file())
        .unwrap_or(false)
}

#[cfg(test)]
#[path = "router_models_tests.rs"]
mod router_models_tests;

#[cfg(test)]
#[path = "router_models_discovery_tests.rs"]
mod router_models_discovery_tests;

#[cfg(test)]
#[path = "router_unload_revision_tests.rs"]
mod router_unload_revision_tests;

#[cfg(all(test, feature = "webui"))]
#[path = "router_load_profile_tests.rs"]
mod router_load_profile_tests;
