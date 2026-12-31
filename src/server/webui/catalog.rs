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

//! WebUI model catalog projection.
//!
//! This adapter is intentionally metadata-only: it reads bounded config and
//! index files from already-discovered router entries, never tokenizers,
//! providers, SafeTensors payloads, or remote repositories.

#[path = "catalog_detection.rs"]
mod catalog_detection;
#[path = "catalog_files.rs"]
mod catalog_files;
#[path = "catalog_fs.rs"]
mod catalog_fs;
#[path = "catalog_index.rs"]
mod catalog_index;
#[path = "catalog_metadata.rs"]
mod catalog_metadata;
#[path = "catalog_metadata_config.rs"]
mod catalog_metadata_config;
#[path = "catalog_types.rs"]
mod catalog_types;

#[allow(unused_imports)]
pub use catalog_metadata::{single_model_entry, single_model_entry_from_state};
pub use catalog_types::*;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::server::AppState;
use crate::server::router_lifecycle::{LifecycleSnapshot, ModelLifecycleState, SCHEMA_VERSION};
use crate::server::router_models::RouterCatalogModel;

use catalog_metadata::{
    apply_runtime_fields, apply_single_model_runtime_fields, catalog_entry,
    single_model_entry_with_provider, single_model_lifecycle_from_state,
    single_model_provider_capabilities_from_state,
};
use catalog_types::{DEFAULT_LIMIT, MAX_INVENTORY, MAX_LIMIT};

/// Requests that may each hold a blocking thread while entries are projected.
const MAX_COLD_REQUESTS: usize = 4;

/// Per-router metadata projection cache for catalog entries.
///
/// The cached value deliberately stores static, provider-independent metadata.
/// Runtime lifecycle and provider readiness are projected from the current
/// router snapshot for each response so one RouterPool cannot evict or stale
/// another pool's catalog view.
#[derive(Debug)]
pub struct CatalogProjectionCache {
    entries: Mutex<BTreeMap<String, (String, CatalogEntry)>>,
    /// Held while one entry's metadata files are read and projected, so that
    /// concurrent requests do not repeat the work and only one large file is in
    /// memory at a time. Cache hits never take it.
    projection: Mutex<()>,
    /// Slots of the requests that need a projection, see [`Self::admit`].
    cold_requests: Arc<Semaphore>,
    /// GPU backend whose registry column decides `runnable_on_backend`;
    /// `None` resolves `gpu_backend_kind()` lazily at projection time.
    backend: Option<GpuBackendKind>,
    #[cfg(test)]
    heavy_metadata_probes: AtomicUsize,
}

impl Default for CatalogProjectionCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CatalogProjectionCache {
    /// Cache that projects support for the GPU backend MLX resolves at runtime.
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            projection: Mutex::new(()),
            cold_requests: Arc::new(Semaphore::new(MAX_COLD_REQUESTS)),
            backend: None,
            #[cfg(test)]
            heavy_metadata_probes: AtomicUsize::new(0),
        }
    }

    /// Cache that projects support for `backend`, so tests can pin a GPU (or
    /// no-GPU) build instead of inheriting whatever the host resolved.
    #[cfg(test)]
    pub(crate) fn with_backend(backend: GpuBackendKind) -> Self {
        Self {
            backend: Some(backend),
            ..Self::new()
        }
    }

    fn backend(&self) -> GpuBackendKind {
        self.backend.unwrap_or_else(gpu_backend_kind)
    }

    /// Takes the models a request works on and, when one of them is missing from
    /// the cache, a slot to keep until the blocking work has ended.
    ///
    /// Requests wait for a slot without a thread, and an abandoned one stops
    /// waiting, so requests that pile up during a long projection cannot use up
    /// the blocking pool that inference and model loading share. The snapshot is
    /// taken again after the wait: one from before a reload would project every
    /// entry under its old epoch and displace the current ones.
    pub async fn admit(
        &self,
        snapshot: impl Fn() -> Vec<RouterCatalogModel>,
    ) -> (Vec<RouterCatalogModel>, Option<OwnedSemaphorePermit>) {
        let models = snapshot();
        if self.holds_all(&models) {
            return (models, None);
        }
        // Never closed, so this cannot fail.
        let slot = self.cold_requests.clone().acquire_owned().await.ok();
        (snapshot(), slot)
    }

    fn holds_all(&self, models: &[RouterCatalogModel]) -> bool {
        let entries = lock(&self.entries);
        models
            .iter()
            .take(MAX_INVENTORY)
            .filter(|model| !model.hidden)
            .all(|model| {
                entries
                    .get(&model.ui_model_id)
                    .is_some_and(|(key, _)| *key == router_key(model))
            })
    }

    pub fn clear(&self) {
        lock(&self.entries).clear();
    }

    #[cfg(test)]
    pub fn reset_heavy_metadata_probe_count(&self) {
        self.heavy_metadata_probes.store(0, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn heavy_metadata_probe_count(&self) -> usize {
        self.heavy_metadata_probes.load(Ordering::SeqCst)
    }

    fn record_heavy_metadata_probe(&self) {
        #[cfg(test)]
        self.heavy_metadata_probes.fetch_add(1, Ordering::SeqCst);
    }

    fn content_signature(&self, model: &RouterCatalogModel) -> String {
        let _projection = lock(&self.projection);
        self.record_heavy_metadata_probe();
        catalog_metadata::catalog_content_signature(&model.path)
            .unwrap_or_else(|| "missing-config".to_string())
    }

    /// Signatures of the listed models as the catalog last showed them, for
    /// comparison with [`Self::catalog_change_signatures`] after a rescan.
    ///
    /// The files may have been edited since, so the fingerprint is the cached
    /// one even when its projection is stale. Files are read only for a model
    /// that has no cached projection.
    pub fn catalog_baseline_signatures(
        &self,
        models: Vec<RouterCatalogModel>,
    ) -> BTreeMap<String, String> {
        change_signatures(models, |model| {
            let shown = lock(&self.entries)
                .get(&model.ui_model_id)
                .map(|(_, entry)| entry.identity.content_fingerprint.clone());
            shown.unwrap_or_else(|| Some(self.content_signature(model)))
        })
    }

    /// Signatures of the listed models as they are now. Projects them into the
    /// cache, which makes them the baseline of the next refresh.
    pub fn catalog_change_signatures(
        &self,
        models: Vec<RouterCatalogModel>,
    ) -> BTreeMap<String, String> {
        change_signatures(models, |model| {
            self.cached_catalog_entry(model.clone())
                .identity
                .content_fingerprint
        })
    }

    pub fn single_model_entry_from_state(&self, state: &AppState) -> CatalogEntry {
        let inference_id = state.display_model_id().to_string();
        let (id, _) = crate::server::router_lifecycle::stable_model_identity(
            "single_model",
            3,
            "single_model:redacted-path",
            &inference_id,
        );
        let key = format!("single_model:{}:{}", id, state.model_path.display());
        let lifecycle = single_model_lifecycle_from_state(state);
        let provider_capabilities = Some(single_model_provider_capabilities_from_state(state));
        let mut projected = self.cached_or_project(id, key, || {
            single_model_entry_with_provider(
                state.model_path.clone(),
                inference_id,
                lifecycle.clone(),
                None,
                self.backend(),
            )
        });
        apply_single_model_runtime_fields(&mut projected, lifecycle, provider_capabilities);
        projected
    }

    fn cached_catalog_entry(&self, model: RouterCatalogModel) -> CatalogEntry {
        let id = model.ui_model_id.clone();
        let key = router_key(&model);
        let mut projected = self.cached_or_project(id, key, || {
            let mut cache_model = model.clone();
            cache_model.provider_capabilities = None;
            catalog_entry(cache_model, self.backend())
        });
        apply_runtime_fields(&mut projected, &model);
        projected
    }

    /// The static entry cached for `id` under `key`, projecting and storing it
    /// on a miss.
    fn cached_or_project(
        &self,
        id: String,
        key: String,
        project: impl FnOnce() -> CatalogEntry,
    ) -> CatalogEntry {
        if let Some(entry) = self.cached(&id, &key) {
            return entry;
        }
        let _projection = lock(&self.projection);
        // Another request may have projected it while this one waited.
        if let Some(entry) = self.cached(&id, &key) {
            return entry;
        }
        self.record_heavy_metadata_probe();
        let entry = project();
        let mut entries = lock(&self.entries);
        if !entries.contains_key(&id)
            && entries.len() >= MAX_INVENTORY
            && let Some(evicted) = entries.keys().next().cloned()
        {
            entries.remove(&evicted);
        }
        entries.insert(id, (key, entry.clone()));
        entry
    }

    fn cached(&self, id: &str, key: &str) -> Option<CatalogEntry> {
        lock(&self.entries)
            .get(id)
            .filter(|(cached_key, _)| cached_key == key)
            .map(|(_, entry)| entry.clone())
    }
}

/// Change signature of every listed model by name, which is unique in the pool
/// and, unlike the id, survives a move to another source. Lifecycle counters are
/// left out: a rescan renews them without any file change.
fn change_signatures(
    models: Vec<RouterCatalogModel>,
    fingerprint: impl Fn(&RouterCatalogModel) -> Option<String>,
) -> BTreeMap<String, String> {
    models
        .into_iter()
        .take(MAX_INVENTORY)
        .filter(|model| !model.hidden)
        .map(|model| {
            let signature = format!(
                "{}:{}:{}:{}",
                model.source.as_str(),
                model.path.display(),
                model.name,
                fingerprint(&model).as_deref().unwrap_or("missing-config")
            );
            (model.name, signature)
        })
        .collect()
}

/// Cache key under which a router entry's projection is current.
fn router_key(model: &RouterCatalogModel) -> String {
    format!(
        "{}:{}:{}:{}",
        model.source.as_str(),
        model.ui_model_id,
        model.catalog_epoch,
        model.generation
    )
}

/// Locks a cache mutex even after a panic in another holder: the map only ever
/// holds finished entries and the projection lock guards no data.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[allow(dead_code)]
pub fn catalog_change_signatures(models: Vec<RouterCatalogModel>) -> BTreeMap<String, String> {
    let cache = CatalogProjectionCache::new();
    cache.catalog_change_signatures(models)
}

pub fn count_changed_entries(
    before: &BTreeMap<String, String>,
    after: &BTreeMap<String, String>,
) -> u64 {
    let mut changed = 0u64;
    for (id, after_sig) in after {
        if before.get(id) != Some(after_sig) {
            changed += 1;
        }
    }
    for id in before.keys() {
        if !after.contains_key(id) {
            changed += 1;
        }
    }
    changed
}

#[allow(dead_code)]
pub fn list_catalog(
    models: Vec<RouterCatalogModel>,
    query: &CatalogQuery,
    server_instance_id: String,
    snapshot_sequence: u64,
) -> Result<CatalogListResponse, CatalogError> {
    let cache = CatalogProjectionCache::new();
    list_catalog_with_cache(&cache, models, query, server_instance_id, snapshot_sequence)
}

pub fn list_catalog_with_cache(
    cache: &CatalogProjectionCache,
    models: Vec<RouterCatalogModel>,
    query: &CatalogQuery,
    server_instance_id: String,
    snapshot_sequence: u64,
) -> Result<CatalogListResponse, CatalogError> {
    let limit = query.limit.unwrap_or(DEFAULT_LIMIT);
    if !(1..=MAX_LIMIT).contains(&limit) {
        return Err(CatalogError::InvalidField {
            field: "limit",
            message: "limit must be between 1 and 200".to_string(),
        });
    }
    validate_search(query.q.as_deref())?;
    let offset = parse_cursor(query.cursor.as_deref())?;
    let filters = Filters::parse(query)?;
    let mut entries: Vec<_> = models
        .into_iter()
        .take(MAX_INVENTORY)
        .filter(|model| !model.hidden)
        .map(|model| cache.cached_catalog_entry(model))
        .filter(|entry| filters.matches(entry))
        .collect();
    entries.sort_by(|a, b| a.identity.id.cmp(&b.identity.id));
    let total = entries.len();
    let page: Vec<_> = entries.into_iter().skip(offset).take(limit).collect();
    let next = (offset + page.len() < total).then(|| format!("o_{}", offset + page.len()));
    Ok(CatalogListResponse {
        schema_version: SCHEMA_VERSION.to_string(),
        items: page,
        pagination: Pagination {
            limit,
            next_cursor: next,
            total_known: Some(total),
        },
        server_instance_id,
        snapshot_sequence,
    })
}

#[allow(dead_code)]
pub fn get_catalog_entry(
    models: Vec<RouterCatalogModel>,
    model_id: &str,
) -> Result<CatalogEntry, CatalogError> {
    let cache = CatalogProjectionCache::new();
    get_catalog_entry_with_cache(&cache, models, model_id)
}

pub fn get_catalog_entry_with_cache(
    cache: &CatalogProjectionCache,
    models: Vec<RouterCatalogModel>,
    model_id: &str,
) -> Result<CatalogEntry, CatalogError> {
    select_model(models, model_id)
        .pop()
        .map(|model| cache.cached_catalog_entry(model))
        .ok_or(CatalogError::NotFound)
}

/// The one catalog model with this id, or none. Chosen before any projection,
/// so a request for one entry does not read the files of the others.
pub fn select_model(models: Vec<RouterCatalogModel>, model_id: &str) -> Vec<RouterCatalogModel> {
    models
        .into_iter()
        .take(MAX_INVENTORY)
        .find(|model| !model.hidden && model.ui_model_id == model_id)
        .into_iter()
        .collect()
}

#[allow(dead_code)]
pub fn single_model_entry_from_state_with_cache(
    cache: &CatalogProjectionCache,
    state: &AppState,
) -> CatalogEntry {
    cache.single_model_entry_from_state(state)
}

fn validate_search(q: Option<&str>) -> Result<(), CatalogError> {
    if q.is_some_and(|q| q.len() > 128) {
        return Err(CatalogError::InvalidField {
            field: "q",
            message: "q must be at most 128 bytes".to_string(),
        });
    }
    Ok(())
}

fn parse_cursor(cursor: Option<&str>) -> Result<usize, CatalogError> {
    let Some(cursor) = cursor else { return Ok(0) };
    if cursor.len() > 512 {
        return Err(CatalogError::InvalidField {
            field: "cursor",
            message: "cursor is too long".to_string(),
        });
    }
    let Some(raw) = cursor.strip_prefix("o_") else {
        return Err(CatalogError::InvalidField {
            field: "cursor",
            message: "cursor must be returned by a previous catalog response".to_string(),
        });
    };
    raw.parse::<usize>()
        .map_err(|_| CatalogError::InvalidField {
            field: "cursor",
            message: "cursor must be returned by a previous catalog response".to_string(),
        })
}

struct Filters {
    q: Option<String>,
    source: Option<CatalogSourceKind>,
    task: Option<TaskKind>,
    lifecycle: Option<String>,
    support: Option<bool>,
    completeness: Option<bool>,
}

impl Filters {
    fn parse(query: &CatalogQuery) -> Result<Self, CatalogError> {
        Ok(Self {
            q: query.q.as_ref().map(|q| q.to_ascii_lowercase()),
            source: parse_source(query.source.as_deref())?,
            task: parse_task(query.task.as_deref())?,
            lifecycle: parse_lifecycle(query.lifecycle.as_deref())?,
            support: parse_support_filter(query.support.as_deref())?,
            completeness: parse_completeness_filter(query.completeness.as_deref())?,
        })
    }

    fn matches(&self, entry: &CatalogEntry) -> bool {
        if let Some(q) = &self.q {
            let haystack = format!(
                "{} {} {} {}",
                entry.identity.display_name,
                entry.identity.inference_id,
                entry.metadata.model_type.as_deref().unwrap_or_default(),
                entry.metadata.architecture.as_deref().unwrap_or_default()
            )
            .to_ascii_lowercase();
            if !haystack.contains(q) {
                return false;
            }
        }
        if self
            .source
            .is_some_and(|source| source != entry.identity.source)
        {
            return false;
        }
        if self.task.is_some_and(|task| {
            !entry.metadata.input_tasks.contains(&task)
                && !entry.metadata.output_tasks.contains(&task)
                // `denoising_preview` is known only from the running provider.
                && !entry
                    .capabilities
                    .iter()
                    .any(|cap| cap.task == task && cap.available)
        }) {
            return false;
        }
        if self
            .lifecycle
            .as_ref()
            .is_some_and(|state| *state != lifecycle_name(&entry.lifecycle))
        {
            return false;
        }
        if self.support.is_some_and(|wanted| wanted != entry.supported) {
            return false;
        }
        if self
            .completeness
            .is_some_and(|wanted| wanted != entry.complete)
        {
            return false;
        }
        true
    }
}

fn parse_lifecycle(value: Option<&str>) -> Result<Option<String>, CatalogError> {
    match value {
        None => Ok(None),
        Some("unloaded" | "loading" | "ready" | "draining" | "unloading" | "failed") => {
            Ok(value.map(ToString::to_string))
        }
        Some(_) => Err(CatalogError::InvalidField {
            field: "lifecycle",
            message: "lifecycle must be unloaded, loading, ready, draining, unloading or failed"
                .to_string(),
        }),
    }
}

fn parse_support_filter(value: Option<&str>) -> Result<Option<bool>, CatalogError> {
    match value {
        None => Ok(None),
        Some("true" | "supported") => Ok(Some(true)),
        Some("false" | "unsupported") => Ok(Some(false)),
        Some(_) => Err(CatalogError::InvalidField {
            field: "support",
            message: "support must be true, false, supported or unsupported".to_string(),
        }),
    }
}

fn parse_completeness_filter(value: Option<&str>) -> Result<Option<bool>, CatalogError> {
    match value {
        None => Ok(None),
        Some("true" | "complete") => Ok(Some(true)),
        Some("false" | "incomplete") => Ok(Some(false)),
        Some(_) => Err(CatalogError::InvalidField {
            field: "completeness",
            message: "completeness must be true, false, complete or incomplete".to_string(),
        }),
    }
}

fn parse_source(source: Option<&str>) -> Result<Option<CatalogSourceKind>, CatalogError> {
    match source {
        None => Ok(None),
        Some("cache") => Ok(Some(CatalogSourceKind::Cache)),
        Some("models_dir") => Ok(Some(CatalogSourceKind::ModelsDir)),
        Some("preset") => Ok(Some(CatalogSourceKind::Preset)),
        Some("single_model") => Ok(Some(CatalogSourceKind::SingleModel)),
        Some(_) => Err(CatalogError::InvalidField {
            field: "source",
            message: "source must be cache, models_dir, preset or single_model".to_string(),
        }),
    }
}

fn parse_task(task: Option<&str>) -> Result<Option<TaskKind>, CatalogError> {
    match task {
        None => Ok(None),
        Some("chat") => Ok(Some(TaskKind::Chat)),
        Some("completion") => Ok(Some(TaskKind::Completion)),
        Some("embedding") => Ok(Some(TaskKind::Embedding)),
        Some("rerank") => Ok(Some(TaskKind::Rerank)),
        Some("audio_transcription") => Ok(Some(TaskKind::AudioTranscription)),
        Some("audio_speech") => Ok(Some(TaskKind::AudioSpeech)),
        Some("vision_input") => Ok(Some(TaskKind::VisionInput)),
        Some("image_generation") => Ok(Some(TaskKind::ImageGeneration)),
        Some("music_generation") => Ok(Some(TaskKind::MusicGeneration)),
        Some("denoising_preview") => Ok(Some(TaskKind::DenoisingPreview)),
        Some(_) => Err(CatalogError::InvalidField {
            field: "task",
            message: "task is not a recognized WebUI task".to_string(),
        }),
    }
}

fn lifecycle_name(lifecycle: &LifecycleSnapshot) -> &'static str {
    match lifecycle.state {
        ModelLifecycleState::Unloaded => "unloaded",
        ModelLifecycleState::Loading => "loading",
        ModelLifecycleState::Ready => "ready",
        ModelLifecycleState::Draining => "draining",
        ModelLifecycleState::Unloading => "unloading",
        ModelLifecycleState::Failed => "failed",
    }
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod tests;
