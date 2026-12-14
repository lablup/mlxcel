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

use std::path::{Path, PathBuf};

use mlxcel_core::hardware::{GpuBackendKind, gpu_backend_kind};
use serde_json::Value;

use crate::models::detect_model_type_with_probes;
use crate::models::registry::{
    ArchitectureFamily, BackendStatus, BackendSupport, Modality, OutputKind, Runtime,
    build_architecture_registry,
};
use crate::server::AppState;
use crate::server::router_lifecycle::{DownloadState, LifecycleSnapshot, ModelLifecycleState};
use crate::server::router_models::{
    RouterCatalogModel, RouterCatalogProviderCapabilities, RouterModelSource,
};

use super::catalog_detection::BoundedCatalogDetectionProbes;
use super::catalog_files::{CatalogFiles, truncate_reason};
use super::catalog_fs::{completeness, content_fingerprint, disk_size, format_for};
use super::catalog_metadata_config::{
    declared_architectures_from_config, declared_model_type_from_config, dtype_from_config,
};

use super::catalog_types::{
    Capability, CatalogEntry, CatalogMetadata, CatalogMetadataUnknownReasons, CatalogSourceKind,
    MAX_QUANTIZATION_CHARS, ModelIdentity, RemovalStatus, SupportStatus, TaskKind,
};

#[path = "catalog_provider_capabilities.rs"]
mod provider_capabilities;
use provider_capabilities::apply_provider_confirmed_capabilities;

/// Projects one catalog row. `backend` is the GPU backend whose registry
/// column decides `runnable_on_backend`; production passes the runtime-resolved
/// `gpu_backend_kind()` and tests pin one so assertions do not depend on the host.
pub(super) fn catalog_entry(model: RouterCatalogModel, backend: GpuBackendKind) -> CatalogEntry {
    let files = CatalogFiles::read(&model.path);
    let metadata = metadata_for(&model.path, &files, backend);
    let complete = metadata.support.complete;
    let supported = metadata.support.architecturally_supported
        && metadata.support.runnable_on_backend
        && complete;
    let removal = removal_status(
        model.source,
        &model.lifecycle,
        model.removal_blocked_reason.as_deref(),
    );
    let mut entry = CatalogEntry {
        identity: ModelIdentity {
            id: model.ui_model_id,
            inference_id: model.name.clone(),
            display_name: display_name(&model.name, source_kind(model.source)),
            source: source_kind(model.source),
            source_key_hash: model.source_key_hash,
            generation: model.generation,
            revision: model.revision,
            content_fingerprint: content_fingerprint(&model.path, &files),
        },
        capabilities: capabilities_for(&metadata, supported),
        lifecycle: model.lifecycle,
        complete,
        supported,
        removable: removal.eligible,
        metadata,
        removal,
    };
    apply_provider_confirmed_capabilities(&mut entry, model.provider_capabilities);
    entry
}

pub(super) fn catalog_content_signature(path: &Path) -> Option<String> {
    content_fingerprint(path, &CatalogFiles::read(path))
}

pub(super) fn apply_runtime_fields(entry: &mut CatalogEntry, model: &RouterCatalogModel) {
    entry.identity.revision = model.revision;
    entry.identity.generation = model.generation;
    entry.lifecycle = model.lifecycle.clone();
    let removal = removal_status(
        model.source,
        &model.lifecycle,
        model.removal_blocked_reason.as_deref(),
    );
    entry.removable = removal.eligible;
    entry.removal = removal;
    apply_provider_confirmed_capabilities(entry, model.provider_capabilities);
}

pub(super) fn apply_single_model_runtime_fields(
    entry: &mut CatalogEntry,
    lifecycle: LifecycleSnapshot,
    provider_capabilities: Option<RouterCatalogProviderCapabilities>,
) {
    entry.lifecycle = lifecycle;
    apply_provider_confirmed_capabilities(entry, provider_capabilities);
}

#[allow(dead_code)]
pub fn single_model_entry_from_state(state: &AppState) -> CatalogEntry {
    single_model_entry_with_provider(
        state.model_path.clone(),
        state.display_model_id().to_string(),
        single_model_lifecycle_from_state(state),
        Some(single_model_provider_capabilities_from_state(state)),
        gpu_backend_kind(),
    )
}

pub(super) fn single_model_lifecycle_from_state(state: &AppState) -> LifecycleSnapshot {
    LifecycleSnapshot {
        state: if state.model_provider.is_loaded() {
            ModelLifecycleState::Ready
        } else if state.model_provider.is_chat_unavailable() {
            ModelLifecycleState::Failed
        } else {
            ModelLifecycleState::Loading
        },
        download: DownloadState::Complete,
        busy: false,
        active_requests: 0,
        draining_requests: 0,
        worker_exit_observed: state.model_provider.worker_exit_observer().observed(),
        last_error: state
            .model_provider
            .is_chat_unavailable()
            .then(|| "single-model provider is unavailable".to_string()),
    }
}

pub(super) fn single_model_provider_capabilities_from_state(
    state: &AppState,
) -> RouterCatalogProviderCapabilities {
    RouterCatalogProviderCapabilities {
        image_input: state.media_support.image,
        audio_input: state.media_support.audio,
    }
}

#[allow(dead_code)]
pub fn single_model_entry(
    model_path: PathBuf,
    inference_id: String,
    lifecycle: LifecycleSnapshot,
) -> CatalogEntry {
    single_model_entry_with_provider(
        model_path,
        inference_id,
        lifecycle,
        None,
        gpu_backend_kind(),
    )
}

pub(super) fn single_model_entry_with_provider(
    model_path: PathBuf,
    inference_id: String,
    lifecycle: LifecycleSnapshot,
    provider_capabilities: Option<RouterCatalogProviderCapabilities>,
    backend: GpuBackendKind,
) -> CatalogEntry {
    let (id, source_key_hash) = crate::server::router_lifecycle::stable_model_identity(
        "single_model",
        3,
        "single_model:redacted-path",
        &inference_id,
    );
    let files = CatalogFiles::read(&model_path);
    let metadata = metadata_for(&model_path, &files, backend);
    let complete = metadata.support.complete;
    let supported = metadata.support.architecturally_supported
        && metadata.support.runnable_on_backend
        && complete;
    let mut entry = CatalogEntry {
        identity: ModelIdentity {
            id,
            inference_id: inference_id.clone(),
            display_name: display_name(&inference_id, CatalogSourceKind::SingleModel),
            source: CatalogSourceKind::SingleModel,
            source_key_hash,
            generation: 1,
            revision: 1,
            content_fingerprint: content_fingerprint(&model_path, &files),
        },
        capabilities: capabilities_for(&metadata, supported),
        lifecycle,
        complete,
        supported,
        removable: false,
        metadata,
        removal: RemovalStatus {
            eligible: false,
            reason: Some("single-model servers are read-only from the catalog".to_string()),
            instructions: Some(
                "Restart without -m and use model-free WebUI mode to switch or delete models."
                    .to_string(),
            ),
        },
    };
    apply_provider_confirmed_capabilities(&mut entry, provider_capabilities);
    entry
}

fn metadata_for(path: &Path, files: &CatalogFiles, backend: GpuBackendKind) -> CatalogMetadata {
    let mut reasons = CatalogMetadataUnknownReasons::default();
    let config = files.config.value.as_ref();
    let config_error = files.config.error.as_deref();
    let declared_model_type = declared_model_type_from_config(config, config_error, &mut reasons);
    let declared_architectures =
        declared_architectures_from_config(config, config_error, &mut reasons);
    let detected_model_type = match (config, declared_model_type.as_ref()) {
        (Some(config), Some(_)) => detect_model_type_with_probes(
            path,
            config,
            &BoundedCatalogDetectionProbes {
                index: &files.index,
            },
        )
        .map(|model_type| model_type.registry_id().to_string())
        .map_err(|err| sanitize_detection_error(path, &err.to_string())),
        (Some(_), None) => Err(reasons
            .model_type
            .clone()
            .unwrap_or_else(|| "model_type is unknown".to_string())),
        (None, _) => Err(config_error
            .unwrap_or("config.json is unavailable in bounded metadata")
            .to_string()),
    };
    let family = detected_model_type
        .as_ref()
        .ok()
        .and_then(|model_type| family_for_registry_id(model_type));
    if family.is_none() {
        reasons.architecture = Some(
            detected_model_type
                .as_ref()
                .err()
                .cloned()
                .or_else(|| reasons.model_type.clone())
                .unwrap_or_else(|| "model_type is unknown".to_string()),
        );
    }
    let complete = completeness(path, files);
    let (disk_bytes, disk_reason) = disk_size(path);
    reasons.disk_bytes = disk_reason;
    let quantization = config.and_then(quantization_from_config);
    let dtype = config.and_then(dtype_from_config);
    if quantization.is_none() {
        reasons.quantization = Some("quantization is not declared in bounded metadata".to_string());
    }
    let (format, format_reason) = format_for(path, &files.index);
    if format.is_none() {
        reasons.format = Some(
            format_reason.unwrap_or_else(|| "no SafeTensors metadata file was found".to_string()),
        );
    }
    reasons.parameter_count =
        Some("parameter count is not measured during metadata-only catalog scans".to_string());
    reasons.memory_estimate_bytes =
        Some("memory estimate requires backend/provider measurement after load".to_string());
    let runnable = family
        .as_ref()
        .is_some_and(|family| runnable_on_backend(family, backend));
    // A refused file decides the architecture when its message is the detection
    // error; otherwise the registry really lacks the architecture.
    let too_large_reason = files.too_large_reason();
    let undecided_reason = too_large_reason
        .filter(|reason| family.is_none() && reasons.architecture.as_deref() == Some(*reason));
    let support = SupportStatus {
        architecturally_supported: family.is_some(),
        runnable_on_backend: runnable,
        complete: complete.ok,
        reason: undecided_reason
            .map(ToString::to_string)
            .or_else(|| support_reason(family.is_some(), runnable, &complete.reason)),
        architecturally_supported_reason: family
            .is_none()
            .then(|| reasons.architecture.clone())
            .flatten(),
        runnable_on_backend_reason: (!runnable).then(|| {
            "current backend does not advertise this architecture as runnable".to_string()
        }),
        complete_reason: (!complete.ok).then(|| complete.reason.clone()),
        tested_checkpoint: false,
        tested_checkpoint_reason: Some(
            "No catalog-specific tested-checkpoint evidence is available.".to_string(),
        ),
        metadata_too_large: too_large_reason.is_some(),
    };
    let (input_tasks, output_tasks) = family
        .as_ref()
        .map(tasks_for_family)
        .unwrap_or_else(|| (Vec::new(), Vec::new()));
    CatalogMetadata {
        architecture: family.as_ref().map(|family| family.id.to_string()),
        declared_architectures,
        input_tasks,
        output_tasks,
        quantization,
        dtype,
        format,
        parameter_count: None,
        disk_bytes,
        memory_estimate_bytes: None,
        support,
        model_type: declared_model_type,
        unknown_reasons: reasons,
    }
}

fn sanitize_detection_error(path: &Path, message: &str) -> String {
    let path_text = path.display().to_string();
    let redacted = if path_text.is_empty() {
        message.to_string()
    } else {
        message.replace(&path_text, "model directory")
    };
    // Redact first so truncation cannot leave a partial private path behind.
    truncate_reason(redacted)
}

fn family_for_registry_id(registry_id: &str) -> Option<ArchitectureFamily> {
    build_architecture_registry(env!("CARGO_PKG_VERSION"))
        .families
        .into_iter()
        .find(|family| family.id == registry_id)
}

fn runnable_on_backend(family: &ArchitectureFamily, backend: GpuBackendKind) -> bool {
    matches!(
        backend_status_for(backend, &family.backends),
        BackendStatus::Supported | BackendStatus::Partial
    )
}

/// The registry column for the GPU backend MLX resolved at runtime, not a `cfg!`
/// chain: that chain sent every ROCm build to `Unsupported` (issue #1886) and
/// cannot express a multi-backend build. `gpu_backend_kind()` works on every
/// build and returns `None` when the build has no GPU backend (or, on ROCm, no
/// visible device), which reads as `Unsupported`: the whole no-GPU fallback.
fn backend_status_for(kind: GpuBackendKind, backends: &BackendSupport) -> BackendStatus {
    match kind {
        GpuBackendKind::Metal => backends.metal,
        GpuBackendKind::Cuda => backends.cuda,
        GpuBackendKind::Rocm => backends.rocm,
        GpuBackendKind::None => BackendStatus::Unsupported,
        // Required by `#[non_exhaustive]`; a kind with no column fails the `ALL` walk test.
        _ => BackendStatus::Unsupported,
    }
}

fn tasks_for_family(family: &ArchitectureFamily) -> (Vec<TaskKind>, Vec<TaskKind>) {
    let mut input = Vec::new();
    let mut output = Vec::new();
    for runtime in family.runtimes {
        match runtime {
            Runtime::Generate | Runtime::Serve => push_unique(&mut output, TaskKind::Chat),
            Runtime::Embed => push_unique(&mut output, TaskKind::Embedding),
            Runtime::Rerank => push_unique(&mut output, TaskKind::Rerank),
            Runtime::Asr => push_unique(&mut output, TaskKind::AudioTranscription),
            Runtime::Tts => push_unique(&mut output, TaskKind::AudioSpeech),
            Runtime::Detect | Runtime::Predict => push_unique(&mut input, TaskKind::VisionInput),
            Runtime::ImageGenerate => push_unique(&mut output, TaskKind::ImageGeneration),
            Runtime::MusicGenerate => push_unique(&mut output, TaskKind::MusicGeneration),
        }
    }
    for modality in family.modalities_in {
        match modality {
            Modality::Text => push_unique(&mut input, TaskKind::Chat),
            Modality::Image | Modality::Video => push_unique(&mut input, TaskKind::VisionInput),
            Modality::Audio => push_unique(&mut input, TaskKind::AudioTranscription),
        }
    }
    if family.output == OutputKind::Tokens {
        push_unique(&mut output, TaskKind::Completion);
    }
    (input, output)
}

fn push_unique<T: PartialEq>(items: &mut Vec<T>, item: T) {
    if !items.contains(&item) {
        items.push(item);
    }
}

fn capabilities_for(metadata: &CatalogMetadata, supported: bool) -> Vec<Capability> {
    metadata
        .output_tasks
        .iter()
        .chain(
            metadata
                .input_tasks
                .iter()
                .filter(|task| **task == TaskKind::VisionInput),
        )
        .copied()
        .map(|task| Capability {
            task,
            phase: if task == TaskKind::VisionInput {
                "provider_ready"
            } else {
                "pre_load"
            }
            .to_string(),
            available: supported && task != TaskKind::VisionInput,
            reason: if supported && task != TaskKind::VisionInput {
                None
            } else {
                metadata
                    .support
                    .reason
                    .clone()
                    .or_else(|| Some("provider readiness is confirmed after load".to_string()))
            },
        })
        .collect()
}

fn quantization_from_config(config: &Value) -> Option<String> {
    config
        .get("quantization")
        .and_then(Value::as_str)
        .filter(|name| name.chars().count() <= MAX_QUANTIZATION_CHARS)
        .map(ToString::to_string)
        .or_else(|| {
            config
                .get("quantization_config")?
                .get("bits")?
                .as_u64()
                .map(|bits| format!("{bits}bit"))
        })
}

fn support_reason(architectural: bool, runnable: bool, complete_reason: &str) -> Option<String> {
    if !architectural {
        Some("architecture is not supported by the mlxcel registry".to_string())
    } else if !runnable {
        Some("architecture is not runnable on the current backend".to_string())
    } else if !complete_reason.is_empty() {
        Some(complete_reason.to_string())
    } else {
        None
    }
}

fn removal_status(
    source: RouterModelSource,
    lifecycle: &LifecycleSnapshot,
    blocked_reason: Option<&str>,
) -> RemovalStatus {
    if source != RouterModelSource::Cache {
        return RemovalStatus {
            eligible: false,
            reason: Some("only managed cache entries can be removed".to_string()),
            instructions: Some(
                "Use model-free mode with the managed cache to delete downloaded snapshots."
                    .to_string(),
            ),
        };
    }
    if let Some(reason) = blocked_reason {
        return RemovalStatus {
            eligible: false,
            reason: Some(reason.to_string()),
            instructions: Some(
                "Remove the non-cache alias or reconfigure overlapping roots before deleting the managed cache snapshot."
                    .to_string(),
            ),
        };
    }
    if lifecycle.busy {
        return RemovalStatus {
            eligible: false,
            reason: Some("model is busy".to_string()),
            instructions: Some(
                "Unload or wait for the model operation to finish before deleting the cache entry."
                    .to_string(),
            ),
        };
    }
    RemovalStatus {
        eligible: true,
        reason: None,
        instructions: None,
    }
}

/// The label every WebUI surface prints for a model: its inference id
/// verbatim, with no character rewriting. Cache and preset names are kept
/// whole (`owner/name`); models-dir and single-model names keep their last
/// `/` segment, or the whole name when that segment is empty.
fn display_name(name: &str, source: CatalogSourceKind) -> String {
    match source {
        CatalogSourceKind::Cache | CatalogSourceKind::Preset => name.to_string(),
        CatalogSourceKind::ModelsDir | CatalogSourceKind::SingleModel => name
            .rsplit('/')
            .next()
            .filter(|segment| !segment.is_empty())
            .unwrap_or(name)
            .to_string(),
    }
}

fn source_kind(source: RouterModelSource) -> CatalogSourceKind {
    match source {
        RouterModelSource::Cache => CatalogSourceKind::Cache,
        RouterModelSource::ModelsDir => CatalogSourceKind::ModelsDir,
        RouterModelSource::Preset => CatalogSourceKind::Preset,
    }
}

#[cfg(test)]
#[path = "catalog_reason_tests.rs"]
mod reason_tests;

#[cfg(test)]
#[path = "catalog_backend_tests.rs"]
mod backend_tests;
