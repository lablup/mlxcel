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

use super::super::catalog_metadata::apply_single_model_runtime_fields;
use super::*;
use crate::server::router_models::RouterCatalogProviderCapabilities;

fn provider() -> Option<RouterCatalogProviderCapabilities> {
    Some(RouterCatalogProviderCapabilities {
        image_input: false,
        audio_input: false,
        denoising_previews: false,
    })
}
fn ready_count(entry: &CatalogEntry, task: TaskKind) -> usize {
    entry
        .capabilities
        .iter()
        .filter(|cap| cap.task == task && cap.phase == "provider_ready" && cap.available)
        .count()
}

#[test]
fn text_provider_projection_preserves_preload_and_resets_every_nonready_state() {
    let root = temp_dir("text-provider-projection");
    let path = write_model(&root, "text", "qwen3");
    let mut entry = catalog_entry(model("text", path, RouterModelSource::ModelsDir));
    // Isolate provider projection from the build host's backend support flag.
    entry.supported = true;
    let preload = serde_json::to_value(
        entry
            .capabilities
            .iter()
            .filter(|cap| cap.phase == "pre_load")
            .collect::<Vec<_>>(),
    )
    .unwrap();
    for _ in 0..3 {
        apply_single_model_runtime_fields(
            &mut entry,
            lifecycle_with(ModelLifecycleState::Ready, false, 0),
            provider(),
        );
        assert_eq!(ready_count(&entry, TaskKind::Chat), 1);
        assert_eq!(ready_count(&entry, TaskKind::Completion), 1);
        assert_eq!(
            serde_json::to_value(
                entry
                    .capabilities
                    .iter()
                    .filter(|cap| cap.phase == "pre_load")
                    .collect::<Vec<_>>()
            )
            .unwrap(),
            preload
        );
    }
    for state in [
        ModelLifecycleState::Unloaded,
        ModelLifecycleState::Loading,
        ModelLifecycleState::Draining,
        ModelLifecycleState::Unloading,
        ModelLifecycleState::Failed,
    ] {
        apply_single_model_runtime_fields(&mut entry, lifecycle_with(state, false, 0), provider());
        assert_eq!(ready_count(&entry, TaskKind::Chat), 0, "{state:?}");
        assert_eq!(ready_count(&entry, TaskKind::Completion), 0, "{state:?}");
        apply_single_model_runtime_fields(
            &mut entry,
            lifecycle_with(ModelLifecycleState::Ready, false, 0),
            provider(),
        );
    }
    apply_single_model_runtime_fields(
        &mut entry,
        lifecycle_with(ModelLifecycleState::Ready, false, 0),
        None,
    );
    assert_eq!(ready_count(&entry, TaskKind::Chat), 0);
    entry.supported = false;
    apply_single_model_runtime_fields(
        &mut entry,
        lifecycle_with(ModelLifecycleState::Ready, false, 0),
        provider(),
    );
    assert_eq!(ready_count(&entry, TaskKind::Chat), 0);
    assert_eq!(ready_count(&entry, TaskKind::Completion), 0);
}

#[test]
fn provider_presence_does_not_invent_generation_tasks_for_nontext_models() {
    let root = temp_dir("nontext-provider-projection");
    let path = write_model(&root, "text", "qwen3");
    let mut entry = catalog_entry(model("text", path, RouterModelSource::ModelsDir));
    entry.supported = true;
    entry.metadata.output_tasks = vec![TaskKind::Embedding];
    apply_single_model_runtime_fields(
        &mut entry,
        lifecycle_with(ModelLifecycleState::Ready, false, 0),
        provider(),
    );
    assert_eq!(ready_count(&entry, TaskKind::Chat), 0);
    assert_eq!(ready_count(&entry, TaskKind::Completion), 0);
}

#[test]
#[cfg(any(all(target_os = "macos", feature = "metal"), feature = "cuda"))]
fn cached_text_capabilities_follow_ready_unload_ready_without_epoch_rescan() {
    let cache = test_cache();
    let root = temp_dir("text-provider-cache");
    let path = write_model(&root, "text", "qwen3");
    let mut snapshot = model("text", path.clone(), RouterModelSource::ModelsDir);
    let id = snapshot.ui_model_id.clone();
    let first = get_catalog_entry_with_cache(&cache, vec![snapshot.clone()], &id).unwrap();
    assert!(first.supported);
    assert_eq!(ready_count(&first, TaskKind::Chat), 0);
    // A removed fake shard proves subsequent runtime projection uses the same cached metadata.
    std::fs::remove_file(path.join("model.safetensors")).unwrap();
    cache.reset_heavy_metadata_probe_count();
    for (revision, state) in [
        (2, ModelLifecycleState::Ready),
        (3, ModelLifecycleState::Unloaded),
        (4, ModelLifecycleState::Ready),
        (5, ModelLifecycleState::Failed),
    ] {
        snapshot.revision = revision;
        snapshot.lifecycle = lifecycle_with(state, false, 0);
        snapshot.provider_capabilities = provider();
        let projected = get_catalog_entry_with_cache(&cache, vec![snapshot.clone()], &id).unwrap();
        assert_eq!(projected.identity.revision, revision);
        for task in [TaskKind::Chat, TaskKind::Completion] {
            assert_eq!(
                ready_count(&projected, task),
                usize::from(state == ModelLifecycleState::Ready)
            );
        }
        assert_eq!(cache.heavy_metadata_probe_count(), 0);
    }
}

/// The single-model catalog entry of a server running the checkpoint at `path`
/// under `--generation-mode mode`, built from its `AppState`.
fn served_entry(path: &std::path::Path, mode: Option<&str>) -> CatalogEntry {
    use std::sync::{Arc, mpsc};

    use crate::server::{AppState, ChatTemplateProcessor, ModelProvider, ServerConfig};
    use crate::tokenizer::MlxcelTokenizer;

    let provider = Arc::new(ModelProvider::recording_for_route_tests(mpsc::channel().0));
    let batch_metrics = provider.batch_metrics().clone();
    let state = AppState::new(
        provider,
        ServerConfig {
            nld_generation_mode: mode.map(str::to_owned),
            ..Default::default()
        },
        ChatTemplateProcessor::with_template("ok".to_string()),
        MlxcelTokenizer::stub(),
        path.to_path_buf(),
        batch_metrics,
    );
    single_model_entry_from_state_with_cache(&test_cache(), &state)
}

fn preview_capabilities(entry: &CatalogEntry) -> Vec<&Capability> {
    entry
        .capabilities
        .iter()
        .filter(|cap| cap.task == TaskKind::DenoisingPreview)
        .collect()
}

#[test]
fn denoising_preview_follows_the_model_and_the_running_mode() {
    let root = temp_dir("denoising-preview");
    let mir = crate::server::nld_serve::tests::mir_dir();
    std::fs::write(mir.path().join("model.safetensors"), [0u8; 16]).unwrap();
    let gemma = write_model(&root, "gemma", "diffusion_gemma");
    let nld = write_model(&root, "nld", "nemotron_labs_diffusion");
    let text = write_model(&root, "text", "qwen3");
    for (path, mode, previews) in [
        (gemma.as_path(), None, true),
        (mir.path(), Some("diffusion"), true),
        (mir.path(), Some("linear_speculative"), true),
        (mir.path(), Some("ar"), false),
        (mir.path(), None, false),
        (nld.as_path(), Some("diffusion"), false),
        (text.as_path(), None, false),
    ] {
        let entry = served_entry(path, mode);
        let case = format!("{} {mode:?}", path.display());
        assert!(entry.supported, "{case}: {:?}", entry.metadata.support);
        assert_eq!(ready_count(&entry, TaskKind::Chat), 1, "{case}");
        let found = preview_capabilities(&entry);
        assert_eq!(found.len(), usize::from(previews), "{case}");
        assert_eq!(
            ready_count(&entry, TaskKind::DenoisingPreview),
            usize::from(previews),
            "{case}"
        );
    }
}

/// A router entry advertises previews only while its provider is ready, on
/// top of the same cached metadata.
#[test]
fn denoising_preview_is_dropped_when_the_provider_goes_away() {
    let root = temp_dir("denoising-preview-lifecycle");
    let path = write_model(&root, "gemma", "diffusion_gemma");
    let mut entry = catalog_entry(model("gemma", path, RouterModelSource::ModelsDir));
    let previews = Some(RouterCatalogProviderCapabilities {
        denoising_previews: true,
        ..provider().unwrap()
    });
    assert!(preview_capabilities(&entry).is_empty());
    for (state, capabilities, count) in [
        (ModelLifecycleState::Ready, previews, 1),
        (ModelLifecycleState::Ready, previews, 1),
        (ModelLifecycleState::Draining, previews, 0),
        (ModelLifecycleState::Ready, provider(), 0),
        (ModelLifecycleState::Ready, previews, 1),
        (ModelLifecycleState::Unloaded, None, 0),
    ] {
        apply_single_model_runtime_fields(
            &mut entry,
            lifecycle_with(state, false, 0),
            capabilities,
        );
        assert_eq!(preview_capabilities(&entry).len(), count, "{state:?}");
    }
    // Previews belong to the chat stream, so a model without chat has none.
    entry.metadata.output_tasks = vec![TaskKind::Embedding];
    apply_single_model_runtime_fields(
        &mut entry,
        lifecycle_with(ModelLifecycleState::Ready, false, 0),
        previews,
    );
    assert!(preview_capabilities(&entry).is_empty());
}

/// `task=denoising_preview` lists the models that preview now, which only their
/// running provider knows.
#[test]
fn denoising_preview_filter_follows_the_running_provider() {
    let cache = test_cache();
    let root = temp_dir("denoising-preview-filter");
    let mut gemma = model(
        "gemma",
        write_model(&root, "gemma", "diffusion_gemma"),
        RouterModelSource::ModelsDir,
    );
    let mut text = model(
        "text",
        write_model(&root, "text", "qwen3"),
        RouterModelSource::ModelsDir,
    );
    text.lifecycle = lifecycle_with(ModelLifecycleState::Ready, false, 0);
    text.provider_capabilities = provider();
    let previews = Some(RouterCatalogProviderCapabilities {
        denoising_previews: true,
        ..provider().unwrap()
    });
    for (state, capabilities, expected) in [
        (ModelLifecycleState::Unloaded, None, &[][..]),
        (ModelLifecycleState::Ready, previews, &["gemma"][..]),
        // Reloaded in a mode without previews.
        (ModelLifecycleState::Ready, provider(), &[][..]),
        (ModelLifecycleState::Ready, previews, &["gemma"][..]),
        (ModelLifecycleState::Unloaded, None, &[][..]),
    ] {
        gemma.lifecycle = lifecycle_with(state, false, 0);
        gemma.provider_capabilities = capabilities;
        let query = CatalogQuery {
            task: Some("denoising_preview".to_string()),
            ..Default::default()
        };
        let models = vec![gemma.clone(), text.clone()];
        let page = list_catalog_with_cache(&cache, models, &query, "srv".into(), 0).unwrap();
        let names: Vec<_> = page
            .items
            .iter()
            .map(|entry| entry.identity.display_name.as_str())
            .collect();
        assert_eq!(names, expected, "{state:?} {capabilities:?}");
    }
}
