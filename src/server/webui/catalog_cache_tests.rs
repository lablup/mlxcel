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

use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use crate::server::router_models::RouterCatalogProviderCapabilities;

use super::*;

#[test]
fn catalog_cache_uses_epoch_and_projects_fresh_provider_lifecycle() {
    let cache = test_cache();
    let root = temp_dir("epoch-cache");
    let path = write_model(&root, "vision", "qwen2_vl");
    let id = stable_model_identity("models_dir", 1, "test-root", "vision").0;
    let first = get_catalog_entry_with_cache(
        &cache,
        vec![model("vision", path.clone(), RouterModelSource::ModelsDir)],
        &id,
    )
    .unwrap();
    assert!(first.complete);
    assert!(
        first.capabilities.iter().any(|capability| {
            capability.task == TaskKind::VisionInput && !capability.available
        })
    );

    std::fs::remove_file(path.join("model.safetensors")).expect("remove shard");
    cache.reset_heavy_metadata_probe_count();
    let mut same_epoch = model_with_lifecycle(
        "vision",
        path.clone(),
        RouterModelSource::ModelsDir,
        lifecycle_with(ModelLifecycleState::Ready, true, 3),
        9,
    );
    same_epoch.provider_capabilities = Some(RouterCatalogProviderCapabilities {
        image_input: true,
        audio_input: false,
        denoising_previews: false,
    });
    let cached = get_catalog_entry_with_cache(&cache, vec![same_epoch], &id).unwrap();
    assert!(cached.complete, "same epoch must reuse cached metadata");
    assert_eq!(cached.identity.revision, 9);
    assert_eq!(cached.lifecycle.active_requests, 3);
    assert_eq!(cache.heavy_metadata_probe_count(), 0);
    assert!(
        cached
            .capabilities
            .iter()
            .any(|capability| { capability.task == TaskKind::VisionInput && capability.available })
    );

    let unprovided = get_catalog_entry_with_cache(
        &cache,
        vec![model_with_lifecycle(
            "vision",
            path.clone(),
            RouterModelSource::ModelsDir,
            lifecycle(),
            10,
        )],
        &id,
    )
    .unwrap();
    assert_eq!(unprovided.identity.revision, 10);
    assert_eq!(cache.heavy_metadata_probe_count(), 0);
    assert!(
        unprovided.capabilities.iter().any(|capability| {
            capability.task == TaskKind::VisionInput && !capability.available
        })
    );

    let mut next_epoch = model("vision", path, RouterModelSource::ModelsDir);
    next_epoch.catalog_epoch = 2;
    let refreshed = get_catalog_entry_with_cache(&cache, vec![next_epoch], &id).unwrap();
    assert!(!refreshed.complete);
    assert!(
        refreshed
            .metadata
            .support
            .complete_reason
            .as_deref()
            .unwrap()
            .contains("no non-empty SafeTensors")
    );
}

/// A build with no GPU backend projects every architecture as not runnable,
/// both through a direct projection and through the projection cache.
#[test]
fn no_gpu_backend_projects_not_runnable_reason() {
    let root = temp_dir("no-gpu-backend");
    let path = write_model(&root, "qwen", "qwen3");
    let id = stable_model_identity("models_dir", 1, "test-root", "qwen").0;
    let direct = catalog_entry_on(
        model("qwen", path.clone(), RouterModelSource::ModelsDir),
        GpuBackendKind::None,
    );
    let cache = CatalogProjectionCache::with_backend(GpuBackendKind::None);
    let cached = get_catalog_entry_with_cache(
        &cache,
        vec![model("qwen", path, RouterModelSource::ModelsDir)],
        &id,
    )
    .unwrap();
    for entry in [direct, cached] {
        assert!(entry.complete);
        assert!(entry.metadata.support.architecturally_supported);
        assert!(!entry.metadata.support.runnable_on_backend);
        assert!(!entry.supported);
        assert_eq!(
            entry.metadata.support.reason.as_deref(),
            Some("architecture is not runnable on the current backend")
        );
    }
}

/// A request for a cached entry must answer while another entry is projected.
#[test]
fn cache_hits_do_not_wait_for_a_running_projection() {
    let cache = Arc::new(test_cache());
    let root = temp_dir("hit-while-projecting");
    let row = model(
        "qwen",
        write_model(&root, "qwen", "qwen3"),
        RouterModelSource::ModelsDir,
    );
    let cold = model(
        "cold",
        write_model(&root, "cold", "qwen3"),
        RouterModelSource::ModelsDir,
    );
    let first = cache.cached_catalog_entry(row.clone());

    let request = |row: RouterCatalogModel| {
        let (sender, receiver) = mpsc::channel();
        let cache = cache.clone();
        std::thread::spawn(move || {
            let _ = sender.send(cache.cached_catalog_entry(row));
        });
        receiver
    };
    let running = cache.projection.lock().unwrap();
    let hit = request(row).recv_timeout(Duration::from_secs(30));
    assert_eq!(hit.expect("a hit must not wait"), first);
    let miss = request(cold);
    assert!(miss.recv_timeout(Duration::from_millis(200)).is_err());
    drop(running);
    assert!(miss.recv_timeout(Duration::from_secs(30)).is_ok());
}

#[test]
fn a_panic_while_projecting_does_not_disable_the_cache() {
    let cache = Arc::new(test_cache());
    let root = temp_dir("poisoned");
    let row = model(
        "qwen",
        write_model(&root, "qwen", "qwen3"),
        RouterModelSource::ModelsDir,
    );
    let poisoner = cache.clone();
    std::thread::spawn(move || {
        let _projection = poisoner.projection.lock().unwrap();
        let _entries = poisoner.entries.lock().unwrap();
        panic!("poison both locks");
    })
    .join()
    .unwrap_err();

    let first = cache.cached_catalog_entry(row.clone());
    assert_eq!(cache.cached_catalog_entry(row), first);
    assert_eq!(cache.heavy_metadata_probe_count(), 1);
}

/// Waits, bounded, until `count` blocking tasks have started.
async fn wait_for_started(started: &AtomicUsize, count: usize) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while started.load(Ordering::SeqCst) < count {
        assert!(
            std::time::Instant::now() < deadline,
            "only {} of {count} tasks started",
            started.load(Ordering::SeqCst)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Gives surplus tasks time to start wrongly, so that a count that must not
/// grow is checked after the fact. A slow machine can only hide a failure here.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(200)).await;
}

/// Requests that pile up during a projection must not use up the blocking pool,
/// even when their clients are gone, and a cached entry must still answer.
#[tokio::test]
async fn waiting_requests_hold_a_bounded_number_of_blocking_threads() {
    let wait = Duration::from_secs(30);
    let cache = Arc::new(test_cache());
    let root = temp_dir("bounded-waiters");
    let row = |name: &str| {
        model(
            name,
            write_model(&root, name, "qwen3"),
            RouterModelSource::ModelsDir,
        )
    };
    let (warm, cold) = (row("warm"), row("cold"));
    cache.cached_catalog_entry(warm.clone());

    let started = Arc::new(AtomicUsize::new(0));
    let request = |row: &RouterCatalogModel| {
        let (started, cache, row) = (started.clone(), cache.clone(), row.clone());
        tokio::spawn(async move {
            let (models, slot) = cache.admit(|| vec![row.clone()]).await;
            tokio::task::spawn_blocking(move || {
                let _slot = slot;
                started.fetch_add(1, Ordering::SeqCst);
                let query = CatalogQuery::default();
                let list = list_catalog_with_cache(&cache, models, &query, String::new(), 0);
                list.unwrap().items.len()
            })
            .await
        })
    };
    let (locked, is_locked) = tokio::sync::oneshot::channel();
    let (release, released) = mpsc::channel::<()>();
    let projecting = cache.clone();
    let holder = std::thread::spawn(move || {
        let _projection = projecting.projection.lock().unwrap();
        locked.send(()).unwrap();
        let _ = released.recv();
    });
    is_locked.await.unwrap();

    let abandoned: Vec<_> = (0..MAX_COLD_REQUESTS * 4).map(|_| request(&cold)).collect();
    wait_for_started(&started, MAX_COLD_REQUESTS).await;
    settle().await;
    assert_eq!(started.load(Ordering::SeqCst), MAX_COLD_REQUESTS);
    for request in &abandoned {
        request.abort();
    }
    let last = request(&cold);
    settle().await;
    assert_eq!(started.load(Ordering::SeqCst), MAX_COLD_REQUESTS);

    let hit = tokio::time::timeout(wait, request(&warm)).await;
    assert_eq!(
        hit.expect("a hit must not wait for a slot")
            .unwrap()
            .unwrap(),
        1
    );

    drop(release);
    holder.join().unwrap();
    let answered = tokio::time::timeout(wait, last).await;
    assert_eq!(answered.expect("slots must be freed").unwrap().unwrap(), 1);
    assert_eq!(started.load(Ordering::SeqCst), MAX_COLD_REQUESTS + 2);
}

/// A request that waited through a reload must work on the current models.
#[tokio::test]
async fn the_snapshot_is_renewed_after_waiting_for_a_slot() {
    let cache = Arc::new(test_cache());
    let root = temp_dir("stale-snapshot");
    let mut row = model(
        "qwen",
        write_model(&root, "qwen", "qwen3"),
        RouterModelSource::ModelsDir,
    );
    let slots = cache
        .cold_requests
        .clone()
        .acquire_many_owned(MAX_COLD_REQUESTS as u32)
        .await
        .unwrap();
    let current = Arc::new(Mutex::new(row.clone()));
    let waiting = tokio::spawn({
        let (cache, current) = (cache.clone(), current.clone());
        async move {
            cache
                .admit(|| vec![current.lock().unwrap().clone()])
                .await
                .0
                .remove(0)
        }
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    row.catalog_epoch += 1;
    *current.lock().unwrap() = row.clone();
    drop(slots);
    let admitted = tokio::time::timeout(Duration::from_secs(30), waiting)
        .await
        .expect("freed slots must admit the request")
        .unwrap();
    assert_eq!(admitted.catalog_epoch, row.catalog_epoch);
}

#[test]
fn a_request_for_one_entry_reads_only_its_files() {
    let cache = test_cache();
    let root = temp_dir("one-entry");
    let rows: Vec<_> = ["a", "b", "c"]
        .map(|name| {
            model(
                name,
                write_model(&root, name, "qwen3"),
                RouterModelSource::ModelsDir,
            )
        })
        .into();
    let id = rows[2].ui_model_id.clone();
    let entry = get_catalog_entry_with_cache(&cache, rows, &id).unwrap();
    assert_eq!(entry.identity.id, id);
    assert_eq!(cache.heavy_metadata_probe_count(), 1);
}

/// Loading or unloading a model is not a catalog change, even though it makes
/// the cached projection stale.
#[test]
fn lifecycle_changes_are_not_catalog_changes() {
    let cache = test_cache();
    let root = temp_dir("lifecycle-signature");
    let path = write_model(&root, "qwen", "qwen3");
    let idle = model("qwen", path.clone(), RouterModelSource::ModelsDir);
    let mut loaded = model_with_lifecycle(
        "qwen",
        path.clone(),
        RouterModelSource::ModelsDir,
        lifecycle_with(ModelLifecycleState::Ready, true, 1),
        7,
    );
    loaded.generation = 5;
    loaded.catalog_epoch = 2;

    cache.cached_catalog_entry(idle.clone());
    let before = cache.catalog_baseline_signatures(vec![idle]);
    let after = cache.catalog_change_signatures(vec![loaded.clone()]);
    assert_eq!(after.len(), 1);
    assert_eq!(count_changed_entries(&before, &after), 0);

    // An edit made before the load still counts.
    std::fs::write(path.join("config.json"), r#"{"model_type":"qwen2"}"#).expect("edit config");
    loaded.generation = 6;
    loaded.catalog_epoch = 3;
    let before = cache.catalog_baseline_signatures(vec![loaded.clone()]);
    let after = cache.catalog_change_signatures(vec![loaded]);
    assert_eq!(count_changed_entries(&before, &after), 1);
}

/// Signatures cover the rows the catalog lists: the first `MAX_INVENTORY`
/// models without the hidden ones.
#[test]
fn change_signatures_cover_the_visible_inventory() {
    let cache = test_cache();
    let root = temp_dir("signature-inventory");
    let mut models: Vec<_> = (0..=MAX_INVENTORY)
        .map(|idx| {
            let name = format!("model-{idx:04}");
            let path = root.join(&name);
            model(&name, path, RouterModelSource::ModelsDir)
        })
        .collect();
    let before = cache.catalog_baseline_signatures(models.clone());
    assert_eq!(before.len(), MAX_INVENTORY);
    assert!(!before.contains_key("model-1000"));

    models[0].hidden = true;
    let after = cache.catalog_change_signatures(models);
    assert_eq!(after.len(), MAX_INVENTORY - 1);
    assert_eq!(count_changed_entries(&before, &after), 1);
}
