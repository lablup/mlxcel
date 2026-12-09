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

//! Fault injection through the real scheduler (issue #3699): cancellation
//! and deadline expiry during a restore, late completions, corruption, a
//! missing middle chunk, disk quota, staging and write backpressure, lost
//! capacity. Every case ends by checking that pool pins, reservations,
//! staging and temporary files are back at their baseline, and that the
//! request still produced the cold control's output.

use super::super::super::block_reclaim::PagedBlockReclaimer;
use super::*;
use crate::distributed::external_prefix::fs_adapter::{FsAdapter, FsLimits};
use crate::distributed::external_prefix::metrics::PublishDrop;
use crate::distributed::external_prefix::worker::tests::{Gate, Gated};

/// Publish the writer prompt's two chunks from a process that then exits.
fn publish_two_chunks(dir: &Path) -> (Vec<i32>, Vec<i32>) {
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    let mut a = process(dir);
    run(&mut a, &writer_prompt, 2);
    settle(&a);
    assert_eq!(published(&a), 2);
    (writer_prompt, reader_prompt)
}

/// A process whose store reads pass a gate the test controls.
fn gated_process(dir: &Path, config: ExternalPrefixConfig) -> (BatchScheduler, Arc<Gate>) {
    let sched = local_scheduler();
    let geometry = sched.external_prefix_geometry().unwrap();
    let limits = FsLimits {
        quota_bytes: config.quota_bytes,
        ttl: config.ttl,
        ..FsLimits::default()
    };
    let gate = Arc::new(Gate::default());
    let adapter = Gated {
        inner: FsAdapter::open(dir, limits).unwrap().0,
        gate: Arc::clone(&gate),
        after_lookup: None,
    };
    let metrics = Arc::clone(&sched.batch_metrics.external_prefix);
    let runtime = ExternalPrefixRuntime::with_adapter(
        config,
        identity("ns"),
        geometry,
        Box::new(adapter),
        metrics,
    )
    .unwrap();
    (sched.with_external_prefix(Some(runtime)), gate)
}

/// Files under the tier's temporary directory.
fn temp_files(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("v1").join("tmp"))
        .unwrap()
        .count()
}

/// Every shard file of the tier, sorted by path.
fn shard_files(dir: &Path) -> Vec<std::path::PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().is_some_and(|e| e == "xps") {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(&dir.join("v1").join("chunks"), &mut out);
    out.sort();
    out
}

/// Tick until `done` holds.
fn tick_until(sched: &mut BatchScheduler, what: &str, done: impl Fn(&BatchScheduler) -> bool) {
    let deadline = Instant::now() + WAIT;
    while !done(sched) {
        tick(sched);
        assert!(Instant::now() < deadline, "never reached: {what}");
    }
}

#[test]
fn a_request_cancelled_during_its_restore_attaches_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let (mut b, gate) = gated_process(dir.path(), tier_config(dir.path()));
    let metrics = runtime(&b).metrics.clone();

    gate.hold();
    let (_rx, cancelled) = submit(&mut b, &reader_prompt, 4);
    assert_eq!(b.external_prefix_parked(), 1, "parked, not queued");
    assert!(b.prefill_queue.is_empty());
    assert!(
        b.external_prefix_reserved_blocks() > 0,
        "capacity set aside"
    );
    gate.wait_blocked();

    // The client goes away while the worker is inside the read.
    cancelled.store(true, Ordering::Relaxed);
    tick(&mut b);
    assert_eq!(b.external_prefix_parked(), 0);
    assert_eq!(
        b.external_prefix_reserved_blocks(),
        0,
        "reservation unwound"
    );
    assert_eq!(metrics.fallbacks(FallbackReason::Cancelled), 1);

    // The read finishes afterwards: its completion carries a generation no
    // request holds any more and is dropped, staging included.
    gate.release();
    assert!(runtime(&b).worker.drain(WAIT));
    tick_until(&mut b, "the late completion is dropped", |b| {
        runtime(b).worker.pending_reads() == 0 && idle(b)
    });
    assert_eq!(loaded(&metrics.late_completions_total), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_eq!(loaded(&metrics.tokens_adopted_total), 0);
    assert_eq!(temp_files(dir.path()), 0);
    assert_baseline(&mut b);
}

#[test]
fn a_restore_past_its_deadline_falls_back_and_its_late_completion_is_dropped() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let config = ExternalPrefixConfig {
        restore_timeout: Duration::from_millis(40),
        ..tier_config(dir.path())
    };
    let (mut b, gate) = gated_process(dir.path(), config);
    let metrics = runtime(&b).metrics.clone();

    gate.hold();
    let (rx, _) = submit(&mut b, &reader_prompt, 8);
    assert_eq!(b.external_prefix_parked(), 1);
    gate.wait_blocked();
    // The store stays stuck past the deadline; the request must not.
    let result = finish(&mut b, &rx).expect("the request prefills cold");
    assert_eq!(metrics.fallbacks(FallbackReason::Timeout), 1);
    assert_eq!(result.cached_tokens, 0, "nothing was attached");
    assert_eq!(
        b.prefill_forward_lengths.iter().sum::<usize>(),
        reader_prompt.len()
    );
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &result);

    // A second request with the same sequence slot available must not pick
    // up the first one's bytes when they finally arrive.
    gate.release();
    assert!(runtime(&b).worker.drain(WAIT));
    tick_until(&mut b, "the late completion is dropped", |b| {
        runtime(b).worker.pending_reads() == 0 && idle(b)
    });
    assert_eq!(loaded(&metrics.late_completions_total), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_baseline(&mut b);
}

#[test]
fn a_reservation_given_up_to_decode_leaves_the_request_on_its_local_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let (mut b, gate) = gated_process(dir.path(), tier_config(dir.path()));
    let metrics = runtime(&b).metrics.clone();

    gate.hold();
    let (rx, _) = submit(&mut b, &reader_prompt, 8);
    gate.wait_blocked();
    let reserved = b.external_prefix_reserved_blocks();
    assert!(reserved > 0);
    assert_eq!(
        PagedBlockReclaimer::reserved_blocks(&b),
        reserved,
        "the reservation is visible to every block-budget decision"
    );
    // What the reclaim loop does for a decode row short of blocks.
    assert!(PagedBlockReclaimer::cancel_pending_restore(&mut b));
    assert!(!PagedBlockReclaimer::cancel_pending_restore(&mut b));
    assert_eq!(b.external_prefix_reserved_blocks(), 0);
    assert_eq!(metrics.fallbacks(FallbackReason::CapacityLost), 1);
    assert_eq!(b.prefill_queue.len(), 1, "queued on its local boundary");

    gate.release();
    let result = finish(&mut b, &rx).unwrap();
    assert_eq!(result.cached_tokens, 0);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &result);
    assert!(runtime(&b).worker.drain(WAIT));
    tick_until(&mut b, "the late completion is dropped", |b| {
        runtime(b).worker.pending_reads() == 0 && idle(b)
    });
    assert_baseline(&mut b);
}

#[test]
fn a_restore_the_pool_cannot_hold_is_not_started() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    // A budget of one block per layer: no room for the two chunks the store
    // offers. A short first request creates the pool the budget applies to.
    let mut b = process(dir.path()).with_paged_block_budget(Some(2));
    let metrics = runtime(&b).metrics.clone();
    run(&mut b, &tokens(20, 9), 1);
    assert_eq!(loaded(&metrics.lookups_total), 0, "too short for a chunk");
    let (_rx, _) = submit(&mut b, &reader_prompt, 2);
    assert_eq!(b.external_prefix_parked(), 0, "no capacity, no read");
    assert_eq!(metrics.fallbacks(FallbackReason::NoCapacity), 1);
    assert_eq!(loaded(&metrics.lookups_total), 0);
    assert_eq!(b.external_prefix_reserved_blocks(), 0);
}

#[test]
fn corruption_and_a_missing_middle_chunk_end_the_attached_prefix() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    // Three chunks, so the middle one can go missing.
    let mut writer_prompt = tokens(3 * CHUNK, 1);
    writer_prompt.extend(tokens(5, 2));
    let mut reader_prompt = writer_prompt[..3 * CHUNK].to_vec();
    reader_prompt.extend(tokens(7, 3));
    let specs = {
        let mut a = process(dir.path());
        run(&mut a, &writer_prompt, 2);
        settle(&a);
        assert_eq!(published(&a), 3);
        runtime(&a)
            .chain(
                &super::super::super::scheduler_model_owned_cache_tests::cache_ctx(),
                &writer_prompt,
                3,
            )
            .unwrap()
    };
    let chunk_dir = |index: usize| {
        let name: String = specs[index]
            .key()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        dir.path()
            .join("v1")
            .join("chunks")
            .join(&name[..2])
            .join(name)
    };
    let (control, _) = cold(&reader_prompt, 8);

    // The middle chunk's manifest is gone: coverage stops before the hole and
    // the third chunk is never attached past it.
    std::fs::remove_file(chunk_dir(1).join("manifest.xpm")).unwrap();
    let mut b = process(dir.path());
    let result = run(&mut b, &reader_prompt, 8);
    let last = runtime(&b).metrics.last_frontiers();
    assert_eq!(
        (last.manifest, last.verified, last.attached),
        (CHUNK, CHUNK, CHUNK)
    );
    assert_eq!(result.cached_tokens, CHUNK);
    assert_parity(&control, &result);
    assert_baseline(&mut b);

    // A flipped byte in a shard of the first chunk: the checksum refuses it
    // and nothing is attached.
    let shard = shard_files(dir.path())
        .into_iter()
        .find(|p| p.starts_with(chunk_dir(0)))
        .expect("chunk 0 has shards");
    let mut bytes = std::fs::read(&shard).unwrap();
    *bytes.last_mut().unwrap() ^= 0x40;
    std::fs::write(&shard, &bytes).unwrap();
    let mut c = process(dir.path());
    let result = run(&mut c, &reader_prompt, 8);
    let metrics = runtime(&c).metrics.clone();
    assert_eq!(metrics.fallbacks(FallbackReason::Corrupt), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_eq!(result.cached_tokens, 0);
    assert_eq!(metrics.last_frontiers().verified, 0);
    assert_parity(&control, &result);
    assert_baseline(&mut c);

    // A shard truncated by one byte (a corrupted length) is refused the same
    // way.
    std::fs::write(&shard, &bytes[..bytes.len() - 1]).unwrap();
    let mut d = process(dir.path());
    let result = run(&mut d, &reader_prompt, 8);
    assert_eq!(runtime(&d).metrics.fallbacks(FallbackReason::Corrupt), 1);
    assert_eq!(result.cached_tokens, 0);
    assert_parity(&control, &result);
    assert_baseline(&mut d);
}

#[test]
fn an_exhausted_disk_quota_drops_the_write_and_serving_continues() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    // Too small for a single chunk.
    let config = ExternalPrefixConfig {
        quota_bytes: 1024,
        ..tier_config(dir.path())
    };
    let mut a = process_with(config, identity("ns"));
    let first = run(&mut a, &writer_prompt, 4);
    settle(&a);
    let metrics = runtime(&a).metrics.clone();
    assert_eq!(published(&a), 0);
    assert!(metrics.publish_dropped(PublishDrop::Quota) >= 1);
    assert_eq!(temp_files(dir.path()), 0, "nothing half-written remains");
    assert!(shard_files(dir.path()).is_empty());
    // Serving is unaffected, and the next request still reuses locally.
    let (control, _) = cold(&writer_prompt, 4);
    assert_parity(&control, &first);
    let second = run(&mut a, &reader_prompt, 4);
    assert!(second.cached_tokens >= CHUNK, "local reuse still works");
    assert_baseline(&mut a);
}

#[test]
fn full_staging_and_a_full_write_queue_drop_optional_writes() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, _) = prompt_pair(2 * CHUNK);
    // Staging smaller than one chunk: the copy is never made.
    let config = ExternalPrefixConfig {
        staging_bytes: 64,
        ..tier_config(dir.path())
    };
    let mut a = process_with(config, identity("ns"));
    run(&mut a, &writer_prompt, 2);
    let metrics = runtime(&a).metrics.clone();
    assert_eq!(metrics.publish_dropped(PublishDrop::StagingFull), 1);
    assert_eq!(published(&a), 0);
    assert_baseline(&mut a);
    drop(a);

    // A write queue of one behind a stuck store: the second chunk is dropped
    // at the boundary instead of waiting.
    let config = ExternalPrefixConfig {
        max_pending_writes: 1,
        ..tier_config(dir.path())
    };
    let (mut b, gate) = gated_process(dir.path(), config);
    gate.hold();
    run(&mut b, &writer_prompt, 2);
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(metrics.publish_dropped(PublishDrop::WriteBackpressure), 1);
    assert_eq!(
        loaded(&metrics.source_pins),
        0,
        "pins never outlive the copy"
    );
    gate.release();
    settle(&b);
    assert_eq!(published(&b), 1, "the chunk that was queued commits");
    assert_baseline(&mut b);
}

#[test]
fn a_crash_between_object_write_and_manifest_commit_is_invisible_to_the_next_process() {
    use crate::distributed::external_prefix::adapter::PrefixAdapter;
    use crate::distributed::external_prefix::codec::{encode_manifest, encode_shard};
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = tempfile::tempdir().unwrap();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    // Derive the first chunk's real key, then write its objects and die
    // before the manifest commit.
    let specs = {
        let a = process(dir.path());
        runtime(&a)
            .chain(
                &super::super::super::scheduler_model_owned_cache_tests::cache_ctx(),
                &writer_prompt,
                1,
            )
            .unwrap()
    };
    {
        let (mut crashed, _) = FsAdapter::open(dir.path(), FsLimits::default()).unwrap();
        let spec = &specs[0];
        let payload = vec![0u8; spec.payload_bytes()];
        let (digests, shards): (Vec<_>, Vec<_>) = (0..spec.shard_count())
            .map(|i| encode_shard(spec, i, &payload).unwrap())
            .unzip();
        let writer = crashed
            .begin(
                spec.clone(),
                encode_manifest(spec, &digests).unwrap().into(),
                60,
            )
            .unwrap();
        for (i, shard) in shards.into_iter().enumerate() {
            crashed.write(writer, i, shard.into()).unwrap();
        }
        // No commit, no release: the process is gone.
    }
    assert!(!shard_files(dir.path()).is_empty(), "objects were written");

    // The restarted process sees no hit, serves cold, and then publishes the
    // chunk properly over the abandoned generation.
    let mut b = process(dir.path());
    let result = run(&mut b, &reader_prompt, 8);
    let metrics = runtime(&b).metrics.clone();
    assert_eq!(
        result.cached_tokens, 0,
        "a partial generation is never a hit"
    );
    assert_eq!(metrics.fallbacks(FallbackReason::Miss), 1);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &result);
    settle(&b);
    assert_eq!(published(&b), 2);
    assert_eq!(temp_files(dir.path()), 0);
    assert_baseline(&mut b);
    drop(b);

    // And a third process restores what the second one committed.
    let mut c = process(dir.path());
    let result = run(&mut c, &reader_prompt, 8);
    assert_eq!(result.cached_tokens, 2 * CHUNK);
    assert_parity(&control, &result);
    assert_baseline(&mut c);
}
