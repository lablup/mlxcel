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
use crate::distributed::external_prefix::worker::tests::{Gate, Gated};

/// Publish the writer prompt's two chunks from a process that then exits.
pub(super) fn publish_two_chunks(dir: &Path) -> (Vec<i32>, Vec<i32>) {
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    let mut a = process(dir);
    run(&mut a, &writer_prompt, 2);
    settle(&a);
    assert_eq!(published(&a), 2);
    (writer_prompt, reader_prompt)
}

/// A process whose store reads pass a gate the test controls.
pub(super) fn gated_process(
    dir: &Path,
    config: ExternalPrefixConfig,
) -> (BatchScheduler, Arc<Gate>) {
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
pub(super) fn temp_files(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("v1").join("tmp"))
        .unwrap()
        .count()
}

/// Every shard file of the tier, sorted by path.
pub(super) fn shard_files(dir: &Path) -> Vec<std::path::PathBuf> {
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
pub(super) fn tick_until(
    sched: &mut BatchScheduler,
    what: &str,
    done: impl Fn(&BatchScheduler) -> bool,
) {
    let deadline = Instant::now() + WAIT;
    while !done(sched) {
        tick(sched);
        assert!(Instant::now() < deadline, "never reached: {what}");
    }
}

#[test]
fn a_request_cancelled_during_its_restore_attaches_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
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
    let dir = crate::distributed::external_prefix::private_tempdir();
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
fn a_ready_restore_cancelled_before_the_poll_attaches_nothing() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let mut b = process(dir.path());
    let metrics = runtime(&b).metrics.clone();

    let (_rx, cancelled) = submit(&mut b, &reader_prompt, 4);
    assert_eq!(b.external_prefix_parked(), 1, "parked, not queued");
    assert!(b.external_prefix_reserved_blocks() > 0);
    // The read finishes in time and its completion waits for the scheduler.
    // Only a Ready completion still holds staging.
    assert!(runtime(&b).worker.drain(WAIT));
    assert_eq!(runtime(&b).worker.pending_reads(), 1);
    assert!(runtime(&b).worker.staging().used() > 0);

    // The client goes away before the scheduler takes the completion.
    cancelled.store(true, Ordering::Relaxed);
    tick(&mut b);
    assert_eq!(metrics.fallbacks(FallbackReason::Cancelled), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_eq!(loaded(&metrics.tokens_adopted_total), 0);
    let last = metrics.last_frontiers();
    assert_eq!((last.verified, last.attached), (2 * CHUNK, 0));
    // Its request was still parked, so the completion is not a late one.
    assert_eq!(loaded(&metrics.late_completions_total), 0);
    assert_eq!(runtime(&b).worker.pending_reads(), 0);
    assert!(idle(&b), "the cancelled request left the queue");
    assert_eq!(temp_files(dir.path()), 0);
    assert_baseline(&mut b);
}

#[test]
fn a_ready_restore_past_its_deadline_at_the_poll_prefills_cold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let mut b = process(dir.path());
    let metrics = runtime(&b).metrics.clone();

    let (rx, _) = submit(&mut b, &reader_prompt, 8);
    assert_eq!(b.external_prefix_parked(), 1, "parked, not queued");
    assert!(b.external_prefix_reserved_blocks() > 0);
    // The read finishes in time and its completion waits for the scheduler.
    // Only a Ready completion still holds staging.
    assert!(runtime(&b).worker.drain(WAIT));
    assert_eq!(runtime(&b).worker.pending_reads(), 1);
    assert!(runtime(&b).worker.staging().used() > 0);

    // The deadline passes before the scheduler takes the completion.
    b.external_prefix.as_mut().unwrap().parked[0].deadline = Instant::now();
    let result = finish(&mut b, &rx).expect("the request prefills cold");
    assert_eq!(metrics.fallbacks(FallbackReason::Timeout), 1);
    assert_eq!(loaded(&metrics.restores_total), 0);
    assert_eq!(loaded(&metrics.tokens_adopted_total), 0);
    let last = metrics.last_frontiers();
    assert_eq!((last.verified, last.attached), (2 * CHUNK, 0));
    assert_eq!(loaded(&metrics.late_completions_total), 0);
    assert_eq!(runtime(&b).worker.pending_reads(), 0);
    assert_eq!(result.cached_tokens, 0, "nothing was attached");
    assert_eq!(
        b.prefill_forward_lengths.iter().sum::<usize>(),
        reader_prompt.len()
    );
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &result);
    assert_baseline(&mut b);
}

#[test]
fn a_reservation_given_up_to_decode_leaves_the_request_on_its_local_boundary() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let (mut b, gate) = gated_process(dir.path(), tier_config(dir.path()));
    let metrics = runtime(&b).metrics.clone();

    gate.hold();
    let (rx, _) = submit(&mut b, &reader_prompt, 8);
    gate.wait_blocked();
    let reserved = b.external_prefix_reserved_blocks();
    assert!(reserved > 0);
    assert_eq!(
        PagedBlockReclaimer::reserved_blocks(&b).blocks,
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
fn a_prefix_evicted_under_pressure_is_restored_from_the_store() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (writer_prompt, reader_prompt) = prompt_pair(2 * CHUNK);
    let mut a = process(dir.path());
    let metrics = runtime(&a).metrics.clone();
    run(&mut a, &writer_prompt, 2);
    settle(&a);
    assert_eq!(published(&a), 2);
    let pool = |a: &BatchScheduler| {
        a.engine
            .pool()
            .paged_pool_ref()
            .map_or(0, |pool| pool.live_block_count())
    };
    assert!(pool(&a) > 0, "the local entry pins its blocks");

    // The ordinary reclaim step releases the cold local entry at once: no
    // store I/O, no waiting, and its blocks are back in the pool.
    assert!(PagedBlockReclaimer::evict_cold_prefix(&mut a));
    assert!(!PagedBlockReclaimer::evict_cold_prefix(&mut a));
    assert_eq!(pool(&a), 0, "eviction released every local block");

    // The published copy is still discoverable: the same process restores
    // the prefix it just evicted.
    let warm = run(&mut a, &reader_prompt, 8);
    let last = metrics.last_frontiers();
    assert_eq!((last.local_hit, last.attached), (0, 2 * CHUNK));
    assert_eq!(warm.cached_tokens, 2 * CHUNK);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &warm);
    assert_baseline(&mut a);
}

#[test]
fn two_requests_parked_at_once_each_attach_their_own_restore() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let mut other_prompt = reader_prompt[..2 * CHUNK].to_vec();
    other_prompt.extend(tokens(6, 5));
    let (mut b, gate) = gated_process(dir.path(), tier_config(dir.path()));
    let metrics = runtime(&b).metrics.clone();

    gate.hold();
    let (first, _) = submit(&mut b, &reader_prompt, 8);
    let one = b.external_prefix_reserved_blocks();
    let (second, _) = submit(&mut b, &other_prompt, 8);
    assert_eq!(b.external_prefix_parked(), 2);
    assert_eq!(b.external_prefix_reserved_blocks(), 2 * one);
    assert!(b.prefill_queue.is_empty());
    gate.wait_blocked();
    gate.release();

    let first = finish(&mut b, &first).unwrap();
    let second = finish(&mut b, &second).unwrap();
    assert_eq!(first.cached_tokens, 2 * CHUNK);
    assert_eq!(second.cached_tokens, 2 * CHUNK);
    assert_eq!(loaded(&metrics.restores_total), 2);
    assert_eq!(loaded(&metrics.late_completions_total), 0);
    let (control, _) = cold(&reader_prompt, 8);
    assert_parity(&control, &first);
    let (control, _) = cold(&other_prompt, 8);
    assert_parity(&control, &second);
    assert_baseline(&mut b);
}

#[test]
fn a_restore_the_pool_cannot_hold_is_not_started() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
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
fn a_parked_request_keeps_its_queue_slot_and_is_never_rejected_on_return() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let dir = crate::distributed::external_prefix::private_tempdir();
    let (_, reader_prompt) = publish_two_chunks(dir.path());
    let (mut b, gate) = gated_process(dir.path(), tier_config(dir.path()));
    let metrics = runtime(&b).metrics.clone();
    // One queue slot: the parked request holds it.
    b.prefill_queue = crate::server::batch::PrefillQueue::with_capacity(1);

    gate.hold();
    let (rx, _) = submit(&mut b, &reader_prompt, 8);
    assert_eq!(b.external_prefix_parked(), 1);
    gate.wait_blocked();
    // A new request finds the queue full: the parked one counts as queued.
    let (late, _) = submit(&mut b, &tokens(20, 9), 2);
    match late.try_recv() {
        Ok(GenerateEvent::Error(err)) => assert!(err.contains("queue full"), "{err}"),
        _ => panic!("expected a queue-full rejection"),
    }
    assert!(b.prefill_queue.is_empty());

    // Giving the reservation up returns the request to the queue it was
    // admitted to; it is served from its local boundary, never rejected.
    assert!(PagedBlockReclaimer::cancel_pending_restore(&mut b));
    assert_eq!(b.prefill_queue.len(), 1);
    gate.release();
    let result = finish(&mut b, &rx).expect("the parked request is served");
    assert_eq!(result.cached_tokens, 0);
    assert_eq!(metrics.fallbacks(FallbackReason::CapacityLost), 1);
    assert!(runtime(&b).worker.drain(WAIT));
    tick_until(&mut b, "the late completion is dropped", |b| {
        runtime(b).worker.pending_reads() == 0 && idle(b)
    });
    assert_baseline(&mut b);
}
