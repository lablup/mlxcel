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

//! Bounds and fault injection at the worker boundary (issue #3699): a gated
//! adapter holds a fetch so cancellation, deadline expiry and eviction
//! between lookup and fetch are deterministic.

use super::super::adapter::{Capabilities, Coverage, Generation, MemoryAdapter};
use super::super::codec::tests::fixture_spec;
use super::super::metrics::PublishDrop;
use super::*;

const WAIT: Duration = Duration::from_secs(20);

/// Lets a test stop the worker inside the adapter and resume it.
#[derive(Default)]
pub(crate) struct Gate {
    state: Mutex<GateState>,
    changed: Condvar,
}

#[derive(Default)]
struct GateState {
    /// Calls that must block until released.
    hold: bool,
    /// A call is blocked right now.
    waiting: bool,
}

impl Gate {
    pub(crate) fn hold(&self) {
        self.state.lock().unwrap().hold = true;
    }

    pub(crate) fn release(&self) {
        self.state.lock().unwrap().hold = false;
        self.changed.notify_all();
    }

    /// Block here while the gate is held.
    fn pass(&self) {
        let mut state = self.state.lock().unwrap();
        while state.hold {
            state.waiting = true;
            self.changed.notify_all();
            state = self.changed.wait(state).unwrap();
        }
        state.waiting = false;
    }

    /// Wait until the worker is blocked at the gate.
    pub(crate) fn wait_blocked(&self) {
        let deadline = Instant::now() + WAIT;
        let mut state = self.state.lock().unwrap();
        while !state.waiting {
            let left = deadline
                .checked_duration_since(Instant::now())
                .expect("the worker never reached the gate");
            state = self.changed.wait_timeout(state, left).unwrap().0;
        }
    }
}

pub(crate) type AfterLookup<A> = Box<dyn FnMut(&mut A) + Send>;

/// A store whose fetches and writes pass a gate, with an optional mutation
/// applied right after each lookup (eviction between hit and fetch).
pub(crate) struct Gated<A> {
    pub(crate) inner: A,
    pub(crate) gate: Arc<Gate>,
    pub(crate) after_lookup: Option<AfterLookup<A>>,
}

impl<A: PrefixAdapter> PrefixAdapter for Gated<A> {
    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }
    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        let coverage = self.inner.lookup(chain, ttl);
        if let Some(hook) = self.after_lookup.as_mut() {
            hook(&mut self.inner);
        }
        coverage
    }
    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        self.gate.pass();
        self.inner.fetch(reader, chunk, shard, max_bytes)
    }
    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        self.gate.pass();
        self.inner.begin(spec, manifest, ttl)
    }
    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        self.inner.write(writer, index, bytes)
    }
    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        self.inner.commit(writer)
    }
    fn release(&mut self, handle: Generation) {
        self.inner.release(handle);
    }
}

struct Rig {
    worker: Arc<PrefixWorker>,
    gate: Arc<Gate>,
    metrics: Arc<ExternalPrefixMetrics>,
}

fn rig_with(limits: WorkerLimits, after_lookup: Option<AfterLookup<MemoryAdapter>>) -> Rig {
    let gate = Arc::new(Gate::default());
    let metrics = Arc::new(ExternalPrefixMetrics::default());
    let adapter = Gated {
        inner: MemoryAdapter::default(),
        gate: Arc::clone(&gate),
        after_lookup,
    };
    let worker = PrefixWorker::spawn(Box::new(adapter), limits, Arc::clone(&metrics)).unwrap();
    Rig {
        worker,
        gate,
        metrics,
    }
}

fn limits() -> WorkerLimits {
    WorkerLimits {
        max_pending_reads: 4,
        max_pending_writes: 4,
        staging_bytes: 1 << 20,
        lease_ticks: 60,
    }
}

fn rig() -> Rig {
    rig_with(limits(), None)
}

fn chain() -> Vec<ChunkSpec> {
    let first = fixture_spec(None);
    let second = fixture_spec(Some(&first));
    let third = fixture_spec(Some(&second));
    vec![first, second, third]
}

fn payloads(spec: &ChunkSpec, value: u8) -> Vec<Box<[u8]>> {
    (0..spec.shard_count())
        .map(|_| vec![value; spec.payload_bytes()].into_boxed_slice())
        .collect()
}

fn publish(rig: &Rig, spec: &ChunkSpec, value: u8) -> bool {
    let bytes = spec.payload_bytes() * spec.shard_count();
    let lease = rig.worker.staging().try_reserve(bytes).expect("staging");
    rig.worker.submit_publish(PublishRequest {
        spec: spec.clone(),
        shards: payloads(spec, value),
        lease,
    })
}

fn request(chain: &[ChunkSpec], generation: u64, first_chunk: usize) -> RestoreRequest {
    RestoreRequest {
        generation,
        chain: chain.to_vec(),
        first_chunk,
        deadline: Instant::now() + WAIT,
        cancel: Arc::new(AtomicBool::new(false)),
    }
}

/// Wait for exactly one completion.
fn completion(rig: &Rig) -> RestoreCompletion {
    let deadline = Instant::now() + WAIT;
    loop {
        let mut done = rig.worker.take_completions();
        if let Some(first) = done.pop() {
            assert!(done.is_empty(), "one restore, one completion");
            return first;
        }
        assert!(Instant::now() < deadline, "the restore never completed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn at_rest(rig: &Rig) {
    assert!(rig.worker.drain(WAIT));
    assert_eq!(
        rig.worker.staging().used(),
        0,
        "staging returns to baseline"
    );
    assert_eq!(rig.worker.pending_reads(), 0);
    assert_eq!(rig.worker.pending_writes(), 0);
}

#[test]
fn a_published_chain_restores_with_its_generation_tag() {
    let rig = rig();
    let chain = chain();
    assert!(publish(&rig, &chain[0], 11));
    assert!(publish(&rig, &chain[1], 12));
    assert!(rig.worker.drain(WAIT));
    assert_eq!(
        rig.metrics.chunks_published_total.load(Ordering::Relaxed),
        2
    );
    assert_eq!(rig.worker.staging().used(), 0, "writes released staging");
    assert!(rig.worker.is_known(&chain[0].key()));
    assert!(!rig.worker.is_known(&chain[2].key()));

    rig.worker
        .submit_restore(request(&chain, 77, 0))
        .ok()
        .unwrap();
    let done = completion(&rig);
    assert_eq!(done.generation, 77);
    assert_eq!(done.status, RestoreStatus::Ready);
    assert_eq!(done.manifest_chunks, 2, "chunk 2 was never published");
    assert_eq!(done.chunks.len(), 2);
    for (chunk, value) in done.chunks.iter().zip([11u8, 12]) {
        for shard in &chunk.shards {
            assert_eq!(&**shard, vec![value; chain[0].payload_bytes()]);
        }
    }
    let staged = 2 * chain[0].payload_bytes() * chain[0].shard_count();
    assert_eq!(done.lease.as_ref().map(StagingLease::bytes), Some(staged));
    assert_eq!(rig.worker.staging().used(), staged);
    drop(done);
    at_rest(&rig);

    // Only the wanted chunks are fetched: a restore that already holds chunk
    // 0 locally stages chunk 1 alone.
    rig.worker
        .submit_restore(request(&chain, 78, 1))
        .ok()
        .unwrap();
    let done = completion(&rig);
    assert_eq!((done.manifest_chunks, done.chunks.len()), (2, 1));
    assert_eq!(done.chunks[0].index, 1);
    // And a restore whose local hit already covers the store is a miss.
    drop(done);
    rig.worker
        .submit_restore(request(&chain, 79, 2))
        .ok()
        .unwrap();
    let done = completion(&rig);
    assert_eq!(done.status, RestoreStatus::Miss);
    assert!(done.chunks.is_empty() && done.lease.is_none());
    at_rest(&rig);
}

#[test]
fn a_republished_chunk_is_skipped_without_touching_the_store() {
    let rig = rig();
    let chain = chain();
    assert!(publish(&rig, &chain[0], 1));
    assert!(publish(&rig, &chain[0], 1));
    at_rest(&rig);
    assert_eq!(
        rig.metrics.chunks_published_total.load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        rig.metrics.publish_duplicates_total.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn optional_writes_are_dropped_when_the_queue_is_full() {
    let rig = rig_with(
        WorkerLimits {
            max_pending_writes: 1,
            ..limits()
        },
        None,
    );
    let chain = chain();
    rig.gate.hold();
    assert!(publish(&rig, &chain[0], 1));
    // The worker is now stuck inside the first write; one more queues, the
    // next is dropped without blocking the caller.
    rig.gate.wait_blocked();
    assert!(publish(&rig, &chain[1], 2));
    assert!(!publish(&rig, &chain[2], 3));
    assert_eq!(
        rig.metrics.publish_dropped(PublishDrop::WriteBackpressure),
        1
    );
    rig.gate.release();
    at_rest(&rig);
    assert_eq!(
        rig.metrics.chunks_published_total.load(Ordering::Relaxed),
        2
    );
}

#[test]
fn writes_that_exceed_staging_cannot_be_submitted() {
    let rig = rig_with(
        WorkerLimits {
            staging_bytes: 8,
            ..limits()
        },
        None,
    );
    let staging = rig.worker.staging();
    let held = staging.try_reserve(8).unwrap();
    assert!(staging.try_reserve(1).is_none());
    drop(held);
    assert!(staging.try_reserve(8).is_some());
    assert_eq!(staging.used(), 0);
}

#[test]
fn restores_in_flight_are_bounded() {
    let rig = rig_with(
        WorkerLimits {
            max_pending_reads: 2,
            ..limits()
        },
        None,
    );
    let chain = chain();
    assert!(publish(&rig, &chain[0], 1));
    assert!(rig.worker.drain(WAIT));
    rig.gate.hold();
    rig.worker
        .submit_restore(request(&chain, 1, 0))
        .ok()
        .unwrap();
    rig.gate.wait_blocked();
    rig.worker
        .submit_restore(request(&chain, 2, 0))
        .ok()
        .unwrap();
    let refused = rig.worker.submit_restore(request(&chain, 3, 0));
    assert_eq!(refused.err().map(|r| r.generation), Some(3));
    rig.gate.release();
    assert!(rig.worker.drain(WAIT));
    // Finished restores still count until the scheduler takes them.
    assert_eq!(rig.worker.pending_reads(), 2);
    let done = rig.worker.take_completions();
    assert_eq!(done.len(), 2);
    drop(done);
    at_rest(&rig);
}

#[test]
fn a_restore_cancelled_mid_fetch_keeps_nothing() {
    let rig = rig();
    let chain = chain();
    assert!(publish(&rig, &chain[0], 1));
    assert!(publish(&rig, &chain[1], 2));
    assert!(rig.worker.drain(WAIT));
    rig.gate.hold();
    let restore = request(&chain, 5, 0);
    let cancel = Arc::clone(&restore.cancel);
    rig.worker.submit_restore(restore).ok().unwrap();
    rig.gate.wait_blocked();
    cancel.store(true, Ordering::Relaxed);
    rig.gate.release();
    let done = completion(&rig);
    assert_eq!(done.status, RestoreStatus::Cancelled);
    assert!(done.chunks.is_empty() && done.lease.is_none());
    at_rest(&rig);
}

#[test]
fn a_restore_past_its_deadline_mid_fetch_keeps_nothing() {
    let rig = rig();
    let chain = chain();
    assert!(publish(&rig, &chain[0], 1));
    assert!(rig.worker.drain(WAIT));
    rig.gate.hold();
    let mut restore = request(&chain, 6, 0);
    restore.deadline = Instant::now() + Duration::from_millis(30);
    let deadline = restore.deadline;
    rig.worker.submit_restore(restore).ok().unwrap();
    rig.gate.wait_blocked();
    std::thread::sleep(deadline.saturating_duration_since(Instant::now()));
    rig.gate.release();
    let done = completion(&rig);
    // The fetch in flight when the deadline passed completes; the check
    // before the next shard abandons the restore.
    assert_eq!(done.status, RestoreStatus::Expired);
    assert!(done.chunks.is_empty() && done.lease.is_none());
    at_rest(&rig);
}

#[test]
fn a_chunk_evicted_between_lookup_and_fetch_ends_the_verified_prefix() {
    let chain = chain();
    let victim = chain[1].key();
    let rig = rig_with(
        limits(),
        Some(Box::new(move |store: &mut MemoryAdapter| {
            store.evict(&victim)
        })),
    );
    for (spec, value) in chain.iter().zip([1u8, 2, 3]) {
        assert!(publish(&rig, spec, value));
    }
    assert!(rig.worker.drain(WAIT));
    rig.worker
        .submit_restore(request(&chain, 9, 0))
        .ok()
        .unwrap();
    let done = completion(&rig);
    // The lookup saw three chunks; chunk 1 was gone by the fetch, so only the
    // contiguous verified chunk 0 is offered and chunk 2 is never read.
    assert_eq!(done.manifest_chunks, 3);
    assert_eq!(done.status, RestoreStatus::Ready);
    assert_eq!(done.chunks.len(), 1);
    assert_eq!(done.chunks[0].index, 0);
    drop(done);
    at_rest(&rig);
}

#[test]
fn full_read_staging_truncates_to_the_chunks_that_fit() {
    let chain = chain();
    let per_chunk = chain[0].payload_bytes() * chain[0].shard_count();
    let rig = rig_with(
        WorkerLimits {
            staging_bytes: per_chunk + 1,
            ..limits()
        },
        None,
    );
    assert!(publish(&rig, &chain[0], 1));
    assert!(rig.worker.drain(WAIT));
    assert!(publish(&rig, &chain[1], 2));
    assert!(rig.worker.drain(WAIT));
    rig.worker
        .submit_restore(request(&chain, 10, 0))
        .ok()
        .unwrap();
    let done = completion(&rig);
    assert_eq!(done.status, RestoreStatus::Ready);
    assert_eq!((done.manifest_chunks, done.chunks.len()), (2, 1));
    drop(done);
    // With no room at all the restore reports why.
    let held = rig.worker.staging().try_reserve(per_chunk).unwrap();
    rig.worker
        .submit_restore(request(&chain, 11, 0))
        .ok()
        .unwrap();
    let done = completion(&rig);
    assert_eq!(done.status, RestoreStatus::StagingFull);
    drop((done, held));
    at_rest(&rig);
}

#[test]
fn a_store_that_refuses_the_bytes_drops_the_write() {
    let rig = rig();
    let chain = chain();
    // A payload of the wrong size cannot be encoded for this layout.
    let lease = rig.worker.staging().try_reserve(4).unwrap();
    assert!(rig.worker.submit_publish(PublishRequest {
        spec: chain[0].clone(),
        shards: vec![vec![0u8; 1].into(); chain[0].shard_count()],
        lease,
    }));
    at_rest(&rig);
    assert_eq!(rig.metrics.publish_dropped(PublishDrop::StoreError), 1);
    assert_eq!(
        rig.metrics.chunks_published_total.load(Ordering::Relaxed),
        0
    );
}

#[test]
fn shutdown_commits_queued_writes_and_refuses_new_work() {
    let rig = rig();
    let chain = chain();
    assert!(publish(&rig, &chain[0], 1));
    assert!(publish(&rig, &chain[1], 2));
    rig.worker.shutdown();
    assert_eq!(
        rig.metrics.chunks_published_total.load(Ordering::Relaxed),
        2,
        "a graceful shutdown drains the bounded write queue"
    );
    assert!(!publish(&rig, &chain[2], 3));
    assert_eq!(rig.metrics.publish_dropped(PublishDrop::Shutdown), 1);
    assert!(rig.worker.submit_restore(request(&chain, 1, 0)).is_err());
    assert_eq!(rig.worker.staging().used(), 0);
    rig.worker.shutdown();
}
