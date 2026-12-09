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

//! The asynchronous boundary between the serving scheduler and an external
//! prefix store (issue #3699, ADR 0011).
//!
//! One thread owns the boxed [`PrefixAdapter`] and performs every lookup,
//! fetch, checksum, encode and commit. The scheduler only ever does three
//! non-blocking things here: submit a restore, submit a publication whose
//! bytes host staging already owns, and take finished restores. Nothing in
//! this module touches a KV pool or a device buffer.
//!
//! Bounds: restores in flight, queued publications and staged host bytes are
//! all capped. A restore past its deadline or cancelled is abandoned between
//! shards. A publication that does not fit is dropped and counted; it is
//! always optional. Restores run before publications.
//!
//! Every restore carries the caller's request generation and comes back with
//! it, so a completion whose request is gone is recognizable and dropped; its
//! staging lease is released when the completion is dropped.
//!
//! This is the hook the manager adapters plug into: #3700 (LMCache) and #3701
//! (Mooncake Store) hand their own [`PrefixAdapter`] to [`PrefixWorker::spawn`]
//! and nothing on the scheduler side changes.

use super::adapter::{PrefixAdapter, StoreError};
use super::codec::{ChunkSpec, Digest, encode_manifest, encode_shard};
use super::metrics::{ExternalPrefixMetrics, PublishDrop};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Chunk keys remembered as stored, so a turn does not copy the same prefix
/// to staging again.
const KNOWN_KEYS: usize = 16384;
/// How long a remembered key is trusted before it is offered to the store
/// again (the store may have evicted it).
const KNOWN_KEY_AGE: Duration = Duration::from_secs(600);
/// How long shutdown waits for queued publications.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerLimits {
    pub max_pending_reads: usize,
    pub max_pending_writes: usize,
    pub staging_bytes: usize,
    /// Reader and writer lease, in adapter ticks.
    pub lease_ticks: u64,
}

/// Host staging budget shared by reads and writes.
#[derive(Debug)]
pub struct Staging {
    used: AtomicUsize,
    limit: usize,
    metrics: Arc<ExternalPrefixMetrics>,
}

/// Bytes charged to [`Staging`], returned when dropped.
#[derive(Debug)]
pub struct StagingLease {
    staging: Arc<Staging>,
    bytes: usize,
}

impl Staging {
    fn new(limit: usize, metrics: Arc<ExternalPrefixMetrics>) -> Arc<Self> {
        Arc::new(Self {
            used: AtomicUsize::new(0),
            limit,
            metrics,
        })
    }

    pub fn used(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }

    fn publish(&self) {
        self.metrics
            .staging_bytes
            .store(self.used() as u64, Ordering::Relaxed);
    }

    /// Charge `bytes`, or `None` when the budget cannot hold them.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<StagingLease> {
        self.used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|total| *total <= self.limit)
            })
            .ok()?;
        self.publish();
        Some(StagingLease {
            staging: Arc::clone(self),
            bytes,
        })
    }
}

impl StagingLease {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    fn grow(&mut self, bytes: usize) -> bool {
        match self.staging.try_reserve(bytes) {
            Some(extra) => {
                self.bytes += extra.bytes;
                std::mem::forget(extra);
                true
            }
            None => false,
        }
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        self.staging.used.fetch_sub(self.bytes, Ordering::Relaxed);
        self.staging.publish();
    }
}

/// A restore the scheduler asks for.
pub struct RestoreRequest {
    /// The caller's request generation, echoed in the completion.
    pub generation: u64,
    /// Candidate chunks in token order from the root.
    pub chain: Vec<ChunkSpec>,
    /// First chunk whose bytes are wanted; earlier ones are already local and
    /// only their manifests are checked for contiguity.
    pub first_chunk: usize,
    pub deadline: Instant,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestoreStatus {
    /// At least one wanted chunk is staged and verified.
    Ready,
    /// The store covers nothing past `first_chunk`.
    Miss,
    Cancelled,
    Expired,
    StagingFull,
    /// A shard failed verification or vanished after the lookup.
    Corrupt,
    StoreError,
}

/// One verified chunk: a dense payload per layer, envelope removed.
pub struct StagedChunk {
    pub index: usize,
    pub shards: Vec<Box<[u8]>>,
}

pub struct RestoreCompletion {
    pub generation: u64,
    pub status: RestoreStatus,
    /// Contiguous chunks from the root the store's manifests cover.
    pub manifest_chunks: usize,
    /// Verified chunks, starting at the request's `first_chunk`.
    pub chunks: Vec<StagedChunk>,
    /// Staging charged for `chunks`; dropping the completion returns it.
    pub lease: Option<StagingLease>,
}

/// A publication. Staging already owns `shards`; no pool block is pinned.
pub struct PublishRequest {
    pub spec: ChunkSpec,
    /// One dense payload per layer.
    pub shards: Vec<Box<[u8]>>,
    pub lease: StagingLease,
}

#[derive(Default)]
struct Queues {
    reads: VecDeque<RestoreRequest>,
    writes: VecDeque<PublishRequest>,
    done: VecDeque<RestoreCompletion>,
    known: HashMap<Digest, Instant>,
    /// A restore / a publication is being processed right now.
    reading: bool,
    writing: bool,
    stop: bool,
}

struct Shared {
    queues: Mutex<Queues>,
    wake: Condvar,
    idle: Condvar,
    limits: WorkerLimits,
    staging: Arc<Staging>,
    metrics: Arc<ExternalPrefixMetrics>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queues> {
        // A panic while holding the lock leaves plain queues behind, which
        // stay consistent, so keep serving.
        self.queues.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn publish_gauges(&self, queues: &Queues) {
        let reads = queues.reads.len() + queues.done.len() + usize::from(queues.reading);
        let writes = queues.writes.len() + usize::from(queues.writing);
        self.metrics
            .pending_reads
            .store(reads as u64, Ordering::Relaxed);
        self.metrics
            .pending_writes
            .store(writes as u64, Ordering::Relaxed);
    }
}

/// Handle to the I/O thread. Cheap to share; every method is non-blocking
/// except [`Self::drain`] and drop.
pub struct PrefixWorker {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl PrefixWorker {
    /// Start the I/O thread over `adapter`.
    pub fn spawn(
        adapter: Box<dyn PrefixAdapter + Send>,
        limits: WorkerLimits,
        metrics: Arc<ExternalPrefixMetrics>,
    ) -> std::io::Result<Arc<Self>> {
        let shared = Arc::new(Shared {
            queues: Mutex::new(Queues::default()),
            wake: Condvar::new(),
            idle: Condvar::new(),
            limits,
            staging: Staging::new(limits.staging_bytes, Arc::clone(&metrics)),
            metrics,
        });
        let thread = std::thread::Builder::new()
            .name("mlxcel-external-prefix".to_string())
            .spawn({
                let shared = Arc::clone(&shared);
                move || run(adapter, &shared)
            })?;
        Ok(Arc::new(Self {
            shared,
            thread: Mutex::new(Some(thread)),
        }))
    }

    pub fn staging(&self) -> &Arc<Staging> {
        &self.shared.staging
    }

    /// Restores submitted and not yet taken back.
    pub fn pending_reads(&self) -> usize {
        let queues = self.shared.lock();
        queues.reads.len() + queues.done.len() + usize::from(queues.reading)
    }

    /// Publications queued or being written.
    pub fn pending_writes(&self) -> usize {
        let queues = self.shared.lock();
        queues.writes.len() + usize::from(queues.writing)
    }

    /// Whether `key` is remembered as stored.
    pub fn is_known(&self, key: &Digest) -> bool {
        self.shared
            .lock()
            .known
            .get(key)
            .is_some_and(|at| at.elapsed() < KNOWN_KEY_AGE)
    }

    /// Queue a restore. Returns it back when too many are already in flight.
    pub fn submit_restore(&self, request: RestoreRequest) -> Result<(), RestoreRequest> {
        let mut queues = self.shared.lock();
        let in_flight = queues.reads.len() + queues.done.len() + usize::from(queues.reading);
        if queues.stop || in_flight >= self.shared.limits.max_pending_reads {
            return Err(request);
        }
        queues.reads.push_back(request);
        self.shared.publish_gauges(&queues);
        self.shared.wake.notify_one();
        Ok(())
    }

    /// Queue a publication, or drop it (counted) when the queue is full.
    pub fn submit_publish(&self, request: PublishRequest) -> bool {
        let mut queues = self.shared.lock();
        if queues.stop || queues.writes.len() >= self.shared.limits.max_pending_writes {
            let reason = if queues.stop {
                PublishDrop::Shutdown
            } else {
                PublishDrop::WriteBackpressure
            };
            self.shared.metrics.record_publish_drop(reason);
            return false;
        }
        queues.writes.push_back(request);
        self.shared.publish_gauges(&queues);
        self.shared.wake.notify_one();
        true
    }

    /// Take every finished restore. Never blocks on I/O.
    pub fn take_completions(&self) -> Vec<RestoreCompletion> {
        let mut queues = self.shared.lock();
        if queues.done.is_empty() {
            return Vec::new();
        }
        let done = queues.done.drain(..).collect();
        self.shared.publish_gauges(&queues);
        done
    }

    /// Block until every queued job has run, or `timeout` passes. Returns
    /// whether the queues emptied. For shutdown and tests only.
    pub fn drain(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut queues = self.shared.lock();
        while queues.reading
            || queues.writing
            || !queues.reads.is_empty()
            || !queues.writes.is_empty()
        {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            queues = self
                .shared
                .idle
                .wait_timeout(queues, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }

    /// Stop accepting work, cancel queued restores, give queued publications
    /// a bounded time to commit, and join the thread. Idempotent.
    pub fn shutdown(&self) {
        {
            let mut queues = self.shared.lock();
            queues.stop = true;
            for read in queues.reads.drain(..) {
                read.cancel.store(true, Ordering::Relaxed);
            }
            self.shared.wake.notify_all();
        }
        let drained = self.drain(DRAIN_TIMEOUT);
        {
            let mut queues = self.shared.lock();
            for _ in queues.writes.drain(..) {
                self.shared
                    .metrics
                    .record_publish_drop(PublishDrop::Shutdown);
            }
            self.shared.publish_gauges(&queues);
            self.shared.wake.notify_all();
        }
        let thread = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        // A store that never answers must not hold the process at exit: the
        // thread is joined only when it is known to be idle, and otherwise
        // left to finish (or not) on its own. It owns everything it touches.
        if let Some(thread) = thread
            && drained
        {
            let _ = thread.join();
        }
    }
}

impl Drop for PrefixWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

enum Job {
    Read(RestoreRequest),
    Write(PublishRequest),
}

fn run(mut adapter: Box<dyn PrefixAdapter + Send>, shared: &Shared) {
    loop {
        let job = {
            let mut queues = shared.lock();
            loop {
                if let Some(read) = queues.reads.pop_front() {
                    break Job::Read(read);
                }
                if let Some(write) = queues.writes.pop_front() {
                    break Job::Write(write);
                }
                if queues.stop {
                    return;
                }
                queues = shared.wake.wait(queues).unwrap_or_else(|e| e.into_inner());
            }
        };
        {
            let mut queues = shared.lock();
            queues.reading = matches!(job, Job::Read(_));
            queues.writing = !queues.reading;
            shared.publish_gauges(&queues);
        }
        let done = match job {
            Job::Read(request) => Some(restore(adapter.as_mut(), shared, request)),
            Job::Write(request) => {
                publish(adapter.as_mut(), shared, request);
                None
            }
        };
        let mut queues = shared.lock();
        queues.reading = false;
        queues.writing = false;
        if let Some(done) = done {
            queues.done.push_back(done);
        }
        shared.publish_gauges(&queues);
        shared.idle.notify_all();
    }
}

fn remember(shared: &Shared, key: Digest) {
    let mut queues = shared.lock();
    if queues.known.len() >= KNOWN_KEYS {
        queues.known.retain(|_, at| at.elapsed() < KNOWN_KEY_AGE);
        if queues.known.len() >= KNOWN_KEYS {
            queues.known.clear();
        }
    }
    queues.known.insert(key, Instant::now());
}

fn restore(
    adapter: &mut dyn PrefixAdapter,
    shared: &Shared,
    request: RestoreRequest,
) -> RestoreCompletion {
    let mut done = RestoreCompletion {
        generation: request.generation,
        status: RestoreStatus::Miss,
        manifest_chunks: 0,
        chunks: Vec::new(),
        lease: None,
    };
    let interrupted = |request: &RestoreRequest| {
        if request.cancel.load(Ordering::Relaxed) {
            Some(RestoreStatus::Cancelled)
        } else if Instant::now() >= request.deadline {
            Some(RestoreStatus::Expired)
        } else {
            None
        }
    };
    if let Some(status) = interrupted(&request) {
        done.status = status;
        return done;
    }
    shared.metrics.lookups_total.fetch_add(1, Ordering::Relaxed);
    let coverage = match adapter.lookup(&request.chain, shared.limits.lease_ticks) {
        Ok(coverage) => coverage,
        Err(_) => {
            done.status = RestoreStatus::StoreError;
            return done;
        }
    };
    done.manifest_chunks = coverage.chunks;
    // Everything the lookup confirmed is stored; everything past it is not.
    {
        let mut queues = shared.lock();
        for spec in &request.chain[coverage.chunks.min(request.chain.len())..] {
            queues.known.remove(&spec.key());
        }
    }
    for spec in &request.chain[..coverage.chunks.min(request.chain.len())] {
        remember(shared, spec.key());
    }
    if coverage.chunks <= request.first_chunk {
        adapter.release(coverage.generation);
        return done;
    }
    shared
        .metrics
        .lookup_hits_total
        .fetch_add(1, Ordering::Relaxed);
    let mut lease: Option<StagingLease> = None;
    let mut stop = None;
    'chunks: for index in request.first_chunk..coverage.chunks {
        let spec = &request.chain[index];
        let mut shards = Vec::with_capacity(spec.shard_count());
        for shard in 0..spec.shard_count() {
            if let Some(status) = interrupted(&request) {
                // A cancelled or expired restore keeps nothing.
                done.chunks.clear();
                stop = Some(status);
                break 'chunks;
            }
            let bytes = spec.payload_bytes();
            let reserved = match lease.as_mut() {
                Some(lease) => lease.grow(bytes),
                None => {
                    lease = shared.staging.try_reserve(bytes);
                    lease.is_some()
                }
            };
            if !reserved {
                stop = Some(RestoreStatus::StagingFull);
                break 'chunks;
            }
            // The adapter verifies the envelope and checksum before lending
            // the payload; a size other than the layout's is refused here.
            match adapter.fetch(coverage.generation, index, shard, usize::MAX) {
                Ok(payload) if payload.len() == bytes => shards.push(payload),
                Ok(_) | Err(StoreError::Invalid) => {
                    stop = Some(RestoreStatus::Corrupt);
                    break 'chunks;
                }
                Err(_) => {
                    stop = Some(RestoreStatus::StoreError);
                    break 'chunks;
                }
            }
        }
        shared.metrics.bytes_read_total.fetch_add(
            (spec.payload_bytes() * spec.shard_count()) as u64,
            Ordering::Relaxed,
        );
        done.chunks.push(StagedChunk { index, shards });
    }
    adapter.release(coverage.generation);
    done.status = match stop {
        Some(status @ (RestoreStatus::Cancelled | RestoreStatus::Expired)) => status,
        // A failure past the first complete chunk still leaves a verified,
        // contiguous prefix to attach.
        _ if !done.chunks.is_empty() => RestoreStatus::Ready,
        Some(status) => status,
        None => RestoreStatus::Miss,
    };
    if done.chunks.is_empty() {
        drop(lease);
    } else {
        done.lease = lease;
    }
    done
}

fn publish(adapter: &mut dyn PrefixAdapter, shared: &Shared, request: PublishRequest) {
    let PublishRequest {
        spec,
        shards,
        lease,
    } = request;
    let key = spec.key();
    let known = shared
        .lock()
        .known
        .get(&key)
        .is_some_and(|at| at.elapsed() < KNOWN_KEY_AGE);
    if known {
        shared
            .metrics
            .publish_duplicates_total
            .fetch_add(1, Ordering::Relaxed);
        return;
    }
    let drop_with = |error: StoreError| {
        shared.metrics.record_publish_drop(match error {
            StoreError::Limit => PublishDrop::Quota,
            StoreError::Conflict => PublishDrop::Conflict,
            _ => PublishDrop::StoreError,
        });
    };
    if shards.len() != spec.shard_count() {
        drop_with(StoreError::Invalid);
        return;
    }
    // Checksums and envelopes are computed here, off the scheduler thread.
    let mut digests = Vec::with_capacity(shards.len());
    let mut objects = Vec::with_capacity(shards.len());
    for (index, payload) in shards.into_iter().enumerate() {
        match encode_shard(&spec, index, &payload) {
            Ok((digest, object)) => {
                digests.push(digest);
                objects.push(object.into_boxed_slice());
            }
            Err(_) => {
                drop_with(StoreError::Invalid);
                return;
            }
        }
    }
    let Ok(manifest) = encode_manifest(&spec, &digests) else {
        drop_with(StoreError::Invalid);
        return;
    };
    let mut written = manifest.len() as u64;
    let writer = match adapter.begin(spec, manifest.into(), shared.limits.lease_ticks) {
        Ok(writer) => writer,
        Err(error) => {
            drop_with(error);
            return;
        }
    };
    for (index, object) in objects.into_iter().enumerate() {
        written += object.len() as u64;
        if let Err(error) = adapter.write(writer, index, object) {
            adapter.cancel(writer);
            drop_with(error);
            return;
        }
    }
    match adapter.commit(writer) {
        Ok(()) => {
            shared
                .metrics
                .bytes_written_total
                .fetch_add(written, Ordering::Relaxed);
            shared
                .metrics
                .chunks_published_total
                .fetch_add(1, Ordering::Relaxed);
            remember(shared, key);
        }
        Err(error) => {
            adapter.cancel(writer);
            drop_with(error);
        }
    }
    drop(lease);
}

#[cfg(test)]
#[path = "worker_tests.rs"]
pub(crate) mod tests;
