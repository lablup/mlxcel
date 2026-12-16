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

//! The two jobs the external prefix worker thread runs (issue #3699): one
//! restore (lookup, bounded fetch into staging, verification) and one
//! publication (checksum, encode, begin, write, commit). Both run with no
//! lock held and touch the store only through the adapter.

use super::super::adapter::{PrefixAdapter, StoreError};
use super::super::codec::{encode_manifest, encode_shard};
use super::super::metrics::PublishDrop;
use super::{
    KNOWN_KEY_AGE, PublishRequest, RestoreCompletion, RestoreRequest, RestoreStatus, Shared,
    StagedChunk, StagingLease, remember,
};
use std::sync::atomic::Ordering;
use std::time::Instant;

pub(super) fn restore(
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
    // An adapter cannot cover chunks it was not asked about; a count past the
    // chain is clamped, so a misbehaving store cannot index past it.
    let covered = coverage.chunks.min(request.chain.len());
    done.manifest_chunks = covered;
    // Everything the lookup confirmed is stored; everything past it is not.
    {
        let mut queues = shared.lock();
        for spec in &request.chain[covered..] {
            queues.known.remove(&spec.key());
        }
    }
    for spec in &request.chain[..covered] {
        remember(shared, spec.key());
    }
    if covered <= request.first_chunk {
        adapter.release(coverage.generation);
        return done;
    }
    shared
        .metrics
        .lookup_hits_total
        .fetch_add(1, Ordering::Relaxed);
    let mut lease: Option<StagingLease> = None;
    let mut stop = None;
    'chunks: for index in request.first_chunk..covered {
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
                    // Damaged bytes would otherwise fail every later request
                    // for this prefix: unpublish the chunk and forget it and
                    // its descendants, so the next donation writes it again.
                    adapter.discard(spec);
                    let mut queues = shared.lock();
                    for later in &request.chain[index..] {
                        queues.known.remove(&later.key());
                    }
                    drop(queues);
                    stop = Some(RestoreStatus::Corrupt);
                    break 'chunks;
                }
                Err(error) => {
                    // A manifest hit can outlive a shard. Let the next donation
                    // refill it without discarding a concurrent writer's data.
                    if error == StoreError::Miss {
                        shared.lock().known.remove(&spec.key());
                    }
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

pub(super) fn publish(adapter: &mut dyn PrefixAdapter, shared: &Shared, request: PublishRequest) {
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
            // A conflicting manifest means the store already holds this key
            // (another writer's bytes for it): remember it, or every later
            // donation would stage and rewrite the chunk only to conflict
            // again.
            if error == StoreError::Conflict {
                remember(shared, key);
            }
            drop_with(error);
        }
    }
    drop(lease);
}
