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

//! Synchronous worker-side contract. Submissions own their host staging; no
//! method borrows a device buffer, mutates a pool, or requires scheduler pins.
//! The fake uses explicit monotonic ticks to make lease races reproducible.
//!
//! This trait is the integration boundary for every external store. The
//! serving scheduler never calls it: [`super::worker`] owns one boxed adapter
//! on its own thread and is the only caller, so an implementation may block
//! on disk or network. The filesystem tier ([`super::fs_adapter`]) and
//! on disk or network. The filesystem tier ([`super::fs_adapter`]), optional
//! LMCache bridge (#3700), and Mooncake Store bridge (#3701) implement this
//! trait and are handed to [`super::worker::PrefixWorker::spawn`]; atomic
//! TP/PP group restore (#3703) composes several lookups behind the same
//! worker. `ttl` is in adapter ticks: seconds for both storage tiers.

use super::codec::{ChunkSpec, Digest, decode_shard, verify_manifest, verify_shard};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Generation(u64);

impl Generation {
    /// Allocate a process-unique handle; stale handles cannot alias another adapter.
    pub fn fresh() -> Result<Self, StoreError> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map(Self)
            .map_err(|_| StoreError::Limit)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    Limit,
    Inactive,
    Invalid,
    Incomplete,
    Conflict,
    Miss,
    /// The backend failed for a reason unrelated to the request (I/O error,
    /// disconnect). The caller degrades to local serving.
    Io,
}

#[derive(Debug, Clone, Copy)]
pub struct Capabilities {
    pub codec_version: u16,
    pub host_staging: bool,
    pub memory_tier: bool,
    pub fp16_little_endian: bool,
    pub tenant_scoped_keys: bool,
    /// Chunk alignment in units of the negotiated layout's logical blocks.
    pub alignment_blocks: usize,
    pub max_batch_chunks: usize,
    pub max_object_bytes: usize,
    pub max_generations: usize,
    /// Combined quota for retained manifest and shard bytes, staged or visible.
    pub capacity_bytes: usize,
}

impl Default for Capabilities {
    fn default() -> Self {
        Self {
            codec_version: 1,
            host_staging: true,
            memory_tier: true,
            fp16_little_endian: true,
            tenant_scoped_keys: true,
            alignment_blocks: 1,
            max_batch_chunks: 256,
            max_object_bytes: 16 << 20,
            max_generations: 64,
            capacity_bytes: 256 << 20,
        }
    }
}

#[derive(Debug)]
pub struct Coverage {
    pub chunks: usize,
    pub generation: Generation,
}

pub trait PrefixAdapter {
    fn capabilities(&self) -> Capabilities;
    /// `chain` is the candidate prefix in token order from the root. Stop at
    /// the first miss; a generation is not a guarantee against later eviction.
    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError>;
    /// Return the verified dense payload, without its envelope. The limit covers
    /// the entire stored object and is checked before copying.
    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError>;
    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError>;
    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError>;
    fn commit(&mut self, writer: Generation) -> Result<(), StoreError>;
    fn release(&mut self, handle: Generation);
    fn cancel(&mut self, handle: Generation) {
        self.release(handle);
    }
    /// Unpublish a chunk whose stored bytes failed verification, so the next
    /// writer can repair it instead of converging on the damaged copy. A
    /// store that cannot remove entries keeps the default; readers then miss
    /// on that chunk until it expires.
    fn discard(&mut self, _spec: &ChunkSpec) {}
}

struct Chunk {
    spec: ChunkSpec,
    manifest: Box<[u8]>,
    references: Vec<Digest>,
    shards: HashMap<usize, Box<[u8]>>,
}

impl Chunk {
    fn size(&self) -> usize {
        self.manifest.len() + self.shards.values().map(|s| s.len()).sum::<usize>()
    }
}

enum Operation {
    Writer(Box<Chunk>),
    Reader(Vec<(Digest, Generation)>),
}

#[derive(Default)]
pub struct MemoryAdapter {
    limits: Capabilities,
    now: u64,
    retained: usize,
    leases: HashMap<Generation, (u64, Operation)>,
    published: HashMap<Digest, (Generation, Chunk)>,
}

impl MemoryAdapter {
    pub fn advance(&mut self, ticks: u64) {
        self.now = self.now.saturating_add(ticks);
        self.leases.retain(|_, (expiry, operation)| {
            if *expiry > self.now {
                return true;
            }
            if let Operation::Writer(chunk) = operation {
                self.retained -= chunk.size();
            }
            false
        });
    }

    pub fn evict(&mut self, key: &Digest) {
        if let Some((_, chunk)) = self.published.remove(key) {
            self.retained -= chunk.size();
        }
    }

    fn reserve(&self, size: usize) -> Result<(), StoreError> {
        if size > self.limits.max_object_bytes || size > self.limits.capacity_bytes - self.retained
        {
            return Err(StoreError::Limit);
        }
        Ok(())
    }

    fn open(&mut self, ttl: u64, operation: Operation) -> Result<Generation, StoreError> {
        if ttl == 0 || self.leases.len() >= self.limits.max_generations {
            return Err(StoreError::Limit);
        }
        let expiry = self.now.checked_add(ttl).ok_or(StoreError::Limit)?;
        let handle = Generation::fresh()?;
        self.leases.insert(handle, (expiry, operation));
        Ok(handle)
    }
}

impl PrefixAdapter for MemoryAdapter {
    fn capabilities(&self) -> Capabilities {
        self.limits
    }

    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        if chain.len() > self.limits.max_batch_chunks {
            return Err(StoreError::Limit);
        }
        let mut hits = Vec::new();
        let mut parent = [0; 32];
        let mut next_token = 0;
        for spec in chain {
            if spec.parent() != parent || spec.start() != next_token {
                return Err(StoreError::Invalid);
            }
            let key = spec.key();
            let Some((generation, chunk)) = self.published.get(&key) else {
                break;
            };
            verify_manifest(spec, &chunk.manifest).map_err(|_| StoreError::Invalid)?;
            hits.push((key, *generation));
            parent = key;
            next_token += u64::from(spec.chunk_tokens());
        }
        let chunks = hits.len();
        let generation = self.open(ttl, Operation::Reader(hits))?;
        Ok(Coverage { chunks, generation })
    }

    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        let Some((_, Operation::Reader(hits))) = self.leases.get(&reader) else {
            return Err(StoreError::Inactive);
        };
        let (key, seen) = hits.get(chunk).ok_or(StoreError::Miss)?;
        let (current, entry) = self.published.get(key).ok_or(StoreError::Miss)?;
        if current != seen {
            return Err(StoreError::Miss);
        }
        let bytes = entry.shards.get(&shard).ok_or(StoreError::Miss)?;
        if bytes.len() > max_bytes {
            return Err(StoreError::Limit);
        }
        let references =
            verify_manifest(&entry.spec, &entry.manifest).map_err(|_| StoreError::Invalid)?;
        let digest = references.get(shard).ok_or(StoreError::Invalid)?;
        let payload =
            decode_shard(&entry.spec, shard, digest, bytes).map_err(|_| StoreError::Invalid)?;
        Ok(payload.into())
    }

    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        let size = manifest.len();
        self.reserve(size)?;
        let references = verify_manifest(&spec, &manifest).map_err(|_| StoreError::Invalid)?;
        let handle = self.open(
            ttl,
            Operation::Writer(Box::new(Chunk {
                spec,
                manifest,
                references,
                shards: HashMap::new(),
            })),
        )?;
        self.retained += size;
        Ok(handle)
    }

    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        let Some((_, Operation::Writer(entry))) = self.leases.get_mut(&writer) else {
            return Err(StoreError::Inactive);
        };
        if bytes.len() > self.limits.max_object_bytes {
            return Err(StoreError::Limit);
        }
        let digest = entry.references.get(index).ok_or(StoreError::Invalid)?;
        verify_shard(&entry.spec, index, digest, &bytes).map_err(|_| StoreError::Invalid)?;
        if let Some(previous) = entry.shards.get(&index) {
            return if previous == &bytes {
                Ok(())
            } else {
                Err(StoreError::Conflict)
            };
        }
        if bytes.len() > self.limits.capacity_bytes - self.retained {
            return Err(StoreError::Limit);
        }
        self.retained += bytes.len();
        entry.shards.insert(index, bytes);
        Ok(())
    }

    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        let Some((_, Operation::Writer(entry))) = self.leases.get(&writer) else {
            return Err(StoreError::Inactive);
        };
        if entry.shards.len() != entry.references.len() {
            return Err(StoreError::Incomplete);
        }
        let key = entry.spec.key();
        if let Some((_, previous)) = self.published.get(&key) {
            let identical = previous.manifest == entry.manifest;
            self.release(writer);
            return if identical {
                Ok(())
            } else {
                Err(StoreError::Conflict)
            };
        }
        // No fallible work after removing the complete, verified generation.
        let Some((_, Operation::Writer(chunk))) = self.leases.remove(&writer) else {
            unreachable!()
        };
        self.published.insert(key, (writer, *chunk));
        Ok(())
    }

    fn release(&mut self, handle: Generation) {
        if let Some((_, Operation::Writer(chunk))) = self.leases.remove(&handle) {
            self.retained -= chunk.size();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::codec::{encode_manifest, encode_shard, tests::fixture_spec};
    use super::*;

    fn staged(store: &mut MemoryAdapter, spec: &ChunkSpec, value: u8) -> Generation {
        let payload = vec![value; spec.payload_bytes()];
        let (refs, shards): (Vec<_>, Vec<_>) = (0..spec.shard_count())
            .map(|i| encode_shard(spec, i, &payload).unwrap())
            .unzip();
        let writer = store
            .begin(
                spec.clone(),
                encode_manifest(spec, &refs).unwrap().into(),
                10,
            )
            .unwrap();
        for (i, shard) in shards.into_iter().enumerate() {
            store.write(writer, i, shard.clone().into()).unwrap();
            store.write(writer, i, shard.into()).unwrap();
        }
        writer
    }

    #[test]
    fn writers_converge_or_conflict_without_exposing_staging() {
        let mut store = MemoryAdapter::default();
        let spec = fixture_spec(None);
        let first = staged(&mut store, &spec, 11);
        let duplicate = staged(&mut store, &spec, 11);
        let conflict = staged(&mut store, &spec, 12);
        let chain = std::slice::from_ref(&spec);
        assert_eq!(store.lookup(chain, 1).unwrap().chunks, 0);
        store.commit(first).unwrap();
        store.commit(duplicate).unwrap();
        assert_eq!(store.commit(conflict), Err(StoreError::Conflict));
        let hit = store.lookup(chain, 1).unwrap();
        assert_eq!(hit.chunks, 1);
        assert_eq!(store.fetch(hit.generation, 0, 1, 1), Err(StoreError::Limit));
        let expected = encode_shard(&spec, 1, &vec![11; spec.payload_bytes()])
            .unwrap()
            .1;
        let owned = store.fetch(hit.generation, 0, 1, expected.len()).unwrap();
        store.evict(&spec.key());
        assert_eq!(
            store.fetch(hit.generation, 0, 1, usize::MAX),
            Err(StoreError::Miss)
        );
        assert_eq!(&*owned, vec![11; spec.payload_bytes()]);
        assert_eq!(store.retained, 0);
    }

    #[test]
    fn abandoned_unpublished_generations_expire_and_cancel_is_idempotent() {
        let mut store = MemoryAdapter::default();
        let spec = fixture_spec(None);
        let abandoned = staged(&mut store, &spec, 4);
        let cancelled = staged(&mut store, &spec, 5);
        store.cancel(cancelled);
        store.release(cancelled);
        let reader = store.lookup(std::slice::from_ref(&spec), 2).unwrap();
        assert_eq!(reader.chunks, 0);
        store.advance(10);
        assert_eq!(
            store.fetch(reader.generation, 0, 0, 1024),
            Err(StoreError::Inactive)
        );
        assert_eq!(store.commit(abandoned), Err(StoreError::Inactive));
        assert_eq!(store.commit(cancelled), Err(StoreError::Inactive));
        assert_eq!(store.retained, 0);
        assert_eq!(store.lookup(&[spec], 1).unwrap().chunks, 0);
    }

    #[test]
    fn coverage_stops_before_missing_middle_and_rejects_skipped_parents() {
        let mut store = MemoryAdapter::default();
        let first = fixture_spec(None);
        let second = fixture_spec(Some(&first));
        let third = fixture_spec(Some(&second));
        for spec in [&first, &third] {
            let writer = staged(&mut store, spec, 7);
            store.commit(writer).unwrap();
        }
        let invalid = [first.clone(), third.clone()];
        assert!(matches!(
            store.lookup(&invalid, 1),
            Err(StoreError::Invalid)
        ));
        let hit = store.lookup(&[first, second, third], 1).unwrap();
        assert_eq!(hit.chunks, 1);
        assert_eq!(
            store.fetch(hit.generation, 1, 0, 1024),
            Err(StoreError::Miss)
        );
    }

    #[test]
    fn incomplete_or_oversized_submissions_do_not_publish_or_charge_shards() {
        let mut store = MemoryAdapter::default();
        let spec = fixture_spec(None);
        let manifest = include_bytes!("fixtures/0-manifest.bin");
        let writer = store
            .begin(spec.clone(), manifest.to_vec().into(), 1)
            .unwrap();
        let malformed = vec![0; 4].into();
        assert_eq!(store.write(writer, 0, malformed), Err(StoreError::Invalid));
        assert_eq!(store.commit(writer), Err(StoreError::Incomplete));
        let caps = store.capabilities();
        assert!(matches!(
            store.lookup(&vec![spec; caps.max_batch_chunks + 1], 1),
            Err(StoreError::Limit)
        ));
        assert_eq!(store.retained, manifest.len());
        store.release(writer);
        assert_eq!(store.retained, 0);
    }
}
