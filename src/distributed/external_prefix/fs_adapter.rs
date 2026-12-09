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

//! Private, quota-bounded filesystem tier for the v1 prefix codec (issue
//! #3699, ADR 0011).
//!
//! Layout under the configured directory:
//!
//! ```text
//! v1/.lock                                  serialized publisher / collector
//! v1/tmp/<instance>.<n>.tmp                 unpublished bytes
//! v1/chunks/<kk>/<key>/<layer>.<digest>.xps immutable checksummed shards
//! v1/chunks/<kk>/<key>/manifest.xpm         published LAST, never replaced
//! ```
//!
//! A chunk is visible only through its manifest. Shards are written to a
//! temporary file, fsynced and renamed into the chunk directory; the manifest
//! is then hard-linked into place, which fails instead of replacing an
//! existing one. Identical writers converge, conflicting content is refused.
//! A chunk directory without a manifest is an abandoned generation and is
//! collected once it is older than the lease (at open and before every
//! quota decision), so a crash between the object writes and the manifest
//! commit never yields a partial hit.
//!
//! Directories are created 0700 and files 0600. The operator's directory must
//! belong to the serving user and not be world-writable; the
//! tier's own directories must be real directories (never links) owned by
//! that user, and the collector never follows a link it finds inside
//! `chunks`. These checks run at open: the directory's ancestors, and its
//! group when it is group-writable, must be trusted not to swap a path
//! component afterwards. Digests protect integrity, not authenticity: the
//! directory must stay private to the deployment.

use super::adapter::{Capabilities, Coverage, Generation, PrefixAdapter, StoreError};
use super::codec::{ChunkSpec, Digest, decode_shard, verify_manifest, verify_shard};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

const MANIFEST: &str = "manifest.xpm";
/// A manifest is a fixed header plus one digest per layer; anything larger
/// is not a v1 manifest and is refused before it is read.
const MAX_MANIFEST_BYTES: u64 = 256 + 32 * super::codec::MAX_LAYERS as u64;

/// Bounds of one filesystem tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsLimits {
    /// Bytes the directory may hold: manifests, shards and temporary files.
    pub quota_bytes: u64,
    /// A published chunk not looked up for this long is expired.
    pub ttl: Duration,
    /// Age after which an unpublished chunk directory or temporary file is
    /// treated as abandoned.
    pub lease: Duration,
    /// Largest single stored object.
    pub max_object_bytes: usize,
    /// Reader and writer handles alive at once.
    pub max_generations: usize,
}

impl Default for FsLimits {
    fn default() -> Self {
        Self {
            quota_bytes: 4 << 30,
            ttl: Duration::from_secs(24 * 3600),
            lease: Duration::from_secs(300),
            max_object_bytes: super::codec::MAX_CHUNK_BYTES,
            max_generations: 64,
        }
    }
}

/// What [`FsAdapter::open`] removed, for the restart-recovery tests and the
/// startup log.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Recovery {
    pub temp_files: usize,
    pub abandoned_chunks: usize,
    pub expired_chunks: usize,
}

struct Writer {
    spec: ChunkSpec,
    manifest: Box<[u8]>,
    references: Vec<Digest>,
    written: Vec<bool>,
    /// Shards this writer renamed into place itself; only these are removed
    /// when it gives up. A shard it found present belongs to a duplicate
    /// writer, possibly in another process.
    created: Vec<bool>,
}

enum Operation {
    Reader(Vec<(ChunkSpec, Vec<Digest>)>),
    Writer(Box<Writer>),
}

pub struct FsAdapter {
    root: PathBuf,
    limits: FsLimits,
    /// Unique per open, so temporary names never collide across restarts or
    /// with another process sharing the directory.
    instance: String,
    next_temp: u64,
    leases: HashMap<Generation, (SystemTime, Operation)>,
}

impl FsAdapter {
    /// Open (creating if needed) the tier rooted at `dir` and collect what a
    /// previous process left behind.
    pub fn open(dir: &Path, limits: FsLimits) -> io::Result<(Self, Recovery)> {
        let root = operator_dir(dir)?.join("v1");
        private_dir(&root)?;
        private_dir(&root.join("tmp"))?;
        private_dir(&root.join("chunks"))?;
        let stamp = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        let mut adapter = Self {
            root,
            limits,
            instance: format!("{}-{stamp:x}", std::process::id()),
            next_temp: 0,
            leases: HashMap::new(),
        };
        let recovery = adapter.locked(|a| a.collect(SystemTime::now()))?;
        Ok((adapter, recovery))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Temporary files present (zero at rest).
    pub fn temp_files(&self) -> io::Result<usize> {
        Ok(fs::read_dir(self.root.join("tmp"))?.count())
    }

    /// Reader and writer handles still open (zero at rest).
    pub fn open_handles(&self) -> usize {
        self.leases.len()
    }

    /// Run `f` holding the directory's exclusive advisory lock, which
    /// serializes publication, eviction and collection across every process
    /// sharing the tier.
    fn locked<T>(&mut self, f: impl FnOnce(&mut Self) -> io::Result<T>) -> io::Result<T> {
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join(".lock"))?;
        lock.lock()?;
        let result = f(self);
        let _ = lock.unlock();
        result
    }

    fn chunk_dir(&self, key: &Digest) -> PathBuf {
        let name = hex(key);
        self.root.join("chunks").join(&name[..2]).join(name)
    }

    fn shard_path(&self, key: &Digest, index: usize, digest: &Digest) -> PathBuf {
        self.chunk_dir(key)
            .join(format!("{index}.{}.xps", hex(&digest[..8])))
    }

    fn temp_path(&mut self) -> PathBuf {
        self.next_temp += 1;
        self.root
            .join("tmp")
            .join(format!("{}.{}.tmp", self.instance, self.next_temp))
    }

    fn expire_leases(&mut self) {
        let now = SystemTime::now();
        let expired: Vec<_> = self
            .leases
            .iter()
            .filter(|(_, (expiry, _))| *expiry <= now)
            .map(|(handle, _)| *handle)
            .collect();
        for handle in expired {
            self.release(handle);
        }
    }

    fn lease(&mut self, ttl: u64, operation: Operation) -> Result<Generation, StoreError> {
        self.expire_leases();
        if ttl == 0 || self.leases.len() >= self.limits.max_generations {
            return Err(StoreError::Limit);
        }
        let expiry = SystemTime::now()
            .checked_add(Duration::from_secs(ttl))
            .ok_or(StoreError::Limit)?;
        let handle = Generation::fresh()?;
        self.leases.insert(handle, (expiry, operation));
        Ok(handle)
    }

    fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, StoreError> {
        let file = File::open(path).map_err(|e| io_error(&e))?;
        let len = file.metadata().map_err(|e| io_error(&e))?.len();
        if len > max {
            return Err(StoreError::Limit);
        }
        let mut bytes = Vec::with_capacity(len as usize);
        // `take` keeps a file that grows after the size check inside the bound.
        file.take(max + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| io_error(&e))?;
        if bytes.len() as u64 > max {
            return Err(StoreError::Limit);
        }
        Ok(bytes)
    }

    fn write_private(&mut self, bytes: &[u8]) -> io::Result<PathBuf> {
        let temp = self.temp_path();
        let result = (|| {
            let mut file = private_file(&temp)?;
            file.write_all(bytes)?;
            file.sync_all()
        })();
        if let Err(err) = result {
            let _ = fs::remove_file(&temp);
            return Err(err);
        }
        Ok(temp)
    }
}

impl PrefixAdapter for FsAdapter {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            codec_version: 1,
            host_staging: true,
            memory_tier: false,
            fp16_little_endian: true,
            tenant_scoped_keys: true,
            alignment_blocks: 1,
            max_batch_chunks: 256,
            max_object_bytes: self.limits.max_object_bytes,
            max_generations: self.limits.max_generations,
            capacity_bytes: usize::try_from(self.limits.quota_bytes).unwrap_or(usize::MAX),
        }
    }

    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        if chain.len() > self.capabilities().max_batch_chunks {
            return Err(StoreError::Limit);
        }
        let now = SystemTime::now();
        let mut hits = Vec::new();
        let (mut parent, mut next_token) = ([0; 32], 0);
        for spec in chain {
            if spec.parent() != parent || spec.start() != next_token {
                return Err(StoreError::Invalid);
            }
            let path = self.chunk_dir(&spec.key()).join(MANIFEST);
            // A missing, expired, oversized or foreign manifest ends the
            // contiguous chain here; nothing past a hole is ever returned.
            let Ok(meta) = fs::metadata(&path) else {
                break;
            };
            if age(&meta, now) >= self.limits.ttl {
                break;
            }
            // The path is derived from the key, so a manifest there that is
            // oversized or does not verify against this spec is damaged, not
            // foreign: unpublish it so a writer can repair the chunk.
            // A manifest removed after the metadata call (eviction or expiry
            // in another process) is a plain miss: discarding then could
            // remove a generation another writer is filling.
            let references = match Self::read_bounded(&path, MAX_MANIFEST_BYTES) {
                Ok(bytes) => verify_manifest(spec, &bytes).ok(),
                Err(StoreError::Limit) => None,
                Err(_) => break,
            };
            let Some(references) = references else {
                self.discard(spec);
                break;
            };
            // Refresh recency so eviction takes cold chunks first. A root is
            // touched whenever any descendant is, so it never ages out first.
            if let Ok(file) = OpenOptions::new().write(true).open(&path) {
                let _ = file.set_modified(now);
            }
            hits.push((spec.clone(), references));
            parent = spec.key();
            next_token += u64::from(spec.chunk_tokens());
        }
        let chunks = hits.len();
        let generation = self.lease(ttl, Operation::Reader(hits))?;
        Ok(Coverage { chunks, generation })
    }

    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        let Some((expiry, Operation::Reader(hits))) = self.leases.get(&reader) else {
            return Err(StoreError::Inactive);
        };
        if *expiry <= SystemTime::now() {
            return Err(StoreError::Inactive);
        }
        let (spec, references) = hits.get(chunk).ok_or(StoreError::Miss)?;
        let digest = references.get(shard).ok_or(StoreError::Invalid)?;
        let path = self.shard_path(&spec.key(), shard, digest);
        let limit = max_bytes.min(self.limits.max_object_bytes) as u64;
        let mut bytes = Self::read_bounded(&path, limit)?;
        let header = {
            let payload =
                decode_shard(spec, shard, digest, &bytes).map_err(|_| StoreError::Invalid)?;
            bytes.len() - payload.len()
        };
        bytes.drain(..header);
        Ok(bytes.into_boxed_slice())
    }

    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        let references = verify_manifest(&spec, &manifest).map_err(|_| StoreError::Invalid)?;
        // Envelope sizes are a few hundred bytes; the estimate only has to be
        // an upper bound for the quota decision.
        let per_shard = spec.payload_bytes() as u64 + 256;
        if per_shard > self.limits.max_object_bytes as u64 {
            return Err(StoreError::Limit);
        }
        let need = manifest.len() as u64 + per_shard * spec.shard_count() as u64;
        let dir = self.chunk_dir(&spec.key());
        let fits = self
            .locked(|a| {
                let fits = a.make_room(need, &dir)?;
                if fits {
                    private_dir(dir.parent().unwrap_or(&dir))?;
                    private_dir(&dir)?;
                }
                Ok(fits)
            })
            .map_err(|e| io_error(&e))?;
        if !fits {
            return Err(StoreError::Limit);
        }
        let written = vec![false; references.len()];
        let created = written.clone();
        self.lease(
            ttl,
            Operation::Writer(Box::new(Writer {
                spec,
                manifest,
                references,
                written,
                created,
            })),
        )
    }

    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        let Some((_, Operation::Writer(entry))) = self.leases.get(&writer) else {
            return Err(StoreError::Inactive);
        };
        if bytes.len() > self.limits.max_object_bytes {
            return Err(StoreError::Limit);
        }
        let digest = *entry.references.get(index).ok_or(StoreError::Invalid)?;
        verify_shard(&entry.spec, index, &digest, &bytes).map_err(|_| StoreError::Invalid)?;
        let target = self.shard_path(&entry.spec.key(), index, &digest);
        // The name carries the content digest, so an existing file of the
        // right length is the same object from an identical writer.
        let present = fs::metadata(&target).is_ok_and(|m| m.len() == bytes.len() as u64);
        if !present {
            let temp = self.write_private(&bytes).map_err(|e| io_error(&e))?;
            if let Err(err) = fs::rename(&temp, &target) {
                let _ = fs::remove_file(&temp);
                return Err(io_error(&err));
            }
        }
        if let Some((_, Operation::Writer(entry))) = self.leases.get_mut(&writer) {
            entry.written[index] = true;
            entry.created[index] |= !present;
        }
        Ok(())
    }

    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        let Some((_, Operation::Writer(entry))) = self.leases.get(&writer) else {
            return Err(StoreError::Inactive);
        };
        if entry.written.iter().any(|done| !done) {
            return Err(StoreError::Incomplete);
        }
        let dir = self.chunk_dir(&entry.spec.key());
        let manifest = entry.manifest.clone();
        // Names the committed chunk owns; anything else in its directory is
        // the remains of a generation that never committed.
        let mut manifest_names: Vec<std::ffi::OsString> = vec![MANIFEST.into()];
        for (index, digest) in entry.references.iter().enumerate() {
            let path = self.shard_path(&entry.spec.key(), index, digest);
            manifest_names.extend(path.file_name().map(Into::into));
        }
        let shard_paths: Vec<PathBuf> = entry
            .references
            .iter()
            .enumerate()
            .map(|(index, digest)| self.shard_path(&entry.spec.key(), index, digest))
            .collect();
        let outcome = self.locked(|a| {
            let target = dir.join(MANIFEST);
            // A published manifest is never replaced: converge or conflict.
            if let Ok(existing) = fs::read(&target) {
                return Ok(if existing == *manifest {
                    Ok(())
                } else {
                    Err(StoreError::Conflict)
                });
            }
            // A duplicate writer in another process that gave up removes the
            // shards it created, which may be files this writer found present
            // and skipped. Under the lock nothing else removes them, so check
            // they are all still there before naming them.
            if shard_paths.iter().any(|path| !path.is_file()) {
                return Ok(Err(StoreError::Incomplete));
            }
            // Every shard must be durable before the manifest names it.
            sync_dir(&dir)?;
            let temp = a.write_private(&manifest)?;
            // `hard_link` refuses an existing target, which is the
            // conditional publish: a committed manifest is never replaced.
            let linked = fs::hard_link(&temp, &target);
            let _ = fs::remove_file(&temp);
            match linked {
                Ok(()) => {
                    sync_dir(&dir)?;
                    a.remove_unreferenced(&dir, &manifest_names);
                    Ok(Ok(()))
                }
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    let existing = fs::read(&target)?;
                    Ok(if existing == *manifest {
                        Ok(())
                    } else {
                        Err(StoreError::Conflict)
                    })
                }
                Err(err) => Err(err),
            }
        });
        match outcome {
            Ok(Ok(())) => {
                self.leases.remove(&writer);
                Ok(())
            }
            Ok(Err(refused)) => {
                self.release(writer);
                Err(refused)
            }
            Err(err) => Err(io_error(&err)),
        }
    }

    fn discard(&mut self, spec: &ChunkSpec) {
        let dir = self.chunk_dir(&spec.key());
        if self.writes_into(&dir) {
            return;
        }
        let _ = self.locked(|_| Self::remove_chunk(&dir));
    }

    fn release(&mut self, handle: Generation) {
        let Some((_, Operation::Writer(entry))) = self.leases.remove(&handle) else {
            return;
        };
        // Unpublished shards are removed unless a duplicate writer published
        // a manifest that names them. Under the lock, so a manifest cannot be
        // published between the check and the removal.
        let key = entry.spec.key();
        let dir = self.chunk_dir(&key);
        let _ = self.locked(|a| {
            let published = fs::read(dir.join(MANIFEST))
                .ok()
                .and_then(|bytes| verify_manifest(&entry.spec, &bytes).ok());
            for (index, digest) in entry.references.iter().enumerate() {
                let named = published
                    .as_ref()
                    .is_some_and(|refs| refs.get(index) == Some(digest));
                if entry.created[index] && !named {
                    let _ = fs::remove_file(a.shard_path(&key, index, digest));
                }
            }
            if published.is_none() {
                // Succeeds only when no other writer left a shard behind.
                let _ = fs::remove_dir(&dir);
            }
            Ok(())
        });
    }
}

#[path = "fs_gc.rs"]
mod gc;
#[path = "fs_io.rs"]
mod io_support;
use io_support::{age, hex, io_error, operator_dir, private_dir, private_file, sync_dir};

#[cfg(test)]
#[path = "fs_adapter_tests.rs"]
mod tests;

#[cfg(all(test, unix))]
#[path = "fs_trust_tests.rs"]
mod trust_tests;
