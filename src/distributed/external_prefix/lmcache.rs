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

//! LMCache 0.5.9 via a private, optional Unix sidecar. Only the prefix worker
//! calls this adapter. It executes one job at a time and releases the current
//! generation before starting another. No SDK or borrowed manager buffers
//! enter the serving process.

use super::adapter::{Capabilities, Coverage, Generation, PrefixAdapter, StoreError};
use super::codec::{ChunkSpec, Digest, decode_shard, verify_manifest, verify_shard};
use super::config::ExternalPrefixConfig;
use super::fs_adapter::io_support::operator_dir;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

const MAX_FRAME: usize = 128 << 20;
const MIN_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

struct Writer {
    spec: ChunkSpec,
    manifest: Box<[u8]>,
    refs: Vec<Digest>,
    shards: Vec<Option<Box<[u8]>>>,
}

struct Hit {
    spec: ChunkSpec,
    bytes: Box<[u8]>,
    refs: Vec<Digest>,
}

enum Job {
    Write(Box<Writer>),
    Read(Vec<Hit>),
}

pub(crate) struct LmCache {
    path: PathBuf,
    timeout: Duration,
    capacity: usize,
    runtime: tokio::runtime::Runtime,
    active: Option<(Generation, Instant, Job)>,
}

impl LmCache {
    pub(crate) fn new(config: &ExternalPrefixConfig) -> anyhow::Result<Self> {
        anyhow::ensure!(
            config.chunk_tokens == 256,
            "LMCache requires 256-token chunks"
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()?;
        Ok(Self {
            path: operator_dir(&config.dir)?.join("bridge.sock"),
            timeout: config.restore_timeout,
            capacity: config.staging_bytes,
            runtime,
            active: None,
        })
    }

    fn reserve(&mut self, ttl: u64) -> Result<(Generation, Instant), StoreError> {
        let now = Instant::now();
        if ttl == 0 || self.active.as_ref().is_some_and(|(_, end, _)| *end > now) {
            return Err(StoreError::Limit);
        }
        self.active = None;
        Ok((
            Generation::fresh()?,
            now.checked_add(Duration::from_secs(ttl))
                .ok_or(StoreError::Limit)?,
        ))
    }
}

// A single deadline covers the entire chain, including connects and partial
// reads. Run on the adapter's current-thread reactor, never on the scheduler.
fn bounded<T>(
    runtime: &tokio::runtime::Runtime,
    timeout: Duration,
    task: impl Future<Output = Result<T, StoreError>>,
) -> Result<T, StoreError> {
    runtime.block_on(async {
        tokio::time::timeout(timeout, task)
            .await
            .map_err(|_| StoreError::Io)?
    })
}

fn frame_size(spec: &ChunkSpec) -> Result<usize, StoreError> {
    let size = spec.manifest_bytes() + spec.shard_count() * spec.shard_object_bytes();
    if spec.chunk_tokens() != 256 || size > MAX_FRAME {
        return Err(StoreError::Limit);
    }
    Ok(size)
}

// The worker, not the peer, determines every allocation and byte count.
async fn exchange(
    path: &Path,
    spec: &ChunkSpec,
    size: usize,
    writer: Option<&Writer>,
) -> std::io::Result<Option<Box<[u8]>>> {
    let mut stream = UnixStream::connect(path).await?;
    let mut header = [0; 40];
    header[..4].copy_from_slice(if writer.is_some() { b"XPP1" } else { b"XPG1" });
    header[4..8].copy_from_slice(&(size as u32).to_be_bytes());
    header[8..].copy_from_slice(&spec.key());
    stream.write_all(&header).await?;
    if let Some(w) = writer {
        stream.write_all(&w.manifest).await?;
        for bytes in w.shards.iter().flatten() {
            stream.write_all(bytes).await?;
        }
    }
    let mut status = [0; 4];
    stream.read_exact(&mut status).await?;
    match &status {
        b"MISS" if writer.is_none() => Ok(None),
        b"OKAY" if writer.is_some() => Ok(None),
        b"OKAY" => {
            let mut bytes = vec![0; size].into_boxed_slice();
            stream.read_exact(&mut bytes).await?;
            Ok(Some(bytes))
        }
        _ => Err(std::io::Error::other("invalid LMCache bridge response")),
    }
}

impl PrefixAdapter for LmCache {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_generations: 1,
            capacity_bytes: self.capacity,
            max_object_bytes: MAX_FRAME.min(self.capacity),
            ..Capabilities::default()
        }
    }

    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        if chain.len() > self.capabilities().max_batch_chunks {
            return Err(StoreError::Limit);
        }
        let (generation, end) = self.reserve(ttl)?;
        let hits = bounded(&self.runtime, self.timeout, async {
            let mut remaining = self.capacity;
            let mut hits = Vec::new();
            let mut parent = [0; 32];
            for (i, spec) in chain.iter().enumerate() {
                if spec.parent() != parent || spec.start() != i as u64 * 256 {
                    return Err(StoreError::Invalid);
                }
                let size = frame_size(spec)?;
                if size > remaining {
                    break;
                }
                let Some(bytes) = exchange(&self.path, spec, size, None)
                    .await
                    .map_err(|_| StoreError::Io)?
                else {
                    break;
                };
                let Ok(refs) = verify_manifest(spec, &bytes[..spec.manifest_bytes()]) else {
                    if hits.is_empty() {
                        return Err(StoreError::Invalid);
                    }
                    break;
                };
                hits.push(Hit {
                    spec: spec.clone(),
                    bytes,
                    refs,
                });
                parent = spec.key();
                remaining -= size;
            }
            Ok(hits)
        })?;
        let chunks = hits.len();
        self.active = Some((generation, end, Job::Read(hits)));
        Ok(Coverage { chunks, generation })
    }

    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        let Some((id, end, Job::Read(hits))) = &self.active else {
            return Err(StoreError::Inactive);
        };
        if *id != reader || Instant::now() >= *end {
            return Err(StoreError::Inactive);
        }
        let hit = hits.get(chunk).ok_or(StoreError::Miss)?;
        let digest = hit.refs.get(shard).ok_or(StoreError::Invalid)?;
        let len = hit.spec.shard_object_bytes();
        if len > max_bytes {
            return Err(StoreError::Limit);
        }
        let offset = hit.spec.manifest_bytes() + len * shard;
        let payload = decode_shard(&hit.spec, shard, digest, &hit.bytes[offset..offset + len])
            .map_err(|_| StoreError::Invalid)?;
        Ok(payload.into())
    }

    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        if frame_size(&spec)? > self.capacity {
            return Err(StoreError::Limit);
        }
        let refs = verify_manifest(&spec, &manifest).map_err(|_| StoreError::Invalid)?;
        let (id, end) = self.reserve(ttl)?;
        let shards = vec![None; spec.shard_count()];
        self.active = Some((
            id,
            end,
            Job::Write(Box::new(Writer {
                spec,
                manifest,
                refs,
                shards,
            })),
        ));
        Ok(id)
    }

    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        let Some((id, end, Job::Write(w))) = &mut self.active else {
            return Err(StoreError::Inactive);
        };
        if *id != writer || Instant::now() >= *end {
            return Err(StoreError::Inactive);
        }
        let digest = w.refs.get(index).ok_or(StoreError::Invalid)?;
        verify_shard(&w.spec, index, digest, &bytes).map_err(|_| StoreError::Invalid)?;
        w.shards[index] = Some(bytes);
        Ok(())
    }

    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        let Some((id, end, Job::Write(w))) = &self.active else {
            return Err(StoreError::Inactive);
        };
        let now = Instant::now();
        if *id != writer || now >= *end {
            return Err(StoreError::Inactive);
        }
        if w.shards.iter().any(Option::is_none) {
            return Err(StoreError::Incomplete);
        }
        let size = frame_size(&w.spec)?;
        let write_timeout = self
            .timeout
            .max(MIN_WRITE_TIMEOUT)
            .min(end.saturating_duration_since(now));
        let result = bounded(&self.runtime, write_timeout, async {
            exchange(&self.path, &w.spec, size, Some(w))
                .await
                .map_err(|_| StoreError::Io)?;
            Ok(())
        });
        self.release(writer);
        result
    }

    fn release(&mut self, handle: Generation) {
        if self.active.as_ref().is_some_and(|(id, _, _)| *id == handle) {
            self.active = None;
        }
    }
}

#[cfg(test)]
#[path = "lmcache_tests.rs"]
mod tests;
