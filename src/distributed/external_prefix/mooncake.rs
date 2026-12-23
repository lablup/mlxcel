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

//! Mooncake Store over a private local bridge. The serial prefix worker
//! owns one operation at a time. Lookup pins only verified references;
//! fetch reads at most one chunk at a time, never the entire chain.

use super::adapter::{Capabilities, Coverage, Generation, PrefixAdapter, StoreError};
use super::codec::{
    ChunkSpec, Digest, Layout, decode_shard, encode_manifest, verify_manifest, verify_shard,
};
use super::config::ExternalPrefixConfig;
use std::cell::RefCell;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;

struct Manifest {
    spec: ChunkSpec,
    refs: Vec<Digest>,
}

impl Manifest {
    fn new(spec: ChunkSpec, bytes: &[u8]) -> Result<Self, StoreError> {
        let refs = verify_manifest(&spec, bytes).map_err(|_| StoreError::Invalid)?;
        Ok(Self { spec, refs })
    }

    fn encode(&self) -> Result<Vec<u8>, StoreError> {
        encode_manifest(&self.spec, &self.refs).map_err(|_| StoreError::Invalid)
    }
}

struct Publication {
    entry: Manifest,
    shards: Vec<Option<Box<[u8]>>>,
}

struct Fetched {
    index: usize,
    bytes: Box<[u8]>,
}

enum Operation {
    Publish(Box<Publication>),
    Read(Vec<Manifest>, RefCell<Option<Fetched>>),
}

pub(crate) struct Mooncake {
    path: PathBuf,
    capacity: usize,
    timeout: Duration,
    runtime: Option<tokio::runtime::Runtime>,
    active: Option<(Generation, Instant, Operation)>,
}

fn manifest_size(spec: &ChunkSpec) -> usize {
    128 + 32 * spec.shard_count()
}

impl Mooncake {
    pub(crate) fn new(config: &ExternalPrefixConfig, layout: Layout) -> anyhow::Result<Self> {
        use std::os::unix::fs::PermissionsExt;
        let capacity = config.staging_bytes.min(128 << 20);
        let layers = layout.layers as usize;
        let shard = layout.shard_payload_bytes()? + 136; // XPS1 envelope
        anyhow::ensure!(
            shard <= 16 << 20 && 128 + layers * (32 + shard) <= capacity,
            "Mooncake Store requires shards <= 16 MiB and a complete encoded chunk within {capacity} bytes"
        );
        let dir = super::fs_adapter::io_support::operator_dir(&config.dir)?;
        anyhow::ensure!(
            dir.metadata()?.permissions().mode() & 0o077 == 0,
            "Mooncake Store requires a private bridge directory (mode 0700)"
        );
        let path = dir.join("mooncake.sock");
        std::os::unix::net::SocketAddr::from_pathname(&path)?;
        Ok(Self {
            path,
            capacity,
            timeout: config.restore_timeout,
            runtime: None,
            active: None,
        })
    }

    fn check(&self, spec: &ChunkSpec) -> Result<(), StoreError> {
        if spec.shard_object_bytes() > 16 << 20
            || manifest_size(spec) + spec.shard_count() * spec.shard_object_bytes() > self.capacity
        {
            return Err(StoreError::Limit);
        }
        Ok(())
    }

    fn deadline(&mut self, ttl: u64, timeout: Duration) -> Result<Instant, StoreError> {
        let now = Instant::now();
        if ttl == 0 || self.active.as_ref().is_some_and(|(_, end, _)| *end > now) {
            return Err(StoreError::Limit);
        }
        self.active = None;
        // Create the reactor on the dedicated prefix thread, not on the
        // async serving thread. Reuse it across chunks and generations.
        if self.runtime.is_none() {
            self.runtime = Some(
                tokio::runtime::Builder::new_current_thread()
                    .enable_io()
                    .enable_time()
                    .build()
                    .map_err(|_| StoreError::Io)?,
            );
        }
        now.checked_add(timeout.min(Duration::from_secs(ttl)))
            .ok_or(StoreError::Limit)
    }

    // The caller chooses all lengths from local geometry. Each request
    // shares the generation's absolute deadline, including partial reads.
    fn rpc(
        &self,
        end: Instant,
        spec: &ChunkSpec,
        op: &[u8; 4],
        manifest: &[u8],
        shards: &[Option<Box<[u8]>>],
        size: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        let runtime = self.runtime.as_ref().ok_or(StoreError::Inactive)?;
        if Instant::now() >= end {
            return Err(StoreError::Inactive);
        }
        let request = async {
            let mut socket = UnixStream::connect(&self.path).await?;
            let mut header = [0; 44];
            header[..4].copy_from_slice(op);
            header[4..36].copy_from_slice(&spec.key());
            header[36..40].copy_from_slice(&(spec.shard_count() as u32).to_be_bytes());
            header[40..].copy_from_slice(&(spec.shard_object_bytes() as u32).to_be_bytes());
            socket.write_all(&header).await?;
            socket.write_all(manifest).await?;
            for shard in shards.iter().flatten() {
                socket.write_all(shard).await?;
            }
            let mut status = [0; 4];
            socket.read_exact(&mut status).await?;
            match &status {
                b"CONF" if op == b"MCP1" => Ok(Err(StoreError::Conflict)),
                b"MISS" => Ok(Err(StoreError::Miss)),
                b"OKAY" => {
                    let mut bytes = vec![0; size].into_boxed_slice();
                    socket.read_exact(&mut bytes).await?;
                    Ok(Ok(bytes))
                }
                _ => Err(std::io::Error::other("invalid Mooncake response")),
            }
        };
        runtime
            .block_on(async { tokio::time::timeout_at(end.into(), request).await })
            .map_err(|_| StoreError::Io)?
            .map_err(|_| StoreError::Io)?
    }
}

impl PrefixAdapter for Mooncake {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            max_generations: 1,
            capacity_bytes: self.capacity,
            max_object_bytes: self.capacity.min(16 << 20),
            ..Capabilities::default()
        }
    }

    fn lookup(&mut self, chain: &[ChunkSpec], ttl: u64) -> Result<Coverage, StoreError> {
        if chain.len() > self.capabilities().max_batch_chunks {
            return Err(StoreError::Limit);
        }
        let end = self.deadline(ttl, self.timeout)?;
        let mut hits = Vec::new();
        let mut parent = [0; 32];
        let mut start = 0;
        // Retain manifest references for the chain, plus at most one
        // complete encoded shard batch (the fetch cache) at a time.
        let mut budget = self.capacity;
        let mut largest = 0;
        for spec in chain {
            if spec.parent() != parent || spec.start() != start {
                return Err(StoreError::Invalid);
            }
            self.check(spec)?;
            let n = manifest_size(spec);
            largest = largest.max(spec.shard_count() * spec.shard_object_bytes());
            if n + largest > budget {
                break;
            }
            let bytes = match self.rpc(end, spec, b"MCL1", &[], &[], n) {
                Ok(bytes) => bytes,
                Err(StoreError::Miss) => break,
                Err(err) => return Err(err),
            };
            hits.push(Manifest::new(spec.clone(), &bytes)?);
            budget -= n;
            parent = spec.key();
            start += u64::from(spec.chunk_tokens());
        }
        let chunks = hits.len();
        let generation = Generation::fresh()?;
        self.active = Some((generation, end, Operation::Read(hits, RefCell::new(None))));
        Ok(Coverage { chunks, generation })
    }

    fn fetch(
        &self,
        reader: Generation,
        chunk: usize,
        shard: usize,
        max_bytes: usize,
    ) -> Result<Box<[u8]>, StoreError> {
        let Some((id, end, Operation::Read(hits, cache))) = &self.active else {
            return Err(StoreError::Inactive);
        };
        if *id != reader || Instant::now() >= *end {
            return Err(StoreError::Inactive);
        }
        let hit = hits.get(chunk).ok_or(StoreError::Miss)?;
        let digest = hit.refs.get(shard).ok_or(StoreError::Invalid)?;
        let n = hit.spec.shard_object_bytes();
        if n > max_bytes {
            return Err(StoreError::Limit);
        }
        let mut slot = cache.borrow_mut();
        if slot.as_ref().is_none_or(|v| v.index != chunk) {
            *slot = None;
            let bytes = self.rpc(
                *end,
                &hit.spec,
                b"MCG1",
                &hit.encode()?,
                &[],
                hit.refs.len() * n,
            )?;
            *slot = Some(Fetched {
                index: chunk,
                bytes,
            });
        }
        let data = &slot.as_ref().ok_or(StoreError::Miss)?.bytes[shard * n..(shard + 1) * n];
        decode_shard(&hit.spec, shard, digest, data)
            .map(Into::into)
            .map_err(|_| StoreError::Invalid)
    }

    fn begin(
        &mut self,
        spec: ChunkSpec,
        manifest: Box<[u8]>,
        ttl: u64,
    ) -> Result<Generation, StoreError> {
        self.check(&spec)?;
        let write_timeout = self.timeout.max(Duration::from_secs(10));
        let end = self.deadline(ttl, write_timeout)?;
        let id = Generation::fresh()?;
        let shards = vec![None; spec.shard_count()];
        let entry = Manifest::new(spec, &manifest)?;
        self.active = Some((
            id,
            end,
            Operation::Publish(Box::new(Publication { entry, shards })),
        ));
        Ok(id)
    }

    fn write(
        &mut self,
        writer: Generation,
        index: usize,
        bytes: Box<[u8]>,
    ) -> Result<(), StoreError> {
        let Some((id, end, Operation::Publish(w))) = &mut self.active else {
            return Err(StoreError::Inactive);
        };
        if *id != writer || Instant::now() >= *end {
            return Err(StoreError::Inactive);
        }
        let digest = w.entry.refs.get(index).ok_or(StoreError::Invalid)?;
        verify_shard(&w.entry.spec, index, digest, &bytes).map_err(|_| StoreError::Invalid)?;
        w.shards[index] = Some(bytes);
        Ok(())
    }

    fn commit(&mut self, writer: Generation) -> Result<(), StoreError> {
        let Some((id, end, Operation::Publish(w))) = &self.active else {
            return Err(StoreError::Inactive);
        };
        if *id != writer || Instant::now() >= *end {
            return Err(StoreError::Inactive);
        }
        if w.shards.iter().any(Option::is_none) {
            return Err(StoreError::Incomplete);
        }
        let encoded = w.entry.encode()?;
        let result = self.rpc(*end, &w.entry.spec, b"MCP1", &encoded, &w.shards, 0);
        self.release(writer);
        result.map(|_| ())
    }

    fn release(&mut self, handle: Generation) {
        if self.active.as_ref().is_some_and(|(id, _, _)| *id == handle) {
            self.active = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::codec::tests::{fixture_spec, layout};
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixListener;

    const MANIFEST: &[u8] = include_bytes!("fixtures/0-manifest.bin");
    const FIRST: &[u8] = include_bytes!("fixtures/0-layer-0.bin");
    const SECOND: &[u8] = include_bytes!("fixtures/0-layer-1.bin");

    fn private_tempdir() -> tempfile::TempDir {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir_in("/tmp").unwrap();
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn setup() -> (tempfile::TempDir, Mooncake, UnixListener) {
        let dir = private_tempdir();
        let store =
            Mooncake::new(&ExternalPrefixConfig::new(dir.path().to_owned()), layout()).unwrap();
        let socket = UnixListener::bind(&store.path).unwrap();
        (dir, store, socket)
    }

    #[test]
    fn capacity_accounts_for_manifest_and_one_cached_chunk() {
        let dir = private_tempdir();
        let mut config = ExternalPrefixConfig::new(dir.path().to_owned());
        config.staging_bytes = MANIFEST.len() + FIRST.len() + SECOND.len() - 1;
        assert!(Mooncake::new(&config, layout()).is_err());
        config.staging_bytes += 1;
        let mut store = Mooncake::new(&config, layout()).unwrap();
        let listener = UnixListener::bind(&store.path).unwrap();
        let peer = std::thread::spawn(move || {
            exchange(&listener, b"MCL1", &[], &[&b"OKAY"[..], MANIFEST].concat());
        });
        let first = fixture_spec(None);
        let second = fixture_spec(Some(&first));
        let hit = store.lookup(&[first, second], 10).unwrap();
        assert_eq!(hit.chunks, 1);
        store.release(hit.generation);
        peer.join().unwrap();
    }

    fn exchange(listener: &UnixListener, op: &[u8], body: &[u8], reply: &[u8]) {
        let (mut socket, _) = listener.accept().unwrap();
        let mut data = vec![0; 44 + body.len()];
        socket.read_exact(&mut data).unwrap();
        assert_eq!(&data[..4], op);
        assert_eq!(&data[4..36], fixture_spec(None).key());
        assert_eq!(&data[36..44], &[0, 0, 0, 2, 0, 0, 0, 144]);
        assert_eq!(&data[44..], body);
        socket.write_all(reply).unwrap();
    }

    #[test]
    fn stalled_lookup_releases_the_connection_and_allows_retry() {
        let (_dir, mut store, listener) = setup();
        let chain = [fixture_spec(None)];
        // Queue the connection without ever replying. A timeout must drop
        // the socket, not leave the next generation waiting for this peer.
        store.timeout = Duration::from_millis(100);
        assert!(matches!(store.lookup(&chain, 10), Err(StoreError::Io)));
        listener.set_nonblocking(true).unwrap();
        let (mut stale, _) = listener.accept().unwrap();
        stale.set_nonblocking(true).unwrap();
        let mut request = Vec::new();
        stale.read_to_end(&mut request).unwrap();
        assert_eq!(request.len(), 44);
        assert_eq!(&request[..4], b"MCL1");

        listener.set_nonblocking(false).unwrap();
        store.timeout = Duration::from_secs(2);
        let peer = std::thread::spawn(move || {
            exchange(&listener, b"MCL1", &[], b"MISS");
        });
        let retry = store.lookup(&chain, 10).unwrap();
        assert_eq!(retry.chunks, 0);
        store.release(retry.generation);
        peer.join().unwrap();
    }

    #[test]
    fn conflicting_manifest_is_not_a_transient_miss() {
        let (_dir, mut store, listener) = setup();
        let peer = std::thread::spawn(move || {
            exchange(
                &listener,
                b"MCP1",
                &[MANIFEST, FIRST, SECOND].concat(),
                b"CONF",
            );
        });
        let id = store
            .begin(fixture_spec(None), MANIFEST.into(), 10)
            .unwrap();
        store.write(id, 0, FIRST.into()).unwrap();
        store.write(id, 1, SECOND.into()).unwrap();
        assert_eq!(store.commit(id), Err(StoreError::Conflict));
        store.cancel(id);
        assert_eq!(store.commit(id), Err(StoreError::Inactive));
        peer.join().unwrap();
    }

    #[test]
    fn complete_publication_and_single_batched_fetch() {
        let (_dir, mut store, listener) = setup();
        let peer = std::thread::spawn(move || {
            exchange(
                &listener,
                b"MCP1",
                &[MANIFEST, FIRST, SECOND].concat(),
                b"OKAY",
            );
            exchange(&listener, b"MCL1", &[], &[&b"OKAY"[..], MANIFEST].concat());
            exchange(
                &listener,
                b"MCG1",
                MANIFEST,
                &[&b"OKAY"[..], FIRST, SECOND].concat(),
            );
        });
        let spec = fixture_spec(None);
        let id = store.begin(spec.clone(), MANIFEST.into(), 10).unwrap();
        store.write(id, 1, SECOND.into()).unwrap();
        assert_eq!(store.commit(id), Err(StoreError::Incomplete));
        assert_eq!(store.write(id, 0, SECOND.into()), Err(StoreError::Invalid));
        store.write(id, 0, FIRST.into()).unwrap();
        store.commit(id).unwrap();
        let hit = store.lookup(&[spec], 10).unwrap();
        assert_eq!(hit.chunks, 1);
        assert_eq!(
            store.fetch(hit.generation, 0, 0, 143),
            Err(StoreError::Limit)
        );
        for (i, bytes) in [FIRST, SECOND].iter().enumerate() {
            assert_eq!(
                &*store.fetch(hit.generation, 0, i, 144).unwrap(),
                &bytes[136..]
            );
        }
        store.release(hit.generation);
        assert_eq!(
            store.fetch(hit.generation, 0, 1, 144),
            Err(StoreError::Inactive)
        );
        peer.join().unwrap();
    }

    #[test]
    fn eviction_corruption_and_short_read_do_not_supply_payloads() {
        let (_dir, mut store, listener) = setup();
        let peer = std::thread::spawn(move || {
            for reply in [
                b"MISS".to_vec(),
                [&b"OKAY"[..], SECOND, SECOND].concat(),
                b"OKAY".to_vec(),
            ] {
                exchange(&listener, b"MCL1", &[], &[&b"OKAY"[..], MANIFEST].concat());
                exchange(&listener, b"MCG1", MANIFEST, &reply);
            }
        });
        for expected in [StoreError::Miss, StoreError::Invalid, StoreError::Io] {
            let hit = store.lookup(&[fixture_spec(None)], 10).unwrap();
            assert_eq!(store.fetch(hit.generation, 0, 0, 144), Err(expected));
            store.cancel(hit.generation);
        }
        peer.join().unwrap();
    }
}
