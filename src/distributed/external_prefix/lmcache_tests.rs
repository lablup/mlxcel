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

use super::*;
use crate::distributed::external_prefix::codec::{
    encode_manifest, encode_shard,
    tests::{identity, layout},
};
use crate::distributed::external_prefix::config::ExternalPrefixArgs;
use std::io::{Read, Write};
use std::os::unix::net::{UnixListener, UnixStream as Peer};
use std::thread;

fn spec(parent: Option<&ChunkSpec>) -> ChunkSpec {
    ChunkSpec::new(
        identity(),
        super::super::codec::Layout {
            chunk_tokens: 256,
            ..layout()
        },
        parent,
        &[7; 256],
        [1; 32],
        [2; 32],
    )
    .unwrap()
}

fn bridge() -> (tempfile::TempDir, LmCache, UnixListener) {
    use std::os::unix::fs::PermissionsExt;
    // Keep sun_path short even when the build tree has a long TMPDIR.
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let mut config = ExternalPrefixConfig::new(dir.path().into());
    config.restore_timeout = Duration::from_secs(5);
    let adapter = LmCache::new(&config).unwrap();
    let listener = UnixListener::bind(&adapter.path).unwrap();
    (dir, adapter, listener)
}

fn request(listener: &UnixListener, op: &[u8; 4], spec: &ChunkSpec) -> Peer {
    let (mut conn, _) = listener.accept().unwrap();
    let mut header = [0; 40];
    conn.read_exact(&mut header).unwrap();
    assert_eq!(&header[..4], op);
    assert_eq!(
        &header[4..8],
        &(frame_size(spec).unwrap() as u32).to_be_bytes()
    );
    assert_eq!(&header[8..], &spec.key());
    conn
}

fn stage(adapter: &mut LmCache, spec: &ChunkSpec) -> Generation {
    let (refs, shards): (Vec<_>, Vec<_>) = (0..spec.shard_count())
        .map(|i| encode_shard(spec, i, &vec![i as u8; spec.payload_bytes()]).unwrap())
        .unzip();
    let id = adapter
        .begin(
            spec.clone(),
            encode_manifest(spec, &refs).unwrap().into(),
            10,
        )
        .unwrap();
    assert_eq!(adapter.commit(id), Err(StoreError::Incomplete));
    for (i, bytes) in shards.into_iter().enumerate().rev() {
        adapter.write(id, i, bytes.into()).unwrap();
    }
    id
}

#[test]
fn contiguous_only_owned_checked_and_released() {
    let (_dir, mut adapter, listener) = bridge();
    let first = spec(None);
    let second = spec(Some(&first));
    let third = spec(Some(&second));
    let chain = [first.clone(), second.clone(), third];
    let writer = stage(&mut adapter, &first);
    let service = thread::spawn(move || {
        let mut put = request(&listener, b"XPP1", &first);
        let mut frame = vec![0; frame_size(&first).unwrap()];
        put.read_exact(&mut frame).unwrap();
        put.write_all(b"OKAY").unwrap();
        for mode in 0..3 {
            let mut get = request(&listener, b"XPG1", &first);
            if mode == 1 {
                *frame.last_mut().unwrap() ^= 1;
            } else if mode == 2 {
                frame[4] ^= 1;
            }
            get.write_all(b"OKAY").unwrap();
            get.write_all(&frame).unwrap();
            if mode == 0 {
                request(&listener, b"XPG1", &second)
                    .write_all(b"MISS")
                    .unwrap();
            }
        }
    });
    adapter.commit(writer).unwrap();
    let hit = adapter.lookup(&chain, 10).unwrap();
    assert_eq!(hit.chunks, 1);
    let id = hit.generation;
    assert_eq!(adapter.fetch(id, 1, 0, usize::MAX), Err(StoreError::Miss));
    assert_eq!(adapter.fetch(id, 0, 1, 1), Err(StoreError::Limit));
    let owned = adapter.fetch(id, 0, 1, usize::MAX).unwrap();
    adapter.release(id);
    assert_eq!(
        adapter.fetch(id, 0, 1, usize::MAX),
        Err(StoreError::Inactive)
    );
    assert_eq!(&*owned, vec![1; chain[0].payload_bytes()]);
    let corrupt = adapter.lookup(&chain[..1], 10).unwrap();
    assert_eq!(
        adapter.fetch(corrupt.generation, 0, 1, usize::MAX),
        Err(StoreError::Invalid)
    );
    adapter.cancel(corrupt.generation);
    assert!(matches!(
        adapter.lookup(&chain[..1], 10),
        Err(StoreError::Invalid)
    ));
    service.join().unwrap();
}

#[test]
fn stalled_bridge_does_not_pin_a_generation() {
    let (_dir, mut adapter, listener) = bridge();
    adapter.timeout = Duration::from_millis(30);
    let chain = [spec(None)];
    assert!(matches!(adapter.lookup(&chain, 10), Err(StoreError::Io)));
    drop(listener);
    let id = stage(&mut adapter, &chain[0]);
    assert_eq!(adapter.commit(id), Err(StoreError::Io));
    // A failed commit releases the active writer slot immediately without
    // requiring a separate cancel call.
    adapter.capacity = frame_size(&chain[0]).unwrap() - 1;
    let hit = adapter.lookup(&chain, 10).unwrap();
    assert_eq!(hit.chunks, 0);
    adapter.release(hit.generation);
}

#[test]
fn corrupt_later_manifest_preserves_verified_prefix() {
    let (_dir, mut adapter, listener) = bridge();
    let first = spec(None);
    let second = spec(Some(&first));
    let chain = [first.clone(), second.clone()];
    let writer = stage(&mut adapter, &first);
    let service = thread::spawn(move || {
        let mut put = request(&listener, b"XPP1", &first);
        let mut frame = vec![0; frame_size(&first).unwrap()];
        put.read_exact(&mut frame).unwrap();
        put.write_all(b"OKAY").unwrap();

        let mut get0 = request(&listener, b"XPG1", &first);
        get0.write_all(b"OKAY").unwrap();
        get0.write_all(&frame).unwrap();

        let mut bad = frame;
        bad[4] ^= 1;
        let mut get1 = request(&listener, b"XPG1", &second);
        get1.write_all(b"OKAY").unwrap();
        get1.write_all(&bad).unwrap();
    });
    adapter.commit(writer).unwrap();
    let hit = adapter.lookup(&chain, 10).unwrap();
    assert_eq!(hit.chunks, 1);
    let owned = adapter.fetch(hit.generation, 0, 1, usize::MAX).unwrap();
    assert_eq!(&*owned, vec![1; chain[0].payload_bytes()]);
    adapter.release(hit.generation);
    service.join().unwrap();
}

#[test]
fn lmcache_is_explicit_and_rejects_inapplicable_options() {
    let args = ExternalPrefixArgs {
        external_prefix_lmcache_dir: Some("/bridge".into()),
        ..Default::default()
    };
    assert!(args.resolve().unwrap().unwrap().lmcache);
    for bad in [
        ExternalPrefixArgs {
            external_prefix_dir: Some("/cache".into()),
            ..args.clone()
        },
        ExternalPrefixArgs {
            external_prefix_ttl_seconds: Some(1),
            ..args.clone()
        },
        ExternalPrefixArgs {
            external_prefix_quota_bytes: Some(1),
            ..args.clone()
        },
        ExternalPrefixArgs {
            external_prefix_chunk_tokens: Some(128),
            ..args
        },
    ] {
        assert!(bad.resolve().is_err());
    }
}
