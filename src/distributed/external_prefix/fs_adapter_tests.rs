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

//! Durability and fault-injection coverage of the filesystem tier (issue
//! #3699): atomic publication with the manifest last, restart recovery,
//! quota, expiry, duplicate and conflicting writers, corruption.

use super::super::codec::{encode_manifest, encode_shard, tests::fixture_spec};
use super::*;
use crate::distributed::external_prefix::private_tempdir;
use std::fs::File;

const TTL: u64 = 60;

fn limits() -> FsLimits {
    FsLimits {
        quota_bytes: 1 << 20,
        ..FsLimits::default()
    }
}

fn open(dir: &Path, limits: FsLimits) -> FsAdapter {
    FsAdapter::open(dir, limits).unwrap().0
}

/// Encoded manifest and shard objects of `spec` with every payload byte
/// `value`.
fn objects(spec: &ChunkSpec, value: u8) -> (Box<[u8]>, Vec<Box<[u8]>>) {
    let payload = vec![value; spec.payload_bytes()];
    let (refs, shards): (Vec<_>, Vec<_>) = (0..spec.shard_count())
        .map(|i| encode_shard(spec, i, &payload).unwrap())
        .unzip();
    (
        encode_manifest(spec, &refs).unwrap().into(),
        shards.into_iter().map(Into::into).collect(),
    )
}

/// Begin and write every shard, leaving the writer uncommitted.
fn staged(store: &mut FsAdapter, spec: &ChunkSpec, value: u8) -> Generation {
    let (manifest, shards) = objects(spec, value);
    let writer = store.begin(spec.clone(), manifest, TTL).unwrap();
    for (i, shard) in shards.into_iter().enumerate() {
        store.write(writer, i, shard).unwrap();
    }
    writer
}

fn publish(store: &mut FsAdapter, spec: &ChunkSpec, value: u8) {
    let writer = staged(store, spec, value);
    store.commit(writer).unwrap();
}

fn coverage(store: &mut FsAdapter, chain: &[ChunkSpec]) -> usize {
    let hit = store.lookup(chain, TTL).unwrap();
    store.release(hit.generation);
    hit.chunks
}

fn chain3() -> [ChunkSpec; 3] {
    let first = fixture_spec(None);
    let second = fixture_spec(Some(&first));
    let third = fixture_spec(Some(&second));
    [first, second, third]
}

/// Every regular file under `dir`, relative, sorted.
fn files(dir: &Path) -> Vec<String> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<String>) {
        for entry in fs::read_dir(dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else {
                out.push(path.strip_prefix(base).unwrap().display().to_string());
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

#[test]
fn a_second_process_reads_what_the_first_committed() {
    let dir = private_tempdir();
    let [first, second, _] = chain3();
    {
        let mut writer = open(dir.path(), limits());
        publish(&mut writer, &first, 11);
        publish(&mut writer, &second, 12);
        assert_eq!(writer.temp_files().unwrap(), 0);
        assert_eq!(writer.open_handles(), 0);
    }
    // A fresh adapter over the same directory stands in for the restarted
    // serving process: nothing is shared but the files.
    let (mut reader, recovery) = FsAdapter::open(dir.path(), limits()).unwrap();
    assert_eq!(recovery, Recovery::default());
    let chain = [first.clone(), second.clone()];
    let hit = reader.lookup(&chain, TTL).unwrap();
    assert_eq!(hit.chunks, 2);
    for (chunk, value) in [(0, 11u8), (1, 12u8)] {
        for shard in 0..first.shard_count() {
            let payload = reader
                .fetch(hit.generation, chunk, shard, usize::MAX)
                .unwrap();
            assert_eq!(&*payload, vec![value; first.payload_bytes()]);
        }
    }
    assert_eq!(
        reader.fetch(hit.generation, 0, 0, 4),
        Err(StoreError::Limit),
        "the byte limit is checked before the object is read"
    );
    reader.release(hit.generation);
    assert_eq!(reader.open_handles(), 0);
}

#[cfg(unix)]
#[test]
fn the_tier_is_private() {
    use std::os::unix::fs::PermissionsExt;
    let dir = private_tempdir();
    let mut store = open(dir.path(), limits());
    let spec = fixture_spec(None);
    publish(&mut store, &spec, 1);
    let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode(store.root()), 0o700);
    assert_eq!(mode(&store.root().join("chunks")), 0o700);
    let chunk = store.chunk_dir(&spec.key());
    assert_eq!(mode(&chunk), 0o700);
    for entry in fs::read_dir(&chunk).unwrap().flatten() {
        assert_eq!(mode(&entry.path()), 0o600, "{:?}", entry.path());
    }
}

#[test]
fn a_crash_before_the_manifest_commit_is_never_a_hit_and_is_collected() {
    let dir = private_tempdir();
    let spec = fixture_spec(None);
    {
        let mut crashed = open(dir.path(), limits());
        // Every object is durable, the manifest is not: the process dies
        // between the object writes and the commit.
        staged(&mut crashed, &spec, 5);
        // A torn temporary file from the same crash.
        fs::write(crashed.root().join("tmp").join("999-dead.1.tmp"), b"torn").unwrap();
        assert!(!files(crashed.root()).is_empty());
    }
    // Within the lease the generation may still belong to a live writer, so
    // it is kept, but it is not visible.
    let mut patient = open(dir.path(), limits());
    assert_eq!(coverage(&mut patient, std::slice::from_ref(&spec)), 0);
    drop(patient);
    // After the lease the restart collects it.
    let (mut restarted, recovery) = FsAdapter::open(
        dir.path(),
        FsLimits {
            lease: Duration::ZERO,
            ..limits()
        },
    )
    .unwrap();
    assert_eq!(recovery.abandoned_chunks, 1);
    assert_eq!(recovery.temp_files, 1);
    assert_eq!(coverage(&mut restarted, std::slice::from_ref(&spec)), 0);
    assert_eq!(files(restarted.root()), vec![".lock".to_string()]);
    assert_eq!(restarted.used_bytes().unwrap(), 0);
    // The same chunk publishes cleanly afterwards.
    publish(&mut restarted, &spec, 5);
    assert_eq!(coverage(&mut restarted, std::slice::from_ref(&spec)), 1);
}

#[test]
fn coverage_stops_at_a_missing_middle_chunk() {
    let dir = private_tempdir();
    let mut store = open(dir.path(), limits());
    let chain = chain3();
    publish(&mut store, &chain[0], 1);
    publish(&mut store, &chain[2], 3);
    let hit = store.lookup(&chain, TTL).unwrap();
    assert_eq!(hit.chunks, 1, "the hole at chunk 1 ends the chain");
    assert_eq!(
        store.fetch(hit.generation, 1, 0, usize::MAX),
        Err(StoreError::Miss)
    );
    store.release(hit.generation);
    // A chain that skips a parent is refused outright.
    let skipped = [chain[0].clone(), chain[2].clone()];
    assert!(matches!(
        store.lookup(&skipped, TTL),
        Err(StoreError::Invalid)
    ));
}

#[test]
fn duplicate_writers_converge_and_conflicting_content_is_refused() {
    let dir = private_tempdir();
    let spec = fixture_spec(None);
    // Two processes share the directory.
    let mut a = open(dir.path(), limits());
    let mut b = open(dir.path(), limits());
    let first = staged(&mut a, &spec, 7);
    let duplicate = staged(&mut b, &spec, 7);
    let conflict = staged(&mut b, &spec, 8);
    assert_eq!(coverage(&mut a, std::slice::from_ref(&spec)), 0);
    a.commit(first).unwrap();
    b.commit(duplicate).unwrap();
    assert_eq!(b.commit(conflict), Err(StoreError::Conflict));
    // The committed content is the first writer's, intact.
    let hit = b.lookup(std::slice::from_ref(&spec), TTL).unwrap();
    assert_eq!(hit.chunks, 1);
    for shard in 0..spec.shard_count() {
        let payload = b.fetch(hit.generation, 0, shard, usize::MAX).unwrap();
        assert_eq!(&*payload, vec![7; spec.payload_bytes()]);
    }
    b.release(hit.generation);
    // The refused writer left nothing behind.
    let expected = 1 + spec.shard_count();
    let chunk_files = fs::read_dir(b.chunk_dir(&spec.key())).unwrap().count();
    assert_eq!(chunk_files, expected);
    assert_eq!(b.temp_files().unwrap(), 0);
    assert_eq!(a.open_handles() + b.open_handles(), 0);
}

#[test]
fn a_cancelled_duplicate_writer_never_breaks_the_other_writers_chunk() {
    let dir = private_tempdir();
    let spec = fixture_spec(None);
    let mut a = open(dir.path(), limits());
    let mut b = open(dir.path(), limits());
    // `b` finds every shard `a` wrote already present; giving up must not
    // remove them, or `a` would publish a manifest naming missing files.
    let first = staged(&mut a, &spec, 7);
    let duplicate = staged(&mut b, &spec, 7);
    b.cancel(duplicate);
    a.commit(first).unwrap();
    let hit = a.lookup(std::slice::from_ref(&spec), TTL).unwrap();
    assert_eq!(hit.chunks, 1);
    for shard in 0..spec.shard_count() {
        let payload = a.fetch(hit.generation, 0, shard, usize::MAX).unwrap();
        assert_eq!(&*payload, vec![7; spec.payload_bytes()]);
    }
    a.release(hit.generation);

    // Shards that did vanish before the commit (an identical writer that
    // replaced them and then gave up) are refused, never published.
    let other = fixture_spec(Some(&spec));
    let writer = staged(&mut a, &other, 9);
    let victim = fs::read_dir(a.chunk_dir(&other.key()))
        .unwrap()
        .flatten()
        .next()
        .unwrap()
        .path();
    fs::remove_file(victim).unwrap();
    assert_eq!(a.commit(writer), Err(StoreError::Incomplete));
    assert!(!a.chunk_dir(&other.key()).join(MANIFEST).exists());
    assert_eq!(a.open_handles() + b.open_handles(), 0);
    assert_eq!(a.temp_files().unwrap(), 0);
}

#[test]
fn simultaneous_readers_in_two_processes_see_verified_bytes_or_a_miss() {
    let dir = private_tempdir();
    let chain = chain3();
    {
        let mut writer = open(dir.path(), limits());
        for (spec, value) in chain.iter().zip([1u8, 2, 3]) {
            publish(&mut writer, spec, value);
        }
    }
    // Two adapters over one directory stand in for two serving processes;
    // a third keeps unpublishing and republishing the last chunk meanwhile.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let churn = {
        let (path, spec, stop) = (dir.path().to_path_buf(), chain[2].clone(), stop.clone());
        std::thread::spawn(move || {
            let mut store = open(&path, limits());
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                store.discard(&spec);
                publish(&mut store, &spec, 3);
            }
        })
    };
    let readers: Vec<_> = (0..2)
        .map(|_| {
            let (path, chain) = (dir.path().to_path_buf(), chain.clone());
            std::thread::spawn(move || {
                let mut store = open(&path, limits());
                for _ in 0..50 {
                    let hit = store.lookup(&chain, TTL).unwrap();
                    assert!(hit.chunks >= 2, "the stable prefix is always found");
                    for (chunk, value) in (0..hit.chunks).zip([1u8, 2, 3]) {
                        for shard in 0..chain[chunk].shard_count() {
                            match store.fetch(hit.generation, chunk, shard, usize::MAX) {
                                Ok(payload) => {
                                    assert_eq!(&*payload, vec![value; chain[chunk].payload_bytes()])
                                }
                                // Only the churned chunk may vanish mid-read.
                                Err(StoreError::Miss) if chunk == 2 => {}
                                Err(err) => panic!("chunk {chunk} shard {shard}: {err:?}"),
                            }
                        }
                    }
                    store.release(hit.generation);
                }
                assert_eq!(store.open_handles(), 0);
            })
        })
        .collect();
    // How often a reader caught the churned chunk whole is timing; what
    // matters is that no read ever returned unverified bytes or an error.
    for reader in readers {
        reader.join().unwrap();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    churn.join().unwrap();
    let mut store = open(dir.path(), limits());
    assert_eq!(coverage(&mut store, &chain), 3);
    assert_eq!(store.temp_files().unwrap(), 0);
}

#[test]
fn a_wrong_revision_or_namespace_is_a_miss() {
    use super::super::codec::tests::{identity, layout};
    use super::super::codec::{ChunkSpec, Identity};
    let dir = private_tempdir();
    let mut store = open(dir.path(), limits());
    let tokens = [0x01020304, -7];
    let spec_for = |identity: Identity<'_>| {
        ChunkSpec::new(identity, layout(), None, &tokens, [1; 32], [3; 32]).unwrap()
    };
    let published = spec_for(identity());
    publish(&mut store, &published, 9);
    assert_eq!(coverage(&mut store, std::slice::from_ref(&published)), 1);
    for other in [
        Identity {
            namespace: b"private-B",
            ..identity()
        },
        Identity {
            weights_revision: b"weights:ac",
            ..identity()
        },
        Identity {
            tokenizer_revision: b"tok:v4",
            ..identity()
        },
    ] {
        let spec = spec_for(other);
        assert_ne!(spec.key(), published.key());
        assert_eq!(coverage(&mut store, std::slice::from_ref(&spec)), 0);
    }
}

#[test]
fn corrupted_lengths_and_bytes_are_rejected() {
    let dir = private_tempdir();
    let mut store = open(dir.path(), limits());
    let [first, second, _] = chain3();
    publish(&mut store, &first, 1);
    publish(&mut store, &second, 2);
    let shard_of = |store: &FsAdapter, spec: &ChunkSpec, index: usize| {
        fs::read_dir(store.chunk_dir(&spec.key()))
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(&format!("{index}."))
            })
            .unwrap()
    };
    // A truncated shard and a shard with a flipped payload byte.
    let truncated = shard_of(&store, &first, 0);
    let bytes = fs::read(&truncated).unwrap();
    fs::write(&truncated, &bytes[..bytes.len() - 1]).unwrap();
    let flipped = shard_of(&store, &first, 1);
    let mut bytes = fs::read(&flipped).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&flipped, &bytes).unwrap();
    // A shard grown past its object size is refused from its length alone.
    let grown = shard_of(&store, &second, 0);
    let mut bytes = fs::read(&grown).unwrap();
    bytes.extend_from_slice(&[0; 64]);
    fs::write(&grown, &bytes).unwrap();
    let chain = [first.clone(), second.clone()];
    let hit = store.lookup(&chain, TTL).unwrap();
    assert_eq!(hit.chunks, 2, "manifests are intact");
    for (chunk, shard) in [(0, 0), (0, 1), (1, 0)] {
        assert_eq!(
            store.fetch(hit.generation, chunk, shard, usize::MAX),
            Err(StoreError::Invalid)
        );
    }
    store.release(hit.generation);
    // A manifest with a wrong length, and one grown past the size bound, end
    // the chain at that chunk.
    let manifest = store.chunk_dir(&second.key()).join(MANIFEST);
    let bytes = fs::read(&manifest).unwrap();
    fs::write(&manifest, &bytes[..bytes.len() - 3]).unwrap();
    assert_eq!(coverage(&mut store, &chain), 1);
    // A damaged manifest is unpublished, so the chunk can be written again
    // rather than conflicting with the damaged copy forever.
    assert!(!store.chunk_dir(&second.key()).exists());
    publish(&mut store, &second, 2);
    assert_eq!(coverage(&mut store, &chain), 2);
    fs::write(&manifest, vec![0u8; MAX_MANIFEST_BYTES as usize + 1]).unwrap();
    assert_eq!(coverage(&mut store, &chain), 1);
    publish(&mut store, &second, 2);
    // A reader that hits damaged shard bytes discards the chunk the same way.
    store.discard(&first);
    assert_eq!(coverage(&mut store, &chain), 0);
    publish(&mut store, &first, 1);
    assert_eq!(coverage(&mut store, &chain), 2);
    // A writer cannot stage a malformed shard either.
    let third = fixture_spec(Some(&second));
    let (manifest, _) = objects(&third, 3);
    let writer = store.begin(third, manifest, TTL).unwrap();
    assert_eq!(
        store.write(writer, 0, vec![0u8; 4].into()),
        Err(StoreError::Invalid)
    );
    assert_eq!(store.commit(writer), Err(StoreError::Incomplete));
    store.release(writer);
    assert_eq!(store.open_handles(), 0);
}

#[test]
fn quota_evicts_the_coldest_chunk_and_refuses_what_cannot_fit() {
    let dir = private_tempdir();
    let chain = chain3();
    // Size the quota from a real chunk so the test tracks the codec.
    let one_chunk = {
        let probe = private_tempdir();
        let mut store = open(probe.path(), limits());
        publish(&mut store, &chain[0], 1);
        store.used_bytes().unwrap()
    };
    let begin_estimate = |spec: &ChunkSpec| {
        objects(spec, 0).0.len() as u64
            + (spec.payload_bytes() as u64 + 256) * spec.shard_count() as u64
    };
    // Room for two stored chunks plus the admission estimate of a third.
    let two = FsLimits {
        quota_bytes: one_chunk + begin_estimate(&chain[1]),
        ..limits()
    };
    let mut store = open(dir.path(), two);
    publish(&mut store, &chain[0], 1);
    publish(&mut store, &chain[1], 2);
    assert_eq!(coverage(&mut store, &chain), 2);
    // Make the root the most recently used, then publish a third chunk: the
    // colder second chunk is evicted, the root survives.
    let later = SystemTime::now() + Duration::from_secs(5);
    File::options()
        .write(true)
        .open(store.chunk_dir(&chain[0].key()).join(MANIFEST))
        .unwrap()
        .set_modified(later)
        .unwrap();
    publish(&mut store, &chain[2], 3);
    assert!(store.used_bytes().unwrap() <= two.quota_bytes);
    assert_eq!(coverage(&mut store, &chain), 1, "chunk 1 was evicted");
    assert!(store.chunk_dir(&chain[2].key()).join(MANIFEST).exists());
    // A chunk larger than the whole quota is refused and leaves nothing.
    let tiny = private_tempdir();
    let mut store = open(
        tiny.path(),
        FsLimits {
            quota_bytes: 16,
            ..limits()
        },
    );
    let (manifest, _) = objects(&chain[0], 1);
    assert_eq!(
        store.begin(chain[0].clone(), manifest, TTL).err(),
        Some(StoreError::Limit)
    );
    assert_eq!(files(store.root()), vec![".lock".to_string()]);
    assert_eq!(store.open_handles(), 0);
}

#[test]
fn chunks_expire_and_a_fetch_after_expiry_misses() {
    let dir = private_tempdir();
    let spec = fixture_spec(None);
    let mut store = open(dir.path(), limits());
    publish(&mut store, &spec, 4);
    let hit = store.lookup(std::slice::from_ref(&spec), TTL).unwrap();
    assert_eq!(hit.chunks, 1);
    // The chunk expires and is collected between the lookup and the fetch.
    let old = SystemTime::now() - Duration::from_secs(3600);
    File::options()
        .write(true)
        .open(store.chunk_dir(&spec.key()).join(MANIFEST))
        .unwrap()
        .set_modified(old)
        .unwrap();
    let short = FsLimits {
        ttl: Duration::from_secs(60),
        ..limits()
    };
    let (mut other, recovery) = FsAdapter::open(dir.path(), short).unwrap();
    assert_eq!(recovery.expired_chunks, 1);
    assert_eq!(
        store.fetch(hit.generation, 0, 0, usize::MAX),
        Err(StoreError::Miss),
        "a hit is not a guarantee against later eviction"
    );
    store.release(hit.generation);
    assert_eq!(coverage(&mut other, std::slice::from_ref(&spec)), 0);
    assert_eq!(other.used_bytes().unwrap(), 0);
}

#[test]
fn handles_are_bounded_released_idempotently_and_cancel_cleans_up() {
    let dir = private_tempdir();
    let spec = fixture_spec(None);
    let mut store = open(
        dir.path(),
        FsLimits {
            max_generations: 1,
            ..limits()
        },
    );
    let writer = staged(&mut store, &spec, 6);
    assert_eq!(
        store.lookup(std::slice::from_ref(&spec), TTL).err(),
        Some(StoreError::Limit)
    );
    store.cancel(writer);
    store.release(writer);
    assert_eq!(store.commit(writer), Err(StoreError::Inactive));
    assert_eq!(store.open_handles(), 0);
    assert_eq!(files(store.root()), vec![".lock".to_string()]);
    // A zero lease is not a handle.
    assert_eq!(
        store.lookup(std::slice::from_ref(&spec), 0).err(),
        Some(StoreError::Limit)
    );
}
