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

//! Collection, expiry and quota of the filesystem tier (issue #3699): what
//! [`FsAdapter`] removes and when. Every mutating function here runs under
//! the directory lock taken by `FsAdapter::locked`.

use super::{FsAdapter, MANIFEST, Operation, Recovery, age};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// One chunk directory as the collector sees it.
pub(super) struct ChunkDir {
    path: PathBuf,
    bytes: u64,
    /// Manifest modification time (refreshed by every lookup hit), `None`
    /// for an unpublished generation.
    published: Option<SystemTime>,
    dir_age: Duration,
}

impl FsAdapter {
    /// Bytes currently held, temporary files included.
    pub fn used_bytes(&self) -> io::Result<u64> {
        let mut total: u64 = self
            .chunk_dirs(SystemTime::now())?
            .iter()
            .map(|c| c.bytes)
            .sum();
        for entry in fs::read_dir(self.root.join("tmp"))? {
            total += entry?.metadata().map(|m| m.len()).unwrap_or(0);
        }
        Ok(total)
    }

    pub(super) fn chunk_dirs(&self, now: SystemTime) -> io::Result<Vec<ChunkDir>> {
        let mut dirs = Vec::new();
        // Links are skipped, never followed: a link planted under `chunks`
        // must not lead the collector or the quota outside the store.
        for fan in fs::read_dir(self.root.join("chunks"))? {
            let fan = fan?;
            if !fan.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let Ok(entries) = fs::read_dir(fan.path()) else {
                continue;
            };
            for entry in entries {
                let entry = entry?;
                // `DirEntry::metadata` does not follow a link.
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                if !meta.is_dir() {
                    continue;
                }
                let path = entry.path();
                let (mut bytes, mut published) = (0, None);
                if let Ok(files) = fs::read_dir(&path) {
                    for file in files.flatten() {
                        let Ok(file_meta) = file.metadata() else {
                            continue;
                        };
                        bytes += file_meta.len();
                        if file.file_name() == MANIFEST {
                            published = Some(file_meta.modified().unwrap_or(now));
                        }
                    }
                }
                dirs.push(ChunkDir {
                    path,
                    bytes,
                    published,
                    dir_age: age(&meta, now),
                });
            }
        }
        Ok(dirs)
    }

    /// Remove stale temporary files, abandoned generations and expired
    /// chunks. Caller holds the lock.
    pub(super) fn collect(&mut self, now: SystemTime) -> io::Result<Recovery> {
        let mut recovery = Recovery::default();
        for entry in fs::read_dir(self.root.join("tmp"))? {
            let entry = entry?;
            let own = entry
                .file_name()
                .to_string_lossy()
                .starts_with(&format!("{}.", self.instance));
            let stale = entry
                .metadata()
                .map(|m| age(&m, now) >= self.limits.lease)
                .unwrap_or(true);
            if !own && stale && fs::remove_file(entry.path()).is_ok() {
                recovery.temp_files += 1;
            }
        }
        for chunk in self.chunk_dirs(now)? {
            let abandoned = chunk.published.is_none()
                && chunk.dir_age >= self.limits.lease
                && !self.writes_into(&chunk.path);
            let expired = chunk
                .published
                .is_some_and(|at| now.duration_since(at).unwrap_or_default() >= self.limits.ttl);
            if abandoned && fs::remove_dir_all(&chunk.path).is_ok() {
                recovery.abandoned_chunks += 1;
            } else if expired && Self::remove_chunk(&chunk.path).is_ok() {
                recovery.expired_chunks += 1;
            }
        }
        Ok(recovery)
    }

    /// Whether one of this adapter's own open writers targets `dir`.
    pub(super) fn writes_into(&self, dir: &Path) -> bool {
        self.leases.values().any(|(_, op)| match op {
            Operation::Writer(w) => self.chunk_dir(&w.spec.key()) == dir,
            Operation::Reader(_) => false,
        })
    }

    /// Unpublish first, so a concurrent reader sees a miss, never a chunk
    /// with some shards gone.
    pub(super) fn remove_chunk(dir: &Path) -> io::Result<()> {
        match fs::remove_file(dir.join(MANIFEST)) {
            Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err),
            _ => {}
        }
        fs::remove_dir_all(dir)
    }

    /// Make room for `need` more bytes: collect, then evict published chunks
    /// least recently looked up first. Caller holds the lock.
    pub(super) fn make_room(&mut self, need: u64, keep: &Path) -> io::Result<bool> {
        if need > self.limits.quota_bytes {
            return Ok(false);
        }
        let now = SystemTime::now();
        self.collect(now)?;
        let mut used = self.used_bytes()?;
        if used + need <= self.limits.quota_bytes {
            return Ok(true);
        }
        let mut victims: Vec<_> = self
            .chunk_dirs(now)?
            .into_iter()
            .filter(|c| c.path != keep && !self.writes_into(&c.path))
            .filter_map(|c| c.published.map(|at| (at, c)))
            .collect();
        victims.sort_by_key(|(at, _)| *at);
        for (_, victim) in victims {
            if used + need <= self.limits.quota_bytes {
                break;
            }
            if Self::remove_chunk(&victim.path).is_ok() {
                used = used.saturating_sub(victim.bytes);
            }
        }
        Ok(used + need <= self.limits.quota_bytes)
    }

    /// Remove files a committed chunk does not name (shards of a generation
    /// that crashed before its manifest). Caller holds the lock.
    pub(super) fn remove_unreferenced(&self, dir: &Path, keep: &[std::ffi::OsString]) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if !keep.contains(&entry.file_name()) {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}
