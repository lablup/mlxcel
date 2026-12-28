// Copyright 2026 Lablup Inc.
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

//! SHA-256 of weight files, remembered between processes (issue #4588).
//!
//! Hashing a checkpoint takes as long as reading it, which a server start
//! must not do. A digest is therefore kept with the size, inode,
//! modification time and change time the file had, and is used again only
//! while all four are the same.
//!
//! Any ordinary write moves the change time, and no unprivileged call sets
//! it back, so an edit in place, a replaced file and a restored modification
//! time are all noticed. Not noticed: an edit by someone who can set the
//! clock or write the block device, a write through a mapping made before the
//! file was hashed and not yet flushed, and corruption below the file system.
//! The first needs more than the user's rights; the second only write access
//! to the file, as in a model store that a group shares.
//!
//! The cache holds digests and numbers. Its file names are digests of paths,
//! so it reveals neither a path nor a model name, and nothing from it is
//! copied into a profile.

use std::fs::{File, Metadata};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::identity::{IdentityError, WeightHashing, unreadable};
use crate::content_digest::{hash_reader, hex};
use crate::private_dir::{
    current_euid, ensure_private_dir, open_private_file, verify_private_dir,
    verify_trusted_ancestors,
};

const SUBDIR: &str = "checkpoint-digests";
const SCHEMA: u32 = 1;

/// A file touched this recently is not cached: a second write within the
/// timestamp granularity of the file system would leave the times as they
/// are.
const SETTLE: Duration = Duration::from_secs(2);

/// What identifies one state of a file without reading it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FileStamp {
    pub(super) len: u64,
    inode: u64,
    /// Seconds and nanoseconds.
    modified: (i64, i64),
    changed: (i64, i64),
}

impl FileStamp {
    /// The stamp of a regular file, following links.
    pub(super) fn of_path(path: &Path) -> io::Result<Self> {
        Self::of(&std::fs::metadata(path)?)
    }

    fn of(meta: &Metadata) -> io::Result<Self> {
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a regular file",
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                len: meta.len(),
                inode: meta.ino(),
                modified: (meta.mtime(), meta.mtime_nsec()),
                changed: (meta.ctime(), meta.ctime_nsec()),
            })
        }
        #[cfg(not(unix))]
        {
            let modified = meta
                .modified()?
                .duration_since(SystemTime::UNIX_EPOCH)
                .map_or((0, 0), |d| {
                    (d.as_secs() as i64, i64::from(d.subsec_nanos()))
                });
            Ok(Self {
                len: meta.len(),
                inode: 0,
                modified,
                changed: modified,
            })
        }
    }

    /// Whether the file was last touched more than `settle` before `now`.
    fn settled(&self, now: SystemTime, settle: Duration) -> bool {
        let now = now
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as i128);
        let nanos = |(s, n): (i64, i64)| i128::from(s) * 1_000_000_000 + i128::from(n);
        nanos(self.modified).max(nanos(self.changed)) + settle.as_nanos() as i128 <= now
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema: u32,
    stamp: FileStamp,
    sha256: String,
}

/// Digests of weight files, one record a file.
#[derive(Debug, Clone)]
pub struct DigestCache {
    /// The cache root and whether it is the default one; `None` never
    /// remembers anything.
    root: Option<(PathBuf, bool)>,
    pub(super) settle: Duration,
}

impl DigestCache {
    /// The cache under `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}`. Without change
    /// times (Windows) it stays empty, and every identity reads the weights.
    #[must_use]
    pub fn from_cache_root() -> Self {
        let default = std::env::var_os("MLXCEL_CACHE_DIR").is_none_or(|v| v.is_empty());
        Self {
            root: crate::cache_root()
                .filter(|_| cfg!(unix))
                .map(|root| (root, default)),
            settle: SETTLE,
        }
    }

    /// A cache under another root, which must exist and be private.
    #[cfg(test)]
    pub(super) fn at(root: PathBuf) -> Self {
        Self {
            root: cfg!(unix).then_some((root, false)),
            settle: SETTLE,
        }
    }

    /// Never reads or writes a digest.
    #[cfg(test)]
    pub(super) fn disabled() -> Self {
        Self {
            root: None,
            settle: SETTLE,
        }
    }

    fn record_name(path: &Path) -> String {
        let digest = Sha256::digest(path.as_os_str().as_encoded_bytes());
        format!("{}.json", hex(&digest))
    }

    /// A cache another user can write to would let them vouch for weights, so
    /// it counts as empty.
    fn load(&self, path: &Path, stamp: &FileStamp) -> Option<String> {
        let (root, _) = self.root.as_ref()?;
        let euid = current_euid();
        let root = std::fs::canonicalize(root).ok()?;
        let dir = root.join(SUBDIR);
        verify_private_dir(&dir, euid).ok()?;
        verify_trusted_ancestors(&root, euid).ok()?;
        let file = open_private_file(&dir.join(Self::record_name(path)), euid).ok()??;
        let record: Record = serde_json::from_reader(io::Read::take(file, 4096)).ok()?;
        (record.schema == SCHEMA && record.stamp == *stamp && record.sha256.len() == 64)
            .then_some(record.sha256)
    }

    /// Best effort: a digest that is not remembered is computed again.
    fn save(&self, path: &Path, stamp: &FileStamp, sha256: &str) {
        let Some((root, default)) = &self.root else {
            return;
        };
        let record = Record {
            schema: SCHEMA,
            stamp: stamp.clone(),
            sha256: sha256.to_string(),
        };
        // As in `load`: the root may be a link to another disk.
        let root = std::fs::canonicalize(root).unwrap_or_else(|_| root.clone());
        let saved = ensure_private_dir(&root, Path::new(SUBDIR), *default, current_euid())
            .map_err(|e| e.to_string())
            .and_then(|dir| {
                let bytes = serde_json::to_vec(&record).map_err(|e| e.to_string())?;
                crate::atomic_file::write_atomic_private(&dir.join(Self::record_name(path)), &bytes)
                    .map_err(|e| e.to_string())
            });
        if let Err(why) = saved {
            tracing::warn!("a checkpoint digest is not cached: {why}");
        }
    }
}

/// The SHA-256 of `dir/name`, which must be in the state `stamp` from the
/// first look to the last byte.
pub(super) fn hash_file(
    dir: &Path,
    name: &str,
    stamp: &FileStamp,
    cache: &DigestCache,
    hashing: WeightHashing,
) -> Result<String, IdentityError> {
    let path = dir.join(name);
    let changed = || IdentityError::Changed(name.to_string());
    // Opened also for a cached digest: a network file system revalidates the
    // attributes on open, and an unreadable file fails here.
    let mut file = File::open(&path).map_err(|e| unreadable(name, &e))?;
    let look = |file: &File| {
        file.metadata()
            .and_then(|meta| FileStamp::of(&meta))
            .map_err(|e| unreadable(name, &e))
    };
    if look(&file)? != *stamp {
        return Err(changed());
    }
    if let Some(sha256) = cache.load(&path, stamp) {
        return Ok(sha256);
    }
    if hashing == WeightHashing::CachedOnly {
        return Err(IdentityError::NotHashed(name.to_string()));
    }
    let settled = stamp.settled(SystemTime::now(), cache.settle);
    let mut hash = Sha256::new();
    let read = hash_reader(&mut hash, &mut file).map_err(|e| unreadable(name, &e))?;
    if read != stamp.len || look(&file)? != *stamp {
        return Err(changed());
    }
    let sha256 = hex(&hash.finalize());
    if settled {
        cache.save(&path, stamp, &sha256);
    }
    Ok(sha256)
}
