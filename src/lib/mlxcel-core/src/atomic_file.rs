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

//! Replacing a small file so that a reader, and a crash, see the old content
//! or the new content and nothing else (issue #4588).
//!
//! Used by: [`crate::autotune::store::TacticStore`], tuning profiles
//! ([`crate::autotune::profile_file`]) and the checkpoint digest cache.

use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Mode of a file only its owner may read.
const PRIVATE: u32 = 0o600;

/// `path` with a final symlink followed, so replacing the file keeps the
/// link. A dangling link is an error, because its target was never read.
pub(crate) fn resolve_target(path: &Path) -> io::Result<PathBuf> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => std::fs::canonicalize(path),
        Ok(_) => Ok(path.to_path_buf()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(path.to_path_buf()),
        Err(e) => Err(e),
    }
}

/// The directory of `path`, which is `.` for a bare file name.
pub(crate) fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

/// A hidden sibling of `path`: `.<name><suffix>`.
pub(crate) fn hidden_sibling(path: &Path, suffix: &str) -> io::Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "the path names no file"))?;
    let mut hidden = OsString::from(".");
    hidden.push(name);
    hidden.push(suffix);
    Ok(parent_dir(path).join(hidden))
}

/// Replace `path` with `bytes`, or leave it exactly as it was.
///
/// The bytes go to a new file in the same directory, are synced, and are then
/// renamed over `path`. An existing file keeps its mode; a new one is never
/// writable by the group or others, whatever the umask. The directory must
/// exist. Two writers cannot mix their bytes, but the later one wins: a
/// read-modify-write needs a lock around it
/// ([`crate::autotune::profile_file::update_profile`]).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_with(path, bytes, 0o644, || Ok(()))
}

/// [`write_atomic`] for a file only its owner may read, which also repairs
/// the mode of an existing one.
pub(crate) fn write_atomic_private(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_atomic_with(path, bytes, PRIVATE, || Ok(()))
}

/// [`write_atomic`] with the mode of a new file, and with `before_rename` run
/// at the last moment an interruption can still happen, for tests.
pub(crate) fn write_atomic_with(
    path: &Path,
    bytes: &[u8],
    mode: u32,
    before_rename: impl FnOnce() -> io::Result<()>,
) -> io::Result<()> {
    let path = resolve_target(path)?;
    let existing = match std::fs::metadata(&path) {
        Ok(meta) if !meta.is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the target is not a regular file",
            ));
        }
        Ok(meta) => Some(meta.permissions()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let (temporary, mut file) = create_temporary(&path, mode)?;
    let written = (|| {
        file.write_all(bytes)?;
        if let Some(permissions) = existing.filter(|_| mode != PRIVATE) {
            file.set_permissions(permissions)?;
        }
        file.sync_all()?;
        drop(file);
        before_rename()?;
        std::fs::rename(&temporary, &path)
    })();
    if let Err(e) = written {
        let _ = std::fs::remove_file(&temporary);
        return Err(e);
    }
    // The rename has happened, so a failure to sync the directory only means
    // that a power loss may bring the old file back, which is still valid.
    #[cfg(unix)]
    if let Ok(dir) = File::open(parent_dir(&path)) {
        let _ = dir.sync_all();
    }
    Ok(())
}

/// A file that did not exist before. One left behind by a killed process with
/// the same id is skipped, never reused.
pub(crate) fn create_temporary(path: &Path, mode: u32) -> io::Result<(PathBuf, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, mode);
    #[cfg(not(unix))]
    let _ = mode;
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let temporary = hidden_sibling(path, &format!(".{}.{n}.tmp", std::process::id()))?;
        match options.open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
#[path = "atomic_file_tests.rs"]
mod tests;
