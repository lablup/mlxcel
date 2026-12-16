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

//! Small filesystem helpers of the external prefix tier (issue #3699):
//! private (0700/0600) creation and ownership checks, directory fsync, error
//! mapping.

use super::super::adapter::StoreError;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::path::Path;
use std::time::{Duration, SystemTime};

pub(super) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(super) fn io_error(err: &io::Error) -> StoreError {
    match err.kind() {
        io::ErrorKind::NotFound => StoreError::Miss,
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => StoreError::Limit,
        _ => StoreError::Io,
    }
}

/// Create (0700) or check a directory the tier owns: `v1` and everything
/// below it. It must be a real directory, not a link, owned by this process's
/// user; its mode is forced to 0700. Anything else is refused, so a link or a
/// directory planted by another account never redirects the collector.
pub(super) fn private_dir(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        match fs::DirBuilder::new().mode(0o700).create(path) {
            Err(err) if err.kind() != io::ErrorKind::AlreadyExists => return Err(err),
            _ => {}
        }
        let meta = owned_dir(path)?;
        if meta.permissions().mode() & 0o777 != 0o700 {
            fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
        }
    }
    #[cfg(not(unix))]
    fs::create_dir_all(path)?;
    Ok(())
}

/// Create (0700) or check the operator's directory and return its canonical
/// path. A pre-existing directory keeps its mode, but it must belong to this
/// process's user and be writable by neither group nor others: whoever can
/// write it can replace `v1` with a link. Every ancestor must pass the
/// component rule of the HuggingFace cache check (owned by this user or root,
/// writable by neither group nor others, a root-owned sticky directory such
/// as `/tmp` accepted), so no other account can rename a component of the
/// path after open; the tier looks its subdirectories up by path again on
/// every publish and collection.
pub(in crate::distributed::external_prefix) fn operator_dir(
    path: &Path,
) -> io::Result<std::path::PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)?;
        let canonical = fs::canonicalize(path)?;
        let meta = owned_dir(&canonical)?;
        if meta.permissions().mode() & 0o022 != 0 {
            return Err(refused(
                &canonical,
                "is writable by group or others (remove it with chmod go-w)",
            ));
        }
        trusted_ancestors(&canonical)?;
        Ok(canonical)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)?;
        fs::canonicalize(path)
    }
}

/// Every ancestor of the canonical directory `dir` passes
/// [`crate::downloader::component_refusal`] as a pass-through component.
#[cfg(unix)]
fn trusted_ancestors(dir: &Path) -> io::Result<()> {
    use crate::downloader::{RefusalKind, component_refusal};
    use std::os::unix::fs::MetadataExt;
    // SAFETY: geteuid has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    for ancestor in dir.ancestors().skip(1) {
        let meta = fs::symlink_metadata(ancestor)?;
        // canonicalize() resolved every link; one here was swapped in.
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(refused(ancestor, "is not a directory (a link is refused)"));
        }
        match component_refusal(meta.mode(), meta.uid(), euid, true) {
            None => {}
            Some(RefusalKind::NotOwned) => {
                return Err(refused(
                    ancestor,
                    &format!(
                        "belongs to another user (uid {}); it could rename the store away",
                        meta.uid()
                    ),
                ));
            }
            Some(_) => {
                return Err(refused(
                    ancestor,
                    &format!(
                        "is writable by group or others without the sticky bit (mode {:o}); \
                         another account could rename the store away",
                        meta.mode() & 0o7777
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// `path` without following a final link: a directory owned by this user.
#[cfg(unix)]
fn owned_dir(path: &Path) -> io::Result<fs::Metadata> {
    use std::os::unix::fs::MetadataExt;
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(refused(path, "is not a directory (a link is refused)"));
    }
    // SAFETY: geteuid has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        return Err(refused(path, "belongs to another user"));
    }
    Ok(meta)
}

#[cfg(unix)]
fn refused(path: &Path, why: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        format!("{} {why}", path.display()),
    )
}

/// Read `path` whole, refusing (`Limit`) a file larger than `max` from its
/// metadata before reading it.
pub(super) fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, StoreError> {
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

pub(super) fn private_file(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

pub(super) fn sync_dir(path: &Path) -> io::Result<()> {
    // Directory fsync is how a rename or link becomes durable on POSIX; other
    // platforms either reject the open or need no equivalent.
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

pub(super) fn age(meta: &fs::Metadata, now: SystemTime) -> Duration {
    meta.modified()
        .ok()
        .and_then(|at| now.duration_since(at).ok())
        .unwrap_or_default()
}
