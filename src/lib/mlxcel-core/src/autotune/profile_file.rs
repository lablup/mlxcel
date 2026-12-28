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

//! Reading and rewriting a tuning profile file (issue #4588).
//!
//! Several tuners write one file: the serving knobs, the kernel tactics, the
//! ROCm matmul table and the precision entries of a checkpoint share a
//! default output. Each must leave the others' parts alone, also when two run
//! at once, so every write goes through [`update_profile`]: it takes a lock,
//! reads the file as it is now, lets the caller change its own part, and
//! replaces the file atomically. A file that cannot be read as one profile
//! for this device and checkpoint is refused and stays as it is.

use std::fmt;
use std::fs::File;
use std::io::{self, Read as _};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use super::catalog::{DeviceSignature, ModelSignature, TuningProfile, parse_profiles};
use crate::atomic_file::{
    create_temporary, hidden_sibling, parent_dir, resolve_target, write_atomic,
};

/// Largest profile file read. A profile with every section filled is well
/// under 1 MiB.
pub const MAX_PROFILE_BYTES: u64 = 8 * 1024 * 1024;

/// How long to wait for another writer. A writer holds the lock for one read
/// and one write, never while it measures.
const LOCK_TIMEOUT: Duration = Duration::from_secs(10);

/// Why a profile file was not written. The file is unchanged in every case.
#[derive(Debug)]
#[non_exhaustive]
pub enum ProfileFileError {
    /// The file, its lock or its directory could not be read or written.
    Io { path: PathBuf, source: io::Error },
    /// Another writer held the lock for too long.
    Busy(PathBuf),
    /// The file exists and is not one readable profile for this device and
    /// checkpoint.
    Unusable { path: PathBuf, why: String },
    /// The change itself was refused.
    Refused(String),
}

impl fmt::Display for ProfileFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Io { path, source } => format!("{}: {source}", path.display()),
            Self::Busy(path) => format!("{} is being written by another tuner", path.display()),
            Self::Unusable { path, why } => format!(
                "{} is left as it is because {why}; move it away or choose another --output",
                path.display()
            ),
            Self::Refused(why) => why.clone(),
        };
        f.write_str(&printable(&text))
    }
}

impl std::error::Error for ProfileFileError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// `text` without control and text-direction characters, for printing a
/// string that came from a file someone else may have written.
#[must_use]
pub fn printable(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}' => '?',
            c if c.is_control() => '?',
            c => c,
        })
        .collect()
}

/// A profile file's text, with what is wrong with its ownership, if anything.
pub(crate) struct ProfileText {
    pub(crate) text: String,
    /// `Some` when another user could have written it or put it there.
    pub(crate) writable_by: Option<&'static str>,
}

/// Read at most [`MAX_PROFILE_BYTES`]. `any_file` also allows a pipe, which
/// only a path the operator typed may be.
pub(crate) fn read_profile_text(path: &Path, any_file: bool) -> io::Result<ProfileText> {
    let refuse = |why: &str| io::Error::new(io::ErrorKind::InvalidData, why.to_string());
    // Checked before the open, which blocks on a pipe without a writer.
    if !any_file && !std::fs::metadata(path)?.is_file() {
        return Err(refuse("not a regular file"));
    }
    let file = File::open(path)?;
    let writable_by = foreign_writer(&file.metadata()?).or_else(|| foreign_place(path));
    let mut bytes = Vec::new();
    file.take(MAX_PROFILE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_PROFILE_BYTES {
        return Err(refuse(&format!(
            "larger than the {MAX_PROFILE_BYTES} byte limit"
        )));
    }
    let text = String::from_utf8(bytes).map_err(|_| refuse("not UTF-8"))?;
    Ok(ProfileText { text, writable_by })
}

/// Who besides this user and root can write a file with this metadata.
#[cfg(unix)]
fn foreign_writer(meta: &std::fs::Metadata) -> Option<&'static str> {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: getegid has no preconditions and cannot fail.
    let egid = unsafe { libc::getegid() };
    if meta.uid() != crate::private_dir::current_euid() && meta.uid() != 0 {
        Some("the file belongs to another user")
    } else if meta.mode() & 0o002 != 0 {
        Some("every user can write the file")
    } else if meta.mode() & 0o020 != 0
        && !(meta.gid() == egid && crate::private_group::own_group_is_private())
    {
        Some("a group can write the file")
    } else {
        None
    }
}

/// Whether another user could have put the file at `path`. Someone who can
/// write the directory can place a link there to a file this user owns, such
/// as one that came with a model.
fn foreign_place(path: &Path) -> Option<&'static str> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Some("it is a link");
    }
    let euid = crate::private_dir::current_euid();
    std::fs::canonicalize(parent_dir(path))
        .ok()
        .and_then(|dir| crate::private_dir::verify_trusted_ancestors(&dir, euid).ok())
        .map_or(Some("others can write its directory"), |()| None)
}

#[cfg(not(unix))]
fn foreign_writer(_: &std::fs::Metadata) -> Option<&'static str> {
    None
}

/// The profile at `path`: `None` when there is no file, an error when the
/// file is anything but one profile for `device` and `model`.
pub fn read_profile(
    path: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
) -> Result<Option<TuningProfile>, ProfileFileError> {
    let unusable = |why: String| ProfileFileError::Unusable {
        path: path.to_path_buf(),
        why,
    };
    let text = match read_profile_text(path, false) {
        Ok(read) => read.text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) if e.kind() == io::ErrorKind::InvalidData => return Err(unusable(e.to_string())),
        Err(source) => {
            return Err(ProfileFileError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let count = serde_json::from_str::<serde_json::Value>(&text)
        .map_err(|e| unusable(format!("it is not a profile ({e})")))?
        .as_array()
        .map_or(1, Vec::len);
    if count != 1 {
        return Err(unusable(format!("it lists {count} profiles")));
    }
    let profile = parse_profiles(&text)
        .map_err(|e| unusable(format!("it is not a profile ({e})")))?
        .pop()
        .ok_or_else(|| unusable("another version of mlxcel wrote its schema".into()))?;
    if profile.match_score(device, model).is_none() {
        return Err(unusable("it is for another device or checkpoint".into()));
    }
    Ok(Some(profile))
}

/// Check that [`update_profile`] would work, creating the directory. A tuner
/// calls this before it spends hours measuring.
pub fn check_profile_target(
    path: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
) -> Result<(), ProfileFileError> {
    with_lock(path, LOCK_TIMEOUT, |path| {
        read_profile(path, device, model)?;
        match create_temporary(path, 0o600) {
            Ok((probe, _)) => {
                let _ = std::fs::remove_file(probe);
                Ok(())
            }
            Err(source) => Err(ProfileFileError::Io {
                path: path.to_path_buf(),
                source,
            }),
        }
    })
}

/// Change the caller's part of the profile at `path` and keep the rest.
///
/// `edit` gets the profile as it is on disk now, or an empty one for this
/// device and checkpoint, and must touch only the fields its tuner owns. It
/// may refuse, which leaves the file alone. Returns what was written.
pub fn update_profile(
    path: &Path,
    device: &DeviceSignature,
    model: &ModelSignature,
    edit: impl FnOnce(&mut TuningProfile) -> Result<(), ProfileFileError>,
) -> Result<TuningProfile, ProfileFileError> {
    with_lock(path, LOCK_TIMEOUT, |path| {
        let mut profile = read_profile(path, device, model)?
            .unwrap_or_else(|| TuningProfile::empty_for(device, model));
        edit(&mut profile)?;
        let text = serde_json::to_string_pretty(&profile)
            .map_err(|e| ProfileFileError::Refused(format!("the profile is not writable: {e}")))?
            + "\n";
        if text.len() as u64 > MAX_PROFILE_BYTES {
            return Err(ProfileFileError::Refused(format!(
                "the profile would exceed the {MAX_PROFILE_BYTES} byte limit"
            )));
        }
        write_atomic(path, text.as_bytes()).map_err(|source| ProfileFileError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(profile)
    })
}

/// Open or create a lock file. A link or a pipe that someone put in its place
/// is an error: the first would create a file elsewhere, the second block.
fn open_lock(path: &Path) -> io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(false).write(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::custom_flags(
        &mut options,
        libc::O_NOFOLLOW | libc::O_NONBLOCK,
    );
    let file = options.open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the lock is not a regular file",
        ));
    }
    Ok(file)
}

/// Run `body` on the real path of `path` while holding its lock file, a
/// hidden sibling that stays behind: removing it would let two writers lock
/// two different files.
fn with_lock<T>(
    path: &Path,
    timeout: Duration,
    body: impl FnOnce(&Path) -> Result<T, ProfileFileError>,
) -> Result<T, ProfileFileError> {
    let io_error = |source| ProfileFileError::Io {
        path: path.to_path_buf(),
        source,
    };
    std::fs::create_dir_all(parent_dir(path)).map_err(io_error)?;
    let target = resolve_target(path).map_err(io_error)?;
    let lock_path = hidden_sibling(&target, ".lock").map_err(io_error)?;
    let lock = open_lock(&lock_path).map_err(|source| ProfileFileError::Io {
        path: lock_path.clone(),
        source,
    })?;
    let started = Instant::now();
    loop {
        match lock.try_lock() {
            Ok(()) => break,
            Err(std::fs::TryLockError::WouldBlock) if started.elapsed() < timeout => {
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(std::fs::TryLockError::WouldBlock) => return Err(ProfileFileError::Busy(target)),
            Err(std::fs::TryLockError::Error(source)) => {
                return Err(ProfileFileError::Io {
                    path: lock_path,
                    source,
                });
            }
        }
    }
    // Dropping the handle releases the lock, also when `body` panics or the
    // process dies.
    body(&target)
}

#[cfg(test)]
#[path = "profile_file_tests.rs"]
mod tests;
