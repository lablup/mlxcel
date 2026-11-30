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

//! Ownership check for HuggingFace Hub cache snapshots (issue #3570).
//!
//! [`super::store::hf_cache_snapshot`] reuses a snapshot written by other
//! tooling ahead of the mlxcel store. When another account can write the hub
//! path (a shared `/cache` volume in the CUDA image, a group-writable home), it
//! could plant a snapshot that `-m <owner>/<name>` loads instead of the model
//! the operator put in the store. Before reuse, every component of the
//! canonical snapshot directory and of the repo's `blobs/` directory (the HF
//! snapshot files are symlinks into it) must pass the rules of the PTX kernel
//! cache walk in
//! `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/ptx_cache_trust.h`:
//! owned by the effective uid or by root, and writable by neither group nor
//! others, except a root-owned sticky directory such as `/tmp`.
//!
//! Deliberately stricter than the kernel cache: there is no private-group
//! exception (inside a container `/etc/group` cannot see the host members of
//! the image's gid, so a `2775` bind mount would pass it), and
//! `MLXCEL_CACHE_TRUSTED_ROOT` is not honored (it names the kernel cache volume,
//! which is exactly the shared location this check exists to refuse).
//!
//! Residual: the check runs once, before the path is returned; a component
//! swapped between the check and the model load is not detected. Closing that
//! would need descriptor-anchored loading through the whole model loader.
//!
//! Unix only; on other platforms every snapshot is accepted, as before.

use std::path::{Path, PathBuf};

/// Why the snapshot at `snapshot` (inside `repo_dir`) must not be reused, or
/// `None` when it passes. The reason names the offending component, its owner
/// and mode, and the fix.
#[cfg(unix)]
pub(super) fn snapshot_refusal(repo_dir: &Path, snapshot: &Path) -> Option<String> {
    // SAFETY: geteuid has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if let Err(reason) = walk(snapshot, euid) {
        return Some(reason);
    }
    let blobs = repo_dir.join("blobs");
    // A hub written by HF tooling always has blobs/; a hand-made snapshot of
    // plain files has none, and then nothing links into it.
    if std::fs::symlink_metadata(&blobs).is_ok()
        && let Err(reason) = walk(&blobs, euid)
    {
        return Some(reason);
    }
    None
}

#[cfg(not(unix))]
pub(super) fn snapshot_refusal(_repo_dir: &Path, _snapshot: &Path) -> Option<String> {
    None
}

/// Report a refused snapshot once per path per process, so a server that
/// resolves the same model repeatedly does not repeat the warning.
pub(super) fn warn_refused(snapshot: &Path, reason: &str) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    static WARNED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let first = WARNED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .map(|mut seen| seen.insert(snapshot.to_path_buf()))
        .unwrap_or(true);
    if first {
        eprintln!(
            "[mlxcel] warning: not reusing HuggingFace cache snapshot {}: {reason}. \
             Another account could have placed it there. Remove group and other \
             write access (chmod go-w) from that directory, or set HF_HUB_CACHE to \
             a directory only you can write. Falling back to the mlxcel store.",
            snapshot.display(),
        );
    }
}

/// The walk: every component of the canonical `dir`, from the leaf up to `/`.
#[cfg(unix)]
fn walk(dir: &Path, euid: u32) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;

    let canonical = std::fs::canonicalize(dir)
        .map_err(|err| format!("{} cannot be resolved ({err})", dir.display()))?;
    let mut leaf = true;
    for component in canonical.ancestors() {
        let meta = std::fs::symlink_metadata(component)
            .map_err(|err| format!("{} cannot be inspected ({err})", component.display()))?;
        // canonicalize() resolved every link; one here was swapped in since.
        if meta.file_type().is_symlink() {
            return Err(format!("{} is a symbolic link", component.display()));
        }
        if leaf && !meta.is_dir() {
            return Err(format!("{} is not a directory", component.display()));
        }
        if let Some(refusal) = component_refusal(meta.mode(), meta.uid(), euid) {
            return Err(format!(
                "{} {refusal} (owner uid {}, mode {:o})",
                component.display(),
                meta.uid(),
                meta.mode() & 0o7777,
            ));
        }
        leaf = false;
    }
    Ok(())
}

/// Why one component with this owner and mode fails the walk, or `None`.
/// Mirrors `ptx_cache_component_refusal` with no trusted group.
#[cfg(unix)]
pub(super) fn component_refusal(mode: u32, uid: u32, euid: u32) -> Option<&'static str> {
    const S_ISVTX: u32 = 0o1000;
    const S_IWGRP: u32 = 0o020;
    const S_IWOTH: u32 = 0o002;
    if uid != euid && uid != 0 {
        return Some("is not owned by the current user or root");
    }
    if uid == 0 && mode & S_ISVTX != 0 {
        return None;
    }
    if mode & (S_IWGRP | S_IWOTH) != 0 {
        return Some("is group- or other-writable");
    }
    None
}

#[cfg(test)]
#[path = "hf_cache_trust_tests.rs"]
mod tests;
