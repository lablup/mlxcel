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
//! (a shared `/cache` volume in the CUDA image, a group-writable home), it
//! could plant a snapshot that `-m <owner>/<name>` loads instead of the model
//! the operator put in the store, or steer the lookup to a different snapshot.
//! Before reuse, [`trusted_snapshot`] requires all of the following, using the
//! component rule of the PTX kernel cache walk in
//! `src/lib/mlxcelverse/overlays/cuda/mlx/backend/cuda/ptx_cache_trust.h`
//! (owned by the effective uid or by root, writable by neither group nor
//! others):
//!
//! 1. Every directory a name is looked up in while selecting the snapshot
//!    passes in its canonical form, with no sticky-directory exception for the
//!    directory itself: the hub, `<repo>`, `<repo>/snapshots`, the snapshot,
//!    the directory holding the `refs/<revision>` file that chose it, and the
//!    canonical snapshot's grandparent (where HF's `../../blobs` links look up
//!    `blobs`). Every ancestor of those directories passes too, where a
//!    root-owned sticky directory such as `/tmp` is accepted: it lets others
//!    create names, but not replace the ones already checked.
//! 2. The `refs/<revision>` file, when one chose the snapshot, is a regular
//!    file that passes the rule and still names that snapshot.
//! 3. Every entry of the snapshot, walked recursively through real
//!    subdirectories: a directory passes like (1), a regular file passes the
//!    rule, and a symlink is owned by the user or root and resolves to a
//!    regular file that passes the rule inside a directory that passes like
//!    (1). A link to a directory, a dangling link, a special file, or a tree
//!    beyond [`MAX_ENTRIES`] entries or [`MAX_DEPTH`] levels is refused.
//!
//! Deliberately stricter than the kernel cache: there is no private-group
//! exception (inside a container `/etc/group` cannot see the host members of
//! the image's gid, so a `2775` bind mount would pass it), and
//! `MLXCEL_CACHE_TRUSTED_ROOT` is not honored (it names the kernel cache volume,
//! which is exactly the shared location this check exists to refuse).
//!
//! The caller gets the canonical snapshot path that was checked, never the
//! lexical one. Residuals: the check runs once, before the path is returned,
//! and only the user or root can change what passed it, so a later change by
//! either is not detected (closing that would need descriptor-anchored loading
//! through the whole model loader). A symlink inside the snapshot is judged by
//! its canonical target; a link whose text crosses a root-owned sticky
//! directory on the way is accepted when that target passes.
//!
//! Cost: about a dozen metadata syscalls per snapshot entry (one `lstat`, a
//! `realpath`, one `stat`; directories already passed are memoized), once per
//! resolution: a few hundred for a typical 30-file checkpoint.
//!
//! Unix only; on other platforms every snapshot is accepted, as before.

use std::path::{Path, PathBuf};

/// Snapshot entries examined before the check gives up and refuses. HF
/// checkpoints hold tens to a few thousand files; this bounds the work an
/// oversized or hostile tree can cause.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) const MAX_ENTRIES: usize = 65_536;

/// Subdirectory levels below the snapshot the check descends.
#[cfg_attr(not(unix), allow(dead_code))]
pub(super) const MAX_DEPTH: usize = 16;

/// What made a snapshot fail the check.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefusalKind {
    /// Owned by an account other than the current user or root.
    NotOwned,
    /// A directory writable by group or others.
    WritableDir,
    /// A file writable by group or others.
    WritableFile,
    /// Cannot be resolved, has an unexpected type, or the tree is too large.
    Other,
}

/// Why a snapshot must not be reused: the offending path and the problem.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Refusal {
    /// The offending component, entry, or file.
    pub(crate) path: PathBuf,
    /// The class of problem, which decides the advice.
    pub(crate) kind: RefusalKind,
    /// What is wrong with `path`, phrased to follow it.
    pub(crate) detail: String,
    /// The repo directory, for a `chmod -R` suggestion.
    pub(crate) repo: Option<PathBuf>,
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.path.display(), self.detail)
    }
}

impl Refusal {
    /// The repair for this refusal, if a permission change can fix it.
    pub(crate) fn fix(&self) -> Option<String> {
        let in_repo = self
            .repo
            .as_deref()
            .filter(|repo| self.path.starts_with(repo));
        match self.kind {
            RefusalKind::NotOwned => Some(format!(
                "{} belongs to another account, so chmod cannot fix it; have it chowned to \
                 the current user or remove it",
                self.path.display()
            )),
            RefusalKind::WritableFile => Some(match in_repo {
                Some(repo) => format!(
                    "remove group and other write access from the cached files (chmod -R go-w {})",
                    repo.display()
                ),
                None => format!(
                    "remove group and other write access from that file (chmod go-w {})",
                    self.path.display()
                ),
            }),
            RefusalKind::WritableDir => Some(match in_repo {
                Some(repo) => format!(
                    "remove group and other write access from the repo (chmod -R go-w {})",
                    repo.display()
                ),
                None => format!(
                    "remove group and other write access from that directory (chmod go-w {})",
                    self.path.display()
                ),
            }),
            RefusalKind::Other => None,
        }
    }
}

/// The full warning for a snapshot refused by [`trusted_snapshot`].
pub(super) fn refusal_warning(snapshot: &Path, refusal: &Refusal) -> String {
    let private = "set HF_HUB_CACHE to a directory only you can write";
    let advice = match refusal.fix() {
        Some(fix) => format!("To reuse it, {fix}, or {private}."),
        None => format!("To reuse the HuggingFace cache, {private}."),
    };
    format!(
        "not reusing HuggingFace cache snapshot {}: {refusal}. Another account could have \
         placed or changed it. {advice}",
        snapshot.display()
    )
}

/// Check the snapshot directory `snapshot` (`<hub>/<repo>/snapshots/<sha>`,
/// lexically below `hub`), selected through `ref_file` when that is `Some`.
///
/// Returns the canonical snapshot path, which callers use from then on, or
/// the reason it must not be reused. See the module docs for the rule.
#[cfg(unix)]
pub(crate) fn trusted_snapshot(
    hub: &Path,
    snapshot: &Path,
    ref_file: Option<&Path>,
) -> Result<PathBuf, Refusal> {
    // SAFETY: geteuid has no preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    // Refused paths are canonical, so the repo named in the advice must be
    // too (a hub reached through a symlink, such as macOS `/var`).
    let repo = snapshot
        .strip_prefix(hub)
        .ok()
        .and_then(|rel| rel.components().next())
        .map(|first| hub.join(first))
        .map(|repo| std::fs::canonicalize(&repo).unwrap_or(repo));
    let mut walker = unix::Walker::new(euid, repo);
    let canonical = walker.lookup_chain(hub, snapshot)?;
    if let Some(ref_file) = ref_file {
        let ref_dir = ref_file.parent().unwrap_or(hub);
        walker.lookup_chain(hub, ref_dir)?;
        walker.check_ref(ref_file, snapshot)?;
    }
    // HF's snapshot links are `../../blobs/<etag>`: `blobs` is looked up in
    // the canonical snapshot's grandparent.
    if let Some(grandparent) = canonical.parent().and_then(Path::parent) {
        walker.check_dir(grandparent)?;
    }
    walker.check_tree(&canonical, 0)?;
    Ok(canonical)
}

#[cfg(not(unix))]
pub(crate) fn trusted_snapshot(
    _hub: &Path,
    snapshot: &Path,
    _ref_file: Option<&Path>,
) -> Result<PathBuf, Refusal> {
    Ok(snapshot.to_path_buf())
}

/// Check a file that `hf_hub`'s own cache returned for revision `main`
/// (`<hub>/<repo>/snapshots/<sha>/<file>`) by the same rule as
/// [`trusted_snapshot`], applied to the snapshot holding it. Returns the
/// canonical path of the file.
pub(crate) fn trusted_hub_file(hub: &Path, file: &Path) -> Result<PathBuf, Refusal> {
    let unexpected = |detail: &str| Refusal {
        path: file.to_path_buf(),
        kind: RefusalKind::Other,
        detail: detail.to_string(),
        repo: None,
    };
    let (Some(snapshot), Some(name)) = (file.parent(), file.file_name()) else {
        return Err(unexpected("is not a file in a hub snapshot"));
    };
    let Some(repo) = snapshot.parent().and_then(Path::parent) else {
        return Err(unexpected("is not a file in a hub snapshot"));
    };
    let ref_file = repo.join("refs").join("main");
    let canonical = trusted_snapshot(hub, snapshot, Some(&ref_file))?;
    Ok(canonical.join(name))
}

/// Report a refused snapshot once per path per process, so a server that
/// resolves the same model repeatedly does not repeat the warning.
pub(super) fn warn_refused(snapshot: &Path, refusal: &Refusal) {
    warn_once(snapshot, || refusal_warning(snapshot, refusal));
}

/// Print `message()` as a warning the first time `key` is seen.
fn warn_once(key: &Path, message: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    static WARNED: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    let first = WARNED
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .map(|mut seen| seen.insert(key.to_path_buf()))
        .unwrap_or(true);
    if first {
        eprintln!("[mlxcel] warning: {}", message());
    }
}

/// Read `filename` of the Hub model `repo_id` through `hf_hub`'s own cache,
/// gated by the same ownership rule as [`trusted_snapshot`].
///
/// The cache is the one `hf_hub::api::sync::Api::new()` uses,
/// `$HOME/.cache/huggingface/hub` (it ignores `HF_HOME` and `HF_HUB_CACHE`),
/// made explicit so the directory checked is the directory read. When the
/// cached copy fails the check, the file is fetched again into a private
/// temporary cache that is removed afterwards, so the caller still gets the
/// file and never one another account could have planted. Used for the
/// moondream2 starmie tokenizer, which the loader fetches by repo id.
pub(crate) fn trusted_hub_file_bytes(repo_id: &str, filename: &str) -> anyhow::Result<Vec<u8>> {
    let hub = dirs::home_dir().map(|home| home.join(".cache").join("huggingface").join("hub"));
    hub_file_bytes_with(hub.as_deref(), |cache_dir| {
        let api =
            hf_hub::api::sync::ApiBuilder::from_cache(hf_hub::Cache::new(cache_dir.to_path_buf()))
                .build()
                .map_err(|err| anyhow::anyhow!("Failed to initialize Hugging Face API: {err}"))?;
        api.model(repo_id.to_string())
            .get(filename)
            .map_err(|err| anyhow::anyhow!("Failed to download {filename} from {repo_id}: {err}"))
    })
}

/// [`trusted_hub_file_bytes`] with the fetch injected: `fetch(cache_dir)`
/// returns the file's path inside the hub cache `cache_dir`, reusing a cached
/// copy or downloading one.
pub(super) fn hub_file_bytes_with(
    hub: Option<&Path>,
    fetch: impl Fn(&Path) -> anyhow::Result<PathBuf>,
) -> anyhow::Result<Vec<u8>> {
    use anyhow::Context;

    if let Some(hub) = hub {
        let path = fetch(hub)?;
        match trusted_hub_file(hub, &path) {
            Ok(canonical) => {
                return std::fs::read(&canonical)
                    .with_context(|| format!("Failed to read {}", canonical.display()));
            }
            Err(refusal) => warn_once(&path, || {
                let fix = refusal
                    .fix()
                    .map(|fix| format!(" To keep it cached, {fix}."))
                    .unwrap_or_default();
                format!(
                    "not reusing {} from the HuggingFace cache: {refusal}. Another account \
                     could have placed or changed it; fetching it into a private temporary \
                     directory instead.{fix}",
                    path.display()
                )
            }),
        }
    }
    let tmp = PrivateTempDir::new().with_context(|| {
        format!(
            "Failed to create a private temporary directory under {}",
            std::env::temp_dir().display()
        )
    })?;
    let path = fetch(&tmp.path.join("hub"))?;
    let path = tmp.verify_inside(&path).map_err(|reason| {
        anyhow::anyhow!(
            "Refusing {} fetched into {}: {reason}",
            path.display(),
            tmp.path.display()
        )
    })?;
    std::fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))
}

/// A directory only the current user can access, created exclusively under
/// the system temporary directory and removed on drop.
struct PrivateTempDir {
    path: PathBuf,
    /// `(dev, ino)` at creation, to notice the directory being replaced.
    #[cfg(unix)]
    identity: (u64, u64),
}

impl PrivateTempDir {
    fn new() -> std::io::Result<Self> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        for attempt in 0..16u32 {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.subsec_nanos())
                .unwrap_or(0);
            let path = base.join(format!("mlxcel-hf-{pid}-{nanos:08x}-{attempt}"));
            #[cfg_attr(not(unix), allow(unused_mut))]
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            // A plain mkdir fails on any existing name, a symlink included.
            match builder.create(&path) {
                Ok(()) => {
                    #[cfg(unix)]
                    let identity = {
                        use std::os::unix::fs::MetadataExt;
                        let meta = std::fs::symlink_metadata(&path)?;
                        (meta.dev(), meta.ino())
                    };
                    return Ok(Self {
                        path,
                        #[cfg(unix)]
                        identity,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "no unused temporary directory name",
        ))
    }

    /// Check, before `file` is read, that the directory is still the one
    /// created (same inode, owned by the user, `0700`) and that `file`
    /// resolves inside it to a regular file owned by the user. A system temp
    /// directory that is not sticky (a Kubernetes `emptyDir` at `/tmp` is
    /// `0777`) lets whoever shares it rename the directory away; this catches a
    /// swap made before the check. Returns the canonical file path.
    #[cfg(unix)]
    fn verify_inside(&self, file: &Path) -> Result<PathBuf, String> {
        use std::os::unix::fs::MetadataExt;
        // SAFETY: geteuid has no preconditions and cannot fail.
        let euid = unsafe { libc::geteuid() };
        let dir = std::fs::symlink_metadata(&self.path).map_err(|err| err.to_string())?;
        if !dir.is_dir()
            || (dir.dev(), dir.ino()) != self.identity
            || dir.uid() != euid
            || dir.mode() & 0o077 != 0
        {
            return Err("the temporary directory was replaced".to_string());
        }
        let root = std::fs::canonicalize(&self.path).map_err(|err| err.to_string())?;
        let canonical = std::fs::canonicalize(file).map_err(|err| err.to_string())?;
        let meta = std::fs::symlink_metadata(&canonical).map_err(|err| err.to_string())?;
        if !canonical.starts_with(&root) || !meta.is_file() || meta.uid() != euid {
            return Err("it does not resolve to a file of ours inside it".to_string());
        }
        Ok(canonical)
    }

    #[cfg(not(unix))]
    fn verify_inside(&self, file: &Path) -> Result<PathBuf, String> {
        Ok(file.to_path_buf())
    }
}

impl Drop for PrivateTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Why one component with this owner and mode fails, or `None`. Mirrors
/// `ptx_cache_component_refusal` with no trusted group. `allow_root_sticky`
/// accepts a root-owned sticky directory (`/tmp`); it is set only for a
/// pass-through ancestor, never for a directory a name is looked up in or for
/// a file.
///
/// Also used by the external prefix tier's directory check
/// (`src/distributed/external_prefix/fs_io.rs`).
#[cfg(unix)]
pub(crate) fn component_refusal(
    mode: u32,
    uid: u32,
    euid: u32,
    allow_root_sticky: bool,
) -> Option<RefusalKind> {
    const S_ISVTX: u32 = 0o1000;
    const S_IWGRP: u32 = 0o020;
    const S_IWOTH: u32 = 0o002;
    if uid != euid && uid != 0 {
        return Some(RefusalKind::NotOwned);
    }
    if allow_root_sticky && uid == 0 && mode & S_ISVTX != 0 {
        return None;
    }
    if mode & (S_IWGRP | S_IWOTH) != 0 {
        return Some(RefusalKind::WritableDir);
    }
    None
}

#[cfg(unix)]
mod unix {
    use super::{MAX_DEPTH, MAX_ENTRIES, Refusal, RefusalKind, component_refusal};
    use std::collections::HashSet;
    use std::fs::Metadata;
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    use std::path::{Path, PathBuf};

    /// One check: the effective uid and the canonical directories already
    /// passed, so shared ancestors are inspected once.
    pub(super) struct Walker {
        euid: u32,
        repo: Option<PathBuf>,
        /// Passed as a pass-through ancestor (root-owned sticky accepted).
        passed: HashSet<PathBuf>,
        /// Passed as a directory names are looked up in.
        strict: HashSet<PathBuf>,
        entries: usize,
    }

    impl Walker {
        pub(super) fn new(euid: u32, repo: Option<PathBuf>) -> Self {
            Self {
                euid,
                repo,
                passed: HashSet::new(),
                strict: HashSet::new(),
                entries: 0,
            }
        }

        fn refusal(&self, path: &Path, kind: RefusalKind, detail: String) -> Refusal {
            Refusal {
                path: path.to_path_buf(),
                kind,
                detail,
                repo: self.repo.clone(),
            }
        }

        fn other(&self, path: &Path, detail: impl Into<String>) -> Refusal {
            self.refusal(path, RefusalKind::Other, detail.into())
        }

        /// Apply the component rule to `meta`, naming `path` on failure.
        fn rule(
            &self,
            path: &Path,
            meta: &Metadata,
            allow_root_sticky: bool,
        ) -> Result<(), Refusal> {
            let Some(kind) =
                component_refusal(meta.mode(), meta.uid(), self.euid, allow_root_sticky)
            else {
                return Ok(());
            };
            let (kind, what) = match kind {
                RefusalKind::NotOwned => (kind, "is not owned by the current user or root"),
                _ if meta.is_dir() => (RefusalKind::WritableDir, "is group- or other-writable"),
                _ => (RefusalKind::WritableFile, "is group- or other-writable"),
            };
            Err(self.refusal(
                path,
                kind,
                format!(
                    "{what} (owner uid {}, mode {:o})",
                    meta.uid(),
                    meta.mode() & 0o7777
                ),
            ))
        }

        fn lstat(&self, path: &Path) -> Result<Metadata, Refusal> {
            std::fs::symlink_metadata(path)
                .map_err(|err| self.other(path, format!("cannot be inspected ({err})")))
        }

        fn canonicalize(&self, path: &Path) -> Result<PathBuf, Refusal> {
            std::fs::canonicalize(path)
                .map_err(|err| self.other(path, format!("cannot be resolved ({err})")))
        }

        /// Check the canonical directory `dir` as one names are looked up in,
        /// and every ancestor as a pass-through component.
        pub(super) fn check_dir(&mut self, dir: &Path) -> Result<(), Refusal> {
            if self.strict.contains(dir) {
                return Ok(());
            }
            let mut leaf = true;
            for component in dir.ancestors() {
                if !leaf && self.passed.contains(component) {
                    break;
                }
                let meta = self.lstat(component)?;
                // canonicalize() resolved every link; one here was swapped in.
                if meta.file_type().is_symlink() {
                    return Err(self.other(component, "is a symbolic link"));
                }
                if !meta.is_dir() {
                    return Err(self.other(component, "is not a directory"));
                }
                self.rule(component, &meta, !leaf)?;
                if leaf {
                    self.strict.insert(component.to_path_buf());
                }
                self.passed.insert(component.to_path_buf());
                leaf = false;
            }
            Ok(())
        }

        /// Check, in canonical form, `hub` and every directory lexically
        /// between it and `target` (inclusive), each as a directory a name is
        /// looked up in. Returns the canonical `target`.
        pub(super) fn lookup_chain(
            &mut self,
            hub: &Path,
            target: &Path,
        ) -> Result<PathBuf, Refusal> {
            let rel = target
                .strip_prefix(hub)
                .map_err(|_| self.other(target, "is not inside the hub cache directory"))?;
            let mut lexical = hub.to_path_buf();
            let mut canonical = self.canonicalize(&lexical)?;
            self.check_dir(&canonical)?;
            for component in rel.components() {
                lexical.push(component);
                canonical = self.canonicalize(&lexical)?;
                self.check_dir(&canonical)?;
            }
            Ok(canonical)
        }

        /// Check the ref file that selected `snapshot`: a regular file that
        /// passes the rule in a passing directory, still naming `snapshot`.
        /// Read through the descriptor that was checked.
        pub(super) fn check_ref(
            &mut self,
            ref_file: &Path,
            snapshot: &Path,
        ) -> Result<(), Refusal> {
            let canonical = self.canonicalize(ref_file)?;
            if let Some(dir) = canonical.parent() {
                self.check_dir(dir)?;
            }
            let mut file = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(&canonical)
                .map_err(|err| self.other(&canonical, format!("cannot be opened ({err})")))?;
            let meta = file
                .metadata()
                .map_err(|err| self.other(&canonical, format!("cannot be inspected ({err})")))?;
            if !meta.is_file() {
                return Err(self.other(&canonical, "is not a regular file"));
            }
            self.rule(&canonical, &meta, false)?;
            let mut sha = String::new();
            (&mut file)
                .take(4096)
                .read_to_string(&mut sha)
                .map_err(|err| self.other(&canonical, format!("cannot be read ({err})")))?;
            let named = snapshot.file_name().and_then(|name| name.to_str());
            if named != Some(sha.trim()) {
                return Err(self.other(&canonical, "no longer names the selected snapshot"));
            }
            Ok(())
        }

        /// Check every entry below the canonical, already checked directory
        /// `dir`, descending real subdirectories only.
        pub(super) fn check_tree(&mut self, dir: &Path, depth: usize) -> Result<(), Refusal> {
            let entries = std::fs::read_dir(dir)
                .map_err(|err| self.other(dir, format!("cannot be listed ({err})")))?;
            for entry in entries {
                let entry =
                    entry.map_err(|err| self.other(dir, format!("cannot be listed ({err})")))?;
                self.entries += 1;
                if self.entries > MAX_ENTRIES {
                    return Err(self.other(
                        dir,
                        format!("holds more than {MAX_ENTRIES} entries to check"),
                    ));
                }
                let path = entry.path();
                let meta = self.lstat(&path)?;
                let file_type = meta.file_type();
                if file_type.is_dir() {
                    if depth + 1 > MAX_DEPTH {
                        return Err(self.other(
                            &path,
                            format!("is nested more than {MAX_DEPTH} levels deep"),
                        ));
                    }
                    self.check_dir(&path)?;
                    self.check_tree(&path, depth + 1)?;
                } else if file_type.is_symlink() {
                    // The link's own mode is meaningless (0777 on Linux, umask
                    // derived on macOS); its owner and its target are judged.
                    if meta.uid() != self.euid && meta.uid() != 0 {
                        return Err(self.refusal(
                            &path,
                            RefusalKind::NotOwned,
                            format!(
                                "is not owned by the current user or root (owner uid {})",
                                meta.uid()
                            ),
                        ));
                    }
                    let target = self.canonicalize(&path)?;
                    let target_meta = self.lstat(&target)?;
                    if !target_meta.is_file() {
                        return Err(self.other(
                            &path,
                            format!("links to {}, which is not a regular file", target.display()),
                        ));
                    }
                    self.rule(&target, &target_meta, false)?;
                    if let Some(parent) = target.parent() {
                        self.check_dir(parent)?;
                    }
                } else if file_type.is_file() {
                    self.rule(&path, &meta, false)?;
                } else {
                    return Err(
                        self.other(&path, "is not a regular file, directory, or symbolic link")
                    );
                }
            }
            Ok(())
        }
    }
}

#[cfg(test)]
#[path = "hf_cache_trust_tests.rs"]
mod tests;
