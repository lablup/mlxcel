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

//! Unit tests for the HuggingFace hub cache ownership check (issue #3570).

#![cfg(unix)]

use super::*;
use std::fs;
use std::os::unix::fs::PermissionsExt;

const ME: u32 = 1000;
const OTHER: u32 = 1001;

fn chmod(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// A tempdir only the current user can write, whatever the umask (tempfile
/// derives the directory's mode from it).
fn private_tempdir() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    chmod(tmp.path(), 0o700);
    tmp
}

/// A minimal HF repo layout under `base`: `repo/snapshots/<sha>` with a
/// `config.json` symlink into `repo/blobs`, every directory `0755`.
fn make_repo(base: &Path) -> (PathBuf, PathBuf) {
    let repo = base.join("models--owner--model");
    let blobs = repo.join("blobs");
    let snap = repo.join("snapshots").join("abc");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();
    fs::write(blobs.join("deadbeef"), b"{}").unwrap();
    std::os::unix::fs::symlink("../../blobs/deadbeef", snap.join("config.json")).unwrap();
    for dir in [&repo, &blobs, &repo.join("snapshots"), &snap] {
        chmod(dir, 0o755);
    }
    (repo, snap)
}

#[test]
fn component_rule_matches_the_ptx_cache_walk() {
    // Owned by the user or root, not writable by group or others: passes.
    assert_eq!(component_refusal(0o40755, ME, ME), None);
    assert_eq!(component_refusal(0o40700, ME, ME), None);
    assert_eq!(component_refusal(0o40755, 0, ME), None);
    // Root-owned sticky directory (/tmp): passes even though world-writable.
    assert_eq!(component_refusal(0o41777, 0, ME), None);
    // Group- or other-writable: refused, with no private-group exception.
    assert!(component_refusal(0o40775, ME, ME).is_some());
    assert!(component_refusal(0o42775, ME, ME).is_some());
    assert!(component_refusal(0o40757, ME, ME).is_some());
    assert!(component_refusal(0o40777, 0, ME).is_some());
    // Sticky but owned by a non-root user does not count as /tmp.
    assert!(component_refusal(0o41777, ME, ME).is_some());
    // Owned by another account: refused whatever the mode.
    assert!(component_refusal(0o40755, OTHER, ME).is_some());
}

#[test]
fn user_owned_0755_repo_is_trusted() {
    let tmp = private_tempdir();
    let (_repo, snap) = make_repo(tmp.path());
    assert_eq!(
        trusted_snapshot(&snap),
        Ok(fs::canonicalize(&snap).unwrap())
    );
}

#[test]
fn repo_without_blobs_dir_is_judged_by_the_snapshot_path() {
    let tmp = private_tempdir();
    let repo = tmp.path().join("models--owner--model");
    let snap = repo.join("snapshots").join("abc");
    fs::create_dir_all(&snap).unwrap();
    for dir in [&repo, &repo.join("snapshots"), &snap] {
        chmod(dir, 0o755);
    }
    assert_eq!(
        trusted_snapshot(&snap),
        Ok(fs::canonicalize(&snap).unwrap())
    );
}

#[test]
fn writable_ancestor_of_the_snapshot_is_refused() {
    for mode in [0o775, 0o777, 0o757] {
        let tmp = private_tempdir();
        let hub = tmp.path().join("hub");
        fs::create_dir(&hub).unwrap();
        let (_repo, snap) = make_repo(&hub);
        chmod(&hub, mode);
        let reason = trusted_snapshot(&snap).expect_err("writable hub must be refused");
        assert!(reason.contains("group- or other-writable"), "{reason}");
        assert!(reason.contains(&format!("mode {mode:o}")), "{reason}");
    }
}

#[test]
fn writable_blobs_dir_is_refused() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    chmod(&repo.join("blobs"), 0o777);
    let reason = trusted_snapshot(&snap).expect_err("writable blobs/ must be refused");
    assert!(reason.contains("blobs"), "{reason}");
}

#[test]
fn blobs_symlinked_into_a_writable_dir_is_refused() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    // Replace blobs/ with a symlink to a private directory below a
    // world-writable one: the canonical target's ancestors are walked.
    let shared = tmp.path().join("shared");
    let target = shared.join("blobs");
    fs::create_dir_all(&target).unwrap();
    chmod(&target, 0o755);
    chmod(&shared, 0o777);
    fs::remove_dir_all(repo.join("blobs")).unwrap();
    std::os::unix::fs::symlink(&target, repo.join("blobs")).unwrap();

    let reason = trusted_snapshot(&snap).expect_err("blobs/ in a writable dir must be refused");
    assert!(reason.contains("shared"), "{reason}");
}

#[test]
fn snapshot_symlinked_into_a_writable_dir_is_refused() {
    let tmp = private_tempdir();
    let (repo, _) = make_repo(tmp.path());
    let shared = tmp.path().join("shared");
    let planted = shared.join("snap");
    fs::create_dir_all(&planted).unwrap();
    chmod(&planted, 0o755);
    chmod(&shared, 0o777);
    let link = repo.join("snapshots").join("planted");
    std::os::unix::fs::symlink(&planted, &link).unwrap();

    assert!(trusted_snapshot(&link).is_err());
}
