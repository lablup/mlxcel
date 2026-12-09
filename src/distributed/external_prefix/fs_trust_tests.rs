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

//! The filesystem tier never reaches outside its directory through a link
//! planted inside it, and refuses a directory another account could change
//! (issue #3699 security review).

use super::*;
use crate::distributed::external_prefix::private_tempdir;
use std::os::unix::fs::{PermissionsExt, symlink};

fn limits() -> FsLimits {
    FsLimits {
        quota_bytes: 1 << 20,
        lease: Duration::ZERO,
        ..FsLimits::default()
    }
}

/// A directory outside the store with content a collector must not touch.
fn outside() -> (tempfile::TempDir, PathBuf) {
    let outside = private_tempdir();
    let victim = outside.path().join("victim");
    fs::create_dir(&victim).unwrap();
    fs::write(victim.join("data"), b"keep").unwrap();
    fs::write(outside.path().join(MANIFEST), b"keep").unwrap();
    (outside, victim)
}

#[test]
fn collection_never_follows_a_link_out_of_the_store() {
    let dir = private_tempdir();
    drop(FsAdapter::open(dir.path(), limits()).unwrap());
    let (outside, victim) = outside();
    let chunks = dir.path().join("v1").join("chunks");
    // A fan directory and a chunk directory that are links out of the store.
    symlink(outside.path(), chunks.join("aa")).unwrap();
    fs::create_dir(chunks.join("bb")).unwrap();
    symlink(outside.path(), chunks.join("bb").join("bb00")).unwrap();
    symlink(
        outside.path(),
        dir.path().join("v1").join("tmp").join("x.tmp"),
    )
    .unwrap();
    let (store, _) = FsAdapter::open(dir.path(), limits()).unwrap();
    assert!(victim.join("data").is_file(), "collection deleted outside");
    assert!(outside.path().join(MANIFEST).is_file());
    assert_eq!(store.used_bytes().unwrap(), 0);
}

#[test]
fn a_world_writable_directory_is_refused() {
    let parent = private_tempdir();
    let shared = parent.path().join("shared");
    fs::create_dir(&shared).unwrap();
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o777)).unwrap();
    let err = FsAdapter::open(&shared, limits()).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    // Refused, not "fixed": the operator's mode is left alone.
    assert_eq!(
        fs::metadata(&shared).unwrap().permissions().mode() & 0o777,
        0o777
    );
    assert!(!shared.join("v1").exists());
}

#[test]
fn a_pre_existing_directory_keeps_its_mode_and_a_link_to_it_is_followed_once() {
    let parent = private_tempdir();
    let real = parent.path().join("real");
    fs::create_dir(&real).unwrap();
    fs::set_permissions(&real, fs::Permissions::from_mode(0o755)).unwrap();
    let link = parent.path().join("link");
    symlink(&real, &link).unwrap();
    let (store, _) = FsAdapter::open(&link, limits()).unwrap();
    assert_eq!(store.root(), fs::canonicalize(&real).unwrap().join("v1"));
    assert_eq!(
        fs::metadata(&real).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        fs::metadata(store.root()).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[test]
fn a_group_writable_directory_is_refused() {
    let parent = private_tempdir();
    let shared = parent.path().join("shared");
    fs::create_dir(&shared).unwrap();
    // Group write, as a `umask 002` user private group leaves it: a group
    // member could replace `v1` after open.
    fs::set_permissions(&shared, fs::Permissions::from_mode(0o775)).unwrap();
    let err = FsAdapter::open(&shared, limits()).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    assert_eq!(
        fs::metadata(&shared).unwrap().permissions().mode() & 0o777,
        0o775
    );
    assert!(!shared.join("v1").exists());
}

#[test]
fn an_ancestor_others_can_write_without_the_sticky_bit_is_refused() {
    let parent = private_tempdir();
    let open_parent = parent.path().join("open");
    let store = open_parent.join("store");
    fs::create_dir_all(&store).unwrap();
    fs::set_permissions(&store, fs::Permissions::from_mode(0o700)).unwrap();
    for mode in [0o777, 0o757, 0o775, 0o1777] {
        // Writable by others (or by the group), and not a root-owned sticky
        // directory: another account could rename `store` away.
        fs::set_permissions(&open_parent, fs::Permissions::from_mode(mode)).unwrap();
        let err = FsAdapter::open(&store, limits()).err().unwrap();
        assert_eq!(
            err.kind(),
            io::ErrorKind::PermissionDenied,
            "{mode:o}: {err}"
        );
        let named = fs::canonicalize(&open_parent).unwrap();
        let named = named.to_string_lossy().into_owned();
        assert!(err.to_string().starts_with(&named), "{mode:o}: {err}");
        assert!(!store.join("v1").exists());
    }
    // The same tree passes once the ancestor is private again.
    fs::set_permissions(&open_parent, fs::Permissions::from_mode(0o755)).unwrap();
    let (adapter, _) = FsAdapter::open(&store, limits()).unwrap();
    assert_eq!(adapter.root(), fs::canonicalize(&store).unwrap().join("v1"));
}

#[test]
fn a_private_directory_under_the_system_temp_directory_is_accepted() {
    // The temporary directory lives under the root-owned sticky `/tmp` (or a
    // private TMPDIR): the sticky exception applies to ancestors only.
    let dir = private_tempdir();
    let (store, recovery) = FsAdapter::open(dir.path(), limits()).unwrap();
    assert_eq!(recovery, Recovery::default());
    assert!(store.root().is_dir());
}

#[test]
fn a_tier_directory_replaced_by_a_link_is_refused() {
    let dir = private_tempdir();
    let (outside, _victim) = outside();
    symlink(outside.path(), dir.path().join("v1")).unwrap();
    let err = FsAdapter::open(dir.path(), limits()).err().unwrap();
    assert_eq!(err.kind(), io::ErrorKind::PermissionDenied, "{err}");
    // Nothing outside was chmodded or created.
    assert!(!outside.path().join("tmp").exists());
    let fresh = private_tempdir();
    drop(FsAdapter::open(fresh.path(), limits()).unwrap());
    let tmp = fresh.path().join("v1").join("tmp");
    fs::remove_dir(&tmp).unwrap();
    symlink(outside.path(), &tmp).unwrap();
    assert!(FsAdapter::open(fresh.path(), limits()).is_err());
}
