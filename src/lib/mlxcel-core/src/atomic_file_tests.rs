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

//! Tests of the shared atomic writer (issue #4588).

use super::*;

fn names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

#[test]
fn an_interrupted_write_keeps_the_previous_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.json");
    write_atomic(&path, b"old").unwrap();
    let seen = write_atomic_with(&path, b"new and longer", 0o644, || {
        // Everything is written, and a reader still sees the old file.
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        Err(io::Error::other("interrupted"))
    });
    assert!(seen.is_err());
    assert_eq!(std::fs::read(&path).unwrap(), b"old");
    assert_eq!(names(dir.path()), ["a.json"], "no temporary file is left");
}

/// A killed process cleans nothing up. Its leftovers must not stop the next
/// writer, even one with the same process id.
#[test]
fn a_leftover_temporary_file_is_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.json");
    let (left, file) = create_temporary(&path, 0o644).unwrap();
    drop(file);
    std::fs::write(&left, "half").unwrap();
    // Occupy the names this process would try next as well.
    for _ in 0..3 {
        create_temporary(&path, 0o644).unwrap();
    }
    write_atomic(&path, b"whole").unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"whole");
    assert_eq!(std::fs::read(&left).unwrap(), b"half");
}

#[test]
fn a_directory_or_missing_parent_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(write_atomic(dir.path(), b"x").is_err());
    assert!(write_atomic(&dir.path().join("no/such/a.json"), b"x").is_err());
}

#[cfg(unix)]
#[test]
fn links_and_modes_survive_a_replacement() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = tempfile::tempdir().unwrap();
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let target = dir.path().join("target.json");
    write_atomic(&target, b"1").unwrap();
    assert_eq!(mode(&target) & 0o022, 0, "a new file is not group-writable");
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o640)).unwrap();
    let link = dir.path().join("link.json");
    symlink(&target, &link).unwrap();
    write_atomic(&link, b"2").unwrap();
    assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink());
    assert_eq!(std::fs::read(&target).unwrap(), b"2");
    assert_eq!(mode(&target), 0o640);
    let private = dir.path().join("private.json");
    write_atomic_private(&private, b"3").unwrap();
    assert_eq!(mode(&private), 0o600);
    let dangling = dir.path().join("dangling.json");
    symlink(dir.path().join("gone"), &dangling).unwrap();
    assert!(write_atomic(&dangling, b"4").is_err());
}
