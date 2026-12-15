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
use std::os::unix::fs::{PermissionsExt, symlink};

const ME: u32 = 1000;
const OTHER: u32 = 1001;

fn chmod(path: &Path, mode: u32) {
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// A tempdir only the current user can write, whatever the umask (tempfile
/// derives the directory's mode from it). It serves as the hub.
fn private_tempdir() -> tempfile::TempDir {
    let tmp = tempfile::tempdir().unwrap();
    chmod(tmp.path(), 0o700);
    tmp
}

/// A minimal HF repo layout under `hub`: `repo/snapshots/abc` with a
/// `config.json` symlink into `repo/blobs` and a `refs/main` naming `abc`,
/// every directory `0755` and every file `0644`.
fn make_repo(hub: &Path) -> (PathBuf, PathBuf) {
    let repo = hub.join("models--owner--model");
    let blobs = repo.join("blobs");
    let snap = repo.join("snapshots").join("abc");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snap).unwrap();
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::write(blobs.join("deadbeef"), b"{}").unwrap();
    fs::write(repo.join("refs").join("main"), b"abc").unwrap();
    symlink("../../blobs/deadbeef", snap.join("config.json")).unwrap();
    for dir in [
        &repo,
        &blobs,
        &repo.join("snapshots"),
        &snap,
        &repo.join("refs"),
    ] {
        chmod(dir, 0o755);
    }
    chmod(&blobs.join("deadbeef"), 0o644);
    chmod(&repo.join("refs").join("main"), 0o644);
    (repo, snap)
}

fn check(hub: &Path, snap: &Path) -> Result<PathBuf, Refusal> {
    trusted_snapshot(hub, snap, None)
}

#[test]
fn component_rule_matches_the_ptx_cache_walk() {
    // Owned by the user or root, not writable by group or others: passes.
    assert_eq!(component_refusal(0o40755, ME, ME, false), None);
    assert_eq!(component_refusal(0o40700, ME, ME, false), None);
    assert_eq!(component_refusal(0o40755, 0, ME, false), None);
    // Root-owned sticky directory (/tmp): passes only as a pass-through
    // ancestor, never as a directory a cache name is looked up in.
    assert_eq!(component_refusal(0o41777, 0, ME, true), None);
    assert_eq!(
        component_refusal(0o41777, 0, ME, false),
        Some(RefusalKind::WritableDir)
    );
    // Group- or other-writable: refused, with no private-group exception.
    for mode in [0o40775, 0o42775, 0o40757, 0o100664, 0o100646] {
        assert_eq!(
            component_refusal(mode, ME, ME, true),
            Some(RefusalKind::WritableDir),
            "{mode:o}"
        );
    }
    assert!(component_refusal(0o40777, 0, ME, true).is_some());
    // Sticky but owned by a non-root user does not count as /tmp.
    assert!(component_refusal(0o41777, ME, ME, true).is_some());
    // Owned by another account: refused whatever the mode.
    assert_eq!(
        component_refusal(0o40755, OTHER, ME, true),
        Some(RefusalKind::NotOwned)
    );
}

#[test]
fn user_owned_0755_repo_is_trusted() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    let canonical = fs::canonicalize(&snap).unwrap();
    assert_eq!(check(tmp.path(), &snap), Ok(canonical.clone()));
    let ref_file = repo.join("refs").join("main");
    assert_eq!(
        trusted_snapshot(tmp.path(), &snap, Some(&ref_file)),
        Ok(canonical)
    );
}

#[test]
fn repo_without_blobs_dir_is_judged_by_the_snapshot_path() {
    let tmp = private_tempdir();
    let repo = tmp.path().join("models--owner--model");
    let snap = repo.join("snapshots").join("abc");
    fs::create_dir_all(&snap).unwrap();
    fs::write(snap.join("config.json"), b"{}").unwrap();
    chmod(&snap.join("config.json"), 0o644);
    for dir in [&repo, &repo.join("snapshots"), &snap] {
        chmod(dir, 0o755);
    }
    assert_eq!(
        check(tmp.path(), &snap),
        Ok(fs::canonicalize(&snap).unwrap())
    );
}

#[test]
fn writable_hub_or_ancestor_of_the_snapshot_is_refused() {
    for mode in [0o775, 0o777, 0o757] {
        let tmp = private_tempdir();
        let hub = tmp.path().join("hub");
        fs::create_dir(&hub).unwrap();
        let (_repo, snap) = make_repo(&hub);
        chmod(&hub, mode);
        let refusal = trusted_snapshot(&hub, &snap, None).expect_err("writable hub");
        assert_eq!(refusal.kind, RefusalKind::WritableDir);
        let reason = refusal.to_string();
        assert!(reason.contains("group- or other-writable"), "{reason}");
        assert!(reason.contains(&format!("mode {mode:o}")), "{reason}");

        // A writable directory above the hub is refused the same way.
        chmod(&hub, 0o755);
        chmod(tmp.path(), mode);
        assert!(trusted_snapshot(&hub, &snap, None).is_err(), "{mode:o}");
    }
}

#[test]
fn writable_blobs_dir_is_refused() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    chmod(&repo.join("blobs"), 0o777);
    let refusal = check(tmp.path(), &snap).expect_err("writable blobs/");
    assert!(refusal.path.ends_with("blobs"), "{refusal}");
}

#[test]
fn group_writable_blob_is_refused() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    chmod(&repo.join("blobs").join("deadbeef"), 0o664);
    let refusal = check(tmp.path(), &snap).expect_err("group-writable blob");
    assert_eq!(refusal.kind, RefusalKind::WritableFile);
    assert!(refusal.path.ends_with("deadbeef"), "{refusal}");
    // The advice names the repo even when the hub is reached through a
    // symlink (macOS `/var` -> `/private/var`), where the refused path is
    // canonical and the lexical repo path is not.
    let fix = refusal.fix().unwrap();
    let repo = fs::canonicalize(&repo).unwrap();
    assert!(
        fix.contains(&format!("chmod -R go-w {}", repo.display())),
        "{fix}"
    );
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
    fs::write(target.join("deadbeef"), b"{}").unwrap();
    chmod(&target.join("deadbeef"), 0o644);
    chmod(&target, 0o755);
    chmod(&shared, 0o777);
    fs::remove_dir_all(repo.join("blobs")).unwrap();
    symlink(&target, repo.join("blobs")).unwrap();

    let refusal = check(tmp.path(), &snap).expect_err("blobs/ in a writable dir");
    assert!(refusal.to_string().contains("shared"), "{refusal}");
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
    symlink(&planted, &link).unwrap();

    assert!(check(tmp.path(), &link).is_err());
}

#[test]
fn snapshot_entries_of_unexpected_types_are_refused() {
    // A link to a directory, a dangling link, and a FIFO.
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    symlink("../../blobs", snap.join("dirlink")).unwrap();
    let refusal = check(tmp.path(), &snap).expect_err("link to a directory");
    assert!(refusal.detail.contains("not a regular file"), "{refusal}");
    fs::remove_file(snap.join("dirlink")).unwrap();

    symlink("../../blobs/missing", snap.join("dangling")).unwrap();
    let refusal = check(tmp.path(), &snap).expect_err("dangling link");
    assert!(refusal.detail.contains("cannot be resolved"), "{refusal}");
    fs::remove_file(snap.join("dangling")).unwrap();

    let fifo = std::ffi::CString::new(snap.join("fifo").as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `fifo` is a valid NUL-terminated path for the call's duration.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o644) }, 0);
    let refusal = check(tmp.path(), &snap).expect_err("FIFO");
    assert!(refusal.detail.contains("not a regular file"), "{refusal}");
    fs::remove_file(snap.join("fifo")).unwrap();

    assert!(check(tmp.path(), &snap).is_ok());
    drop(repo);
}

#[test]
fn snapshot_nested_too_deep_is_refused() {
    let tmp = private_tempdir();
    let (_repo, snap) = make_repo(tmp.path());
    let mut deep = snap.clone();
    for _ in 0..=MAX_DEPTH {
        deep.push("d");
    }
    fs::create_dir_all(&deep).unwrap();
    let mut dir = deep.as_path();
    while dir != snap {
        chmod(dir, 0o755);
        dir = dir.parent().unwrap();
    }
    let refusal = check(tmp.path(), &snap).expect_err("too deep");
    assert!(refusal.detail.contains("levels deep"), "{refusal}");
}

#[test]
fn ref_file_must_be_trusted_and_still_name_the_snapshot() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    let ref_file = repo.join("refs").join("main");

    chmod(&ref_file, 0o664);
    let refusal = trusted_snapshot(tmp.path(), &snap, Some(&ref_file)).expect_err("writable ref");
    assert_eq!(refusal.kind, RefusalKind::WritableFile);
    chmod(&ref_file, 0o644);

    chmod(&repo.join("refs"), 0o777);
    let refusal = trusted_snapshot(tmp.path(), &snap, Some(&ref_file)).expect_err("writable refs/");
    assert_eq!(refusal.kind, RefusalKind::WritableDir);
    chmod(&repo.join("refs"), 0o755);

    fs::write(&ref_file, b"other").unwrap();
    chmod(&ref_file, 0o644);
    let refusal = trusted_snapshot(tmp.path(), &snap, Some(&ref_file)).expect_err("ref moved");
    assert!(refusal.detail.contains("no longer names"), "{refusal}");
}

#[test]
fn hub_file_is_checked_through_its_snapshot() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    let file = snap.join("config.json");
    assert_eq!(
        trusted_hub_file(tmp.path(), &file),
        Ok(fs::canonicalize(&snap).unwrap().join("config.json"))
    );
    chmod(&repo.join("blobs").join("deadbeef"), 0o666);
    assert!(trusted_hub_file(tmp.path(), &file).is_err());
}

fn refusal(path: &str, kind: RefusalKind) -> Refusal {
    Refusal {
        path: PathBuf::from(path),
        kind,
        detail: "is wrong".to_string(),
        repo: Some(PathBuf::from("/hub/models--o--m")),
    }
}

#[test]
fn advice_matches_the_refusal() {
    let snap = Path::new("/hub/models--o--m/snapshots/abc");

    // Another account's file: chmod cannot help, so it must not be offered.
    let warning = refusal_warning(
        snap,
        &refusal("/hub/models--o--m/blobs/x", RefusalKind::NotOwned),
    );
    assert!(!warning.contains("chmod go-w"), "{warning}");
    assert!(warning.contains("chowned"), "{warning}");
    assert!(warning.contains("HF_HUB_CACHE"), "{warning}");

    // A writable file in the repo: recursive chmod of the repo.
    let warning = refusal_warning(
        snap,
        &refusal("/hub/models--o--m/blobs/x", RefusalKind::WritableFile),
    );
    assert!(
        warning.contains("chmod -R go-w /hub/models--o--m"),
        "{warning}"
    );

    // A writable directory inside the repo: recursive; above it: that one only.
    let warning = refusal_warning(
        snap,
        &refusal("/hub/models--o--m/snapshots", RefusalKind::WritableDir),
    );
    assert!(
        warning.contains("chmod -R go-w /hub/models--o--m"),
        "{warning}"
    );
    let warning = refusal_warning(snap, &refusal("/hub", RefusalKind::WritableDir));
    assert!(warning.contains("chmod go-w /hub)"), "{warning}");
    assert!(!warning.contains("-R"), "{warning}");

    // Nothing a permission change fixes: only the private-cache advice.
    let warning = refusal_warning(snap, &refusal("/hub/x", RefusalKind::Other));
    assert!(!warning.contains("chmod"), "{warning}");
    assert!(warning.contains("HF_HUB_CACHE"), "{warning}");
}

#[test]
fn refusal_warning_is_printed_once_per_path() {
    use std::cell::Cell;

    let calls = Cell::new(0);
    let key = Path::new("/hub/models--warn-once-test/snapshots/abc");
    let other = Path::new("/hub/models--warn-once-test/snapshots/def");
    for _ in 0..3 {
        warn_once(key, || {
            calls.set(calls.get() + 1);
            "refused".to_string()
        });
    }
    assert_eq!(calls.get(), 1, "the same path must warn once");
    warn_once(other, || {
        calls.set(calls.get() + 1);
        "refused".to_string()
    });
    assert_eq!(calls.get(), 2, "a different path warns again");
}

/// The starmie tokenizer path: a cached file that passes is read in place; one
/// that fails is fetched again into a private temporary cache, never read.
#[test]
fn hub_file_bytes_reads_a_trusted_copy_and_refetches_an_untrusted_one() {
    let tmp = private_tempdir();
    let (repo, snap) = make_repo(tmp.path());
    let cached = snap.join("config.json");
    let fetched_into = std::cell::RefCell::new(Vec::<PathBuf>::new());
    let fetch = |cache_dir: &Path| -> anyhow::Result<PathBuf> {
        fetched_into.borrow_mut().push(cache_dir.to_path_buf());
        if cache_dir == tmp.path() {
            return Ok(cached.clone());
        }
        // A fresh download into the private temporary cache.
        let file = cache_dir.join("fresh.json");
        fs::create_dir_all(cache_dir).unwrap();
        fs::write(&file, b"fresh").unwrap();
        Ok(file)
    };

    assert_eq!(hub_file_bytes_with(Some(tmp.path()), fetch).unwrap(), b"{}");
    assert_eq!(fetched_into.borrow().len(), 1);

    fs::write(repo.join("blobs").join("deadbeef"), b"planted").unwrap();
    chmod(&repo.join("blobs").join("deadbeef"), 0o666);
    fetched_into.borrow_mut().clear();
    assert_eq!(
        hub_file_bytes_with(Some(tmp.path()), fetch).unwrap(),
        b"fresh"
    );
    let dirs = fetched_into.borrow();
    assert_eq!(dirs.len(), 2);
    // The refetch went to a private directory that is gone afterwards.
    let private = dirs[1].parent().unwrap();
    assert!(
        private.starts_with(std::env::temp_dir()),
        "{}",
        private.display()
    );
    assert!(!private.exists(), "{}", private.display());
}

/// The private refetch only reads a file that resolves inside the directory it
/// created, so a link planted out of it is not followed.
#[test]
fn hub_file_refetch_refuses_a_file_outside_its_private_dir() {
    let tmp = private_tempdir();
    let outside = tmp.path().join("outside.json");
    fs::write(&outside, b"planted").unwrap();
    let err = hub_file_bytes_with(None, |cache_dir| {
        fs::create_dir_all(cache_dir).unwrap();
        let link = cache_dir.join("tokenizer.json");
        symlink(&outside, &link).unwrap();
        Ok(link)
    })
    .expect_err("a file outside the private dir");
    assert!(err.to_string().contains("does not resolve"), "{err}");
}

/// A tokenizer that HuggingFace tooling wrote into the user's real cache passes,
/// read without a network fetch when it is already cached. Ignored: it
/// depends on the machine having fetched the starmie tokenizer before.
#[test]
#[ignore = "needs moondream/starmie-v1 in ~/.cache/huggingface/hub"]
fn real_hf_hub_cache_tokenizer_passes() {
    let Some(home) = dirs::home_dir() else { return };
    let hub = home.join(".cache").join("huggingface").join("hub");
    let repo = hub.join("models--moondream--starmie-v1");
    let Ok(sha) = fs::read_to_string(repo.join("refs").join("main")) else {
        eprintln!("skipping: starmie tokenizer not cached");
        return;
    };
    let file = repo
        .join("snapshots")
        .join(sha.trim())
        .join("tokenizer.json");
    let checked = trusted_hub_file(&hub, &file).expect("the HuggingFace layout passes");
    let bytes = trusted_hub_file_bytes("moondream/starmie-v1", "tokenizer.json").unwrap();
    assert_eq!(bytes, fs::read(checked).unwrap());
}
