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

//! Unit tests for the repo-id-aware `-m/--model` resolver (issue #94).
//!
//! Network-free by construction: every test exercises a reuse branch (existing
//! path, repo-id shape, legacy CWD, HF-cache, mlxcel store) or a parse/error
//! branch. The download branch (2d) is the only path that touches the network
//! and is covered end-to-end by the acceptance criteria, not by a unit test.

use super::*;
use std::fs;
use std::path::{Path, PathBuf};
// Env-var-sensitive tests must serialize through the crate-wide `ENV_LOCK`
// Rust 2024's `set_var`/`remove_var` are `unsafe` because
// libc's env block has no internal lock and concurrent mutation is UB.
use crate::test_support::env_lock::env_lock;

/// Restore an env var to a prior captured state.
fn restore_env(key: &str, prev: Option<String>) {
    unsafe {
        match prev {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
}

/// Create a complete (loadable) snapshot directory: `dir` plus a `config.json`
/// and a non-zero single-file `model.safetensors`. The weight file is required
/// for the issue #465 full-weight completeness gate to treat the snapshot as
/// complete (a bare `config.json` is now an interrupted download, not a hit).
fn make_complete_snapshot(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), b"{}").unwrap();
    fs::write(dir.join("model.safetensors"), b"weights").unwrap();
}

/// Pin the modes the HF-cache ownership check (issue #3570) accepts on every
/// entry below `base`: `base` itself `0700`, directories `0755`, regular files
/// `0644`, symlinks untouched. Fixtures then do not depend on the process
/// umask (tempfile derives the tempdir's own mode from it, and `fs::write`
/// creates `0664` files under `umask 002`).
#[cfg(unix)]
fn pin_tree(base: &Path) {
    use std::os::unix::fs::PermissionsExt;
    fn pin(dir: &Path) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let meta = fs::symlink_metadata(&path).unwrap();
            if meta.is_dir() {
                fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
                pin(&path);
            } else if meta.is_file() {
                fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
            }
        }
    }
    fs::set_permissions(base, fs::Permissions::from_mode(0o700)).unwrap();
    pin(base);
}

#[cfg(not(unix))]
fn pin_tree(_base: &Path) {}

#[cfg(unix)]
fn chmod(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
}

/// Probe `store::hf_cache_snapshot` with `HF_HUB_CACHE` pointed at `hub`.
#[cfg(unix)]
fn hf_snapshot_in(hub: &Path, repo_id: &str, revision: Option<&str>) -> Option<PathBuf> {
    let _guard = env_lock();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("HF_HUB_CACHE", hub);
        std::env::remove_var("HF_HOME");
    }
    let found = store::hf_cache_snapshot(repo_id, revision);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);
    found
}

/// A repo laid out the way HuggingFace tooling writes it: content in `blobs/`,
/// `snapshots/<sha>/` holding relative symlinks into it (including one in a
/// subdirectory), and `refs/main` naming `<sha>`. Returns `(repo, snapshot)`.
#[cfg(unix)]
fn make_hf_layout(repo: &Path, sha: &str) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::symlink;
    let blobs = repo.join("blobs");
    let snap = repo.join("snapshots").join(sha);
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(snap.join("sub")).unwrap();
    fs::write(blobs.join("c0nf1g"), b"{}").unwrap();
    fs::write(blobs.join("we1ghts"), b"weights").unwrap();
    fs::write(blobs.join("t0k"), b"{}").unwrap();
    symlink("../../blobs/c0nf1g", snap.join("config.json")).unwrap();
    symlink("../../blobs/we1ghts", snap.join("model.safetensors")).unwrap();
    symlink(
        "../../../blobs/t0k",
        snap.join("sub").join("tokenizer.json"),
    )
    .unwrap();
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::write(repo.join("refs").join("main"), sha).unwrap();
    (repo.to_path_buf(), snap)
}

// ── is_repo_id_shape ────────────────────────────────────────────────────────

#[test]
fn repo_id_shape_accepts_owner_name() {
    assert!(is_repo_id_shape("mlx-community/Qwen3-4B-4bit"));
    assert!(is_repo_id_shape("Qwen/Qwen3-4B-4bit"));
    assert!(is_repo_id_shape("owner/model"));
    // `.`, `_`, `-` are all valid HF id characters.
    assert!(is_repo_id_shape("some.owner_1/my-model.v2"));
}

#[test]
fn repo_id_shape_rejects_non_owner_name() {
    // No slash → bare name (not the `owner/name` shape this resolver gates on).
    assert!(!is_repo_id_shape("gpt2"));
    // More than one slash → relative path, not a repo-id.
    assert!(!is_repo_id_shape("models/foo/bar"));
    assert!(!is_repo_id_shape("a/b/c"));
    // Empty segments.
    assert!(!is_repo_id_shape("/model"));
    assert!(!is_repo_id_shape("owner/"));
    assert!(!is_repo_id_shape("/"));
    assert!(!is_repo_id_shape(""));
    // Illegal characters per the locked `[A-Za-z0-9._-]` segment set: space,
    // `~`, `:`. (`~` is not in the allowed set, so `~/model` is rejected.)
    assert!(!is_repo_id_shape("owner name/model"));
    assert!(!is_repo_id_shape("~/model"));
    assert!(!is_repo_id_shape("owner/mo:del"));
}

#[test]
fn repo_id_shape_matches_locked_dot_owner_spec() {
    // The locked regex `^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$` includes `.`, so a
    // value like `./models` *does* match the shape. Back-compat is preserved
    // regardless: `resolve_model_source` checks `value.exists()` (branch 1)
    // before the repo-id branch, so an existing `./models` directory is used
    // as a path. Only a non-existent `./models` would fall through to the
    // repo-id branch (and then fail at the HF API as a malformed owner) — an
    // acceptable user error, not a back-compat regression.
    assert!(is_repo_id_shape("./models"));
}

// ── resolve_model_source: branch 1 (existing path, byte-identical) ───────────

#[test]
fn existing_directory_path_is_used_verbatim() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("local-model");
    fs::create_dir_all(&model).unwrap();

    let resolved = resolve_model_source(&model).unwrap();
    assert_eq!(resolved, model);
}

#[test]
fn existing_file_path_is_used_verbatim() {
    // The on-disk check uses `Path::exists`, which is true for files too. A
    // model loader will reject a file, but the resolver must not second-guess
    // an explicit existing path — that is the byte-identical back-compat rule.
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("weights.safetensors");
    fs::write(&file, b"x").unwrap();

    let resolved = resolve_model_source(&file).unwrap();
    assert_eq!(resolved, file);
}

#[test]
fn existing_path_shaped_like_repo_id_is_still_used_verbatim() {
    // A local directory literally named `owner/name` that exists on disk must
    // be used as-is (branch 1 wins over the repo-id branch). We create the
    // directory under a temp root and resolve via its full path.
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("owner").join("name");
    fs::create_dir_all(&model).unwrap();

    let resolved = resolve_model_source(&model).unwrap();
    assert_eq!(resolved, model);
}

// ── resolve_model_source: branch 4 (error) ──────────────────────────────────

#[test]
fn nonexistent_non_repo_id_value_errors_clearly() {
    // A value that is neither an existing path, an `owner/name` repo-id, nor a
    // bare model-name segment. Since issue #112 a bare segment (e.g.
    // `definitely-not-here`) resolves as `mlx-community/<name>`, so the error
    // arm now requires an illegal segment character such as a space.
    let err = resolve_model_source(Path::new("not a model name")).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("not a model mlxcel can resolve"), "got: {msg}");

    // All three accepted forms must be named, not two (issue #1114). The bare
    // name is the form this error arm is most likely to be reached from: a
    // character outside `is_repo_segment`'s class (here, a space) is exactly
    // what falls through to it.
    assert!(msg.contains("local model directory"), "got: {msg}");
    assert!(msg.contains("owner/name"), "got: {msg}");
    assert!(msg.contains("bare model name"), "got: {msg}");

    // The character class is stated, matching `is_repo_segment` and the
    // sibling `bad_default_org_error`.
    assert!(msg.contains("[A-Za-z0-9._-]"), "got: {msg}");
    assert!(msg.contains("MLXCEL_DEFAULT_ORG"), "got: {msg}");

    // The pre-existing example is preserved.
    assert!(msg.contains("mlx-community/Qwen3-4B-4bit"), "got: {msg}");
}

#[test]
fn nonexistent_multi_segment_path_errors_clearly() {
    // `a/b/c` has too many slashes to be a repo-id and does not exist.
    let err = resolve_model_source(Path::new("no/such/nested/path")).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("not a model mlxcel can resolve"), "got: {msg}");
}

// ── locate_cached_snapshot: branch 2a (legacy ./models/<basename>) ───────────

#[test]
fn locate_prefers_legacy_cwd_models_when_complete() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd_models = tmp.path().join("models");
    let legacy = cwd_models.join("Qwen3-4B-4bit");
    make_complete_snapshot(&legacy);

    // Point the mlxcel store and HF cache at empty temp dirs so only the
    // legacy location can hit.
    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_store = tmp.path().join("store");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("mlx-community/Qwen3-4B-4bit", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(hit, Some(legacy));
}

#[test]
fn locate_ignores_incomplete_legacy_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd_models = tmp.path().join("models");
    // Legacy dir exists but has no config.json → must be skipped.
    fs::create_dir_all(cwd_models.join("Qwen3-4B-4bit")).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_store = tmp.path().join("store");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("mlx-community/Qwen3-4B-4bit", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(hit, None);
}

// ── locate_cached_snapshot: branch 2b (HuggingFace cache reuse) ──────────────

#[test]
fn locate_reuses_hf_cache_snapshot() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = tmp.path().join("hf");
    // Build a fake HF hub snapshot: models--owner--model/snapshots/<sha>/config.json
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let repo_dir = hub.join("models--owner--model");
    let snap = repo_dir.join("snapshots").join(sha);
    make_complete_snapshot(&snap);
    let refs = repo_dir.join("refs");
    fs::create_dir_all(&refs).unwrap();
    fs::write(refs.join("main"), sha).unwrap();
    pin_tree(tmp.path());

    // Empty legacy + empty mlxcel store so only the HF cache can hit.
    let cwd_models = tmp.path().join("no-models");

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_store = tmp.path().join("store");
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::set_var("HF_HUB_CACHE", &hub);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/model", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    // A trusted snapshot comes back by its canonical path on Unix (issue #3570).
    let expected = if cfg!(unix) {
        fs::canonicalize(&snap).unwrap()
    } else {
        snap
    };
    assert_eq!(hit, Some(expected));
}

/// Issue #3570: a hub cache another account can write is never reused; the
/// resolver falls through to the mlxcel store copy instead.
#[cfg(unix)]
#[test]
fn locate_skips_writable_hf_cache_and_uses_store() {
    for writable_mode in [0o775, 0o777] {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path().join("hf");
        let sha = "0123456789abcdef0123456789abcdef01234567";
        let repo_dir = hub.join("models--owner--model");
        let snap = repo_dir.join("snapshots").join(sha);
        make_complete_snapshot(&snap);
        let refs = repo_dir.join("refs");
        fs::create_dir_all(&refs).unwrap();
        fs::write(refs.join("main"), sha).unwrap();
        pin_tree(tmp.path());
        chmod(&hub, writable_mode);

        let store_root = tmp.path().join("store");
        let store_dir = store_root.join("models").join("owner").join("model");
        make_complete_snapshot(&store_dir);
        let cwd_models = tmp.path().join("no-models");

        let _guard = env_lock();
        let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
        let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
        let prev_hf_home = std::env::var("HF_HOME").ok();
        unsafe {
            std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
            std::env::set_var("HF_HUB_CACHE", &hub);
            std::env::remove_var("HF_HOME");
        }

        let hit = locate_cached_snapshot("owner/model", None, &cwd_models, None);
        let direct = store::hf_cache_snapshot("owner/model", None);

        restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
        restore_env("HF_HUB_CACHE", prev_hf_cache);
        restore_env("HF_HOME", prev_hf_home);

        assert_eq!(hit, Some(store_dir), "hub mode {writable_mode:o}");
        assert_eq!(direct, None, "hub mode {writable_mode:o}");
    }
}

/// Issue #3570: a repo entry that is a symlink inside a hub another account
/// can write is refused even when its target tree is private. Whoever can
/// write the hub can swap the entry for a link to any other tree, steering
/// `owner/model` to a different snapshot than the one requested.
#[cfg(unix)]
#[test]
fn hf_repo_symlinked_from_a_writable_hub_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let sha = "0123456789abcdef0123456789abcdef01234567";
    let real_repo = tmp.path().join("private").join("models--owner--model");
    make_hf_layout(&real_repo, sha);
    let hub = tmp.path().join("hf");
    fs::create_dir(&hub).unwrap();
    std::os::unix::fs::symlink(&real_repo, hub.join("models--owner--model")).unwrap();
    pin_tree(tmp.path());

    // The same layout through a private hub resolves, by its canonical path.
    let snap = fs::canonicalize(real_repo.join("snapshots").join(sha)).unwrap();
    assert_eq!(hf_snapshot_in(&hub, "owner/model", None), Some(snap));

    chmod(&hub, 0o777);
    assert_eq!(hf_snapshot_in(&hub, "owner/model", None), None);
}

/// Issue #3570: a HuggingFace-layout snapshot (symlinks into `blobs/`, a
/// subdirectory) in a private hub still resolves.
#[cfg(unix)]
#[test]
fn hf_private_layout_with_blobs_and_subdirs_resolves() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = tmp.path().join("hf");
    let sha = "1111111111111111111111111111111111111111";
    let (_repo, snap) = make_hf_layout(&hub.join("models--owner--model"), sha);
    pin_tree(tmp.path());
    assert_eq!(
        hf_snapshot_in(&hub, "owner/model", None),
        Some(fs::canonicalize(&snap).unwrap())
    );
}

/// Issue #3570: the `refs/<revision>` file picks the snapshot, so a ref file
/// or `refs/` directory another account can write is refused, even when every
/// snapshot it could name is private.
#[cfg(unix)]
#[test]
fn hf_writable_ref_is_refused() {
    let sha = "2222222222222222222222222222222222222222";
    for (what, mode) in [
        ("refs/main", 0o666),
        ("refs/main", 0o664),
        ("refs", 0o777),
        ("refs", 0o775),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path().join("hf");
        let (repo, _snap) = make_hf_layout(&hub.join("models--owner--model"), sha);
        pin_tree(tmp.path());
        chmod(&repo.join(what), mode);
        assert_eq!(
            hf_snapshot_in(&hub, "owner/model", None),
            None,
            "{what} mode {mode:o}"
        );
    }
}

/// Issue #3570: a snapshot that is a symlink inside a writable `snapshots/`
/// directory is refused even when the target is private: the entry itself can
/// be swapped by another account.
#[cfg(unix)]
#[test]
fn hf_symlinked_snapshot_in_writable_snapshots_dir_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let sha = "3333333333333333333333333333333333333333";
    let (_elsewhere_repo, real_snap) = make_hf_layout(
        &tmp.path().join("elsewhere").join("models--owner--model"),
        sha,
    );
    let hub = tmp.path().join("hf");
    let repo = hub.join("models--owner--model");
    fs::create_dir_all(repo.join("snapshots")).unwrap();
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::write(repo.join("refs").join("main"), sha).unwrap();
    std::os::unix::fs::symlink(&real_snap, repo.join("snapshots").join(sha)).unwrap();
    pin_tree(tmp.path());
    assert!(hf_snapshot_in(&hub, "owner/model", None).is_some());

    chmod(&repo.join("snapshots"), 0o777);
    assert_eq!(hf_snapshot_in(&hub, "owner/model", None), None);
}

/// Issue #3570: private directories do not protect a file another account can
/// rewrite in place. A group- or other-writable snapshot file, blob, or file
/// in a snapshot subdirectory is refused.
#[cfg(unix)]
#[test]
fn hf_writable_file_in_snapshot_is_refused() {
    let sha = "4444444444444444444444444444444444444444";
    for (file, mode) in [
        ("blobs/we1ghts", 0o664),
        ("blobs/c0nf1g", 0o646),
        ("blobs/t0k", 0o666),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path().join("hf");
        let (repo, _snap) = make_hf_layout(&hub.join("models--owner--model"), sha);
        pin_tree(tmp.path());
        chmod(&repo.join(file), mode);
        assert_eq!(
            hf_snapshot_in(&hub, "owner/model", None),
            None,
            "{file} mode {mode:o}"
        );
    }

    // A plain (non-symlink) file directly in the snapshot.
    let tmp = tempfile::tempdir().unwrap();
    let hub = tmp.path().join("hf");
    let snap = hub.join("models--owner--model").join("snapshots").join(sha);
    make_complete_snapshot(&snap);
    pin_tree(tmp.path());
    assert!(hf_snapshot_in(&hub, "owner/model", Some(sha)).is_some());
    chmod(&snap.join("model.safetensors"), 0o664);
    assert_eq!(hf_snapshot_in(&hub, "owner/model", Some(sha)), None);
}

// ── locate_cached_snapshot: branch 2c (mlxcel global store) ──────────────────

#[test]
fn locate_uses_mlxcel_store_when_complete() {
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join("store");
    // mlxcel store layout: <root>/models/<owner>/<name>/config.json
    let store_dir = store_root.join("models").join("owner").join("model");
    make_complete_snapshot(&store_dir);

    // Empty legacy + empty HF cache so only the mlxcel store can hit.
    let cwd_models = tmp.path().join("no-models");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/model", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(hit, Some(store_dir));
}

/// Regression (issue #465): an interrupted download leaves the mlxcel store
/// snapshot with `config.json` + an index referencing two shards but only one
/// shard on disk. The old weak gate (config.json present) returned it and the
/// loader then died with `Weight not found`; the full-weight gate must instead
/// treat it as a miss so `resolve_repo_id` re-fetches it.
#[test]
fn locate_ignores_incomplete_store_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join("store");
    let store_dir = store_root.join("models").join("owner").join("model");
    fs::create_dir_all(&store_dir).unwrap();
    fs::write(store_dir.join("config.json"), b"{}").unwrap();
    fs::write(
        store_dir.join("model.safetensors.index.json"),
        br#"{"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#,
    )
    .unwrap();
    // Only the first shard landed before the download was interrupted.
    fs::write(store_dir.join("model-00001-of-00002.safetensors"), b"a").unwrap();

    // Empty legacy + empty HF cache so only the (incomplete) store could hit.
    let cwd_models = tmp.path().join("no-models");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/model", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(hit, None, "an interrupted store snapshot must not be a hit");
}

// ── locate_cached_snapshot: --models-dir override (issue #107) ───────────────

#[test]
fn locate_uses_override_models_root_for_store_probe() {
    let tmp = tempfile::tempdir().unwrap();
    // The OVERRIDE models root holds the snapshot directly (no `models/`
    // subdir): <override>/<owner>/<name>/config.json.
    let override_root = tmp.path().join("custom-store");
    let store_dir = override_root.join("owner").join("model");
    make_complete_snapshot(&store_dir);

    // Decoy cache-root store that must be IGNORED when the override is passed.
    // Stage a different (also-complete) snapshot there to prove we do not read
    // it. Empty legacy + empty HF cache so only the store probe can hit.
    let cwd_models = tmp.path().join("no-models");
    let decoy_cache = tmp.path().join("decoy-cache");
    make_complete_snapshot(&decoy_cache.join("models").join("owner").join("model"));
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_models_dir = std::env::var("MLXCEL_MODELS_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &decoy_cache);
        std::env::remove_var("MLXCEL_MODELS_DIR");
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/model", None, &cwd_models, Some(&override_root));

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("MLXCEL_MODELS_DIR", prev_models_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    // The hit must be the override-root snapshot, not the decoy cache-root one.
    assert_eq!(hit, Some(store_dir));
}

#[test]
fn resolve_model_source_with_override_reuses_override_store() {
    // End-to-end (network-free): a repo-id that is not a path but IS present
    // under the override models root resolves there with no download.
    let tmp = tempfile::tempdir().unwrap();
    let override_root = tmp.path().join("custom-store");
    let store_dir = override_root.join("owner").join("model");
    make_complete_snapshot(&store_dir);
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();

    // Run from a CWD with no `./models` so the legacy probe misses.
    let run_dir = tmp.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_models_dir = std::env::var("MLXCEL_MODELS_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let prev_cwd = std::env::current_dir().ok();
    unsafe {
        // Point the cache-root store elsewhere (empty) to prove the override wins.
        std::env::set_var("MLXCEL_CACHE_DIR", tmp.path().join("empty-cache"));
        std::env::remove_var("MLXCEL_MODELS_DIR");
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }
    std::env::set_current_dir(&run_dir).unwrap();

    let resolved =
        resolve_model_source_with_override(Path::new("owner/model"), Some(&override_root), None);

    if let Some(cwd) = prev_cwd {
        let _ = std::env::set_current_dir(cwd);
    }
    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("MLXCEL_MODELS_DIR", prev_models_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(resolved.unwrap(), store_dir);
}

#[test]
fn locate_returns_none_on_total_miss() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd_models = tmp.path().join("no-models");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    let empty_store = tmp.path().join("store");

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/never-downloaded", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(hit, None);
}

// ── precedence: legacy CWD beats both HF cache and mlxcel store ──────────────

#[test]
fn legacy_cwd_wins_over_hf_and_store() {
    let tmp = tempfile::tempdir().unwrap();

    // Populate all three locations for the same repo-id.
    let cwd_models = tmp.path().join("models");
    let legacy = cwd_models.join("model");
    make_complete_snapshot(&legacy);

    let hub = tmp.path().join("hf");
    let sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let repo_dir = hub.join("models--owner--model");
    make_complete_snapshot(&repo_dir.join("snapshots").join(sha));
    let refs = repo_dir.join("refs");
    fs::create_dir_all(&refs).unwrap();
    fs::write(refs.join("main"), sha).unwrap();

    let store_root = tmp.path().join("store");
    make_complete_snapshot(&store_root.join("models").join("owner").join("model"));

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::set_var("HF_HUB_CACHE", &hub);
        std::env::remove_var("HF_HOME");
    }

    let hit = locate_cached_snapshot("owner/model", None, &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    // Legacy CWD must win the precedence race.
    assert_eq!(hit, Some(legacy));
}

// ── end-to-end reuse via resolve_model_source (store hit, no download) ───────

#[test]
fn resolve_model_source_reuses_store_without_download() {
    // A repo-id that does not exist as a path but is already in the mlxcel
    // store must resolve to the store dir with no network access.
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join("store");
    let store_dir = store_root.join("models").join("owner").join("model");
    make_complete_snapshot(&store_dir);
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();

    // Run from a CWD with no `./models` so branch 2a misses. The resolver uses
    // a relative `./models`, so we chdir into an empty temp dir for this test.
    let run_dir = tmp.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let prev_cwd = std::env::current_dir().ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }
    std::env::set_current_dir(&run_dir).unwrap();

    let resolved = resolve_model_source(Path::new("owner/model"));

    if let Some(cwd) = prev_cwd {
        let _ = std::env::set_current_dir(cwd);
    }
    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(resolved.unwrap(), store_dir);
}

/// Smoke check that the legacy models constant did not drift from the
/// downloader's own basename helper expectations.
#[test]
fn legacy_models_dir_basename_roundtrip() {
    assert_eq!(LEGACY_MODELS_DIR, "models");
    let legacy = PathBuf::from(LEGACY_MODELS_DIR).join(repo_basename("owner/model"));
    assert_eq!(legacy, PathBuf::from("models/model"));
}

// ── resolve_model_source: branch 3 (bare name → default org, issue #112) ─────

#[test]
fn bare_name_expands_to_default_org_and_reuses_store() {
    // A bare, prefix-less name resolves as `mlx-community/<name>` and, when that
    // repo is already in the mlxcel store, reuses it with no network access.
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join("store");
    let store_dir = store_root
        .join("models")
        .join("mlx-community")
        .join("Qwen3-4B-4bit");
    make_complete_snapshot(&store_dir);
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    let run_dir = tmp.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_default_org = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let prev_cwd = std::env::current_dir().ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::remove_var("MLXCEL_DEFAULT_ORG");
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }
    std::env::set_current_dir(&run_dir).unwrap();

    let resolved = resolve_model_source(Path::new("Qwen3-4B-4bit"));

    if let Some(cwd) = prev_cwd {
        let _ = std::env::set_current_dir(cwd);
    }
    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("MLXCEL_DEFAULT_ORG", prev_default_org);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(resolved.unwrap(), store_dir);
}

#[test]
fn bare_name_honors_default_org_override() {
    // `MLXCEL_DEFAULT_ORG` overrides the `mlx-community` default.
    let tmp = tempfile::tempdir().unwrap();
    let store_root = tmp.path().join("store");
    let store_dir = store_root.join("models").join("acme").join("my-model");
    make_complete_snapshot(&store_dir);
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    let run_dir = tmp.path().join("run");
    fs::create_dir_all(&run_dir).unwrap();

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_default_org = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let prev_cwd = std::env::current_dir().ok();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &store_root);
        std::env::set_var("MLXCEL_DEFAULT_ORG", "acme");
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }
    std::env::set_current_dir(&run_dir).unwrap();

    let resolved = resolve_model_source(Path::new("my-model"));

    if let Some(cwd) = prev_cwd {
        let _ = std::env::set_current_dir(cwd);
    }
    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("MLXCEL_DEFAULT_ORG", prev_default_org);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(resolved.unwrap(), store_dir);
}

#[test]
fn default_org_falls_back_when_unset_or_blank() {
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();

    unsafe { std::env::remove_var("MLXCEL_DEFAULT_ORG") };
    assert_eq!(default_org(), "mlx-community");

    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "   ") };
    assert_eq!(default_org(), "mlx-community");

    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "acme") };
    assert_eq!(default_org(), "acme");

    restore_env("MLXCEL_DEFAULT_ORG", prev);
}

#[test]
fn bare_name_with_invalid_default_org_errors_without_network() {
    // A slash in MLXCEL_DEFAULT_ORG would yield a multi-segment repo-id; the
    // resolver rejects it up front rather than attempting a malformed download.
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "owner/extra") };

    let err = resolve_model_source(Path::new("my-model")).unwrap_err();
    let msg = format!("{err}");

    restore_env("MLXCEL_DEFAULT_ORG", prev);

    assert!(msg.contains("MLXCEL_DEFAULT_ORG"), "got: {msg}");
    assert!(msg.contains("invalid repo-id"), "got: {msg}");
}

// ── normalize_repo_id (issue #171): shared bare-name → default-org expansion ──
//
// `normalize_repo_id` is the funnel the `download` verb uses so a bare,
// prefix-less name expands to `<default-org>/<name>` exactly like resolver
// step 3. These mirror the branch-3 (#112) cases above but exercise the shared
// helper directly (no filesystem / network), asserting only the returned id.

#[test]
fn normalize_bare_name_prepends_default_org() {
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::remove_var("MLXCEL_DEFAULT_ORG") };

    let resolved = normalize_repo_id("gemma-4-26B-A4B-it-qat-4bit").unwrap();

    restore_env("MLXCEL_DEFAULT_ORG", prev);
    assert_eq!(resolved, "mlx-community/gemma-4-26B-A4B-it-qat-4bit");
}

#[test]
fn normalize_bare_name_honors_default_org_override() {
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "acme") };

    let resolved = normalize_repo_id("my-model").unwrap();

    restore_env("MLXCEL_DEFAULT_ORG", prev);
    assert_eq!(resolved, "acme/my-model");
}

#[test]
fn normalize_bare_name_falls_back_on_blank_default_org() {
    // A blank / whitespace-only override falls back to the `mlx-community`
    // default, matching `default_org`.
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "   ") };

    let resolved = normalize_repo_id("my-model").unwrap();

    restore_env("MLXCEL_DEFAULT_ORG", prev);
    assert_eq!(resolved, "mlx-community/my-model");
}

#[test]
fn normalize_passes_through_owner_name_unchanged() {
    // An explicit `owner/name` id (or any multi-slash value) is not a bare
    // segment, so it is returned verbatim — idempotent, no second org prefix.
    // The default-org env var is irrelevant here; we pin it to a non-default
    // value to prove the expansion branch never runs for a slash-bearing id.
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "acme") };

    assert_eq!(
        normalize_repo_id("mlx-community/Qwen3-4B-4bit").unwrap(),
        "mlx-community/Qwen3-4B-4bit"
    );
    assert_eq!(normalize_repo_id("a/b/c").unwrap(), "a/b/c");

    restore_env("MLXCEL_DEFAULT_ORG", prev);
}

#[test]
fn normalize_bare_name_with_invalid_default_org_errors() {
    // A `/` in MLXCEL_DEFAULT_ORG expands the bare name into a multi-segment
    // (invalid) repo-id; the normalizer rejects it up front with the same
    // actionable `bad_default_org_error` the resolver uses.
    let _guard = env_lock();
    let prev = std::env::var("MLXCEL_DEFAULT_ORG").ok();
    unsafe { std::env::set_var("MLXCEL_DEFAULT_ORG", "owner/extra") };

    let err = normalize_repo_id("my-model").unwrap_err();
    let msg = format!("{err}");

    restore_env("MLXCEL_DEFAULT_ORG", prev);

    assert!(msg.contains("MLXCEL_DEFAULT_ORG"), "got: {msg}");
    assert!(msg.contains("invalid repo-id"), "got: {msg}");
}

// ── --revision (issue #1113) ────────────────────────────────────────────────

#[test]
fn revision_with_existing_local_path_errors() {
    // Step 1 returns an existing path verbatim and has no revision to resolve
    // against it, so a revision passed alongside one can only be a mistaken
    // expectation. Refusing names the mistake; ignoring it would leave the
    // user believing they had pinned something.
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("local-model");
    make_complete_snapshot(&model);

    let err = resolve_model_source_with_override(&model, None, Some("v2")).unwrap_err();
    let msg = format!("{err}");

    assert!(msg.contains("--revision v2"), "got: {msg}");
    assert!(msg.contains("existing local path"), "got: {msg}");
}

#[test]
fn no_revision_with_existing_local_path_is_unchanged() {
    // The pre-#1113 behavior for a local path must be byte-identical.
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("local-model");
    make_complete_snapshot(&model);

    let resolved = resolve_model_source_with_override(&model, None, None).unwrap();

    assert_eq!(resolved, model);
}

#[test]
fn locate_skips_legacy_cwd_dir_for_a_revision_request() {
    // The legacy `./models/<basename>` directory records no revision, so it
    // must not answer a revision-qualified request. Without a revision the
    // same directory is a hit (see `locate_prefers_legacy_cwd_models_when_complete`).
    let tmp = tempfile::tempdir().unwrap();
    let cwd_models = tmp.path().join("models");
    let legacy = cwd_models.join("Qwen3-4B-4bit");
    make_complete_snapshot(&legacy);

    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_store = tmp.path().join("store");
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let without_revision =
        locate_cached_snapshot("mlx-community/Qwen3-4B-4bit", None, &cwd_models, None);
    let with_revision =
        locate_cached_snapshot("mlx-community/Qwen3-4B-4bit", Some("v2"), &cwd_models, None);

    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(without_revision, Some(legacy));
    assert_eq!(with_revision, None);
}

#[test]
fn locate_skips_mlxcel_store_for_a_revision_request() {
    // Same reasoning as the legacy directory: `<models_root>/<owner>/<name>`
    // carries no revision component, so it cannot answer for a specific one.
    let tmp = tempfile::tempdir().unwrap();
    let cwd_models = tmp.path().join("models");
    let models_root = tmp.path().join("store-root");
    let store_dir = models_root.join("mlx-community").join("Qwen3-4B-4bit");
    make_complete_snapshot(&store_dir);

    let _guard = env_lock();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let without_revision = locate_cached_snapshot(
        "mlx-community/Qwen3-4B-4bit",
        None,
        &cwd_models,
        Some(models_root.as_path()),
    );
    let with_revision = locate_cached_snapshot(
        "mlx-community/Qwen3-4B-4bit",
        Some("v2"),
        &cwd_models,
        Some(models_root.as_path()),
    );

    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert_eq!(without_revision, Some(store_dir));
    assert_eq!(with_revision, None);
}

#[test]
fn revision_request_refuses_to_download_into_an_occupied_store() {
    // The store is not revision-namespaced, and `download_repo` skips the
    // fetch when every wanted filename is already present and non-zero. So a
    // revision-qualified request against an occupied store directory would
    // silently return whichever revision is already there. It must fail
    // instead, and it must fail WITHOUT touching the network.
    let tmp = tempfile::tempdir().unwrap();
    let models_root = tmp.path().join("store-root");
    let store_dir = models_root.join("mlx-community").join("Qwen3-4B-4bit");
    make_complete_snapshot(&store_dir);

    let _guard = env_lock();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_hf = tmp.path().join("hf");
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }

    let err = resolve_model_source_with_override(
        Path::new("mlx-community/Qwen3-4B-4bit"),
        Some(models_root.as_path()),
        Some("v2"),
    )
    .unwrap_err();
    let msg = format!("{err}");

    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);

    assert!(msg.contains("revision 'v2'"), "got: {msg}");
    assert!(msg.contains("not revision-namespaced"), "got: {msg}");
    assert!(msg.contains("--models-dir"), "got: {msg}");
    // The refusal must not be reported as a download failure: nothing was
    // fetched.
    assert!(!msg.contains("failed to download"), "got: {msg}");
}

// ── format gate (issue #1434) ───────────────────────────────────────────────

#[test]
fn an_existing_gguf_file_is_rejected_before_the_existing_path_branch() {
    // The whole point of running the format gate before step 1: this file
    // EXISTS, so without the gate it is returned verbatim and the operator
    // gets a missing-`config.json` error from the loader instead.
    let tmp = tempfile::tempdir().unwrap();
    let gguf = tmp.path().join("gemma-3-4b-it-Q4_K_M.gguf");
    fs::write(&gguf, b"GGUF").unwrap();

    let err = resolve_model_source(&gguf).unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("GGUF file"), "got: {msg}");
    assert!(
        msg.contains("-m mlx-community/gemma-3-4b-it-4bit"),
        "got: {msg}"
    );
}

#[test]
fn a_model_url_shaped_value_is_rejected_with_the_repo_id_to_use() {
    let err = resolve_model_source(Path::new(
        "https://huggingface.co/mlx-community/Qwen3-4B-4bit",
    ))
    .unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("-m mlx-community/Qwen3-4B-4bit"), "got: {msg}");
    // Not the generic "not a model name" arm.
    assert!(!msg.contains("is not an existing path"), "got: {msg}");
}

// ── offline mode (issue #1434) ──────────────────────────────────────────────

/// Point every reuse location at empty temp directories so a repo-id request
/// is a guaranteed miss, and run `body` with that environment installed.
fn with_empty_caches<T>(tmp: &Path, body: impl FnOnce() -> T) -> T {
    let _guard = env_lock();
    let prev_cache_dir = std::env::var("MLXCEL_CACHE_DIR").ok();
    let prev_models_dir = std::env::var("MLXCEL_MODELS_DIR").ok();
    let prev_hf_cache = std::env::var("HF_HUB_CACHE").ok();
    let prev_hf_home = std::env::var("HF_HOME").ok();
    let empty_store = tmp.join("store");
    let empty_hf = tmp.join("hf");
    fs::create_dir_all(&empty_store).unwrap();
    fs::create_dir_all(&empty_hf).unwrap();
    unsafe {
        std::env::set_var("MLXCEL_CACHE_DIR", &empty_store);
        std::env::remove_var("MLXCEL_MODELS_DIR");
        std::env::set_var("HF_HUB_CACHE", &empty_hf);
        std::env::remove_var("HF_HOME");
    }
    let out = body();
    restore_env("MLXCEL_CACHE_DIR", prev_cache_dir);
    restore_env("MLXCEL_MODELS_DIR", prev_models_dir);
    restore_env("HF_HUB_CACHE", prev_hf_cache);
    restore_env("HF_HOME", prev_hf_home);
    out
}

#[test]
fn offline_mode_turns_a_repo_id_miss_into_an_error_without_downloading() {
    let tmp = tempfile::tempdir().unwrap();
    // Step 2a probes `./models/<basename>` against the process working
    // directory, so without this the test finds a real checkpoint on any
    // machine that has downloaded it and never reaches the offline arm.
    let empty_cwd_models = tmp.path().join("cwd-models");
    let msg = with_empty_caches(tmp.path(), || {
        let err = resolve_model_source_with_options(
            Path::new("mlx-community/Qwen3-4B-4bit"),
            ModelSourceOptions {
                offline: true,
                cwd_models_dir: Some(empty_cwd_models.as_path()),
                ..ModelSourceOptions::default()
            },
        )
        .unwrap_err();
        format!("{err}")
    });
    assert!(msg.contains("offline mode is on"), "got: {msg}");
    assert!(msg.contains("mlx-community/Qwen3-4B-4bit"), "got: {msg}");
    assert!(msg.contains("mlxcel download"), "got: {msg}");
    // The refusal must be the offline arm, not a download failure.
    assert!(!msg.contains("failed to download"), "got: {msg}");
}

#[test]
fn offline_mode_still_answers_from_the_mlxcel_store() {
    // `--offline` forces use of the cache; it does not disable the cache.
    let tmp = tempfile::tempdir().unwrap();
    let models_root = tmp.path().join("store-root");
    let store_dir = models_root.join("mlx-community").join("Qwen3-4B-4bit");
    make_complete_snapshot(&store_dir);

    // See the sibling test: step 2a would otherwise answer from the developer's
    // own `./models` and this would assert the wrong path.
    let empty_cwd_models = tmp.path().join("cwd-models");
    let resolved = with_empty_caches(tmp.path(), || {
        resolve_model_source_with_options(
            Path::new("mlx-community/Qwen3-4B-4bit"),
            ModelSourceOptions {
                models_dir: Some(models_root.as_path()),
                offline: true,
                cwd_models_dir: Some(empty_cwd_models.as_path()),
                ..ModelSourceOptions::default()
            },
        )
        .expect("a cached snapshot must resolve offline")
    });
    assert_eq!(resolved, store_dir);
}

#[test]
fn offline_mode_rejects_malformed_index_in_store_and_cwd_until_repaired() {
    let repo = "owner/malformed-index";
    for legacy in [false, true] {
        let tmp = tempfile::tempdir().unwrap();
        let models_root = tmp.path().join("store-root");
        let cwd_models = tmp.path().join("cwd-models");
        let snapshot = if legacy {
            cwd_models.join("malformed-index")
        } else {
            models_root.join(repo)
        };
        make_complete_snapshot(&snapshot);
        let index = snapshot.join("model.safetensors.index.json");
        let resolve = || {
            resolve_model_source_with_options(
                Path::new(repo),
                ModelSourceOptions {
                    models_dir: Some(&models_root),
                    cwd_models_dir: Some(&cwd_models),
                    offline: true,
                    ..ModelSourceOptions::default()
                },
            )
        };

        fs::write(&index, br#"{"weight_map":{"#).unwrap();
        let err = with_empty_caches(tmp.path(), resolve).unwrap_err();
        assert!(err.to_string().contains("offline mode is on"), "got: {err}");

        // Repair only the index: the same cache location must now be a hit.
        fs::write(&index, br#"{"weight_map":{"t":"model.safetensors"}}"#).unwrap();
        assert_eq!(with_empty_caches(tmp.path(), resolve).unwrap(), snapshot);
    }
}

#[test]
fn draft_model_source_resolves_a_repo_id_and_ignores_the_target_revision() {
    // `--draft-model owner/name` must go through the same store lookup as `-m`,
    // and the target's `--revision` must not be applied to the drafter.
    let tmp = tempfile::tempdir().unwrap();
    let models_root = tmp.path().join("store-root");
    let store_dir = models_root.join("mlx-community").join("Qwen3-0.6B-4bit");
    make_complete_snapshot(&store_dir);
    let empty_cwd_models = tmp.path().join("cwd-models");
    let resolved = with_empty_caches(tmp.path(), || {
        resolve_draft_model_source(
            Path::new("mlx-community/Qwen3-0.6B-4bit"),
            ModelSourceOptions {
                models_dir: Some(models_root.as_path()),
                revision: Some("target-only-rev"),
                offline: true,
                cwd_models_dir: Some(empty_cwd_models.as_path()),
                ..ModelSourceOptions::default()
            },
        )
        .expect("a cached drafter snapshot must resolve")
    });
    assert_eq!(resolved, store_dir);

    // A local drafter directory is returned verbatim even with a target revision.
    let local = tmp.path().join("local-drafter");
    fs::create_dir_all(&local).unwrap();
    let resolved = resolve_draft_model_source(
        &local,
        ModelSourceOptions {
            revision: Some("target-only-rev"),
            ..ModelSourceOptions::default()
        },
    )
    .expect("a local drafter path must pass through");
    assert_eq!(resolved, local);
}

#[test]
fn offline_mode_leaves_an_existing_local_path_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("Qwen3-4B-4bit");
    make_complete_snapshot(&model);

    let resolved = resolve_model_source_with_options(
        &model,
        ModelSourceOptions {
            offline: true,
            ..ModelSourceOptions::default()
        },
    )
    .expect("a local path resolves offline");
    assert_eq!(resolved, model);
}

#[test]
fn the_offline_diagnostic_reports_the_revision_when_one_was_requested() {
    let tmp = tempfile::tempdir().unwrap();
    let msg = with_empty_caches(tmp.path(), || {
        let err = resolve_model_source_with_options(
            Path::new("mlx-community/Qwen3-4B-4bit"),
            ModelSourceOptions {
                revision: Some("v2"),
                offline: true,
                ..ModelSourceOptions::default()
            },
        )
        .unwrap_err();
        format!("{err}")
    });
    assert!(msg.contains("revision 'v2'"), "got: {msg}");
}
