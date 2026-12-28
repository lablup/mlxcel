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

//! Tests of the shared profile file writer (issue #4588).

use super::*;
use crate::autotune::catalog::BUILTIN_PROFILES;
use serde_json::{Value, json};

fn device() -> DeviceSignature {
    DeviceSignature {
        name: "NVIDIA GB10".into(),
        arch: Some("sm_121".into()),
    }
}

fn model() -> ModelSignature {
    ModelSignature {
        model_type: "gpt_oss".into(),
        quantization: "mxfp4".into(),
        hidden_size: 2880,
        num_hidden_layers: 24,
    }
}

/// A profile as versions before precision entries wrote it, with a section
/// that no version knows.
fn old_profile() -> Value {
    json!({
        "schema": 1,
        "name": "NVIDIA GB10 gpt_oss (mxfp4)",
        "device": {"name": "NVIDIA GB10", "arch": "sm_121"},
        "model": {"model_type": "gpt_oss", "quantization": "mxfp4", "hidden_size": 2880, "num_hidden_layers": 24},
        "workload": {"parallel": 16, "concurrency": 16, "input_len": 512, "output_len": 128},
        "env": {"MLXCEL_PREFILL_CHUNK": "2048"},
        "measured": {"mlxcel_version": "0.9.0", "date": "2026-12-01", "output_tok_s": 100.5, "baseline_tok_s": 90.1},
        "kernel_tactics": [{"op": "head_norm_rope_hpb", "geometry": 32, "rows": 8, "value": 2}],
        "rocm_slots": {"uma": true, "ctx_size": 4096, "kv_unified": false, "pairs": 2, "greedy_matches": true, "slab_plan": true, "prefill_rows": true, "kv_scatter": true},
        "from_a_later_version": {"kept": [1, 2.5, "x"]}
    })
}

fn write(path: &Path, value: &Value) {
    std::fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

fn load(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn an_old_profile_is_rewritten_without_a_change_in_meaning() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    write(&path, &old_profile());
    update_profile(&path, &device(), &model(), |_| Ok(())).unwrap();
    assert_eq!(load(&path), old_profile());
    let once = std::fs::read(&path).unwrap();
    update_profile(&path, &device(), &model(), |_| Ok(())).unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), once, "rewriting is stable");
    for (name, text) in BUILTIN_PROFILES {
        let read = serde_json::to_value(parse_profiles(text).unwrap()).unwrap();
        assert_eq!(read, serde_json::from_str::<Value>(text).unwrap(), "{name}");
    }
}

#[test]
fn a_file_that_is_not_one_matching_profile_is_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let with = |field: &str, value: Value| {
        let mut p = old_profile();
        p[field] = value;
        p.to_string()
    };
    for text in [
        String::new(),
        "{\"schema\": 1, \"env\": {".to_string(),
        "[]".to_string(),
        json!([old_profile(), old_profile()]).to_string(),
        with("schema", json!(2)),
        with("env", json!(7)),
        with("device", json!({"name": "NVIDIA B200"})),
        with("model", json!({"model_type": "llama"})),
        " ".repeat(MAX_PROFILE_BYTES as usize + 1),
    ] {
        std::fs::write(&path, &text).unwrap();
        let mut asked = false;
        let result = update_profile(&path, &device(), &model(), |_| {
            asked = true;
            Ok(())
        });
        let head: String = text.chars().take(60).collect();
        assert!(
            matches!(result, Err(ProfileFileError::Unusable { .. })),
            "{head}"
        );
        assert!(!asked, "{head}");
        assert!(check_profile_target(&path, &device(), &model()).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text, "{head}");
    }
}

#[test]
fn a_refused_edit_changes_nothing_and_a_missing_file_starts_empty() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("made/by/the/tuner/p.json");
    check_profile_target(&path, &device(), &model()).unwrap();
    let refuse = |p: &mut TuningProfile| {
        p.name = "half done".into();
        Err(ProfileFileError::Refused("no".into()))
    };
    assert!(update_profile(&path, &device(), &model(), refuse).is_err());
    assert!(!path.exists());
    let made = update_profile(&path, &device(), &model(), |_| Ok(())).unwrap();
    assert_eq!(made, TuningProfile::empty_for(&device(), &model()));
    let before = std::fs::read(&path).unwrap();
    assert!(update_profile(&path, &device(), &model(), refuse).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

/// Two tuners that finish together must both be in the file afterwards.
#[test]
fn concurrent_writers_do_not_lose_each_others_part() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    std::thread::scope(|scope| {
        for writer in 0..4 {
            let path = &path;
            scope.spawn(move || {
                for n in 0..10 {
                    update_profile(path, &device(), &model(), |p| {
                        p.extra.insert(format!("w{writer}n{n}"), json!(n));
                        Ok(())
                    })
                    .unwrap();
                }
            });
        }
    });
    let profile = read_profile(&path, &device(), &model()).unwrap().unwrap();
    assert_eq!(profile.extra.len(), 40);
}

#[test]
fn a_writer_that_never_finishes_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let result = with_lock(&path, LOCK_TIMEOUT, |_| {
        Ok(with_lock(&path, Duration::from_millis(50), |_| Ok(())))
    })
    .unwrap();
    assert!(matches!(result, Err(ProfileFileError::Busy(_))));
    // The lock ends with its holder, although the file stays.
    with_lock(&path, Duration::from_millis(50), |_| Ok(())).unwrap();
}

#[cfg(unix)]
#[test]
fn an_unwritable_directory_is_found_before_measuring() {
    use std::os::unix::fs::PermissionsExt;
    if crate::private_dir::current_euid() == 0 {
        eprintln!("skipped: root ignores directory permissions");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    update_profile(&path, &device(), &model(), |_| Ok(())).unwrap();
    let before = std::fs::read(&path).unwrap();
    let mode = |m| std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(m));
    mode(0o555).unwrap();
    let checked = check_profile_target(&path, &device(), &model());
    let updated = update_profile(&path, &device(), &model(), |p| {
        p.name = "x".into();
        Ok(())
    });
    mode(0o755).unwrap();
    assert!(matches!(checked, Err(ProfileFileError::Io { .. })));
    assert!(matches!(updated, Err(ProfileFileError::Io { .. })));
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

#[test]
fn printed_text_has_no_control_or_direction_characters() {
    assert_eq!(printable("a\u{1b}[31m\nb\u{202e}c"), "a?[31m?b?c");
    let e = ProfileFileError::Refused("x\r\ny".into());
    assert_eq!(e.to_string(), "x??y");
}

/// In a shared directory another user can put a link or a pipe under any
/// name this writer uses.
#[cfg(unix)]
#[test]
fn a_planted_link_or_pipe_is_neither_followed_nor_waited_for() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("p.json");
    let victim = dir.path().join("victim");
    let lock = dir.path().join(".p.json.lock");
    std::os::unix::fs::symlink(&victim, &lock).unwrap();
    let write = || update_profile(&path, &device(), &model(), |_| Ok(()));
    assert!(matches!(write(), Err(ProfileFileError::Io { .. })));
    assert!(check_profile_target(&path, &device(), &model()).is_err());
    assert!(!victim.exists() && !path.exists());
    std::fs::remove_file(&lock).unwrap();
    let name = std::ffi::CString::new(lock.to_str().unwrap()).unwrap();
    // SAFETY: `name` is a valid C string for the whole call.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    assert!(matches!(write(), Err(ProfileFileError::Io { .. })));
}
