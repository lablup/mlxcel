// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! The weight files of a checkpoint directory, and the shard names an untrusted
//! `model.safetensors.index.json` may give them.
//!
//! Shared by the IREE loader and the emitter-side config probes (issues #3338,
//! #4309), which are built without the `iree` feature in unit tests, so the
//! probes read the same files the loader does. This is the only place that
//! reads `weight_map`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Resolve one shard file name from `model.safetensors.index.json` inside
/// `model_dir`. The index comes from an untrusted checkpoint, so a name must be
/// a single plain file name: an absolute path, a `..` component or a nested
/// path would let it point the loader at a file outside the model directory.
/// The rule is [`mlxcel_model_spec::shard::is_plain_shard_name`], shared with
/// `validate_index_shards` in `mlxcel-core`.
pub(crate) fn index_shard_path(
    model_dir: &Path,
    index: &Path,
    file: &str,
) -> Result<PathBuf, String> {
    if !mlxcel_model_spec::shard::is_plain_shard_name(file) {
        return Err(format!(
            "{} names shard {file:?}; shard names must be plain file names inside the model \
             directory",
            index.display()
        ));
    }
    Ok(model_dir.join(file))
}

/// The safetensors files the tensors of `model_dir` may live in, or `None` for
/// a directory with neither an index nor any weights.
///
/// 1. `model.safetensors`, alone, when it exists.
/// 2. The shards the index names, when every one of them exists.
/// 3. Every top-level `*.safetensors` file otherwise. Repackaged conversions
///    ship the source repository's index beside their own shards (ADR 0006).
///
/// An index that names anything but plain file names ([`index_shard_path`]) is
/// hostile rather than stale: it is refused, never scanned past. When the scan
/// finds nothing either, the error is the one the index gave.
pub(crate) fn checkpoint_shard_files(model_dir: &Path) -> Result<Option<Vec<PathBuf>>, String> {
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Ok(Some(vec![single]));
    }
    let index_error = match indexed_shards(model_dir)? {
        IndexedShards::Complete(files) => return Ok(Some(files)),
        IndexedShards::Unusable(error) => Some(error),
        IndexedShards::Missing => None,
    };
    let files = scan_safetensors(model_dir)?;
    match (files.is_empty(), index_error) {
        (false, _) => Ok(Some(files)),
        (true, Some(error)) => Err(error),
        (true, None) => Ok(None),
    }
}

/// [`checkpoint_shard_files`] for a caller that cannot go on without weights.
pub(crate) fn required_shard_files(model_dir: &Path) -> Result<Vec<PathBuf>, String> {
    checkpoint_shard_files(model_dir)?
        .ok_or_else(|| format!("{}: no safetensors weights found", model_dir.display()))
}

/// What `model.safetensors.index.json` says about the shards of a directory.
enum IndexedShards {
    /// Every shard it names exists; sorted, without duplicates.
    Complete(Vec<PathBuf>),
    /// It is unreadable, malformed, or names a shard that is not there.
    Unusable(String),
    /// There is no index.
    Missing,
}

/// Read the index of `model_dir`. `Err` only for a shard name that is not a
/// plain file name, which no caller may fall back from.
fn indexed_shards(model_dir: &Path) -> Result<IndexedShards, String> {
    use IndexedShards::{Complete, Missing, Unusable};
    let index = model_dir.join("model.safetensors.index.json");
    let text = match std::fs::read_to_string(&index) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Missing),
        Err(error) => return Ok(Unusable(format!("read {}: {error}", index.display()))),
    };
    let value: serde_json::Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => return Ok(Unusable(format!("parse {}: {error}", index.display()))),
    };
    let Some(weight_map) = value
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return Ok(Unusable(format!(
            "{}: missing object `weight_map`",
            index.display()
        )));
    };
    // A set: a hostile index may repeat or list a million names.
    let files = weight_map
        .values()
        .filter_map(serde_json::Value::as_str)
        .map(|file| index_shard_path(model_dir, &index, file))
        .collect::<Result<BTreeSet<_>, _>>()?;
    let complete = !files.is_empty()
        && weight_map.values().all(serde_json::Value::is_string)
        && files.iter().all(|file| file.is_file());
    Ok(if complete {
        Complete(files.into_iter().collect())
    } else {
        Unusable(format!(
            "{} does not name a complete set of existing safetensors shards",
            index.display()
        ))
    })
}

/// Every top-level `*.safetensors` file of `model_dir`, sorted. A directory
/// that does not exist holds none.
fn scan_safetensors(model_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let read_error = |error| format!("read {}: {error}", model_dir.display());
    let entries = match std::fs::read_dir(model_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(read_error(error)),
    };
    let mut files = Vec::new();
    for entry in entries {
        let path = entry.map_err(read_error)?.path();
        let named = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".safetensors"));
        if named && path.is_file() {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: &str = "model.safetensors.index.json";

    fn write_index(dir: &Path, files: &[&str]) {
        let map: serde_json::Map<String, serde_json::Value> = files
            .iter()
            .enumerate()
            .map(|(i, file)| (format!("t{i}"), serde_json::json!(file)))
            .collect();
        let text = serde_json::json!({ "weight_map": map }).to_string();
        std::fs::write(dir.join(INDEX), text).unwrap();
    }

    /// Issue #4309: a stale, malformed or missing index resolves to the shards
    /// on disk; a complete one names exactly its own shards.
    #[test]
    fn shards_on_disk_are_found_past_an_unusable_index() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        assert_eq!(checkpoint_shard_files(dir), Ok(None), "an empty directory");
        assert_eq!(checkpoint_shard_files(&dir.join("absent")), Ok(None));
        assert!(required_shard_files(dir).is_err());

        let (a, b) = (
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        );
        write_index(dir, &[a]);
        let error = checkpoint_shard_files(dir).unwrap_err();
        assert!(error.contains("complete set"), "no weights at all: {error}");
        std::fs::remove_file(dir.join(INDEX)).unwrap();

        for file in [b, a, "notes.txt"] {
            std::fs::write(dir.join(file), []).unwrap();
        }
        let both = Ok(Some(vec![dir.join(a), dir.join(b)]));
        assert_eq!(checkpoint_shard_files(dir), both, "no index");
        write_index(dir, &[a, "model-00004-of-00004.safetensors"]);
        assert_eq!(checkpoint_shard_files(dir), both, "a stale index");
        for text in ["{", "{}", r#"{"weight_map":{}}"#] {
            std::fs::write(dir.join(INDEX), text).unwrap();
            assert_eq!(checkpoint_shard_files(dir), both, "{text}");
        }
        let text = serde_json::json!({"weight_map": {"x": a, "y": 1}}).to_string();
        std::fs::write(dir.join(INDEX), text).unwrap();
        assert_eq!(checkpoint_shard_files(dir), both, "a non-string entry");

        write_index(dir, &[b, b]);
        assert_eq!(checkpoint_shard_files(dir), Ok(Some(vec![dir.join(b)])));
        let single = dir.join("model.safetensors");
        std::fs::write(&single, []).unwrap();
        assert_eq!(checkpoint_shard_files(dir), Ok(Some(vec![single])));
    }

    /// A name that leaves the directory is refused although valid shards are
    /// present, and also when another entry of the index is stale.
    #[test]
    fn a_hostile_index_is_never_scanned_past() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        let good = "model-00001-of-00001.safetensors";
        std::fs::write(dir.join(good), []).unwrap();
        std::fs::create_dir(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/x.safetensors"), []).unwrap();
        for hostile in ["../x.safetensors", "/etc/passwd", "sub/x.safetensors", ".."] {
            for other in [good, "absent.safetensors"] {
                write_index(dir, &[other, hostile]);
                let error = checkpoint_shard_files(dir).unwrap_err();
                assert!(error.contains("plain file names"), "{hostile}: {error}");
            }
        }
    }

    #[test]
    fn only_a_plain_file_name_resolves() {
        let dir = Path::new("/models/m");
        let index = dir.join("model.safetensors.index.json");
        let ok = index_shard_path(dir, &index, "model-00001.safetensors").expect("plain");
        assert_eq!(ok, dir.join("model-00001.safetensors"));
        for bad in ["", "..", "/", "/etc/passwd", "a/b", "../x", "x\0y"] {
            assert!(index_shard_path(dir, &index, bad).is_err(), "{bad:?}");
        }
    }
}
