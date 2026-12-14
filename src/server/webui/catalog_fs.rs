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

use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::catalog_files::{
    CatalogFiles, ConfigFile, IndexFile, hex_digest, modified_nanos, path_label, truncate_reason,
};
use super::catalog_index::WeightMap;
use super::catalog_types::{MAX_DISK_DEPTH, MAX_DISK_FILES};

pub(super) struct Completeness {
    pub(super) ok: bool,
    pub(super) reason: String,
}

impl Completeness {
    fn complete() -> Self {
        Self {
            ok: true,
            reason: String::new(),
        }
    }

    fn incomplete(reason: impl Into<String>) -> Self {
        Self {
            ok: false,
            reason: truncate_reason(reason.into()),
        }
    }
}

pub(super) fn completeness(path: &Path, files: &CatalogFiles) -> Completeness {
    if !files.config.regular {
        return Completeness::incomplete("config.json is missing");
    }
    match &files.index {
        IndexFile::Absent | IndexFile::NotRegular(_) => {}
        IndexFile::Unusable { reason, .. } => return Completeness::incomplete(reason.as_str()),
        IndexFile::Parsed {
            weight_map: None, ..
        } => return Completeness::incomplete("safetensors index has no weight_map"),
        IndexFile::Parsed {
            weight_map: Some(map),
            ..
        } => return indexed_completeness(path, map, &files.config),
    }
    let entries = match bounded_read_dir_paths(path) {
        Ok(entries) => entries,
        Err(reason) => return Completeness::incomplete(reason),
    };
    let has_shard = entries.iter().any(|entry| {
        entry.extension().is_some_and(|ext| ext == "safetensors") && regular_nonzero_file(entry)
    });
    if has_shard {
        Completeness::complete()
    } else {
        Completeness::incomplete("no non-empty SafeTensors shard was found")
    }
}

fn indexed_completeness(path: &Path, map: &WeightMap, config: &ConfigFile) -> Completeness {
    if map.is_empty {
        return Completeness::incomplete("safetensors index has an empty weight_map");
    }
    let sidecar = match declared_sidecar_shard(path, map, config) {
        Ok(sidecar) => sidecar,
        // Without the config's sidecar declaration the path cannot be judged.
        Err(UnsafeShardPath) if config.too_large => {
            return Completeness::incomplete(config.error.clone().unwrap_or_default());
        }
        Err(UnsafeShardPath) => {
            return Completeness::incomplete("safetensors index contains an unsafe shard path");
        }
    };
    if map.shards_overflow {
        return Completeness::incomplete("safetensors index exceeds the catalog shard limit");
    }
    // Ask the shared rule, not the index alone: a repackaged mlx-community quant ships a stale
    // index naming shards that never existed on disk while holding one `*.safetensors` the index
    // does not name, and the loader globs that and loads it. Judging by the index alone marked
    // every such checkpoint unusable in the catalog while `mlxcel generate` ran it fine.
    let missing = crate::downloader::missing_shards_with_sidecar(
        path,
        map.shards.iter().map(String::as_str),
        sidecar.as_deref(),
    );
    match missing.first() {
        Some(missing) => {
            Completeness::incomplete(format!("required shard '{missing}' is missing or empty"))
        }
        None => Completeness::complete(),
    }
}

struct UnsafeShardPath;

/// Checks that every indexed shard is a plain filename or the OptiQ vision
/// sidecar that `config.json` declares under a subdirectory
/// (`optiq/optiq_vision.safetensors`), which the VLM loader merges (#2451).
///
/// The plain-filename check alone would call the sidecar unsafe; the shared
/// declaration rule has already confined it to the model directory, and
/// whether it is present is left to the missing-shard check. Any other
/// multi-component or traversal entry stays unsafe. Returns the sidecar when
/// the index names it.
fn declared_sidecar_shard(
    model_path: &Path,
    map: &WeightMap,
    config: &ConfigFile,
) -> Result<Option<PathBuf>, UnsafeShardPath> {
    let nested: Vec<&Path> = map
        .shards
        .iter()
        .filter(|file| {
            let relative = Path::new(file);
            file.contains("..") || relative.is_absolute() || relative.components().count() != 1
        })
        .map(Path::new)
        .collect();
    if nested.is_empty() {
        return Ok(None);
    }
    match config.declared_sidecar(model_path) {
        Some(sidecar) if nested.iter().all(|file| *file == sidecar) => Ok(Some(sidecar)),
        _ => Err(UnsafeShardPath),
    }
}

pub(super) fn format_for(path: &Path, index: &IndexFile) -> (Option<String>, Option<String>) {
    if index.is_regular() {
        return (Some("safetensors".to_string()), None);
    }
    let entries = match bounded_read_dir_paths(path) {
        Ok(entries) => entries,
        Err(reason) => return (None, Some(reason)),
    };
    (
        entries
            .iter()
            .any(|entry| {
                entry.extension().is_some_and(|ext| ext == "safetensors")
                    && regular_file_exists(entry)
            })
            .then(|| "safetensors".to_string()),
        None,
    )
}

pub(super) fn disk_size(path: &Path) -> (Option<u64>, Option<String>) {
    let mut stack = vec![(path.to_path_buf(), 0usize)];
    let mut total = 0u64;
    let mut visited = 0usize;
    while let Some((current, depth)) = stack.pop() {
        visited += 1;
        if depth > MAX_DISK_DEPTH || visited > MAX_DISK_FILES {
            return (
                None,
                Some("disk size traversal exceeded the catalog bound".to_string()),
            );
        }
        let meta = match fs::symlink_metadata(&current) {
            Ok(meta) => meta,
            Err(err) => {
                return (
                    None,
                    Some(format!("{} is unreadable: {err}", path_label(&current))),
                );
            }
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_file() {
            total = total.saturating_add(meta.len());
        } else if meta.is_dir() {
            let entries = match fs::read_dir(&current) {
                Ok(entries) => entries,
                Err(err) => {
                    return (
                        None,
                        Some(format!("{} is unreadable: {err}", path_label(&current))),
                    );
                }
            };
            for entry in entries.filter_map(Result::ok) {
                if stack.len() + visited >= MAX_DISK_FILES {
                    return (
                        None,
                        Some("disk size traversal exceeded the catalog bound".to_string()),
                    );
                }
                stack.push((entry.path(), depth + 1));
            }
        }
    }
    (Some(total), None)
}

fn regular_file_exists(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_file())
        .unwrap_or(false)
}

fn regular_nonzero_file(path: &Path) -> bool {
    fs::symlink_metadata(path)
        .map(|meta| meta.file_type().is_file() && meta.len() > 0)
        .unwrap_or(false)
}

/// Digest of the metadata files' contents and the shards' file states, or
/// `None` when one of the metadata files could not be read in full.
pub(super) fn content_fingerprint(path: &Path, files: &CatalogFiles) -> Option<String> {
    let mut facts = vec![format!("config:{}", files.config.state.as_ref()?)];
    match &files.index {
        IndexFile::Absent | IndexFile::NotRegular(_) => push_direct_shard_facts(&mut facts, path),
        IndexFile::Unusable { reason, state, .. } => {
            facts.push(format!("index:{}", state.as_ref()?));
            facts.push(format!("index-shards:unreadable:{reason}"));
        }
        IndexFile::Parsed { state, weight_map } => {
            facts.push(format!("index:{state}"));
            match weight_map {
                Some(map) => push_index_shard_facts(&mut facts, path, map, &files.config),
                None => facts.push("index-shards:no-weight-map".to_string()),
            }
        }
    }
    let digest = Sha256::digest(facts.join("\n").as_bytes());
    Some(format!("sha256:{}", hex_digest(&digest)))
}

fn push_direct_shard_facts(facts: &mut Vec<String>, path: &Path) {
    let entries = match bounded_read_dir_paths(path) {
        Ok(entries) => entries,
        Err(reason) => {
            facts.push(format!("direct:bounded:{reason}"));
            return;
        }
    };
    let mut shards: Vec<PathBuf> = entries
        .into_iter()
        .filter(|entry| {
            entry.extension().is_some_and(|ext| ext == "safetensors") && regular_file_exists(entry)
        })
        .collect();
    shards.sort();
    for (idx, shard) in shards.iter().enumerate() {
        push_path_state(facts, &format!("direct:{idx}"), shard);
    }
}

fn push_index_shard_facts(
    facts: &mut Vec<String>,
    model_path: &Path,
    map: &WeightMap,
    config: &ConfigFile,
) {
    if declared_sidecar_shard(model_path, map, config).is_err() {
        facts.push("index-shards:unsafe-path".to_string());
        return;
    }
    if map.shards_overflow {
        facts.push("index-shards:overflow".to_string());
    }
    for (idx, file) in map.shards.iter().enumerate() {
        push_path_state(facts, &format!("indexed:{idx}"), &model_path.join(file));
    }
}

fn push_path_state(facts: &mut Vec<String>, label: &str, path: &Path) {
    let Ok(meta) = fs::symlink_metadata(path) else {
        facts.push(format!("{label}:missing"));
        return;
    };
    let file_type = meta.file_type();
    let kind = if file_type.is_file() {
        "file"
    } else if file_type.is_dir() {
        "dir"
    } else if file_type.is_symlink() {
        "symlink"
    } else {
        "other"
    };
    let mtime = modified_nanos(&meta);
    facts.push(format!("{label}:{kind}:{}:{mtime}", meta.len()));
}

pub(super) fn bounded_read_dir_paths(path: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        fs::read_dir(path).map_err(|err| format!("{} is unreadable: {err}", path_label(path)))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|err| format!("{} is unreadable: {err}", path_label(path)))?;
        if paths.len() >= MAX_DISK_FILES {
            return Err("directory entry count exceeded the catalog bound".to_string());
        }
        paths.push(entry.path());
    }
    Ok(paths)
}

#[cfg(test)]
#[path = "catalog_fs_tests.rs"]
mod tests;
