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

//! The two checkpoint metadata files a catalog projection depends on, each
//! read once, bounded, and reduced to what the projection needs.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::catalog_index::{WeightKeyFacts, WeightMap, parse_index};
use super::catalog_types::{MAX_CONFIG_BYTES, MAX_CONFIG_VALUES, MAX_INDEX_BYTES};

pub(super) const INDEX_FILE: &str = "model.safetensors.index.json";

/// Longest reason the API schema accepts (`maxLength`), in Unicode scalars.
const MAX_REASON_CHARS: usize = 512;

/// Both files of one checkpoint. The bytes of the config are dropped before
/// the index is read, so at most one file is in memory at a time.
pub(super) struct CatalogFiles {
    pub(super) config: ConfigFile,
    pub(super) index: IndexFile,
}

impl CatalogFiles {
    pub(super) fn read(model_path: &Path) -> Self {
        Self {
            config: ConfigFile::read(&model_path.join("config.json")),
            index: IndexFile::read(&model_path.join(INDEX_FILE)),
        }
    }

    /// The message of a file refused for its size, the config's first.
    pub(super) fn too_large_reason(&self) -> Option<&str> {
        match (&self.config, &self.index) {
            (config, _) if config.too_large => config.error.as_deref(),
            (
                _,
                IndexFile::Unusable {
                    reason,
                    too_large: true,
                    ..
                },
            ) => Some(reason),
            _ => None,
        }
    }
}

pub(super) struct ConfigFile {
    pub(super) value: Option<Value>,
    /// Why `value` is `None`.
    pub(super) error: Option<String>,
    /// Refused for its size or its number of values.
    pub(super) too_large: bool,
    pub(super) regular: bool,
    /// Fingerprint fact, present when the file could be read in full.
    pub(super) state: Option<String>,
    /// The OptiQ vision sidecar declared under a subdirectory, the rule of
    /// [`mlxcel_core::weights::declared_optiq_vision_sidecar`].
    pub(super) declared_sidecar: Option<PathBuf>,
}

impl ConfigFile {
    fn read(path: &Path) -> Self {
        const UNKNOWN_MODEL: &str = "so the model was not identified";
        let mut config = Self {
            value: None,
            error: None,
            too_large: false,
            regular: true,
            state: None,
            declared_sidecar: None,
        };
        let error = match read_bounded(path, MAX_CONFIG_BYTES) {
            Ok(file) => {
                config.state = Some(file.state());
                let values = count_json_separators(&file.bytes);
                if values > MAX_CONFIG_VALUES {
                    config.too_large = true;
                    format!(
                        "{} has too many values ({values} separators, above the catalog limit of {MAX_CONFIG_VALUES}), {UNKNOWN_MODEL}",
                        path_label(path)
                    )
                } else {
                    match serde_json::from_slice(&file.bytes) {
                        Ok(value) => {
                            config.declared_sidecar = nested_sidecar(&value);
                            config.value = Some(value);
                            return config;
                        }
                        Err(err) => {
                            config.declared_sidecar = python_json_sidecar(&file.bytes);
                            format!("{} is malformed JSON: {err}", path_label(path))
                        }
                    }
                }
            }
            Err(ReadError::TooLarge(reason)) => {
                config.too_large = true;
                format!("{reason}, {UNKNOWN_MODEL}")
            }
            Err(ReadError::NotRegular(reason)) => {
                config.regular = false;
                reason
            }
            Err(ReadError::Unreadable(reason)) => reason,
        };
        config.error = Some(truncate_reason(error));
        config
    }
}

fn nested_sidecar(config: &Value) -> Option<PathBuf> {
    mlxcel_core::weights::optiq_vision_sidecar_path(config)
        .ok()
        .flatten()
        .filter(|sidecar| sidecar.components().count() > 1)
}

/// The sidecar of a config with Python's `NaN` / `Infinity`, which the loader
/// accepts. Works on the bytes already read and counted: the mlxcel-core helper
/// would open the file again, and it may have been replaced by then.
fn python_json_sidecar(bytes: &[u8]) -> Option<PathBuf> {
    let text = std::str::from_utf8(bytes).ok()?;
    if !text.contains("NaN") && !text.contains("Infinity") {
        return None;
    }
    let text = text.replace("Infinity", "1e38").replace("NaN", "0.0");
    nested_sidecar(&serde_json::from_str(&text).ok()?)
}

pub(super) enum IndexFile {
    Absent,
    /// A symlink, directory or special file: no evidence for detection, and
    /// the shard checks scan the directory as if there were no index.
    NotRegular(String),
    Unusable {
        reason: String,
        too_large: bool,
        /// Fingerprint fact of a malformed file that could be read in full.
        state: Option<String>,
    },
    Parsed {
        state: String,
        /// `None` when the document has no `weight_map` object.
        weight_map: Option<WeightMap>,
    },
}

impl IndexFile {
    fn read(path: &Path) -> Self {
        // Follows symlinks: a dangling one counts as no index.
        if !path.exists() {
            return Self::Absent;
        }
        let (reason, too_large, state) = match read_bounded(path, MAX_INDEX_BYTES) {
            Ok(file) => match parse_index(&file.bytes) {
                Ok(weight_map) => {
                    return Self::Parsed {
                        state: file.state(),
                        weight_map,
                    };
                }
                Err(err) => (
                    format!("{} is malformed JSON: {err}", path_label(path)),
                    false,
                    Some(file.state()),
                ),
            },
            Err(ReadError::NotRegular(reason)) => {
                return Self::NotRegular(truncate_reason(reason));
            }
            Err(ReadError::TooLarge(reason)) => (
                format!("{reason}, so its shards were not checked"),
                true,
                None,
            ),
            Err(ReadError::Unreadable(reason)) => (reason, false, None),
        };
        Self::Unusable {
            reason: truncate_reason(reason),
            too_large,
            state,
        }
    }

    /// A regular file, whether or not it could be used.
    pub(super) fn is_regular(&self) -> bool {
        matches!(self, Self::Unusable { .. } | Self::Parsed { .. })
    }

    /// What the tensor names say, `None` without an index, or why the index
    /// cannot tell.
    pub(super) fn weight_keys(&self) -> anyhow::Result<Option<&WeightKeyFacts>> {
        match self {
            Self::Absent => Ok(None),
            Self::NotRegular(reason) | Self::Unusable { reason, .. } => {
                Err(anyhow::anyhow!(reason.clone()))
            }
            Self::Parsed { weight_map, .. } => weight_map
                .as_ref()
                .map(|map| Some(&map.keys))
                .ok_or_else(|| anyhow::anyhow!("safetensors index has no weight_map")),
        }
    }
}

/// Number of `{`, `[` and `,` bytes. Every JSON value but the outermost
/// scalar follows one of them, so this is an upper bound on the values that
/// parsing would allocate; those inside strings only raise it.
fn count_json_separators(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .filter(|byte| matches!(byte, b'{' | b'[' | b','))
        .count()
}

pub(super) struct BoundedFile {
    pub(super) bytes: Vec<u8>,
    len: u64,
    modified_nanos: u128,
}

impl BoundedFile {
    fn state(&self) -> String {
        format!(
            "file:{}:{}:sha256:{}",
            self.len,
            self.modified_nanos,
            hex_digest(&Sha256::digest(&self.bytes))
        )
    }
}

pub(super) enum ReadError {
    NotRegular(String),
    /// The message names the file, its size and the limit.
    TooLarge(String),
    Unreadable(String),
}

impl ReadError {
    pub(super) fn into_reason(self) -> String {
        match self {
            Self::NotRegular(reason) | Self::TooLarge(reason) | Self::Unreadable(reason) => reason,
        }
    }
}

/// Reads a regular file of at most `max_bytes`. A larger one is refused from
/// its metadata, without opening it.
pub(super) fn read_bounded(path: &Path, max_bytes: u64) -> Result<BoundedFile, ReadError> {
    let label = path_label(path);
    let check = |meta: &fs::Metadata| {
        let len = meta.len();
        if !meta.file_type().is_file() {
            Err(ReadError::NotRegular(format!(
                "{label} is not a regular file"
            )))
        } else if len > max_bytes {
            Err(ReadError::TooLarge(format!(
                "{label} is {len} bytes, above the catalog limit of {max_bytes} bytes"
            )))
        } else {
            Ok(len)
        }
    };
    let meta = fs::symlink_metadata(path)
        .map_err(|err| ReadError::NotRegular(format!("{label} is unreadable: {err}")))?;
    check(&meta)?;
    #[cfg(test)]
    OPENED.with_borrow_mut(|opened| opened.push(label.clone()));
    let unreadable = |err| ReadError::Unreadable(format!("{label} is unreadable: {err}"));
    let file = open_without_following(path).map_err(unreadable)?;
    // The path may name another file by now, so ask the open one again.
    let meta = file.metadata().map_err(unreadable)?;
    let len = check(&meta)?;
    let bytes = read_at_most(file, len, max_bytes)
        .map_err(|err| ReadError::Unreadable(format!("{label} could not be read: {err}")))?
        .ok_or_else(|| {
            ReadError::TooLarge(format!(
                "{label} grew above the catalog limit of {max_bytes} bytes while it was read"
            ))
        })?;
    Ok(BoundedFile {
        bytes,
        len,
        modified_nanos: modified_nanos(&meta),
    })
}

/// Opens `path` so that a symlink put there after the metadata check fails, and
/// a FIFO does not block. A projection that never returns would stall every
/// later one.
fn open_without_following(path: &Path) -> io::Result<File> {
    let mut options = File::options();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    options.open(path)
}

/// The whole of `reader`, or `None` when it holds more than `max_bytes`.
fn read_at_most(
    reader: impl Read,
    expected_len: u64,
    max_bytes: u64,
) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::with_capacity(usize::try_from(expected_len).unwrap_or(0));
    reader.take(max_bytes + 1).read_to_end(&mut bytes)?;
    Ok((bytes.len() as u64 <= max_bytes).then_some(bytes))
}

pub(super) fn modified_nanos(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_nanos())
}

pub(super) fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

pub(super) fn path_label(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("catalog metadata file")
        .to_string()
}

/// Shortens a reason that may quote file content to the schema's limit. JSON
/// Schema `maxLength` counts Unicode scalar values, not UTF-8 bytes.
pub(super) fn truncate_reason(reason: String) -> String {
    if reason.chars().count() > MAX_REASON_CHARS {
        reason
            .chars()
            .take(MAX_REASON_CHARS - 1)
            .chain(std::iter::once('…'))
            .collect()
    } else {
        reason
    }
}

#[cfg(test)]
thread_local! {
    static OPENED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Names of the files [`read_bounded`] opened on this thread since the last
/// call.
#[cfg(test)]
pub(super) fn take_opened_files() -> Vec<String> {
    OPENED.take()
}

#[cfg(test)]
#[path = "catalog_files_tests.rs"]
mod tests;
