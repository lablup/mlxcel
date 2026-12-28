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

//! Weight loading utilities for mlx-cxx
//!
//! This module provides functions to load model weights from safetensors files
//! using MLX's native C++ `load_safetensors()`. Arrays are lazy and MLX manages
//! the file mmap internally, eliminating the need for eager materialization and
//! Rust-side mmap lifetime management.

use crate::dtype;
use crate::ffi;
use crate::ffi::MlxArray;
use cxx::UniquePtr;
use std::collections::HashMap;
use std::path::Path;

/// Loaded model weights as a map of tensor names to mlx-cxx arrays
pub type WeightMap = HashMap<String, UniquePtr<MlxArray>>;

/// Return type for [`parse_shard_index_with_total_size`]:
/// `(shard_filenames, metadata_total_size)`.
///
/// `metadata_total_size` is `None` when the `metadata.total_size` field is
/// absent from the index JSON; `shard_filenames` is always non-empty on the
/// `Some` branch.
pub type ShardIndexResult = Result<Option<(Vec<String>, Option<u64>)>, String>;

/// Hook for mutating an in-memory [`WeightMap`] after load and basic
/// sanitization, before the model graph consumes it.
///
/// This trait is the single insertion point for Axis A "weight-load
/// surgery". The consolidated text and VLM
/// weight loaders accept an `Option<&dyn WeightTransform>`; when `None`,
/// the load path is bit-exact identical to the pre-refactor behavior.
///
/// Implementations must:
/// - be a no-op when there is nothing to apply (e.g. an empty pipeline),
/// - not retain references into `weights` after `apply` returns, and
/// - leave `weights` in a consistent state on success.
///
/// `cfg` carries the model `config.json` parsed as a free-form
/// [`serde_json::Value`] so transforms can inspect quantization flags,
/// layer counts, etc. without depending on every model-specific
/// `ModelArgs` struct.
///
/// Used by: load_text_weights (mlxcel::models::sanitize), load_vlm_weights_common (mlxcel::loading::vlm)
pub trait WeightTransform {
    /// Apply the transform to `weights`. Returns `Ok(())` on success or
    /// an error string describing why the transform could not be applied.
    fn apply(&self, weights: &mut WeightMap, cfg: &serde_json::Value) -> Result<(), String>;
}

/// Parse a `model.safetensors.index.json` file and return the set of unique shard filenames.
///
/// The index JSON format is:
/// ```json
/// {
///   "metadata": {"total_size": 123456},
///   "weight_map": {
///     "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
///     ...
///   }
/// }
/// ```
///
/// Returns `Ok(Some(shards))` if the file exists and is valid, `Ok(None)` if the file
/// does not exist, or `Err(...)` if the file exists but cannot be parsed.
pub fn parse_shard_index<P: AsRef<Path>>(dir: P) -> Result<Option<Vec<String>>, String> {
    parse_shard_index_inner(dir).map(|opt| opt.map(|(shards, _)| shards))
}

/// Parse a `model.safetensors.index.json` file and return shard filenames plus
/// the optional `metadata.total_size` field (exact total weight bytes when present).
///
/// Returns `Ok(Some((shards, total_size)))` on success, `Ok(None)` when the file
/// does not exist, or `Err(...)` when the file exists but cannot be parsed.
/// `total_size` is `None` when the `metadata` block or its `total_size` field is absent.
pub fn parse_shard_index_with_total_size<P: AsRef<Path>>(dir: P) -> ShardIndexResult {
    parse_shard_index_inner(dir)
}

/// Largest `model.safetensors.index.json` mlxcel will read. The GLM-5.3-Flash
/// index is 11.5 MB with 113,446 entries (#3954).
pub const MAX_SHARD_INDEX_BYTES: u64 = 100_000_000;

/// Largest `config.json` mlxcel will read on the pre-load inspection paths.
pub const MAX_CONFIG_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Read a whole regular file with a hard byte limit (#3954).
///
/// Requires a regular file, following symlinks the Hugging Face cache needs;
/// a FIFO or a directory is refused before it can block. A file whose size is
/// over `limit` is refused unread; one that grows meanwhile is cut off after
/// `limit + 1` bytes. The error names the file and the limit.
pub fn read_regular_file_bounded(path: &Path, limit: u64) -> Result<String, String> {
    use std::io::Read;

    let metadata =
        std::fs::metadata(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "Failed to read {}: not a regular file",
            path.display()
        ));
    }
    let too_large = || format!("{} exceeds the {} byte limit", path.display(), limit);
    if metadata.len() > limit {
        return Err(too_large());
    }
    let file =
        std::fs::File::open(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    if bytes.len() as u64 > limit {
        return Err(too_large());
    }
    String::from_utf8(bytes).map_err(|e| format!("{} is not UTF-8: {e}", path.display()))
}

/// Internal implementation shared by [`parse_shard_index`] and
/// [`parse_shard_index_with_total_size`].
fn parse_shard_index_inner<P: AsRef<Path>>(dir: P) -> ShardIndexResult {
    let index_path = dir.as_ref().join("model.safetensors.index.json");
    if !index_path.exists() {
        return Ok(None);
    }

    // The helper's error already names the file and the limit.
    let content = read_regular_file_bounded(&index_path, MAX_SHARD_INDEX_BYTES)?;

    let (shards, total_size) = extract_shards_and_total_size(&content)
        .map_err(|e| format!("Failed to parse {}: {e}", index_path.display()))?;

    Ok(Some((shards, total_size)))
}

/// The typed form of a Hugging Face index: only the two fields mlxcel reads.
/// A `total_size` that is missing or not a `u64` stays `None` (#3954).
#[derive(Debug, Default, serde::Deserialize)]
struct ShardIndexFile {
    #[serde(default)]
    metadata: ShardIndexMetadata,
    #[serde(default)]
    weight_map: Option<std::collections::HashMap<String, String>>,
}

/// `metadata.total_size` when it is a `u64`, else `None`, as the
/// `serde_json::Value` reader returned. Any other `metadata` value (a string,
/// an array, `null`) is skipped with [`serde::de::IgnoredAny`] rather than
/// built as a JSON tree, so a hostile value cannot amplify memory (#3954).
#[derive(Debug, Default)]
struct ShardIndexMetadata {
    total_size: Option<u64>,
}

impl<'de> serde::Deserialize<'de> for ShardIndexMetadata {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MetadataVisitor;

        impl<'de> serde::de::Visitor<'de> for MetadataVisitor {
            type Value = ShardIndexMetadata;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut total_size = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "total_size" {
                        total_size = map.next_value::<LenientU64>()?.0;
                    } else {
                        map.next_value::<serde::de::IgnoredAny>()?;
                    }
                }
                Ok(ShardIndexMetadata { total_size })
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::IgnoredAny.visit_seq(seq)?;
                Ok(ShardIndexMetadata::default())
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ShardIndexMetadata::default())
            }
        }

        deserializer.deserialize_any(MetadataVisitor)
    }
}

/// Any JSON value: only a `u64` becomes `Some`. Arrays and objects are
/// skipped with [`serde::de::IgnoredAny`], never materialized (#3954).
struct LenientU64(Option<u64>);

impl<'de> serde::Deserialize<'de> for LenientU64 {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct U64Visitor;

        impl<'de> serde::de::Visitor<'de> for U64Visitor {
            type Value = LenientU64;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(LenientU64(Some(v)))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(LenientU64(u64::try_from(v).ok()))
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(LenientU64(None))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(LenientU64(None))
            }

            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(LenientU64(None))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(LenientU64(None))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::IgnoredAny.visit_seq(seq)?;
                Ok(LenientU64(None))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::IgnoredAny.visit_map(map)?;
                Ok(LenientU64(None))
            }
        }

        deserializer.deserialize_any(U64Visitor)
    }
}

/// Read `model.safetensors.index.json` with the bounded helper and return its
/// typed `weight_map` (#3954).
///
/// Parses straight into tensor name to shard file name, so a wrong-shaped
/// value fails without being built as a JSON tree. Used by the loaders here
/// and by model detection's index probes.
pub fn read_index_weight_map(
    index_path: &Path,
) -> Result<std::collections::HashMap<String, String>, String> {
    let raw = read_regular_file_bounded(index_path, MAX_SHARD_INDEX_BYTES)?;
    let parsed: ShardIndexFile = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse {}: {e}", index_path.display()))?;
    parsed
        .weight_map
        .ok_or_else(|| format!("{}: missing weight_map object", index_path.display()))
}

/// Extract unique shard filenames and the optional `metadata.total_size` from
/// a HuggingFace safetensors index JSON string.
pub(crate) fn extract_shards_and_total_size(
    json: &str,
) -> Result<(Vec<String>, Option<u64>), String> {
    let parsed: ShardIndexFile =
        serde_json::from_str(json).map_err(|e| format!("Invalid JSON: {e}"))?;

    let total_size = parsed.metadata.total_size;
    let weight_map = parsed
        .weight_map
        .ok_or_else(|| "Missing \"weight_map\" key or not an object".to_string())?;

    let mut seen = std::collections::HashSet::new();
    let mut shards = Vec::new();
    for value in weight_map.values() {
        if seen.insert(value.clone()) {
            shards.push(value.clone());
        }
    }

    if shards.is_empty() {
        return Err("No shard filenames found in weight_map".to_string());
    }

    shards.sort();
    Ok((shards, total_size))
}

/// Delegates to [`extract_shards_and_total_size`], discarding the total_size.
/// Used by unit tests that were written against the original single-return-value API.
#[cfg(test)]
fn extract_shards_from_index_json(json: &str) -> Result<Vec<String>, String> {
    extract_shards_and_total_size(json).map(|(shards, _)| shards)
}

// ── Safetensors header reader ─────────────────────────────────────────────────

/// Itemsize in bytes for each safetensors dtype tag.
///
/// Source: <https://github.com/huggingface/safetensors/blob/main/safetensors/src/tensor.rs>
fn safetensors_dtype_itemsize(dtype: &str) -> Option<u64> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "BF16" | "F16" | "I16" | "U16" => Some(2),
        "F8_E5M2" | "F8_E4M3" | "I8" | "U8" | "BOOL" => Some(1),
        _ => None,
    }
}

/// Largest safetensors header mlxcel will read, from the 8-byte length prefix.
///
/// MLX's loader refuses the same lengths, so no loadable checkpoint is lost:
/// the largest header in GLM-5.3-Flash-4bit is 265,104 bytes (#3954).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

/// One tensor entry of a safetensors header. Only the two fields mlxcel reads
/// are kept; `data_offsets` and unknown entries are skipped while parsing, so
/// a hostile header cannot be materialized as a JSON tree.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct SafetensorsTensorMeta {
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub shape: Option<Vec<u64>>,
}

/// The safetensors header as tensor name → [`SafetensorsTensorMeta`].
#[derive(Debug, Clone, Default)]
pub struct SafetensorsHeader {
    tensors: std::collections::HashMap<String, SafetensorsTensorMeta>,
}

impl SafetensorsHeader {
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&SafetensorsTensorMeta> {
        self.tensors.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &SafetensorsTensorMeta)> {
        self.tensors.iter()
    }

    pub fn contains_prefix(&self, prefixes: &[&str]) -> bool {
        self.tensors
            .keys()
            .any(|name| prefixes.iter().any(|p| name.starts_with(p)))
    }
}

impl<'de> serde::Deserialize<'de> for SafetensorsHeader {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;

        impl<'de> serde::de::Visitor<'de> for HeaderVisitor {
            type Value = SafetensorsHeader;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a safetensors header object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut tensors = std::collections::HashMap::new();
                while let Some(key) = map.next_key::<String>()? {
                    // `__metadata__` holds free-form strings, not a tensor.
                    if key == "__metadata__" {
                        map.next_value::<serde::de::IgnoredAny>()?;
                        continue;
                    }
                    let meta = map.next_value::<SafetensorsTensorMeta>()?;
                    tensors.insert(key, meta);
                }
                Ok(SafetensorsHeader { tensors })
            }
        }

        deserializer.deserialize_map(HeaderVisitor)
    }
}

/// Read the safetensors binary header from a single `model.safetensors` file
/// and return the exact total weight-byte count by summing dtype × shape-product
/// for every tensor entry.
///
/// The safetensors binary format begins with:
/// - 8 bytes: little-endian `u64` header length `n`
/// - `n` bytes: UTF-8 JSON object mapping tensor name → metadata
///
/// Tensor metadata entries have the shape:
/// ```json
/// { "dtype": "F32", "shape": [1024, 1024], "data_offsets": [0, 4194304] }
/// ```
///
/// This function computes byte sizes from `dtype` and `shape` rather than
/// `data_offsets` so it works on stub/fixture files used in unit tests too.
///
/// Returns `None` when the file does not exist or cannot be parsed; callers
/// should fall back to the analytical estimate in that case.
fn read_safetensors_header(path: &Path) -> Option<SafetensorsHeader> {
    use std::io::Read;

    // Opening a FIFO would block until something writes to it.
    let metadata = std::fs::metadata(path).ok()?;
    if !metadata.is_file() {
        return None;
    }
    let mut f = std::fs::File::open(path).ok()?;

    // Read the 8-byte header-length prefix.
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let header_len = u64::from_le_bytes(len_buf);

    // Refuse absurd lengths and lengths the file cannot back, before
    // allocating the buffer (#3954).
    if header_len == 0 || header_len >= MAX_SAFETENSORS_HEADER_BYTES {
        return None;
    }
    let remaining = metadata.len().saturating_sub(8);
    if header_len > remaining {
        return None;
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    f.read_exact(&mut header_bytes).ok()?;
    serde_json::from_slice(&header_bytes).ok()
}

/// Whether one safetensors file's header names any tensor under `prefixes`.
///
/// A FIFO or an unreadable header is `false` (#3954).
pub fn safetensors_header_has_any_key_prefix(path: &Path, prefixes: &[&str]) -> bool {
    read_safetensors_header(path).is_some_and(|header| header.contains_prefix(prefixes))
}

/// Name, dtype and shape of every tensor the loader would read from `dir`
/// whose name `keep` accepts, from the shard headers alone. Sorted by name.
///
/// An unreadable header is an error rather than a missing tensor.
///
/// Used by: the FP4 inventory (`mlxcel::models::fp4_inventory`).
pub fn safetensors_metas_from_dir(
    dir: &Path,
    mut keep: impl FnMut(&str) -> bool,
) -> Result<Vec<(String, SafetensorsTensorMeta)>, String> {
    let paths = collect_shard_paths(dir)?;
    if paths.is_empty() {
        return Err(format!(
            "No safetensors files found in directory: {}",
            dir.display()
        ));
    }
    let mut metas = Vec::new();
    for path in paths {
        let header = read_safetensors_header(&path)
            .ok_or_else(|| format!("Failed to read the header of {}", path.display()))?;
        metas.extend(header.tensors.into_iter().filter(|(name, _)| keep(name)));
    }
    metas.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(metas)
}

fn read_safetensors_header_bytes(path: &Path) -> Option<u64> {
    safetensors_bytes_where(path, |_| true)
}

/// Bytes of the tensors of one safetensors file whose name `keep` accepts,
/// from the header alone. `None` when the header cannot be read.
///
/// Used by: the footprint functions here and the ACE-Music memory estimate,
/// whose parts are held at different precisions.
pub fn safetensors_bytes_where(path: &Path, mut keep: impl FnMut(&str) -> bool) -> Option<u64> {
    let header = read_safetensors_header(path)?;
    let mut total: u64 = 0;
    for (key, meta) in header.iter() {
        if !keep(key) {
            continue;
        }
        let dtype = meta.dtype.as_deref()?;
        let shape = meta.shape.as_ref()?;
        let itemsize = safetensors_dtype_itemsize(dtype)?;
        let mut numel: u64 = 1;
        for dim in shape {
            numel = numel.saturating_mul(*dim);
        }
        total = total.saturating_add(numel.saturating_mul(itemsize));
    }
    Some(total)
}

// ── Public footprint accessor ─────────────────────────────────────────────────

/// Compute the byte-accurate weight footprint for a model directory **before**
/// loading any tensors into memory.
///
/// Resolution order:
/// 1. `metadata.total_size` from a valid `model.safetensors.index.json`
///    whose referenced shards exist (sharded models).
/// 2. Sum of safetensors binary headers for valid index shards when the index
///    lacks `metadata.total_size`.
/// 3. Safetensors binary header of a single `model.safetensors` file (sum of
///    dtype × shape-product for every tensor entry — no tensor data is read).
/// 4. Sum of all local `*.safetensors` headers when the index is stale but the
///    directory contains loadable safetensors files.
/// 5. Returns `None` when no source is available; callers should fall back
///    to an analytical estimate (e.g. `ModelProfile::total_param_bytes`).
///
/// An OptiQ conversion's declared vision sidecar
/// ([`declared_optiq_vision_sidecar`]) is merged by the VLM loader on top of
/// whichever shard set above loads, so its header bytes are added to the
/// result when the file exists. Its index entry is dropped before the index is
/// validated, and the main shards are then summed from their headers instead
/// of trusting `metadata.total_size`: OptiQ conversions write it without the
/// sidecar, and a converter that counted it would be double-counted (#2451).
///
/// The returned value is the exact number of weight-parameter bytes on disk.
/// It does **not** include activation memory, KV-cache, or framework overhead.
pub fn weight_footprint_bytes<P: AsRef<Path>>(model_dir: P) -> Option<u64> {
    let dir = model_dir.as_ref();
    let sidecar = declared_optiq_vision_sidecar(dir);
    let main = main_weight_footprint_bytes(dir, sidecar.as_deref())?;
    let sidecar_bytes = sidecar
        .map(|rel| dir.join(rel))
        .filter(|path| path.is_file())
        .and_then(|path| read_safetensors_header_bytes(&path))
        .unwrap_or(0);
    Some(main.saturating_add(sidecar_bytes))
}

/// [`weight_footprint_bytes`] for the shard set [`collect_shard_paths`] loads,
/// without the OptiQ vision sidecar.
fn main_weight_footprint_bytes(dir: &Path, sidecar: Option<&Path>) -> Option<u64> {
    // 1. Try sharded index first, but only trust it if the loader would use the
    // same shard list. Repackaged mlx-community quants can ship stale upstream
    // indexes; using their metadata.total_size would over-reject preflight.
    if let Ok(Some((shards, total_size))) = parse_shard_index_with_total_size(dir)
        && let shards = without_optiq_sidecar(shards, sidecar)
        && let Ok(paths) = validate_index_shards(dir, &shards)
    {
        if let Some(total_size) = total_size
            && sidecar.is_none()
        {
            return Some(total_size);
        }
        if let Some(total) = sum_safetensors_header_bytes(&paths) {
            return Some(total);
        }
    }

    // 2. Try single-file safetensors header.
    let single_file = dir.join("model.safetensors");
    if single_file.exists() {
        return read_safetensors_header_bytes(&single_file);
    }

    // 3. Mirror the loader's stale-index fallback: all local *.safetensors
    // files in deterministic order.
    let paths = glob_safetensors(dir).ok()?;
    sum_safetensors_header_bytes(&paths)
}

fn sum_safetensors_header_bytes(paths: &[std::path::PathBuf]) -> Option<u64> {
    if paths.is_empty() {
        return None;
    }
    let mut total: u64 = 0;
    for path in paths {
        total = total.saturating_add(read_safetensors_header_bytes(path)?);
    }
    Some(total)
}

/// Check if a path is a broken symlink (exists as a symlink but target is missing).
///
/// Returns `(is_symlink, target_exists)`.
fn check_symlink(path: &Path) -> (bool, bool) {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            // It is a symlink — check if the target resolves
            let target_exists = path.exists(); // follows symlink
            (true, target_exists)
        }
        _ => (false, true), // not a symlink, or metadata error → treat as not symlink
    }
}

/// Load all weights from a directory containing safetensors files.
///
/// Uses MLX's native `load_safetensors()` which returns lazy arrays with
/// MLX-managed mmap. No `synchronize_default()` barrier is needed because
/// MLX owns the file mappings and materializes tensors on demand. Inside a
/// model load, every returned tensor is registered with the open
/// [`crate::weight_materialize::MaterializationScope`], which decides whether
/// it is materialized at the end of the load or at first use (#1564).
///
/// If `model.safetensors.index.json` is present, it is parsed to obtain the
/// exact set of shard filenames. Otherwise all `*.safetensors` files in the
/// directory are loaded. Broken symlinks are detected and skipped with a
/// warning; if every candidate file is a broken symlink an error is returned.
pub fn load_weights_from_dir<P: AsRef<Path>>(dir: P) -> Result<WeightMap, String> {
    let dir = dir.as_ref();
    let mut weights = HashMap::new();

    // Determine which shard files to load
    let shard_paths = collect_shard_paths(dir)?;

    if shard_paths.is_empty() {
        return Err(format!(
            "No safetensors files found in directory: {}",
            dir.display()
        ));
    }

    for path in &shard_paths {
        let path_str = path
            .to_str()
            .ok_or_else(|| format!("Non-UTF8 path: {}", path.display()))?;
        let mut loaded = ffi::mlx_load_safetensors(path_str)
            .map_err(|e| format!("Failed to load {}: {e}", path.display()))?;
        let len = ffi::loaded_weights_len(&loaded);
        for i in 0..len {
            let name = ffi::loaded_weights_name(&loaded, i);
            let array = ffi::loaded_weights_take(loaded.pin_mut(), i);
            crate::weight_materialize::register(&name, &array);
            weights.insert(name, array);
        }
    }

    Ok(weights)
}

/// Load a filtered subset of weights from a directory containing safetensors
/// files.
///
/// This mirrors [`load_weights_from_dir`] shard discovery (including stale-index
/// fallback and broken-symlink handling) but only retains tensors whose name
/// satisfies `keep`. Unneeded tensors are not inserted into the returned
/// [`WeightMap`], avoiding the peak memory cost of loading a full checkpoint and
/// filtering it afterwards.
///
/// Used by: Qwen3-Omni speech sub-stack loader via `load_vlm_weights_common_filtered`,
/// Florence-2 text-core loader (`Florence2TextModel::load`).
pub fn load_weights_from_dir_filtered<P, F>(dir: P, mut keep: F) -> Result<WeightMap, String>
where
    P: AsRef<Path>,
    F: FnMut(&str) -> bool,
{
    let dir = dir.as_ref();
    let mut weights = HashMap::new();
    let shard_paths = collect_shard_paths(dir)?;

    if shard_paths.is_empty() {
        return Err(format!(
            "No safetensors files found in directory: {}",
            dir.display()
        ));
    }

    for path in &shard_paths {
        let loaded = load_safetensors_filtered(path, |name| keep(name))?;
        weights.extend(loaded);
    }

    Ok(weights)
}

/// Load a filtered subset while using the safetensors index to skip shards
/// that cannot contain a retained tensor.
///
/// Unlike [`load_weights_from_dir_filtered`], this reads the index's
/// `weight_map` before opening a shard. An original checkpoint can therefore
/// expose a small auxiliary head (for example Inkling's `mtp.safetensors`)
/// without mmap-opening every target-model shard. Directories without an
/// index retain the ordinary filtered-loader behavior.
pub fn load_weights_from_dir_index_filtered<P, F>(dir: P, mut keep: F) -> Result<WeightMap, String>
where
    P: AsRef<Path>,
    F: FnMut(&str) -> bool,
{
    let dir = dir.as_ref();
    let index_path = dir.join("model.safetensors.index.json");
    if !index_path.exists() {
        return load_weights_from_dir_filtered(dir, keep);
    }

    let map = read_index_weight_map(&index_path)?;

    let mut indexed = std::collections::BTreeSet::new();
    let mut selected = std::collections::BTreeSet::new();
    for (name, shard) in &map {
        indexed.insert(shard.clone());
        if keep(name) {
            selected.insert(shard.clone());
        }
    }

    let shard_names: Vec<String> = selected.into_iter().collect();
    let mut shard_paths = validate_index_shards(dir, &shard_names)?;
    shard_paths.extend(unindexed_safetensors(dir, &indexed)?);
    shard_paths.sort();
    shard_paths.dedup();
    let mut weights = WeightMap::new();
    for path in shard_paths {
        weights.extend(load_safetensors_filtered(path, |name| keep(name))?);
    }
    Ok(weights)
}

/// Shards whose header may name a tensor `matches` accepts: with an index,
/// the shards it maps such a tensor to plus any unindexed file, else every
/// shard the loader would read.
fn candidate_header_shards(
    dir: &Path,
    matches: &mut impl FnMut(&str) -> bool,
) -> Result<Vec<std::path::PathBuf>, String> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let map = read_index_weight_map(&index_path)?;
        let mut indexed = std::collections::BTreeSet::new();
        let mut selected = std::collections::BTreeSet::new();
        for (name, shard) in &map {
            indexed.insert(shard.clone());
            if matches(name) {
                selected.insert(shard.clone());
            }
        }
        let mut paths = validate_index_shards(dir, &selected.into_iter().collect::<Vec<_>>())?;
        paths.extend(unindexed_safetensors(dir, &indexed)?);
        paths.sort();
        paths.dedup();
        Ok(paths)
    } else {
        collect_shard_paths(dir)
    }
}

/// Whether an index shard entry names a plain file directly under `dir`.
///
/// Entries with a path separator, a parent component, an absolute path or a
/// NUL are never joined to the model directory, so a malicious index cannot
/// make a header lookup open a file outside it.
fn plain_shard_name(name: &str) -> bool {
    let path = Path::new(name);
    !name.is_empty()
        && !name.contains('\0')
        && !path.is_absolute()
        && path.components().count() == 1
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// The safetensors dtype tag (`F32`, `BF16`, ...) of the first tensor accepted
/// by each predicate, read from the shard headers without materializing tensor
/// data. A predicate no tensor answers gets `None`.
///
/// The index is parsed once and every returned tag comes from one pass over the
/// shard headers. Unlike [`dir_has_tensor_name`], the lookup tolerates what the
/// loader tolerates (issue #3953): the indexed shards mapping a matching tensor
/// are searched first, then the remaining top-level `*.safetensors`. A stale
/// index (an invalid or missing indexed shard) falls back to every top-level
/// `*.safetensors`, and an unreadable header is skipped. It errors only when no
/// predicate was answered and some candidate header was unreadable; a predicate
/// that stays unanswered beside an answered one gets `None`. An index entry that
/// does not name a plain file in `dir` is never opened.
///
/// Used by: GLM-5 Next activation dtype sizing (`execution::kv_arch`).
pub fn dir_tensor_dtype<P>(
    dir: P,
    predicates: &mut [&mut dyn FnMut(&str) -> bool],
) -> Result<Vec<Option<String>>, String>
where
    P: AsRef<Path>,
{
    let dir = dir.as_ref();
    let mut indexed_names = std::collections::BTreeSet::new();
    let mut selected = std::collections::BTreeSet::new();
    let index_path = dir.join("model.safetensors.index.json");
    let has_index = index_path.is_file();
    let mut index_usable = false;
    // The bounded, typed reader (#3954); an unreadable or malformed index is
    // treated like a stale one.
    if has_index && let Ok(map) = read_index_weight_map(&index_path) {
        let mut valid = true;
        for (name, shard) in &map {
            let shard = shard.as_str();
            if !plain_shard_name(shard) {
                valid = false;
                break;
            }
            indexed_names.insert(shard.to_string());
            if predicates.iter_mut().any(|p| p(name)) {
                selected.insert(shard.to_string());
            }
        }
        index_usable = valid
            && indexed_names
                .iter()
                .all(|name| std::fs::symlink_metadata(dir.join(name)).is_ok());
    }

    let mut paths: Vec<std::path::PathBuf> = Vec::new();
    let mut rest: Vec<std::path::PathBuf> = Vec::new();
    if index_usable {
        paths.extend(selected.iter().map(|name| dir.join(name)));
        paths.sort();
        paths.dedup();
        for path in glob_safetensors(dir)? {
            let indexed = path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| indexed_names.contains(name));
            if !indexed {
                rest.push(path);
            }
        }
        rest.sort();
    } else {
        // No index, or one the loader would treat as stale: search every
        // top-level shard it can see.
        paths = glob_safetensors(dir)?;
    }

    let mut answers: Vec<Option<String>> = vec![None; predicates.len()];
    let mut unreadable: Option<String> = None;
    for path in paths.into_iter().chain(rest) {
        let Some(header) = read_safetensors_header(&path) else {
            unreadable.get_or_insert_with(|| {
                format!("Failed to read safetensors header from {}", path.display())
            });
            continue;
        };
        // The typed header is a hash map: visit names in order so the tag a
        // predicate gets does not depend on hash order.
        let mut entries: Vec<_> = header.iter().collect();
        entries.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, meta) in entries {
            for (slot, predicate) in predicates.iter_mut().enumerate() {
                if answers[slot].is_some() || !predicate(name) {
                    continue;
                }
                let Some(dtype) = meta.dtype.as_deref() else {
                    return Err(format!("{}: {name} has no dtype", path.display()));
                };
                answers[slot] = Some(dtype.to_string());
            }
        }
        if answers.iter().all(Option::is_some) {
            return Ok(answers);
        }
    }
    if let Some(err) = unreadable
        && !answers.iter().any(Option::is_some)
    {
        return Err(err);
    }
    Ok(answers)
}

/// Inspect safetensors headers for a tensor name without materializing tensor
/// data. An index narrows the probe to referenced shards first.
pub fn dir_has_tensor_name<P, F>(dir: P, mut matches: F) -> Result<bool, String>
where
    P: AsRef<Path>,
    F: FnMut(&str) -> bool,
{
    for path in candidate_header_shards(dir.as_ref(), &mut matches)? {
        let header = read_safetensors_header(&path)
            .ok_or_else(|| format!("Failed to read safetensors header from {}", path.display()))?;
        if header.iter().any(|(name, _)| matches(name)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Safetensors file names that are never part of a served checkpoint even
/// when they sit next to real shards: a raw consolidated export kept beside
/// its sharded twin, and a LoRA adapter delta.
const SUBFOLDER_SKIPPED_FILES: &[&str] = &["consolidated.safetensors", "adapter_model.safetensors"];

/// Load a checkpoint that may spread its tensors over sentence-transformers
/// style module subfolders (`2_Dense/model.safetensors`, ...).
///
/// The top-level shards load exactly as [`load_weights_from_dir`] loads them
/// (index-driven or globbed), minus `consolidated.safetensors` and
/// `adapter_model.safetensors`. Then every immediate subdirectory is walked
/// in sorted order and each `*.safetensors` inside it is loaded with its
/// tensor names prefixed by `<folder>.`, so `2_Dense/model.safetensors`
/// `linear.weight` becomes `2_Dense.linear.weight`. The same two file names
/// are skipped inside subfolders. Hidden directories and nested levels are
/// not visited; a subfolder without safetensors contributes nothing.
///
/// Used by: `mlxcel::embeddings::load_embedding_model` (every embedding
/// family), so the `2_Dense` projection of a sentence-transformers export is
/// not silently dropped.
pub fn load_weights_from_dir_with_subfolders<P: AsRef<Path>>(dir: P) -> Result<WeightMap, String> {
    let dir = dir.as_ref();
    let mut weights = HashMap::new();

    let skipped = |path: &Path| {
        path.file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| SUBFOLDER_SKIPPED_FILES.contains(&name))
    };

    let shard_paths: Vec<std::path::PathBuf> = collect_shard_paths(dir)?
        .into_iter()
        .filter(|path| !skipped(path))
        .collect();
    if shard_paths.is_empty() {
        return Err(format!(
            "No safetensors files found in directory: {}",
            dir.display()
        ));
    }
    for path in &shard_paths {
        weights.extend(load_safetensors_filtered(path, |_| true)?);
    }

    let mut subdirs: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to read directory {}: {e}", dir.display()))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            let name = path.file_name()?.to_str()?;
            (path.is_dir() && !name.starts_with('.')).then_some(path)
        })
        .collect();
    subdirs.sort();

    for subdir in subdirs {
        let Some(folder) = subdir.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        let mut files = glob_safetensors(&subdir)?;
        files.retain(|path| !skipped(path));
        for path in files {
            let (is_symlink, target_exists) = check_symlink(&path);
            if is_symlink && !target_exists {
                eprintln!(
                    "Warning: skipping broken symlink {} in subfolder {folder}",
                    path.display()
                );
                continue;
            }
            let loaded = load_safetensors_filtered(&path, |_| true)?;
            for (name, array) in loaded {
                weights.insert(format!("{folder}.{name}"), array);
            }
        }
    }

    Ok(weights)
}

/// Collect and validate the list of shard paths to load from a model directory.
///
/// Uses the index JSON when present; otherwise globs all `*.safetensors` files.
/// Broken symlinks are skipped with a warning message. Returns an error if all
/// candidate files are broken symlinks or if the directory has no loadable
/// safetensors files at all.
///
/// Stale-index tolerance: mlx-community frequently ships repackaged quantized
/// variants of upstream models with the original full-precision
/// `model.safetensors.index.json` left untouched, so the index's shard names
/// no longer match the on-disk files. When the index validation fails but the
/// directory still contains usable `*.safetensors` files, fall back to globbing
/// and emit a warning instead of erroring out, preserving the actionable
/// missing-shard error only for genuinely empty directories.
///
/// Do not replace this with a hard failure. The affected repositories name no
/// shard that exists, so a strict loader cannot open them at all, and twelve of
/// them are in the benchmark set (`qwen3-vl-32b-4bit` and `glm-4.5v-4bit` among
/// them). The audit behind that count, the reason a conversion-version
/// allowlist would not work, and the conditions that would reopen the decision
/// are in `docs/adr/0006-safetensors-shard-discovery-globs-past-a-stale-index.md`;
/// re-run it with `scripts/audit_hf_index.py`.
fn collect_shard_paths(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    // Try to parse the index file first. An OptiQ conversion's index also maps
    // its vision tensors to the declared sidecar under a subdirectory, which
    // the VLM loader merges itself; it is not a top-level shard, so drop
    // exactly that entry before validation instead of letting it fail the
    // index and print the stale-index warning (#2445).
    let index_shards = parse_shard_index(dir)?
        .map(|shards| without_optiq_sidecar(shards, declared_optiq_vision_sidecar(dir).as_deref()))
        .filter(|shards| !shards.is_empty());

    let candidates: Vec<std::path::PathBuf> = if let Some(shard_names) = index_shards {
        match validate_index_shards(dir, &shard_names) {
            Ok(paths) => paths,
            Err(index_err) => {
                // Index references files that aren't on disk. Try the glob
                // fallback so repackaged mlx-community models keep working.
                match glob_safetensors(dir) {
                    Ok(globbed) if !globbed.is_empty() => {
                        eprintln!(
                            "Warning: model.safetensors.index.json in {} references \
                             shards that don't match the on-disk files \
                             (likely a repackaged mlx-community quant). \
                             Falling back to all *.safetensors files in the directory.",
                            dir.display()
                        );
                        globbed
                    }
                    // Glob also failed or returned nothing — surface the
                    // original, more actionable, missing-shard error.
                    _ => return Err(index_err),
                }
            }
        }
    } else {
        // No index file at all: glob everything
        glob_safetensors(dir)?
    };

    // Filter out broken symlinks with warnings
    let mut valid_paths = Vec::new();
    let mut broken_count = 0usize;

    for path in candidates {
        let (is_symlink, target_exists) = check_symlink(&path);
        if is_symlink && !target_exists {
            broken_count += 1;
            let target = std::fs::read_link(&path)
                .map(|t| t.display().to_string())
                .unwrap_or_else(|_| "<unknown>".to_string());
            eprintln!(
                "Warning: skipping broken symlink {} -> {}\n  \
                 Hint: re-download with `huggingface-cli download --local-dir` \
                 to get real files instead of cache symlinks.",
                path.display(),
                target
            );
        } else {
            valid_paths.push(path);
        }
    }

    if valid_paths.is_empty() && broken_count > 0 {
        return Err(format!(
            "All {broken_count} safetensors file(s) in {} are broken symlinks.\n\
             Re-download the model with:\n  \
             huggingface-cli download <model-id> --local-dir {}",
            dir.display(),
            dir.display()
        ));
    }

    Ok(valid_paths)
}

/// The relative sidecar path an mlx-community OptiQ conversion declares in
/// `config.json` `optiq_vision.sidecar` (for example
/// `optiq/optiq_vision.safetensors`), or `None` when the checkpoint has none.
///
/// The path must be relative, made only of normal components (no `..`, no
/// root or drive prefix) and end in `.safetensors`; anything else is an
/// error rather than a file outside the model directory.
///
/// Used by: [`declared_optiq_vision_sidecar`] (the shard and footprint checks),
/// the VLM loader's sidecar merge (`loading::vlm`) and the WebUI catalog
/// (`src/server/webui/catalog_files.rs`), which applies it to the config bytes
/// it has already read and bounded.
pub fn optiq_vision_sidecar_path(
    config: &serde_json::Value,
) -> Result<Option<std::path::PathBuf>, String> {
    let Some(rel) = config
        .get("optiq_vision")
        .and_then(|block| block.get("sidecar"))
        .filter(|value| !value.is_null())
    else {
        return Ok(None);
    };
    let rel = rel
        .as_str()
        .ok_or_else(|| "config.json optiq_vision.sidecar must be a string".to_string())?;
    let path = Path::new(rel);
    let plain = !rel.is_empty()
        && !rel.contains('\0')
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        && path.extension().is_some_and(|ext| ext == "safetensors");
    if !plain {
        return Err(format!(
            "config.json optiq_vision.sidecar {rel:?} must be a relative .safetensors path \
             inside the model directory"
        ));
    }
    Ok(Some(path.to_path_buf()))
}

/// The OptiQ vision sidecar that `dir/config.json` declares, as a path relative
/// to `dir`, when it lives under a subdirectory (for example
/// `optiq/optiq_vision.safetensors`).
///
/// `None` when the config is unreadable or over 16 MiB, declares no sidecar, declares a
/// malformed path (see [`optiq_vision_sidecar_path`]), or names a top-level
/// file: a top-level name is an ordinary shard every shard check already
/// accepts. The file itself is not checked; callers decide what an absent
/// sidecar means.
///
/// Used by: `collect_shard_paths` and [`weight_footprint_bytes`] here, the
/// downloader's offline snapshot classification
/// (`src/downloader/completeness.rs`) and the Qwen4 PLE footprint and prepare
/// paths (`src/models/`). The WebUI catalog does not call it: it reads
/// `config.json` once under its own size and value-count limits and applies
/// [`optiq_vision_sidecar_path`] to those bytes (`src/server/webui/catalog_files.rs`),
/// so all of them accept exactly the entry the VLM loader merges (#2445, #2451).
pub fn declared_optiq_vision_sidecar(dir: &Path) -> Option<std::path::PathBuf> {
    // The read is bounded because model directories are not always trusted;
    // real configs are well under 1 MiB, and a FIFO named `config.json` is
    // refused before it can block. Callers that must also bound the number of
    // JSON values (the WebUI catalog) do not call this function.
    let text = read_regular_file_bounded(&dir.join("config.json"), MAX_CONFIG_JSON_BYTES).ok()?;
    // Python's `json` writes `Infinity` / `NaN`, which serde rejects; replace
    // them the way the model loader's `sanitize_config_json` does, so such a
    // config still declares its sidecar here.
    Some(text)
        .map(|text| mlxcel_model_spec::config::sanitize_config_json(&text))
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|config| optiq_vision_sidecar_path(&config).ok().flatten())
        .filter(|sidecar| sidecar.components().count() > 1)
}

/// `shards` without `sidecar` (from [`declared_optiq_vision_sidecar`]).
///
/// Only the declared, well-formed sidecar under a subdirectory is removed. Any
/// other subdirectory entry, and the sidecar itself when the config is
/// unreadable or its path is malformed, stays in the list, so
/// [`validate_index_shards`] still refuses it.
fn without_optiq_sidecar(shards: Vec<String>, sidecar: Option<&Path>) -> Vec<String> {
    match sidecar {
        Some(sidecar) => shards
            .into_iter()
            .filter(|name| Path::new(name) != sidecar)
            .collect(),
        None => shards,
    }
}

/// Validate shard filenames from the index, returning their full paths.
/// Returns an error listing any missing shards.
///
/// Shard filenames are validated to be plain filenames (no path separators or
/// parent-directory components) to prevent path traversal attacks via malicious
/// index JSON files.
fn validate_index_shards(
    dir: &Path,
    shard_names: &[String],
) -> Result<Vec<std::path::PathBuf>, String> {
    let mut missing = Vec::new();
    let mut paths = Vec::new();

    for name in shard_names {
        // Security: reject any shard name that is not a plain filename.
        // This prevents path traversal via entries like "../secret.safetensors"
        // or absolute paths in a malicious index.json from an untrusted model repo.
        // The rule is shared with every other index reader (#4203).
        if !mlxcel_model_spec::shard::is_plain_shard_name(name) {
            return Err(format!(
                "Invalid shard filename in model.safetensors.index.json: \"{}\"\n\
                 Shard names must be plain filenames without path separators.",
                name
            ));
        }

        let path = dir.join(name);
        // Check raw existence (symlink_metadata to avoid following broken links)
        let meta = std::fs::symlink_metadata(&path);
        if meta.is_err() {
            missing.push(name.clone());
        } else {
            paths.push(path);
        }
    }

    if !missing.is_empty() {
        return Err(format!(
            "Missing shard file(s) referenced in model.safetensors.index.json:\n  {}\n\
             Re-download the model with:\n  \
             huggingface-cli download <model-id> --local-dir {}",
            missing.join("\n  "),
            dir.display()
        ));
    }

    paths.sort();
    Ok(paths)
}

/// Glob all `*.safetensors` files in a directory, sorted for deterministic order.
fn glob_safetensors(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed to read directory: {e}"))?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                Some(path)
            } else {
                None
            }
        })
        .collect();
    paths.sort();
    Ok(paths)
}

/// Return top-level safetensors files that are not referenced by the model
/// index. Repositories such as Inkling keep a small auxiliary `mtp.safetensors`
/// beside a target-only index; inspecting these files avoids opening any of the
/// indexed target shards while still discovering the auxiliary head.
fn unindexed_safetensors(
    dir: &Path,
    indexed: &std::collections::BTreeSet<String>,
) -> Result<Vec<std::path::PathBuf>, String> {
    Ok(glob_safetensors(dir)?
        .into_iter()
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| !indexed.contains(name))
        })
        .collect())
}

/// Load weights from a single safetensors file.
///
/// Uses MLX's native `load_safetensors()` which returns lazy arrays with
/// MLX-managed mmap. No synchronization barrier is needed.
pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<WeightMap, String> {
    load_safetensors_filtered(path, |_| true)
}

/// Load a filtered subset of tensors from a single safetensors file.
///
/// Iterates the tensor table via the MLX FFI and only takes tensors whose
/// name satisfies the `keep` predicate — the rest are left on the MLX-side
/// loader handle and released when that handle is dropped. This lets callers
/// (for example, pipeline-parallel stage initialization) skip tensors that
/// belong to other stages without ever materializing them in the Rust
/// [`WeightMap`], which is cheaper than loading everything and filtering
/// afterwards.
///
/// Used by: `distributed::pipeline::partial_loading::load_stage_adapter_weights`
pub fn load_safetensors_filtered<P, F>(path: P, mut keep: F) -> Result<WeightMap, String>
where
    P: AsRef<Path>,
    F: FnMut(&str) -> bool,
{
    let path = path.as_ref();
    // A stale index can force the directory loader to inspect every local shard.
    // Read the lightweight safetensors header first so a filtered sub-stack does
    // not enter MLX's native loader for a shard that cannot contain any retained
    // tensor. Besides avoiding unnecessary mmap state, this is important for
    // repackaged quantized shards whose unrelated tensor dtypes/layouts may not be
    // loadable by the current MLX build.
    let retained_names = read_safetensors_header(path).map(|header| {
        header
            .iter()
            .map(|(name, _)| name.clone())
            .filter(|name| keep(name))
            .collect::<std::collections::HashSet<_>>()
    });
    if retained_names
        .as_ref()
        .is_some_and(|names| names.is_empty())
    {
        return Ok(HashMap::new());
    }
    let path_str = path
        .to_str()
        .ok_or_else(|| format!("Non-UTF8 path: {}", path.display()))?;
    let mut loaded = ffi::mlx_load_safetensors(path_str)
        .map_err(|e| format!("Failed to load {}: {e}", path.display()))?;
    let len = ffi::loaded_weights_len(&loaded);
    let mut weights = HashMap::with_capacity(len);
    for i in 0..len {
        let name = ffi::loaded_weights_name(&loaded, i);
        let retain = retained_names
            .as_ref()
            .map_or_else(|| keep(&name), |names| names.contains(&name));
        if !retain {
            continue;
        }
        let array = ffi::loaded_weights_take(loaded.pin_mut(), i);
        crate::weight_materialize::register(&name, &array);
        weights.insert(name, array);
    }
    Ok(weights)
}

/// Remove the floating tensor `name`, which must have `shape`. `-1` accepts
/// any nonzero length.
///
/// A wrong shape would otherwise surface as an MLX exception while a graph is
/// built, which aborts the process. The array is not evaluated.
///
/// # Errors
///
/// Names the tensor when it is missing, misshaped or not floating.
///
/// Used by: ACE-Music decoder, ACE-Music DiT, ACE-Music loop, DSpark drafter
/// tensors.
pub fn take_float_tensor(
    weights: &mut WeightMap,
    name: &str,
    shape: &[i32],
) -> Result<UniquePtr<MlxArray>, String> {
    let value = weights
        .remove(name)
        .ok_or_else(|| format!("tensor {name} is missing"))?;
    let found = ffi::array_shape(&value);
    let matches = found.len() == shape.len()
        && found
            .iter()
            .zip(shape)
            .all(|(&f, &s)| if s == -1 { f > 0 } else { f == s });
    if !matches {
        return Err(format!(
            "tensor {name} has shape {found:?}, expected {shape:?}"
        ));
    }
    if !dtype::is_float(ffi::array_dtype(&value)) {
        return Err(format!("tensor {name} is not floating point"));
    }
    Ok(value)
}

/// Get a weight from the weight map, with optional prefix
pub fn get_weight<'a>(weights: &'a WeightMap, name: &str) -> Option<&'a UniquePtr<MlxArray>> {
    weights.get(name)
}

/// Get a weight with a prefix (e.g., "model.layers.0.self_attn.q_proj.weight")
pub fn get_weight_with_prefix<'a>(
    weights: &'a WeightMap,
    prefix: &str,
    suffix: &str,
) -> Option<&'a UniquePtr<MlxArray>> {
    let full_name = format!("{prefix}.{suffix}");
    weights.get(&full_name)
}

/// Check if a weight exists in the weight map
pub fn has_weight(weights: &WeightMap, name: &str) -> bool {
    weights.contains_key(name)
}

/// Clone a weight from the map (creates a copy of the array)
pub fn clone_weight(weights: &WeightMap, name: &str) -> Option<UniquePtr<MlxArray>> {
    weights.get(name).map(|w| ffi::copy(w))
}

/// Quantize every two-dimensional `<name>.weight` of `weights` in place with
/// MLX's affine scheme, as `mlx.nn.quantize(module, group_size, bits)` does for
/// a module that holds only `Linear` and `Embedding` layers besides its norms
/// and convolutions. Each `<name>` becomes the `weight` / `scales` / `biases`
/// triple [`crate::layers::UnifiedLinear`] and
/// [`crate::layers::UnifiedEmbedding`] detect; every other tensor is left as it
/// is.
///
/// Tensors are evaluated and replaced one at a time, so the peak is the
/// quantized set plus a single dense tensor, not two copies of the model.
///
/// # Errors
///
/// Names the tensor when its last axis is not a multiple of `group_size` or it
/// is not floating point (an already packed one), or fails when `bits` /
/// `group_size` is not a layout MLX can quantize to.
///
/// The Qwen 3.5 MTP drafter's `quantize_dense_projections` differs on purpose:
/// it stays lazy, and leaves an indivisible or already packed tensor as it is.
///
/// Used by: `Qwen35SequenceTower`, the ACE-Music text embeddings and the
/// ACE-Music drafter, which quantize a BF16 checkpoint at load.
pub fn quantize_matrices_in_place(
    weights: &mut WeightMap,
    group_size: i32,
    bits: i32,
) -> Result<(), String> {
    crate::layers::validate_affine_quantization_bits(bits)?;
    crate::layers::validate_affine_quantization_group_size(group_size)?;
    let mut names: Vec<String> = weights
        .iter()
        .filter(|(_, value)| ffi::array_ndim(value) == 2)
        .filter_map(|(key, _)| key.strip_suffix(".weight").map(str::to_string))
        .collect();
    names.sort();
    for name in names {
        let key = format!("{name}.weight");
        let Some(dense) = weights.remove(&key) else {
            continue;
        };
        let width = ffi::array_shape(&dense)[1];
        if width % group_size != 0 {
            return Err(format!(
                "cannot quantize {key}: its width {width} is not a multiple of group size {group_size}"
            ));
        }
        // MLX throws on any other dtype, which would end the process.
        let dtype = ffi::array_dtype(&dense);
        if !crate::dtype::is_float(dtype) {
            return Err(format!(
                "cannot quantize {key}: it is not a floating point tensor (dtype {dtype})"
            ));
        }
        let packed = ffi::quantize_weights(&dense, group_size, bits);
        let triple = [
            (key, ffi::quantized_weights_w(&packed)),
            (
                format!("{name}.scales"),
                ffi::quantized_weights_scales(&packed),
            ),
            (
                format!("{name}.biases"),
                ffi::quantized_weights_biases(&packed),
            ),
        ];
        for (key, value) in triple {
            ffi::try_eval(&value).map_err(|e| format!("failed to quantize {key}: {e}"))?;
            weights.insert(key, value);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "weights_quantize_tests.rs"]
mod quantize_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_float_tensor_checks_presence_shape_and_dtype() {
        let mut weights = WeightMap::new();
        for (name, dt) in [
            ("a", dtype::FLOAT32),
            ("b", dtype::BFLOAT16),
            ("c", dtype::INT32),
            ("d", dtype::FLOAT32),
        ] {
            weights.insert(name.to_string(), ffi::zeros(&[2, 3], dt));
        }
        weights.insert("empty".to_string(), ffi::zeros(&[0, 3], dtype::FLOAT32));
        let mut take = |name: &str, shape: &[i32]| {
            take_float_tensor(&mut weights, name, shape).map(|t| ffi::array_dtype(&t))
        };
        assert_eq!(take("a", &[2, 3]), Ok(dtype::FLOAT32));
        // Taken: a second request finds nothing.
        assert_eq!(take("a", &[2, 3]).unwrap_err(), "tensor a is missing");
        assert_eq!(take("d", &[-1, 3]), Ok(dtype::FLOAT32));
        assert!(take("empty", &[-1, 3]).is_err(), "-1 needs a row");
        let error = take("b", &[3, 2]).unwrap_err();
        assert_eq!(error, "tensor b has shape [2, 3], expected [3, 2]");
        let error = take("c", &[2, 3]).unwrap_err();
        assert_eq!(error, "tensor c is not floating point");
    }

    #[test]
    fn test_extract_shards_from_index_json_basic() {
        let json = r#"{
            "metadata": {"total_size": 123456},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00003.safetensors",
                "model.norm.weight": "model-00003-of-00003.safetensors"
            }
        }"#;

        let shards = extract_shards_from_index_json(json).expect("should parse");
        assert_eq!(shards.len(), 3);
        assert!(shards.contains(&"model-00001-of-00003.safetensors".to_string()));
        assert!(shards.contains(&"model-00002-of-00003.safetensors".to_string()));
        assert!(shards.contains(&"model-00003-of-00003.safetensors".to_string()));
    }

    #[test]
    fn test_extract_shards_deduplicates() {
        let json = r#"{
            "weight_map": {
                "a.weight": "shard-1.safetensors",
                "b.weight": "shard-1.safetensors",
                "c.weight": "shard-2.safetensors"
            }
        }"#;
        let shards = extract_shards_from_index_json(json).expect("should parse");
        assert_eq!(shards.len(), 2);
    }

    #[test]
    fn test_extract_shards_missing_weight_map() {
        let json = r#"{"metadata": {"total_size": 0}}"#;
        let result = extract_shards_from_index_json(json);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("weight_map"));
    }

    #[test]
    fn test_parse_shard_index_no_file() {
        // A temp dir with no index file should return Ok(None)
        let dir = std::env::temp_dir();
        // We just verify that a dir without the file returns None
        // (the actual index file likely doesn't exist in temp dir)
        let result = parse_shard_index(&dir);
        assert!(result.is_ok());
        // Result could be Some or None depending on whether the file happens to exist;
        // we at minimum assert it does not error on a valid directory.
    }

    #[test]
    fn test_parse_shard_index_valid_file() {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("create temp dir");
        let index_path = dir.path().join("model.safetensors.index.json");
        let mut f = std::fs::File::create(&index_path).unwrap();
        writeln!(
            f,
            r#"{{"metadata": {{}}, "weight_map": {{"x.weight": "shard-1.safetensors"}}}}"#
        )
        .unwrap();

        let result = parse_shard_index(dir.path()).expect("should succeed");
        assert!(result.is_some());
        let shards = result.unwrap();
        assert_eq!(shards, vec!["shard-1.safetensors"]);
    }

    #[test]
    fn test_check_symlink_regular_file() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("real.safetensors");
        std::fs::File::create(&file)
            .unwrap()
            .write_all(b"")
            .unwrap();

        let (is_sym, exists) = check_symlink(&file);
        assert!(!is_sym);
        assert!(exists);
    }

    #[test]
    fn test_check_symlink_broken() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("broken.safetensors");
        // Create a symlink pointing to a non-existent target
        #[cfg(unix)]
        std::os::unix::fs::symlink("/nonexistent/target.safetensors", &link).unwrap();
        #[cfg(not(unix))]
        {
            // Skip on non-unix; symlinks may require elevated permissions on Windows
            return;
        }

        let (is_sym, exists) = check_symlink(&link);
        assert!(is_sym);
        assert!(!exists);
    }

    #[test]
    fn test_weight_map_operations() {
        use crate::dtype;
        use crate::ffi;
        let mut weights = WeightMap::new();

        // Create a test array
        let arr = ffi::ones(&[4, 4], dtype::FLOAT32);
        weights.insert("test.weight".to_string(), arr);

        // Check operations
        assert!(has_weight(&weights, "test.weight"));
        assert!(!has_weight(&weights, "nonexistent"));

        let w = get_weight(&weights, "test.weight").unwrap();
        let shape = ffi::array_shape(w);
        assert_eq!(shape, vec![4, 4]);

        // Clone
        let cloned = clone_weight(&weights, "test.weight").unwrap();
        let cloned_shape = ffi::array_shape(&cloned);
        assert_eq!(cloned_shape, vec![4, 4]);
    }

    #[test]
    fn test_validate_index_shards_rejects_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        // Parent directory traversal
        let result = validate_index_shards(dir.path(), &["../secret.safetensors".to_string()]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid shard filename"));

        // Absolute path
        let result = validate_index_shards(dir.path(), &["/etc/passwd".to_string()]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid shard filename"));

        // Subdirectory traversal
        let result = validate_index_shards(dir.path(), &["subdir/model.safetensors".to_string()]);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid shard filename"));
    }

    #[test]
    fn test_extract_shards_rejects_path_traversal_in_json() {
        // Even though extract_shards_from_index_json doesn't validate paths itself,
        // the downstream validate_index_shards will catch these. Verify the full flow.
        let json = r#"{
            "weight_map": {
                "x.weight": "../../../etc/shadow"
            }
        }"#;
        // extract_shards succeeds (it just extracts strings)
        let shards = extract_shards_from_index_json(json).expect("should parse");
        assert_eq!(shards, vec!["../../../etc/shadow"]);

        // But validate_index_shards must reject it
        let dir = tempfile::tempdir().unwrap();
        let result = validate_index_shards(dir.path(), &shards);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid shard filename"));
    }

    /// Helper: write a stub `model.safetensors.index.json` referencing the given
    /// shard names. Bytes are intentionally garbage — this helper exists only to
    /// exercise the path-collection logic, not the actual safetensors loader.
    fn write_stub_index(dir: &Path, shards: &[&str]) {
        use std::io::Write;
        let mut entries = Vec::new();
        for (i, name) in shards.iter().enumerate() {
            entries.push(format!(r#""w{i}.weight": "{name}""#));
        }
        let json = format!(
            r#"{{"metadata": {{"total_size": 0}}, "weight_map": {{{}}}}}"#,
            entries.join(",")
        );
        let mut f = std::fs::File::create(dir.join("model.safetensors.index.json")).unwrap();
        f.write_all(json.as_bytes()).unwrap();
    }

    fn touch_safetensors(dir: &Path, name: &str) {
        use std::io::Write;
        let mut f = std::fs::File::create(dir.join(name)).unwrap();
        f.write_all(b"").unwrap();
    }

    #[test]
    fn test_collect_shard_paths_uses_index_when_valid() {
        // Happy path: index lists shards that all exist on disk.
        let dir = tempfile::tempdir().unwrap();
        write_stub_index(
            dir.path(),
            &[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        );
        touch_safetensors(dir.path(), "model-00001-of-00002.safetensors");
        touch_safetensors(dir.path(), "model-00002-of-00002.safetensors");

        let paths = collect_shard_paths(dir.path()).expect("should succeed");
        assert_eq!(paths.len(), 2);
        assert!(
            paths
                .iter()
                .any(|p| p.file_name().unwrap() == "model-00001-of-00002.safetensors")
        );
        assert!(
            paths
                .iter()
                .any(|p| p.file_name().unwrap() == "model-00002-of-00002.safetensors")
        );
    }

    #[test]
    fn test_collect_shard_paths_falls_back_when_index_stale() {
        // Regression test: mlx-community frequently ships repackaged quants with
        // an outdated index.json that points at the original full-precision shard
        // layout. The collector should fall back to globbing the directory.
        let dir = tempfile::tempdir().unwrap();
        write_stub_index(
            dir.path(),
            &[
                "model-00001-of-00050.safetensors",
                "model-00002-of-00050.safetensors",
            ],
        );
        // Real on-disk file uses a different sharding (single file in this case).
        touch_safetensors(dir.path(), "model.safetensors");

        let paths = collect_shard_paths(dir.path()).expect("should fall back to glob");
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].file_name().unwrap(), "model.safetensors");
    }

    /// An OptiQ conversion's index maps its vision tensors to the sidecar
    /// that `config.json` `optiq_vision.sidecar` declares (#2445). That entry
    /// is dropped before validation, so the index resolves on its own and the
    /// stale-index glob fallback (which would also pick up `stray`) is not
    /// taken. An undeclared subdirectory entry still fails the index and
    /// falls back, as before.
    #[test]
    fn test_collect_shard_paths_skips_only_the_declared_optiq_sidecar() {
        let file_names = |paths: Vec<std::path::PathBuf>| -> Vec<String> {
            paths
                .iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
                .collect()
        };
        let checkpoint = |sidecar: &str, indexed: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                format!(r#"{{"optiq_vision": {{"sidecar": "{sidecar}"}}}}"#),
            )
            .unwrap();
            write_stub_index(dir.path(), &["model.safetensors", indexed]);
            touch_safetensors(dir.path(), "model.safetensors");
            touch_safetensors(dir.path(), "stray.safetensors");
            for rel in [sidecar, indexed] {
                let path = dir.path().join(rel);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"").unwrap();
            }
            dir
        };

        let declared = checkpoint(
            "optiq/optiq_vision.safetensors",
            "optiq/optiq_vision.safetensors",
        );
        let paths = collect_shard_paths(declared.path()).expect("declared sidecar");
        assert_eq!(file_names(paths), vec!["model.safetensors"]);

        // A config with a Python `Infinity` (Nemotron-H's `time_step_limit`)
        // still declares its sidecar.
        let config = declared.path().join("config.json");
        let text = std::fs::read_to_string(&config).unwrap();
        std::fs::write(
            &config,
            text.replacen('{', r#"{"time_step_limit": [0.0, Infinity], "#, 1),
        )
        .unwrap();
        let paths = collect_shard_paths(declared.path()).expect("sanitized config");
        assert_eq!(file_names(paths), vec!["model.safetensors"]);

        let undeclared = checkpoint("optiq/optiq_vision.safetensors", "sub/x.safetensors");
        let paths = collect_shard_paths(undeclared.path()).expect("glob fallback");
        assert_eq!(
            file_names(paths),
            vec!["model.safetensors", "stray.safetensors"]
        );
    }

    #[test]
    fn test_collect_shard_paths_returns_index_error_when_dir_empty() {
        // If the index is broken AND there are no actual safetensors files,
        // surface the original missing-shard error so the user can fix it.
        let dir = tempfile::tempdir().unwrap();
        write_stub_index(dir.path(), &["model-00001-of-00002.safetensors"]);

        let err = collect_shard_paths(dir.path()).expect_err("should surface error");
        assert!(
            err.contains("Missing shard file"),
            "expected missing-shard error, got: {err}"
        );
    }

    // ── weight_footprint_bytes tests ──────────────────────────────────────────

    /// Write an `model.safetensors.index.json` with the given `total_size`.
    fn write_index_with_total_size(dir: &Path, total_size: u64) {
        use std::io::Write;
        let json = format!(
            r#"{{"metadata": {{"total_size": {total_size}}}, "weight_map": {{"w.weight": "model-00001-of-00001.safetensors"}}}}"#
        );
        let mut f = std::fs::File::create(dir.join("model.safetensors.index.json")).unwrap();
        f.write_all(json.as_bytes()).unwrap();
    }

    /// Write an `model.safetensors.index.json` without a `total_size` field.
    fn write_index_without_total_size(dir: &Path) {
        use std::io::Write;
        let json = r#"{"weight_map": {"w.weight": "model-00001-of-00001.safetensors"}}"#;
        let mut f = std::fs::File::create(dir.join("model.safetensors.index.json")).unwrap();
        f.write_all(json.as_bytes()).unwrap();
    }

    /// Write a minimal valid safetensors binary file with a single F32 tensor of the
    /// given shape. The tensor data region is intentionally empty (zero bytes), since
    /// `read_safetensors_header_bytes` only inspects the header JSON.
    fn write_safetensors_stub(path: &std::path::PathBuf, dtype: &str, shape: &[u64]) {
        use std::io::Write;
        // Build the header JSON.
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let header_json = format!(
            r#"{{"test_tensor": {{"dtype": "{dtype}", "shape": [{shape_str}], "data_offsets": [0, 0]}}}}"#
        );
        let header_bytes = header_json.as_bytes();
        let header_len = header_bytes.len() as u64;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&header_len.to_le_bytes()).unwrap();
        f.write_all(header_bytes).unwrap();
        // No data region written — the header reader only needs the JSON.
    }

    fn write_safetensors_raw_header(path: &std::path::PathBuf, header_json: &str) {
        use std::io::Write;
        let header_bytes = header_json.as_bytes();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(header_bytes).unwrap();
    }

    fn single_dtype(
        dir: &Path,
        matches: impl FnMut(&str) -> bool,
    ) -> Result<Option<String>, String> {
        let mut matches = matches;
        let mut predicates: [&mut dyn FnMut(&str) -> bool; 1] = [&mut matches];
        Ok(dir_tensor_dtype(dir, &mut predicates)?.pop().flatten())
    }

    #[test]
    fn dir_tensor_dtype_reads_the_named_tensor() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        write_safetensors_raw_header(
            &file,
            r#"{"__metadata__":{"format":"mlx"},"a":{"dtype":"U32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"c":{"shape":[1]}}"#,
        );
        let dtype = |name: &str| single_dtype(dir.path(), |key| key == name);
        assert_eq!(dtype("b"), Ok(Some("F32".to_string())));
        assert_eq!(dtype("missing"), Ok(None));
        assert_eq!(dtype("__metadata__"), Ok(None));
        assert!(dtype("c").is_err(), "an entry without a dtype");

        std::fs::write(&file, b"short").unwrap();
        assert!(single_dtype(dir.path(), |key| key == "b").is_err());
    }

    #[test]
    fn dir_tensor_dtype_tolerates_a_stale_index_and_skips_unreadable_headers() {
        // A stale index names a shard that is not on disk, while the tensor
        // is in another top-level file (issue #3953).
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map": {"norm.weight": "model-00001-of-00002.safetensors"}}"#,
        )
        .unwrap();
        write_safetensors_raw_header(
            &dir.path().join("model-00002-of-00002.safetensors"),
            r#"{"norm.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        );
        assert_eq!(
            single_dtype(dir.path(), |name| name == "norm.weight"),
            Ok(Some("F32".to_string())),
            "stale index falls back to the on-disk shards"
        );

        // A valid index whose shard is good, beside an unreadable unindexed
        // file that sorts before it: the unreadable header is skipped.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map": {"norm.weight": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("a.safetensors"), b"not a header").unwrap();
        write_safetensors_raw_header(
            &dir.path().join("model-00002-of-00002.safetensors"),
            r#"{"norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        assert_eq!(
            single_dtype(dir.path(), |name| name == "norm.weight"),
            Ok(Some("BF16".to_string())),
            "an unreadable unindexed file does not hide the indexed shard"
        );

        // An index entry that escapes the directory is never opened, and
        // with no readable header holding the tensor the lookup errors.
        let outside = tempfile::tempdir().unwrap();
        write_safetensors_raw_header(
            &outside.path().join("x.safetensors"),
            r#"{"norm.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        );
        let escape = tempfile::tempdir().unwrap();
        let target = outside.path().join("x.safetensors");
        let index = serde_json::json!({"weight_map": {"norm.weight": target}});
        std::fs::write(
            escape.path().join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        assert_eq!(
            single_dtype(escape.path(), |name| name == "norm.weight"),
            Ok(None),
            "an index entry outside the directory is never opened"
        );
    }

    #[test]
    fn dir_tensor_dtype_answers_several_predicates_in_one_pass() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map": {
                "norm.weight": "model-00001-of-00002.safetensors",
                "layers.0.self_attn.kv_a_proj_with_mqa.scales": "model-00002-of-00002.safetensors"
            }}"#,
        )
        .unwrap();
        write_safetensors_raw_header(
            &dir.path().join("model-00001-of-00002.safetensors"),
            r#"{"norm.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        write_safetensors_raw_header(
            &dir.path().join("model-00002-of-00002.safetensors"),
            r#"{"layers.0.self_attn.kv_a_proj_with_mqa.scales":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#,
        );
        let mut norm = |name: &str| name == "norm.weight";
        let mut scales = |name: &str| name.ends_with(".scales");
        let mut missing = |name: &str| name == "absent.weight";
        let answers = dir_tensor_dtype(dir.path(), &mut [&mut norm, &mut scales, &mut missing])
            .expect("answers");
        assert_eq!(
            answers,
            vec![Some("BF16".to_string()), Some("F16".to_string()), None,]
        );
    }

    #[test]
    fn dir_tensor_dtype_rejects_hostile_headers() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        let nested = format!(r#"{{"a":{}{}}}"#, "[".repeat(100_000), "]".repeat(100_000));
        for header in ["null", "[]", nested.as_str()] {
            write_safetensors_raw_header(&file, header);
            assert!(single_dtype(dir.path(), |_| true).is_err());
        }
        // Lengths past the cap, and one under it that the file does not back.
        for len in [u64::MAX, 256 * 1024 * 1024 + 1, 1024] {
            let mut bytes = len.to_le_bytes().to_vec();
            bytes.extend(b"{}");
            std::fs::write(&file, bytes).unwrap();
            assert!(single_dtype(dir.path(), |_| true).is_err(), "{len}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn dir_tensor_dtype_does_not_open_a_fifo() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("model.safetensors");
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a valid NUL-terminated path for the whole call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        // On another thread, so a regression fails instead of hanging.
        let (tx, rx) = std::sync::mpsc::channel();
        let path = dir.path().to_path_buf();
        std::thread::spawn(move || tx.send(single_dtype(&path, |_| true)));
        let result = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert!(result.expect("blocked on the FIFO").is_err());
    }

    #[test]
    fn filtered_loader_skips_nonmatching_shard_before_native_load() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model-00001-of-00002.safetensors");
        write_safetensors_stub(&file, "U32", &[4, 4]);
        let mut inspected = Vec::new();
        let weights = load_safetensors_filtered(&file, |name| {
            inspected.push(name.to_string());
            name.starts_with("vision_tower.")
        })
        .expect("a shard with no retained header names is skipped before native loading");
        assert!(weights.is_empty());
        assert_eq!(inspected, ["test_tensor"]);
    }

    #[test]
    fn test_parse_shard_index_with_total_size_present() {
        let dir = tempfile::tempdir().unwrap();
        write_index_with_total_size(dir.path(), 12_345_678);

        let result = parse_shard_index_with_total_size(dir.path()).expect("should succeed");
        assert!(result.is_some());
        let (_shards, total_size) = result.unwrap();
        assert_eq!(total_size, Some(12_345_678));
    }

    #[test]
    fn test_parse_shard_index_with_total_size_absent() {
        let dir = tempfile::tempdir().unwrap();
        write_index_without_total_size(dir.path());

        let result = parse_shard_index_with_total_size(dir.path()).expect("should succeed");
        assert!(result.is_some());
        let (_shards, total_size) = result.unwrap();
        assert_eq!(total_size, None);
    }

    #[test]
    fn test_parse_shard_index_with_total_size_no_file() {
        let dir = tempfile::tempdir().unwrap();
        let result = parse_shard_index_with_total_size(dir.path()).expect("should succeed");
        assert!(result.is_none());
    }

    #[test]
    fn test_weight_footprint_bytes_from_sharded_index() {
        // Sharded model with index.json providing total_size.
        let dir = tempfile::tempdir().unwrap();
        write_index_with_total_size(dir.path(), 999_000);
        touch_safetensors(dir.path(), "model-00001-of-00001.safetensors");

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, Some(999_000));
    }

    #[test]
    fn test_weight_footprint_bytes_from_single_file_header() {
        // Single-file model with no index.json — computed from the binary header.
        // Tensor: F32 (4 bytes) with shape [1024, 256] → 1024 * 256 * 4 = 1_048_576 bytes.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        write_safetensors_stub(&file, "F32", &[1024, 256]);

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, Some(1024 * 256 * 4));
    }

    #[test]
    fn test_weight_footprint_bytes_missing_no_file() {
        // Directory with neither index.json nor model.safetensors → None.
        let dir = tempfile::tempdir().unwrap();
        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, None);
    }

    #[test]
    fn test_weight_footprint_bytes_index_without_total_size_falls_to_header() {
        // Index exists but has no total_size; single file present → reads header.
        let dir = tempfile::tempdir().unwrap();
        write_index_without_total_size(dir.path());
        let file = dir.path().join("model.safetensors");
        // BF16 tensor shape [512, 128] → 512 * 128 * 2 = 131_072 bytes.
        write_safetensors_stub(&file, "BF16", &[512, 128]);

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, Some(512 * 128 * 2));
    }

    #[test]
    fn test_weight_footprint_bytes_index_without_total_size_sums_valid_shards() {
        let dir = tempfile::tempdir().unwrap();
        write_index_without_total_size(dir.path());
        let shard = dir.path().join("model-00001-of-00001.safetensors");
        write_safetensors_stub(&shard, "F16", &[2, 8]);

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, Some(2 * 8 * 2));
    }

    #[test]
    fn test_weight_footprint_bytes_ignores_stale_index_total_size() {
        let dir = tempfile::tempdir().unwrap();
        write_index_with_total_size(dir.path(), 999_000);
        let file = dir.path().join("model.safetensors");
        write_safetensors_stub(&file, "F32", &[4, 4]);

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, Some(4 * 4 * 4));
    }

    #[test]
    fn test_weight_footprint_bytes_rejects_non_numeric_shape_dim() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        write_safetensors_raw_header(
            &file,
            r#"{"bad_tensor": {"dtype": "F32", "shape": [2, "bad"], "data_offsets": [0, 0]}}"#,
        );

        let footprint = weight_footprint_bytes(dir.path());
        assert_eq!(footprint, None);
    }

    #[test]
    fn test_safetensors_dtype_itemsize() {
        assert_eq!(safetensors_dtype_itemsize("F32"), Some(4));
        assert_eq!(safetensors_dtype_itemsize("BF16"), Some(2));
        assert_eq!(safetensors_dtype_itemsize("F16"), Some(2));
        assert_eq!(safetensors_dtype_itemsize("I8"), Some(1));
        assert_eq!(safetensors_dtype_itemsize("F64"), Some(8));
        assert_eq!(safetensors_dtype_itemsize("BOOL"), Some(1));
        assert_eq!(safetensors_dtype_itemsize("UNKNOWN_DTYPE"), None);
    }

    #[test]
    fn test_weight_footprint_bytes_scalar_tensor() {
        // Scalar tensors have shape [] (product = 1).
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        write_safetensors_stub(&file, "F32", &[]);

        let footprint = weight_footprint_bytes(dir.path());
        // 1 element × 4 bytes = 4
        assert_eq!(footprint, Some(4));
    }

    /// An OptiQ conversion's index maps its vision tensors to the sidecar that
    /// `config.json` `optiq_vision.sidecar` declares, and its
    /// `metadata.total_size` leaves the sidecar out. The footprint is the main
    /// shards plus the sidecar header, with or without `total_size` (#2451).
    /// Without the declaration the subdirectory entry still fails the index
    /// and the sidecar adds nothing.
    #[test]
    fn test_weight_footprint_bytes_adds_the_declared_optiq_sidecar() {
        const SIDECAR: &str = "optiq/optiq_vision.safetensors";
        let main: u64 = 64 * 32 * 2; // BF16 [64, 32]
        let vision: u64 = 16 * 8 * 4; // F32 [16, 8]
        let checkpoint = |total_size: Option<u64>, declared: bool| {
            let dir = tempfile::tempdir().unwrap();
            let config = if declared {
                format!(r#"{{"optiq_vision": {{"sidecar": "{SIDECAR}"}}}}"#)
            } else {
                "{}".to_string()
            };
            std::fs::write(dir.path().join("config.json"), config).unwrap();
            let metadata = total_size
                .map(|size| format!(r#""metadata": {{"total_size": {size}}}, "#))
                .unwrap_or_default();
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                format!(
                    r#"{{{metadata}"weight_map": {{"lm.weight": "model.safetensors", "vision.weight": "{SIDECAR}"}}}}"#
                ),
            )
            .unwrap();
            write_safetensors_stub(&dir.path().join("model.safetensors"), "BF16", &[64, 32]);
            std::fs::create_dir_all(dir.path().join("optiq")).unwrap();
            write_safetensors_stub(&dir.path().join(SIDECAR), "F32", &[16, 8]);
            dir
        };

        let with_total = checkpoint(Some(main), true);
        assert_eq!(
            weight_footprint_bytes(with_total.path()),
            Some(main + vision)
        );
        let without_total = checkpoint(None, true);
        assert_eq!(
            weight_footprint_bytes(without_total.path()),
            Some(main + vision)
        );
        // A `total_size` that already counts the sidecar is not trusted, so
        // the sidecar is not counted twice.
        let counted = checkpoint(Some(main + vision), true);
        assert_eq!(weight_footprint_bytes(counted.path()), Some(main + vision));

        // A stale index (its main shard name is not on disk) falls back to
        // `model.safetensors`, and the sidecar is still added.
        let stale = checkpoint(None, true);
        std::fs::write(
            stale.path().join("model.safetensors.index.json"),
            format!(
                r#"{{"weight_map": {{"lm.weight": "model-00001-of-00002.safetensors", "vision.weight": "{SIDECAR}"}}}}"#
            ),
        )
        .unwrap();
        assert_eq!(weight_footprint_bytes(stale.path()), Some(main + vision));

        // Declared but absent: the main shards alone.
        std::fs::remove_file(with_total.path().join(SIDECAR)).unwrap();
        assert_eq!(weight_footprint_bytes(with_total.path()), Some(main));

        // Undeclared: the index is refused, the single-file header is used,
        // and the subdirectory file is not counted.
        let undeclared = checkpoint(Some(main), false);
        assert_eq!(weight_footprint_bytes(undeclared.path()), Some(main));
    }

    /// The config read is bounded because the WebUI catalog scans directories
    /// it does not control: an oversized `config.json` declares nothing.
    #[test]
    fn test_declared_optiq_vision_sidecar_bounds_the_config_read() {
        let dir = tempfile::tempdir().unwrap();
        let declared = r#"{"optiq_vision": {"sidecar": "optiq/optiq_vision.safetensors"}}"#;
        std::fs::write(dir.path().join("config.json"), declared).unwrap();
        assert_eq!(
            declared_optiq_vision_sidecar(dir.path()),
            Some(std::path::PathBuf::from("optiq/optiq_vision.safetensors"))
        );
        let padded = declared.replacen('{', &format!("{{{}", " ".repeat(16 * 1024 * 1024)), 1);
        std::fs::write(dir.path().join("config.json"), padded).unwrap();
        assert_eq!(declared_optiq_vision_sidecar(dir.path()), None);
    }
}

#[cfg(test)]
mod header_bound_tests {
    use super::*;

    fn write_len_and_body(path: &std::path::Path, len: u64, body: &[u8]) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&len.to_le_bytes()).unwrap();
        f.write_all(body).unwrap();
    }

    #[test]
    fn a_header_padded_to_the_limit_is_refused() {
        // Only the limit can refuse this: the JSON is valid and the file
        // holds every byte the length prefix claims.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        let mut body = br#"{"a":{"dtype":"F32","shape":[1]}}"#.to_vec();
        body.resize(MAX_SAFETENSORS_HEADER_BYTES as usize, b' ');
        let len = body.len() as u64;
        write_len_and_body(&file, len, &body);
        assert!(dir_tensor_dtype(dir.path(), &mut [&mut |_: &str| true]).is_err());
    }

    #[test]
    fn a_header_entry_that_is_an_array_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        let body = br#"{"a":[0,0,0]}"#;
        write_len_and_body(&file, body.len() as u64, body);
        assert!(dir_tensor_dtype(dir.path(), &mut [&mut |_: &str| true]).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn safetensors_header_has_any_key_prefix_does_not_open_a_fifo() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("model.safetensors");
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a valid NUL-terminated path for the whole call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        // On another thread, so a regression fails instead of hanging.
        let (tx, rx) = std::sync::mpsc::channel();
        // Pass the FIFO itself: a directory is refused before any open.
        let path = fifo.clone();
        std::thread::spawn(move || tx.send(safetensors_header_has_any_key_prefix(&path, &["a."])));
        let result = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert!(!result.expect("blocked on the FIFO"));
    }
}

#[cfg(test)]
mod index_bound_tests {
    use super::*;

    #[test]
    fn an_index_over_the_limit_is_refused_by_the_limit() {
        let dir = tempfile::tempdir().unwrap();
        let index = dir.path().join("model.safetensors.index.json");
        let mut f = std::fs::File::create(&index).unwrap();
        use std::io::Write;
        // Sparse file: length claims past the limit, content is a valid index
        // followed by spaces.
        let head = br#"{"weight_map":{"a":"s.safetensors"}}"#;
        f.write_all(head).unwrap();
        f.set_len(MAX_SHARD_INDEX_BYTES + 1).unwrap();
        let err = parse_shard_index(dir.path()).expect_err("over the limit");
        assert!(err.contains("100000000"), "{err}");
        assert!(err.contains("exceeds"), "{err}");
    }

    #[test]
    fn an_index_with_a_float_total_size_still_returns_its_shards() {
        let dir = tempfile::tempdir().unwrap();
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"metadata":{"total_size":12.5},"weight_map":{"a":"s.safetensors"}}"#,
        )
        .unwrap();
        let (shards, total_size) = parse_shard_index_with_total_size(dir.path())
            .unwrap()
            .unwrap();
        assert_eq!(shards, vec!["s.safetensors".to_string()]);
        assert_eq!(total_size, None);
    }

    #[test]
    fn index_metadata_of_any_shape_keeps_the_shards() {
        // Each `metadata` the `serde_json::Value` reader accepted still
        // parses, and only a `u64` `total_size` is kept (#3954).
        for (metadata, expected) in [
            (r#"{"total_size":42,"format":"pt"}"#, Some(42)),
            (r#"{"total_size":-1}"#, None),
            (r#"{"total_size":"42"}"#, None),
            (r#"{"total_size":[0,0,0]}"#, None),
            (r#"{"total_size":{"a":[0]}}"#, None),
            (r#"{"total_size":null}"#, None),
            (r#"{}"#, None),
            (r#"null"#, None),
            (r#""pt""#, None),
            (r#"[0,0,0]"#, None),
            (r#"7"#, None),
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(
                dir.path().join("model.safetensors.index.json"),
                format!(r#"{{"metadata":{metadata},"weight_map":{{"a":"s.safetensors"}}}}"#),
            )
            .unwrap();
            let (shards, total_size) = parse_shard_index_with_total_size(dir.path())
                .unwrap_or_else(|e| panic!("{metadata}: {e}"))
                .unwrap();
            assert_eq!(shards, vec!["s.safetensors".to_string()], "{metadata}");
            assert_eq!(total_size, expected, "{metadata}");
        }
    }

    #[test]
    fn an_index_weight_map_value_that_is_not_a_string_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(&index, r#"{"weight_map":{"a":[0,0,0]}}"#).unwrap();
        assert!(read_index_weight_map(&index).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn an_index_that_is_a_fifo_is_refused_without_blocking() {
        use std::os::unix::ffi::OsStrExt;
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("model.safetensors.index.json");
        let name = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: `name` is a valid NUL-terminated path for the whole call.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(read_index_weight_map(&fifo).is_err()));
        let refused = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert!(refused.expect("blocked on the FIFO"));
    }
}

#[cfg(test)]
mod header_memory_probe {
    use super::*;

    /// `cargo test -p mlxcel-core --lib header_memory_probe -- --ignored --nocapture`
    /// prints the peak RSS for an array-of-zeros header just under the limit.
    /// Issue #3954 asks the PR to record this before and after.
    #[test]
    #[ignore]
    fn flat_zero_array_under_the_limit_peak_rss() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("model.safetensors");
        let target = (MAX_SAFETENSORS_HEADER_BYTES as usize) - 64;
        let mut body = Vec::with_capacity(target);
        body.extend_from_slice(b"{\"a\":[");
        while body.len() + 6 < target {
            if body.last() != Some(&b'[') {
                body.push(b',');
            }
            body.extend_from_slice(b"0");
        }
        body.extend_from_slice(b"]}");
        let len = body.len() as u64;
        assert!(len < MAX_SAFETENSORS_HEADER_BYTES);
        use std::io::Write;
        let mut f = std::fs::File::create(&file).unwrap();
        f.write_all(&len.to_le_bytes()).unwrap();
        f.write_all(&body).unwrap();
        drop(f);
        let started = std::time::Instant::now();
        let result = dir_tensor_dtype(dir.path(), &mut [&mut |_: &str| true]);
        println!(
            "len={len} elapsed_ms={} result_is_err={} peak_rss_mib={}",
            started.elapsed().as_millis(),
            result.is_err(),
            peak_rss_mib()
        );
    }

    /// Peak RSS of this process in MiB. `ru_maxrss` is in KiB on Linux and in
    /// bytes on macOS. It includes the header this test builds in memory.
    fn peak_rss_mib() -> i64 {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `usage` is a valid out pointer for RUSAGE_SELF.
        assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) }, 0);
        if cfg!(target_os = "macos") {
            usage.ru_maxrss / (1024 * 1024)
        } else {
            usage.ru_maxrss / 1024
        }
    }
}
