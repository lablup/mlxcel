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

//! What a precision entry was measured on: which weights, on which device,
//! by which build and under which settings (issue #4588).
//!
//! An ordinary tuning profile matches by architecture, because a knob is only
//! a speed choice. A precision candidate changes the numbers, and its quality
//! was measured on one set of weights, so its identity is derived from
//! content. `docs/tuning-profiles.md` ("Precision entries") justifies every
//! field here and every one left out.
//!
//! Anything ambiguous is an [`IdentityError`], never a partial identity.
//! Errors name files inside the checkpoint and no path above it.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::digest_cache::{DigestCache, FileStamp, hash_file};
use super::{PrecisionError, invalid};
use crate::autotune::catalog::DeviceSignature;
use crate::autotune::profile_file::printable;
use crate::cache::turbo::{BOUNDARY_V_ENV, BOUNDARY_V_ENV_ALT, DELEGATED_FP16_FAST_PATH_ENV};
use crate::cache::{BatchKvQuantConfig, KVCacheMode};
use crate::content_digest::{files_with_extensions, hex};
use crate::fp4_policy::{FP4_MODE_ENV, Fp4Mode, parse_fp4_mode};
use crate::hardware::{GpuBackendKind, gpu_backend_kind};
use crate::mla::{MLA_LATENT_QUANT_ENV, mla_latent_quant};
use crate::weights::{
    MAX_CONFIG_JSON_BYTES, MAX_SHARD_INDEX_BYTES, extract_shards_and_total_size,
    optiq_vision_sidecar_path, read_regular_file_bounded,
};

const CONFIG_FILE: &str = "config.json";
const INDEX_FILE: &str = "model.safetensors.index.json";
const TOKEN_MAP_FILE: &str = "engram_token_map.json";
const TOKENIZER_FILE: &str = "tokenizer.json";

/// The files beside the weights that decide how they are read, with the size
/// each is read up to. `hf_quant_config.json` is the only place some ModelOpt
/// checkpoints declare FP4. The absence of one is part of the identity.
const METADATA_FILES: [(&str, u64); 4] = [
    (CONFIG_FILE, MAX_CONFIG_JSON_BYTES),
    ("hf_quant_config.json", MAX_CONFIG_JSON_BYTES),
    (INDEX_FILE, MAX_SHARD_INDEX_BYTES),
    (TOKEN_MAP_FILE, MAX_SHARD_INDEX_BYTES),
];

/// Manifest of an embedding table that lives outside the weight files.
const EXTERNAL_TABLE_FILE: &str = "ple-store.json";

/// More weight files than any published checkpoint has.
const MAX_WEIGHT_FILES: usize = 4096;

/// Variables that decide which FP4 arithmetic runs, how FP4 weights are laid
/// out at load, the dtype around them, or how much precision activations and
/// KV lose elsewhere. An entry holds the ones that were set, and a start with
/// any other combination does not match.
pub const PRECISION_SETTINGS: &[&str] = &[
    FP4_MODE_ENV,
    "MLXCEL_NVFP4_W4A4_PREFILL",
    "MLXCEL_NVFP4_W4A4_DECODE",
    "MLXCEL_NVFP4_W4A4_MLP",
    "MLXCEL_NVFP4_DEQUANT_GEMM_MIN_ROWS",
    "MLXCEL_NVFP4_DENSE_REPACK",
    "MLXCEL_NVFP4_NATIVE_REPACK",
    "MLXCEL_DISABLE_FUSED_GLOBAL_SCALE",
    "MLXCEL_DENSE_ATTN_QUANT",
    "MLXCEL_FP_QMV_TC",
    "MLXCEL_FUSED_MOE",
    "MLXCEL_FUSED_MOE_NVFP4",
    "MLXCEL_GATHER_QMM_GROUPED",
    "MLXCEL_GATHER_QMM_GROUPED_MIN_ROWS",
    "MLXCEL_KEEP_BF16",
    "MLXCEL_BF16_TO_F16",
    "MLXCEL_CUDA_F16_NORMALIZE",
    "MLXCEL_CUDA_F16_FRAGILE",
    "MLX_ENABLE_TF32",
    "MLX_ENABLE_INT8_QMM",
    "MLXCEL_QWEN4_SKIP_NGRAM_SCALE",
    "MLXCEL_QWEN4_NORM_STORAGE",
    "MLXCEL_DSA_DENSE",
    MLA_LATENT_QUANT_ENV,
    BOUNDARY_V_ENV,
    BOUNDARY_V_ENV_ALT,
    DELEGATED_FP16_FAST_PATH_ENV,
    "MLXCEL_TURBO4_DEQUANT_SDPA",
    "MLXCEL_TURBO4_ASYM_DEQUANT_SDPA",
    "MLXCEL_TURBO4_DELEGATED_DEQUANT_SDPA",
];

/// Longest setting value recorded.
const MAX_SETTING_BYTES: usize = 64;

/// Why an identity could not be derived.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum IdentityError {
    /// A file or the directory could not be read.
    Unreadable { file: String, why: String },
    /// `config.json` or the index is not what it must be.
    Malformed { file: String, why: String },
    /// The index or the config names a weight file that is not there.
    MissingWeights(String),
    /// A weight file that the index does not name, or a second one without an
    /// index.
    StrayWeights(String),
    /// Weights in a form that this identity does not cover.
    UnsupportedWeights(String),
    /// The file changed while it was read.
    Changed(String),
    /// No digest of the file is cached, and the caller asked not to hash.
    NotHashed(String),
    /// The device or a setting of this process cannot be recorded.
    Process(String),
}

impl fmt::Display for IdentityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::Unreadable { file, why } => format!("cannot read {file}: {why}"),
            Self::Malformed { file, why } => format!("{file} is malformed: {why}"),
            Self::MissingWeights(file) => format!("weight file {file} is missing"),
            Self::StrayWeights(file) => {
                format!("weight file {file} is not part of the declared set")
            }
            Self::UnsupportedWeights(file) => {
                format!("{file} holds weights a precision identity does not cover")
            }
            Self::Changed(file) => format!("{file} changed while it was read"),
            Self::NotHashed(file) => format!(
                "no digest of {file} is cached; `mlxcel tune --show-profile -m <model>` computes it"
            ),
            Self::Process(why) => why.clone(),
        };
        f.write_str(&printable(&text))
    }
}

impl std::error::Error for IdentityError {}

pub(super) fn unreadable(file: &str, error: &io::Error) -> IdentityError {
    IdentityError::Unreadable {
        file: file.to_string(),
        // The kind only: the message of some errors holds the full path.
        why: error.kind().to_string(),
    }
}

/// What to do about a weight file whose digest is not cached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightHashing {
    /// Fail with [`IdentityError::NotHashed`]. For a server start.
    CachedOnly,
    /// Read the whole file. For a tuner and for `--show-profile`.
    HashMissing,
}

/// The checkpoint, by content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointIdentity {
    /// Over the name, length and SHA-256 of every weight file.
    pub weights_sha256: String,
    pub weight_files: u32,
    pub weight_bytes: u64,
    /// Over `config.json`, `hf_quant_config.json`, the shard index and the
    /// Engram token map, each present or absent.
    pub metadata_sha256: String,
}

/// One LoRA adapter, by content. Order matters, so entries hold a list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterIdentity {
    pub sha256: String,
    pub scale: f32,
}

/// An adapter the process loads, as input to an identity.
#[derive(Debug, Clone, PartialEq)]
pub struct AdapterFiles {
    pub path: PathBuf,
    pub scale: f32,
}

/// The binary and the libraries behind the FP4 kernels. A difference here
/// makes an entry stale, not wrong: the same checkpoint and device need a new
/// measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildIdentity {
    pub mlxcel_version: String,
    pub mlx_commit: String,
    /// Over the C++, CUDA, HIP and Metal sources mlxcel builds, so two builds
    /// of one version with different kernels differ.
    pub kernel_sources_sha256: String,
    /// The cuBLASLt loaded at run time, which holds some FP4 kernels; 0
    /// without CUDA.
    pub cublaslt_version: u64,
    /// The FP4 kernels this build has for this device.
    pub fp4_kernels: Vec<String>,
}

/// How the process stores KV. Lossy KV changes the activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvStorage {
    mode: KVCacheMode,
    fp16_last_layer: bool,
}

impl KvStorage {
    /// The storage that `--kv-cache-mode` and the `--kv-bits` family give
    /// together: `batch` wins where it is enabled, as in the scheduler.
    /// `mode` is the one the caches really use, not the one that was asked
    /// for: the server settles FP8 KV only after it has loaded the model.
    #[must_use]
    pub fn resolve(mode: KVCacheMode, batch: &BatchKvQuantConfig) -> Self {
        if batch.is_enabled() {
            Self {
                mode: batch.base_mode(),
                fp16_last_layer: batch.skip_last_layer,
            }
        } else {
            Self {
                mode,
                fp16_last_layer: false,
            }
        }
    }
}

/// What the caller has to say about its process, because this crate cannot
/// see it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessSetup {
    pub kv: KvStorage,
    /// Whether an option changes the model while it is loaded, so that it is
    /// no longer the checkpoint on disk: `--surgery`, or a RoPE override
    /// (`--rope-*`, `--yarn-*`). Such a process has no identity.
    pub changes_model_at_load: bool,
}

impl fmt::Display for KvStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.mode)?;
        if self.fp16_last_layer && self.mode != KVCacheMode::Fp16 {
            f.write_str(", last layer fp16")?;
        }
        Ok(())
    }
}

/// Where and how the process runs FP4.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionIdentity {
    /// `cuda`, `rocm` or `metal`.
    pub backend: String,
    #[serde(deserialize_with = "strict_device")]
    pub device: DeviceSignature,
    /// [`KvStorage`] as text.
    pub kv_cache: String,
    /// The members of [`PRECISION_SETTINGS`] that are set.
    pub settings: BTreeMap<String, String>,
    pub build: BuildIdentity,
}

/// Everything that must be equal for a measured candidate to apply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrecisionIdentity {
    pub checkpoint: CheckpointIdentity,
    pub adapters: Vec<AdapterIdentity>,
    pub execution: ExecutionIdentity,
}

/// [`DeviceSignature`] accepts a missing architecture and unknown fields,
/// which an identity must not.
fn strict_device<'de, D: serde::Deserializer<'de>>(d: D) -> Result<DeviceSignature, D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Strict {
        name: String,
        arch: String,
    }
    let Strict { name, arch } = Strict::deserialize(d)?;
    Ok(DeviceSignature {
        name,
        arch: Some(arch),
    })
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64
        && text
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The names of the fields whose values differ.
macro_rules! differing {
    ($a:expr, $b:expr, $($field:ident),+ $(,)?) => {{
        let mut fields: Vec<&'static str> = Vec::new();
        $(if $a.$field != $b.$field { fields.push(stringify!($field)); })+
        fields
    }};
}

impl BuildIdentity {
    /// The fields that differ from `other`.
    #[must_use]
    pub fn differences(&self, other: &Self) -> Vec<&'static str> {
        differing!(
            self,
            other,
            mlxcel_version,
            mlx_commit,
            kernel_sources_sha256,
            cublaslt_version,
            fp4_kernels,
        )
    }
}

impl ExecutionIdentity {
    /// This process. Call it after everything that sets environment variables
    /// or the MLA latent option at startup.
    pub fn current(setup: &ProcessSetup) -> Result<Self, IdentityError> {
        if setup.changes_model_at_load {
            return Err(IdentityError::Process(
                "an option changes the model while it is loaded".into(),
            ));
        }
        let backend = match gpu_backend_kind() {
            GpuBackendKind::Cuda => "cuda",
            GpuBackendKind::Rocm => "rocm",
            GpuBackendKind::Metal => "metal",
            _ => return Err(IdentityError::Process("no GPU backend is running".into())),
        };
        let device = DeviceSignature::current();
        if device.name.is_empty() || device.arch.as_deref().is_none_or(str::is_empty) {
            return Err(IdentityError::Process(
                "the device does not report its name and architecture".into(),
            ));
        }
        Ok(Self {
            backend: backend.to_string(),
            device,
            kv_cache: setup.kv.to_string(),
            settings: current_settings()?,
            build: BuildIdentity {
                mlxcel_version: crate::autotune::store::mlxcel_version().to_string(),
                mlx_commit: crate::autotune::store::mlx_commit().to_string(),
                kernel_sources_sha256: env!("MLXCEL_KERNEL_SOURCES_SHA256").to_string(),
                cublaslt_version: crate::ffi::cublaslt_version(),
                fp4_kernels: crate::fp4_capability::current_available_variants()
                    .iter()
                    .map(ToString::to_string)
                    .collect(),
            },
        })
    }

    /// The fields other than the build that differ from `other`, with each
    /// differing setting by its own name.
    #[must_use]
    pub fn differences(&self, other: &Self) -> Vec<&'static str> {
        let mut fields = differing!(self, other, backend, device, kv_cache);
        if self.settings != other.settings {
            let known = fields.len();
            fields.extend(
                PRECISION_SETTINGS
                    .iter()
                    .filter(|&&name| self.settings.get(name) != other.settings.get(name)),
            );
            if fields.len() == known {
                fields.push("settings");
            }
        }
        fields
    }
}

/// The members of [`PRECISION_SETTINGS`] this process sets. Empty in a start
/// that sets none.
///
/// Used by: [`ExecutionIdentity::current`], the external prefix key
pub fn current_settings() -> Result<BTreeMap<String, String>, IdentityError> {
    settings_from(|name| {
        if name == MLA_LATENT_QUANT_ENV {
            // A flag can set it too, so record what is in force.
            let option = mla_latent_quant();
            return option.is_explicit().then(|| option.as_str().into());
        }
        std::env::var_os(name)
    })
}

/// The set members of [`PRECISION_SETTINGS`]. `auto` is what an unset FP4
/// mode means, so it is recorded as unset. Every other value is kept as it
/// is written: `1` and `true` count as different, which costs a measurement
/// and never applies a wrong one.
pub(super) fn settings_from(
    read: impl Fn(&str) -> Option<OsString>,
) -> Result<BTreeMap<String, String>, IdentityError> {
    let mut settings = BTreeMap::new();
    for &name in PRECISION_SETTINGS {
        let Some(value) = read(name) else { continue };
        let value = value
            .into_string()
            .ok()
            .filter(|v| v.len() <= MAX_SETTING_BYTES && !v.chars().any(char::is_control))
            .ok_or_else(|| IdentityError::Process(format!("{name} has an unusable value")))?;
        // An empty or misspelled mode selects W4A16, so it stays recorded.
        if name == FP4_MODE_ENV && parse_fp4_mode(Some(value.as_ref())).mode == Fp4Mode::Auto {
            continue;
        }
        settings.insert(name.to_string(), value);
    }
    Ok(settings)
}

impl PrecisionIdentity {
    /// The identity a tuner stores with its result. Read it before measuring
    /// and again before storing, and drop the result when the two differ:
    /// the checkpoint was replaced in between.
    pub fn read(
        model_dir: &Path,
        adapters: &[AdapterFiles],
        setup: &ProcessSetup,
        cache: &DigestCache,
    ) -> Result<Self, IdentityError> {
        Ok(Self {
            checkpoint: CheckpointIdentity::read(model_dir, cache, WeightHashing::HashMissing)?,
            adapters: read_adapters(adapters, cache, WeightHashing::HashMissing)?,
            execution: ExecutionIdentity::current(setup)?,
        })
    }

    /// Whether the two differ in nothing but the build, so that a new
    /// measurement of one replaces the other.
    pub(super) fn same_except_build(&self, other: &Self) -> bool {
        self.checkpoint == other.checkpoint
            && self.adapters == other.adapters
            && self.execution.differences(&other.execution).is_empty()
    }

    pub(super) fn validate(&self) -> Result<(), PrecisionError> {
        let build = &self.execution.build;
        let digests = [
            &self.checkpoint.weights_sha256,
            &self.checkpoint.metadata_sha256,
            &build.kernel_sources_sha256,
        ];
        if !digests.into_iter().all(|d| is_sha256(d))
            || !self.adapters.iter().all(|a| is_sha256(&a.sha256))
        {
            return invalid("an identity digest is not a lowercase SHA-256");
        }
        if self.checkpoint.weight_files == 0 || self.checkpoint.weight_bytes == 0 {
            return invalid("an identity without weights");
        }
        if !self.adapters.iter().all(|a| a.scale.is_finite()) {
            return invalid("an adapter scale is not finite");
        }
        let device = &self.execution.device;
        if [
            self.execution.backend.as_str(),
            device.name.as_str(),
            device.arch.as_deref().unwrap_or(""),
            self.execution.kv_cache.as_str(),
            build.mlxcel_version.as_str(),
            build.mlx_commit.as_str(),
        ]
        .contains(&"")
        {
            return invalid("an identity field is empty");
        }
        if let Some(name) = self
            .execution
            .settings
            .keys()
            .find(|name| !PRECISION_SETTINGS.contains(&name.as_str()))
        {
            return invalid(format!("{name} is not a setting an identity records"));
        }
        Ok(())
    }
}

/// A set of weight files as found on disk, not hashed yet.
#[derive(Debug, Clone, PartialEq, Eq)]
struct WeightSet {
    dir: PathBuf,
    /// By name, sorted.
    files: Vec<(String, FileStamp)>,
}

impl WeightSet {
    fn new(dir: &Path, names: BTreeSet<String>) -> Result<Self, IdentityError> {
        if names.len() > MAX_WEIGHT_FILES {
            return Err(IdentityError::UnsupportedWeights(format!(
                "a set of {} files",
                names.len()
            )));
        }
        let files = names
            .into_iter()
            .map(|name| {
                let stamp = FileStamp::of_path(&dir.join(&name)).map_err(|e| match e.kind() {
                    io::ErrorKind::NotFound => IdentityError::MissingWeights(name.clone()),
                    _ => unreadable(&name, &e),
                })?;
                Ok((name, stamp))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            dir: dir.to_path_buf(),
            files,
        })
    }

    fn sha256(
        &self,
        domain: &str,
        cache: &DigestCache,
        hashing: WeightHashing,
    ) -> Result<String, IdentityError> {
        let mut hash = Sha256::new();
        hash.update(domain.as_bytes());
        hash.update([0]);
        for (name, stamp) in &self.files {
            let digest = hash_file(&self.dir, name, stamp, cache, hashing)?;
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(stamp.len.to_le_bytes());
            hash.update(digest.as_bytes());
        }
        // A file can be replaced after its turn, so look at all of them again.
        for (name, stamp) in &self.files {
            if FileStamp::of_path(&self.dir.join(name)).ok().as_ref() != Some(stamp) {
                return Err(IdentityError::Changed(name.clone()));
            }
        }
        Ok(hex(&hash.finalize()))
    }
}

/// A checkpoint whose cheap parts are known: everything but the weight bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CheckpointFiles {
    pub(super) metadata_sha256: String,
    weights: WeightSet,
}

impl CheckpointFiles {
    pub(super) fn scan(model_dir: &Path) -> Result<Self, IdentityError> {
        let dir =
            std::fs::canonicalize(model_dir).map_err(|e| unreadable("the model directory", &e))?;
        let mut metadata = BTreeMap::new();
        let mut hash = Sha256::new();
        hash.update(b"precision-metadata\0");
        for (name, limit) in METADATA_FILES {
            let text = read_metadata(&dir, name, limit)?;
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update([u8::from(text.is_some())]);
            if let Some(text) = text {
                hash.update((text.len() as u64).to_le_bytes());
                hash.update(text.as_bytes());
                metadata.insert(name, text);
            }
        }
        // The parts used below come from the bytes that were hashed.
        let config = metadata
            .get(CONFIG_FILE)
            .ok_or_else(|| malformed(CONFIG_FILE, "there is none"))?;
        let config = parse_object(CONFIG_FILE, config)?;
        if let Some(text) = metadata.get("hf_quant_config.json") {
            parse_object("hf_quant_config.json", text)?;
        }
        // Without its shipped map an Engram model derives one from the
        // tokenizer, which is then part of the arithmetic.
        if has_engram(&config) && !metadata.contains_key(TOKEN_MAP_FILE) {
            let tokenizer = read_metadata(&dir, TOKENIZER_FILE, MAX_SHARD_INDEX_BYTES)?;
            hash.update(TOKENIZER_FILE.as_bytes());
            hash.update([u8::from(tokenizer.is_some())]);
            hash.update(tokenizer.unwrap_or_default().as_bytes());
        }
        if config.get("ple_storage").is_some_and(|v| !v.is_null())
            || std::fs::symlink_metadata(dir.join(EXTERNAL_TABLE_FILE)).is_ok()
        {
            return Err(IdentityError::UnsupportedWeights(
                EXTERNAL_TABLE_FILE.to_string(),
            ));
        }
        let names = weight_names(&dir, &config, metadata.get(INDEX_FILE).map(String::as_str))?;
        Ok(Self {
            metadata_sha256: hex(&hash.finalize()),
            weights: WeightSet::new(&dir, names)?,
        })
    }

    pub(super) fn weight_files(&self) -> u32 {
        // Bounded by MAX_WEIGHT_FILES.
        self.weights.files.len() as u32
    }

    pub(super) fn weight_bytes(&self) -> u64 {
        self.weights.files.iter().map(|(_, s)| s.len).sum()
    }

    /// Finish the identity, reading the weights where `hashing` allows it.
    pub(super) fn identity(
        &self,
        cache: &DigestCache,
        hashing: WeightHashing,
    ) -> Result<CheckpointIdentity, IdentityError> {
        let weights_sha256 = self.weights.sha256("precision-weights", cache, hashing)?;
        // Nothing may have been added or edited meanwhile, metadata included.
        if Self::scan(&self.weights.dir)? != *self {
            return Err(IdentityError::Changed("the model directory".into()));
        }
        Ok(CheckpointIdentity {
            weights_sha256,
            weight_files: self.weight_files(),
            weight_bytes: self.weight_bytes(),
            metadata_sha256: self.metadata_sha256.clone(),
        })
    }
}

impl CheckpointIdentity {
    /// Identify the checkpoint in `model_dir`. The cost is reading the
    /// metadata files, plus the weights that `cache` has no digest of.
    pub fn read(
        model_dir: &Path,
        cache: &DigestCache,
        hashing: WeightHashing,
    ) -> Result<Self, IdentityError> {
        CheckpointFiles::scan(model_dir)?.identity(cache, hashing)
    }
}

fn has_engram(config: &serde_json::Value) -> bool {
    [Some(config), config.get("text_config")]
        .into_iter()
        .flatten()
        .filter_map(|c| c.get("engram_layer_ids")?.as_array())
        .any(|layers| !layers.is_empty())
}

fn malformed(file: &str, why: impl Into<String>) -> IdentityError {
    IdentityError::Malformed {
        file: file.to_string(),
        why: why.into(),
    }
}

/// The text of a metadata file, or `None` when there is no such entry at all.
/// A dangling link and an unreadable file are errors, because the loader
/// would treat them as an undeclared format.
fn read_metadata(dir: &Path, name: &str, limit: u64) -> Result<Option<String>, IdentityError> {
    let path = dir.join(name);
    match std::fs::symlink_metadata(&path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(unreadable(name, &e)),
        Ok(_) => {}
    }
    std::fs::metadata(&path).map_err(|e| unreadable(name, &e))?;
    read_regular_file_bounded(&path, limit)
        .map(Some)
        // The message starts with the full path.
        .map_err(|_| malformed(name, "it is not readable UTF-8 text within the size limit"))
}

fn parse_object(name: &str, text: &str) -> Result<serde_json::Value, IdentityError> {
    let text = mlxcel_model_spec::config::sanitize_config_json(text);
    let value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| malformed(name, e.to_string()))?;
    if !value.is_object() {
        return Err(malformed(name, "it is not an object"));
    }
    Ok(value)
}

/// The weight files the checkpoint declares, which must be exactly the ones
/// that are there. The loader is more tolerant: it reads files a stale index
/// does not name, so an index alone does not say what would be loaded.
fn weight_names(
    dir: &Path,
    config: &serde_json::Value,
    index: Option<&str>,
) -> Result<BTreeSet<String>, IdentityError> {
    let list = |extensions: &[&str]| -> Result<BTreeSet<String>, IdentityError> {
        Ok(files_with_extensions(dir, extensions)
            .map_err(|e| unreadable("the model directory", &e))?
            .into_iter()
            .collect())
    };
    if let Some(name) = list(&["npz", "gguf"])?.pop_first() {
        return Err(IdentityError::UnsupportedWeights(name));
    }
    let mut on_disk = list(&["safetensors"])?;
    let sidecar = optiq_vision_sidecar_path(config)
        .map_err(|why| malformed(CONFIG_FILE, why))?
        .map(|path| path.to_string_lossy().into_owned());
    if let Some(sidecar) = &sidecar {
        on_disk.remove(sidecar);
    }
    let mut names = match index {
        Some(index) => {
            let (declared, _) =
                extract_shards_and_total_size(index).map_err(|e| malformed(INDEX_FILE, e))?;
            let mut declared: BTreeSet<String> = declared.into_iter().collect();
            if let Some(sidecar) = &sidecar {
                declared.remove(sidecar);
            }
            if let Some(name) = declared
                .iter()
                .find(|name| !mlxcel_model_spec::shard::is_plain_shard_name(name))
            {
                return Err(malformed(
                    INDEX_FILE,
                    format!("{name:?} is not a file name"),
                ));
            }
            if let Some(name) = declared.difference(&on_disk).next() {
                return Err(IdentityError::MissingWeights(name.clone()));
            }
            if let Some(name) = on_disk.difference(&declared).next() {
                return Err(IdentityError::StrayWeights(name.clone()));
            }
            declared
        }
        None => {
            let Some(first) = on_disk.first().cloned() else {
                return Err(IdentityError::MissingWeights("model.safetensors".into()));
            };
            // One shard of many without its index is an incomplete download.
            if is_numbered_shard(&first) {
                return Err(IdentityError::MissingWeights(INDEX_FILE.into()));
            }
            if on_disk.len() > 1 {
                return Err(IdentityError::StrayWeights(
                    on_disk.last().cloned().unwrap_or_default(),
                ));
            }
            on_disk
        }
    };
    names.extend(sidecar);
    Ok(names)
}

/// `<stem>-00001-of-00005.safetensors`.
fn is_numbered_shard(name: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    name.strip_suffix(".safetensors")
        .and_then(|stem| stem.rsplit_once("-of-"))
        .is_some_and(|(head, total)| digits(total) && digits(head.rsplit('-').next().unwrap_or("")))
}

/// The identities of `adapters`, in order.
pub(super) fn read_adapters(
    adapters: &[AdapterFiles],
    cache: &DigestCache,
    hashing: WeightHashing,
) -> Result<Vec<AdapterIdentity>, IdentityError> {
    adapters
        .iter()
        .map(|adapter| {
            if !adapter.scale.is_finite() {
                return Err(IdentityError::Process(
                    "an adapter scale is not finite".into(),
                ));
            }
            let dir = std::fs::canonicalize(&adapter.path)
                .map_err(|e| unreadable("the adapter directory", &e))?;
            let mut names: BTreeSet<String> = files_with_extensions(&dir, &["safetensors"])
                .map_err(|e| unreadable("the adapter directory", &e))?
                .into_iter()
                .collect();
            if names.is_empty() {
                return Err(IdentityError::MissingWeights("adapters.safetensors".into()));
            }
            names.insert("adapter_config.json".into());
            Ok(AdapterIdentity {
                sha256: WeightSet::new(&dir, names)?.sha256("precision-adapter", cache, hashing)?,
                scale: adapter.scale,
            })
        })
        .collect()
}
