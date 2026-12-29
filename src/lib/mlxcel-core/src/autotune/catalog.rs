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

//! Tuning profiles: whole-process knob settings for a (device, model) pair,
//! measured end to end and looked up from a catalog at startup.
//!
//! The tactic cache of [`crate::autotune`] answers per-launch questions (which
//! tile for this shape bucket). Many of the knobs that decide serving speed
//! are not per-launch: the scheduler's prefill chunk and admission window, a
//! kernel's rows threshold, the prefill attention bucket. They are read once
//! from the environment, interact with each other, and can only be judged by
//! serving the model. A [`TuningProfile`] records one set of such values with
//! the device and model it was measured on; `mlxcel tune --serving` writes
//! one, and every `mlxcel` / `mlxcel-server` start looks for a matching one
//! and publishes its values into the environment before any MLX work.
//!
//! ## Where profiles come from (highest priority first)
//!
//! 1. `MLXCEL_TUNING_PROFILE=<file>`: that file only. `off` disables the
//!    catalog entirely.
//! 2. The user's own measurements, `${MLXCEL_CACHE_DIR:-~/.cache/mlxcel}/tuning/*.json`
//!    (what `mlxcel tune --serving` writes on this machine).
//! 3. `MLXCEL_TUNING_CATALOG=<dir>[:<dir>...]`, a shared catalog (a team's
//!    NFS directory, a checked-out catalog repository).
//! 4. `mlxcel-tuning.json` in the model directory, published with the
//!    checkpoint (it arrives with `mlxcel download` like any other repo file).
//! 5. The catalog built into the binary (`tuning-catalog/*.json`).
//!
//! Within one source the most specific match wins (more matched fields).
//!
//! ## What a profile may set
//!
//! Only the knobs in [`KNOBS`], each to one of the values the registry
//! allows. A profile comes from a file the user may not have written (a model
//! repository, a shared directory), so it must not be able to set arbitrary
//! environment variables (`LD_PRELOAD`, a cache path) or arbitrary values.
//! Anything else is reported and skipped. An environment variable the
//! operator set always wins over the profile.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::profile_file::{printable, read_profile_text};

/// Environment variable naming an explicit profile file, or `off`.
pub const TUNING_PROFILE_ENV: &str = "MLXCEL_TUNING_PROFILE";
/// Environment variable listing extra catalog directories (`:`-separated).
pub const TUNING_CATALOG_ENV: &str = "MLXCEL_TUNING_CATALOG";
/// File name of a profile list shipped inside a model directory.
pub const MODEL_DIR_PROFILE_FILE: &str = "mlxcel-tuning.json";
/// Subdirectory of the cache root holding the user's measured profiles.
pub const TUNING_SUBDIR: &str = "tuning";
/// Profile schema version this build reads and writes.
pub const PROFILE_SCHEMA: u32 = 1;

/// Which backends a knob means anything on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnobScope {
    /// Every backend (the scheduler).
    Any,
    /// CUDA builds.
    Cuda,
    /// CUDA compute capability 10.x (B200 / GB200 class).
    CudaSm100,
    /// Apple silicon (the Metal backend).
    Metal,
}

/// One tunable environment knob.
#[derive(Debug, Clone, Copy)]
pub struct Knob {
    pub name: &'static str,
    /// Values `mlxcel tune --serving` tries and a profile may set.
    pub values: &'static [&'static str],
    pub scope: KnobScope,
    /// Only meaningful for checkpoints whose quantization label is this.
    pub quantization: Option<&'static str>,
    /// Only meaningful for checkpoints whose top-level `model_type` is one of
    /// these.
    pub model_types: Option<&'static [&'static str]>,
    /// Whether moving it changes arithmetic (reduction order, split counts),
    /// not only speed. The tuner skips these unless asked.
    pub changes_numerics: bool,
    pub summary: &'static str,
}

/// The knobs a profile may set. Every entry is documented in
/// `docs/environment-variables.md`; the first value of each list is not
/// special (the tuner starts from whatever the process default is).
pub const KNOBS: &[Knob] = &[
    Knob {
        name: "MLXCEL_PREFILL_CHUNK",
        values: &["1024", "2048", "4096"],
        scope: KnobScope::Any,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "uncontended prefill chunk (tokens)",
    },
    Knob {
        name: "MLXCEL_PREFILL_GRANT_INTERVAL",
        values: &["8", "16", "32"],
        scope: KnobScope::Any,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "decode ticks between contended prefill grants",
    },
    Knob {
        name: "MLXCEL_ADMISSION_COALESCE_US",
        values: &["0", "2000", "5000", "10000"],
        scope: KnobScope::Any,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "admission coalescing window (us)",
    },
    Knob {
        name: "MLXCEL_SDPA_PREFILL_BUCKET",
        values: &["0", "64", "128", "256"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "prefill cuDNN SDPA length bucket",
    },
    Knob {
        name: "MLXCEL_SDPA_FOLD_POW2",
        values: &["0", "1"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "folded prefill attention in power-of-two row pieces",
    },
    Knob {
        name: "MLXCEL_HEAD_NORM_ROPE_HPB",
        values: &["1", "2", "4", "8"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "heads per block of the fused head norm + RoPE",
    },
    Knob {
        name: "MLXCEL_GEMMA_NORM_LANE_ROWS",
        values: &["64", "128", "256"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: false,
        summary: "rows from which the fused Gemma norms use the lane layout",
    },
    Knob {
        name: "MLXCEL_QUANT_ROWS_MIN",
        values: &["0", "64", "128", "256"],
        scope: KnobScope::CudaSm100,
        quantization: Some("nvfp4"),
        model_types: None,
        changes_numerics: false,
        summary: "rows from which W4A4 activations quantize one thread per group",
    },
    Knob {
        name: "MLXCEL_PAGED_SPLIT_LPT",
        values: &["8", "16", "32"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: true,
        summary: "paged decode split: tokens per thread",
    },
    Knob {
        name: "MLXCEL_PAGED_RING_NARROW",
        values: &["0", "1"],
        scope: KnobScope::Cuda,
        quantization: None,
        model_types: None,
        changes_numerics: true,
        summary: "narrow tensor-core ring for paged decode",
    },
    Knob {
        name: "MLXCEL_GLIMMER_ROW_INVARIANT",
        values: &["0", "always"],
        scope: KnobScope::Metal,
        quantization: None,
        model_types: Some(&["muse_glimmer"]),
        changes_numerics: true,
        summary: "Muse Glimmer speculative verify kernel (only matters with a drafter)",
    },
];

/// The registry entry for `name`.
#[must_use]
pub fn knob(name: &str) -> Option<&'static Knob> {
    KNOBS.iter().find(|k| k.name == name)
}

/// The device a process runs on, as far as profiles care.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceSignature {
    /// Backend device name ("NVIDIA B200"), empty when unknown.
    pub name: String,
    /// Architecture ("sm_100", an Apple family), when the backend reports one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
}

impl DeviceSignature {
    /// The running process's device.
    #[must_use]
    pub fn current() -> Self {
        let hw = crate::hardware::get_hardware();
        let arch = match crate::cuda_arch::cuda_compute_capability() {
            Some((major, minor)) => Some(format!("sm_{major}{minor}")),
            None => hw.device_architecture.clone(),
        };
        let name = if hw.device_name.is_empty() && hw.is_apple_silicon() {
            format!("{:?}", hw.silicon_gen)
        } else {
            hw.device_name.clone()
        };
        Self { name, arch }
    }

    fn is_sm100(&self) -> bool {
        self.arch.as_deref().is_some_and(|a| a.starts_with("sm_10"))
    }

    fn is_cuda(&self) -> bool {
        self.arch.as_deref().is_some_and(|a| a.starts_with("sm_"))
    }

    /// Apple silicon: [`Self::current`] names it by its generation (`M3`)
    /// and reports no architecture.
    fn is_apple(&self) -> bool {
        let mut chars = self.name.chars();
        self.arch.is_none()
            && chars.next() == Some('M')
            && chars.next().is_some_and(|c| c.is_ascii_digit())
    }
}

/// A checkpoint, as far as profiles care: what decides which kernels run,
/// not where the files are.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSignature {
    pub model_type: String,
    /// `nvfp4`, `mxfp4`, `affine4`, `fp8`, ..., or `none`.
    pub quantization: String,
    pub hidden_size: u64,
    pub num_hidden_layers: u64,
}

impl ModelSignature {
    /// Read the signature from `<model_dir>/config.json`.
    pub fn from_model_dir(model_dir: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
        let text = mlxcel_model_spec::config::sanitize_config_json(&text);
        let config: serde_json::Value = serde_json::from_str(&text).ok()?;
        Some(Self::from_config(&config))
    }

    /// The signature of a parsed `config.json`. Wrapper configs (VLMs) carry
    /// the language model's dimensions under `text_config`.
    #[must_use]
    pub fn from_config(config: &serde_json::Value) -> Self {
        let text = config.get("text_config");
        let field = |name: &str| {
            config
                .get(name)
                .or_else(|| text.and_then(|t| t.get(name)))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
        };
        Self {
            model_type: config
                .get("model_type")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string(),
            quantization: quantization_label(config),
            hidden_size: field("hidden_size"),
            num_hidden_layers: field("num_hidden_layers"),
        }
    }
}

/// A short label for a checkpoint's weight format.
#[must_use]
pub fn quantization_label(config: &serde_json::Value) -> String {
    // MLX checkpoints: {"group_size", "bits", "mode"?}.
    if let Some(q) = config.get("quantization").filter(|q| q.is_object()) {
        if let Some(mode) = q.get("mode").and_then(serde_json::Value::as_str)
            && mode != "affine"
        {
            return mode.to_ascii_lowercase();
        }
        let bits = q
            .get("bits")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        return format!("affine{bits}");
    }
    if let Some(q) = config.get("quantization_config").filter(|q| q.is_object()) {
        let s = |k: &str| q.get(k).and_then(serde_json::Value::as_str);
        if let Some(algo) = s("quant_algo") {
            return algo.to_ascii_lowercase();
        }
        if let Some(format) = s("format") {
            let f = format.to_ascii_lowercase();
            for known in ["nvfp4", "mxfp4", "fp8"] {
                if f.contains(known) {
                    return known.to_string();
                }
            }
        }
        if let Some(method) = s("quant_method") {
            return method.to_ascii_lowercase();
        }
    }
    "none".to_string()
}

/// Which devices a profile applies to. Absent fields match anything.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceMatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
}

/// Which checkpoints a profile applies to. Absent fields match anything.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<u64>,
}

/// The serving load a profile was measured under (informational).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Workload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_len: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_len: Option<u32>,
}

/// What the profile's values measured against the defaults.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    #[serde(default)]
    pub mlxcel_version: String,
    #[serde(default)]
    pub date: String,
    /// Output tokens per second with the profile.
    #[serde(default)]
    pub output_tok_s: f64,
    /// The same with every knob at its default.
    #[serde(default)]
    pub baseline_tok_s: f64,
}

/// Independently validated ROCm serving measurements. A normal serving
/// tune optimizes knobs at a fixed parallelism and cannot issue this record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RocmSlots {
    pub uma: bool,
    pub ctx_size: usize,
    pub kv_unified: bool,
    pub pairs: u32,
    pub greedy_matches: bool,
    pub slab_plan: bool,
    pub prefill_rows: bool,
    pub kv_scatter: bool,
}

/// One tuning profile.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TuningProfile {
    pub schema: u32,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub device: DeviceMatch,
    #[serde(default)]
    pub model: ModelMatch,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<Workload>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
    /// Per-row-bucket launch tactics of the in-tree CUDA kernels
    /// ([`super::kernel_tactics`]), measured by `mlxcel tune --kernels`.
    /// Applied only from a profile that names the device arch it was
    /// measured on.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kernel_tactics: Vec<super::kernel_tactics::KernelTactic>,
    /// Exact HIP matmul cells include the runtime and capability signature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rocm_qmm: Option<super::rocm_qmm::QmmProfile>,
    /// Opt-in eligibility for workload.parallel on a matching ROCm server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rocm_slots: Option<RocmSlots>,
    /// Measured FP4 precision selections, kept as raw JSON so that a corrupt
    /// or newer section leaves the rest of the profile usable. Only
    /// [`super::precision::decode_precision_section`] interprets it, and
    /// [`super::precision::lookup_precision`] finds the entry of a start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<serde_json::Value>,
    /// Sections this build does not know, kept so that a tuner rewriting the
    /// file does not delete what another version put there.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl TuningProfile {
    /// A profile naming this device and checkpoint, with nothing in it yet.
    #[must_use]
    pub fn empty_for(device: &DeviceSignature, model: &ModelSignature) -> Self {
        Self {
            schema: PROFILE_SCHEMA,
            name: format!(
                "{} {} ({})",
                device.name, model.model_type, model.quantization
            ),
            device: DeviceMatch {
                name: Some(device.name.clone()),
                arch: device.arch.clone(),
            },
            model: ModelMatch {
                model_type: Some(model.model_type.clone()),
                quantization: Some(model.quantization.clone()),
                hidden_size: Some(model.hidden_size),
                num_hidden_layers: Some(model.num_hidden_layers),
            },
            ..Self::default()
        }
    }

    /// Whether the profile may be about `model`, on whatever device.
    pub(crate) fn matches_model(&self, model: &ModelSignature) -> bool {
        let own = DeviceSignature {
            name: self.device.name.clone().unwrap_or_default(),
            arch: self.device.arch.clone(),
        };
        self.match_score(&own, model).is_some()
    }

    /// How many fields match, or `None` when one contradicts.
    #[must_use]
    pub fn match_score(&self, device: &DeviceSignature, model: &ModelSignature) -> Option<u32> {
        let mut score = 0;
        let mut check = |ok: Option<bool>| -> Option<()> {
            match ok {
                Some(true) => {
                    score += 1;
                    Some(())
                }
                Some(false) => None,
                None => Some(()),
            }
        };
        check(
            self.device
                .name
                .as_ref()
                .map(|n| n.eq_ignore_ascii_case(&device.name)),
        )?;
        check(
            self.device
                .arch
                .as_ref()
                .map(|a| Some(a) == device.arch.as_ref()),
        )?;
        check(
            self.model
                .model_type
                .as_ref()
                .map(|t| *t == model.model_type),
        )?;
        check(
            self.model
                .quantization
                .as_ref()
                .map(|q| q.eq_ignore_ascii_case(&model.quantization)),
        )?;
        check(self.model.hidden_size.map(|h| h == model.hidden_size))?;
        check(
            self.model
                .num_hidden_layers
                .map(|n| n == model.num_hidden_layers),
        )?;
        Some(score)
    }
}

/// A profile file: one profile or a list (`mlxcel-tuning.json` lists one per
/// device).
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum ProfileFile {
    One(Box<TuningProfile>),
    Many(Vec<TuningProfile>),
}

/// Parse a profile file's text into its profiles, dropping other schemas.
pub fn parse_profiles(text: &str) -> Result<Vec<TuningProfile>, String> {
    let file: ProfileFile = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let all = match file {
        ProfileFile::One(p) => vec![*p],
        ProfileFile::Many(v) => v,
    };
    Ok(all
        .into_iter()
        .filter(|p| p.schema == PROFILE_SCHEMA)
        .collect())
}

/// Where a profile was found, in priority order (lowest value wins).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProfileSource {
    Explicit(PathBuf),
    UserCache(PathBuf),
    SharedCatalog(PathBuf),
    ModelDir(PathBuf),
    BuiltIn(&'static str),
}

impl std::fmt::Display for ProfileSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Explicit(p) => write!(f, "{}", p.display()),
            Self::UserCache(p) => write!(f, "user cache {}", p.display()),
            Self::SharedCatalog(p) => write!(f, "catalog {}", p.display()),
            Self::ModelDir(p) => write!(f, "model directory {}", p.display()),
            Self::BuiltIn(name) => write!(f, "built-in catalog {name}"),
        }
    }
}

pub(crate) fn source_rank(source: &ProfileSource) -> u8 {
    match source {
        ProfileSource::Explicit(_) => 0,
        ProfileSource::UserCache(_) => 1,
        ProfileSource::SharedCatalog(_) => 2,
        ProfileSource::ModelDir(_) => 3,
        ProfileSource::BuiltIn(_) => 4,
    }
}

/// The catalog built into the binary.
pub const BUILTIN_PROFILES: &[(&str, &str)] = &[(
    "b200-gemma4-31b-nvfp4.json",
    include_str!("../../tuning-catalog/b200-gemma4-31b-nvfp4.json"),
)];

/// The user's measured-profile directory.
#[must_use]
pub fn user_profile_dir() -> Option<PathBuf> {
    crate::cache_root().map(|root| root.join(TUNING_SUBDIR))
}

fn json_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    files
}

/// One profile file as found, before anything is selected from it.
#[derive(Debug, Clone)]
pub(crate) struct ProfileFileRead {
    pub(crate) source: ProfileSource,
    pub(crate) profiles: Result<Vec<TuningProfile>, String>,
    /// Set when another user could have written the file. Ordinary knobs are
    /// limited to registered values and ignore it; precision entries do not.
    pub(crate) writable_by: Option<&'static str>,
}

/// Every profile file visible to this process, in priority order, or `None`
/// when the operator turned profiles off.
pub(crate) fn collect_profile_files(model_dir: Option<&Path>) -> Option<Vec<ProfileFileRead>> {
    let read = |path: PathBuf, make: fn(PathBuf) -> ProfileSource| {
        let source = make(path.clone());
        // Only a path the operator typed may be a pipe.
        let any_file = matches!(source, ProfileSource::Explicit(_));
        let (profiles, writable_by) = match read_profile_text(&path, any_file) {
            Ok(read) => (parse_profiles(&read.text), read.writable_by),
            Err(e) => (Err(e.to_string()), None),
        };
        ProfileFileRead {
            source,
            profiles: profiles.map_err(|e| format!("{}: {e}", path.display())),
            writable_by,
        }
    };
    if let Some(value) = std::env::var_os(TUNING_PROFILE_ENV).filter(|v| !v.is_empty()) {
        if value == "off" {
            return None;
        }
        return Some(vec![read(PathBuf::from(value), ProfileSource::Explicit)]);
    }
    let mut files = Vec::new();
    if let Some(dir) = user_profile_dir() {
        for file in json_files(&dir) {
            files.push(read(file, ProfileSource::UserCache));
        }
    }
    if let Some(dirs) = std::env::var_os(TUNING_CATALOG_ENV) {
        for dir in std::env::split_paths(&dirs) {
            for file in json_files(&dir) {
                files.push(read(file, ProfileSource::SharedCatalog));
            }
        }
    }
    if let Some(dir) = model_dir {
        let file = dir.join(MODEL_DIR_PROFILE_FILE);
        if file.is_file() {
            files.push(read(file, ProfileSource::ModelDir));
        }
    }
    files.extend(BUILTIN_PROFILES.iter().map(|(name, text)| ProfileFileRead {
        source: ProfileSource::BuiltIn(name),
        profiles: parse_profiles(text).map_err(|e| format!("built-in {name}: {e}")),
        writable_by: None,
    }));
    Some(files)
}

/// Every profile visible to this process, with its source, plus the files
/// that failed to parse.
#[must_use]
pub fn collect_profiles(
    model_dir: Option<&Path>,
) -> (Vec<(ProfileSource, TuningProfile)>, Vec<String>) {
    let mut found = Vec::new();
    let mut errors = Vec::new();
    for file in collect_profile_files(model_dir).unwrap_or_default() {
        match file.profiles {
            Ok(list) => found.extend(list.into_iter().map(|p| (file.source.clone(), p))),
            Err(e) => errors.push(e),
        }
    }
    (found, errors)
}

/// The profile that applies: the highest-priority source holding a match,
/// and within it the most specific match. A profile matching on nothing (no
/// device or model field at all) never applies.
#[must_use]
pub fn select_profile(
    profiles: Vec<(ProfileSource, TuningProfile)>,
    device: &DeviceSignature,
    model: &ModelSignature,
) -> Option<(ProfileSource, TuningProfile)> {
    profiles
        .into_iter()
        .filter_map(|(source, p)| {
            let score = p.match_score(device, model)?;
            (score > 0).then_some((source_rank(&source), score, source, p))
        })
        .min_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)))
        .map(|(_, _, source, p)| (source, p))
}

/// Why one entry of a profile was not applied.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Skipped {
    /// Not a registered knob.
    Unknown(String),
    /// A value the registry does not allow.
    BadValue(String, String),
    /// The knob does not apply to this device or checkpoint.
    OutOfScope(String),
    /// The operator already set it.
    OperatorSet(String),
}

/// What [`plan_env`] decided for a profile.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvPlan {
    pub set: Vec<(String, String)>,
    pub skipped: Vec<Skipped>,
}

/// Whether `knob` means anything for this device and checkpoint.
#[must_use]
pub fn knob_applies(knob: &Knob, device: &DeviceSignature, model: &ModelSignature) -> bool {
    let scope_ok = match knob.scope {
        KnobScope::Any => true,
        KnobScope::Cuda => device.is_cuda(),
        KnobScope::CudaSm100 => device.is_sm100(),
        KnobScope::Metal => device.is_apple(),
    };
    scope_ok
        && knob
            .quantization
            .is_none_or(|q| q.eq_ignore_ascii_case(&model.quantization))
        && knob
            .model_types
            .is_none_or(|types| types.contains(&model.model_type.as_str()))
}

/// Which of `profile.env` to set, given `is_set` for the current environment.
pub fn plan_env(
    profile: &TuningProfile,
    device: &DeviceSignature,
    model: &ModelSignature,
    is_set: impl Fn(&str) -> bool,
) -> EnvPlan {
    let mut plan = EnvPlan::default();
    for (name, value) in &profile.env {
        let Some(k) = knob(name) else {
            plan.skipped.push(Skipped::Unknown(name.clone()));
            continue;
        };
        if !k.values.contains(&value.as_str()) {
            plan.skipped
                .push(Skipped::BadValue(name.clone(), value.clone()));
        } else if !knob_applies(k, device, model) {
            plan.skipped.push(Skipped::OutOfScope(name.clone()));
        } else if is_set(name) {
            plan.skipped.push(Skipped::OperatorSet(name.clone()));
        } else {
            plan.set.push((name.clone(), value.clone()));
        }
    }
    plan
}

/// Find the profile for this process and publish its values into the
/// environment. Returns one log line per decision. Call once at the top of
/// `main`, before any MLX work or worker thread exists (the knobs are read
/// once, and the environment must not change under other threads).
pub fn apply_tuning_profile(model_dir: Option<&Path>) -> Vec<String> {
    // Names and values come from files others may have written.
    apply_selected_profile(model_dir)
        .iter()
        .map(|line| printable(line))
        .collect()
}

fn apply_selected_profile(model_dir: Option<&Path>) -> Vec<String> {
    // An embedding may initialize a new checkpoint in the same process.
    // Missing, disabled and rejected profiles must also retire prior QMM cells.
    super::rocm_qmm::clear();
    let (profiles, errors) = collect_profiles(model_dir);
    let mut lines: Vec<String> = errors
        .into_iter()
        .map(|e| format!("tuning profile: ignored unreadable {e}"))
        .collect();
    if profiles.is_empty() {
        return lines;
    }
    let device = DeviceSignature::current();
    let model = model_dir
        .and_then(ModelSignature::from_model_dir)
        .unwrap_or_default();
    let Some((source, profile)) = select_profile(profiles, &device, &model) else {
        return lines;
    };
    let plan = plan_env(&profile, &device, &model, |n| std::env::var_os(n).is_some());
    let label = if profile.name.is_empty() {
        "unnamed"
    } else {
        &profile.name
    };
    for (name, value) in &plan.set {
        // SAFETY: called from `main` before any other thread exists (see the
        // function docs), so no thread can be reading the environment.
        unsafe { crate::native_env::set_native_var(name, value) };
    }
    let set: Vec<String> = plan.set.iter().map(|(n, v)| format!("{n}={v}")).collect();
    lines.push(format!(
        "tuning profile '{label}' from {source}: {}",
        if set.is_empty() {
            "nothing to set".to_string()
        } else {
            set.join(" ")
        }
    ));
    for s in plan.skipped {
        lines.push(match s {
            Skipped::Unknown(n) => format!("tuning profile: skipped {n} (not a tunable knob)"),
            Skipped::BadValue(n, v) => {
                format!("tuning profile: skipped {n}={v} (value not allowed)")
            }
            Skipped::OutOfScope(n) => {
                format!("tuning profile: skipped {n} (not for this device/model)")
            }
            Skipped::OperatorSet(n) => format!("tuning profile: kept the operator's {n}"),
        });
    }
    lines.extend(apply_profile_kernel_tactics(&profile));
    if let Some(qmm) = &profile.rocm_qmm {
        let result = if profile.device.arch.is_none() || profile.model.quantization.is_none() {
            Err("profile must name its device architecture and quantization")
        } else {
            qmm.apply(&device, &model)
        };
        lines.push(match result {
            Ok(n) => format!("tuning profile: {n} ROCm QMM tactics set"),
            Err(reason) => format!("tuning profile: skipped ROCm QMM ({reason})"),
        });
    }
    lines
}

/// Apply a selected profile's kernel tactics, returning log lines. A profile
/// that does not name the device arch it was measured on carries no
/// trustworthy launch shapes, so its table is skipped.
pub fn apply_profile_kernel_tactics(profile: &TuningProfile) -> Vec<String> {
    if profile.kernel_tactics.is_empty() {
        return Vec::new();
    }
    if profile.device.arch.is_none() {
        return vec![format!(
            "tuning profile: skipped {} kernel tactics (the profile names no device arch)",
            profile.kernel_tactics.len()
        )];
    }
    let (set, refused) = super::kernel_tactics::apply_kernel_tactics(&profile.kernel_tactics);
    let mut lines = vec![format!("tuning profile: {set} kernel tactics set")];
    lines.extend(
        refused
            .into_iter()
            .map(|r| format!("tuning profile: skipped kernel tactic ({r})")),
    );
    lines
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
mod catalog_tests;
