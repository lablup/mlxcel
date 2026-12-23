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

//! The OpenXLA side of the shared quantization descriptor (issue #4193).
//!
//! `config.json` is read into an [`mlxcel_model_spec::quant::QuantPlan`], the
//! same descriptor and rules the MLX loaders follow, and this module decides
//! which of it the OpenXLA backend can run: MLX affine (dequantized at load or
//! kept packed), MXFP4 (the same, packed for a MoE expert bank only), and NVFP4
//! dequantized at load. Anything else (a
//! Hugging Face `quant_method` such as ModelOpt or fp8, MXFP8, an unknown mode)
//! is refused by name while the config is read, before any weight loads.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use mlxcel_model_spec::quant::{QuantMode, QuantPlan, QuantSpec};
use serde_json::Value;

use super::config::{Config, QuantConfig};

/// The modes the OpenXLA loader dequantizes. MXFP8 has no load-time decoder
/// here yet and is refused.
pub(crate) const XLA_QUANT_MODES: [QuantMode; 3] =
    [QuantMode::Affine, QuantMode::Mxfp4, QuantMode::Nvfp4];

impl QuantConfig {
    /// A uniform MLX affine checkpoint: one `bits` / `group_size` for every
    /// tensor and no overrides.
    #[must_use]
    pub fn affine(bits: usize, group_size: usize) -> Self {
        Self::from_spec_plan(QuantPlan::uniform(QuantSpec::affine(bits, group_size)))
            .expect("a uniform plan has a top-level spec")
    }

    /// Wrap a parsed plan. `None` when the plan has no MLX top-level spec.
    fn from_spec_plan(plan: QuantPlan) -> Option<Self> {
        let top = plan.top()?;
        Some(Self {
            bits: top.bits,
            group_size: top.group_size,
            plan: Arc::new(plan),
        })
    }

    /// The shared per-tensor descriptor.
    #[must_use]
    pub fn plan(&self) -> &QuantPlan {
        &self.plan
    }

    /// The top-level mode (the one the packed in-graph paths would run).
    #[must_use]
    pub fn mode(&self) -> QuantMode {
        self.plan.top().map_or(QuantMode::Affine, |top| top.mode)
    }

    /// Whether the top-level spec is MLX affine. The packed projections and
    /// per-layer table (issues #516, #2889, #4250) implement affine only, so
    /// they read this before keeping anything packed; a per-tensor override that
    /// differs from the top level is caught per tensor by the loader.
    #[must_use]
    pub fn is_affine(&self) -> bool {
        self.mode() == QuantMode::Affine
    }

    /// Whether a MoE expert bank in the top-level mode can stay packed: affine
    /// (issue #3585) or MXFP4 (issue #4249).
    #[must_use]
    pub fn packs_experts(&self) -> bool {
        matches!(self.mode(), QuantMode::Affine | QuantMode::Mxfp4)
    }

    /// The top-level mode, width and group: the spec of every packed tensor
    /// except an expert the loader resolved to its own
    /// ([`Config::packed_expert_spec`]).
    #[must_use]
    pub fn packed_spec(&self) -> QuantSpec {
        QuantSpec {
            mode: self.mode(),
            bits: self.bits,
            group_size: self.group_size,
            global_scale: false,
        }
    }
}

/// Whether the packed in-graph paths can dequantize a tensor of `spec`.
/// `Builder::dequant_affine` splits each u32 word into `32 / bits` lanes, so a
/// width whose values straddle words (3, 5, 6, 7 bits) would emit a mis-shaped
/// graph; the loader dequantizes those at load instead. MXFP4 has its own
/// decoder, which only a MoE expert bank uses.
pub(crate) fn check_packed_spec(spec: QuantSpec) -> Result<(), String> {
    match (spec.mode, spec.bits) {
        (QuantMode::Affine, 1 | 2 | 4 | 8) | (QuantMode::Mxfp4, _) => Ok(()),
        (QuantMode::Affine, bits) => Err(format!(
            "the packed path unpacks whole u32 words, and {bits}-bit values straddle them"
        )),
        (mode, _) => Err(format!("the packed path does not compute {mode}")),
    }
}

/// Whether a tensor packed under `spec` has a `biases` part. The block-float
/// modes have none.
pub(crate) fn packed_spec_biases(spec: QuantSpec) -> bool {
    spec.mode == QuantMode::Affine
}

/// Refuse a quantization the OpenXLA backend cannot load, by name.
fn refuse_unsupported(plan: &QuantPlan) -> Result<(), String> {
    if let Some(method) = plan.external_method() {
        return Err(format!(
            "quantization_config.quant_method {method:?} is not supported on the OpenXLA \
             backend: it loads MLX (mlx-lm) affine, mxfp4 and nvfp4 checkpoints only. Use the \
             MLX backend for this checkpoint, or convert it with mlx-lm"
        ));
    }
    if let Some(mode) = plan
        .declared_modes()
        .into_iter()
        .find(|mode| !XLA_QUANT_MODES.contains(mode))
    {
        return Err(format!(
            "quantization mode {mode} is not supported on the OpenXLA backend (it dequantizes \
             affine, mxfp4 and nvfp4); use the MLX backend for this checkpoint"
        ));
    }
    Ok(())
}

/// Read the quantization `config` declares and refuse what the OpenXLA backend
/// cannot load. `config` is the object the family reader takes its fields
/// from; [`QuantPlan::from_config`] also looks into its `text_config`.
///
/// `Ok(None)` for a floating-point checkpoint.
pub(crate) fn parse_quantization(config: &Value) -> Result<Option<QuantConfig>, String> {
    let Some(plan) = QuantPlan::from_config(config)? else {
        return Ok(None);
    };
    refuse_unsupported(&plan)?;
    Ok(QuantConfig::from_spec_plan(plan))
}

/// [`parse_quantization`] for a reader whose loaders are affine-only (the
/// Gemma3n BF16 carriers and the vision towers): any other mode is refused
/// by name instead of being decoded with the affine formula.
pub(crate) fn parse_affine_quantization(
    config: &Value,
    what: &str,
) -> Result<Option<QuantConfig>, String> {
    let quant = parse_quantization(config)?;
    if let Some(mode) = quant.as_ref().and_then(|q| {
        q.plan()
            .declared_modes()
            .into_iter()
            .find(|m| *m != QuantMode::Affine)
    }) {
        return Err(format!(
            "{what} loads MLX affine weights only; quantization mode {mode} is not supported \
             on the OpenXLA backend"
        ));
    }
    Ok(quant)
}

/// Resolve every packed tensor the loader will read from the checkpoint's
/// safetensors headers, before any weight loads, so an unsupported or
/// inconsistent spec fails while the config is read rather than mid-upload.
///
/// Only the tensors `config`'s weight list names are checked: those are the
/// ones the loader dequantizes, and an unrelated tower (vision, audio) may use
/// its own packing.
pub(crate) fn validate_checkpoint_quantization(
    model_dir: &Path,
    config: &Config,
) -> Result<(), String> {
    let Some(quant) = config.quantization.as_ref() else {
        return Ok(());
    };
    // A config read without its weights (a unit fixture, or a directory being
    // assembled) has nothing to resolve yet; the loader checks again per tensor.
    let Some(header) = checkpoint_header_if_present(model_dir)? else {
        return Ok(());
    };
    // Names resolve as the loader resolves them (#4191): the scheme's wrapper
    // root, a `language_model.` prefix, and a stacked expert bank stored one
    // tensor per expert.
    let root = crate::checkpoint_root::CheckpointRoot::resolve(config.weight_scheme, &|n| {
        header.contains_key(n)
    })
    .unwrap_or(crate::checkpoint_root::CheckpointRoot::IDENTITY);
    let experts = config.moe.as_ref().map(|moe| moe.n_experts);
    let mut seen = std::collections::HashSet::new();
    for spec in crate::weights::weight_specs(config) {
        let canonical = spec.tensor_name();
        if !seen.insert(canonical.to_string()) {
            continue;
        }
        let Some((name, (dtype, shape))) =
            header_checkpoint_tensor(&header, root, canonical, experts)?
        else {
            continue;
        };
        let Some(prefix) = name.strip_suffix(".weight") else {
            continue;
        };
        if dtype != "U32" {
            continue;
        }
        let spec = resolve_header_tensor(quant.plan(), &header, prefix, &shape, experts)?;
        if !XLA_QUANT_MODES.contains(&spec.mode) {
            return Err(format!(
                "{name} is {spec}, which the OpenXLA backend does not dequantize"
            ));
        }
    }
    Ok(())
}

/// The dtype name and shape of every tensor in `files`, from each file's
/// safetensors JSON header alone (the bounded, offset-checked reader the
/// recurrent shape cross-check uses). The one header scan the quantization
/// checks share, so no caller maps and parses whole shards for it.
pub(crate) fn checkpoint_header(
    files: impl IntoIterator<Item = std::path::PathBuf>,
) -> Result<HashMap<String, (String, Vec<usize>)>, String> {
    let mut header = HashMap::new();
    for file in files {
        header.extend(super::recurrent_checkpoint::header_tensors(&file)?);
    }
    Ok(header)
}

/// [`checkpoint_header`] of the checkpoint in `model_dir`, or `None` for a
/// directory without weights (a unit fixture, or one being assembled).
pub(super) fn checkpoint_header_if_present(
    model_dir: &Path,
) -> Result<Option<HashMap<String, HeaderEntry>>, String> {
    if !model_dir.join("model.safetensors").is_file()
        && !model_dir.join("model.safetensors.index.json").is_file()
    {
        return Ok(None);
    }
    let files = super::recurrent_checkpoint::checkpoint_files(model_dir)?;
    checkpoint_header(files).map(Some)
}

/// One tensor's safetensors dtype name and shape, as [`checkpoint_header`]
/// records it.
pub(crate) type HeaderEntry = (String, Vec<usize>);

/// The dtype name and shape of `name` in `header`, or of the `[experts, ...]`
/// bank the loader stacks from its per-expert sources when the checkpoint
/// stores experts one tensor each (#4191). Sources of differing dtype or
/// shape are refused here, as the loader refuses to stack them.
pub(crate) fn header_tensor(
    header: &HashMap<String, (String, Vec<usize>)>,
    name: &str,
    experts: Option<usize>,
) -> Result<Option<(String, Vec<usize>)>, String> {
    if let Some(entry) = header.get(name) {
        return Ok(Some(entry.clone()));
    }
    let Some(sources) =
        mlxcel_model_spec::expert_layout::per_expert_sources(name, experts, &|n| {
            header.contains_key(n)
        })?
    else {
        return Ok(None);
    };
    let (dtype, shape) = &header[&sources[0]];
    if let Some(other) = sources
        .iter()
        .find(|source| header[*source] != header[&sources[0]])
    {
        return Err(format!(
            "{name}: expert tensor {other} differs in dtype or shape from {}; every expert \
             must share one dtype and shape to stack",
            sources[0]
        ));
    }
    let mut stacked = Vec::with_capacity(shape.len() + 1);
    stacked.push(sources.len());
    stacked.extend_from_slice(shape);
    Ok(Some((dtype.clone(), stacked)))
}

/// The checkpoint name and header entry of the expected weight `expected`:
/// rewritten to `root`, then tried as written and under `language_model.`,
/// each directly or restacked across `experts` ([`header_tensor`]).
pub(crate) fn header_checkpoint_tensor(
    header: &HashMap<String, (String, Vec<usize>)>,
    root: crate::checkpoint_root::CheckpointRoot,
    expected: &str,
    experts: Option<usize>,
) -> Result<Option<(String, HeaderEntry)>, String> {
    let rooted = root.name(expected);
    let wrapped = format!("language_model.{rooted}");
    for candidate in [rooted, wrapped] {
        if let Some(entry) = header_tensor(header, &candidate, experts)? {
            return Ok(Some((candidate, entry)));
        }
    }
    Ok(None)
}

/// [`QuantPlan::for_tensor`] for the packed weight `{prefix}.weight` of shape
/// `shape`, with its companion tensors looked up in `header` (restacked across
/// `experts` like the weight, [`header_tensor`]), plus the MLX rule that a
/// `.global_scale` sidecar must be declared by the config.
pub(crate) fn resolve_header_tensor(
    plan: &QuantPlan,
    header: &HashMap<String, (String, Vec<usize>)>,
    prefix: &str,
    shape: &[usize],
    experts: Option<usize>,
) -> Result<QuantSpec, String> {
    let scales = format!("{prefix}.scales");
    let (scales_dtype, scales_shape) = header_tensor(header, &scales, experts)?
        .ok_or_else(|| format!("{prefix}.weight is packed U32 but {scales} is missing"))?;
    let has_biases = header_tensor(header, &format!("{prefix}.biases"), experts)?.is_some();
    let spec = plan.for_tensor(
        &format!("{prefix}.weight"),
        shape,
        &scales_shape,
        &scales_dtype,
        has_biases,
    )?;
    let has_global = header_tensor(header, &format!("{prefix}.global_scale"), experts)?.is_some();
    check_global_scale(prefix, spec, has_global)?;
    Ok(spec)
}

/// A `.global_scale` sidecar and the config's `"global_scale": true` flag must
/// agree, as the MLX loader requires: one without the other means the plane
/// would be decoded off by the scale.
pub(crate) fn check_global_scale(
    prefix: &str,
    spec: QuantSpec,
    tensor_present: bool,
) -> Result<(), String> {
    match (spec.global_scale, tensor_present) {
        (true, false) => Err(format!(
            "{prefix}: config.json declares \"global_scale\": true, but {prefix}.global_scale \
             is missing"
        )),
        (false, true) => Err(format!(
            "{prefix}.global_scale is present, but config.json does not declare \
             \"global_scale\": true for {prefix}"
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
#[path = "quant_plan_tests.rs"]
mod tests;
