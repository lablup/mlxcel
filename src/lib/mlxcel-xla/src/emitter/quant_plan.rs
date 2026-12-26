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
//! kept packed), MXFP4 and NVFP4 (packed for a MoE expert bank only), and
//! MXFP8 in an opted-in stacked expert header. Unsupported declarations (a
//! Hugging Face `quant_method` such as ModelOpt or fp8, MXFP8, an unknown mode)
//! are refused by name while the config is read, before any weight loads.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use mlxcel_model_spec::quant::{QuantMode, QuantPlan, QuantSpec};
use serde_json::Value;

use super::config::{Config, QuantConfig};

/// Allowed config declarations. MXFP8 is supported only in a stacked expert
/// header, not as a checkpoint default or a dense override.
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

    /// Whether the checkpoint can have a packed bank. Affine widths may
    /// differ per tensor, so the loader checks those on the actual bank.
    #[must_use]
    pub fn packs_experts(&self) -> bool {
        self.is_affine() || check_packed_spec(self.packed_spec()).is_ok()
    }

    /// Reader opt-in for an export with a packed-only expert bank whose
    /// block-float formats and NVFP4 sidecars are implicit in its headers.
    #[must_use]
    pub fn with_packed_block_float_experts(mut self) -> Self {
        Arc::make_mut(&mut self.plan).use_header_block_float_experts();
        self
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
            global_scale: self.plan.top().is_some_and(|s| s.global_scale),
        }
    }
}

/// Whether the packed in-graph paths can dequantize a tensor of `spec`.
/// `Builder::dequant_affine` splits each u32 word into `32 / bits` lanes, so a
/// width whose values straddle words (3, 5, 6, 7 bits) would emit a mis-shaped
/// graph; the loader dequantizes those at load instead. Block-float layouts
/// each have one fixed width and group, packed only for a MoE expert bank.
pub(crate) fn check_packed_spec(spec: QuantSpec) -> Result<(), String> {
    if spec.global_scale && spec.mode != QuantMode::Nvfp4 {
        return Err(format!("only nvfp4 supports global_scale, got {spec}"));
    }
    match (spec.mode, spec.bits, spec.group_size) {
        (QuantMode::Affine, 1 | 2 | 4 | 8, 1..) => Ok(()),
        (QuantMode::Affine, _, 0) => Err("zero affine group size".into()),
        (QuantMode::Affine, bits, _) => Err(format!(
            "the packed path unpacks whole u32 words, and {bits}-bit values straddle them"
        )),
        (mode, bits, group) if (group, bits) == QuantSpec::mode_defaults(mode) => Ok(()),
        _ => Err(format!("the packed path does not compute {spec}")),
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
/// Gemma3n BF16 carriers): any other mode is refused by name instead of being
/// decoded with the affine formula.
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
    let Some(probe) = HeaderProbe::open(model_dir, config.weight_scheme)? else {
        return Ok(());
    };
    let experts = config.moe.as_ref().map(|moe| moe.n_experts);
    let mut seen = std::collections::HashSet::new();
    for spec in crate::weights::weight_specs(config) {
        let canonical = spec.tensor_name();
        if !seen.insert(canonical.to_string()) {
            continue;
        }
        let Some((name, (dtype, shape))) = probe.tensor(canonical, experts)? else {
            continue;
        };
        let Some(prefix) = name.strip_suffix(".weight") else {
            continue;
        };
        if dtype != "U32" {
            continue;
        }
        resolve_header_tensor(quant.plan(), &probe.header, prefix, &shape, experts)?;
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

/// A checkpoint's headers with the tensor names resolved as the loader
/// resolves them (#4191): the scheme's wrapper root, a `language_model.`
/// prefix, and a stacked expert bank stored one tensor per expert. Every probe
/// that reads a layout or a packing off the checkpoint asks through it, so
/// none sees a wrapped checkpoint differently from the upload (#4309).
pub(crate) struct HeaderProbe {
    header: HashMap<String, HeaderEntry>,
    root: crate::checkpoint_root::CheckpointRoot,
}

impl HeaderProbe {
    /// The probe over the shards the loader reads
    /// ([`crate::shard_path::checkpoint_shard_files`]), or `None` for a
    /// directory without weights (a unit fixture, or one being assembled).
    /// `scheme` is `None` for a family without wrapper roots.
    pub(crate) fn open(
        model_dir: &Path,
        scheme: impl Into<Option<super::config::WeightScheme>>,
    ) -> Result<Option<Self>, String> {
        let Some(files) = crate::shard_path::checkpoint_shard_files(model_dir)? else {
            return Ok(None);
        };
        let header = checkpoint_header(files)?;
        let root = scheme
            .into()
            .and_then(|scheme| {
                crate::checkpoint_root::CheckpointRoot::resolve(scheme, &|n| header.contains_key(n))
                    .ok()
            })
            .unwrap_or(crate::checkpoint_root::CheckpointRoot::IDENTITY);
        Ok(Some(Self { header, root }))
    }

    /// The checkpoint name and header entry the loader would read the expected
    /// weight `name` from ([`header_checkpoint_tensor`]).
    pub(super) fn tensor(
        &self,
        name: &str,
        experts: Option<usize>,
    ) -> Result<Option<(String, HeaderEntry)>, String> {
        header_checkpoint_tensor(&self.header, self.root, name, experts)
    }

    /// The checkpoint name, spec and last dimension (packed `u32` columns) of
    /// the packed weight `name`, or `None` when it is absent.
    pub(crate) fn packed_tensor(
        &self,
        plan: &QuantPlan,
        name: &str,
        experts: Option<usize>,
    ) -> Result<Option<(String, QuantSpec, usize)>, String> {
        let Some((checkpoint, (_, shape))) = self.tensor(name, experts)? else {
            return Ok(None);
        };
        let Some(prefix) = checkpoint.strip_suffix(".weight") else {
            return Ok(None);
        };
        let spec = resolve_header_tensor(plan, &self.header, prefix, &shape, experts)?;
        let cols = shape.last().copied().unwrap_or(0);
        Ok(Some((checkpoint, spec, cols)))
    }

    /// Whether the loader would find the expected weight `name`.
    pub(super) fn has(&self, name: &str, experts: Option<usize>) -> Result<bool, String> {
        Ok(self.tensor(name, experts)?.is_some())
    }

    /// Run a shared layout rule that takes a plain name test over
    /// [`Self::has`]. A lookup fault (an incomplete per-expert bank) is
    /// returned instead of the rule's answer.
    pub(super) fn apply<T>(
        &self,
        experts: Option<usize>,
        rule: impl FnOnce(&dyn Fn(&str) -> bool) -> T,
    ) -> Result<T, String> {
        let fault = std::cell::RefCell::new(None);
        let answer = rule(&|name| {
            self.has(name, experts).unwrap_or_else(|error| {
                fault.borrow_mut().get_or_insert(error);
                false
            })
        });
        fault.into_inner().map_or(Ok(answer), Err)
    }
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
/// `.global_scale` sidecar must agree with the reader's quantization plan.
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
    let global = header_tensor(header, &format!("{prefix}.global_scale"), experts)?;
    check_tensor_spec(plan, prefix, shape, spec, global)?;
    Ok(spec)
}

/// The quantization block a vision tower inherits from `config.json`, without
/// judging the tower by it: a conversion may leave the whole tower in floating
/// point under a quantized config, at widths no group size divides (#4309).
/// Whether a tensor is packed, and under what spec, is
/// [`vision_tensor_packing`]'s call. A mode the backend cannot load at all is
/// refused here ([`parse_quantization`]); a Hugging Face `quant_method` is
/// refused by the text config, which reads the whole `config.json`.
pub(crate) fn parse_vision_quantization(
    block: Option<&Value>,
) -> Result<Option<QuantConfig>, String> {
    block.map_or(Ok(None), |block| {
        parse_quantization(&serde_json::json!({ "quantization": block }))
    })
}

/// How the vision tensor `name`, of dequantized shape `logical`, is stored:
/// `None` in floating point, or the affine spec it is packed under. The
/// checkpoint header decides, not the top-level config; a packed (`U32`)
/// tensor resolves through [`QuantPlan::for_tensor`], so per-module overrides
/// apply. The vision loaders dequantize 4-bit and 8-bit affine matrices only,
/// and anything else is refused by name.
pub(crate) fn vision_tensor_packing(
    quant: Option<&QuantConfig>,
    header: &HashMap<String, HeaderEntry>,
    name: &str,
    logical: &[usize],
) -> Result<Option<QuantSpec>, String> {
    let (dtype, shape) = header
        .get(name)
        .ok_or_else(|| format!("checkpoint has no vision tensor {name}"))?;
    if dtype != "U32" {
        return Ok(None);
    }
    let quant = quant.ok_or_else(|| {
        format!(
            "{name} is packed U32, but config.json declares no quantization for the vision tower"
        )
    })?;
    let prefix = name
        .strip_suffix(".weight")
        .ok_or_else(|| format!("{name} is packed U32, but only a `.weight` can be quantized"))?;
    let spec = resolve_header_tensor(quant.plan(), header, prefix, shape, None)?;
    if spec.mode != QuantMode::Affine || !matches!(spec.bits, 4 | 8) {
        return Err(format!(
            "{name} is {spec}; the vision loader dequantizes 4-bit and 8-bit affine weights only"
        ));
    }
    let packed = match *logical {
        [out, width] => width
            .checked_mul(spec.bits)
            .filter(|bits| bits.is_multiple_of(32))
            .map(|bits| [out, bits / 32]),
        _ => None,
    };
    if packed.is_none_or(|packed| shape != &packed) {
        return Err(format!(
            "{name} has packed shape {shape:?}, which is not {logical:?} at {spec}"
        ));
    }
    // `for_tensor` checks the scales; the biases it only knows to be present.
    let companion = |part: &str| {
        header
            .get(&format!("{prefix}.{part}"))
            .map(|(_, shape)| shape)
    };
    let (scales, biases) = (companion("scales"), companion("biases"));
    if scales != biases {
        return Err(format!(
            "{name}: {prefix}.scales {scales:?} and {prefix}.biases {biases:?} differ in shape"
        ));
    }
    Ok(Some(spec))
}

/// Check the same sidecar contract at header probe and upload. Reader opt-in
/// is limited to stacked banks; it does not relax dense or vision loads.
pub(crate) fn check_tensor_spec(
    plan: &QuantPlan,
    prefix: &str,
    shape: &[usize],
    spec: QuantSpec,
    global: Option<HeaderEntry>,
) -> Result<(), String> {
    let header_bank = plan.header_block_float_experts() && shape.len() == 3;
    if spec.mode == QuantMode::Mxfp8 && !header_bank {
        return Err(format!(
            "{prefix}.weight is {spec}, which the OpenXLA backend does not dequantize for this reader"
        ));
    }
    let name = format!("{prefix}.global_scale");
    match (spec.global_scale, global) {
        (true, None) if header_bank => Err(format!(
            "{prefix}: nvfp4 requires one scale per expert, but {name} is missing"
        )),
        (true, None) => Err(format!(
            "{prefix}: config.json declares \"global_scale\": true, but {name} is missing"
        )),
        (false, Some(_)) => Err(format!(
            "{name} is present, but config.json does not declare \
             \"global_scale\": true for {prefix}"
        )),
        (true, Some((dtype, dims))) => {
            if dtype != "F32" {
                return Err(format!("{name} is {dtype}, expected F32"));
            }
            let values = if shape.len() == 3 { shape[0] } else { 1 };
            if dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)) != Some(values)
                || (header_bank && dims.first() != Some(&values))
            {
                return Err(format!(
                    "{name} has shape {dims:?}, expected {values} value(s)"
                ));
            }
            Ok(())
        }
        (false, None) => Ok(()),
    }
}

#[cfg(test)]
#[path = "quant_plan_tests.rs"]
mod tests;
