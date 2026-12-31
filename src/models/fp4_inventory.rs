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

//! Which FP4 projections of a checkpoint may run as W4A4 on a device, judged
//! without loading weights (issue #4587).
//!
//! This is the static half of eligibility. It asks the same questions the
//! runtime asks, through the same code: the checkpoint's declarations
//! ([`super::fp4_metadata`]), the activation policy
//! ([`mlxcel_core::fp4_policy::resolve_fp4_plan`] under an explicit W4A4
//! request) and the kernel registry ([`mlxcel_core::fp4_capability::resolve`]).
//! Routed NVFP4 experts run through one fused adapter instead, so they are
//! judged by its conditions: a family that calls it and complete, calibrated
//! layers. It reads the checkpoint's configuration and safetensors headers.
//!
//! It cannot see everything that decides a launch. Other architectures whose
//! layers bypass the shared FP4 paths, a calibration scale with a bad value or
//! a runtime adapter still fall back to W4A16, so only an execution trace
//! proves that a projection ran as W4A4.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::Path;

use mlxcel_core::fp4_capability::{
    self, Fp4BuildCapabilities, Fp4DType, Fp4DeviceCapabilities, Fp4DispatchRequest,
    Fp4KernelVariant, Fp4Layout, Fp4UnavailableReason,
};
use mlxcel_core::fp4_policy::{
    Fp4ActivationScheme, Fp4Format, Fp4Mode, Fp4ModeSetting, Fp4ModeSource, Fp4Operation,
    Fp4PlanReason, Fp4Precision, Fp4Projection, resolve_fp4_plan,
};
use mlxcel_core::weights::{SafetensorsTensorMeta, safetensors_metas_from_dir};
use serde_json::Value;

use super::sanitize::{
    fp4_execution_metadata, is_moe_routing_score_projection, is_routed_expert_plane,
};
use super::switch_layers::family_routes_nvfp4_w4a4;

/// Why a projection stays on W4A16 even when W4A4 is requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Fp4Ineligible {
    /// It scores experts, so changing it would change the routing.
    RoutingScore,
    /// The checkpoint declares static calibration but ships no scale for it.
    MissingCalibration,
    /// The packed plane is not in the declared format.
    PackedLayout,
    /// A token embedding that is only looked up, never multiplied.
    Embedding,
    /// This family's experts do not use the routed NVFP4 kernel.
    UnroutedFamily,
    /// Another projection of the same expert layer cannot run as W4A4, and
    /// the routed NVFP4 kernel needs all of them.
    IncompleteExperts,
    /// The checkpoint's declarations rule it out.
    Policy(Fp4PlanReason),
    /// No usable kernel on this device and build.
    Kernel(Fp4UnavailableReason),
}

impl fmt::Display for Fp4Ineligible {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoutingScore => f.write_str("routing scores always stay on W4A16"),
            Self::MissingCalibration => {
                f.write_str("the declared static activation scale is missing")
            }
            Self::PackedLayout => f.write_str("the packed weight is not in the declared format"),
            Self::Embedding => f.write_str("an embedding lookup has no activations to quantize"),
            Self::UnroutedFamily => f.write_str("this architecture has no routed NVFP4 W4A4 path"),
            Self::IncompleteExperts => {
                f.write_str("another projection of the same expert layer cannot use W4A4")
            }
            Self::Policy(Fp4PlanReason::Excluded) => {
                f.write_str("the checkpoint excludes it from FP4")
            }
            Self::Policy(Fp4PlanReason::Incompatible) => {
                f.write_str("the checkpoint's activation declarations conflict")
            }
            Self::Policy(reason) => write!(f, "FP4 policy: {reason:?}"),
            Self::Kernel(reason) => write!(f, "{reason}"),
        }
    }
}

/// Projections that share a format, an operation and a verdict.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fp4Group {
    pub format: Fp4Format,
    pub operation: Fp4Operation,
    /// The kernel an explicit W4A4 request may use, or why there is none.
    pub verdict: Result<Fp4KernelVariant, Fp4Ineligible>,
    pub projections: usize,
    /// Decoder layers the projections belong to.
    pub layers: BTreeSet<u32>,
}

/// Classify every FP4 projection of the checkpoint in `model_dir`, whose
/// parsed `config.json` is `config`. Empty when nothing is stored as FP4.
///
/// `build` and `device` are the caller's
/// [`Fp4BuildCapabilities::current`] and
/// [`fp4_capability::current_cuda_device`].
pub fn fp4_inventory(
    model_dir: &Path,
    config: &Value,
    build: Fp4BuildCapabilities,
    device: Option<Fp4DeviceCapabilities>,
) -> Result<Vec<Fp4Group>, String> {
    inspect(model_dir, config, build, device, |_| {})
}

fn inspect(
    model_dir: &Path,
    config: &Value,
    build: Fp4BuildCapabilities,
    device: Option<Fp4DeviceCapabilities>,
    visit: impl FnOnce(&[Entry<'_>]),
) -> Result<Vec<Fp4Group>, String> {
    let metadata = fp4_execution_metadata(Some(config), Some(model_dir))?;
    let tensors: BTreeMap<String, SafetensorsTensorMeta> =
        safetensors_metas_from_dir(model_dir, |name| {
            TENSOR_SUFFIXES.iter().any(|s| name.ends_with(s))
        })?
        .into_iter()
        .collect();
    let gemma4 = config
        .get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|t| t.starts_with("gemma4"));
    let routes_nvfp4 = family_routes_nvfp4_w4a4(config);
    let has_head = tensors
        .keys()
        .any(|name| name.starts_with("lm_head.") || name.contains(".lm_head."));

    let mut entries = Vec::new();
    for (name, weight) in &tensors {
        let Some(packed) = PackedPlane::find(name, weight, &tensors) else {
            continue;
        };
        let prefix = packed.prefix;
        let routed = is_routed_expert_plane(prefix);
        let mut operation = if routed {
            Fp4Operation::RoutedMoe
        } else {
            Fp4Operation::Dense
        };
        let mut projection = metadata.projection(prefix, operation)?;
        if metadata.is_empty() {
            // The loaders infer the format of an undeclared plane from its
            // shape and treat it as weight-only.
            projection.weight_format = packed.shape.map(|(format, _)| format);
        }
        let format = match (projection.weight_format, packed.shape) {
            (Some(declared), _) => declared,
            (None, Some((format, _))) => format,
            // Another quantization, such as affine.
            (None, None) => continue,
        };
        let static_experts = routed && format == Fp4Format::NvFp4;
        if static_experts
            && packed.input_scale
            && projection.activation == Fp4ActivationScheme::WeightOnly
        {
            // An explicit W4A4 request also uses calibration that the
            // checkpoint ships without declaring it.
            projection.activation = Fp4ActivationScheme::Static(format);
        }
        let verdict = match packed.shape {
            _ if is_moe_routing_score_projection(prefix) => Err(Fp4Ineligible::RoutingScore),
            // Tied embeddings double as the output head.
            _ if has_head && prefix.ends_with("embed_tokens") => Err(Fp4Ineligible::Embedding),
            Some((actual, dims)) if projection.weight_format == Some(actual) => {
                let plane = Plane {
                    dims,
                    calibrated: packed.input_scale || packed.input_global_scale,
                };
                let verdict = plane.judge(projection, build, device);
                // Gemma 4's MLP is the one dense block with a gated kernel.
                if gemma4 && !routed && verdict.is_err() && is_mlp_projection(prefix) {
                    operation = Fp4Operation::GatedMlp;
                    let gated = Fp4Projection {
                        operation,
                        ..projection
                    };
                    plane.judge(gated, build, device)
                } else if static_experts && !routes_nvfp4 {
                    verdict.and(Err(Fp4Ineligible::UnroutedFamily))
                } else {
                    verdict
                }
            }
            _ => Err(Fp4Ineligible::PackedLayout),
        };
        let experts = match weight.shape.as_deref() {
            Some([n, _, _]) => u32::try_from(*n).ok(),
            Some([_, _]) => Some(1),
            _ => None,
        };
        let verdict = if routed
            && metadata.excludes_bank(
                prefix,
                experts.and_then(|n| i32::try_from(n).ok()).unwrap_or(0),
            ) {
            Err(Fp4Ineligible::Policy(Fp4PlanReason::Excluded))
        } else {
            verdict
        };
        entries.push(Entry {
            dims: packed.shape.map(|(_, dims)| dims),
            experts,
            prefix,
            format,
            operation,
            verdict,
        });
    }
    decline_incomplete_experts(&mut entries);
    visit(&entries);
    Ok(group(&entries))
}

struct Entry<'a> {
    dims: Option<(u32, u32)>,
    experts: Option<u32>,
    prefix: &'a str,
    format: Fp4Format,
    operation: Fp4Operation,
    verdict: Result<Fp4KernelVariant, Fp4Ineligible>,
}

/// The routed NVFP4 adapter takes a layer's gate, up and down experts
/// together, so one unusable plane leaves the whole layer on W4A16.
fn decline_incomplete_experts(entries: &mut [Entry<'_>]) {
    let routed =
        |e: &Entry<'_>| e.operation == Fp4Operation::RoutedMoe && e.format == Fp4Format::NvFp4;
    // Usable planes of each projection, and whether every plane is usable.
    let mut layers: HashMap<&str, (BTreeMap<&str, usize>, bool)> = HashMap::new();
    for e in entries.iter().filter(|e| routed(e)) {
        let (root, leaf) = expert_root(e.prefix);
        let (leaves, usable) = layers
            .entry(root)
            .or_insert_with(|| (BTreeMap::new(), true));
        *leaves.entry(leaf).or_default() += 1;
        *usable &= e.verdict.is_ok();
    }
    for e in entries.iter_mut() {
        if !routed(e) || e.verdict.is_err() {
            continue;
        }
        let (leaves, usable) = &layers[expert_root(e.prefix).0];
        let mut counts = leaves.values();
        let first = counts.next();
        let complete = leaves.len() == 3 && counts.all(|n| Some(n) == first);
        if !usable || !complete {
            e.verdict = Err(Fp4Ineligible::IncompleteExperts);
        }
    }
}

/// `layers.3.mlp.experts` and `up_proj` for both
/// `layers.3.mlp.experts.7.up_proj` and `layers.3.mlp.experts.up_proj`.
fn expert_root(prefix: &str) -> (&str, &str) {
    let (parent, leaf) = prefix.rsplit_once('.').unwrap_or(("", prefix));
    match parent.rsplit_once('.') {
        Some((root, expert)) if expert.bytes().all(|b| b.is_ascii_digit()) => (root, leaf),
        _ => (parent, leaf),
    }
}

fn group(entries: &[Entry<'_>]) -> Vec<Fp4Group> {
    let mut groups: BTreeMap<(&str, &str, String), Fp4Group> = BTreeMap::new();
    for e in entries {
        let key = (
            e.format.as_str(),
            e.operation.as_str(),
            match e.verdict {
                Ok(kernel) => format!("+{kernel}"),
                Err(why) => format!("-{why}"),
            },
        );
        let group = groups.entry(key).or_insert_with(|| Fp4Group {
            format: e.format,
            operation: e.operation,
            verdict: e.verdict,
            projections: 0,
            layers: BTreeSet::new(),
        });
        group.projections += 1;
        group.layers.extend(layer_index(e.prefix));
    }
    groups.into_values().collect()
}

/// Tensors that identify a packed plane, its scales or its calibration.
const TENSOR_SUFFIXES: [&str; 6] = [
    ".weight",
    ".weight_packed",
    ".weight_scale",
    ".scales",
    ".input_scale",
    ".input_global_scale",
];

/// A quantized weight, as far as its headers describe it.
struct PackedPlane<'a> {
    prefix: &'a str,
    /// The FP4 format it is packed in and its `(output, reduction)` features.
    shape: Option<(Fp4Format, (u32, u32))>,
    input_scale: bool,
    /// compressed-tensors calibration, which the loader inverts into
    /// `input_scale`.
    input_global_scale: bool,
}

impl<'a> PackedPlane<'a> {
    fn find(
        name: &'a str,
        weight: &SafetensorsTensorMeta,
        tensors: &BTreeMap<String, SafetensorsTensorMeta>,
    ) -> Option<Self> {
        let packed = name.strip_suffix(".weight_packed");
        let prefix = packed.or_else(|| name.strip_suffix(".weight"))?;
        let has = |suffix: &str| tensors.get(&format!("{prefix}{suffix}"));
        let vendor = has(".weight_scale");
        let scales = vendor.or_else(|| has(".scales"))?;
        // MLX block scales are bytes. Floating-point `.scales` are affine.
        let block_scales = vendor.is_some() || scales.dtype.as_deref() == Some("U8");
        Some(Self {
            prefix,
            shape: plane_dims(weight, scales).filter(|_| block_scales),
            input_scale: has(".input_scale").is_some(),
            input_global_scale: packed.is_some() && has(".input_global_scale").is_some(),
        })
    }
}

/// The format a plane is packed in and its `(output, reduction)` features.
fn plane_dims(
    weight: &SafetensorsTensorMeta,
    scales: &SafetensorsTensorMeta,
) -> Option<(Fp4Format, (u32, u32))> {
    let shape = weight.shape.as_deref()?;
    let [.., output, packed] = *shape else {
        return None;
    };
    // MLX packs eight values to a u32 word; vendor exports use bytes.
    let words = match weight.dtype.as_deref()? {
        "U32" => packed,
        "U8" if packed.is_multiple_of(4) => packed / 4,
        _ => return None,
    };
    let groups = *scales.shape.as_ref()?.last()?;
    let (mode, _, _) = mlxcel_model_spec::quant::block_float_layout(
        true,
        &[i32::try_from(words).ok()?],
        &[i32::try_from(groups).ok()?],
    )?;
    let format = match mode {
        "nvfp4" => Fp4Format::NvFp4,
        "mxfp4" => Fp4Format::MxFp4,
        _ => return None,
    };
    let reduction = u32::try_from(words.checked_mul(8)?).ok()?;
    Some((format, (u32::try_from(output).ok()?, reduction)))
}

struct Plane {
    dims: (u32, u32),
    calibrated: bool,
}

impl Plane {
    fn judge(
        &self,
        projection: Fp4Projection,
        build: Fp4BuildCapabilities,
        device: Option<Fp4DeviceCapabilities>,
    ) -> Result<Fp4KernelVariant, Fp4Ineligible> {
        let Some(format) = projection.weight_format else {
            return Err(Fp4Ineligible::PackedLayout);
        };
        // An explicit request quantizes a weight-only plane's activations in
        // the weight's format, as `resolve_fp4_plan` does.
        let activation = match projection.activation {
            Fp4ActivationScheme::WeightOnly => Fp4ActivationScheme::Dynamic(format),
            declared => declared,
        };
        let kernel = fp4_capability::resolve(
            Fp4DispatchRequest {
                format,
                activation,
                operation: projection.operation,
                dtype: Fp4DType::Bfloat16,
                layout: match projection.operation {
                    Fp4Operation::GatedMlp => Fp4Layout::StackedGateUp,
                    Fp4Operation::RoutedMoe => Fp4Layout::ExpertMajor,
                    _ => Fp4Layout::RowMajorTransposedWeight,
                },
                rows: 1,
                output_features: self.dims.0,
                reduction_features: self.dims.1,
                workspace_available: true,
                capture_required: false,
            },
            build,
            device,
        );
        let capabilities: Vec<_> = kernel.iter().map(|k| k.policy_capability()).collect();
        let plan = resolve_fp4_plan(
            Fp4ModeSetting {
                mode: Fp4Mode::W4a4,
                source: Fp4ModeSource::Environment,
            },
            projection,
            &capabilities,
        );
        match (plan.precision, kernel) {
            (Fp4Precision::W4a4, Ok(_))
                if matches!(projection.activation, Fp4ActivationScheme::Static(_))
                    && !self.calibrated =>
            {
                Err(Fp4Ineligible::MissingCalibration)
            }
            (Fp4Precision::W4a4, Ok(kernel)) => Ok(kernel.variant),
            (_, Err(why)) if plan.reason == Fp4PlanReason::KernelUnavailable => {
                Err(Fp4Ineligible::Kernel(why))
            }
            _ => Err(Fp4Ineligible::Policy(plan.reason)),
        }
    }
}

fn is_mlp_projection(prefix: &str) -> bool {
    prefix.rsplit_once('.').is_some_and(|(parent, leaf)| {
        parent.ends_with(".mlp") && matches!(leaf, "gate_proj" | "up_proj" | "down_proj")
    })
}

/// The decoder layer of `prefix`. Draft heads and the towers of other
/// modalities number their own layers and are left out.
fn layer_index(prefix: &str) -> Option<u32> {
    let (path, rest) = prefix.split_once("layers.")?;
    let other = ["mtp", "vision", "visual", "audio"];
    if other.iter().any(|tower| path.contains(tower)) {
        return None;
    }
    rest.split('.').next()?.parse().ok()
}

#[cfg(test)]
#[path = "fp4_inventory_tests.rs"]
mod tests;

#[path = "fp4_probe_shapes.rs"]
mod probe_shapes;
pub use probe_shapes::{Fp4ProbeShape, fp4_probe_shapes};
