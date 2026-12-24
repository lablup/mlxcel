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

//! The one check of checkpoint tensor shapes against the config (issue #4272).
//!
//! The loader widens or dequantizes each tensor at the size its safetensors
//! header states, so a header that disagrees with `config.json` would decide
//! how much memory the load takes. [`check_weight_shapes`] compares every
//! language-model tensor with the shape the graph declares for it, from headers
//! alone, before any tensor data is read. The expected shapes come from the
//! emitter's argument declarations
//! ([`graph_weight_shapes`](crate::emitter::graph_weight_shapes)), so a family
//! needs no shape list here.
//!
//! Pure Rust with the header lookup passed in, so the tests run without an IREE
//! distribution. Block-float and affine tensors resolve through the shared
//! [`QuantPlan`](mlxcel_model_spec::quant::QuantPlan), as the loader resolves
//! them.

use std::collections::{BTreeMap, HashMap};

use mlxcel_model_spec::quant::{QuantMode, QuantSpec};

use crate::emitter::{HeaderEntry, MoeConfig, MoeScoring, QuantConfig, resolve_header_tensor};
use crate::weights::{WeightSpec, affine_in_dim};

/// Reads the safetensors dtype name and shape of a checkpoint tensor (stacked
/// from its per-expert sources where the loader stacks them) without its data.
pub(crate) type HeaderLookup<'a> = dyn Fn(&str) -> Result<Option<HeaderEntry>, String> + 'a;

/// Refuse the checkpoint when a tensor's shape differs from what the config
/// implies.
///
/// `expected` is every weight with its logical shape
/// ([`graph_weight_shapes`](crate::emitter::graph_weight_shapes)),
/// `checkpoint_names` maps each spec's tensor name to its name in the
/// checkpoint, and `quant` and `moe` are the config's.
///
/// # Errors
/// Names the tensor, its shape and the implied shape; or why a packed tensor
/// does not resolve to a quantization spec.
pub(crate) fn check_weight_shapes(
    expected: &[(WeightSpec, Vec<usize>)],
    quant: Option<&QuantConfig>,
    moe: Option<&MoeConfig>,
    checkpoint_names: &HashMap<&str, &str>,
    lookup: &HeaderLookup<'_>,
) -> Result<(), String> {
    for (name, wanted) in expected_by_tensor(expected)? {
        let checkpoint = *checkpoint_names
            .get(name)
            .ok_or_else(|| format!("weight {name} was not resolved to a checkpoint tensor"))?;
        let (dtype, stored) =
            lookup(checkpoint)?.ok_or_else(|| format!("checkpoint has no tensor {checkpoint}"))?;
        let packed = if dtype == "U32" {
            Some(PackedTensor::resolve(checkpoint, &stored, quant, lookup)?)
        } else {
            None
        };
        let logical = match &packed {
            Some(packed) => unpacked_shape(checkpoint, &stored, packed.spec)?,
            None => stored.clone(),
        };
        for Wanted { shape, whole } in wanted {
            let got = if whole {
                whole_graph_shape(moe, name, &logical)
            } else {
                logical.clone()
            };
            if got != shape {
                let stored_as = packed.as_ref().map_or_else(String::new, |packed| {
                    format!(" (stored {stored:?} as {}-bit U32)", packed.spec.bits)
                });
                return Err(format!(
                    "checkpoint tensor {checkpoint} has shape {got:?}{stored_as}, config.json \
                     implies {shape:?}"
                ));
            }
        }
        if let Some(packed) = packed {
            packed.check_companions(&logical)?;
        }
    }
    Ok(())
}

/// The f32 size in bytes of every weight in `expected`, saturating.
pub(crate) fn f32_bytes(expected: &[(WeightSpec, Vec<usize>)]) -> u128 {
    expected.iter().fold(0u128, |total, (_, shape)| {
        let bytes = shape
            .iter()
            .fold(4u128, |acc, &dim| acc.saturating_mul(dim as u128));
        total.saturating_add(bytes)
    })
}

/// A shape a checkpoint tensor must have.
#[derive(Debug, PartialEq, Eq)]
struct Wanted {
    shape: Vec<usize>,
    /// Read as [`WeightSpec::Whole`], which the loader uploads with the
    /// [`whole_graph_shape`] rewrites.
    whole: bool,
}

/// Group `expected` by tensor. A tensor read whole keeps one entry per read; the
/// row bands of a fused tensor become the one shape they tile.
fn expected_by_tensor(
    expected: &[(WeightSpec, Vec<usize>)],
) -> Result<BTreeMap<&str, Vec<Wanted>>, String> {
    let mut wanted: BTreeMap<&str, Vec<Wanted>> = BTreeMap::new();
    let mut bands: BTreeMap<&str, Vec<Band<'_>>> = BTreeMap::new();
    for (spec, shape) in expected {
        let name = spec.tensor_name();
        let (axis, start, end) = match spec {
            WeightSpec::Whole(_) | WeightSpec::Proj(_) => {
                wanted.entry(name).or_default().push(Wanted {
                    shape: shape.clone(),
                    whole: matches!(spec, WeightSpec::Whole(_)),
                });
                continue;
            }
            WeightSpec::Rows { start, end, .. }
            | WeightSpec::StoredRows { start, end, .. }
            | WeightSpec::Elements { start, end, .. } => (0, *start, *end),
            WeightSpec::ExpertRows { start, end, .. } => (1, *start, *end),
            WeightSpec::QuantRaw { .. } | WeightSpec::QuantRawRows { .. } => {
                return Err(format!(
                    "weight {name} is a raw packed part; the shape check takes logical shapes"
                ));
            }
        };
        bands.entry(name).or_default().push(Band {
            axis,
            start,
            end,
            shape,
        });
    }
    for (name, bands) in bands {
        wanted.entry(name).or_default().push(Wanted {
            shape: tiled_shape(name, bands)?,
            whole: false,
        });
    }
    Ok(wanted)
}

/// Indices `start..end` of one axis of a fused tensor, and the shape the graph
/// declares for that slice.
struct Band<'a> {
    axis: usize,
    start: usize,
    end: usize,
    shape: &'a [usize],
}

/// The shape of the fused tensor that `bands` tile from 0 without a gap or an
/// overlap.
fn tiled_shape(name: &str, mut bands: Vec<Band<'_>>) -> Result<Vec<usize>, String> {
    bands.sort_by_key(|band| band.start);
    let mut full: Option<Vec<usize>> = None;
    let mut next = 0;
    for band in &bands {
        let declared = band.shape.get(band.axis).copied();
        if band.start != next || band.end <= band.start || declared != Some(band.end - band.start) {
            return Err(format!(
                "weight {name}: the slice {}..{} the graph declares as {:?} does not continue \
                 the tensor at {next}",
                band.start, band.end, band.shape
            ));
        }
        next = band.end;
        let mut shape = band.shape.to_vec();
        shape[band.axis] = 0;
        if full.get_or_insert_with(|| shape.clone()) != &shape {
            return Err(format!(
                "weight {name}: the graph declares its slices with different widths"
            ));
        }
    }
    let axis = bands.first().map_or(0, |band| band.axis);
    let mut shape = full.unwrap_or_default();
    if let Some(dim) = shape.get_mut(axis) {
        *dim = next;
    }
    Ok(shape)
}

/// A packed `U32` weight: its quantization spec and its companions' headers.
struct PackedTensor<'a> {
    prefix: &'a str,
    spec: QuantSpec,
    companions: HashMap<String, HeaderEntry>,
}

impl<'a> PackedTensor<'a> {
    fn resolve(
        checkpoint: &'a str,
        stored: &[usize],
        quant: Option<&QuantConfig>,
        lookup: &HeaderLookup<'_>,
    ) -> Result<Self, String> {
        let quant = quant.ok_or_else(|| {
            format!("weight {checkpoint} is U32 (quantized) but config.json has no `quantization`")
        })?;
        let prefix = checkpoint
            .strip_suffix(".weight")
            .ok_or_else(|| format!("quantized weight {checkpoint} does not end in `.weight`"))?;
        let mut companions = HashMap::new();
        for part in ["scales", "biases", "global_scale"] {
            let name = format!("{prefix}.{part}");
            if let Some(entry) = lookup(&name)? {
                companions.insert(name, entry);
            }
        }
        // The lookup already stacked per-expert companions, so no expert count.
        let spec = resolve_header_tensor(quant.plan(), &companions, prefix, stored, None)?;
        Ok(Self {
            prefix,
            spec,
            companions,
        })
    }

    /// The companions are widened (or restacked) beside the weight, so their
    /// shapes are bounded too. `logical` is the weight's unpacked shape.
    fn check_companions(&self, logical: &[usize]) -> Result<(), String> {
        let mut groups = logical.to_vec();
        if let Some(last) = groups.last_mut() {
            *last = last.checked_div(self.spec.group_size).unwrap_or(0);
        }
        for part in ["scales", "biases"] {
            let name = format!("{}.{part}", self.prefix);
            if let Some((_, got)) = self.companions.get(&name)
                && *got != groups
            {
                return Err(format!(
                    "checkpoint tensor {name} has shape {got:?}, config.json implies {groups:?}"
                ));
            }
        }
        // One value for a dense plane, one per expert for a stacked bank.
        let values = if logical.len() == 3 { logical[0] } else { 1 };
        let name = format!("{}.global_scale", self.prefix);
        if let Some((_, got)) = self.companions.get(&name)
            && got
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                != Some(values)
        {
            return Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies {values} value(s)"
            ));
        }
        Ok(())
    }
}

/// The logical shape of the packed `U32` tensor `name` stored as `stored`: its
/// last axis counts u32 words, unpacked here at `spec`'s width.
pub(crate) fn unpacked_shape(
    name: &str,
    stored: &[usize],
    spec: QuantSpec,
) -> Result<Vec<usize>, String> {
    let mut shape = stored.to_vec();
    let last = shape
        .last_mut()
        .ok_or_else(|| format!("packed tensor {name} is a scalar"))?;
    *last = match spec.mode {
        // The packed in-graph path runs 1-bit planes, which `affine_in_dim`
        // refuses because no load-time decoder reads them.
        QuantMode::Affine if spec.bits == 1 => last
            .checked_mul(32)
            .ok_or_else(|| format!("{name}: packed width {last} overflows"))?,
        QuantMode::Affine => affine_in_dim(*last, spec.bits).map_err(|e| format!("{name}: {e}"))?,
        QuantMode::Mxfp4 | QuantMode::Nvfp4 => last
            .checked_mul(8)
            .ok_or_else(|| format!("{name}: packed width {last} overflows"))?,
        _ => {
            return Err(format!(
                "{name} is {spec}, which the OpenXLA backend does not dequantize"
            ));
        }
    };
    Ok(shape)
}

/// The shape a whole-tensor weight is declared with in the graph. MLX
/// conversions store a Mamba2 depthwise conv as `[C, K, 1]`, while the graph
/// declares torch's `[C, 1, K]` (issue #3338); both are the same row-major
/// bytes, so only the dims change. Falcon-H1 and Jamba name the same conv
/// `mamba.conv1d`, RecurrentGemma `temporal_block.conv_1d` (#3806); their
/// checkpoint checks accept both layouts too. Kimi Linear's short convs are
/// not listed: its graph takes the MLX `[C, K, 1]` layout as stored.
///
/// `moe` is the config's: an ERNIE-4.5-MoE graph declares its correction bias
/// `[1, E]`, and a checkpoint may store it as `[E]` (issue #4245). The
/// sigmoid-routed families declare theirs `[E]`, one of them under the same
/// name.
pub(crate) fn whole_graph_shape(
    moe: Option<&MoeConfig>,
    name: &str,
    shape: &[usize],
) -> Vec<usize> {
    // Qwen3-Next / Qwen3.5 name their gated-delta conv `linear_attn.conv1d`
    // (#4191). The orientation is the shared shape rule the MLX sanitize reads.
    let depthwise_conv = name.ends_with("mixer.conv1d.weight")
        || name.ends_with("mamba.conv1d.weight")
        || name.ends_with("linear_attn.conv1d.weight")
        // LFM2's short conv (issue #4200). The leading `.` keeps Kimi
        // Linear's `q_conv.conv.weight` (declared `[C, K, 1]`) out.
        || name.ends_with(".conv.conv.weight")
        || name.ends_with("temporal_block.conv_1d.weight");
    match shape {
        [channels, kernel, 1]
            if depthwise_conv
                && *kernel > 1
                && mlxcel_model_spec::layout::depthwise_conv_orientation(shape)
                    == Some(mlxcel_model_spec::layout::ConvOrientation::Mlx) =>
        {
            vec![*channels, 1, *kernel]
        }
        [experts]
            if moe.is_some_and(|moe| {
                moe.scoring == MoeScoring::SoftmaxCorrected
                    && name.ends_with(moe.names.correction_bias)
            }) =>
        {
            vec![1, *experts]
        }
        // RWKV7's time-mix shift vectors are `[1, 1, hidden]` in the fla-hub
        // export (issue #3355) while the graph declares a rank-1 `[hidden]`;
        // the rows are the same contiguous bytes.
        [1, 1, width]
            if name.starts_with("model.layers.")
                && name.rsplit_once(".attn.").is_some_and(|(_, t)| {
                    matches!(t, "x_r" | "x_w" | "x_k" | "x_v" | "x_a" | "x_g")
                }) =>
        {
            vec![*width]
        }
        _ => shape.to_vec(),
    }
}

#[cfg(test)]
#[path = "checkpoint_shapes_tests.rs"]
mod tests;
