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

//! The tensors of a DFlash drafter, checked against its config.
//!
//! The layers are built from whatever shapes a file holds. A shape or a config
//! value the forward cannot use then throws while MLX builds the graph, which
//! ends the process in the middle of a request. Two checks run at load,
//! over one list of the backbone's tensors ([`Backbone`]):
//!
//! - [`DFlashDraftModel::from_weights`] checks every tensor its forward uses
//!   once the layers are built, because only they know the layout a packed
//!   matrix is read in.
//! - [`take_dspark_tensors`] takes the tensors of a self-contained dense DSpark
//!   drafter out of a file, and refuses any other form.
//!
//! Used by: DFlash drafter, ACE-Music drafter

use super::config::DFlashConfig;
use super::layer::DFlashDecoderLayer;
use super::model::DFlashDraftModel;
use crate::ffi::{self, MlxArray};
use crate::layers::{
    QuantizedTensorShapes, RMSNorm, UnifiedEmbedding, UnifiedLinear, validate_quantized_packing,
};
use crate::weights::{WeightMap, take_float_tensor};

/// Most layers a DSpark drafter may declare; the published ones have five. The
/// count sizes lists and caches before a tensor is read.
const MAX_LAYERS: usize = 64;

/// A tensor of the backbone, as the loaded model holds it.
enum Part<'a> {
    Matrix(&'a UnifiedLinear),
    Norm(&'a RMSNorm),
}

/// A tensor's name without `.weight`, its dense shape, and where `Owner` keeps
/// it.
type Entry<Owner> = (&'static str, Vec<i32>, fn(&Owner) -> Part<'_>);

/// The sizes of the tensors every DFlash drafter has.
pub(super) struct Backbone {
    /// Features of a hidden state.
    pub(super) width: i32,
    inner: i32,
    /// What `fc` reads: the hidden states of every tapped layer.
    taps: i32,
    head: i32,
    queries: i32,
    keys: i32,
}

impl Backbone {
    /// # Errors
    ///
    /// Names the field of `config` the forward cannot run with.
    pub(super) fn new(config: &DFlashConfig) -> Result<Self, String> {
        let width = size("hidden_size", Some(config.hidden_size))?;
        let inner = size("intermediate_size", Some(config.intermediate_size))?;
        let taps = size(
            "target_layer_ids",
            config
                .target_layer_ids
                .len()
                .checked_mul(config.hidden_size),
        )?;
        let head = size("head_dim", Some(config.head_dim))?;
        let heads = |what: &str, count: usize| size(what, count.checked_mul(config.head_dim));
        let queries = heads("num_attention_heads", config.num_attention_heads)?;
        let keys = heads("num_key_value_heads", config.num_key_value_heads)?;
        if head % 2 != 0 || queries % keys != 0 {
            return Err(format!(
                "config.json gives {} attention heads, {} key and value heads and head_dim \
                 {head}, which do not divide",
                config.num_attention_heads, config.num_key_value_heads
            ));
        }
        Ok(Self {
            width,
            inner,
            taps,
            head,
            queries,
            keys,
        })
    }

    fn model_entries(&self) -> [Entry<DFlashDraftModel>; 3] {
        let width = self.width;
        [
            ("fc", vec![width, self.taps], |m| Part::Matrix(&m.fc)),
            ("hidden_norm", vec![width], |m| Part::Norm(&m.hidden_norm)),
            ("norm", vec![width], |m| Part::Norm(&m.norm)),
        ]
    }

    fn layer_entries(&self) -> [Entry<DFlashDecoderLayer>; 11] {
        let &Self {
            width,
            inner,
            head,
            queries,
            keys,
            ..
        } = self;
        [
            ("self_attn.q_proj", vec![queries, width], |layer| {
                Part::Matrix(&layer.self_attn.q_proj)
            }),
            ("self_attn.k_proj", vec![keys, width], |layer| {
                Part::Matrix(&layer.self_attn.k_proj)
            }),
            ("self_attn.v_proj", vec![keys, width], |layer| {
                Part::Matrix(&layer.self_attn.v_proj)
            }),
            ("self_attn.o_proj", vec![width, queries], |layer| {
                Part::Matrix(&layer.self_attn.o_proj)
            }),
            ("self_attn.q_norm", vec![head], |layer| {
                Part::Norm(&layer.self_attn.q_norm)
            }),
            ("self_attn.k_norm", vec![head], |layer| {
                Part::Norm(&layer.self_attn.k_norm)
            }),
            ("mlp.gate_proj", vec![inner, width], |layer| {
                Part::Matrix(&layer.mlp.gate_proj)
            }),
            ("mlp.up_proj", vec![inner, width], |layer| {
                Part::Matrix(&layer.mlp.up_proj)
            }),
            ("mlp.down_proj", vec![width, inner], |layer| {
                Part::Matrix(&layer.mlp.down_proj)
            }),
            ("input_layernorm", vec![width], |layer| {
                Part::Norm(&layer.input_layernorm)
            }),
            ("post_attention_layernorm", vec![width], |layer| {
                Part::Norm(&layer.post_attention_layernorm)
            }),
        ]
    }

    /// Check the backbone of `model`.
    ///
    /// # Errors
    ///
    /// Names the tensor the forward cannot use.
    pub(super) fn check(&self, model: &DFlashDraftModel) -> Result<(), String> {
        for (name, shape, part) in self.model_entries() {
            check_part(name, &part(model), &shape)?;
        }
        let entries = self.layer_entries();
        for (index, layer) in model.layers.iter().enumerate() {
            for (name, shape, part) in &entries {
                check_part(&format!("layers.{index}.{name}"), &part(layer), shape)?;
            }
        }
        Ok(())
    }
}

/// `value` as a tensor dimension.
pub(super) fn size(what: &str, value: Option<usize>) -> Result<i32, String> {
    value
        .and_then(|value| i32::try_from(value).ok())
        .filter(|&value| value > 0)
        .ok_or_else(|| format!("config.json gives no usable {what}"))
}

fn check_part(name: &str, part: &Part<'_>, shape: &[i32]) -> Result<(), String> {
    match (part, shape) {
        (Part::Matrix(matrix), &[rows, width]) => check_matrix(name, matrix, Some(rows), width),
        (Part::Matrix(_), _) => Err(format!("{name} is a matrix, not of shape {shape:?}")),
        (Part::Norm(norm), _) => check_dense(&format!("{name}.weight"), &norm.weight, shape),
    }
}

/// Check that the tensor `name` is floating point and of `shape`.
fn check_dense(name: &str, tensor: &MlxArray, shape: &[i32]) -> Result<(), String> {
    let found = ffi::array_shape(tensor);
    if found != shape {
        return Err(wrong_shape(name, &found, shape));
    }
    check_float(name, tensor)
}

/// MLX throws on an activation that is not real floating point, which is what
/// a complex tensor, or integer ones throughout, would make of it.
fn check_float(name: &str, tensor: &MlxArray) -> Result<(), String> {
    let kind = ffi::array_dtype(tensor);
    if crate::dtype::is_float(kind) {
        return Ok(());
    }
    Err(format!(
        "{name} has dtype code {kind}, which is not floating point"
    ))
}

fn wrong_shape(name: &str, found: &[i32], expected: &[i32]) -> String {
    format!("{name} has shape {found:?}, but config.json gives it {expected:?}")
}

/// The features a row of `matrix` reads, whatever its packing.
pub(super) fn matrix_width(matrix: &UnifiedLinear) -> i32 {
    match matrix {
        UnifiedLinear::Regular(dense) => row_width(&dense.weight, None),
        UnifiedLinear::Quantized { weight, .. }
        | UnifiedLinear::HadamardQuantized { weight, .. } => {
            row_width(&weight.weight, Some(weight.bits))
        }
    }
}

/// The features of a row of `table`, whatever its packing.
pub(super) fn table_width(table: &UnifiedEmbedding) -> i32 {
    row_width(table.weight(), table.quantized().map(|packed| packed.bits))
}

/// The length of a row of `weight`, whose words hold elements of `bits`.
fn row_width(weight: &MlxArray, bits: Option<i32>) -> i32 {
    let columns = ffi::array_shape(weight).last().copied().unwrap_or(0);
    bits.map_or(columns, |bits| columns * 32 / bits.max(1))
}

/// Check that `matrix` maps `width` features to `rows`, or to any number of
/// them, and that a bias has one element for each.
///
/// # Errors
///
/// Names the tensor, its shape and the expected one.
pub(super) fn check_matrix(
    name: &str,
    matrix: &UnifiedLinear,
    rows: Option<i32>,
    width: i32,
) -> Result<(), String> {
    let (weight, bias, packed) = match matrix {
        UnifiedLinear::Regular(dense) => (&dense.weight, dense.bias.as_ref(), None),
        UnifiedLinear::Quantized { weight, bias } => (&weight.weight, bias.as_ref(), Some(weight)),
        UnifiedLinear::HadamardQuantized { weight, .. } => (&weight.weight, None, Some(weight)),
    };
    if let Some(scale) = packed.and_then(|packed| packed.global_scale.as_ref()) {
        check_global_scale(name, scale)?;
    }
    let packed = packed.map(|packed| Packed {
        scales: &packed.scales,
        biases: packed.biases.as_deref(),
        group_size: packed.group_size,
        bits: packed.bits,
        mode: &packed.mode,
    });
    let rows = check_weight(name, weight, packed, rows, width)?;
    if let Some(bias) = bias {
        check_dense(&format!("{name}.bias"), bias, &[rows])?;
    }
    Ok(())
}

/// [`check_matrix`] for a table with a row of `width` features for each of any
/// number of tokens.
///
/// # Errors
///
/// As [`check_matrix`].
pub(super) fn check_table(name: &str, table: &UnifiedEmbedding, width: i32) -> Result<(), String> {
    let packed = table.quantized().map(|table| Packed {
        scales: &table.scales,
        biases: table.biases.as_deref(),
        group_size: table.group_size,
        bits: table.bits,
        mode: &table.mode,
    });
    check_weight(name, table.weight(), packed, None, width)?;

    // The lookup picks its kernel by the scales' type and reads the biases as
    // that type too, past their end when they are narrower. A packed product
    // converts both, and so does the lookup of 1-bit rows, so only this one
    // needs them alike.
    if let Some(table) = table.quantized()
        && let Some(biases) = &table.biases
        && table.bits != 1
    {
        let (biases, scales) = (ffi::array_dtype(biases), ffi::array_dtype(&table.scales));
        if biases != scales {
            return Err(format!(
                "{name}.biases has dtype code {biases} and {name}.scales {scales}, but a packed \
                 table is looked up with both of one type"
            ));
        }
    }
    Ok(())
}

/// What a packed weight is read with.
struct Packed<'a> {
    scales: &'a MlxArray,
    biases: Option<&'a MlxArray>,
    group_size: i32,
    bits: i32,
    mode: &'a str,
}

/// Check `{name}.weight`, and return its rows.
fn check_weight(
    name: &str,
    weight: &MlxArray,
    packed: Option<Packed<'_>>,
    rows: Option<i32>,
    width: i32,
) -> Result<i32, String> {
    let shape = ffi::array_shape(weight);
    let dense = packed.is_none();
    let found = match shape[..] {
        [found, columns] if found > 0 && (!dense || columns == width) => Some(found),
        _ => None,
    };
    let Some(found) = found.filter(|found| rows.is_none_or(|rows| rows == *found)) else {
        let rows = rows.map_or_else(|| "any".to_string(), |rows| rows.to_string());
        let packed = if dense { "" } else { " before packing" };
        return Err(format!(
            "{name}.weight has shape {shape:?}, but config.json gives it [{rows}, {width}]{packed}"
        ));
    };
    match packed {
        Some(packed) => packed.check(name, weight, &shape, width)?,
        None => check_float(&format!("{name}.weight"), weight)?,
    }
    Ok(found)
}

impl Packed<'_> {
    /// Check that the packing describes rows of `width` features in a layout
    /// MLX runs.
    fn check(
        &self,
        name: &str,
        weight: &MlxArray,
        shape: &[i32],
        width: i32,
    ) -> Result<(), String> {
        let biases = self.biases.map(ffi::array_shape);
        let shapes = QuantizedTensorShapes {
            weight: shape,
            scales: &ffi::array_shape(self.scales),
            biases: biases.as_deref(),
        };
        validate_quantized_packing(
            name,
            &shapes,
            usize::try_from(width).unwrap_or(0),
            self.group_size,
            self.bits,
            self.mode,
        )?;
        if let Some(biases) = self.biases {
            check_float(&format!("{name}.biases"), biases)?;
        }
        let kind = ffi::array_dtype(weight);
        if kind != crate::dtype::UINT32 {
            return Err(format!(
                "{name}.weight has shape {shape:?} and dtype code {kind}, but a packed weight \
                 is uint32"
            ));
        }
        // The other modes have one layout each, with byte scales. The loaders
        // read it from the shapes, and one that is none of the three with the
        // declared group size and bits, which MLX cannot run.
        let scales = ffi::array_dtype(self.scales);
        let layout = (self.group_size, self.bits);
        let runs = match self.mode {
            "affine" => crate::dtype::is_float(scales),
            "nvfp4" => scales == crate::dtype::UINT8 && layout == (16, 4),
            "mxfp8" => scales == crate::dtype::UINT8 && layout == (32, 8),
            _ => scales == crate::dtype::UINT8 && layout == (32, 4),
        };
        if !runs {
            return Err(format!(
                "{name} is packed as {} with groups of {}, {} bits and scales of dtype code \
                 {scales}, which MLX cannot run",
                self.mode, self.group_size, self.bits
            ));
        }
        Ok(())
    }
}

/// The scale multiplies `[1, length, rows]` activations, so it may have up to
/// three axes.
fn check_global_scale(name: &str, scale: &MlxArray) -> Result<(), String> {
    let shape = ffi::array_shape(scale);
    if shape.len() <= 3 && shape.iter().all(|&length| length == 1) {
        return Ok(());
    }
    Err(format!(
        "{name}.global_scale has shape {shape:?}, but it is a single number"
    ))
}

/// Check that `config` describes a drafter the forward can run, with its own
/// embedding table and full-vocabulary head. Reads no weights.
///
/// # Errors
///
/// Names the field that does not.
pub fn check_dspark_dimensions(config: &DFlashConfig) -> Result<(), String> {
    tensor_shapes(config).map(drop)
}

/// The tensors a DSpark drafter runs, taken out of `weights`. Others, such as
/// the confidence head, are dropped.
///
/// # Errors
///
/// As [`check_dspark_dimensions`], and names the tensor that is missing, not
/// dense floating point, or not of the shape `config` gives it.
pub fn take_dspark_tensors(
    mut weights: WeightMap,
    config: &DFlashConfig,
) -> Result<WeightMap, String> {
    tensor_shapes(config)?
        .into_iter()
        .map(|(name, shape)| {
            let tensor = take_float_tensor(&mut weights, &name, &shape)?;
            Ok((name, tensor))
        })
        .collect()
}

/// The tensors of a self-contained dense DSpark drafter.
fn tensor_shapes(config: &DFlashConfig) -> Result<Vec<(String, Vec<i32>)>, String> {
    let backbone = Backbone::new(config)?;
    let vocabulary = size("vocab_size", Some(config.vocab_size))?;
    let rank = size("markov_rank", Some(config.markov_rank))?;
    if !(1..=MAX_LAYERS).contains(&config.num_hidden_layers) {
        return Err(format!(
            "config.json gives {} layers, not 1 to {MAX_LAYERS}",
            config.num_hidden_layers
        ));
    }
    if config.attention_bias {
        return Err("attention_bias is not supported".to_string());
    }
    if config.has_reduced_draft_vocab() {
        return Err("a reduced draft_vocab_size is not supported".to_string());
    }

    let mut shapes: Vec<(String, Vec<i32>)> = [
        ("embed_tokens", backbone.width),
        ("lm_head", backbone.width),
        ("markov_head.markov_w1", rank),
        ("markov_head.markov_w2", rank),
    ]
    .into_iter()
    .map(|(name, width)| (format!("{name}.weight"), vec![vocabulary, width]))
    .collect();
    for (name, shape, _) in backbone.model_entries() {
        shapes.push((format!("{name}.weight"), shape));
    }
    for layer in 0..config.num_hidden_layers {
        for (name, shape, _) in backbone.layer_entries() {
            shapes.push((format!("layers.{layer}.{name}.weight"), shape));
        }
    }
    Ok(shapes)
}

#[cfg(test)]
#[path = "tensors_tests.rs"]
mod tests;
