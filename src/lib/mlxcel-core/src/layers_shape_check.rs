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

//! Checks of a loaded layer's shape against the shape `config.json` implies.
//!
//! The loaders in [`super`] verify that a module's own tensors agree with each
//! other, but they never learn which size the config expects. A projection of
//! another width then loads, and the first forward ends the process: MLX
//! throws on the shape, and the throw crosses the cxx bridge as an uncatchable
//! abort. An embedding table with too few rows does not even throw, because a
//! lookup does not range-check its ids. A model constructor knows the config,
//! so it calls these checks and turns both cases into load errors.
//!
//! All widths are logical: a packed plane is compared at the width it
//! dequantizes to, not at the width it is stored in.

use super::{
    FusedQKVLinear, QkvProjection, UnifiedEmbedding, UnifiedLinear,
    check_packed_width_against_scales, check_scales_leading_axes, logical_widths,
    reject_packed_bitlinear_as_dense,
};
use crate::{MlxArray, ffi, weights::WeightMap};

/// How a packed plane is stored, for the message of a refused shape.
struct Packing<'a> {
    stored: &'a [i32],
    bits: i32,
    group_size: i32,
}

fn shape_error(
    label: &str,
    expected: &[usize],
    found: &[i32],
    packing: Option<&Packing<'_>>,
) -> String {
    let packing = packing.map_or_else(String::new, |p| {
        format!(
            " (stored as {:?} at {} bits, group size {})",
            p.stored, p.bits, p.group_size
        )
    });
    format!(
        "{label}: config.json implies the shape {expected:?}, but the checkpoint has \
         {found:?}{packing}"
    )
}

fn same_shape(found: &[i32], expected: &[usize]) -> bool {
    found.len() == expected.len()
        && found
            .iter()
            .zip(expected)
            .all(|(&found, &expected)| usize::try_from(found) == Ok(expected))
}

/// Refuse a linear bias that cannot be added to an output of `out_features`.
fn check_linear_bias(
    label: &str,
    bias: Option<&MlxArray>,
    out_features: usize,
) -> Result<(), String> {
    let Some(bias) = bias else { return Ok(()) };
    let shape = ffi::array_shape(bias);
    // A bias broadcasts to `[batch, positions, out]`, so one element or leading
    // axes of 1 compute correctly. A fourth axis would change the output's rank.
    if let Some((&last, leading)) = shape.split_last()
        && shape.len() <= 3
        && leading.iter().all(|&axis| axis == 1)
        && (last == 1 || usize::try_from(last) == Ok(out_features))
    {
        return Ok(());
    }
    if shape.is_empty() {
        return Ok(());
    }
    Err(shape_error(
        &format!("{label}.bias"),
        &[out_features],
        &shape,
        None,
    ))
}

impl UnifiedLinear {
    /// The `(in_features, out_features)` this layer computes with: the axes of
    /// a dense weight, and for a packed one its rows and the input width it
    /// dequantizes to.
    ///
    /// Used by: [`Self::check_shape`], [`Self::from_weights_with_input_width`],
    ///          [`FusedQKVLinear::from_weights_separate_with_width`], the SwiGLU check in
    ///          `models::projection_shapes`, the Mixtral router
    #[must_use]
    pub fn logical_widths(&self) -> (i32, i32) {
        match self {
            Self::Quantized { weight, .. } | Self::HadamardQuantized { weight, .. } => {
                logical_widths(
                    &ffi::array_shape(&weight.weight),
                    Some((&ffi::array_shape(&weight.scales), weight.group_size)),
                )
            }
            Self::Regular(linear) => logical_widths(&ffi::array_shape(&linear.weight), None),
        }
    }

    /// Check the layer against the input and output widths the config implies
    /// (issue #4451). `label` is the tensor prefix; the error names
    /// `{label}.weight`, the expected shape and the found one.
    ///
    /// Compares logical widths, so a packed plane passes at any layout that
    /// dequantizes to the expected shape. A bias must fit the output width.
    ///
    /// Used by: Llama3 (and Mistral, Qwen2, which share it), Qwen3, Gemma3,
    ///          Mixtral and Granite projections, the GraniteMoe router, and the
    ///          families that build those attention or MLP blocks
    pub fn check_shape(
        &self,
        label: &str,
        in_features: usize,
        out_features: usize,
    ) -> Result<(), String> {
        let (weight, packing, bias) = match self {
            Self::Quantized { weight, bias } => (
                &weight.weight,
                Some((weight.bits, weight.group_size)),
                bias.as_ref(),
            ),
            Self::HadamardQuantized { weight, .. } => {
                (&weight.weight, Some((weight.bits, weight.group_size)), None)
            }
            Self::Regular(linear) => (&linear.weight, None, linear.bias.as_ref()),
        };
        let stored = ffi::array_shape(weight);
        let (found_in, found_out) = self.logical_widths();
        let expected = [out_features, in_features];
        if stored.len() != 2 || !same_shape(&[found_out, found_in], &expected) {
            let packing = packing.map(|(bits, group_size)| Packing {
                stored: &stored,
                bits,
                group_size,
            });
            let logical = [found_out, found_in];
            let found = if stored.len() == 2 {
                &logical[..]
            } else {
                &stored[..]
            };
            return Err(shape_error(
                &format!("{label}.weight"),
                &expected,
                found,
                packing.as_ref(),
            ));
        }
        // The logical width comes from the scales; this compares the packed
        // weight with them, as MLX does at the first forward.
        self.check_input_width(label, in_features)?;
        check_linear_bias(label, bias.map(|bias| &**bias), out_features)
    }

    /// [`Self::from_weights`], then [`Self::check_shape`].
    ///
    /// Used by: Llama3, Qwen3, Gemma3 (`o_proj`), Mixtral (attention)
    pub fn from_weights_with_shape(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self, String> {
        let layer = Self::from_weights(weights, prefix, group_size, bits)?;
        layer.check_shape(prefix, in_features, out_features)?;
        Ok(layer)
    }

    /// [`Self::from_weights`] for a layer whose row count the config does not
    /// fix: an LM head may be padded, and one with fewer rows than
    /// `vocab_size` computes correctly. Everything else of the shape is
    /// checked: two axes, at least one row, the input width, and a bias that
    /// fits the layer's own rows.
    ///
    /// Used by: the LM heads (tied and untied) of Llama3, Qwen3, Gemma3,
    ///          Mixtral, Arcee, Nanbeige, Mllama, Granite, GraniteMoe and the
    ///          pipeline stage executors, and the Mixtral router
    pub fn from_weights_with_input_width(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        in_features: usize,
    ) -> Result<Self, String> {
        let layer = Self::from_weights(weights, prefix, group_size, bits)?;
        let (_, rows) = layer.logical_widths();
        // At least one row is required; a rank other than 2 fails the check.
        let rows = usize::try_from(rows).unwrap_or(0).max(1);
        layer.check_shape(prefix, in_features, rows)?;
        Ok(layer)
    }
}

impl UnifiedEmbedding {
    /// Check the table against the config's `vocab_size` and embedding width
    /// (issue #4451). `label` is the tensor prefix.
    ///
    /// `vocab_size` 0 stands for an undeclared size, and then any table with a
    /// row passes. Fewer rows than `vocab_size` are refused: a lookup does not range-check
    /// its ids, so a token past the last row reads other memory and the output
    /// is garbage. More rows are a padded vocabulary and pass. The row count is
    /// the first axis of a dense and of a packed table alike.
    ///
    /// Used by: Llama3 (and Mistral, Qwen2), Qwen3, Gemma3, Mixtral and their
    ///          pipeline stage executors, Arcee, Nanbeige, Mllama, Granite,
    ///          GraniteMoe, the headless Llama and the Gemma 3 embedding model
    pub fn check_shape(&self, label: &str, vocab_size: usize, width: usize) -> Result<(), String> {
        let (weight, packed) = match self {
            Self::Quantized(table) | Self::HadamardQuantized { table, .. } => {
                (&table.weight, Some(table))
            }
            Self::Regular(table) => (&table.weight, None),
        };
        let stored = ffi::array_shape(weight);
        let scales = packed.map(|table| ffi::array_shape(&table.scales));
        let (found_width, rows) = logical_widths(
            &stored,
            scales.as_deref().zip(packed.map(|table| table.group_size)),
        );
        if stored.len() != 2 || usize::try_from(found_width) != Ok(width) {
            let packing = packed.map(|table| Packing {
                stored: &stored,
                bits: table.bits,
                group_size: table.group_size,
            });
            let logical = [rows, found_width];
            let found = if stored.len() == 2 {
                &logical[..]
            } else {
                &stored[..]
            };
            let rows = usize::try_from(rows).unwrap_or(0);
            let expected_rows = if vocab_size == 0 { rows } else { vocab_size };
            return Err(shape_error(
                &format!("{label}.weight"),
                &[expected_rows, width],
                found,
                packing.as_ref(),
            ));
        }
        if rows == 0 {
            return Err(format!("{label}.weight: the embedding table has no rows"));
        }
        if usize::try_from(rows).unwrap_or(0) < vocab_size {
            return Err(format!(
                "{label}.weight: the embedding table has {rows} rows, but config.json declares \
                 vocab_size {vocab_size}; a token id past the last row would read outside the table"
            ));
        }
        if let (Some(table), Some(scales)) = (packed, scales.as_deref()) {
            check_packed_width_against_scales(
                label,
                &stored,
                scales,
                table.group_size,
                table.bits,
            )?;
        }
        Ok(())
    }

    /// [`Self::from_weights`], then [`Self::check_shape`].
    ///
    /// Used by: Llama3 (and Mistral, Qwen2), Qwen3, Gemma3, Mixtral and their
    ///          pipeline stage executors, Arcee, Nanbeige, Mllama, Granite,
    ///          GraniteMoe, the headless Llama and the Gemma 3 embedding model
    pub fn from_weights_with_shape(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        vocab_size: usize,
        width: usize,
    ) -> Result<Self, String> {
        let table = Self::from_weights(weights, prefix, group_size, bits)?;
        table.check_shape(prefix, vocab_size, width)?;
        Ok(table)
    }
}

impl FusedQKVLinear {
    /// [`Self::from_weights_separate`] for an attention whose input width is
    /// `hidden_size`, refusing a q/k/v plane of another shape (issue #4451).
    ///
    /// The rows are checked before the planes are concatenated. Afterwards a
    /// short plane cannot be told from its neighbor, and planes of different
    /// input widths make the concatenation itself abort the process.
    ///
    /// Used by: Llama3 (and Mistral, Qwen2), Qwen3, Gemma3
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_separate_with_width(
        weights: &WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        n_heads: i32,
        n_kv_heads: i32,
        head_dim: i32,
        hidden_size: usize,
    ) -> Result<Self, String> {
        check_head_geometry(prefix, n_heads, n_kv_heads, head_dim)?;
        let rows = |heads: i32| {
            usize::try_from(i64::from(heads) * i64::from(head_dim))
                .map_err(|_| format!("{prefix}: invalid head count {heads} or width {head_dim}"))
        };
        let (q_rows, kv_rows) = (rows(n_heads)?, rows(n_kv_heads)?);
        let planes = [
            (format!("{prefix}.q_proj"), q_rows),
            (format!("{prefix}.k_proj"), kv_rows),
            (format!("{prefix}.v_proj"), kv_rows),
        ];
        // The loader below picks its path by `q_proj` alone.
        let packed = weights.contains_key(&format!("{prefix}.q_proj.scales"));
        for (plane, out_features) in &planes {
            check_plane(weights, plane, packed, hidden_size, *out_features)?;
        }

        let qkv = Self::from_weights_separate(
            weights, prefix, group_size, bits, n_heads, n_kv_heads, head_dim,
        )?;
        if matches!(qkv.qkv_proj, QkvProjection::Fused(_)) {
            check_companions(weights, &planes)?;
        }
        match &qkv.qkv_proj {
            // The three planes share one packing here, so the input width of
            // the fused plane is the width of each of them.
            QkvProjection::Fused(fused) if packed => {
                let (plane, out_features) = &planes[0];
                let (found_in, _) = fused.logical_widths();
                if usize::try_from(found_in) != Ok(hidden_size)
                    && let UnifiedLinear::Quantized { weight, .. } = fused
                {
                    let stored = weights
                        .get(&format!("{plane}.weight"))
                        .map(|weight| ffi::array_shape(weight))
                        .unwrap_or_default();
                    let rows = stored.first().copied().unwrap_or(0);
                    return Err(shape_error(
                        &format!("{plane}.weight"),
                        &[*out_features, hidden_size],
                        &[rows, found_in],
                        Some(&Packing {
                            stored: &stored,
                            bits: weight.bits,
                            group_size: weight.group_size,
                        }),
                    ));
                }
                fused.check_input_width(plane, hidden_size)?;
            }
            // `check_plane` compared both axes of a dense plane.
            QkvProjection::Fused(_) => {}
            QkvProjection::Split { q, k, v } => {
                for (layer, (plane, out_features)) in [q, k, v].into_iter().zip(&planes) {
                    layer.check_shape(plane, hidden_size, *out_features)?;
                }
            }
        }
        Ok(qkv)
    }
}

/// Refuse head counts and a head width that no attention can run with. Tensors
/// of the same degenerate shape would pass every width check.
///
/// Used by: [`FusedQKVLinear::from_weights_separate_with_width`], Mixtral,
///          Granite
pub fn check_head_geometry(
    prefix: &str,
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
) -> Result<(), String> {
    if n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && n_heads % n_kv_heads == 0 {
        return Ok(());
    }
    Err(format!(
        "{prefix}: config.json gives {n_heads} attention heads, {n_kv_heads} key/value heads and \
         a head width of {head_dim}; all must be positive, and the key/value heads must divide \
         the attention heads"
    ))
}

/// Refuse a `.bias` or `.biases` that only some of the fused planes have. The
/// loader keeps such a companion only when all three have it, so the others'
/// values would be dropped without a message.
fn check_companions(weights: &WeightMap, planes: &[(String, usize); 3]) -> Result<(), String> {
    for suffix in ["bias", "biases"] {
        let has = |plane: &str| weights.contains_key(&format!("{plane}.{suffix}"));
        let with = planes.iter().find(|(plane, _)| has(plane));
        let without = planes.iter().find(|(plane, _)| !has(plane));
        if let (Some((with, _)), Some((without, _))) = (with, without) {
            return Err(format!(
                "Weight not found: {without}.{suffix}, although the checkpoint has {with}.{suffix}"
            ));
        }
    }
    Ok(())
}

/// Check one q/k/v plane while it is still a separate tensor: the rows of a
/// packed plane, both axes of a dense one, and the length of a linear bias.
///
/// A missing tensor is left to the loader, which names it.
fn check_plane(
    weights: &WeightMap,
    plane: &str,
    packed: bool,
    in_features: usize,
    out_features: usize,
) -> Result<(), String> {
    let get = |suffix: &str| weights.get(&format!("{plane}.{suffix}"));
    let Some(weight) = get("weight") else {
        return Ok(());
    };
    let label = format!("{plane}.weight");
    let shape = ffi::array_shape(weight);
    if packed {
        let Some(scales) = get("scales") else {
            return Ok(());
        };
        let biases = get("biases").map(|biases| ffi::array_shape(biases));
        check_scales_leading_axes(plane, &shape, &ffi::array_shape(scales), biases.as_deref())?;
        if shape.len() != 2 || usize::try_from(shape[0]) != Ok(out_features) {
            let rows = shape.first().copied().unwrap_or(0);
            return Err(format!(
                "{label}: config.json implies the shape [{out_features}, {in_features}], but the \
                 checkpoint has {rows} rows (stored as {shape:?}, packed)"
            ));
        }
    } else {
        // Names an unconverted packed export better than its shape does.
        reject_packed_bitlinear_as_dense(weights, plane, weight)?;
        let expected = [out_features, in_features];
        if !same_shape(&shape, &expected) {
            return Err(shape_error(&label, &expected, &shape, None));
        }
    }
    // Concatenated with the other two, so a broadcastable bias does not fit.
    if let Some(bias) = get("bias") {
        let shape = ffi::array_shape(bias);
        if !same_shape(&shape, &[out_features]) {
            return Err(shape_error(
                &format!("{plane}.bias"),
                &[out_features],
                &shape,
                None,
            ));
        }
    }
    Ok(())
}
