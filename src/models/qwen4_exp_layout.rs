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

//! Checkpoint layout decisions for the `qwen4_exp` family that no
//! `config.json` field records (issue #3767).
//!
//! Three public layouts store the same model:
//!
//! | Layout | Text prefix | Zero-centered norms | Block inject | N-gram table |
//! |---|---|---|---|---|
//! | Hugging Face | `model.language_model.` | `w` | separate | `shard_K` row shards |
//! | mlx-vlm | `language_model.model.` | `w` | separate | `shards.K` row shards |
//! | mlx-lm | `model.` | `1 + w` | separate, or merged into `input_mix_weight_down` | `shards.K`, or one table per head |
//!
//! The norm storage is the dangerous one: a folded checkpoint read as `w`
//! applies `1 + (1 + w)` and still produces fluent-looking logits. It is
//! decided from the text prefix, the same evidence mlx-lm's `sanitize` uses
//! (`fold` in
//! <https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen4_exp/checkpoint.py>),
//! and a checkpoint whose keys do not settle it (mixed prefixes, or bare
//! `model.*` keys beside tensors only an unconverted Hugging Face export
//! carries) is refused by name rather than guessed at.
//!
//! The other two differences are recognized by shape or key and brought back
//! to the layout the model reads: a merged `input_mix_weight_down`
//! (`hc_lowrank + hc_count` rows, as ml-explore/mlx-lm#2140 saves it) is
//! split, and `ngram_embedding.weight_scale` is multiplied into the table.

use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

#[cfg(test)]
use mlxcel_model_spec::qwen4_layout::is_per_head_ngram_table;
use mlxcel_model_spec::qwen4_layout::{NormLayoutError, ZERO_CENTERED_NORM_SUFFIXES};
pub use mlxcel_model_spec::qwen4_layout::{NormStorage, TextPrefix};

use super::config::ResolvedQwen4ExpConfig;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Qwen4ExpLayoutError {
    /// The zero-centered norm weights sit under more than one text prefix,
    /// so the key layout does not say whether they hold `w` or `1 + w`.
    #[error(
        "Qwen4-Exp checkpoint layout is ambiguous: zero-centered norm weights appear under \
         more than one text prefix ({first} e.g. `{first_key}`, and {second} e.g. \
         `{second_key}`), so the layout does not say whether they are stored as w or 1 + w; \
         refusing to guess"
    )]
    AmbiguousNormLayout {
        first: &'static str,
        first_key: String,
        second: &'static str,
        second_key: String,
    },
    /// Bare `model.*` keys say mlx-lm (`1 + w`), but the checkpoint carries a
    /// tensor no mlx-lm save contains, which says an unconverted Hugging Face
    /// export (`w`).
    #[error(
        "Qwen4-Exp checkpoint layout is ambiguous: the text keys are bare `model.*` (e.g. \
         `{norm_key}`), the mlx-lm layout whose zero-centered norms are stored as 1 + w, but \
         `{artifact}` is a Hugging Face tensor that an mlx-lm conversion never stores, which \
         points at norms stored as w; refusing to guess. If you know how this checkpoint was \
         written, set MLXCEL_QWEN4_NORM_STORAGE=zero_centered or =folded"
    )]
    ConflictingNormLayout { norm_key: String, artifact: String },
    /// `language_model.*` keys say mlx-vlm (`w`), but the n-gram table is
    /// stored one table per head, which only an mlx-lm conversion writes.
    /// mlx-lm's own rule reads `language_model.*` as `w` only beside
    /// `shards.K` row shards, so the two references disagree here.
    #[error(
        "Qwen4-Exp checkpoint layout is ambiguous: the text keys are `language_model.*` (e.g. \
         `{norm_key}`), the mlx-vlm layout whose zero-centered norms are stored as w, but \
         `{artifact}` is a per-head n-gram table that only an mlx-lm conversion (norms stored \
         as 1 + w) writes; refusing to guess. If you know how this checkpoint was written, set \
         MLXCEL_QWEN4_NORM_STORAGE=zero_centered or =folded"
    )]
    PerHeadTablesUnderMlxVlmPrefix { norm_key: String, artifact: String },
    #[error(
        "Qwen4-Exp {module} has {rows} output rows; expected hc_lowrank = {lowrank}, or \
         hc_lowrank + hc_count = {merged} when the block inject is merged into it"
    )]
    MixDownRows {
        module: String,
        rows: i32,
        lowrank: usize,
        merged: usize,
    },
    #[error(
        "Qwen4-Exp {module} is merged with the block inject ({rows} rows), but the checkpoint \
         also stores {inject}"
    )]
    MergedAndSeparateInject {
        module: String,
        rows: i32,
        inject: String,
    },
    #[error("Qwen4-Exp {key} must be a scalar, got shape {shape:?}")]
    WeightScaleShape { key: String, shape: Vec<i32> },
    #[error(
        "Qwen4-Exp {key} = {scale} is not a usable n-gram table scale; it must be finite and \
         non-zero"
    )]
    WeightScaleInvalid { key: String, scale: f32 },
    #[error(
        "Qwen4-Exp {key} has shape {shape:?}, but the merged {module} has {rows} output rows; \
         the scales and biases must carry the same leading row axis"
    )]
    MixDownSidecarShape {
        module: String,
        key: String,
        shape: Vec<i32>,
        rows: i32,
    },
    #[error(
        "Qwen4-Exp {key} = {scale} is not 1, but the n-gram table is read from external \
         ple_storage, which stores unscaled rows; rebuild the external table from a checkpoint \
         whose scale is applied"
    )]
    WeightScaleWithExternalTable { key: String, scale: f32 },
    #[error(
        "Qwen4-Exp {key} = {scale} is not 1, but no floating-point tensor under the n-gram table \
         can carry it (the rows are raw bytes or a block-float plane); refusing to load the \
         table unscaled"
    )]
    WeightScaleNotApplied { key: String, scale: f32 },
}

/// Retain the public MLX errors while sharing the decision with OpenXLA.
pub fn detect_norm_storage<'a>(
    keys: impl IntoIterator<Item = &'a str>,
    optiq_marker: bool,
) -> Result<Option<NormStorage>, Qwen4ExpLayoutError> {
    mlxcel_model_spec::qwen4_layout::detect_norm_storage(keys, optiq_marker).map_err(|e| match e {
        NormLayoutError::AmbiguousNormLayout {
            first,
            first_key,
            second,
            second_key,
        } => Qwen4ExpLayoutError::AmbiguousNormLayout {
            first,
            first_key,
            second,
            second_key,
        },
        NormLayoutError::ConflictingNormLayout { norm_key, artifact } => {
            Qwen4ExpLayoutError::ConflictingNormLayout { norm_key, artifact }
        }
        NormLayoutError::PerHeadTablesUnderMlxVlmPrefix { norm_key, artifact } => {
            Qwen4ExpLayoutError::PerHeadTablesUnderMlxVlmPrefix { norm_key, artifact }
        }
    })
}

/// Bring `1 + w` norms back to the `w` the model reads, in float32 so the
/// model's own `1 + w` reconstructs the stored scale without bf16 loss.
///
/// `weights` holds canonical text keys (`model.*`).
pub(crate) fn unfold_zero_centered_norms(weights: &mut WeightMap) {
    for (name, weight) in weights.iter_mut() {
        if name.starts_with("model.")
            && ZERO_CENTERED_NORM_SUFFIXES
                .iter()
                .any(|suffix| name.ends_with(suffix))
        {
            let scale = mlxcel_core::astype(weight, dtype::FLOAT32);
            *weight =
                mlxcel_core::subtract(&scale, &mlxcel_core::full_f32(&[], 1.0, dtype::FLOAT32));
        }
    }
}

const LINEAR_PARTS: [&str; 3] = ["weight", "scales", "biases"];

fn rows_slice(value: &MlxArray, start: i32, stop: i32) -> UniquePtr<MlxArray> {
    let shape = mlxcel_core::array_shape(value);
    let mut begin = vec![0; shape.len()];
    let mut end = shape.clone();
    begin[0] = start;
    end[0] = stop;
    mlxcel_core::contiguous(&mlxcel_core::slice(value, &begin, &end), false)
}

/// Split every merged `input_mix_weight_down` back into the mix-down
/// projection and the `block_inject_weight` the model reads.
///
/// ml-explore/mlx-lm#2140 concatenates the two along the output axis so one
/// matmul serves both, and saves the result: `hc_lowrank + hc_count` rows,
/// with the scales and biases concatenated the same way when quantized. Every
/// part has the output row as its leading axis, so a row slice undoes it
/// exactly. The split inject inherits the merged module's quantization pair,
/// which the caller records through the returned module paths.
///
/// Returns `(inject_module, source_module)` for each split.
pub(crate) fn split_merged_block_inject(
    weights: &mut WeightMap,
    config: &ResolvedQwen4ExpConfig,
) -> Result<Vec<(String, String)>, Qwen4ExpLayoutError> {
    const DOWN: &str = "input_mix_weight_down";
    let lowrank = config.raw.hc_lowrank;
    let merged = lowrank + config.raw.hc_count;
    let modules: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(".input_mix_weight_down.weight"))
        // The model-level mixer has no inject and is never merged.
        .filter(|prefix| !prefix.ends_with("hyper_connection_mixer"))
        .map(str::to_string)
        .collect();
    let mut split = Vec::new();
    for prefix in modules {
        let module = format!("{prefix}.{DOWN}");
        let rows = mlxcel_core::array_shape(&weights[&format!("{module}.weight")])
            .first()
            .copied()
            .unwrap_or(0);
        if rows as usize == lowrank {
            continue;
        }
        if rows as usize != merged {
            return Err(Qwen4ExpLayoutError::MixDownRows {
                module,
                rows,
                lowrank,
                merged,
            });
        }
        let inject = format!("{prefix}.block_inject_weight");
        if weights.contains_key(&format!("{inject}.weight")) {
            return Err(Qwen4ExpLayoutError::MergedAndSeparateInject {
                module,
                rows,
                inject: format!("{inject}.weight"),
            });
        }
        // Check every part before touching any, so a refusal leaves the map
        // as it was and a rank-0 sidecar cannot panic the row slice.
        for part in LINEAR_PARTS {
            let key = format!("{module}.{part}");
            let Some(value) = weights.get(&key) else {
                continue;
            };
            let shape = mlxcel_core::array_shape(value);
            if shape.first() != Some(&rows) {
                return Err(Qwen4ExpLayoutError::MixDownSidecarShape {
                    module,
                    key,
                    shape,
                    rows,
                });
            }
        }
        for part in LINEAR_PARTS {
            let Some(value) = weights.remove(&format!("{module}.{part}")) else {
                continue;
            };
            weights.insert(
                format!("{module}.{part}"),
                rows_slice(&value, 0, lowrank as i32),
            );
            weights.insert(
                format!("{inject}.{part}"),
                rows_slice(&value, lowrank as i32, merged as i32),
            );
        }
        split.push((inject, module));
    }
    Ok(split)
}

/// Apply every `...ngram_embedding.weight_scale` to its table and drop it.
///
/// The scale is one per-tensor factor on the looked-up rows. Multiplying it
/// into each floating tensor under the table prefix is the same thing: a
/// dense `weight` scales directly, and a quantized row is
/// `scales * q + biases`, so scaling both sidecars scales the row. This is
/// what ml-explore/mlx-lm#2140's `sanitize` does. A unit scale is a no-op and
/// is only dropped.
///
/// `external_table` is set when the rows come from `ple_storage` rather than
/// these tensors; a non-unit scale cannot be applied there and is refused. A
/// non-unit scale that no floating-point tensor under the table can absorb
/// (raw FP8 bytes, an `mxfp8` plane with byte scales) is refused too.
///
/// Used by: [`super::sanitize::sanitize_weights_with`], after the FP8 pass
/// ([`super::fp8::convert_ngram_tables`]) has consumed an E4M3 table's scale.
pub(crate) fn apply_ngram_weight_scale(
    weights: &mut WeightMap,
    external_table: bool,
) -> Result<(), Qwen4ExpLayoutError> {
    const SUFFIX: &str = ".ngram_embedding.weight_scale";
    let scale_keys: Vec<String> = weights
        .keys()
        .filter(|key| key.ends_with(SUFFIX))
        .cloned()
        .collect();
    for key in scale_keys {
        let scale = weights.remove(&key).expect("key was just listed");
        let shape = mlxcel_core::array_shape(&scale);
        if shape.iter().product::<i32>() != 1 {
            return Err(Qwen4ExpLayoutError::WeightScaleShape { key, shape });
        }
        let scale = mlxcel_core::reshape(&mlxcel_core::astype(&scale, dtype::FLOAT32), &[]);
        mlxcel_core::eval(&scale);
        let value = mlxcel_core::item_f32(&scale);
        if !value.is_finite() || value == 0.0 {
            return Err(Qwen4ExpLayoutError::WeightScaleInvalid { key, scale: value });
        }
        if value == 1.0 {
            continue;
        }
        if external_table {
            return Err(Qwen4ExpLayoutError::WeightScaleWithExternalTable { key, scale: value });
        }
        let prefix = &key[..key.len() - "weight_scale".len()];
        let mut applied = 0usize;
        for (name, tensor) in weights.iter_mut() {
            if !name.starts_with(prefix) {
                continue;
            }
            let stored = mlxcel_core::array_dtype(tensor);
            if !matches!(stored, dtype::FLOAT32 | dtype::FLOAT16 | dtype::BFLOAT16) {
                continue;
            }
            let scaled =
                mlxcel_core::multiply(&mlxcel_core::astype(tensor, dtype::FLOAT32), &scale);
            *tensor = mlxcel_core::astype(&scaled, stored);
            applied += 1;
        }
        // Raw FP8 bytes and block-float (`mxfp8`) planes have no float
        // tensor to scale: skipping them would load the table unscaled
        // (issue #3768). The FP8 pass consumes an E4M3 table's scale before
        // this point, so anything left here has nowhere to go.
        if applied == 0 {
            return Err(Qwen4ExpLayoutError::WeightScaleNotApplied { key, scale: value });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "qwen4_exp_layout_tests.rs"]
mod tests;
