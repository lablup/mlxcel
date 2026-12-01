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

//! The engram lookup as it is applied to a layer's residual stream: the
//! hashed rows through `wkv`, the gated match against the stream, and the
//! per-copy add. The hash state and layout live in [`super::engram`].

use std::path::Path;

use mlxcel_core::layers::{UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};

use super::engram::EngramLayout;
use super::engram_table::OffloadedEngramTable;
use super::fakequant::fake_quant_fp8_ue8m0;
use super::{ModelArgs, get_weight_copy};

fn scalar_f32(value: f32) -> UniquePtr<MlxArray> {
    mlxcel_core::full_f32(&[1], value, mlxcel_core::dtype::FLOAT32)
}

enum EngramTable {
    Resident(UnifiedEmbedding),
    Offloaded(OffloadedEngramTable),
}

impl EngramTable {
    fn gather(&self, indices: &MlxArray) -> UniquePtr<MlxArray> {
        match self {
            Self::Resident(embedding) => embedding.forward(indices),
            Self::Offloaded(table) => table.gather(indices),
        }
    }
}

pub(crate) struct Engram {
    layer_hash_index: usize,
    dim: i32,
    hc_mult: i32,
    head_dim: i32,
    eps: f32,
    table: EngramTable,
    wkv: UnifiedLinear,
    q_weight: UniquePtr<MlxArray>,
    k_weight: UniquePtr<MlxArray>,
}

impl Engram {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layout: &EngramLayout,
        layer_id: usize,
        offload_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{layer_id}.engram");
        let layer_hash_index = layout
            .layer_ids
            .iter()
            .position(|&id| id == layer_id)
            .ok_or_else(|| format!("layer {layer_id} is not in engram_layer_ids"))?;
        let table = match offload_dir {
            Some(dir) => {
                let table = OffloadedEngramTable::open(
                    dir,
                    &format!("{prefix}.embed"),
                    args.group_size(),
                    args.bits(),
                    &args.quantization_mode(),
                )?
                .ok_or_else(|| {
                    format!(
                        "engram offload requested, but {} has no {prefix}.embed table",
                        dir.display()
                    )
                })?;
                let required = layout.table_rows_needed(layer_hash_index)?;
                if (table.rows() as u64) < required {
                    return Err(format!(
                        "{prefix}.embed has {} rows, but the hash layout needs {required}",
                        table.rows()
                    ));
                }
                EngramTable::Offloaded(table)
            }
            None => EngramTable::Resident(UnifiedEmbedding::from_weights(
                weights,
                &format!("{prefix}.embed"),
                args.group_size(),
                args.bits(),
            )?),
        };
        let dim = args.hidden_size as i32;
        let hc_mult = args.hc_mult as i32;
        let q_weight = get_weight_copy(weights, &format!("{prefix}.q_weight"))?;
        let q_shape = mlxcel_core::array_shape(&q_weight);
        if q_shape != [hc_mult, dim] {
            return Err(format!(
                "{prefix}.q_weight: expected [{hc_mult}, {dim}], got {q_shape:?}"
            ));
        }
        Ok(Self {
            layer_hash_index,
            dim,
            hc_mult,
            head_dim: layout.head_dim as i32,
            eps: args.rms_norm_eps,
            table,
            wkv: UnifiedLinear::from_weights(
                weights,
                &format!("{prefix}.wkv"),
                args.group_size(),
                args.bits(),
            )?,
            q_weight: get_weight_copy(weights, &format!("{prefix}.q_weight"))?,
            k_weight: get_weight_copy(weights, &format!("{prefix}.k_weight"))?,
        })
    }

    pub(crate) fn layer_hash_index(&self) -> usize {
        self.layer_hash_index
    }

    /// Apply the engram lookup to the residual (`[B, L, hc_mult, dim]`).
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        hash_ids: &MlxArray,
        token_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_enabled(x, hash_ids, token_mask, true)
    }

    /// `enabled == false` is the test-only switch: it returns the stream
    /// untouched so a test can prove the engram path changes decided
    /// positions.
    pub(crate) fn forward_with_enabled(
        &self,
        x: &MlxArray,
        hash_ids: &MlxArray,
        token_mask: Option<&MlxArray>,
        enabled: bool,
    ) -> UniquePtr<MlxArray> {
        if !enabled {
            return mlxcel_core::copy(x);
        }
        let dtype = mlxcel_core::array_dtype(x);
        let shape = mlxcel_core::array_shape(x);
        let (b, l) = (shape[0], shape[1]);
        let n_cols = *mlxcel_core::array_shape(hash_ids)
            .last()
            .expect("engram hash ids need a last axis");
        let idx = mlxcel_core::astype(hash_ids, mlxcel_core::dtype::INT32);
        let embeddings = self.table.gather(&idx);
        let embeddings = mlxcel_core::reshape(
            &mlxcel_core::astype(&embeddings, mlxcel_core::dtype::FLOAT32),
            &[b, l, n_cols * self.head_dim],
        );
        let embeddings =
            fake_quant_fp8_ue8m0(&embeddings, 32).expect("engram row width is a multiple of 32");
        let kv = self.wkv.forward(&embeddings);
        let key_dim = self.hc_mult * self.dim;
        let key = mlxcel_core::utils::slice_axis(&kv, -1, 0, key_dim);
        let key = mlxcel_core::reshape(&key, &[b, l, self.hc_mult, self.dim]);
        let value = mlxcel_core::utils::slice_axis(&kv, -1, key_dim, key_dim + self.dim);

        let h = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let key = mlxcel_core::astype(&key, mlxcel_core::dtype::FLOAT32);
        let weight = mlxcel_core::multiply(
            &mlxcel_core::astype(&self.q_weight, mlxcel_core::dtype::FLOAT32),
            &mlxcel_core::astype(&self.k_weight, mlxcel_core::dtype::FLOAT32),
        );
        let eps = scalar_f32(self.eps);
        let rstd = mlxcel_core::multiply(
            &mlxcel_core::rsqrt(&mlxcel_core::add(
                &mlxcel_core::mean_axis(&mlxcel_core::square(&h), -1, false),
                &eps,
            )),
            &mlxcel_core::rsqrt(&mlxcel_core::add(
                &mlxcel_core::mean_axis(&mlxcel_core::square(&key), -1, false),
                &eps,
            )),
        );
        let dot = mlxcel_core::sum_axis(
            &mlxcel_core::multiply(&mlxcel_core::multiply(&h, &weight), &key),
            -1,
            false,
        );
        let dot = mlxcel_core::multiply_scalar(
            &mlxcel_core::multiply(&dot, &rstd),
            (self.dim as f32).powf(-0.5),
        );
        let magnitude = mlxcel_core::sqrt(&mlxcel_core::maximum(
            &mlxcel_core::abs(&dot),
            &scalar_f32(1e-6),
        ));
        let score = mlxcel_core::where_cond(
            &mlxcel_core::greater_equal(&dot, &scalar_f32(0.0)),
            &magnitude,
            &mlxcel_core::negative(&magnitude),
        );
        let mut gate = mlxcel_core::sigmoid(&score);
        if let Some(mask) = token_mask {
            // `mask` is `[B, L]`; expand so it broadcasts over the `hc_mult`
            // copies rather than their last axis.
            let mask = mlxcel_core::expand_dims(mask, -1);
            gate = mlxcel_core::where_cond(&mask, &gate, &scalar_f32(0.0));
        }
        let gate = mlxcel_core::expand_dims(&gate, -1);
        let value =
            mlxcel_core::expand_dims(&mlxcel_core::astype(&value, mlxcel_core::dtype::FLOAT32), 2);
        let update = mlxcel_core::multiply(&gate, &value);
        mlxcel_core::astype(&mlxcel_core::add(&h, &update), dtype)
    }
}

#[cfg(test)]
#[path = "deepseek_v41_engram_apply_tests.rs"]
mod deepseek_v41_engram_tests;
