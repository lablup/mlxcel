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

//! Token sampling for Nemotron-Labs-Diffusion's model-owned decode loops:
//! mlx-vlm `_sample_with_temperature_topk_topp` and its logit filters.

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::NemotronLabsDiffusionModel;
use super::options::NldGenerateOptions;

/// The most negative finite value of `dt` (`mx.finfo(dt).min`).
pub(super) fn dtype_min(dt: i32) -> f32 {
    if dt == dtype::BFLOAT16 {
        -3.389_531_4e38
    } else if dt == dtype::FLOAT16 {
        -65504.0
    } else {
        f32::MIN
    }
}

pub(super) fn to_vec_i32(array: &MlxArray) -> Vec<i32> {
    let a = mlxcel_core::astype(array, dtype::INT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| i32::from_ne_bytes(b.try_into().expect("4-byte i32")))
        .collect()
}

pub(super) fn to_vec_f32(array: &MlxArray) -> Vec<f32> {
    let a = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&a);
    mlxcel_core::array_to_raw_bytes(&a)
        .chunks_exact(4)
        .map(|b| f32::from_ne_bytes(b.try_into().expect("4-byte f32")))
        .collect()
}

/// Apply temperature, top-k and top-p to `logits` `[..., vocab]` in their own
/// dtype, as mlx-vlm `_sample_with_temperature_topk_topp` does before
/// sampling: top-k keeps logits at or above the k-th largest, top-p keeps the
/// smallest descending prefix whose f32 probability mass reaches `p`, and
/// every dropped logit becomes the dtype's most negative finite value.
pub(crate) fn process_logits(
    logits: &MlxArray,
    temperature: f32,
    top_k: i32,
    top_p: f32,
) -> UniquePtr<MlxArray> {
    let dt = mlxcel_core::array_dtype(logits);
    let neg = mlxcel_core::full_f32(&[], dtype_min(dt), dt);
    let mut out = if (temperature - 1.0).abs() > f32::EPSILON {
        let t = mlxcel_core::full_f32(&[], temperature, dt);
        mlxcel_core::divide(logits, &t)
    } else {
        mlxcel_core::copy(logits)
    };
    let vocab = *mlxcel_core::array_shape(&out)
        .last()
        .expect("logits rank >= 1");
    if top_k > 0 && top_k < vocab {
        let top = mlxcel_core::topk(&out, top_k, -1);
        let kth = mlxcel_core::min_axis(&top, -1, true);
        let drop = mlxcel_core::less(&out, &kth);
        out = mlxcel_core::where_cond(&drop, &neg, &out);
    }
    if top_p < 1.0 {
        let order = mlxcel_core::argsort(&mlxcel_core::negative(&out), -1);
        let sorted = mlxcel_core::take_along_axis(&out, &order, -1);
        let probs = mlxcel_core::softmax_precise(&mlxcel_core::astype(&sorted, dtype::FLOAT32), -1);
        let cumulative = mlxcel_core::cumsum(&probs, -1, false, true);
        let p = mlxcel_core::full_f32(&[], top_p, dtype::FLOAT32);
        let over = mlxcel_core::greater(&cumulative, &p);
        // Shift right by one so the token that crosses `p` is kept.
        let shape = mlxcel_core::array_shape(&over);
        let rank = shape.len();
        let mut head_stop = shape.clone();
        head_stop[rank - 1] = vocab - 1;
        let starts = vec![0; rank];
        let head = mlxcel_core::slice(&over, &starts, &head_stop);
        let mut first_shape = shape.clone();
        first_shape[rank - 1] = 1;
        let first = mlxcel_core::astype(
            &mlxcel_core::zeros(&first_shape, dtype::INT32),
            mlxcel_core::array_dtype(&over),
        );
        let sorted_drop = mlxcel_core::concatenate(&first, &head, -1);
        let inverse = mlxcel_core::argsort(&order, -1);
        let drop = mlxcel_core::take_along_axis(&sorted_drop, &inverse, -1);
        out = mlxcel_core::where_cond(&drop, &neg, &out);
    }
    out
}

impl NemotronLabsDiffusionModel {
    /// Tokens for `logits` `[1, R, vocab]`: argmax when greedy, otherwise a
    /// categorical draw from the processed logits. With `want_conf`, also
    /// the chosen token's probability under the (processed) logits, in the
    /// logits' dtype.
    pub(super) fn choose(
        &self,
        logits: &MlxArray,
        options: &NldGenerateOptions,
        want_conf: bool,
    ) -> (UniquePtr<MlxArray>, Option<UniquePtr<MlxArray>>) {
        let processed = if options.temperature > 0.0 {
            process_logits(logits, options.temperature, options.top_k, options.top_p)
        } else {
            mlxcel_core::copy(logits)
        };
        let tokens = if options.temperature > 0.0 {
            mlxcel_core::random_categorical(&mlxcel_core::astype(&processed, dtype::FLOAT32), -1)
        } else {
            mlxcel_core::argmax(&processed, -1, false)
        };
        let tokens = mlxcel_core::astype(&tokens, dtype::INT32);
        if !want_conf {
            return (tokens, None);
        }
        let chosen = mlxcel_core::squeeze_axis(
            &mlxcel_core::take_along_axis(&processed, &mlxcel_core::expand_dims(&tokens, -1), -1),
            -1,
        );
        let lse = mlxcel_core::logsumexp_axis(&processed, -1, false);
        let conf = mlxcel_core::exp(&mlxcel_core::subtract(&chosen, &lse));
        (tokens, Some(conf))
    }

    /// The token the autoregressive head picks after `hidden` `[1, L, H]`.
    pub(super) fn next_token(&self, hidden: &MlxArray, options: &NldGenerateOptions) -> i32 {
        let shape = mlxcel_core::array_shape(hidden);
        let last = mlxcel_core::slice(hidden, &[0, shape[1] - 1, 0], &[1, shape[1], shape[2]]);
        let logits = self.project(&last);
        let (token, _) = self.choose(&logits, options, false);
        to_vec_i32(&token)[0]
    }

    /// The token the head picks for every row of `hidden` `[1, L, H]`.
    pub(super) fn sample_rows(&self, hidden: &MlxArray, options: &NldGenerateOptions) -> Vec<i32> {
        let logits = self.project(hidden);
        let (tokens, _) = self.choose(&logits, options, false);
        to_vec_i32(&tokens)
    }
}
