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

//! Wide residual streams and the norms that read them.
//!
//! ```text
//! read(s)     = sum_i sigmoid(read_logit_i) * s_i
//! write(s, u) = s * (1 - max_forget * sigmoid(-retention_logit)) + u * 2 * sigmoid(write_logit)
//! ```
//!
//! Both run in float32 and round once to the stream dtype.

use super::loader::Loader;
use mlxcel_core::{MlxArray, UniquePtr, array_dtype, array_shape, astype, dtype, multiply};

/// RMSNorm held in float32 through the learned scale and rounded once.
pub(super) struct Norm {
    weight: UniquePtr<MlxArray>,
    eps: f32,
}

impl Norm {
    pub(super) fn load(l: &Loader<'_>, prefix: &str, width: usize) -> Result<Self, String> {
        Ok(Self {
            weight: l.vector_f32(&format!("{prefix}.weight"), width)?,
            eps: l.text().rms_norm_eps,
        })
    }

    pub(super) fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let xf = astype(x, dtype::FLOAT32);
        let y = mlxcel_core::fast_rms_norm(&xf, &self.weight, self.eps);
        astype(&y, array_dtype(x))
    }
}

/// Broadcast `[B, L, D]` embeddings to `[B, L, streams, D]`.
pub(super) fn expand(h: &MlxArray, streams: usize) -> UniquePtr<MlxArray> {
    let s = array_shape(h);
    mlxcel_core::broadcast_to(
        &mlxcel_core::expand_dims(h, 2),
        &[s[0], s[1], streams as i32, s[2]],
    )
}

/// One weighted sum over the streams.
pub(super) struct Reader {
    /// `sigmoid(read_logit)`, `[streams, 1]` float32.
    gain: UniquePtr<MlxArray>,
}

impl Reader {
    pub(super) fn load(l: &Loader<'_>, prefix: &str) -> Result<Self, String> {
        Ok(Self {
            gain: gain(l, &format!("{prefix}.read_logit"), |x| {
                mlxcel_core::sigmoid(x)
            })?,
        })
    }

    pub(super) fn read(&self, streams: &MlxArray) -> UniquePtr<MlxArray> {
        let wide = multiply(&astype(streams, dtype::FLOAT32), &self.gain);
        astype(
            &mlxcel_core::sum_axis(&wide, 2, false),
            array_dtype(streams),
        )
    }
}

/// A reader and the writer of the same branch.
pub(super) struct Connection {
    reader: Reader,
    /// `2 * sigmoid(write_logit)`, `[streams, 1]` float32.
    write: UniquePtr<MlxArray>,
    /// `1 - max_forget * sigmoid(-retention_logit)`, `[streams, 1]` float32.
    keep: UniquePtr<MlxArray>,
}

impl Connection {
    pub(super) fn load(l: &Loader<'_>, prefix: &str) -> Result<Self, String> {
        let forget = l.text().wide_residual_max_forget;
        Ok(Self {
            reader: Reader::load(l, prefix)?,
            write: gain(l, &format!("{prefix}.write_logit"), |x| {
                mlxcel_core::multiply_scalar(&mlxcel_core::sigmoid(x), 2.0)
            })?,
            keep: gain(l, &format!("{prefix}.retention_logit"), |x| {
                let s = mlxcel_core::sigmoid(&mlxcel_core::negative(x));
                let one = mlxcel_core::full_f32(&[1], 1.0, dtype::FLOAT32);
                mlxcel_core::subtract(&one, &mlxcel_core::multiply_scalar(&s, forget))
            })?,
        })
    }

    pub(super) fn read(&self, streams: &MlxArray) -> UniquePtr<MlxArray> {
        self.reader.read(streams)
    }

    pub(super) fn write(&self, streams: &MlxArray, update: &MlxArray) -> UniquePtr<MlxArray> {
        let kept = multiply(&astype(streams, dtype::FLOAT32), &self.keep);
        let update = mlxcel_core::expand_dims(&astype(update, dtype::FLOAT32), 2);
        let sum = mlxcel_core::add(&kept, &multiply(&update, &self.write));
        astype(&sum, array_dtype(streams))
    }
}

fn gain(
    l: &Loader<'_>,
    key: &str,
    f: impl FnOnce(&MlxArray) -> UniquePtr<MlxArray>,
) -> Result<UniquePtr<MlxArray>, String> {
    let streams = l.text().num_residual_streams;
    let logit = l.vector_f32(key, streams)?;
    Ok(mlxcel_core::reshape(&f(&logit), &[streams as i32, 1]))
}
