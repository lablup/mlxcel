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

//! KV element formats for the history comparison (issue #4121): decoding,
//! the storage step at a magnitude, saturation, and the controls'
//! row shift.

use anyhow::Result;
use mlxcel_core::dtype;

/// KV element layouts the comparator decodes. Anything else is an error: a
/// layout read as the wrong format turns a format mismatch into a fake delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    F16,
    Bf16,
    F32,
    I8,
}

impl Format {
    pub fn from_code(code: i32) -> Result<Self> {
        match code {
            dtype::FLOAT16 => Ok(Self::F16),
            dtype::BFLOAT16 => Ok(Self::Bf16),
            dtype::FLOAT32 => Ok(Self::F32),
            dtype::INT8 => Ok(Self::I8),
            other => anyhow::bail!("unsupported KV dtype code {other}"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "float16",
            Self::Bf16 => "bfloat16",
            Self::F32 => "float32",
            Self::I8 => "int8",
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I8 => 1,
        }
    }

    /// Element `i` of a little-endian run, as f32 (int8 as integer steps).
    pub fn decode(self, bytes: &[u8], i: usize) -> f32 {
        match self {
            Self::F16 => half_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])),
            Self::Bf16 => {
                let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                f32::from_bits(u32::from(bits) << 16)
            }
            Self::F32 => {
                let c = &bytes[4 * i..4 * i + 4];
                f32::from_le_bytes([c[0], c[1], c[2], c[3]])
            }
            Self::I8 => f32::from(bytes[i] as i8),
        }
    }

    /// Spacing of representable values at magnitude `m` (one integer step for
    /// int8, whose row grid is applied by the quantizer, not stored here).
    pub fn step(self, m: f32) -> f32 {
        let (mantissa_bits, min_exp) = match self {
            Self::I8 => return 1.0,
            Self::F16 => (10, -14),
            Self::Bf16 => (7, -126),
            Self::F32 => (23, -126),
        };
        let exp = if m.is_finite() && m > 0.0 {
            (m.to_bits() >> 23) as i32 - 127
        } else {
            min_exp
        };
        2f32.powi(exp.max(min_exp) - mantissa_bits)
    }

    /// Whether `x` sits at the format's saturation bound. For int8 that is
    /// the clip floor -128: the quantizer divides by `absmax / 127`, so +127
    /// is the row maximum by construction and only a clip reaches -128.
    pub fn saturated(self, x: f32) -> bool {
        match self {
            Self::F16 => !x.is_finite() || x.abs() >= 65504.0,
            Self::Bf16 | Self::F32 => !x.is_finite() || x.abs() >= f32::MAX,
            Self::I8 => x <= -128.0,
        }
    }
}

pub fn half_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let man = (bits & 0x3ff) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        0x1f if man == 0.0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

/// Largest absolute difference between two element runs, in float space for
/// float dtypes and in integer steps for int8, together with the peak
/// magnitude seen in either arm.
///
/// The peak is what makes the delta interpretable: an absolute error is only
/// meaningful against the scale of the values it perturbs, and that scale is a
/// property of the model's activations, not of the harness.
///
/// A raw bit-pattern delta is not a magnitude for a float format: fp16 stores
/// exponent and mantissa together, so one increment of the exponent field looks
/// like a huge integer jump while representing a tiny value change. Decode
/// first so this column means what it says.
pub fn tensor_delta(a: &[u8], b: &[u8], format: Format) -> (f32, f32, f32, usize, usize) {
    let mut worst = 0f32;
    let mut peak = 0f32;
    let mut sumsq = 0f64;
    let mut perturbed = 0usize;
    let n = a.len().min(b.len()) / format.elem_bytes();
    for i in 0..n {
        let (x, y) = (format.decode(a, i), format.decode(b, i));
        peak = peak.max(x.abs()).max(y.abs());
        let d = (x - y).abs();
        if d.is_finite() {
            if d > 0.0 {
                perturbed += 1;
            }
            sumsq += (d as f64) * (d as f64);
            worst = worst.max(d);
        }
    }
    let rms = if n > 0 {
        (sumsq / n as f64).sqrt() as f32
    } else {
        0.0
    };
    (worst, peak, rms, perturbed, n)
}

/// `x` (`[B, H, T, D]`) with every row from `from` on replaced by the row
/// before it, as if each token from `from` had been written one slot late.
/// The positive control of the comparator: a history that holds the right
/// values at the wrong positions must classify as corrupted.
pub fn shift_rows(x: &[u8], shape: &[i32], format: Format, from: usize) -> Vec<u8> {
    let mut out = x.to_vec();
    let (len, dim) = (shape[2] as usize, shape[3] as usize);
    let row = dim * format.elem_bytes();
    for block in 0..(shape[0] * shape[1]) as usize {
        for t in (from.max(1)..len).rev() {
            let dst = (block * len + t) * row;
            out.copy_within(dst - row..dst, dst);
        }
    }
    out
}
