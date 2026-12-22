// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Scalar decoders for the block-float element and scale formats.
//!
//! One copy for every loader that widens a block-float plane on the host: the
//! MLX ModelOpt / FP8 sanitizers in the root crate and the OpenXLA load-time
//! dequantizer (issue #4193). The values match MLX's own tables in
//! `fp_dequantize` (`mlx/ops.cpp`): the E2M1 lookup table, `from_fp8` for E4M3,
//! and `2^(e - 127)` with `0xFF` as NaN for E8M0.

/// Convert a single F8_E4M3 byte to f32.
///
/// F8_E4M3FN format: 1 sign bit, 4 exponent bits (bias=7), 3 mantissa bits.
/// No infinity representation; the all-ones exponent with non-zero mantissa encodes NaN.
/// Range: ±448.0.
#[must_use]
pub fn f8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = (bits >> 3) & 0xF; // 4-bit exponent
    let mant = bits & 0x7; // 3-bit mantissa

    // NaN: exponent all-ones AND mantissa all-ones (no infinity in E4M3FN).
    // Only the single pattern exp=0xF, mant=0x7 is NaN; other exp=0xF values are valid normals.
    if exp == 0xF && mant == 0x7 {
        return f32::NAN;
    }

    let f_sign = if sign != 0 { -1.0f32 } else { 1.0f32 };

    if exp == 0 {
        // Subnormal: value = (-1)^sign * 2^(1-7) * (mant / 8)
        //                   = (-1)^sign * mant * 2^(-9)
        if mant == 0 {
            return f_sign * 0.0;
        }
        f_sign * (mant as f32) * (2.0f32).powi(-9)
    } else {
        // Normal: value = (-1)^sign * 2^(exp-7) * (1 + mant/8)
        f_sign * (2.0f32).powi(exp as i32 - 7) * (1.0 + mant as f32 / 8.0)
    }
}

/// Convert a 4-bit FP4 E2M1 nibble to f32.
///
/// FP4 E2M1: 1 sign bit, 2 exponent bits (bias=1), 1 mantissa bit.
/// Values: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} x {+1, -1}
#[must_use]
pub fn fp4_e2m1_to_f32(nibble: u8) -> f32 {
    let sign = (nibble >> 3) & 1;
    let exp = (nibble >> 1) & 0x3; // 2-bit exponent
    let mant = nibble & 0x1; // 1-bit mantissa

    let f_sign = if sign != 0 { -1.0f32 } else { 1.0f32 };

    if exp == 0 {
        // Subnormal: (-1)^sign * 2^(1-1) * (0 + mant/2) = mant * 0.5
        if mant == 0 {
            return f_sign * 0.0;
        }
        f_sign * 0.5
    } else {
        // Normal: (-1)^sign * 2^(exp-1) * (1 + mant/2)
        f_sign * (2.0f32).powi(exp as i32 - 1) * (1.0 + mant as f32 * 0.5)
    }
}

/// Convert an E8M0 (MX shared exponent) byte to f32: `2^(byte - 127)`, with
/// `0xFF` as NaN, as MLX's `fp_dequantize` decodes an MXFP4 / MXFP8 group scale.
///
/// Exact in f32 for every byte: `2^-127` is an f32 subnormal and `2^127` the
/// largest power of two f32 holds.
#[must_use]
pub fn e8m0_to_f32(byte: u8) -> f32 {
    match byte {
        0xFF => f32::NAN,
        // 2^-127 has no normal f32 encoding; it is the subnormal 2^-1 * 2^-126.
        0 => f32::from_bits(0x0040_0000),
        e => f32::from_bits(u32::from(e) << 23),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The E2M1 values MLX's `fp_dequantize` lookup table lists, in nibble order.
    const MLX_FP4_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    #[test]
    fn fp4_decoder_matches_the_mlx_lookup_table() {
        for (nibble, want) in MLX_FP4_LUT.iter().enumerate() {
            let got = fp4_e2m1_to_f32(nibble as u8);
            assert_eq!(got.to_bits(), want.to_bits(), "nibble {nibble:#x}");
        }
    }

    #[test]
    fn e4m3_decoder_covers_normals_subnormals_and_nan() {
        assert_eq!(f8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(f8_e4m3_to_f32(0xB8), -1.0);
        assert_eq!(f8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(f8_e4m3_to_f32(0x01), 2.0f32.powi(-9));
        assert!(f8_e4m3_to_f32(0x7F).is_nan());
        assert!(f8_e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn e8m0_decoder_is_a_power_of_two_with_ff_as_nan() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(126), 0.5);
        assert_eq!(e8m0_to_f32(254), 2.0f32.powi(127));
        assert_eq!(e8m0_to_f32(1), 2.0f32.powi(-126));
        assert_eq!(e8m0_to_f32(0), 2.0f32.powi(-126) / 2.0);
        assert!(e8m0_to_f32(0xFF).is_nan());
        for byte in 1..=254u8 {
            assert_eq!(e8m0_to_f32(byte), 2.0f32.powi(i32::from(byte) - 127));
        }
    }
}
