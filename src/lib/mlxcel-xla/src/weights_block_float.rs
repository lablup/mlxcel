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

//! Load-time dequantization of the MLX block-float layouts (issue #4193).
//!
//! The affine decoder sits beside this in `weights.rs`. MXFP4 and NVFP4 both
//! pack E2M1 values eight to a little-endian `u32`, low nibble first, with one
//! `uint8` scale per group and no biases: an E8M0 exponent over 32 values for
//! MXFP4, an E4M3 scale over 16 for NVFP4. MXFP8 packs four E4M3 bytes
//! per word, with one E8M0 scale over 32 values. An NVFP4 plane exported with
//! mlx-lm's `global_scale=True` also carries a per-tensor (per-expert, for a
//! stacked bank) `f32` global scale, which MLX folds into the block scale as
//! `global_scale / (448 * 6)`. The values match MLX's `fp_dequantize`
//! (`mlx/ops.cpp`), computed in f32 because the graph runs in f32. The scalar
//! decoders are the shared spec crate's, which the MLX sanitizers also use.

use mlxcel_model_spec::quant::{
    NVFP4_GLOBAL_SCALE_ENCODING, QuantMode, QuantSpec, e8m0_to_f32, f8_e4m3_to_f32, fp4_e2m1_to_f32,
};

use super::weights::{conversion_threads, fill_rows_parallel};

/// Dequantize one MXFP4 / MXFP8 / NVFP4 weight to row-major `[out, in]` f32.
///
/// `packed` is the row-major `[out, in_packed]` u32 weight (little-endian
/// bytes), `scales` the row-major `[out, in / group_size]` `uint8` group
/// scales, and `global_scale` the NVFP4 per-tensor scale when the plane has
/// one.
pub(crate) fn dequantize_block_float(
    packed: &[u8],
    scales: &[u8],
    out: usize,
    in_packed: usize,
    spec: QuantSpec,
    global_scale: Option<f32>,
) -> Result<Vec<f32>, String> {
    let decode_scale: fn(u8) -> f32 = match spec.mode {
        QuantMode::Nvfp4 if spec.group_size == 16 && spec.bits == 4 => f8_e4m3_to_f32,
        QuantMode::Mxfp4 if spec.group_size == 32 && spec.bits == 4 => e8m0_to_f32,
        QuantMode::Mxfp8 if spec.group_size == 32 && spec.bits == 8 => e8m0_to_f32,
        _ => {
            return Err(format!(
                "block-float dequantization supports nvfp4 (4-bit, group 16), mxfp4 \
                 (4-bit, group 32) and mxfp8 (8-bit, group 32), got {spec}"
            ));
        }
    };
    if spec.global_scale && global_scale.is_none() {
        return Err(format!("{spec} requires a global scale"));
    }
    if global_scale.is_some() && spec.mode != QuantMode::Nvfp4 {
        return Err(format!("{spec} has no global scale"));
    }
    let lanes = 32 / spec.bits;
    let in_ = in_packed
        .checked_mul(lanes)
        .ok_or_else(|| format!("packed width {in_packed} overflows"))?;
    if in_ == 0 || !in_.is_multiple_of(spec.group_size) {
        return Err(format!(
            "input width {in_} does not hold whole groups of {spec}"
        ));
    }
    let n_groups = in_ / spec.group_size;
    let expected = out
        .checked_mul(in_packed)
        .and_then(|v| v.checked_mul(4))
        .ok_or_else(|| format!("[{out}, {in_packed}] u32 overflows"))?;
    if packed.len() != expected {
        return Err(format!(
            "packed weight is {} bytes, expected {expected} ([{out}, {in_packed}] u32)",
            packed.len()
        ));
    }
    if scales.len() != out * n_groups {
        return Err(format!(
            "scales have {} bytes, expected {} ([{out}, {n_groups}] uint8)",
            scales.len(),
            out * n_groups
        ));
    }
    // MLX: scales = from_fp8(s) * (global_scale / (448 * 6)) for NVFP4.
    let inv_scale_enc = global_scale.map(|g| g / NVFP4_GLOBAL_SCALE_ENCODING);
    let lut: [f32; 16] = std::array::from_fn(|n| fp4_e2m1_to_f32(n as u8));
    let bytes_per_group = spec.group_size * spec.bits / 8;
    static E4M3: std::sync::LazyLock<[f32; 256]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|n| f8_e4m3_to_f32(n as u8)));
    let mut w = vec![0f32; out * in_];
    fill_rows_parallel(
        &mut w,
        in_,
        conversion_threads(out * in_),
        |first_row, band| {
            for (r, wrow) in band.chunks_exact_mut(in_).enumerate() {
                let o = first_row + r;
                let row = &packed[o * in_packed * 4..(o + 1) * in_packed * 4];
                for g in 0..n_groups {
                    let mut scale = decode_scale(scales[o * n_groups + g]);
                    if let Some(inv) = inv_scale_enc {
                        scale *= inv;
                    }
                    let bytes = &row[g * bytes_per_group..(g + 1) * bytes_per_group];
                    let dst = &mut wrow[g * spec.group_size..(g + 1) * spec.group_size];
                    if spec.bits == 8 {
                        let values = &*E4M3;
                        for (v, &byte) in dst.iter_mut().zip(bytes) {
                            *v = values[byte as usize] * scale;
                        }
                    } else {
                        for (pair, &byte) in dst.chunks_exact_mut(2).zip(bytes) {
                            pair[0] = lut[(byte & 15) as usize] * scale;
                            pair[1] = lut[(byte >> 4) as usize] * scale;
                        }
                    }
                }
            }
        },
    );
    Ok(w)
}

/// Dequantize a stacked `[experts, out, in_packed]` MXFP4 / MXFP8 / NVFP4 expert bank
/// to row-major `[experts, out, in]` f32, one expert slab at a time with
/// [`dequantize_block_float`]. `global_scales` is the NVFP4 `[experts]` global
/// scale vector when the bank has one.
pub(crate) fn dequantize_block_float_stacked(
    packed: &[u8],
    scales: &[u8],
    experts: usize,
    out: usize,
    in_packed: usize,
    spec: QuantSpec,
    global_scales: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    if experts == 0 {
        return Err("stacked expert weight has 0 experts".to_string());
    }
    if let Some(g) = global_scales
        && g.len() != experts
    {
        return Err(format!(
            "global_scale has {} values, expected one per expert ({experts})",
            g.len()
        ));
    }
    if !packed.len().is_multiple_of(experts) || !scales.len().is_multiple_of(experts) {
        return Err(format!(
            "stacked packed weight ({} bytes) or scales ({} bytes) do not split into {experts} experts",
            packed.len(),
            scales.len()
        ));
    }
    let (packed_stride, scale_stride) = (packed.len() / experts, scales.len() / experts);
    let mut w = Vec::new();
    for e in 0..experts {
        let slab = dequantize_block_float(
            &packed[e * packed_stride..(e + 1) * packed_stride],
            &scales[e * scale_stride..(e + 1) * scale_stride],
            out,
            in_packed,
            spec,
            global_scales.map(|g| g[e]),
        )?;
        w.extend_from_slice(&slab);
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(nibbles: &[u8]) -> Vec<u8> {
        nibbles
            .chunks_exact(8)
            .flat_map(|word| {
                let u = word
                    .iter()
                    .enumerate()
                    .fold(0u32, |acc, (j, &n)| acc | (u32::from(n) << (4 * j)));
                u.to_le_bytes()
            })
            .collect()
    }

    fn spec(mode: QuantMode, group_size: usize) -> QuantSpec {
        QuantSpec {
            mode,
            bits: 4,
            group_size,
            global_scale: false,
        }
    }

    /// One 32-wide MXFP4 row: every nibble once (and again), under E8M0
    /// exponent 128 (scale 2). The expected values are written out from the
    /// E2M1 table so the test does not reuse the decoder it checks.
    #[test]
    fn mxfp4_row_decodes_e2m1_values_times_the_e8m0_scale() {
        let nibbles: Vec<u8> = (0..32).map(|i| (i % 16) as u8).collect();
        let table = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let got = dequantize_block_float(
            &pack(&nibbles),
            &[128],
            1,
            4,
            spec(QuantMode::Mxfp4, 32),
            None,
        )
        .unwrap();
        let want: Vec<f32> = (0..32).map(|i| table[i % 16] * 2.0).collect();
        assert_eq!(got, want);
    }

    /// Two 16-wide NVFP4 groups with E4M3 scales 1.0 (0x38) and 0.5 (0x30),
    /// then the same plane with a global scale folded in as `g / 2688`.
    #[test]
    fn nvfp4_groups_use_e4m3_scales_and_the_global_scale() {
        let nibbles: Vec<u8> = (0..32).map(|i| if i < 16 { 0x7 } else { 0x9 }).collect();
        let packed = pack(&nibbles);
        let s = spec(QuantMode::Nvfp4, 16);
        let got = dequantize_block_float(&packed, &[0x38, 0x30], 1, 4, s, None).unwrap();
        assert!(got[..16].iter().all(|&v| v == 6.0));
        assert!(got[16..].iter().all(|&v| v == -0.25));
        let scaled =
            dequantize_block_float(&packed, &[0x38, 0x30], 1, 4, s, Some(2688.0 * 4.0)).unwrap();
        assert!(scaled[..16].iter().all(|&v| v == 24.0));
        assert!(scaled[16..].iter().all(|&v| v == -1.0));
    }

    #[test]
    fn stacked_banks_apply_each_experts_global_scale() {
        let nibbles = vec![0x2u8; 16]; // E2M1 1.0
        let packed: Vec<u8> = [pack(&nibbles), pack(&nibbles)].concat();
        let s = spec(QuantMode::Nvfp4, 16);
        let got = dequantize_block_float_stacked(
            &packed,
            &[0x38, 0x38],
            2,
            1,
            2,
            s,
            Some(&[2688.0, 5376.0]),
        )
        .unwrap();
        assert!(got[..16].iter().all(|&v| v == 1.0));
        assert!(got[16..].iter().all(|&v| v == 2.0));
        assert!(
            dequantize_block_float_stacked(&packed, &[0x38, 0x38], 2, 1, 2, s, Some(&[1.0]))
                .is_err()
        );
    }

    #[test]
    fn mxfp8_decodes_low_byte_first_with_e8m0_group_scales() {
        let spec = QuantSpec {
            mode: QuantMode::Mxfp8,
            bits: 8,
            group_size: 32,
            global_scale: false,
        };
        let packed = [0x38, 0xc0, 0x7e, 0x80].repeat(16);
        let w = dequantize_block_float(&packed, &[126, 128], 1, 16, spec, None).unwrap();
        for (row, factor) in w.chunks_exact(32).zip([0.5f32, 2.0]) {
            for word in row.chunks_exact(4) {
                assert_eq!(word, &[factor, -2.0 * factor, 448.0 * factor, -0.0]);
                assert_eq!(word[3].to_bits(), (-0.0f32).to_bits());
            }
        }
        assert!(dequantize_block_float(&packed, &[126, 128], 1, 16, spec, Some(1.0)).is_err());
        assert!(dequantize_block_float(&packed[..60], &[126], 1, 15, spec, None).is_err());
    }

    #[test]
    fn mismatched_geometry_and_modes_are_errors() {
        let packed = pack(&[0u8; 32]);
        // Wrong scale count.
        assert!(
            dequantize_block_float(&packed, &[1, 2], 1, 4, spec(QuantMode::Mxfp4, 32), None)
                .is_err()
        );
        // A 4-bit spec cannot be MXFP8, and affine is not block-float.
        assert!(
            dequantize_block_float(&packed, &[1], 1, 4, spec(QuantMode::Mxfp8, 32), None).is_err()
        );
        assert!(
            dequantize_block_float(&packed, &[1], 1, 4, spec(QuantMode::Affine, 32), None).is_err()
        );
        // MXFP4 has no global scale.
        assert!(
            dequantize_block_float(&packed, &[1], 1, 4, spec(QuantMode::Mxfp4, 32), Some(1.0))
                .is_err()
        );
    }

    /// Tensor `name` of the safetensors `file`: dtype, shape and raw bytes,
    /// from the header (the `safetensors` crate is IREE-gated).
    fn read_tensor(file: &std::path::Path, name: &str) -> (String, Vec<usize>, Vec<u8>) {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(file).unwrap();
        let mut len = [0u8; 8];
        f.read_exact(&mut len).unwrap();
        let len = u64::from_le_bytes(len);
        let mut header = vec![0u8; len as usize];
        f.read_exact(&mut header).unwrap();
        let header: serde_json::Value = serde_json::from_slice(&header).unwrap();
        let entry = &header[name];
        let dtype = entry["dtype"].as_str().unwrap().to_string();
        let shape: Vec<usize> = entry["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let begin = entry["data_offsets"][0].as_u64().unwrap();
        let end = entry["data_offsets"][1].as_u64().unwrap();
        f.seek(SeekFrom::Start(8 + len + begin)).unwrap();
        let mut data = vec![0u8; (end - begin) as usize];
        f.read_exact(&mut data).unwrap();
        (dtype, shape, data)
    }

    /// One real gpt-oss-20b-mxfp4 expert (expert 0 of layer 0's `down_proj`
    /// bank), resolved by the shared plan from its header and dequantized
    /// through the XLA path, must match MLX's own `dequantize` of the same
    /// bytes, which is what the MLX loader runs.
    #[test]
    #[ignore = "requires the gpt-oss-20b-mxfp4 checkpoint under models/"]
    fn real_gpt_oss_mxfp4_expert_matches_mlx_dequantize() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/gpt-oss-20b-mxfp4");
        let index = dir.join("model.safetensors.index.json");
        let index_text = std::fs::read_to_string(&index)
            .unwrap_or_else(|e| panic!("read {}: {e}", index.display()));
        let index: serde_json::Value = serde_json::from_str(&index_text).unwrap();
        let prefix = "model.layers.0.mlp.experts.down_proj";
        let shard = dir.join(
            index["weight_map"][format!("{prefix}.weight")]
                .as_str()
                .unwrap(),
        );
        let (wdt, wshape, wbytes) = read_tensor(&shard, &format!("{prefix}.weight"));
        let (sdt, sshape, sbytes) = read_tensor(&shard, &format!("{prefix}.scales"));
        assert_eq!((wdt.as_str(), sdt.as_str()), ("U32", "U8"));

        let config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap())
                .unwrap();
        let plan = mlxcel_model_spec::quant::QuantPlan::from_config(&config)
            .unwrap()
            .unwrap();
        let spec = plan
            .for_tensor(&format!("{prefix}.weight"), &wshape, &sshape, &sdt, false)
            .unwrap();
        assert_eq!(
            (spec.mode, spec.bits, spec.group_size),
            (QuantMode::Mxfp4, 4, 32)
        );

        let (experts, out, in_packed) = (wshape[0], wshape[1], wshape[2]);
        let groups = sshape[2];
        let w0 = &wbytes[..wbytes.len() / experts];
        let s0 = &sbytes[..sbytes.len() / experts];
        let ours = dequantize_block_float(w0, s0, out, in_packed, spec, None).unwrap();

        let shape = |a: usize, b: usize| [a as i32, b as i32];
        let w = mlxcel_core::from_bytes(w0, &shape(out, in_packed), mlxcel_core::dtype::UINT32);
        let sc = mlxcel_core::from_bytes(s0, &shape(out, groups), mlxcel_core::dtype::UINT8);
        // SAFETY: a null `biases` is the documented block-float form.
        let mlx = unsafe { mlxcel_core::dequantize(&w, &sc, std::ptr::null(), 32, 4, "mxfp4") };
        let mlx = mlxcel_core::astype(&mlx, mlxcel_core::dtype::FLOAT32);
        mlxcel_core::eval(&mlx);
        let mlx = mlxcel_core::utils::array_to_vec_f32(&mlx);
        assert_eq!(mlx.len(), ours.len());
        // E2M1 times a power of two is exact in f32 and in MLX's output type.
        let mismatched = ours
            .iter()
            .zip(&mlx)
            .filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
            .count();
        assert_eq!(
            mismatched,
            0,
            "{mismatched} of {} values differ",
            ours.len()
        );
    }
}
