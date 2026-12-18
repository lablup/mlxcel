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

//! Load-time checks for MLA per-head projection planes (issue #4115).
//!
//! An MLA per-head plane (`embed_q`, `unembed_out`, DeepSeek V4's grouped
//! `wo_a` / `o_a_proj`) reaches `matmul`, `swap_axes` or `quantized_matmul`
//! at the first forward. A plane whose head count or widths disagree with the
//! activation it meets there, or a dense plane that is not a 3-D float
//! tensor, makes MLX throw, and that throw crosses the cxx bridge as
//! `UniquePtr<MlxArray>` rather than `Result`, so it aborts the process
//! instead of failing the load. The plane loaders check what a plane says
//! about itself (packing, scales, dtype); these helpers check it against what
//! the config says it must be.

use super::{MultiLinear, QuantizedMultiLinear, RegularMultiLinear};
use crate::dtype;
use crate::ffi::{self, MlxArray};

/// Refuse an MLA per-head plane whose logical `[heads, out, in]` shape is not
/// the one the config implies.
///
/// `weight_shape` is the stored weight's shape. For a quantized plane pass
/// `packed_bits = Some(bits)` with the bits the loader RESOLVED, not the
/// declared ones: a per-path override (issue #2356, the OptiQ Xing4.0 export
/// stores its MLA planes at 8 bits under a 4-bit default) and a bias-free
/// block-float plane are stored at a width the top-level block does not name,
/// and the logical input width is `packed * 32 / bits` at the width the
/// loader will actually run. The loaders have already checked that packed
/// width against the scales, so the division is exact for every plane that
/// reaches here. A dense plane passes `None`.
///
/// `prefix` is the plane's key prefix, so the message names a tensor the
/// reader can find in the checkpoint.
///
/// Used by: [`MultiLinear::check_dims`], [`QuantizedMultiLinear::check_dims`],
///          [`RegularMultiLinear::check_dims`], and the consuming crate's
///          `kimi_linear::MultiLinear::check_dims` (KimiLinear, Kimi K3,
///          GLM-5 Next)
pub fn check_mla_plane_dims(
    prefix: &str,
    weight_shape: &[i32],
    packed_bits: Option<i32>,
    heads: usize,
    out: usize,
    input: usize,
) -> Result<(), String> {
    let &[got_heads, got_out, stored_in] = weight_shape else {
        return Err(format!(
            "unexpected {prefix}.weight shape {weight_shape:?}: an MLA per-head projection must \
             be 3-D [heads, out, in], expected [{heads}, {out}, {input}]"
        ));
    };
    let logical_in = match packed_bits {
        Some(bits) if bits > 0 => i64::from(stored_in) * 32 / i64::from(bits),
        Some(bits) => {
            return Err(format!(
                "{prefix}: quantized MLA projection has a non-positive width of {bits} bits"
            ));
        }
        None => i64::from(stored_in),
    };
    let got = [i64::from(got_heads), i64::from(got_out), logical_in];
    let want = [heads, out, input].map(|d| i64::try_from(d).unwrap_or(i64::MAX));
    if got == want {
        return Ok(());
    }
    let axis = ["head count", "output width", "input width"]
        .iter()
        .zip(got.iter().zip(want.iter()))
        .find(|(_, (g, w))| g != w)
        .map_or("shape", |(name, _)| *name);
    let packing = match packed_bits {
        Some(bits) => {
            format!(" (input width {logical_in} unpacked from {stored_in} at {bits}-bit)")
        }
        None => String::new(),
    };
    Err(format!(
        "unexpected {prefix}.weight shape {weight_shape:?}{packing}: the config implies a \
         per-head plane of [{heads}, {out}, {input}] ([heads, out, in]), and the {axis} \
         disagrees. MLX would throw on the mismatch at the first forward, and that throw \
         crosses the cxx bridge as an uncatchable abort rather than a load error."
    ))
}

/// Refuse a dense MLA per-head plane that is not a 3-D floating-point tensor.
///
/// The dense forward runs `swap_axes` / `transpose_axes` over the last two
/// axes and `matmul` against an activation; a 1-D or 2-D plane, or an integer
/// one, makes MLX throw there, uncatchably. Only `f32`, `f16` and `bf16` pass:
/// the dtypes MLX computes a GPU matmul in.
///
/// Used by: [`MultiLinear::from_weights`] (dense branch),
///          [`RegularMultiLinear::check_dims`], and the dense branch of the
///          consuming crate's `kimi_linear::MultiLinear::from_weights`
pub fn check_dense_mla_plane(prefix: &str, weight: &MlxArray) -> Result<(), String> {
    let shape = ffi::array_shape(weight);
    if shape.len() != 3 {
        return Err(format!(
            "unexpected {prefix}.weight shape {shape:?}: a dense MLA per-head projection must \
             be 3-D [heads, out, in]"
        ));
    }
    let dt = ffi::array_dtype(weight);
    if !dtype::is_float(dt) {
        return Err(format!(
            "unexpected {prefix}.weight dtype {}: a dense MLA per-head projection must be \
             float32, float16 or bfloat16",
            dtype::name(dt)
        ));
    }
    Ok(())
}

/// Refuse a packed quantized MLA plane whose weight is not `uint32`.
///
/// MLX's `validate_quantized_input` refuses it inside `quantized_matmul`, at
/// the first forward, where the throw is an uncatchable abort (issue #4110).
///
/// Used by: [`QuantizedMultiLinear::from_weights`] and `mla::absorb`'s
///          quantized `kv_b_proj` fold (issue #4115)
pub(crate) fn check_packed_mla_weight_dtype(weight_name: &str, dt: i32) -> Result<(), String> {
    if dt != dtype::UINT32 {
        return Err(format!(
            "unexpected {weight_name} dtype {}: a packed quantized MLA projection must be uint32",
            dtype::name(dt)
        ));
    }
    Ok(())
}

/// The config dims a DeepSeek-style MLA `embed_q` / `unembed_out` pair is
/// checked against.
///
/// `embed_q` is `[heads, kv_lora_rank, qk_nope]`: forward maps the no-RoPE
/// query (`qk_nope` wide) into the latent, and the untransposed forward maps
/// the latent back to keys. `unembed_out` is `[heads, v_head, kv_lora_rank]`:
/// it maps the latent attention output (or the latent itself, for values) to
/// `v_head`. Widths are logical, unpacked for a quantized plane.
///
/// Used by: [`MultiLinear::load_mla_pair`] and the consuming crate's
///          `kimi_linear::MultiLinear::load_mla_pair`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlaPlaneDims {
    pub heads: usize,
    pub kv_lora_rank: usize,
    pub qk_nope: usize,
    pub v_head: usize,
}

impl MlaPlaneDims {
    /// `embed_q`'s `[heads, out, in]`.
    #[must_use]
    pub const fn embed_q(&self) -> (usize, usize, usize) {
        (self.heads, self.kv_lora_rank, self.qk_nope)
    }

    /// `unembed_out`'s `[heads, out, in]`.
    #[must_use]
    pub const fn unembed_out(&self) -> (usize, usize, usize) {
        (self.heads, self.v_head, self.kv_lora_rank)
    }
}

impl QuantizedMultiLinear {
    /// Check the loaded plane against the config's `[heads, out, in]`, with
    /// `in` the logical (unpacked) input width at the plane's resolved bits.
    /// See [`check_mla_plane_dims`].
    pub fn check_dims(
        &self,
        prefix: &str,
        heads: usize,
        out: usize,
        input: usize,
    ) -> Result<(), String> {
        let shape = ffi::array_shape(&self.weight);
        check_mla_plane_dims(prefix, &shape, Some(self.bits), heads, out, input)
    }
}

impl RegularMultiLinear {
    /// Check the plane is a 3-D float tensor of the config's
    /// `[heads, out, in]`. See [`check_dense_mla_plane`] and
    /// [`check_mla_plane_dims`].
    pub fn check_dims(
        &self,
        prefix: &str,
        heads: usize,
        out: usize,
        input: usize,
    ) -> Result<(), String> {
        check_dense_mla_plane(prefix, &self.weight)?;
        let shape = ffi::array_shape(&self.weight);
        check_mla_plane_dims(prefix, &shape, None, heads, out, input)
    }
}

impl MultiLinear {
    /// Check the loaded plane against the `[heads, out, in]` its model's
    /// config implies (issue #4115). Every family that loads one of these
    /// planes calls it right after loading, with the dims its own forward
    /// uses the plane at.
    pub fn check_dims(
        &self,
        prefix: &str,
        heads: usize,
        out: usize,
        input: usize,
    ) -> Result<(), String> {
        match self {
            MultiLinear::Quantized(q) => q.check_dims(prefix, heads, out, input),
            MultiLinear::Regular(r) => r.check_dims(prefix, heads, out, input),
        }
    }

    /// [`Self::from_weights`], then [`Self::check_dims`] against the
    /// `[heads, out, in]` the caller's forward uses the plane at.
    ///
    /// Used by: [`Self::load_mla_pair`], DeepSeek V4 (`wo_a`), DeepSeek V4.1
    ///          (`o_a_proj`), Omoikane (`embed_q` / `unembed_out`)
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights_checked(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        heads: usize,
        out: usize,
        input: usize,
    ) -> Result<Self, String> {
        let plane = Self::from_weights(weights, prefix, group_size, bits)?;
        plane.check_dims(prefix, heads, out, input)?;
        Ok(plane)
    }

    /// Load `{prefix}.embed_q` and `{prefix}.unembed_out` with
    /// [`Self::from_weights`] and check each against `dims`.
    ///
    /// Used by: DeepSeek V3, DeepSeek V3.2, GLM4 MoE Lite, LongCat Flash
    ///          NGram
    pub fn load_mla_pair(
        weights: &crate::weights::WeightMap,
        prefix: &str,
        group_size: i32,
        bits: i32,
        dims: MlaPlaneDims,
    ) -> Result<(Self, Self), String> {
        let (h, o, i) = dims.embed_q();
        let embed_q = Self::from_weights_checked(
            weights,
            &format!("{prefix}.embed_q"),
            group_size,
            bits,
            h,
            o,
            i,
        )?;
        let (h, o, i) = dims.unembed_out();
        let unembed_out = Self::from_weights_checked(
            weights,
            &format!("{prefix}.unembed_out"),
            group_size,
            bits,
            h,
            o,
            i,
        )?;
        Ok((embed_q, unembed_out))
    }

    /// Check an already-loaded `embed_q` / `unembed_out` pair against `dims`.
    ///
    /// Used by: the shared bailing MLA layer (Bailing MoE V3, Bailing hybrid),
    ///          whose pair comes from either loaded planes or a split
    ///          `kv_b_proj`
    pub fn check_mla_pair(
        embed_q: &Self,
        unembed_out: &Self,
        prefix: &str,
        dims: MlaPlaneDims,
    ) -> Result<(), String> {
        let (h, o, i) = dims.embed_q();
        embed_q.check_dims(&format!("{prefix}.embed_q"), h, o, i)?;
        let (h, o, i) = dims.unembed_out();
        unembed_out.check_dims(&format!("{prefix}.unembed_out"), h, o, i)
    }
}

#[cfg(test)]
#[path = "layers_mla_plane_tests.rs"]
mod tests;
