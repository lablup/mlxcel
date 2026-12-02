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

//! FP8 E4M3 storage for the paged KV pool (issue #3666).
//!
//! The pinned MLX has no float8 dtype; it stores E4M3 in `uint8` through
//! `to_fp8` / `from_fp8`. A pool switched to [`PagedKvDtype::Fp8E4m3`] keeps
//! its K and V slabs as those bytes with one scalar scale per layer and side:
//!
//! * the float entry points ([`PagedBlockPool::write_prefill`],
//!   [`PagedBlockPool::write_decode_rows`], and a float block handed to
//!   [`PagedBlockPool::write_block`]) encode `to_fp8(x / scale)` once per call;
//! * bytes already in E4M3 (a copy-on-write fork, a transferred block) are
//!   written as they are, so a block copy never re-encodes;
//! * [`PagedBlockPool::gather_visible`] decodes `from_fp8(b) * scale` back to
//!   the dtype the layer was written in;
//! * the fused v2 decode kernel loads the bytes directly (its fp8 port) with
//!   the K scale folded into the attention scale and the V scale applied to
//!   the output; the v1 kernel and cascade have no fp8 port and decline.
//!
//! Scales are 1.0 unless the checkpoint carries per-layer `k_scale` /
//! `v_scale` tensors, which is what vLLM does when they are absent.

use cxx::UniquePtr;

use crate::dtype;
use crate::ffi;
use crate::ffi::MlxArray;

use super::PagedBlockPool;

/// Encoded K and V (`None` = already in storage form).
type EncodedPair = (Option<UniquePtr<MlxArray>>, Option<UniquePtr<MlxArray>>);

/// Storage dtype of the paged pool's main K/V slabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PagedKvDtype {
    /// The dtype of the first write (f16/bf16 for the live flow), unchanged
    /// from before issue #3666.
    #[default]
    Native,
    /// FP8 E4M3 bytes (`uint8`) with a per-layer scalar scale.
    Fp8E4m3,
}

impl PagedKvDtype {
    /// Bytes per stored element, or `None` when it follows the first write.
    #[must_use]
    pub const fn element_bytes(self) -> Option<u64> {
        match self {
            Self::Native => None,
            Self::Fp8E4m3 => Some(1),
        }
    }

    /// Operator-facing name (`fp8_e4m3`, or `native`).
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Fp8E4m3 => "fp8_e4m3",
        }
    }
}

/// Per-layer dequantization scale of an FP8 pool: stored value times scale is
/// the real K (or V).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedKvScale {
    pub k: f32,
    pub v: f32,
}

impl Default for PagedKvScale {
    fn default() -> Self {
        Self { k: 1.0, v: 1.0 }
    }
}

fn valid_scale(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

/// Check per-layer FP8 scales against a pool of `num_layers` layers: one
/// entry per layer, every K and V scale finite and positive.
///
/// # Errors
///
/// Names the length mismatch or the first bad layer.
pub fn validate_paged_kv_scales(scales: &[PagedKvScale], num_layers: usize) -> Result<(), String> {
    if scales.len() != num_layers {
        return Err(format!(
            "got {} per-layer scales for {num_layers} layers",
            scales.len()
        ));
    }
    if let Some((layer, bad)) = scales
        .iter()
        .enumerate()
        .find(|(_, s)| !valid_scale(s.k) || !valid_scale(s.v))
    {
        return Err(format!(
            "layer {layer} scale {bad:?} must be finite and positive"
        ));
    }
    Ok(())
}

impl PagedBlockPool {
    /// Choose the pool's K/V storage dtype and, for FP8, the per-layer scales
    /// (`None` = 1.0 everywhere).
    ///
    /// Must be called before any layer has storage, like the slab size: the
    /// dtype is baked into the slabs. Turbo layouts own per-page sidecars that
    /// assume float main storage, so FP8 is refused there.
    pub fn set_kv_dtype(
        &mut self,
        kv_dtype: PagedKvDtype,
        scales: Option<&[PagedKvScale]>,
    ) -> Result<(), String> {
        let num_layers = self.layout.num_layers;
        if kv_dtype != self.kv_dtype && self.pool_meta.iter().any(Option::is_some) {
            return Err(format!(
                "PagedBlockPool::set_kv_dtype: cannot switch to {} after a layer has storage",
                kv_dtype.label()
            ));
        }
        if kv_dtype == PagedKvDtype::Fp8E4m3 && self.is_turbo_mode() {
            return Err(
                "PagedBlockPool::set_kv_dtype: fp8_e4m3 storage is not available for a Turbo layout"
                    .to_string(),
            );
        }
        let scales = match scales {
            Some(scales) => {
                validate_paged_kv_scales(scales, num_layers)
                    .map_err(|e| format!("PagedBlockPool::set_kv_dtype: {e}"))?;
                scales.to_vec()
            }
            None => vec![PagedKvScale::default(); num_layers],
        };
        self.kv_dtype = kv_dtype;
        self.kv_scales = scales;
        // The kernels the plan cache would replay depend on the dtype.
        self.invalidate_decode_plan_cache();
        Ok(())
    }

    /// The pool's K/V storage dtype.
    #[must_use]
    pub fn kv_dtype(&self) -> PagedKvDtype {
        self.kv_dtype
    }

    /// Whether the pool stores FP8 E4M3.
    #[must_use]
    pub fn is_fp8(&self) -> bool {
        self.kv_dtype == PagedKvDtype::Fp8E4m3
    }

    /// Dequantization scale of `layer_idx` (1.0 for a native pool).
    #[must_use]
    pub fn kv_scale(&self, layer_idx: usize) -> PagedKvScale {
        self.kv_scales.get(layer_idx).copied().unwrap_or_default()
    }

    /// Encode a float K or V tensor to the pool's storage. `None` means the
    /// input is already in storage form (a native pool, or E4M3 bytes) and is
    /// written as it is. The first float write of a layer records its dtype,
    /// which is what the gather path decodes back to.
    pub(super) fn encode_kv(
        &mut self,
        layer_idx: usize,
        x: &MlxArray,
        is_value: bool,
    ) -> Result<Option<UniquePtr<MlxArray>>, String> {
        if self.kv_dtype != PagedKvDtype::Fp8E4m3 {
            return Ok(None);
        }
        let dt = ffi::array_dtype(x);
        if dt == dtype::UINT8 {
            return Ok(None);
        }
        if !matches!(dt, dtype::FLOAT16 | dtype::BFLOAT16 | dtype::FLOAT32) {
            return Err(format!(
                "PagedBlockPool: fp8_e4m3 storage takes float K/V, got dtype {dt}"
            ));
        }
        if let Some(slot) = self.kv_compute_dtype.get_mut(layer_idx)
            && slot.is_none()
        {
            *slot = Some(dt);
        }
        let scale = self.kv_scale(layer_idx);
        let s = if is_value { scale.v } else { scale.k };
        Ok(Some(if s == 1.0 {
            ffi::to_fp8(x)
        } else {
            let inv = ffi::full_f32(&[1], 1.0 / s, dt);
            ffi::to_fp8(&ffi::multiply(x, &inv))
        }))
    }

    /// [`Self::encode_kv`] for a K/V pair.
    pub(super) fn encode_kv_pair(
        &mut self,
        layer_idx: usize,
        k: &MlxArray,
        v: &MlxArray,
    ) -> Result<EncodedPair, String> {
        Ok((
            self.encode_kv(layer_idx, k, false)?,
            self.encode_kv(layer_idx, v, true)?,
        ))
    }

    /// The dtype `layer_idx` decodes to: the dtype of its first float write,
    /// f16 when it only ever received E4M3 bytes.
    #[must_use]
    pub fn kv_compute_dtype(&self, layer_idx: usize) -> i32 {
        self.kv_compute_dtype
            .get(layer_idx)
            .copied()
            .flatten()
            .unwrap_or(dtype::FLOAT16)
    }

    /// Decode stored E4M3 bytes of `layer_idx` back to its compute dtype,
    /// applying the layer's scale. A native pool returns `None` (nothing to
    /// decode).
    pub(super) fn decode_kv(
        &self,
        layer_idx: usize,
        stored: &MlxArray,
        is_value: bool,
    ) -> Option<UniquePtr<MlxArray>> {
        if self.kv_dtype != PagedKvDtype::Fp8E4m3 || ffi::array_dtype(stored) != dtype::UINT8 {
            return None;
        }
        let out_dtype = self.kv_compute_dtype(layer_idx);
        let decoded = ffi::from_fp8(stored, out_dtype);
        let scale = self.kv_scale(layer_idx);
        let s = if is_value { scale.v } else { scale.k };
        Some(if s == 1.0 {
            decoded
        } else {
            let s_arr = ffi::full_f32(&[1], s, out_dtype);
            ffi::multiply(&decoded, &s_arr)
        })
    }

    /// The `(attention scale, output multiplier)` a fused launch over an FP8
    /// layer uses: the K scale folds into the softmax scale (`q . (k * s_k)
    /// = s_k * (q . k)`), and the V scale multiplies the attention output,
    /// which is linear in V. `None` output multiplier means 1.0.
    pub(super) fn fused_scales(&self, layer_idx: usize, scale: f32) -> (f32, Option<f32>) {
        if !self.is_fp8() {
            return (scale, None);
        }
        let s = self.kv_scale(layer_idx);
        (scale * s.k, (s.v != 1.0).then_some(s.v))
    }
}

/// Say once per process that a fused decode step read an FP8 pool through the
/// fp8 v2 kernel, so a server log shows the kernel actually ran (#3666).
pub(super) fn log_fp8_fused_once(layer_idx: usize, batch: usize) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            layer_idx,
            batch,
            "paged decode: fused v2 launch over an fp8_e4m3 pool (fp8 kernel port)"
        );
    });
}

/// Multiply a fused decode output by the V scale when it is not 1.0.
pub(super) fn apply_v_scale(out: UniquePtr<MlxArray>, v_scale: Option<f32>) -> UniquePtr<MlxArray> {
    match v_scale {
        Some(s) => {
            let s_arr = ffi::full_f32(&[1], s, ffi::array_dtype(&out));
            ffi::multiply(&out, &s_arr)
        }
        None => out,
    }
}

#[cfg(test)]
#[path = "paged_fp8_tests.rs"]
mod tests;
