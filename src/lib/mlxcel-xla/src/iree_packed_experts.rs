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

//! Loader side of the packed MoE expert bank (issue #3585).
//!
//! Both engines (`IreeLlama::load` and the ragged batch loader) call
//! [`resolve_packed_experts`] once, after the projection packing decision and
//! before the argument list is fixed, so the emitted graphs and the uploaded
//! buffers read the same `Config::packed_experts` flag. The bank stays packed only
//! when every expert tensor the specs name is an MLX `U32` weight with f16 or bf16
//! metadata that agrees with any other packed projection; otherwise the loader
//! dequantizes the bank at load exactly as before, with one warning.

use std::path::Path;

use safetensors::Dtype;

use super::{RuntimeConfig, checkpoint_tensor_dtypes, packed_scale_dtype};
use crate::emitter::{PACKED_EXPERTS_ENV, packed_experts_requested};
use crate::weights::{QuantPart, WeightSpec};

/// Decide the packed expert bank for `cfg` on `device` and record it (with the
/// metadata dtype it implies) in the config.
pub(super) fn resolve_packed_experts(model_dir: &Path, cfg: &mut RuntimeConfig, device: &str) {
    if !cfg.supports_packed_experts() || !packed_experts_requested(device) {
        return;
    }
    cfg.set_packed_experts(true);
    match packed_expert_scale_dtype(model_dir, cfg) {
        Ok(dtype) => cfg.set_quant_scale_dtype(dtype),
        Err(error) => {
            eprintln!(
                "mlxcel: cannot keep the MoE expert bank packed ({error}); dequantizing it at \
                 load instead (set {PACKED_EXPERTS_ENV}=dequant to skip this check)"
            );
            cfg.set_packed_experts(false);
        }
    }
}

/// The single scale dtype of every packed part once the bank is packed, or why
/// the bank cannot stay packed: a packed weight that is not `U32`, or metadata
/// that is missing, not f16 / bf16, or mixed.
fn packed_expert_scale_dtype(
    model_dir: &Path,
    cfg: &RuntimeConfig,
) -> Result<crate::emitter::QuantScaleDtype, String> {
    let packed: Vec<String> = cfg
        .weight_specs()
        .into_iter()
        .filter_map(|spec| match spec {
            WeightSpec::QuantRaw {
                name,
                part: QuantPart::Packed,
            } => Some(name),
            _ => None,
        })
        .collect();
    let dtypes = checkpoint_tensor_dtypes(model_dir, cfg, &packed)?;
    for name in &packed {
        match dtypes.get(name) {
            Some(Dtype::U32) => {}
            Some(other) => return Err(format!("{name} is {other:?}, not an MLX-packed U32")),
            None => return Err(format!("{name} is missing from the checkpoint")),
        }
    }
    packed_scale_dtype(model_dir, cfg)
}
