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

//! The checkpoint cross-check of an LFM2 / LFM2-MoE short-conv hybrid
//! (issue #4200).
//!
//! The threaded conv tail `[L, K-1, channels]` is allocated from
//! `config.json` alone, so a hostile `conv_L_cache` would size it without
//! limit; here every short-conv layer's tensors must match the config, which
//! bounds the state by the conv weight the checkpoint actually stores.

use std::collections::HashMap;

use super::config::{Config, WeightScheme};
use super::recurrent_checkpoint::{
    is_packed_projection, is_projection, module_quant, validate_affine_metadata,
};
use super::recurrent_config::MixerKind;

/// Check every short-conv layer's `conv.*` tensors against the config.
pub(super) fn validate_checkpoint(
    c: &Config,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let sc = c
        .short_conv
        .as_ref()
        .expect("a short-conv config carries a ShortConvConfig");
    if !matches!(c.weight_scheme, WeightScheme::Lfm2 | WeightScheme::Lfm2Moe) {
        return Err(format!(
            "an LFM2 short-conv config cannot use the {:?} weight scheme",
            c.weight_scheme
        ));
    }
    sc.validate()?;
    let (h, ch, k) = (c.hidden, sc.channels, sc.kernel);
    let fused = ch
        .checked_mul(3)
        .ok_or("the lfm2 short-conv in_proj width overflows")?;
    let quant = c.quantization.as_ref();
    let root = crate::checkpoint_root::CheckpointRoot::resolve(c.weight_scheme, &|name| {
        shapes.contains_key(name)
    })?;
    let stem = crate::weight_names::scheme_names(c.weight_scheme).layer_stem;
    let shape = |name: &str| -> Result<&Vec<usize>, String> {
        shapes
            .get(name)
            .ok_or_else(|| format!("checkpoint has no tensor {name}"))
    };
    let proj = |name: &str, out: usize, in_: usize| -> Result<(), String> {
        let got = shape(name)?;
        let quant = module_quant(quant, name);
        let quant = quant.as_ref();
        if !is_projection(got, out, in_, quant) {
            return Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies [{out}, {in_}]"
            ));
        }
        if let Some(q) = quant.filter(|_| is_packed_projection(got, &[], out, in_, quant)) {
            validate_affine_metadata(shapes, name, &[], out, in_, q)?;
        }
        Ok(())
    };
    let mut found = false;
    for li in (0..c.n_layers).filter(|&li| c.layer_mixer(li) == MixerKind::ShortConv) {
        found = true;
        let p = root.name(&format!("{stem}{li}.conv."));
        proj(&format!("{p}in_proj.weight"), fused, h)?;
        proj(&format!("{p}out_proj.weight"), h, ch)?;
        let conv = format!("{p}conv.weight");
        let got = shape(&conv)?;
        // The torch `[C, 1, K]` and the MLX `[C, K, 1]` layouts hold the same
        // bytes; the loader reshapes the latter.
        if got.as_slice() != [ch, 1, k] && got.as_slice() != [ch, k, 1] {
            return Err(format!(
                "checkpoint tensor {conv} has shape {got:?}, config.json implies [{ch}, {k}, 1] \
                 (conv_L_cache = {k})"
            ));
        }
        let bias = format!("{p}conv.bias");
        match (sc.bias, shapes.get(&bias)) {
            (true, Some(got)) if got.as_slice() == [ch] => {}
            (true, got) => {
                return Err(format!(
                    "checkpoint tensor {bias} has shape {got:?}, config.json implies [{ch}]"
                ));
            }
            (false, Some(_)) => {
                return Err(format!(
                    "checkpoint has {bias} but config.json sets conv_bias = false"
                ));
            }
            (false, None) => {}
        }
    }
    if !found {
        return Err("an LFM2 short-conv config declares no conv layer".into());
    }
    Ok(())
}
