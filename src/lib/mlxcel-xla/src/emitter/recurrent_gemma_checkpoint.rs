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

//! Cross-check a RecurrentGemma config against its checkpoint tensors
//! (issue #3356).

use std::collections::HashMap;

use super::config::Config;

/// Cross-check a RecurrentGemma config against its checkpoint tensors.
///
/// `RgLruConfig::validate` bound the arithmetic; the checkpoint is the real
/// upper bound on every shape the graph will read. Called from
/// [`Config::from_json`](super::config::Config::from_json).
pub(crate) fn validate_checkpoint(
    c: &Config,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<(), String> {
    let rg = c
        .rglru
        .as_ref()
        .ok_or("a RecurrentGemma config has RgLruConfig")?;
    let h = c.hidden;
    let (d, n) = (rg.lru_width, rg.n_heads);
    let w = rg.block_width();
    let k = rg.conv_kernel;
    let shape = |name: &str| -> Result<&Vec<usize>, String> {
        shapes
            .get(name)
            .ok_or_else(|| format!("checkpoint has no tensor {name}"))
    };
    let expect = |name: &str, want: &[usize]| -> Result<(), String> {
        let got = shape(name)?;
        if got.as_slice() == want {
            Ok(())
        } else {
            Err(format!(
                "checkpoint tensor {name} has shape {got:?}, config.json implies {want:?}"
            ))
        }
    };
    let proj = |name: &str, out: usize, in_: usize| expect(name, &[out, in_]);
    expect("model.embed_tokens.weight", &[c.vocab, h])?;
    expect("model.final_norm.weight", &[h])?;
    for li in 0..c.n_layers {
        let p = format!("model.layers.{li}.");
        expect(&format!("{p}temporal_pre_norm.weight"), &[h])?;
        expect(&format!("{p}channel_pre_norm.weight"), &[h])?;
        for (name, out, in_) in [
            ("mlp_block.gate_proj", c.inter, h),
            ("mlp_block.up_proj", c.inter, h),
            ("mlp_block.down_proj", h, c.inter),
        ] {
            proj(&format!("{p}{name}.weight"), out, in_)?;
            expect(&format!("{p}{name}.bias"), &[out])?;
        }
        if c.layer_mixer(li).has_attention() {
            let m = format!("{p}temporal_block.");
            for (name, out, in_) in [
                ("q_proj", c.n_q * c.head_dim, h),
                ("k_proj", c.n_kv * c.head_dim, h),
                ("v_proj", c.n_kv * c.head_dim, h),
                ("o_proj", h, c.n_q * c.head_dim),
            ] {
                proj(&format!("{m}{name}.weight"), out, in_)?;
                if c.qkv_bias && name != "o_proj" {
                    expect(&format!("{m}{name}.bias"), &[out])?;
                }
            }
            expect(&format!("{m}o_proj.bias"), &[h])?;
            continue;
        }
        let m = format!("{p}temporal_block.");
        proj(&format!("{m}linear_x.weight"), d, h)?;
        expect(&format!("{m}linear_x.bias"), &[d])?;
        proj(&format!("{m}linear_y.weight"), d, h)?;
        expect(&format!("{m}linear_y.bias"), &[d])?;
        // torch stores the depthwise conv as `[C, 1, K]`; an MLX conversion may
        // keep `[C, K, 1]` (same bytes).
        let conv = format!("{m}conv_1d.weight");
        let conv_shape = shape(&conv)?.as_slice();
        if conv_shape != [d, 1, k] && conv_shape != [d, k, 1] {
            return Err(format!(
                "checkpoint tensor {conv} has shape {conv_shape:?}, config.json implies [{d}, 1, {k}]"
            ));
        }
        expect(&format!("{m}conv_1d.bias"), &[d])?;
        proj(&format!("{m}linear_out.weight"), h, d)?;
        expect(&format!("{m}linear_out.bias"), &[h])?;
        let g = format!("{m}rg_lru.");
        expect(&format!("{g}input_gate_weight"), &[n, w, w])?;
        expect(&format!("{g}input_gate_bias"), &[n, w])?;
        expect(&format!("{g}recurrent_gate_weight"), &[n, w, w])?;
        expect(&format!("{g}recurrent_gate_bias"), &[n, w])?;
        expect(&format!("{g}recurrent_param"), &[d])?;
    }
    Ok(())
}
