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

//! Omoikane attention: a short depthwise convolution followed by an f32 delta
//! recurrence, or absorbed MLA with rotate-half RoPE and a gated readout.
use super::{ModelArgs, vector};
use crate::models::gated_delta::{
    GatedDeltaCache, HybridLayerCache, RMSNormGated, gated_delta_update,
    scaled_fast_rms_norm_no_weight,
};
use crate::models::mla_rope::MlaRope;
use crate::models::raon1_nano::checked_linear;
use mlxcel_core as mx;
use mx::cache::LayerState;
use mx::layers::{KVCache, MlaPlaneDims, MultiLinear, RMSNorm, RegularMultiLinear, UnifiedLinear};
use mx::utils::{materialized_state_tail, silu, slice_axis};
use mx::weights::WeightMap;
use mx::{MlxArray, UniquePtr};

pub(super) enum Attention {
    Gdn(Box<Gdn>),
    Mla(Box<Mla>),
}

impl Attention {
    pub(super) fn load(
        weights: &WeightMap,
        prefix: &str,
        args: &ModelArgs,
        is_mla: bool,
    ) -> Result<Self, String> {
        if is_mla {
            Ok(Self::Mla(Box::new(Mla::load(weights, prefix, args)?)))
        } else {
            Ok(Self::Gdn(Box::new(Gdn::load(weights, prefix, args)?)))
        }
    }

    pub(super) fn forward(&self, x: &MlxArray, state: &mut LayerState) -> UniquePtr<MlxArray> {
        match self {
            Self::Gdn(attn) => state
                .with_gated_delta_mut(|cache| attn.forward(x, cache))
                .expect("GDN layer requires recurrent cache"),
            Self::Mla(attn) => {
                attn.forward(x, state.as_kv_mut().expect("MLA layer requires KV cache"))
            }
        }
    }
}

pub(super) struct Gdn {
    q: UnifiedLinear,
    k: UnifiedLinear,
    v: UnifiedLinear,
    a: UnifiedLinear,
    b: UnifiedLinear,
    gate: UnifiedLinear,
    output: UnifiedLinear,
    conv: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    a_log: UniquePtr<MlxArray>,
    dt_bias: UniquePtr<MlxArray>,
    norm: RMSNormGated,
    heads: i32,
    dk: i32,
    dv: i32,
    kernel: i32,
    l2: bool,
}

impl Gdn {
    fn load(weights: &WeightMap, prefix: &str, args: &ModelArgs) -> Result<Self, String> {
        let cfg = &args.gdn_config;
        let heads = cfg.num_heads;
        let key = heads * cfg.head_dim_k;
        let value = heads * cfg.head_dim_v;
        let linear = |name, out, input| {
            checked_linear(
                weights,
                &format!("{prefix}.{name}"),
                out,
                input,
                (args.group_size(), args.bits()),
            )
        };
        let vec = |name, width| vector(weights, &format!("{prefix}.{name}"), width);
        let conv = |name, width| {
            let key = format!("{prefix}.{name}_conv1d.weight");
            let w = weights.get(&key).ok_or_else(|| format!("Missing {key}"))?;
            if mx::array_shape(w) != [width as i32, cfg.short_conv_kernel as i32, 1] {
                return Err(format!("{key}: invalid depthwise convolution shape"));
            }
            Ok(w)
        };
        let fuse = |q: &MlxArray, k: &MlxArray, v: &MlxArray| {
            mx::concatenate(&mx::concatenate(q, k, 0), v, 0)
        };
        let conv = fuse(conv("q", key)?, conv("k", key)?, conv("v", value)?);
        let bias = if cfg.conv_bias {
            Some(fuse(
                vec("q_conv1d.bias", key)?,
                vec("k_conv1d.bias", key)?,
                vec("v_conv1d.bias", value)?,
            ))
        } else {
            None
        };
        let h = args.hidden_size;
        Ok(Self {
            q: linear("q_proj", key, h)?,
            k: linear("k_proj", key, h)?,
            v: linear("v_proj", value, h)?,
            gate: linear("g_proj", value, h)?,
            a: linear("a_proj", heads, h)?,
            b: linear("b_proj", heads, h)?,
            output: linear("o_proj", h, value)?,
            conv,
            conv_bias: bias,
            a_log: mx::astype(vec("A_log", heads)?, mx::dtype::FLOAT32),
            dt_bias: mx::astype(vec("dt_bias", heads)?, mx::dtype::FLOAT32),
            norm: RMSNormGated::new(
                mx::copy(vec("o_norm.weight", cfg.head_dim_v)?),
                args.rms_norm_eps,
            ),
            heads: heads as i32,
            dk: cfg.head_dim_k as i32,
            dv: cfg.head_dim_v as i32,
            kernel: cfg.short_conv_kernel as i32,
            l2: cfg.qk_l2norm,
        })
    }

    fn forward(&self, x: &MlxArray, cache: &mut GatedDeltaCache) -> UniquePtr<MlxArray> {
        let shape = mx::array_shape(x);
        let (batch, s) = (shape[0], shape[1]);
        let key = self.heads * self.dk;
        let value = self.heads * self.dv;
        let channels = 2 * key + value;
        let qk = mx::concatenate(&self.q.forward(x), &self.k.forward(x), -1);
        let qkv = mx::concatenate(&qk, &self.v.forward(x), -1);
        let keep = self.kernel - 1;
        let input = if keep > 0 {
            let window = cache
                .conv_state
                .take()
                .unwrap_or_else(|| mx::zeros(&[batch, keep, channels], mx::array_dtype(&qkv)));
            let input = mx::concatenate(&window, &qkv, 1);
            cache.conv_state = Some(materialized_state_tail(&input, keep));
            input
        } else {
            qkv
        };
        let conv = mx::conv1d(&input, &self.conv, 1, 0, 1, channels);
        let conv = match &self.conv_bias {
            Some(bias) => mx::add(&conv, bias),
            None => conv,
        };
        let conv = mx::astype(&silu(&conv), mx::dtype::FLOAT32);
        let split = |start, end, d| {
            mx::reshape(
                &slice_axis(&conv, -1, start, end),
                &[batch, s, self.heads, d],
            )
        };
        let normalize = |x: UniquePtr<MlxArray>| {
            if self.l2 {
                let dk = self.dk as f32;
                scaled_fast_rms_norm_no_weight(&x, dk.sqrt().recip(), 1e-12 / dk)
            } else {
                x
            }
        };
        let q = normalize(split(0, key, self.dk));
        let k = normalize(split(key, 2 * key, self.dk));
        let v = split(2 * key, channels, self.dv);
        let (out, state) = gated_delta_update(
            &q,
            &k,
            &v,
            &mx::astype(&self.a.forward(x), mx::dtype::FLOAT32),
            &mx::astype(&self.b.forward(x), mx::dtype::FLOAT32),
            &self.a_log,
            &self.dt_bias,
            cache.state_cache.as_deref(),
            None,
        );
        cache.state_cache = Some(state);
        cache.advance(s);
        let gate = mx::reshape(&self.gate.forward(x), &[batch, s, self.heads, self.dv]);
        let out = self.norm.forward(&out, Some(&gate));
        self.output.forward(&mx::astype(
            &mx::reshape(&out, &[batch, s, value]),
            mx::array_dtype(x),
        ))
    }
}

pub(super) struct Mla {
    q_a: UnifiedLinear,
    q_norm: RMSNorm,
    q_b: UnifiedLinear,
    kv_a: UnifiedLinear,
    kv_norm: RMSNorm,
    embed_q: MultiLinear,
    unembed_out: MultiLinear,
    gate: UnifiedLinear,
    output: UnifiedLinear,
    rope: MlaRope,
    heads: i32,
    nope: i32,
    rotary: i32,
    rank: i32,
    value: i32,
}

impl Mla {
    fn load(weights: &WeightMap, prefix: &str, args: &ModelArgs) -> Result<Self, String> {
        let cfg = &args.mla_config;
        let (heads, nope, rotary, rank, value) = (
            cfg.num_heads,
            cfg.qk_nope_head_dim,
            cfg.qk_rope_head_dim,
            cfg.kv_lora_rank,
            cfg.v_head_dim,
        );
        let quant = (args.group_size(), args.bits());
        let linear = |name, out, input| {
            checked_linear(weights, &format!("{prefix}.{name}"), out, input, quant)
        };
        let norm = |name, width| {
            vector(weights, &format!("{prefix}.{name}.weight"), width)
                .map(|w| RMSNorm::new(mx::copy(w), args.rms_norm_eps))
        };
        let (embed_q, unembed_out) = if weights.contains_key(&format!("{prefix}.kv_b_proj.weight"))
        {
            let rows = heads * (nope + value);
            let kv = linear("kv_b_proj", rows, rank)?.dequantized_weight();
            // `checked_linear` reads only the first and last axes, so a 3-D or
            // integer dense plane would pass it and then throw inside the
            // reshape below or the first `matmul`, uncatchably (issue #4115).
            let shape = mx::array_shape(&kv);
            if shape != [rows as i32, rank as i32] || !mx::dtype::is_float(mx::array_dtype(&kv)) {
                return Err(format!(
                    "unexpected {prefix}.kv_b_proj.weight shape {shape:?} dtype {}: expected a \
                     float [{rows}, {rank}] matrix to split into embed_q / unembed_out",
                    mx::dtype::name(mx::array_dtype(&kv))
                ));
            }
            let kv = mx::reshape(&kv, &[heads as i32, (nope + value) as i32, rank as i32]);
            let keys = slice_axis(&kv, 1, 0, nope as i32);
            let values = slice_axis(&kv, 1, nope as i32, -1);
            (
                MultiLinear::Regular(RegularMultiLinear {
                    weight: mx::transpose_axes(&keys, &[0, 2, 1]),
                }),
                MultiLinear::Regular(RegularMultiLinear { weight: values }),
            )
        } else {
            // Checked after loading, so a quantized plane's input width is
            // compared unpacked at its resolved bits (issue #4115).
            MultiLinear::load_mla_pair(
                weights,
                prefix,
                quant.0,
                quant.1,
                MlaPlaneDims {
                    heads,
                    kv_lora_rank: rank,
                    qk_nope: nope,
                    v_head: value,
                },
            )?
        };
        let hidden = args.hidden_size;
        Ok(Self {
            q_a: linear("q_a_proj", cfg.q_lora_rank, hidden)?,
            q_norm: norm("q_a_layernorm", cfg.q_lora_rank)?,
            q_b: linear("q_b_proj", heads * (nope + rotary), cfg.q_lora_rank)?,
            kv_a: linear("kv_a_proj_with_mqa", rank + rotary, hidden)?,
            kv_norm: norm("kv_a_layernorm", rank)?,
            embed_q,
            unembed_out,
            gate: linear("o_gate_proj", heads * value, hidden)?,
            output: linear("o_proj", hidden, heads * value)?,
            rope: MlaRope::plain(rotary, cfg.rope_theta),
            heads: heads as i32,
            nope: nope as i32,
            rotary: rotary as i32,
            rank: rank as i32,
            value: value as i32,
        })
    }

    fn forward(&self, x: &MlxArray, cache: &mut KVCache) -> UniquePtr<MlxArray> {
        let shape = mx::array_shape(x);
        let (batch, s) = (shape[0], shape[1]);
        let head_dim = self.nope + self.rotary;
        let q = self.q_b.forward(&self.q_norm.forward(&self.q_a.forward(x)));
        let q = mx::transpose_axes(
            &mx::reshape(&q, &[batch, s, self.heads, head_dim]),
            &[0, 2, 1, 3],
        );
        let q_nope = slice_axis(&q, -1, 0, self.nope);
        let q_pe = self
            .rope
            .apply(&slice_axis(&q, -1, self.nope, -1), false, cache.offset);
        let kv = self.kv_a.forward(x);
        let latent = mx::expand_dims(&self.kv_norm.forward(&slice_axis(&kv, -1, 0, self.rank)), 1);
        let k_pe = mx::expand_dims(&slice_axis(&kv, -1, self.rank, -1), 1);
        let k_pe = self.rope.apply(&k_pe, false, cache.offset);
        let (latent, k_pe) = cache.update_and_fetch(latent, k_pe);
        // Upstream compares the cost of folding each query into the latent
        // space to that of materializing both K and V for the live context.
        let r = self.rank as f64;
        let d = f64::from(self.nope + self.value);
        let denom = 2. * r - d + r * d / f64::from(cache.offset);
        let absorbed = s == 1 || (denom > 0. && f64::from(s) <= r * d / denom);
        let scale = (head_dim as f32).sqrt().recip();
        let attend = |q: &MlxArray, k: &MlxArray, v: &MlxArray| {
            mx::mla::rope_folded_attention(
                q,
                &q_pe,
                k,
                &k_pe,
                v,
                scale,
                mx::mla::FoldedMask::Causal,
            )
        };
        let out = if absorbed {
            let q = self.embed_q.forward(&q_nope);
            self.unembed_out.forward(&attend(&q, &latent, &latent))
        } else {
            let k = self.embed_q.forward_no_transpose(&latent);
            let v = self.unembed_out.forward(&latent);
            attend(&q_nope, &k, &v)
        };
        let out = mx::reshape(
            &mx::transpose_axes(&out, &[0, 2, 1, 3]),
            &[batch, s, self.heads * self.value],
        );
        self.output
            .forward(&mx::multiply(&out, &mx::sigmoid(&self.gate.forward(x))))
    }
}

#[cfg(test)]
#[path = "omoikane_attention_tests.rs"]
mod tests;
