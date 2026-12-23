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

//! Multi-head latent attention (MLA) checkpoint facts (issue #4197).
//!
//! DeepSeek-style MLA caches one normalized KV latent per token and expands
//! it to per-head keys and values. A checkpoint ships that expansion in one of
//! two layouts:
//!
//! - [`KvLayout::Fused`]: the Hugging Face `kv_b_proj` (`[n_heads * (nope +
//!   v), kv_lora_rank]`), as DeepSeek-V2/V3, MiniCPM3 and Youtu-VL ship it;
//! - [`KvLayout::Split`]: the per-head `embed_q` (`[n_heads, kv_lora_rank,
//!   nope]`) and `unembed_out` (`[n_heads, v, kv_lora_rank]`) pair that the
//!   mlx-lm GLM-4.7-Flash and Kimi-Linear conversions ship instead.
//!
//! The MLX loader (`mlxcel_core::mla::decompose_kv_b_proj`) splits a fused
//! `kv_b_proj` unless the prefix already carries `embed_q`; the OpenXLA loader
//! declares the layout the checkpoint has. Both read the rule from
//! [`kv_layout`].
//!
//! The DeepSeek softmax-scale correction under YaRN ([`softmax_mscale`]) lives
//! here too, since both backends scale the MLA scores by it.

/// The fused latent expansion tensor under an attention prefix.
pub const KV_B_PROJ: &str = "kv_b_proj.weight";
/// The per-head latent-to-key expansion under an attention prefix.
pub const EMBED_Q: &str = "embed_q.weight";
/// The per-head latent-to-value expansion under an attention prefix.
pub const UNEMBED_OUT: &str = "unembed_out.weight";

/// The epsilon of the MLA latent RMSNorms (`q_a_layernorm`, `kv_a_layernorm`)
/// in the DeepSeek-style references: they construct those norms without an
/// eps, so they take the RMSNorm default `1e-6` whatever `rms_norm_eps` says
/// (DeepSeek-V2/V3, GLM-4.7-Flash, MiniCPM3, LongCat-Flash and Mistral 4).
pub const LATENT_NORM_EPS: f32 = 1e-6;

/// How a checkpoint ships an MLA layer's latent-to-key/value expansion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum KvLayout {
    /// One `kv_b_proj` per layer (the Hugging Face layout).
    #[default]
    Fused,
    /// The per-head `embed_q` / `unembed_out` pair (mlx-lm conversions).
    Split,
}

/// The expansion layout of the MLA attention at `attn_prefix` (for example
/// `model.layers.3.self_attn`), from the tensor names `has` reports.
///
/// `embed_q` wins over `kv_b_proj`, as the MLX loader leaves a prefix that
/// already carries `embed_q` untouched. `None` when neither is present.
#[must_use]
pub fn kv_layout(attn_prefix: &str, has: impl Fn(&str) -> bool) -> Option<KvLayout> {
    if has(&format!("{attn_prefix}.{EMBED_Q}")) {
        Some(KvLayout::Split)
    } else if has(&format!("{attn_prefix}.{KV_B_PROJ}")) {
        Some(KvLayout::Fused)
    } else {
        None
    }
}

/// The DeepSeek YaRN softmax-scale multiplier `m`: the MLA scores are scaled
/// by `q_head_dim^-0.5 * m * m`.
///
/// DeepSeek-V2/V3 (and the GLM-4.7-Flash and MiniCPM3 ports of the same
/// attention) multiply the softmax scale by `yarn_get_mscale(factor,
/// mscale_all_dim)^2` whenever `rope_scaling` sets a positive
/// `mscale_all_dim`; `m = 0.1 * mscale_all_dim * ln(factor) + 1`. `None` when
/// the rule does not apply: no positive `mscale_all_dim`, no `factor`, or a
/// `factor` at or below 1 (where `yarn_get_mscale` is 1). Computed in f64, as
/// the Python reference does.
#[must_use]
pub fn softmax_mscale(mscale_all_dim: Option<f64>, factor: Option<f64>) -> Option<f64> {
    let all = mscale_all_dim.filter(|value| *value > 0.0)?;
    let factor = factor.filter(|value| *value > 1.0)?;
    Some(0.1 * all * factor.ln() + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embed_q_wins_over_kv_b_proj() {
        let names = [
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.layers.0.self_attn.embed_q.weight",
            "model.layers.1.self_attn.kv_b_proj.weight",
        ];
        let has = |name: &str| names.contains(&name);
        assert_eq!(
            kv_layout("model.layers.0.self_attn", has),
            Some(KvLayout::Split)
        );
        assert_eq!(
            kv_layout("model.layers.1.self_attn", has),
            Some(KvLayout::Fused)
        );
        assert_eq!(kv_layout("model.layers.2.self_attn", has), None);
    }

    #[test]
    fn softmax_mscale_follows_the_deepseek_rule() {
        // DeepSeek-V2-Lite: factor 40, mscale_all_dim 0.707.
        let m = softmax_mscale(Some(0.707), Some(40.0)).expect("rule applies");
        assert!((m - (0.1 * 0.707 * 40f64.ln() + 1.0)).abs() < 1e-15);
        assert_eq!(softmax_mscale(None, Some(40.0)), None);
        assert_eq!(softmax_mscale(Some(0.0), Some(40.0)), None);
        assert_eq!(softmax_mscale(Some(1.0), Some(1.0)), None);
        assert_eq!(softmax_mscale(Some(1.0), None), None);
    }
}
