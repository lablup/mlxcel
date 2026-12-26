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

//! Per-layer mixer schedule and the threaded recurrent-state ABI (epic #564,
//! issue #3338).
//!
//! Every attention-only config carries `layer_mixers = [Attention; n_layers]`
//! and `ssm = None`, so it has no state tensors, a KV cache, and a FFN on every
//! layer: its graphs are unchanged. A pure Mamba config has no attention layer
//! at all, so it has no KV cache, and threads two f32 state tensors through its
//! graphs in the order [`Config::state_tensors`] lists them.

use super::config::{
    Config, NormStyle, QuantConfig, RopeScaling, SSM_DEFAULT_CHUNK_SIZE, SsmConfig, SsmKind,
    WeightScheme, check_layer_count,
};

/// The token mixer of one layer. Later units add more recurrent kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerKind {
    /// Softmax attention with a KV cache (every pre-#564 family).
    Attention,
    /// Mamba2 selective state-space mixer ([`SsmConfig`]).
    Mamba2,
    /// Mamba1 diagonal selective state-space mixer ([`SsmConfig`]).
    Mamba1,
    /// Attention and Mamba2 sharing an input norm, followed by a separate FFN.
    ParallelMamba2Attention,
    /// PLaMo 2's Mamba block: an offset-normed [`SsmKind::Plamo2`] mixer with a
    /// post-mixer norm, then the block's own SwiGLU MLP (issue #3347).
    Plamo2Mamba,
    /// RWKV7's attention-free time mix: a WKV7 matrix-valued delta rule plus the
    /// block's own token-shifted relu^2 channel mix (issue #3355).
    Rwkv7,
    /// RecurrentGemma's RG-LRU diagonal recurrence (`N = 1`, issue #3356).
    RgLru,
    /// A Qwen3-Next / Qwen3.5 GatedDeltaNet layer: a short causal conv, the
    /// gated delta-rule recurrence ([`DeltaConfig`](super::delta::DeltaConfig)),
    /// and a gated RMSNorm, followed by a dense or MoE FFN (issue #3353).
    GatedDelta,
    /// Kimi-Linear's KDA mixer: the per-channel gated delta rule with its
    /// short conv and output gate (issue #3354).
    Kda,
    /// LFM2's gated short convolution (issue #4200): `out_proj(C * conv(B * x))`
    /// over `in_proj(x) = [B, C, x]`, carrying only the conv tail
    /// ([`ShortConvConfig`](super::ssm_short_conv::ShortConvConfig)). The block
    /// then runs its dense or MoE FFN.
    ShortConv,
    /// A feed-forward-only block (no token mixer or persistent state).
    None,
}

impl MixerKind {
    /// Whether the mixer carries recurrent state (possibly alongside a KV cache).
    #[must_use]
    pub fn is_recurrent(self) -> bool {
        matches!(
            self,
            Self::Mamba2
                | Self::Mamba1
                | Self::ParallelMamba2Attention
                | Self::Plamo2Mamba
                | Self::Rwkv7
                | Self::RgLru
                | Self::GatedDelta
                | Self::Kda
                | Self::ShortConv
        )
    }

    /// Whether the mixer writes a KV cache row.
    #[must_use]
    pub fn has_attention(self) -> bool {
        matches!(self, Self::Attention | Self::ParallelMamba2Attention)
    }

    /// The HF `model_type` of the family this mixer comes from, for errors.
    #[must_use]
    pub fn family(self) -> &'static str {
        match self {
            MixerKind::Attention => "attention",
            MixerKind::Mamba2 => "mamba2",
            MixerKind::Mamba1 => "mamba",
            MixerKind::ParallelMamba2Attention => "falcon_h1",
            MixerKind::Plamo2Mamba => "plamo2",
            MixerKind::Rwkv7 => "rwkv7",
            MixerKind::RgLru => "recurrent_gemma",
            MixerKind::GatedDelta => "qwen3_next",
            MixerKind::Kda => "kimi_linear",
            MixerKind::ShortConv => "lfm2",
            MixerKind::None => "ffn",
        }
    }
}

/// Element type of one threaded state tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateElem {
    F32,
}

/// One threaded recurrent-state tensor: its graph and shim name, its
/// per-sequence shape (no batch axis), and its element type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTensorSpec {
    pub name: &'static str,
    pub dims: Vec<usize>,
    pub elem: StateElem,
}

impl Config {
    /// The mixer of layer `li`. A config whose schedule is shorter than
    /// `n_layers` (a test literal built from another config) reads as attention.
    #[must_use]
    pub fn layer_mixer(&self, li: usize) -> MixerKind {
        self.layer_mixers
            .get(li)
            .copied()
            .unwrap_or(MixerKind::Attention)
    }

    /// Whether layer `li` has a feed-forward sublayer. A pure Mamba block is
    /// `norm -> mixer -> residual` with no FFN.
    #[must_use]
    pub fn layer_has_ffn(&self, li: usize) -> bool {
        match self.weight_scheme {
            WeightScheme::NemotronH => self.layer_mixer(li) == MixerKind::None,
            // Every PLaMo 2 block, Mamba or attention, ends in a dense MLP.
            WeightScheme::Plamo2 => li < self.n_layers,
            // Every Jamba block, attention or Mamba1, ends in a dense or MoE FFN.
            WeightScheme::Jamba => li < self.n_layers,
            // Every RWKV7 block ends in its token-shifted channel mix.
            WeightScheme::Rwkv7 => li < self.n_layers,
            // Every RecurrentGemma block, RG-LRU or attention, ends in its MLP.
            WeightScheme::RecurrentGemma => li < self.n_layers,
            // Every Qwen3-Next / Qwen3.5 block, delta or attention, ends in a
            // dense or MoE FFN.
            WeightScheme::Qwen35 => li < self.n_layers,
            // Every Kimi-Linear block, KDA or MLA, ends in a dense or MoE FFN.
            WeightScheme::KimiLinear => li < self.n_layers,
            // Every LFM2 / GraniteMoeHybrid block, recurrent or attention, ends
            // in a dense or MoE FFN (issue #4200).
            WeightScheme::Lfm2 | WeightScheme::Lfm2Moe | WeightScheme::GraniteMoeHybrid => {
                li < self.n_layers
            }
            _ => {
                self.layer_mixer(li).has_attention()
                    || self.layer_mixer(li) == MixerKind::GatedDelta
            }
        }
    }

    /// Whether layer `li` is a pure SSM block, `x + mixer(norm(x))` with no
    /// FFN (Mamba, Mamba2, Nemotron-H `M`). Such a layer takes the short
    /// recurrent weight list; a recurrent layer with an FFN (Jamba) does not.
    #[must_use]
    pub fn is_ffn_free_ssm_layer(&self, li: usize) -> bool {
        matches!(self.layer_mixer(li), MixerKind::Mamba2 | MixerKind::Mamba1)
            && !self.layer_has_ffn(li)
    }

    /// Whether layer `li` normalizes the residual between its token mixer and
    /// its FFN (`post_attention_layernorm`, or Falcon-H1 / Jamba
    /// `pre_ff_layernorm`). False for a parallel block, which feeds the FFN the
    /// mixer's input norm, and for a block without a mixer or without an FFN.
    #[must_use]
    pub fn layer_has_post_mixer_norm(&self, li: usize) -> bool {
        !self.parallel_block && self.layer_has_ffn(li) && self.layer_mixer(li) != MixerKind::None
    }

    /// Whether layer `li` writes a KV cache slab: an attention layer that
    /// projects its own K/V. A KV-shared layer (Gemma 4 E2B / E4B, #4234)
    /// reads its donor's slab and owns none.
    fn owns_kv_slab(&self, li: usize) -> bool {
        self.layer_mixer(li).has_attention() && self.kv_source(li).is_none()
    }

    /// Number of slabs in the KV cache: one per visit of an attention layer
    /// that owns its K/V, so a looped layer has one per pass (issue #4280).
    /// SSM and FFN blocks and KV-shared layers have none.
    #[must_use]
    pub fn attn_layer_count(&self) -> usize {
        self.layer_visits()
            .filter(|visit| self.owns_kv_slab(visit.layer))
            .count()
    }

    /// The KV cache slab visit `visit` of [`Config::layer_visits`] reads: its
    /// own compact row, or its donor's for a KV-shared layer. Without a loop
    /// visits and layers have the same index, which is also the slab of an
    /// attention-only model without sharing.
    #[must_use]
    pub fn attn_layer_index(&self, visit: usize) -> Option<usize> {
        self.layer_visits().nth(visit)?.kv_slab
    }

    /// The KV cache slab of every visit, for a readback that names one cache
    /// row per executed layer (issue #4248).
    ///
    /// # Errors
    ///
    /// Names the first layer that reads no K/V.
    pub fn kv_layer_rows(&self) -> Result<Vec<usize>, String> {
        self.layer_visits()
            .map(|visit| {
                let li = visit.layer;
                visit.kv_slab.ok_or_else(|| {
                    format!("layer {li} has no attention, so it reads no KV cache row")
                })
            })
            .collect()
    }

    /// Number of rows in every recurrent state tensor: one per visit of a
    /// layer that carries recurrent state.
    #[must_use]
    pub fn recurrent_layer_count(&self) -> usize {
        self.layer_visits()
            .filter(|visit| visit.state_row.is_some())
            .count()
    }

    /// The row of visit `visit` of [`Config::layer_visits`] in every state
    /// tensor, or `None` for a layer without recurrent state. Without a loop
    /// it is the ordinal of the layer among the recurrent ones.
    #[must_use]
    pub fn state_layer_index(&self, visit: usize) -> Option<usize> {
        self.layer_visits().nth(visit)?.state_row
    }

    /// Whether any layer is attention, i.e. whether the graphs carry a KV cache.
    #[must_use]
    pub fn has_kv_cache(&self) -> bool {
        (0..self.n_layers).any(|li| self.layer_mixer(li).has_attention())
    }

    /// The threaded state tensors, in graph-argument order. Empty for every
    /// attention-only config. Mamba2 uses `ssm_h [L_ssm,H,P,N]`; Mamba1 uses
    /// `[L_ssm,D,N]`. Both then carry `ssm_conv [L_ssm,K-1,conv_dim]` in f32.
    /// RWKV7 threads `wkv_s [L,H,hd,hd]`, then the time-mix and channel-mix
    /// token shifts `shift_attn [L,hidden]` and `shift_ffn [L,hidden]`. An
    /// LFM2 short-conv hybrid threads only its conv tail
    /// `short_conv [L_conv,K-1,hidden]` (issue #4200). Every leading `L` axis
    /// has [`Config::recurrent_layer_count`] rows, one per visit.
    #[must_use]
    pub fn state_tensors(&self) -> Vec<StateTensorSpec> {
        let layers = self.recurrent_layer_count();
        if let Some(r) = self.rwkv7.as_ref().filter(|_| layers > 0) {
            return vec![
                StateTensorSpec {
                    name: "wkv_s",
                    dims: vec![layers, r.n_heads, r.head_dim, r.head_dim],
                    elem: StateElem::F32,
                },
                StateTensorSpec {
                    name: "shift_attn",
                    dims: vec![layers, self.hidden],
                    elem: StateElem::F32,
                },
                StateTensorSpec {
                    name: "shift_ffn",
                    dims: vec![layers, self.hidden],
                    elem: StateElem::F32,
                },
            ];
        }
        if layers == 0 {
            return Vec::new();
        }
        // An LFM2 short-conv layer carries only its conv tail `[L, K-1, C]`
        // (issue #4200), the one state tensor `RecurrentLayers` threads for it.
        if let Some(sc) = &self.short_conv {
            let mut dims = vec![layers];
            dims.extend(sc.state_dims());
            return vec![StateTensorSpec {
                name: "short_conv",
                dims,
                elem: StateElem::F32,
            }];
        }
        // A delta-rule hybrid (Qwen3-Next / Qwen3.5 GatedDeltaNet and Kimi-Linear
        // KDA, issues #3353/#3354) threads the delta-rule state
        // `[L, Hv, Dk, Dv]` first, then its short-conv tail `[L, K-1, conv_dim]`.
        // The two are independent per layer, so the order is fixed here and
        // mirrored by `RecurrentLayers`; `state_dims`/`conv_state_dims` branch on
        // the gate so the scalar (Qwen3) and per-channel (Kimi) layouts both
        // match.
        if let Some(delta) = &self.delta {
            return vec![
                StateTensorSpec {
                    name: "delta_s",
                    dims: {
                        let mut dims = vec![layers];
                        dims.extend(delta.state_dims());
                        dims
                    },
                    elem: StateElem::F32,
                },
                StateTensorSpec {
                    name: "delta_conv",
                    dims: {
                        let mut dims = vec![layers];
                        dims.extend(delta.conv_state_dims());
                        dims
                    },
                    elem: StateElem::F32,
                },
            ];
        }
        // RecurrentGemma's RG-LRU is a diagonal recurrence (`N = 1`) over
        // `lru_width` channels plus the `conv1d_width - 1` pre-conv tail
        // (issue #3356).
        if let Some(rg) = &self.rglru {
            return if layers == 0 {
                Vec::new()
            } else {
                vec![
                    StateTensorSpec {
                        name: "rglru_h",
                        dims: vec![layers, rg.lru_width, 1],
                        elem: StateElem::F32,
                    },
                    StateTensorSpec {
                        name: "rglru_conv",
                        dims: vec![layers, rg.conv_kernel - 1, rg.lru_width],
                        elem: StateElem::F32,
                    },
                ]
            };
        }
        match &self.ssm {
            Some(ssm) if layers > 0 => {
                let h_dims = match ssm.kind {
                    SsmKind::Mamba2 => {
                        vec![layers, ssm.n_heads, ssm.head_dim, ssm.state_size]
                    }
                    SsmKind::Mamba1 { .. } => {
                        vec![layers, ssm.d_inner(), ssm.state_size]
                    }
                    SsmKind::Plamo2 { .. } => {
                        vec![layers, ssm.n_heads, ssm.head_dim, ssm.state_size]
                    }
                };
                vec![
                    StateTensorSpec {
                        name: "ssm_h",
                        dims: h_dims,
                        elem: StateElem::F32,
                    },
                    StateTensorSpec {
                        name: "ssm_conv",
                        dims: vec![layers, ssm.conv_kernel - 1, ssm.conv_dim],
                        elem: StateElem::F32,
                    },
                ]
            }
            _ => Vec::new(),
        }
    }

    /// `!self.state_tensors().is_empty()`.
    #[must_use]
    pub fn has_recurrent_state(&self) -> bool {
        !self.state_tensors().is_empty()
    }

    /// Whether this config's runtime precision defaults to F32 on every device.
    /// MLA and recurrent-state configs do: an f16 recurrent state is not
    /// token-exact (on hip the single-sequence Mamba2 path drifts from the HF
    /// fp32 reference after about 16 tokens on some prompts, issue #3340).
    /// PLaMo 2 does too, including an attention-only (`mamba_enabled: false`)
    /// config, whose head-scaled Q/K norm is authored in f32 (issue #3347).
    #[must_use]
    pub fn pins_f32_precision(&self) -> bool {
        self.mla.is_some() || self.has_recurrent_state() || self.plamo2.is_some()
    }

    /// The family name of the first recurrent mixer, for error messages.
    pub(crate) fn recurrent_family(&self) -> Option<&'static str> {
        (0..self.n_layers)
            .map(|li| self.layer_mixer(li))
            .find(|mixer| mixer.is_recurrent())
            .map(MixerKind::family)
    }

    /// `Err` for a recurrent config whose gated-RMSNorm grouping is not yet
    /// settled against the reference its checkpoint was trained with (issue
    /// #3339, carry-over from #3338).
    ///
    /// The emitter, like HF's torch path (`MambaRMSNormGated(intermediate_size)`
    /// in transformers 5.12.1), normalizes over all of `d_inner`, while the
    /// original `mamba_ssm` kernel normalizes per group when `n_groups > 1`
    /// (Codestral Mamba, for one). The two agree only for a single group, so
    /// the runtime refuses a multi-group config that normalizes over the full
    /// width instead of producing silently different output. A family that
    /// normalizes per group sets `norm_group_size` to `d_inner / n_groups` and
    /// passes. The graph emitters and the HF model check keep accepting it.
    pub fn check_ssm_norm_grouping(&self) -> Result<(), String> {
        match &self.ssm {
            Some(ssm)
                if self.has_recurrent_state()
                    && ssm.n_groups > 1
                    && ssm.norm_group_size == ssm.d_inner() =>
            {
                Err(format!(
                    "{} with n_groups = {} is not supported on the OpenXLA backend yet: \
                     its gated RMSNorm grouping (over all of d_inner, as HF transformers \
                     computes it, or per group, as the mamba_ssm kernel does) is not \
                     settled against the checkpoint's reference; only n_groups = 1 runs",
                    self.recurrent_family().unwrap_or("mamba2"),
                    ssm.n_groups
                ))
            }
            _ => Ok(()),
        }
    }

    /// `Err` naming the model type when this config threads recurrent state
    /// and `graph` has no state contract yet.
    pub(crate) fn reject_recurrent(&self, graph: &str) -> Result<(), String> {
        match self.recurrent_family() {
            Some(family) if self.has_recurrent_state() => Err(format!(
                "the OpenXLA {graph} graph does not support recurrent-state models \
                 (model_type {family}); only the token prefill and the \
                 single-sequence decode thread SSM state"
            )),
            _ => Ok(()),
        }
    }
}

// The HF `config.json` reader lives in `mlxcel_model_spec::config` because the
// EOS lookup and the CLI layer count need it without the `iree` feature, and the
// MLX path reads the same module.

/// A JSON number, or one of the quoted non-finite tokens
/// `quote_non_finite_json` (private to `mlxcel_model_spec::config::parse_hf_config_json`) produces, or `null` for +inf.
/// A config float. Besides plain numbers this accepts the spellings HF uses
/// for an unbounded limit: `null`, the bare `Infinity` token (quoted by
/// `quote_non_finite_json` (private to `mlxcel_model_spec::config::parse_hf_config_json`) before parsing), and transformers 5's
/// `{"__float__": "Infinity"}` object.
pub(super) fn json_f32(value: &serde_json::Value, what: &str) -> Result<f32, String> {
    if let Some(inner) = value.as_object().and_then(|object| object.get("__float__")) {
        return json_f32(inner, what);
    }
    match value {
        serde_json::Value::Null => Ok(f32::INFINITY),
        serde_json::Value::String(text) if text == "Infinity" => Ok(f32::INFINITY),
        serde_json::Value::String(text) if text == "-Infinity" => Ok(f32::NEG_INFINITY),
        other => other
            .as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| format!("config.json `{what}` must be a number")),
    }
}

/// Build the [`Config`] of an HF `Mamba2ForCausalLM` (`model_type = "mamba2"`).
///
/// The attention fields are zero (there is no attention layer, so nothing
/// reads them); `layer_mixers` is `Mamba2` on every layer. `chunk_size` is the
/// value the #3337 lowering spike chose, not the checkpoint's training chunk.
/// The dims are cross-checked against the checkpoint tensors by
/// [`Config::validate_recurrent_checkpoint`] when the config is read from a
/// model directory.
pub(super) fn mamba2_from_json(
    v: &serde_json::Value,
    quantization: Option<QuantConfig>,
) -> Result<Config, String> {
    let get = |key: &str| v.get(key).filter(|value| !value.is_null());
    let usize_key = |keys: &[&str]| -> Result<usize, String> {
        keys.iter()
            .find_map(|key| get(key))
            .ok_or_else(|| format!("mamba2 config.json missing integer among {keys:?}"))?
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .ok_or_else(|| format!("mamba2 config.json {keys:?} must be a non-negative integer"))
    };
    let usize_or = |key: &str, default: usize| -> Result<usize, String> {
        match get(key) {
            None => Ok(default),
            Some(_) => usize_key(&[key]),
        }
    };
    let bool_or = |key: &str, default: bool| -> Result<bool, String> {
        match get(key) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("mamba2 config.json `{key}` must be a boolean")),
        }
    };

    if !bool_or("rms_norm", true)? {
        return Err("mamba2 with rms_norm = false (LayerNorm blocks) is not supported".into());
    }
    if let Some(act) = get("hidden_act")
        && act.as_str() != Some("silu")
    {
        return Err(format!(
            "mamba2 hidden_act {act} is not supported (the mixer is silu-gated)"
        ));
    }
    let hidden = usize_key(&["hidden_size"])?;
    let n_layers = check_layer_count(usize_key(&["num_hidden_layers"])?)?;
    let vocab = usize_key(&["vocab_size"])?;
    let n_heads = usize_key(&["num_heads"])?;
    let head_dim = usize_key(&["head_dim"])?;
    let state_size = usize_key(&["state_size", "ssm_state_size"])?;
    let n_groups = usize_or("n_groups", 1)?;
    let conv_kernel = usize_or("conv_kernel", 4)?;
    let expand = usize_or("expand", 2)?;
    for (name, value) in [
        ("hidden_size", hidden),
        ("num_hidden_layers", n_layers),
        ("vocab_size", vocab),
        ("expand", expand),
    ] {
        if value == 0 {
            return Err(format!("mamba2 config.json `{name}` must be positive"));
        }
    }
    let d_inner = n_heads
        .checked_mul(head_dim)
        .ok_or("mamba2 num_heads * head_dim overflows usize")?;
    // HF sizes the mixer by `expand * hidden_size` and reshapes it into
    // `num_heads` heads of `head_dim`; the two must agree.
    if expand.checked_mul(hidden) != Some(d_inner) {
        return Err(format!(
            "mamba2 num_heads * head_dim = {d_inner} != expand * hidden_size = {expand} * {hidden}"
        ));
    }
    let conv_dim = n_groups
        .checked_mul(state_size)
        .and_then(|gn| gn.checked_mul(2))
        .and_then(|bc| bc.checked_add(d_inner))
        .ok_or("mamba2 conv_dim = d_inner + 2*G*N overflows usize")?;
    let time_step_limit = match get("time_step_limit") {
        None => (0.0, f32::INFINITY),
        Some(serde_json::Value::Array(pair)) if pair.len() == 2 => (
            json_f32(&pair[0], "time_step_limit[0]")?,
            json_f32(&pair[1], "time_step_limit[1]")?,
        ),
        Some(_) => return Err("mamba2 config.json `time_step_limit` must be a pair".into()),
    };
    let norm_eps = match get("layer_norm_epsilon") {
        None => 1e-5,
        Some(value) => json_f32(value, "layer_norm_epsilon")?,
    };
    let ssm = SsmConfig {
        kind: SsmKind::Mamba2,
        n_heads,
        head_dim,
        state_size,
        n_groups,
        conv_kernel,
        conv_dim,
        use_conv_bias: bool_or("use_conv_bias", true)?,
        use_bias: bool_or("use_bias", false)?,
        time_step_limit,
        norm_eps,
        // HF Mamba2 normalizes the gated output over all of d_inner at once.
        norm_group_size: d_inner,
        chunk_size: SSM_DEFAULT_CHUNK_SIZE,
    };
    ssm.validate()?;

    Ok(Config {
        hidden,
        inter: 0,
        n_layers,
        n_q: 0,
        n_kv: 0,
        head_dim: 0,
        eps: norm_eps,
        rope_theta: 0.0,
        vocab,
        rope: RopeScaling::Plain,
        // HF `Mamba2Config` defaults to an untied head, so a config that omits
        // the key reads `lm_head.weight` like HF does (the checkpoint cross-check
        // then requires it) instead of silently reusing the embeddings.
        tie_word_embeddings: bool_or("tie_word_embeddings", false)?,
        quantization,
        norm_style: NormStyle::Plain,
        weight_scheme: WeightScheme::Mamba2,
        ssm: Some(ssm),
        layer_mixers: vec![MixerKind::Mamba2; n_layers],
        ..Config::llama_3_2_1b()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mamba2(n_groups: usize) -> Config {
        let text = format!(
            r#"{{"model_type": "mamba2", "hidden_size": 16, "num_hidden_layers": 2,
            "vocab_size": 40, "num_heads": 4, "head_dim": 8, "state_size": 16,
            "n_groups": {n_groups}, "conv_kernel": 4, "expand": 2}}"#
        );
        Config::from_json_str(&text).expect("mamba2 parses")
    }

    #[test]
    fn runtime_refuses_an_unsettled_multi_group_norm() {
        assert!(mamba2(1).check_ssm_norm_grouping().is_ok());
        let error = mamba2(2).check_ssm_norm_grouping().unwrap_err();
        assert!(error.contains("n_groups = 2"), "{error}");
        // A per-group normalization (Nemotron-H's form) is a settled choice.
        let mut per_group = mamba2(2);
        if let Some(ssm) = per_group.ssm.as_mut() {
            ssm.norm_group_size = ssm.d_inner() / ssm.n_groups;
        }
        assert!(per_group.check_ssm_norm_grouping().is_ok());
        // Attention-only configs are untouched.
        assert!(Config::llama_3_2_1b().check_ssm_norm_grouping().is_ok());
    }
}
