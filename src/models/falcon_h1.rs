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

//! TII Falcon-H1: parallel Mamba2 (SSM) + attention hybrid.
//!
//! Each [`FalconH1DecoderLayer`] runs a Mamba2 mixer and a standard GQA
//! attention block **in parallel** on the same normed input, then sums the two
//! outputs with the residual:
//!
//! ```text
//! residual = h
//! h       = input_layernorm(h)
//! h       = residual + mamba(h) + self_attn(h)   // both mixers, one normed input
//! residual = h
//! h       = residual + feed_forward(pre_ff_layernorm(h))   // SwiGLU MLP
//! ```
//!
//! The Mamba2 mixer is structurally the Nemotron-H / Mamba2 mixer
//! (`in_proj` → split `gate, conv_input, dt` → depthwise `conv1d` + SiLU →
//! split `hidden, B, C` → SSD scan → gate → `out_proj`). The one Falcon-H1
//! difference is the post-scan gate: `mamba_rms_norm` defaults to `false`, so
//! the scan output is gated by plain SwiGLU (`silu(gate) * y`) rather than the
//! gated RMSNorm. The gated-RMSNorm path is only taken when `mamba_rms_norm`
//! is set in the config.
//!
//! Mirrored from the mlx-lm reference:
//! - https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/falcon_h1.py
//!
//! ## MUP multipliers
//!
//! Falcon-H1 carries many MUP channel multipliers (embedding, lm_head,
//! attention in/out, key, ssm in/out, mlp, and a per-channel `mup_vector`
//! over the `in_proj` output). Hugging Face `transformers` (and vLLM) apply
//! every one of them to activations at runtime:
//!
//! ```text
//! embeds  = embed_tokens(ids) * embedding_multiplier
//! q, v    = q_proj / v_proj(x * attention_in_multiplier)
//! k       = k_proj(x * attention_in_multiplier) * key_multiplier
//! attn    = o_proj(attention(q, k, v)) * attention_out_multiplier
//! proj    = in_proj(x * ssm_in_multiplier) * mup_vector   // z | x | B | C | dt = ssm_multipliers[0..5]
//! mamba   = out_proj(scan(proj)) * ssm_out_multiplier
//! mlp     = down_proj(up(x) * silu(gate_proj(x) * mlp_multipliers[0])) * mlp_multipliers[1]
//! logits  = lm_head(h) * lm_head_multiplier
//! ```
//!
//! Two checkpoint layouts reach this loader, told apart by the depthwise
//! `conv1d.weight` orientation (equivalent to the test the mlx-lm
//! `sanitize()` makes on layer 0, applied here to every layer; a `conv1d`
//! that fits neither layout of the config's shape is refused, and so is
//! `mamba_d_conv == 1` with a non-unit folded multiplier, where both layouts
//! have the same shape):
//!
//! - **Raw Hugging Face** (`[conv_dim, 1, d_conv]`, e.g.
//!   `tiiuae/Falcon-H1-0.5B-Instruct`): no multiplier is folded. The loader
//!   folds every multiplier except `key_multiplier` into the weights at load
//!   (`sanitize_weights`): `embed_tokens`, `lm_head`, `q/k/v_proj`, `o_proj`,
//!   `mamba.out_proj`, `gate_proj`, `down_proj`, and the five row segments of
//!   `mamba.in_proj`. Biases take only the output-side factor; the input-side
//!   `attention_in` and `ssm_in` do not scale a bias. A quantized tensor in
//!   this layout is refused, since a multiplier cannot be folded into packed
//!   integers.
//! - **MLX** (`[conv_dim, d_conv, 1]`, every mlx-lm conversion such as
//!   `mlx-community/Falcon-H1-0.5B-Instruct-bf16`): mlx-lm already folded
//!   every multiplier except `key_multiplier` into the weights, so no weight
//!   is folded here. Its fold has two gaps, closed here so the conversion
//!   reads as the reference (#3806): it folds `attention_in_multiplier` into
//!   `q_proj` and `k_proj` but not `v_proj`, so the attention applies it to
//!   the `v_proj` input at runtime (`v = v_proj(x * attention_in_multiplier)`,
//!   exact for quantized weights too); and it scales `*.weight` tensors only,
//!   so each bias takes its output-side factor at load, as in the raw fold
//!   (biases are never packed). No released Falcon-H1 config has either gap
//!   (`attention_in_multiplier` is 1.0 and no bias is set).
//!   mlx-lm's `sanitize()` routes `key_multiplier` to a tensor named
//!   `key_proj.weight`, which no Falcon-H1 checkpoint has, so no mlx-lm
//!   conversion carries it.
//!
//! `key_multiplier` is therefore applied at runtime for both layouts
//! (`k = k_proj(x) * key_multiplier`), as `transformers` and vLLM do. This
//! fixes the existing bf16 and quantized mlx-community uploads without
//! re-conversion and works for every quantization mode, including the
//! block-float ones whose scales cannot be rescaled. A future conversion that
//! does fold `key_multiplier` into `k_proj` would be scaled twice.
//!
//! With `embed_tokens` carrying `embedding_multiplier`, the tied head applies
//! the one runtime factor the reference applies for tied embeddings:
//! `logits = embed_tokens.as_linear(h) * (lm_head_multiplier / embedding_multiplier)`.
//!
//! Because the Mamba2 conv/SSM state is recurrent (not per-token positional),
//! per-sequence state is stored as scheduler-owned `LayerState::KvAndRecurrent`
//! (both Mamba2 conv+ssm state and a `KVCache` in every layer), and native
//! batched single-token decoding stacks recurrent rows.

use super::recurrent_batch::{optional_rows_uniform, split_mamba2, stack_mamba2};
use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::{
    BatchedAttentionMetadata, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{PrefillAttention, prefill_causal_mask, silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::path::Path;

use super::mamba2::Mamba2Cache;
#[cfg(test)]
use super::recurrent_snapshot::{push_optional, restore_optional};
use super::ssd_scan::{SSD_CHUNK_SIZE, SSD_SCHEDULE_TOKENS, SsdEval, chunked_ssd_scan};
use super::ssm_layer_state::{LayerStateCodec, LentStates, check_forward_rows, refuse_sequence_id};

// Configuration.

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,

    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    // Mamba2 mixer dimensions.
    #[serde(default = "default_d_conv")]
    pub mamba_d_conv: usize,
    pub mamba_d_ssm: usize,
    #[serde(default = "default_d_state")]
    pub mamba_d_state: usize,
    #[serde(default = "default_n_heads")]
    pub mamba_n_heads: usize,
    #[serde(default = "default_n_groups")]
    pub mamba_n_groups: usize,
    /// Per-head SSM dimension. Falls back to `mamba_d_ssm / mamba_n_heads`.
    #[serde(default)]
    pub mamba_d_head: Option<usize>,
    #[serde(default = "default_true")]
    pub mamba_conv_bias: bool,
    #[serde(default)]
    pub mamba_proj_bias: bool,
    /// When `false` (the Falcon-H1 default), the scan output is gated by plain
    /// SwiGLU. When `true`, the gated RMSNorm path is used instead.
    #[serde(default)]
    pub mamba_rms_norm: bool,
    #[serde(default)]
    pub mamba_norm_before_gate: bool,

    // MUP multipliers (see the module docs). Folded into raw Hugging Face
    // weights at load and already folded by mlx-lm conversions, except
    // `key_multiplier`, which is applied at runtime for every layout. The
    // tied-head ratio (`lm_head_multiplier / embedding_multiplier`) is also
    // applied at runtime.
    #[serde(default = "default_one")]
    pub embedding_multiplier: f32,
    #[serde(default = "default_one")]
    pub lm_head_multiplier: f32,
    #[serde(default = "default_one")]
    pub attention_in_multiplier: f32,
    #[serde(default = "default_one")]
    pub attention_out_multiplier: f32,
    #[serde(default = "default_one")]
    pub key_multiplier: f32,
    #[serde(default = "default_one")]
    pub ssm_in_multiplier: f32,
    #[serde(default = "default_one")]
    pub ssm_out_multiplier: f32,
    /// Per-segment `in_proj` output factors (`z, x, B, C, dt`); the reference
    /// `mup_vector`. Absent means all ones.
    #[serde(default)]
    pub ssm_multipliers: Option<Vec<f32>>,
    /// `[gate, down]` MLP output factors. Absent means `[1.0, 1.0]`.
    #[serde(default)]
    pub mlp_multipliers: Option<Vec<f32>>,

    #[serde(default = "default_true")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub projectors_bias: bool,

    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization: Option<Quantization>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

fn default_head_dim() -> usize {
    64
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    100_000_000_000.0
}
fn default_d_conv() -> usize {
    4
}
fn default_d_state() -> usize {
    128
}
fn default_n_heads() -> usize {
    24
}
fn default_n_groups() -> usize {
    1
}
fn default_true() -> bool {
    true
}
fn default_one() -> f32 {
    1.0
}

impl ModelArgs {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// Per-head SSM dimension. Mirrors the reference `mamba_d_head`, falling
    /// back to `mamba_d_ssm / mamba_n_heads` when absent so that
    /// `mamba_head_dim * mamba_n_heads == mamba_d_ssm`.
    pub fn mamba_head_dim(&self) -> usize {
        self.mamba_d_head
            .unwrap_or(self.mamba_d_ssm / self.mamba_n_heads)
    }

    /// `conv_dim = d_ssm + 2 * n_groups * d_state` (the depthwise conv channels
    /// span the SSM hidden states plus the `B` and `C` projections).
    pub fn conv_dim(&self) -> usize {
        self.mamba_d_ssm + 2 * self.mamba_n_groups * self.mamba_d_state
    }

    /// `in_proj` output width: `gate (d_ssm) + conv_input (conv_dim) + dt (n_heads)`.
    pub fn projection_size(&self) -> usize {
        self.mamba_d_ssm + self.conv_dim() + self.mamba_n_heads
    }

    /// Number of trailing time steps retained as the conv state (`d_conv - 1`).
    pub fn conv_state_len(&self) -> usize {
        self.mamba_d_conv.saturating_sub(1)
    }

    /// Runtime logit scale for the tied head:
    /// `embed_tokens.as_linear(h) * (lm_head_multiplier / embedding_multiplier)`.
    /// The reference applies this only in the tied path; `1.0` is a safe no-op
    /// when both multipliers are `1.0` (or absent).
    pub fn tied_head_factor(&self) -> f32 {
        self.lm_head_multiplier / self.embedding_multiplier
    }

    /// The five `in_proj` segment factors (`z, x, B, C, dt`), all ones when
    /// the config has none. [`Self::validate_multipliers`] checks the length.
    pub fn ssm_segment_multipliers(&self) -> [f32; 5] {
        match self.ssm_multipliers.as_deref() {
            Some(&[z, x, b, c, dt]) => [z, x, b, c, dt],
            _ => [1.0; 5],
        }
    }

    /// `[gate, down]` MLP factors, `[1.0, 1.0]` when the config has none.
    /// [`Self::validate_multipliers`] checks the length.
    pub fn mlp_gate_down_multipliers(&self) -> [f32; 2] {
        match self.mlp_multipliers.as_deref() {
            Some(&[gate, down]) => [gate, down],
            _ => [1.0; 2],
        }
    }

    /// Whether the raw Hugging Face fold would leave every tensor unchanged:
    /// each multiplier it folds is 1.0. `key_multiplier` is not one of them;
    /// it is applied at runtime for both layouts.
    pub fn raw_fold_is_identity(&self) -> bool {
        let [gate, down] = self.mlp_gate_down_multipliers();
        [
            self.embedding_multiplier,
            self.lm_head_multiplier,
            self.attention_in_multiplier,
            self.attention_out_multiplier,
            self.ssm_in_multiplier,
            self.ssm_out_multiplier,
            gate,
            down,
        ]
        .into_iter()
        .chain(self.ssm_segment_multipliers())
        .all(|f| f == 1.0)
    }

    /// Refuses a multiplier list of the wrong length and any non-finite
    /// multiplier, naming the field, before any weight is touched. A zero
    /// `embedding_multiplier` is refused too: the tied head divides by it,
    /// and a tied head whose `lm_head_multiplier / embedding_multiplier` f32
    /// cannot hold (not finite, or underflowing to zero while
    /// `lm_head_multiplier` is non-zero:
    /// [`mlxcel_core::falcon_h1_layout::tied_head_logit_ratio`]),
    /// naming both fields.
    pub fn validate_multipliers(&self) -> Result<(), String> {
        let check = |name: &str, value: f32| {
            if value.is_finite() {
                Ok(())
            } else {
                Err(format!(
                    "Falcon-H1 config `{name}` must be finite, got {value}"
                ))
            }
        };
        if self.embedding_multiplier == 0.0 {
            return Err("Falcon-H1 config `embedding_multiplier` must be non-zero".to_string());
        }
        for (name, value) in [
            ("embedding_multiplier", self.embedding_multiplier),
            ("lm_head_multiplier", self.lm_head_multiplier),
            ("attention_in_multiplier", self.attention_in_multiplier),
            ("attention_out_multiplier", self.attention_out_multiplier),
            ("key_multiplier", self.key_multiplier),
            ("ssm_in_multiplier", self.ssm_in_multiplier),
            ("ssm_out_multiplier", self.ssm_out_multiplier),
        ] {
            check(name, value)?;
        }
        for (name, list, len) in [
            ("ssm_multipliers", &self.ssm_multipliers, 5),
            ("mlp_multipliers", &self.mlp_multipliers, 2),
        ] {
            if let Some(values) = list {
                if values.len() != len {
                    return Err(format!(
                        "Falcon-H1 config `{name}` must have {len} entries, got {}",
                        values.len()
                    ));
                }
                for value in values {
                    check(name, *value)?;
                }
            }
        }
        // Two finite factors can still overflow or underflow the tied head's
        // quotient.
        if self.tie_word_embeddings
            && mlxcel_core::falcon_h1_layout::tied_head_logit_ratio(
                self.lm_head_multiplier,
                self.embedding_multiplier,
            )
            .is_none()
        {
            return Err(format!(
                "Falcon-H1 config `lm_head_multiplier` / `embedding_multiplier` ({} / {}) \
                 must be a finite f32 that does not underflow to zero for a tied head",
                self.lm_head_multiplier, self.embedding_multiplier
            ));
        }
        Ok(())
    }

    pub fn eos_token_ids(&self) -> Vec<i32> {
        // Falcon-H1 checkpoints list `[228, 11]`; fall back to 11 when absent.
        super::mamba::parse_eos_token_ids(&self.eos_token_id, 11)
    }
}

// Gated RMSNorm (only used when `mamba_rms_norm == true`).
//
// Promotes to float32 for the whole gated-norm computation, matching the
// Nemotron-H mixer: float16/bf16 RMS-norm (x^2 sum) and mixed-dtype multiply
// can overflow to NaN on M5 Max (Metal GPU Family 4) NAx kernels.
//
// Whether that promotion is still needed after #1718 was measured for the other
// two families carrying it and cannot be measured here: there is nothing to
// measure rather than nothing measured. `mamba_rms_norm` defaults to false and
// the only Falcon-H1 checkpoint in the store, `falcon-h1-tiny-90m-instruct-4bit`,
// spells it `false`, so `forward` below is never reached on any checkpoint
// available to test with. Removing the promotion here would be an unmeasurable
// change; a checkpoint with the flag on has to arrive first.
struct MambaRMSNormGated {
    weight: UniquePtr<MlxArray>,
    eps: f32,
    group_size: usize,
    /// When false (the Falcon-H1 default), the SwiGLU gate is applied to the
    /// input before the RMSNorm; when true, after the full norm (weight
    /// included). Mirrors the reference `FalconH1RMSNormGated.norm_before_gate`.
    norm_before_gate: bool,
}

impl MambaRMSNormGated {
    fn forward(&self, x: &MlxArray, gate: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_dtype = mlxcel_core::array_dtype(x);

        let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let g_f32 = mlxcel_core::astype(gate, mlxcel_core::dtype::FLOAT32);
        let silu_gate = silu(&g_f32);

        // norm_before_gate == false: gate the input before normalizing.
        let x = if self.norm_before_gate {
            x
        } else {
            mlxcel_core::multiply(&x, &silu_gate)
        };

        let shape = mlxcel_core::array_shape(&x);
        let ndim = shape.len();
        let last_dim = shape[ndim - 1] as usize;
        let num_groups = last_dim / self.group_size;

        let mut new_shape: Vec<i32> = shape[..ndim - 1].to_vec();
        new_shape.push(num_groups as i32);
        new_shape.push(self.group_size as i32);
        let x_grouped = mlxcel_core::reshape(&x, &new_shape);

        let group_weight =
            mlxcel_core::ones(&[self.group_size as i32], mlxcel_core::dtype::FLOAT32);
        let x_normed = mlxcel_core::fast_rms_norm(&x_grouped, &group_weight, self.eps);

        let x_flat = mlxcel_core::reshape(&x_normed, &shape);
        let w_f32 = mlxcel_core::astype(&self.weight, mlxcel_core::dtype::FLOAT32);
        let result = mlxcel_core::multiply(&w_f32, &x_flat);

        // norm_before_gate == true: gate after the full RMSNorm (weight included).
        let result = if self.norm_before_gate {
            mlxcel_core::multiply(&result, &silu_gate)
        } else {
            result
        };
        mlxcel_core::astype(&result, orig_dtype)
    }
}

// Mamba2 mixer (parallel SSM branch of the hybrid block).

struct FalconH1Mixer {
    num_heads: usize,
    ssm_state_size: usize,
    conv_kernel_size: usize,
    intermediate_size: usize,
    n_groups: usize,
    head_dim: usize,
    time_step_limit: (f32, f32),
    conv_dim: usize,

    conv_weight: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    in_proj: UnifiedLinear,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    d_param: UniquePtr<MlxArray>,
    /// Gated RMSNorm, present only when `mamba_rms_norm == true`. The Falcon-H1
    /// default (`false`) gates with plain SwiGLU instead.
    norm: Option<MambaRMSNormGated>,
    out_proj: UnifiedLinear,
}

impl FalconH1Mixer {
    fn forward(
        &self,
        hidden_states: &MlxArray,
        mut cache: Option<&mut Mamba2Cache>,
    ) -> UniquePtr<MlxArray> {
        let projected = self.in_proj.forward(hidden_states);

        // Split into gate, conv_input, dt.
        let gate = slice_axis(&projected, -1, 0, self.intermediate_size as i32);
        let conv_input = slice_axis(
            &projected,
            -1,
            self.intermediate_size as i32,
            (self.intermediate_size + self.conv_dim) as i32,
        );
        let dt = slice_axis(
            &projected,
            -1,
            (self.intermediate_size + self.conv_dim) as i32,
            -1,
        );

        // Depthwise causal conv1d with left padding / cached state.
        let shape = mlxcel_core::array_shape(&conv_input);
        let batch = shape[0];
        let seq_len = shape[1];
        let k = self.conv_kernel_size;

        let conv_state_ref = cache
            .as_ref()
            .and_then(|c| c.conv_state.as_ref())
            .and_then(|s| s.as_ref());

        let padded_input = if let Some(conv_st) = conv_state_ref {
            concatenate(conv_st, &conv_input, 1)
        } else {
            let conv_dtype = mlxcel_core::array_dtype(&conv_input);
            let pad_arr =
                mlxcel_core::zeros(&[batch, (k - 1) as i32, self.conv_dim as i32], conv_dtype);
            concatenate(&pad_arr, &conv_input, 1)
        };

        // Persist the trailing `k - 1` time steps as the next conv state.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded_input is not held until the caches are evaluated.
        if let Some(c) = cache.as_deref_mut() {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &padded_input,
                (k - 1) as i32,
            ));
        }

        let conv_out = mlxcel_core::conv1d(
            &padded_input,
            &self.conv_weight,
            1,
            0,
            1,
            self.conv_dim as i32,
        );
        let conv_out = if let Some(ref b) = self.conv_bias {
            let b_reshaped = mlxcel_core::reshape(b, &[1, 1, -1]);
            mlxcel_core::add(&conv_out, &b_reshaped)
        } else {
            conv_out
        };
        let conv_output = silu(&conv_out);

        // Split conv output into hidden_states, B, C.
        let bc_size = (self.n_groups * self.ssm_state_size) as i32;
        let hidden_ssm = slice_axis(&conv_output, -1, 0, self.intermediate_size as i32);
        let b = slice_axis(
            &conv_output,
            -1,
            self.intermediate_size as i32,
            self.intermediate_size as i32 + bc_size,
        );
        let c = slice_axis(
            &conv_output,
            -1,
            self.intermediate_size as i32 + bc_size,
            -1,
        );

        // SSD-SSM scan. Fused Metal kernel for single-token decode with state;
        // graph path (float32-hardened) for prefill and the first token.
        let ssm_state_ref = cache
            .as_ref()
            .and_then(|c| c.ssm_state.as_ref())
            .and_then(|s| s.as_ref());

        let (y, new_state) = if seq_len == 1 && mlxcel_core::ssm_kernel_available() {
            if let Some(state) = ssm_state_ref {
                self.ssm_step_kernel(&hidden_ssm, &b, &c, &dt, state)
            } else {
                self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
            }
        } else {
            self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
        };

        // The final state is not consumed by `y`, so on a long prefill it would
        // hold the scan's full-length inputs until the caches are evaluated.
        mlxcel_core::utils::schedule_prefill_state(&new_state, seq_len);
        if let Some(c) = cache {
            c.ssm_state = Some(new_state);
        }

        let y = mlxcel_core::reshape(&y, &[batch, seq_len, self.intermediate_size as i32]);

        // Gate the scan output. Falcon-H1 default (`mamba_rms_norm == false`):
        // SwiGLU `silu(gate) * y`. Otherwise the gated RMSNorm.
        let y_gated = match &self.norm {
            Some(norm) => norm.forward(&y, &gate),
            None => mlxcel_core::compiled_swiglu_activation(&gate, &y),
        };

        let result = self.out_proj.forward(&y_gated);

        // The M5 Max (Metal GPU Family 4) NaN workaround that used to force an
        // `eval` here is gone: measured on M5 Max with MLX pin 9a795735 it cost
        // 3.31x decode on Falcon-H1 and 2.24x on GraniteMoeHybrid while greedy
        // output stayed byte-identical with it removed, across short and long
        // prompts. `mamba2_hybrid_decode_is_finite` in
        // `tests/mamba2_hybrid_finite.rs` guards the regression it
        // was protecting against. CLAUDE.md "Apple Silicon precision".
        result
    }

    /// Float32-hardened SSD-SSM scan (prefill and first-token path).
    ///
    /// Promotes `x`, `B`, `C`, and `dt` to float32 before the matmuls: the dot
    /// products over `ssm_state_size` can overflow float16 (65504), and mixed
    /// float32×float16 multiplies NaN on M5 Max (Metal GPU Family 4) NAx
    /// kernels. Mirrors the Nemotron-H mixer scan.
    fn ssm_step(
        &self,
        hidden_states: &MlxArray,
        b: &MlxArray,
        c: &MlxArray,
        dt: &MlxArray,
        state: Option<&MlxArray>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(hidden_states);
        let batch = shape[0];
        let seq_len = shape[1];

        let x = mlxcel_core::reshape(
            hidden_states,
            &[batch, seq_len, self.num_heads as i32, self.head_dim as i32],
        );
        let b = mlxcel_core::reshape(
            b,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );
        let c = mlxcel_core::reshape(
            c,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );

        // Chunked over `SSD_CHUNK_SIZE` tokens, so the quadratic surrogate
        // attention is bounded by the chunk rather than the prefill piece
        // (#3073). No `eval` boundary at the end: the caller schedules
        // `next_state` with `async_eval` on a long prefill, and the scan only
        // schedules its own output once more than `SSD_SCHEDULE_TOKENS` tokens
        // have accumulated. The NaN risk this family carries is covered by
        // `tests/mamba2_hybrid_decode_finite.rs` (#1685).
        chunked_ssd_scan(
            &x,
            &self.a_log,
            &b,
            &c,
            &self.d_param,
            dt,
            &self.dt_bias,
            state,
            self.time_step_limit,
            SSD_CHUNK_SIZE,
            SsdEval::ScheduleEvery(SSD_SCHEDULE_TOKENS),
        )
    }

    /// Fused single-token decode scan via the SSM Metal kernel. The kernel
    /// applies `compute_dt` internally, so the raw `dt` and `dt_bias` are passed
    /// through alongside the time-step limits.
    fn ssm_step_kernel(
        &self,
        hidden_states: &MlxArray,
        b: &MlxArray,
        c: &MlxArray,
        dt: &MlxArray,
        state: &MlxArray,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let shape = mlxcel_core::array_shape(hidden_states);
        let batch = shape[0];
        let seq_len = shape[1];

        let x = mlxcel_core::reshape(
            hidden_states,
            &[batch, seq_len, self.num_heads as i32, self.head_dim as i32],
        );
        let b = mlxcel_core::reshape(
            b,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );
        let c = mlxcel_core::reshape(
            c,
            &[
                batch,
                seq_len,
                self.n_groups as i32,
                self.ssm_state_size as i32,
            ],
        );

        let mut output = mlxcel_core::UniquePtr::null();
        let mut next_state = mlxcel_core::UniquePtr::null();

        mlxcel_core::ssm_update_kernel(
            &x,
            &self.a_log,
            &b,
            &c,
            &self.d_param,
            dt,
            &self.dt_bias,
            state,
            self.time_step_limit.0,
            self.time_step_limit.1,
            &mut output,
            &mut next_state,
        )
        .expect("ssm_kernel_available() reported a port, so the launcher must not refuse");

        (output, next_state)
    }
}

// Attention (standard GQA + RoPE, no Q/K norm, no bias by default).

struct FalconH1Attention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_base: f32,
    /// `key_multiplier`, applied to the `k_proj` output at runtime for every
    /// checkpoint layout (see the module docs); never folded into `k_proj`.
    key_multiplier: f32,
    /// The factor on the `v_proj` input: `attention_in_multiplier` for an
    /// mlx-lm conversion, whose `v_proj` lacks it, and 1.0 for a raw
    /// checkpoint, whose `v_proj` takes it at load (module docs, #3806).
    value_input_multiplier: f32,
}

impl SplitAttention for FalconH1Attention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            scale: self.scale,
        }
    }
    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (
            mlxcel_core::fast_rope_batched(q, self.head_dim, false, self.rope_base, 1.0, offsets),
            mlxcel_core::fast_rope_batched(k, self.head_dim, false, self.rope_base, 1.0, offsets),
        )
    }
}

impl FalconH1Attention {
    /// `k_proj(x) * key_multiplier`, the reference key (`transformers`
    /// `FalconH1Attention`). Every forward path takes its keys from here.
    fn project_keys(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let k = self.k_proj.forward(x);
        if self.key_multiplier == 1.0 {
            k
        } else {
            mlxcel_core::multiply_scalar(&k, self.key_multiplier)
        }
    }

    /// `v_proj(x * value_input_multiplier)`, the reference value projection
    /// on either layout. Every forward path takes its values from here.
    fn project_values(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        if self.value_input_multiplier == 1.0 {
            self.v_proj.forward(x)
        } else {
            let x = mlxcel_core::multiply_scalar(x, self.value_input_multiplier);
            self.v_proj.forward(&x)
        }
    }

    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let q = self.q_proj.forward(x);
        let k = self.project_keys(x);
        let v = self.project_values(x);
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, 1, 0)
            .expect("valid batched attention metadata");
        self.o_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
    }

    fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let q = self.q_proj.forward(x);
        let k = self.project_keys(x);
        let v = self.project_values(x);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let offset = cache.offset;
        let q = mlxcel_core::fast_rope(&q, self.head_dim, false, self.rope_base, 1.0, offset);
        let k = mlxcel_core::fast_rope(&k, self.head_dim, false, self.rope_base, 1.0, offset);

        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // A mask-less multi-token forward is a single-row prefill whose
        // causality MLX's causal mode supplies (`prefill_causal_mask`, #3072).
        let attn_out = if l > 1 && mask.is_none() {
            mlxcel_core::maskless_prefill_attention(&q, &cache_k, &cache_v, self.scale, 0)
        } else {
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);
        self.o_proj.forward(&attn_out)
    }
}

// SwiGLU MLP feed-forward.

struct FalconH1MLP {
    gate_proj: UnifiedLinear,
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl FalconH1MLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }
}

// Decoder layer: parallel mamba + attention, then SwiGLU MLP.

struct FalconH1DecoderLayer {
    mamba: FalconH1Mixer,
    self_attn: FalconH1Attention,
    feed_forward: FalconH1MLP,
    input_layernorm: RMSNorm,
    pre_ff_layernorm: RMSNorm,
}

impl FalconH1DecoderLayer {
    fn forward(
        &self,
        h: &MlxArray,
        cache: &mut FalconH1LayerCache,
        attn_mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Both mixers consume the SAME normed input; their outputs are summed
        // with the residual (the defining Falcon-H1 parallel-hybrid step).
        let normed = self.input_layernorm.forward(h);
        let mamba_h = self.mamba.forward(&normed, Some(&mut cache.mamba));
        let attn_h = self.self_attn.forward(&normed, &mut cache.attn, attn_mask);

        let h = mlxcel_core::add(h, &mamba_h);
        let h = mlxcel_core::add(&h, &attn_h);

        let normed = self.pre_ff_layernorm.forward(&h);
        let ff = self.feed_forward.forward(&normed);
        mlxcel_core::add(&h, &ff)
    }
}

// Per-layer cache: BOTH a Mamba2 conv/ssm state and a KV cache (always paired).

pub struct FalconH1LayerCache {
    pub mamba: Mamba2Cache,
    pub attn: KVCache,
}

impl FalconH1LayerCache {
    fn new() -> Self {
        Self {
            mamba: Mamba2Cache::new(),
            attn: KVCache::new(),
        }
    }

    fn offset(&self) -> i32 {
        self.attn.offset
    }

    #[cfg(test)]
    pub(crate) fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        self.mamba
            .snapshot_into(snapshot, &format!("{prefix}.mamba"));
        push_optional(snapshot, format!("{prefix}.attn.keys"), &self.attn.keys);
        push_optional(snapshot, format!("{prefix}.attn.values"), &self.attn.values);
    }

    #[cfg(test)]
    pub(crate) fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        self.mamba
            .restore_from(snapshot, &format!("{prefix}.mamba"));
        self.attn.keys = restore_optional(snapshot, format!("{prefix}.attn.keys"));
        self.attn.values = restore_optional(snapshot, format!("{prefix}.attn.values"));
        self.attn.offset = snapshot.token_len() as i32;
    }
}

const FALCON_H1_MAMBA_SLOTS: [&str; 2] = ["conv_state", "ssm_state"];

pub(crate) const FALCON_H1_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "falcon_h1",
    label: "Falcon-H1",
    encoding: LayerStateEncoding::RecurrentHybrid {
        attention: Some("attn"),
        attention_modes: false,
        rotating: None,
        recurrent: Some("mamba"),
        skip_empty_index: false,
    },
};

impl LayerStateCodec for FalconH1LayerCache {
    fn check_layer_state(layer: &LayerState, layer_idx: usize) -> Result<(), String> {
        if matches!(layer, LayerState::KvAndRecurrent { .. }) {
            Ok(())
        } else {
            Err(format!(
                "Falcon-H1 forward over a {} layer {layer_idx}: expected full+recurrent state",
                layer.storage_name()
            ))
        }
    }

    fn take_from_layer_state(layer: &mut LayerState) -> Self {
        match layer {
            LayerState::KvAndRecurrent { kv, recurrent } => FalconH1LayerCache {
                mamba: Mamba2Cache {
                    conv_state: recurrent.take(FALCON_H1_MAMBA_SLOTS[0]),
                    ssm_state: recurrent.take(FALCON_H1_MAMBA_SLOTS[1]),
                },
                attn: std::mem::replace(kv, KVCache::new()),
            },
            _ => unreachable!("every layer was checked above"),
        }
    }

    fn return_to_layer_state(self, layer: &mut LayerState) {
        match layer {
            LayerState::KvAndRecurrent { kv, recurrent } => {
                *kv = self.attn;
                recurrent.put(FALCON_H1_MAMBA_SLOTS[0], self.mamba.conv_state);
                recurrent.put(FALCON_H1_MAMBA_SLOTS[1], self.mamba.ssm_state);
            }
            _ => unreachable!("layer kind does not change while lent"),
        }
    }
}

// Falcon-H1 model.

pub struct FalconH1Model {
    config: ModelArgs,
    embed_tokens: UnifiedEmbedding,
    layers: Vec<FalconH1DecoderLayer>,
    final_layernorm: RMSNorm,
    lm_head: Option<UnifiedLinear>,
    tied_head_factor: f32,
    eos_token_ids: Vec<i32>,
    fallback: RefCell<Vec<FalconH1LayerCache>>,
}

impl FalconH1Model {
    fn forward_native_decode(
        &self,
        input: &MlxArray,
        rows: &mut [Vec<FalconH1LayerCache>],
    ) -> UniquePtr<MlxArray> {
        // Preflight every recurrent layer before changing any row's state.
        let uniform = (0..self.layers.len()).all(|layer| {
            let recurrent: Vec<_> = rows.iter().map(|row| &row[layer].mamba).collect();
            optional_rows_uniform(
                &recurrent
                    .iter()
                    .map(|c| c.conv_state.as_deref())
                    .collect::<Vec<_>>(),
            ) && optional_rows_uniform(
                &recurrent
                    .iter()
                    .map(|c| c.ssm_state.as_deref())
                    .collect::<Vec<_>>(),
            )
        });
        if !uniform {
            let outputs: Vec<_> = rows
                .iter_mut()
                .enumerate()
                .map(|(i, caches)| {
                    let row = mlxcel_core::slice(input, &[i as i32, 0], &[i as i32 + 1, 1]);
                    self.forward_with_caches(&row, caches)
                })
                .collect();
            return mlxcel_core::concatenate_many(
                &outputs
                    .iter()
                    .map(|x| x.as_ref().unwrap())
                    .collect::<Vec<_>>(),
                0,
            );
        }
        let batch = rows.len();
        let mut h = self.embed_tokens.forward(input);
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = layer.input_layernorm.forward(&h);
            let mut recurrent =
                stack_mamba2(&rows.iter().map(|row| &row[i].mamba).collect::<Vec<_>>())
                    .expect("preflighted recurrent states");
            let mamba = layer.mamba.forward(&normed, Some(&mut recurrent));
            for (row, state) in rows.iter_mut().zip(split_mamba2(&recurrent, batch)) {
                row[i].mamba = state;
            }
            let mut kv: Vec<_> = rows.iter_mut().map(|row| &mut row[i].attn).collect();
            let attn = layer.self_attn.forward_batched_decode(&normed, &mut kv);
            h = mlxcel_core::add(&h, &mamba);
            h = mlxcel_core::add(&h, &attn);
            let normed = layer.pre_ff_layernorm.forward(&h);
            h = mlxcel_core::add(&h, &layer.feed_forward.forward(&normed));
        }
        let h = self.final_layernorm.forward(&h);
        if let Some(head) = &self.lm_head {
            head.forward(&h)
        } else {
            let logits = self.embed_tokens.as_linear(&h);
            scale_tied_head_logits(logits, self.tied_head_factor)
        }
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    pub fn make_caches(&self) -> Vec<FalconH1LayerCache> {
        (0..self.config.num_hidden_layers)
            .map(|_| FalconH1LayerCache::new())
            .collect()
    }

    fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [FalconH1LayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_rows_with_caches(inputs, caches, None)
    }

    /// [`Self::forward_with_caches`] projecting every position
    /// (`row == None`) or only position `row` (`[B, 1, vocab]`, the prefill's
    /// sampled row, #3070). Every layer still runs over all rows, so the
    /// recurrent and KV state advance exactly as in the full forward.
    fn forward_rows_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [FalconH1LayerCache],
        row: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        // Pre-scaled embedding: the embedding_multiplier is folded into
        // `embed_tokens` (by the mlx-lm conversion, or by `sanitize_weights`
        // for a raw Hugging Face checkpoint), so no runtime scale is applied.
        let mut h = self.embed_tokens.forward(inputs);

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];

        // Single causal attention mask anchored on the KV offset. The conv
        // branch stays causal via left padding, so no separate mamba mask is
        // needed on the single-sequence (unpadded) path. A single row leaves
        // causality to MLX's causal mode where MLX fuses it (#3072).
        let attn_offset = caches.first().map(|c| c.offset()).unwrap_or(0);
        let attn_mask = self.layers.first().and_then(|layer| {
            let attn = &layer.self_attn;
            let attention = PrefillAttention::new(
                attn.num_heads as usize,
                attn.num_kv_heads as usize,
                attn.head_dim as usize,
            );
            prefill_causal_mask(
                seq_len,
                attn_offset,
                shape[0],
                attention,
                mlxcel_core::array_dtype(&h),
            )
        });

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            h = layer.forward(&h, cache, attn_mask.as_deref());
        }

        let h = mlxcel_core::generate::select_row(h, row);
        let h = self.final_layernorm.forward(&h);

        // Tied head: embed_tokens.as_linear(h) * (lm_head_mult / embedding_mult).
        // Untied head: lm_head with no extra factor.
        if let Some(ref head) = self.lm_head {
            head.forward(&h)
        } else {
            let logits = self.embed_tokens.as_linear(&h);
            scale_tied_head_logits(logits, self.tied_head_factor)
        }
    }

    pub fn load(model_path: &str) -> Result<(Self, ModelArgs), String> {
        let model_dir = Path::new(model_path);
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {e}"))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {e}"))?;

        let weights = crate::models::load_text_weights(model_dir, None)?;
        let model = Self::from_weights(args.clone(), weights)?;
        Ok((model, args))
    }

    /// Build from owned weights. Applies the Falcon-H1 sanitize internally so
    /// every load path (directory loader and the owned-weights route) produces
    /// the same canonical layout.
    pub fn from_weights(args: ModelArgs, weights: WeightMap) -> Result<Self, String> {
        args.validate_multipliers()?;
        let (weights, raw_hf) = sanitize_weights(weights, &args)?;
        let value_input_multiplier = if raw_hf {
            1.0
        } else {
            args.attention_in_multiplier
        };
        // The correction assumes mlx-lm's `sanitize()` (checked on 0.32.2),
        // which folds `attention_in_multiplier` into q_proj and k_proj but not
        // v_proj. Logged like the bias fold above, so a conversion from a
        // future mlx-lm that closes the gap is visible if it is applied twice.
        if value_input_multiplier != 1.0 {
            tracing::info!(
                "Falcon-H1: mlx-lm conversion, scaling the v_proj input by \
                 attention_in_multiplier {value_input_multiplier}, which mlx-lm (0.32.2) does \
                 not fold into v_proj"
            );
        }

        let gs = args.group_size();
        let bits = args.bits();

        let embed_tokens =
            UnifiedEmbedding::from_weights(&weights, "model.embed_tokens", gs, bits)?;

        let intermediate_size = args.mamba_d_ssm;
        let conv_dim = args.conv_dim();
        let head_dim = args.head_dim as i32;
        let mamba_head_dim = args.mamba_head_dim();
        let mamba_group_size = intermediate_size / args.mamba_n_groups;

        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let prefix = format!("model.layers.{i}");
            let mamba_prefix = format!("{prefix}.mamba");

            // Mamba2 mixer.
            let conv_weight = get_weight_copy(&weights, &format!("{mamba_prefix}.conv1d.weight"))?;
            let conv_bias = weights
                .get(&format!("{mamba_prefix}.conv1d.bias"))
                .map(|w| mlxcel_core::copy(w));
            let in_proj = UnifiedLinear::from_weights(
                &weights,
                &format!("{mamba_prefix}.in_proj"),
                gs,
                bits,
            )?;
            let out_proj = UnifiedLinear::from_weights(
                &weights,
                &format!("{mamba_prefix}.out_proj"),
                gs,
                bits,
            )?;
            let dt_bias = get_weight_copy(&weights, &format!("{mamba_prefix}.dt_bias"))?;
            let a_log = get_weight_copy(&weights, &format!("{mamba_prefix}.A_log"))?;
            let d_param = get_weight_copy(&weights, &format!("{mamba_prefix}.D"))?;

            let norm = if args.mamba_rms_norm {
                Some(MambaRMSNormGated {
                    weight: get_weight_copy(&weights, &format!("{mamba_prefix}.norm.weight"))?,
                    eps: args.rms_norm_eps,
                    group_size: mamba_group_size,
                    norm_before_gate: args.mamba_norm_before_gate,
                })
            } else {
                None
            };

            let mamba = FalconH1Mixer {
                num_heads: args.mamba_n_heads,
                ssm_state_size: args.mamba_d_state,
                conv_kernel_size: args.mamba_d_conv,
                intermediate_size,
                n_groups: args.mamba_n_groups,
                head_dim: mamba_head_dim,
                // Falcon-H1 fixes the SSM time-step limit to (0, +inf).
                time_step_limit: (0.0, f32::INFINITY),
                conv_dim,
                conv_weight,
                conv_bias,
                in_proj,
                dt_bias,
                a_log,
                d_param,
                norm,
                out_proj,
            };

            // Attention.
            let attn_prefix = format!("{prefix}.self_attn");
            let q_proj =
                UnifiedLinear::from_weights(&weights, &format!("{attn_prefix}.q_proj"), gs, bits)?;
            let k_proj =
                UnifiedLinear::from_weights(&weights, &format!("{attn_prefix}.k_proj"), gs, bits)?;
            let v_proj =
                UnifiedLinear::from_weights(&weights, &format!("{attn_prefix}.v_proj"), gs, bits)?;
            let o_proj =
                UnifiedLinear::from_weights(&weights, &format!("{attn_prefix}.o_proj"), gs, bits)?;
            let self_attn = FalconH1Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                num_heads: args.num_attention_heads as i32,
                num_kv_heads: args.num_key_value_heads as i32,
                head_dim,
                scale: (args.head_dim as f32).powf(-0.5),
                rope_base: args.rope_theta,
                key_multiplier: args.key_multiplier,
                value_input_multiplier,
            };

            // SwiGLU MLP.
            let ff_prefix = format!("{prefix}.feed_forward");
            let feed_forward = FalconH1MLP {
                gate_proj: UnifiedLinear::from_weights(
                    &weights,
                    &format!("{ff_prefix}.gate_proj"),
                    gs,
                    bits,
                )?,
                up_proj: UnifiedLinear::from_weights(
                    &weights,
                    &format!("{ff_prefix}.up_proj"),
                    gs,
                    bits,
                )?,
                down_proj: UnifiedLinear::from_weights(
                    &weights,
                    &format!("{ff_prefix}.down_proj"),
                    gs,
                    bits,
                )?,
            };

            let input_layernorm = RMSNorm::new(
                get_weight_copy(&weights, &format!("{prefix}.input_layernorm.weight"))?,
                args.rms_norm_eps,
            );
            let pre_ff_layernorm = RMSNorm::new(
                get_weight_copy(&weights, &format!("{prefix}.pre_ff_layernorm.weight"))?,
                args.rms_norm_eps,
            );

            layers.push(FalconH1DecoderLayer {
                mamba,
                self_attn,
                feed_forward,
                input_layernorm,
                pre_ff_layernorm,
            });
        }

        let final_layernorm = RMSNorm::new(
            get_weight_copy(&weights, "model.final_layernorm.weight")?,
            args.rms_norm_eps,
        );

        let lm_head = if args.tie_word_embeddings {
            None
        } else {
            Some(UnifiedLinear::from_weights(&weights, "lm_head", gs, bits)?)
        };

        let internal_caches: Vec<FalconH1LayerCache> = (0..args.num_hidden_layers)
            .map(|_| FalconH1LayerCache::new())
            .collect();
        let tied_head_factor = args.tied_head_factor();
        let eos_token_ids = args.eos_token_ids();

        Ok(Self {
            config: args,
            embed_tokens,
            layers,
            final_layernorm,
            lm_head,
            tied_head_factor,
            eos_token_ids,
            fallback: RefCell::new(internal_caches),
        })
    }
}

/// Multiply tied-head logits by `factor`, the
/// `lm_head_multiplier / embedding_multiplier` ratio.
///
/// A subnormal factor is applied as a normal factor times an exact power of
/// two: Metal flushes a subnormal scalar operand to zero, which turned every
/// logit to 0 even where the product is a normal f32. Scaling a subnormal by
/// 2^64 is exact, and so is the final 2^-64 step for any normal result, so
/// normal logits keep the single-multiply bits; only a product that is itself
/// subnormal may still be flushed (issue #3806).
fn scale_tied_head_logits(logits: UniquePtr<MlxArray>, factor: f32) -> UniquePtr<MlxArray> {
    if factor == 1.0 {
        return logits;
    }
    if factor != 0.0 && !factor.is_normal() {
        const SHIFT: i32 = 64;
        let scaled = mlxcel_core::multiply_scalar(&logits, factor * 2f32.powi(SHIFT));
        return mlxcel_core::multiply_scalar(&scaled, 2f32.powi(-SHIFT));
    }
    mlxcel_core::multiply_scalar(&logits, factor)
}

// Weight sanitize.
//
// Depthwise conv weight orientation. PyTorch stores `conv1d.weight` as
// `[conv_dim, 1, d_conv]`; MLX/mlxcel wants `[conv_dim, d_conv, 1]`. The
// mlx-community checkpoints are already MLX-layout (`shape[-1] == 1`), so this
// is a no-op there but keeps raw HF exports loadable.
//
// The PyTorch orientation is also the raw Hugging Face marker the reference
// `sanitize()` uses to decide whether the MUP multipliers still have to be
// folded: a raw export has none folded, an mlx-lm conversion has every one
// but `key_multiplier` folded. `key_multiplier` is never folded here; the
// attention applies it at runtime for both layouts. See the module docs.
//
// Returns the weights and whether the checkpoint was raw Hugging Face. An
// mlx-lm conversion's biases take their output-side factor here, which
// mlx-lm leaves out (#3806); its `v_proj` gap is closed by the attention.
fn sanitize_weights(mut weights: WeightMap, args: &ModelArgs) -> Result<(WeightMap, bool), String> {
    let raw_hf = checkpoint_is_raw_hf(&weights, args)?;
    if raw_hf {
        let folded = fold_multipliers(&mut weights, args, FoldScope::RawHf)?;
        tracing::info!(
            "Falcon-H1: raw Hugging Face checkpoint, folded the muP multipliers into {folded} tensors"
        );
    } else {
        let folded = fold_multipliers(&mut weights, args, FoldScope::MlxLayoutBiases)?;
        if folded > 0 {
            tracing::info!(
                "Falcon-H1: mlx-lm conversion, scaled {folded} biases by the muP output \
                 multipliers mlx-lm folds into weights only"
            );
        }
    }
    let conv_keys: Vec<String> = weights
        .keys()
        .filter(|k| k.contains("conv1d.weight"))
        .cloned()
        .collect();
    for k in conv_keys {
        if let Some(v) = weights.get(&k) {
            let shape = mlxcel_core::array_shape(v);
            if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                let transposed = mlxcel_core::swap_axes(v, -1, -2);
                weights.insert(k, transposed);
            }
        }
    }
    Ok((weights, raw_hf))
}

/// Whether the checkpoint is a raw Hugging Face export: its depthwise
/// `conv1d.weight` tensors are in PyTorch `[conv_dim, 1, d_conv]` layout
/// rather than MLX `[conv_dim, d_conv, 1]`. This is equivalent to the test
/// the mlx-lm reference `sanitize()` makes on layer 0, applied to every layer.
///
/// The classification is shared with the OpenXLA emitter
/// ([`mlxcel_core::falcon_h1_layout::falcon_h1_layout`]), so both backends
/// read a checkpoint under the same contract. Refused, naming the tensor:
/// - a `conv1d.weight` that is neither layout for the config's `conv_dim`
///   and `mamba_d_conv`;
/// - a checkpoint mixing both layouts across layers, since one half would be
///   folded and the other not;
/// - `mamba_d_conv == 1` when the fold would change a tensor: `[conv_dim, 1, 1]`
///   is both layouts, so whether the multipliers are already folded cannot
///   be told (mlx-lm treats it as MLX). With every folded multiplier at 1.0
///   the answer does not matter and the checkpoint loads. Every released
///   Falcon-H1 config sets `mamba_d_conv = 4`.
fn checkpoint_is_raw_hf(weights: &WeightMap, args: &ModelArgs) -> Result<bool, String> {
    use mlxcel_core::falcon_h1_layout::{FalconH1ConvDims, FalconH1Layout, falcon_h1_layout};
    // A negative dim cannot occur; mapping it past every real one keeps it a mismatch.
    let convs: Vec<(&str, Vec<usize>)> = weights
        .iter()
        .filter(|(name, _)| name.ends_with(".mamba.conv1d.weight"))
        .map(|(name, value)| {
            let shape = mlxcel_core::array_shape(value)
                .into_iter()
                .map(|d| usize::try_from(d).unwrap_or(usize::MAX))
                .collect();
            (name.as_str(), shape)
        })
        .collect();
    let dims = FalconH1ConvDims {
        d_ssm: args.mamba_d_ssm,
        n_groups: args.mamba_n_groups,
        d_state: args.mamba_d_state,
        d_conv: args.mamba_d_conv,
    };
    let layout = falcon_h1_layout(
        convs.iter().map(|(name, shape)| (*name, shape.as_slice())),
        dims,
        args.raw_fold_is_identity(),
    )?;
    Ok(layout == FalconH1Layout::RawHf)
}

/// The `(module prefix, weight factor, bias factor)` table of the raw
/// Hugging Face fold for every module scaled by a single factor (all but
/// `mamba.in_proj`, whose rows take the per-segment `mup_vector`).
/// `key_multiplier` is not in it; the attention applies it at runtime. The
/// bias column is also what an mlx-lm conversion's biases still owe
/// ([`FoldScope::MlxLayoutBiases`]).
fn raw_fold_factors(args: &ModelArgs) -> Vec<(String, f32, f32)> {
    let mut scalar: Vec<(String, f32, f32)> = vec![
        (
            "model.embed_tokens".to_string(),
            args.embedding_multiplier,
            1.0,
        ),
        ("lm_head".to_string(), args.lm_head_multiplier, 1.0),
    ];
    let [gate, down] = args.mlp_gate_down_multipliers();
    for i in 0..args.num_hidden_layers {
        let attn = format!("model.layers.{i}.self_attn");
        let attn_in = args.attention_in_multiplier;
        let attn_out = args.attention_out_multiplier;
        scalar.extend([
            (format!("{attn}.q_proj"), attn_in, 1.0),
            // `key_multiplier` stays out of the fold: the attention applies it
            // to the k_proj output (bias included) at runtime.
            (format!("{attn}.k_proj"), attn_in, 1.0),
            (format!("{attn}.v_proj"), attn_in, 1.0),
            (format!("{attn}.o_proj"), attn_out, attn_out),
            (
                format!("model.layers.{i}.mamba.out_proj"),
                args.ssm_out_multiplier,
                args.ssm_out_multiplier,
            ),
            (
                format!("model.layers.{i}.feed_forward.gate_proj"),
                gate,
                gate,
            ),
            (
                format!("model.layers.{i}.feed_forward.down_proj"),
                down,
                down,
            ),
        ]);
    }
    scalar
}

/// Which tensors [`fold_multipliers`] scales.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldScope {
    /// A raw Hugging Face checkpoint: every weight and bias, as
    /// `transformers` `FalconH1` applies the factors (module docs).
    RawHf,
    /// An mlx-lm conversion: biases only. mlx-lm's `sanitize()` scales
    /// `*.weight` tensors only, so the biases of `o_proj`, `mamba.out_proj`,
    /// `gate_proj`, `down_proj` and `mamba.in_proj` keep their raw values,
    /// while the reference scales each by its output-side factor (#3806).
    MlxLayoutBiases,
}

/// Folds the MUP multipliers into the tensors `scope` names, matching
/// `transformers` `FalconH1` (module docs). Returns the number of tensors
/// changed. `key_multiplier` is left to the runtime.
///
/// A weight takes the product of its input- and output-side factors; a bias
/// takes only the output-side factor, since an input scale does not reach it:
/// `(W (s x) + b) t = (s t W) x + t b`. A bias is a plain array in every
/// checkpoint format (quantization packs `.weight` only), so it can be
/// scaled on either layout.
fn fold_multipliers(
    weights: &mut WeightMap,
    args: &ModelArgs,
    scope: FoldScope,
) -> Result<usize, String> {
    let raw = scope == FoldScope::RawHf;
    let mut folded = 0usize;
    for (prefix, weight_factor, bias_factor) in &raw_fold_factors(args) {
        if raw {
            refuse_quantized_raw(weights, prefix)?;
        }
        for (suffix, factor) in [("weight", *weight_factor), ("bias", *bias_factor)] {
            if !raw && suffix == "weight" {
                continue;
            }
            let name = format!("{prefix}.{suffix}");
            if factor == 1.0 {
                continue;
            }
            if let Some(value) = weights.get(&name) {
                let scaled = mlxcel_core::multiply_scalar(value, factor);
                weights.insert(name, scaled);
                folded += 1;
            }
        }
    }

    // `in_proj` rows are `z [d_ssm] | x [d_ssm] | B [G*S] | C [G*S] | dt [heads]`;
    // the reference `mup_vector` scales each segment by `ssm_multipliers[i]`.
    let mup = args.ssm_segment_multipliers();
    let d_ssm = args.mamba_d_ssm;
    let gs = args.mamba_n_groups * args.mamba_d_state;
    let bounds = [
        0,
        d_ssm,
        2 * d_ssm,
        2 * d_ssm + gs,
        2 * d_ssm + 2 * gs,
        args.projection_size(),
    ];
    for i in 0..args.num_hidden_layers {
        let prefix = format!("model.layers.{i}.mamba.in_proj");
        if raw {
            refuse_quantized_raw(weights, &prefix)?;
        }
        for (suffix, input_factor) in [("weight", args.ssm_in_multiplier), ("bias", 1.0)] {
            if !raw && suffix == "weight" {
                continue;
            }
            let name = format!("{prefix}.{suffix}");
            let Some(value) = weights.get(&name) else {
                continue;
            };
            let factors = mup.map(|m| m * input_factor);
            if factors.iter().all(|&f| f == 1.0) {
                continue;
            }
            let shape = mlxcel_core::array_shape(value);
            if shape.first().map(|&rows| rows as usize) != Some(args.projection_size()) {
                return Err(format!(
                    "Falcon-H1 {name} has shape {shape:?}, but the config gives {} output rows \
                     (mamba_d_ssm {d_ssm} x 2 + mamba_n_groups x mamba_d_state {gs} x 2 + \
                     mamba_n_heads {})",
                    args.projection_size(),
                    args.mamba_n_heads
                ));
            }
            let parts: Vec<UniquePtr<MlxArray>> = factors
                .iter()
                .enumerate()
                .map(|(seg, &factor)| {
                    let rows = slice_axis(value, 0, bounds[seg] as i32, bounds[seg + 1] as i32);
                    mlxcel_core::multiply_scalar(&rows, factor)
                })
                .collect();
            let refs: Vec<&MlxArray> = parts.iter().map(|p| &**p).collect();
            let scaled = mlxcel_core::concatenate_many(&refs, 0);
            weights.insert(name, scaled);
            folded += 1;
        }
    }
    Ok(folded)
}

/// A multiplier cannot be folded into packed integer weights, and a raw
/// Hugging Face Falcon-H1 export is never quantized in the MLX format, so a
/// `.scales` plane in that layout is refused rather than served unscaled.
fn refuse_quantized_raw(weights: &WeightMap, prefix: &str) -> Result<(), String> {
    if weights.contains_key(&format!("{prefix}.scales")) {
        return Err(format!(
            "Falcon-H1 checkpoint has the raw Hugging Face conv1d layout but a quantized \
             {prefix}; its muP multipliers cannot be folded into quantized weights \
             (convert it with mlx-lm, or load the unquantized export)"
        ));
    }
    Ok(())
}

fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {name}"))
}

// LanguageModel trait implementation.

impl LanguageModel for FalconH1Model {
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(vec![
            LayerStateKind::FullAndRecurrent;
            self.config.num_hidden_layers
        ])
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            (0..self.config.num_hidden_layers)
                .map(|_| LayerState::KvAndRecurrent {
                    kv: KVCache::new(),
                    recurrent: RecurrentState::with_slots(&FALCON_H1_MAMBA_SLOTS),
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(FALCON_H1_LAYER_STATE_SNAPSHOT)
    }

    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_layer_state(
        &self,
        request: &LayerStateForward<'_>,
        rows: &mut [&mut [LayerState]],
    ) -> Result<UniquePtr<MlxArray>, String> {
        let shape = mlxcel_core::array_shape(request.input_ids);
        check_forward_rows("Falcon-H1", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            let mut caches = LentStates::<FalconH1LayerCache>::take(state)?;
            return Ok(self.forward_rows_with_caches(
                request.input_ids,
                &mut caches,
                request.last_pos,
            ));
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Falcon-H1 forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentStates<'_, FalconH1LayerCache>> = rows
            .iter_mut()
            .map(|state| LentStates::<FalconH1LayerCache>::take(state))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<FalconH1LayerCache>> =
            lent.iter_mut().map(LentStates::take_vec).collect();
        let logits = if shape[1] != 1 || request.mask.is_some() {
            let outputs: Vec<_> = typed
                .iter_mut()
                .enumerate()
                .map(|(i, cache)| {
                    let row = mlxcel_core::slice(
                        request.input_ids,
                        &[i as i32, 0],
                        &[i as i32 + 1, shape[1]],
                    );
                    self.forward_with_caches(&row, cache)
                })
                .collect();
            mlxcel_core::concatenate_many(&outputs.iter().map(|x| &**x).collect::<Vec<_>>(), 0)
        } else {
            self.forward_native_decode(request.input_ids, &mut typed)
        };
        for (row, caches) in lent.iter_mut().zip(typed) {
            row.replace(caches);
        }
        Ok(logits)
    }

    fn forward_batched(
        &self,
        input: &MlxArray,
        caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input, None, caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input: &MlxArray,
        ids: Option<&[SequenceId]>,
        caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = crate::models::ssm_layer_state::check_legacy_batched_with_ids(
            "Falcon-H1",
            input,
            ids,
            caches.len(),
        );
        if caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn forward(
        &self,
        input: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input, &mut fallback)
    }

    fn make_caches(&self) -> Vec<KVCache> {
        *self.fallback.borrow_mut() = FalconH1Model::make_caches(self);
        (0..self.config.num_hidden_layers)
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Every layer keeps an FP16 `KVCache` beside its Mamba state.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.config.num_hidden_layers, |_| {
            LayerStateKind::FullAndRecurrent
        })
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Padding tokens corrupt the Mamba2 conv/ssm recurrent state.
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = FalconH1Model::make_caches(self);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Falcon-H1", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
    }

    fn last_row_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> Option<UniquePtr<MlxArray>> {
        if input_embeddings.is_some() {
            return None;
        }
        if let Some(id) = seq_id {
            refuse_sequence_id("Falcon-H1", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        Some(self.forward_rows_with_caches(input_ids, &mut fallback, Some(last_pos)))
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }
}
