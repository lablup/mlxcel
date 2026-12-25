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

//! Phi3 model implementation using mlxcel-core
//!
//! Key differences from standard Llama:
//! - Fused QKV projection (single linear outputs Q, K, V concatenated)
//! - Fused gate_up projection in MLP (single linear outputs gate, up concatenated)
//! - Optional partial RoPE for Phi4MM-style checkpoints

use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, route_batched_decode};
use mlxcel_core::layers::{KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

// Configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(remote = "Self")]
pub struct ModelArgs {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,

    #[serde(default)]
    pub head_dim: Option<usize>,

    #[serde(default)]
    pub num_key_value_heads: Option<usize>,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f32,

    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,

    /// Trained context length, as the Phi checkpoints actually spell it.
    ///
    /// `microsoft/Phi-3.5-mini-instruct` and `microsoft/Phi-4-multimodal-instruct`
    /// put `original_max_position_embeddings` at the top level of `config.json`
    /// and not inside `rope_scaling`, so a reader that only looks in the block
    /// falls back to its default and is right by luck. Resolved through
    /// [`ModelArgs::original_max_position_embeddings`].
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    #[serde(rename = "type", default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub factor: Option<f32>,
    #[serde(default)]
    pub low_freq_factor: Option<f32>,
    #[serde(default)]
    pub high_freq_factor: Option<f32>,
    #[serde(default)]
    pub original_max_position_embeddings: Option<usize>,
    /// SuScaledRoPE / longrope: per-dimension scaling factors for long sequences.
    #[serde(default)]
    pub long_factor: Option<Vec<f64>>,
    /// SuScaledRoPE / longrope: per-dimension scaling factors for short sequences.
    #[serde(default)]
    pub short_factor: Option<Vec<f64>>,
    /// Attention-magnitude multiplier for the short table, overriding the
    /// default `sqrt(1 + ln(M / L) / ln(L))`. Present on the Phi-4 configs.
    #[serde(default)]
    pub short_mscale: Option<f32>,
    /// Attention-magnitude multiplier for the long table, overriding the same
    /// default.
    #[serde(default)]
    pub long_mscale: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    10000.0
}

fn default_partial_rotary_factor() -> f32 {
    1.0
}

fn default_max_position_embeddings() -> usize {
    131072
}

impl ModelArgs {
    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn rope_dims(&self) -> usize {
        ((self.head_dim() as f32) * self.partial_rotary_factor) as usize
    }

    /// Trained context length `L`: the length up to which LongRoPE uses
    /// `short_factor`, and the base of the default attention-magnitude scale.
    ///
    /// The `rope_scaling` block wins when it carries the key, then the top
    /// level, then 4096. Both spellings occur in the wild and the shipped Phi
    /// checkpoints use the top-level one.
    pub fn original_max_position_embeddings(&self) -> usize {
        self.rope_scaling
            .as_ref()
            .and_then(|s| s.original_max_position_embeddings)
            .or(self.original_max_position_embeddings)
            .unwrap_or_else(crate::models::config::default_original_max_position_embeddings)
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }
}

// SuScaledRoPE / LongRoPE tables.

/// Rotated queries, keys and values, `[B, H, L, D]` each.
pub(crate) type Qkv = (
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
    UniquePtr<MlxArray>,
);

/// One LongRoPE frequency table and the attention-magnitude scale that belongs
/// to it.
///
/// Used by: Phi3, Phi3V, Phi4MM (`longrope` / `su` scaling)
pub struct SuRopeTable {
    /// `factor[i] * rope_theta ^ (2i / rope_dims)`, shape `[rope_dims / 2]`.
    pub freqs: UniquePtr<MlxArray>,
    /// Multiplier applied to the rotary prefix of Q and K before rotation.
    ///
    /// Upstream scales `cos` and `sin` instead; RoPE is linear in its input, so
    /// scaling Q and K first is the same map and costs one multiply.
    pub scale: f32,
    /// `scale` as a `[1]` array, so the graph path allocates nothing per token.
    /// `None` when the scale is exactly 1.0 and the multiply can be skipped.
    scale_arr: Option<UniquePtr<MlxArray>>,
}

impl SuRopeTable {
    /// Build the table for one factor list.
    ///
    /// `factor` must hold at least `rope_dims / 2` entries; the caller checks
    /// that before constructing.
    fn new(factor: &[f64], rope_dims: usize, rope_base: f64, scale: f32) -> Self {
        let half_dims = rope_dims / 2;
        // The divisor arithmetic is shared with the OpenXLA emitter (#4195).
        let freqs: Vec<f32> =
            mlxcel_core::rope_scaling_math::longrope_divisors(factor, rope_dims, rope_base)
                .into_iter()
                .map(|freq| freq as f32)
                .collect();
        Self {
            freqs: mlxcel_core::from_slice_f32(&freqs, &[half_dims as i32]),
            scale,
            scale_arr: ((scale - 1.0).abs() > 1e-6)
                .then(|| mlxcel_core::from_slice_f32(&[scale], &[1])),
        }
    }

    /// Multiply the first `rope_dims` channels of `x` by [`Self::scale`],
    /// leaving any non-rotary tail alone. Returns `None` when the scale is 1.0
    /// and there is nothing to do.
    pub(crate) fn scale_rotary_prefix(
        &self,
        x: &MlxArray,
        rope_dims: i32,
    ) -> Option<UniquePtr<MlxArray>> {
        let scale_arr = self.scale_arr.as_ref()?;
        let shape = mlxcel_core::array_shape(x);
        let last = shape.len() - 1;
        let mut rotary_end = shape.clone();
        rotary_end[last] = rope_dims;
        let rotary = mlxcel_core::slice(x, &vec![0; shape.len()], &rotary_end);
        let rotary = mlxcel_core::multiply(&rotary, scale_arr);
        Some(mlxcel_core::slice_update(
            x,
            &rotary,
            &vec![0; shape.len()],
            &rotary_end,
        ))
    }
}

/// Both LongRoPE tables and the position threshold that chooses between them.
///
/// The trained model rotates with `short_factor` while the sequence still fits
/// in `original_max_position_embeddings` and with `long_factor` beyond it, which
/// is what
/// [`Phi3LongRoPEScaledRotaryEmbedding`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/phi3/modeling_phi3.py)
/// does. On `microsoft/Phi-3.5-mini-instruct` the two tables are far apart (the
/// low-frequency `long_factor` entries reach 64.8 where `short_factor` stays
/// under 2.9), so using one table everywhere mis-rotates every prompt on the
/// other side of the threshold.
///
/// Note that mlx-lm is not the reference here.
/// [`SuScaledRotaryEmbedding`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/rope_utils.py)
/// accepts `short_factor` and `short_mscale` and then builds its frequencies
/// from `long_factor` and its scale from `long_mscale` alone, so it applies the
/// long table at every position. A short-prompt comparison against mlx-lm
/// therefore disagrees with the checkpoint, and a short-prompt comparison
/// against transformers agrees with it.
///
/// Used by: Phi3, Phi3V, Phi4MM
pub struct SuRope {
    short: SuRopeTable,
    long: SuRopeTable,
    /// `original_max_position_embeddings`, the trained context the short table
    /// covers.
    original_max: i32,
}

impl SuRope {
    /// Build both tables from a `longrope` / `su` config, or `None` when the
    /// block names another scheme or carries no usable factor list.
    fn from_args(args: &ModelArgs) -> Option<Self> {
        Self::from_scaling(
            args.rope_scaling.as_ref()?,
            args.rope_dims(),
            args.rope_theta,
            args.max_position_embeddings,
            args.original_max_position_embeddings(),
        )
    }

    /// Build both tables from a `rope_scaling` block and the config values it
    /// depends on, or `None` when the block names another scheme or carries no
    /// usable factor list. `original_max` is the resolved trained context
    /// (block value, then top level, then the family default).
    ///
    /// Used by: Phi3 (through `from_args`), PhiMoE
    pub(crate) fn from_scaling(
        scaling: &RopeScaling,
        rope_dims: usize,
        rope_theta: f32,
        max_position_embeddings: usize,
        original_max: usize,
    ) -> Option<Self> {
        let rope_type = scaling.rope_type.as_deref().unwrap_or("");
        if rope_type != "longrope" && rope_type != "su" {
            return None;
        }

        let half_dims = rope_dims / 2;
        let long_factor = scaling.long_factor.as_ref()?;
        if half_dims == 0 || long_factor.len() < half_dims {
            return None;
        }
        // A block that carries only `long_factor` keeps its pre-#1358 behavior:
        // one table, used at every position.
        let short_factor = match scaling.short_factor.as_ref() {
            Some(short) if short.len() >= half_dims => short,
            _ => long_factor,
        };

        let default_scale = default_su_scale(max_position_embeddings, original_max);
        let rope_base = rope_theta as f64;

        Some(Self {
            short: SuRopeTable::new(
                short_factor,
                rope_dims,
                rope_base,
                scaling.short_mscale.unwrap_or(default_scale),
            ),
            long: SuRopeTable::new(
                long_factor,
                rope_dims,
                rope_base,
                scaling.long_mscale.unwrap_or(default_scale),
            ),
            original_max: original_max as i32,
        })
    }

    /// Which table a prompt of `total_prompt_len` tokens will be rotated with.
    ///
    /// The tag a `LanguageModel::rope_table_regime` caller compares for
    /// equality: `0` is the short table, `1` the long one. It answers the same
    /// question as [`Self::table_for`] but from the sequence length alone, which
    /// is what the server prompt cache has when it decides whether one request's
    /// KV may be restored into another's.
    pub(crate) fn regime(&self, total_prompt_len: usize) -> u8 {
        u8::from(total_prompt_len > self.original_max.max(0) as usize)
    }

    /// The longest sequence the short table covers, for
    /// `LanguageModel::rope_table_threshold`.
    ///
    /// Used by: Phi3 (and the VLMs over it), PhiMoE
    pub(crate) fn threshold(&self) -> Option<usize> {
        usize::try_from(self.original_max).ok()
    }

    /// Pick the table for one forward pass.
    ///
    /// The choice belongs to the whole sequence, not to this pass. A prompt
    /// longer than one prefill chunk arrives as several passes over the same
    /// cache, and deciding from `offset + seq_len` would rotate the head of a
    /// threshold-crossing prompt with the short table and its tail with the
    /// long one. So a chunked prefill announces the prompt length through
    /// [`mlxcel_core::prefill_span`] and that answers the question for every
    /// chunk; a single-pass prefill announces nothing because its own
    /// `offset + seq_len` is already the sequence length. Taking the larger of
    /// the two means an under-announcing driver still cannot make a long
    /// sequence look short. The pads of a tile-aligned piece are not part of
    /// the sequence, so they come off `seq_len`: they are trimmed after the
    /// forward, and decode would go on with the other table.
    ///
    /// Decode announces nothing either, so a generation that crosses the
    /// threshold flips to the long table at `offset + 1 > L` and leaves the
    /// short-table keys already in the cache alone. Transformers instead drops
    /// the cache and re-encodes the sequence with the long table at that point;
    /// see `docs/supported-models.md` for the divergence this leaves.
    ///
    /// A single-sequence attention forward goes through
    /// [`Self::qkv_per_table`], which asks this once per side of the threshold
    /// for a verify block that crosses it. Batched decode asks once per row.
    pub(crate) fn table_for(&self, offset: i32, seq_len: i32) -> &SuRopeTable {
        let pads = mlxcel_core::prefill_span::current_padding();
        let pass_end = offset.saturating_add(seq_len - pads);
        let span =
            mlxcel_core::prefill_span::current().map_or(pass_end, |total| total.max(pass_end));
        if span > self.original_max {
            &self.long
        } else {
            &self.short
        }
    }

    /// Q, K and V of one attention forward over `x` (`[B, L, hidden]`) at
    /// `offset`: `f(rows, table, start)` projects `rows` and rotates them from
    /// position `start` with `table`.
    ///
    /// `f` runs once over all of `x`, except for a speculative verify block
    /// that crosses the threshold. Its rows are decode steps, and each step
    /// picks its own table, so `f` runs once per side and the parts are joined
    /// on the sequence axis (#4371).
    ///
    /// Used by: Phi3 (and the VLMs over it), PhiMoE
    pub(crate) fn qkv_per_table(
        &self,
        x: &MlxArray,
        offset: i32,
        f: impl Fn(&MlxArray, &SuRopeTable, i32) -> Qkv,
    ) -> Qkv {
        let seq_len = mlxcel_core::array_shape(x)[1];
        let Some(head) = self.verify_block_split(offset, seq_len) else {
            return f(x, self.table_for(offset, seq_len), offset);
        };
        let part = |start: i32, end: i32| {
            f(
                &mlxcel_core::utils::slice_axis(x, 1, start, end),
                self.table_for(offset + start, end - start),
                offset + start,
            )
        };
        let (short, long) = (part(0, head), part(head, seq_len));
        (
            mlxcel_core::concatenate(&short.0, &long.0, 2),
            mlxcel_core::concatenate(&short.1, &long.1, 2),
            mlxcel_core::concatenate(&short.2, &long.2, 2),
        )
    }

    /// Rows of a verify block that sit below the threshold, when others sit
    /// above it. `None` for every other pass: a prefill keeps one table for
    /// the whole prompt, and an unannounced single-pass prefill is told apart
    /// only by not running in the speculative scope.
    fn verify_block_split(&self, offset: i32, seq_len: i32) -> Option<i32> {
        let head = self.original_max.saturating_sub(offset);
        (head > 0
            && head < seq_len
            && mlxcel_core::cache::speculative_append_active()
            && mlxcel_core::prefill_span::current().is_none())
        .then_some(head)
    }
}

/// The attention-magnitude scale LongRoPE uses when the config overrides
/// neither `short_mscale` nor `long_mscale`: `sqrt(1 + ln(M / L) / ln(L))`.
fn default_su_scale(max_position_embeddings: usize, original_max: usize) -> f32 {
    // Shared with the OpenXLA emitter (#4195).
    mlxcel_core::rope_scaling_math::longrope_default_scale(max_position_embeddings, original_max)
        as f32
}

// Phi3 Attention (with fused QKV).
pub struct Phi3Attention {
    // Phi3 uses fused QKV projection: outputs [Q, K, V] concatenated
    pub qkv_proj: UnifiedLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_dims: i32,
    pub rope_base: f32,
    /// SuScaledRoPE: the short and long frequency tables, and the position
    /// threshold that selects between them. `None` unless the config carries a
    /// `longrope` / `su` block with usable factors.
    /// Used by: Phi4MM, Phi3V (longrope scaling)
    pub su_rope: Option<SuRope>,
}

impl Phi3Attention {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let b = shape[0];
        let l = shape[1];

        let offset = cache.offset;

        // Fused QKV split + RoPE preparation. The SuScaledRoPE quantized path
        // scales only the rotary prefix and keeps the
        // projection/split/reshape/transpose/RoPE chain in one bridge call.
        // Both paths take the table selected here, so they cannot disagree
        // about which one these rows rotate with.
        let (q, k, v) = match self.su_rope.as_ref() {
            Some(su) => su.qkv_per_table(x, offset, |x, table, offset| {
                self.qkv_proj
                    .forward_fused_qkv_split_su_scaled_rope(
                        x,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        self.rope_dims,
                        &table.freqs,
                        table.scale,
                        offset,
                    )
                    .unwrap_or_else(|| {
                        let rows = mlxcel_core::array_shape(x)[1];
                        self.prepare_qkv_with_rope(x, b, rows, offset, Some(table))
                    })
            }),
            None => self.prepare_qkv_with_rope(x, b, l, offset, None),
        };

        // Update KV cache and get sliced views
        let (cache_k, cache_v) = cache.update_and_fetch(k, v);

        // Scaled dot-product attention
        let attn_out = if l > 1 && mask.is_none() {
            // Prefill: use causal masking
            mlxcel_core::causal_attention(&q, &cache_k, &cache_v, self.scale, 0.0, 0)
        } else {
            // Single token or explicit mask
            let mask_ptr = mask.map(|m| m as *const _).unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &q, &cache_k, &cache_v, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        self.o_proj.forward(&attn_out)
    }

    fn prepare_qkv_with_rope(
        &self,
        x: &MlxArray,
        b: i32,
        l: i32,
        offset: i32,
        su_table: Option<&SuRopeTable>,
    ) -> Qkv {
        let qkv = self.qkv_proj.forward(x);
        let q_size = self.num_heads * self.head_dim;
        let kv_size = self.num_kv_heads * self.head_dim;

        let q = mlxcel_core::slice_last_dim(&qkv, 0, q_size);
        let k = mlxcel_core::slice_last_dim(&qkv, q_size, q_size + kv_size);
        let v = mlxcel_core::slice_last_dim(&qkv, q_size + kv_size, q_size + 2 * kv_size);

        let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
        let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
        let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

        let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
        let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
        let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

        let (q, k) = if let Some(table) = su_table {
            let (q, k) = self.scale_su_rope_rotary_prefix(&q, &k, table);
            let q = mlxcel_core::fast_rope_with_freqs(
                &q,
                self.rope_dims,
                false,
                1.0,
                offset,
                &table.freqs,
            );
            let k = mlxcel_core::fast_rope_with_freqs(
                &k,
                self.rope_dims,
                false,
                1.0,
                offset,
                &table.freqs,
            );
            (q, k)
        } else {
            let q = mlxcel_core::fast_rope(&q, self.rope_dims, false, self.rope_base, 1.0, offset);
            let k = mlxcel_core::fast_rope(&k, self.rope_dims, false, self.rope_base, 1.0, offset);
            (q, k)
        };

        (q, k, v)
    }

    fn scale_su_rope_rotary_prefix(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        table: &SuRopeTable,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let scale = |x: &MlxArray| {
            table
                .scale_rotary_prefix(x, self.rope_dims)
                .unwrap_or_else(|| mlxcel_core::reshape(x, &mlxcel_core::array_shape(x)))
        };
        (scale(q), scale(k))
    }

    fn rotate_su_group(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
        rows: &[usize],
        table: &SuRopeTable,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        let q_rows: Vec<UniquePtr<MlxArray>> = rows
            .iter()
            .map(|&row| {
                mlxcel_core::slice(
                    q,
                    &[row as i32, 0, 0, 0],
                    &[row as i32 + 1, i32::MAX, i32::MAX, i32::MAX],
                )
            })
            .collect();
        let k_rows: Vec<UniquePtr<MlxArray>> = rows
            .iter()
            .map(|&row| {
                mlxcel_core::slice(
                    k,
                    &[row as i32, 0, 0, 0],
                    &[row as i32 + 1, i32::MAX, i32::MAX, i32::MAX],
                )
            })
            .collect();
        let q_refs: Vec<&MlxArray> = q_rows.iter().map(|row| &**row).collect();
        let k_refs: Vec<&MlxArray> = k_rows.iter().map(|row| &**row).collect();
        let q_group = mlxcel_core::concatenate_many(&q_refs, 0);
        let k_group = mlxcel_core::concatenate_many(&k_refs, 0);
        let (q_group, k_group) = self.scale_su_rope_rotary_prefix(&q_group, &k_group, table);
        let group_offsets: Vec<i32> = rows.iter().map(|&row| offsets[row]).collect();
        (
            mlxcel_core::fast_rope_batched_with_freqs(
                &q_group,
                self.rope_dims,
                false,
                1.0,
                &group_offsets,
                &table.freqs,
            ),
            mlxcel_core::fast_rope_batched_with_freqs(
                &k_group,
                self.rope_dims,
                false,
                1.0,
                &group_offsets,
                &table.freqs,
            ),
        )
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Fused QKV projection
        let qkv_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.qkv_proj", prefix),
            group_size,
            bits,
        )?;
        let o_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.o_proj", prefix), group_size, bits)?;

        let head_dim = args.head_dim() as i32;

        Ok(Self {
            qkv_proj,
            o_proj,
            num_heads: args.num_attention_heads as i32,
            num_kv_heads: args.num_kv_heads() as i32,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: args.rope_dims() as i32,
            rope_base: args.rope_theta,
            su_rope: SuRope::from_args(args),
        })
    }
}

impl mlxcel_core::batched_decode::SplitAttention for Phi3Attention {
    fn split_shape(&self) -> mlxcel_core::batched_decode::SplitAttentionShape {
        mlxcel_core::batched_decode::SplitAttentionShape {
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
        let Some(su) = self.su_rope.as_ref() else {
            return (
                mlxcel_core::fast_rope_batched(
                    q,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    1.0,
                    offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    k,
                    self.rope_dims,
                    false,
                    self.rope_base,
                    1.0,
                    offsets,
                ),
            );
        };

        let seq_len = mlxcel_core::array_shape(q)[2];
        let mut short_rows = Vec::new();
        let mut long_rows = Vec::new();
        for (row, &offset) in offsets.iter().enumerate() {
            if std::ptr::eq(su.table_for(offset, seq_len), &su.long) {
                long_rows.push(row);
            } else {
                short_rows.push(row);
            }
        }

        let mut q_rows: Vec<Option<UniquePtr<MlxArray>>> = std::iter::repeat_with(|| None)
            .take(offsets.len())
            .collect();
        let mut k_rows: Vec<Option<UniquePtr<MlxArray>>> = std::iter::repeat_with(|| None)
            .take(offsets.len())
            .collect();
        for (rows, table) in [(&short_rows, &su.short), (&long_rows, &su.long)] {
            if rows.is_empty() {
                continue;
            }
            let (q_group, k_group) = self.rotate_su_group(q, k, offsets, rows, table);
            for (group_row, &original_row) in rows.iter().enumerate() {
                q_rows[original_row] = Some(mlxcel_core::slice(
                    &q_group,
                    &[group_row as i32, 0, 0, 0],
                    &[group_row as i32 + 1, i32::MAX, i32::MAX, i32::MAX],
                ));
                k_rows[original_row] = Some(mlxcel_core::slice(
                    &k_group,
                    &[group_row as i32, 0, 0, 0],
                    &[group_row as i32 + 1, i32::MAX, i32::MAX, i32::MAX],
                ));
            }
        }
        let q_refs: Vec<&MlxArray> = q_rows
            .iter()
            .map(|row| row.as_deref().expect("phi3 LongRoPE Q row restored"))
            .collect();
        let k_refs: Vec<&MlxArray> = k_rows
            .iter()
            .map(|row| row.as_deref().expect("phi3 LongRoPE K row restored"))
            .collect();
        (
            mlxcel_core::concatenate_many(&q_refs, 0),
            mlxcel_core::concatenate_many(&k_refs, 0),
        )
    }
}

// Phi3 MLP (with fused gate_up).
pub struct Phi3MLP {
    // Fused gate_up projection: outputs [gate, up] concatenated
    pub gate_up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
    pub hidden_size: i32,
}

impl Phi3MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // Fused gate_up projection
        let gate_up = self.gate_up_proj.forward(x);

        // Split gate and up
        let gate = mlxcel_core::slice_last_dim(&gate_up, 0, self.hidden_size);
        let up = mlxcel_core::slice_last_dim(&gate_up, self.hidden_size, 2 * self.hidden_size);

        // SwiGLU: down_proj(silu(gate) * up)
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);

        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_up_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate_up_proj", prefix),
            group_size,
            bits,
        )?;
        let down_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.down_proj", prefix),
            group_size,
            bits,
        )?;

        Ok(Self {
            gate_up_proj,
            down_proj,
            hidden_size: args.intermediate_size as i32,
        })
    }
}

// Phi3 Transformer Block.
pub struct Phi3TransformerBlock {
    pub self_attn: Phi3Attention,
    pub mlp: Phi3MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl Phi3TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);
        let h = mlxcel_core::add(x, &attn_out);

        // Pre-norm FFN
        let normed = self.post_attention_layernorm.forward(&h);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        layer_idx: usize,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let normed = self.input_layernorm.forward(x);
        let qkv = self.self_attn.qkv_proj.forward(&normed);
        let q_size = self.self_attn.num_heads * self.self_attn.head_dim;
        let kv_size = self.self_attn.num_kv_heads * self.self_attn.head_dim;
        let q = mlxcel_core::slice_last_dim(&qkv, 0, q_size);
        let k = mlxcel_core::slice_last_dim(&qkv, q_size, q_size + kv_size);
        let v = mlxcel_core::slice_last_dim(&qkv, q_size + kv_size, q_size + 2 * kv_size);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = crate::models::batched_decode_cache::uniform_layer_metadata(
            caches, seq_len, 0, "phi3", layer_idx,
        );
        let attn = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );
        let attn = self.self_attn.o_proj.forward(&attn);
        let h = mlxcel_core::add(x, &attn);
        let normed = self.post_attention_layernorm.forward(&h);
        let ff = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn =
            Phi3Attention::from_weights(weights, args, &format!("{}.self_attn", prefix))?;
        let mlp = Phi3MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

        let input_norm_weight =
            get_weight_copy(weights, &format!("{}.input_layernorm.weight", prefix))?;
        let post_norm_weight = get_weight_copy(
            weights,
            &format!("{}.post_attention_layernorm.weight", prefix),
        )?;

        let input_layernorm = RMSNorm::new(input_norm_weight, args.rms_norm_eps);
        let post_attention_layernorm = RMSNorm::new(post_norm_weight, args.rms_norm_eps);

        Ok(Self {
            self_attn,
            mlp,
            input_layernorm,
            post_attention_layernorm,
        })
    }
}

// Phi3 Model.
pub struct Phi3Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<Phi3TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: UnifiedLinear,
}

impl Phi3Model {
    /// Forward pass through the entire model
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, None, caches, mask)
    }

    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = self.embed_tokens.forward(input_ids);
        for layer_idx in 0..self.layers.len() {
            let mut layer_caches = crate::models::batched_decode_cache::collect_layer_caches(
                batch_caches,
                "Phi3",
                layer_idx,
            );
            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, layer_idx, mask);
        }
        let h = self.norm.forward(&h);
        self.lm_head.forward(&h)
    }

    /// Forward with optional pre-computed embeddings (for VLM prefill).
    /// Used by: Phi4MM VLM, Phi4-SigLIP VLM
    pub fn forward_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        self.lm_head.forward(&h)
    }

    /// Embeddings (or the caller's), every layer and the final norm.
    fn hidden_states(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let mut h = if let Some(embeddings) = input_embeddings {
            mlxcel_core::copy(embeddings)
        } else {
            self.embed_tokens.forward(input_ids)
        };

        // Pass through transformer layers
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
        }

        // Final norm
        self.norm.forward(&h)
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only: the hidden state
    /// is sliced before the LM head, which acts per position.
    fn last_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.lm_head.forward(&row)
    }

    /// Get raw token embeddings (for VLM embedding merge).
    /// Used by: Phi4MM VLM, Phi4-SigLIP VLM
    pub fn get_embed_tokens(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embed_tokens.forward(input_ids)
    }

    /// Create KV caches for all layers
    pub fn make_caches(&self) -> Vec<KVCache> {
        (0..self.layers.len()).map(|_| KVCache::new()).collect()
    }

    /// Load model from directory
    pub fn load<P: AsRef<Path>>(model_dir: P) -> Result<(Self, ModelArgs), String> {
        let model_dir = model_dir.as_ref();

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("Failed to read config.json: {}", e))?;
        let config_str = crate::models::sanitize_config_json(&config_str);
        let args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;

        // Load weights
        let weights = crate::models::load_text_weights(model_dir, None)?;

        // Create model
        let model = Self::from_weights(&weights, &args)?;

        Ok((model, args))
    }

    /// Create model from loaded weights
    pub fn from_weights(weights: &WeightMap, args: &ModelArgs) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        // Load quantized embedding
        let embed_tokens =
            UnifiedEmbedding::from_weights(weights, "model.embed_tokens", group_size, bits)?;

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = Phi3TransformerBlock::from_weights(weights, args, i)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head
        let lm_head = if args.tie_word_embeddings {
            // Use embedding weights for lm_head
            UnifiedLinear::from_weights(weights, "model.embed_tokens", group_size, bits)?
        } else {
            UnifiedLinear::from_weights(weights, "lm_head", group_size, bits)?
        };

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }
}

// Helper Functions.
fn get_weight_copy(weights: &WeightMap, name: &str) -> Result<UniquePtr<MlxArray>, String> {
    weights
        .get(name)
        .map(|w| mlxcel_core::copy(w))
        .ok_or_else(|| format!("Weight not found: {}", name))
}

// LanguageModel trait implementation.
impl LanguageModel for Phi3Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, None, caches, mask, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        _seq_id: Option<mlxcel_core::cache::SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, input_embeddings, caches, mask, last_pos)
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Phi3Model::forward(self, input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_impl(input_ids, input_embeddings, caches, mask)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.get_embed_tokens(input_ids))
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Phi3Model::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("phi3")
    }

    /// LongRoPE picks its table from the whole prompt length, so a cached
    /// prefix is only valid for another request on the same side of
    /// `original_max_position_embeddings` (#1358).
    ///
    /// Read from layer 0's tables rather than from a copy of the config, so
    /// this cannot drift from what the attention layers actually rotate with. A
    /// checkpoint without a `longrope` / `su` block (`Phi-3-mini`, for example)
    /// builds no tables and answers `None`, which leaves prompt-cache reuse
    /// exactly as it was.
    fn rope_table_regime(&self, total_prompt_len: usize) -> Option<u8> {
        let su = self.layers.first()?.self_attn.su_rope.as_ref()?;
        Some(su.regime(total_prompt_len))
    }

    fn rope_table_threshold(&self) -> Option<usize> {
        self.layers.first()?.self_attn.su_rope.as_ref()?.threshold()
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        route_batched_decode(self, input_ids, batch_caches, |caches| {
            self.forward_batched_impl(input_ids, caches, mask)
        })
    }
}

#[cfg(test)]
#[path = "phi3_tests.rs"]
pub(crate) mod tests;
