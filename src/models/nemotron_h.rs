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

// Nemotron-H: NVIDIA's hybrid Mamba2+Transformer model for mlxcel-core
// Reference: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/nemotron_h.py
//
// Key features:
// - Hybrid architecture with configurable block types (M/*/−/E)
// - M = Mamba2 mixer, * = Attention, - = MLP, E = MoE
// - MambaRMSNormGated for Mamba blocks
// - Mixed cache: MambaCache for M blocks, KVCache for * blocks
// - relu^2 activation for MLP/MoE

use super::recurrent_batch::*;
use crate::models::switch_layers::{
    INV_GLOBAL_SCALE_LEAF, SwitchLinear, drain_expert_bank, eval_stacked_planes, gather_sort,
    scatter_unsort, validate_expert_quantization_params,
};
use mlxcel_core::batched_decode::{SplitAttention, SplitAttentionShape, forward_split_attention};
use mlxcel_core::cache::{
    BatchedAttentionMetadata, LayerState, LayerStateEncoding, LayerStateForward, LayerStateKind,
    LayerStateSnapshotSpec, RecurrentState, SequenceId,
};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel};
use mlxcel_core::layers::{KVCache, Linear, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::utils::{relu_squared, silu, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr, concatenate};
use serde::Deserialize;
use std::cell::RefCell;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::recurrent_snapshot::{push_optional, restore_optional};
use super::ssd_scan::{SsdEval, chunked_ssd_scan};
use super::ssm_layer_state::{check_forward_rows, refuse_sequence_id};

static SSD_PREFILL_DISPATCH_LOGGED: AtomicBool = AtomicBool::new(false);

// Configuration.
// Custom deserializer for hybrid_override_pattern which can be either:
// - A string like "MEMEM*EMEMEM*..." (each char is a block type)
// - A Vec<String> like ["M", "E", "M", ...]
// - null / absent (returns None)
fn deserialize_hybrid_pattern<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{self, Visitor};

    struct PatternVisitor;

    impl<'de> Visitor<'de> for PatternVisitor {
        type Value = Option<Vec<String>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a string or array of strings for hybrid_override_pattern, or null")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
        where
            E: de::Error,
        {
            // Convert string like "MEMEM*..." to Vec<String>
            Ok(Some(v.chars().map(|c| c.to_string()).collect()))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: de::SeqAccess<'de>,
        {
            let mut vec = Vec::new();
            while let Some(elem) = seq.next_element()? {
                vec.push(elem);
            }
            Ok(Some(vec))
        }
    }

    deserializer.deserialize_any(PatternVisitor)
}

fn deserialize_time_step_limit_opt<'de, D>(deserializer: D) -> Result<Option<(f32, f32)>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::{SeqAccess, Visitor};

    struct TimeStepLimitOptVisitor;

    impl<'de> Visitor<'de> for TimeStepLimitOptVisitor {
        type Value = Option<(f32, f32)>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a tuple of two numbers, or null/absent")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let first = match seq.next_element::<serde_json::Value>()? {
                Some(v) => time_step_limit_element(&v).map_err(serde::de::Error::custom)?,
                None => 0.0,
            };
            let second = match seq.next_element::<serde_json::Value>()? {
                Some(v) => time_step_limit_element(&v).map_err(serde::de::Error::custom)?,
                None => f32::INFINITY,
            };
            Ok(Some((first, second)))
        }
    }

    deserializer.deserialize_any(TimeStepLimitOptVisitor)
}

/// One `time_step_limit` element: a JSON number, or the transformers
/// `{"__float__": "Infinity" | "-Infinity" | "NaN"}` tag it writes for
/// non-finite floats (ml-explore/mlx-lm#1857). Anything else is an error, so a
/// malformed bound cannot silently become `+inf`.
///
/// The tag's payload is also accepted as a decimal string: the loader's
/// `sanitize_config_json` rewrites every `Infinity` / `NaN` in the raw
/// config text (bare literals and these tag strings alike) to `1e38` / `0.0`
/// before parsing, so a sanitized tag arrives as `{"__float__": "1e38"}`,
/// the same value a bare `Infinity` literal becomes.
///
/// Used by: NemotronH, and Mamba2 / GraniteMoeHybrid through
/// `mamba2::deserialize_time_step_limit`.
pub(super) fn time_step_limit_element(value: &serde_json::Value) -> Result<f32, String> {
    let malformed = || {
        format!(
            "time_step_limit element {value} is not a number or a \
             {{\"__float__\": \"Infinity\" | \"-Infinity\" | \"NaN\"}} tag"
        )
    };
    match value {
        serde_json::Value::Number(n) => n.as_f64().map(|v| v as f32).ok_or_else(malformed),
        serde_json::Value::Object(map) if map.len() == 1 => {
            match map.get("__float__").and_then(serde_json::Value::as_str) {
                Some("Infinity") => Ok(f32::INFINITY),
                Some("-Infinity") => Ok(f32::NEG_INFINITY),
                Some("NaN") => Ok(f32::NAN),
                Some(text)
                    if text
                        .bytes()
                        .all(|b| b.is_ascii_digit() || b"+-.eE".contains(&b)) =>
                {
                    text.parse::<f32>().map_err(|_| malformed())
                }
                _ => Err(malformed()),
            }
        }
        _ => Err(malformed()),
    }
}

/// Block names accepted in `layers_block_type` / `layer_types`, mapped to the
/// single-char `hybrid_override_pattern` codes. Mirrors upstream mlx-lm's
/// `_block_type_to_char` (ml-explore/mlx-lm#1857): the transformers 5.13
/// spellings plus the legacy ones. The KV estimate reads it too
/// (`execution::kv_arch`), so both agree on which layers hold KV.
pub(crate) const NEMOTRON_H_BLOCK_NAMES: &[(&str, &str)] = &[
    ("attention", "*"),
    ("conv", "M"),
    ("full_attention", "*"),
    ("linear_attention", "M"),
    ("mamba", "M"),
    ("mlp", "-"),
    ("moe", "E"),
];

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NemotronHConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    /// Optional: transformers-saved configs omit it, and `post_init` derives
    /// it from the pattern length either way.
    #[serde(default)]
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default)]
    pub attention_bias: bool,

    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,

    #[serde(default)]
    pub mamba_proj_bias: bool,

    pub ssm_state_size: usize,
    pub conv_kernel: usize,
    pub n_groups: usize,

    /// Number of sequence tokens materialized by one SSD recurrence step.
    /// Hugging Face Nemotron-H checkpoints use `chunk_size`; the alias keeps
    /// compatibility with early configs that used the Mamba-specific name.
    #[serde(default = "default_mamba_chunk_size", alias = "mamba_chunk_size")]
    pub chunk_size: usize,

    #[serde(default, deserialize_with = "deserialize_time_step_limit_opt")]
    pub time_step_limit: Option<(f32, f32)>,

    #[serde(default)]
    pub mlp_bias: bool,

    #[serde(default = "default_layer_norm_epsilon")]
    pub layer_norm_epsilon: f32,

    #[serde(default)]
    pub use_bias: bool,

    #[serde(default = "default_true")]
    pub use_conv_bias: bool,

    #[serde(default, deserialize_with = "deserialize_hybrid_pattern")]
    pub hybrid_override_pattern: Option<Vec<String>>,

    /// Alternative to hybrid_override_pattern using word names
    /// (e.g., ["mamba", "attention", "moe", "mlp"]).
    /// Normalized to hybrid_override_pattern in post_init().
    #[serde(default)]
    pub layers_block_type: Option<Vec<String>>,

    /// The transformers spelling of `layers_block_type`, read only when
    /// `layers_block_type` is absent.
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,

    #[serde(default)]
    pub head_dim: Option<usize>,

    // MoE parameters
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,

    #[serde(default)]
    pub moe_shared_expert_intermediate_size: Option<usize>,

    /// Latent size for MoE dimensionality reduction (NemotronSuper).
    /// When set, experts operate on the latent dim instead of hidden_size.
    #[serde(default)]
    pub moe_latent_size: Option<usize>,

    #[serde(default)]
    pub n_group: Option<usize>,

    #[serde(default)]
    pub n_routed_experts: Option<usize>,

    #[serde(default)]
    pub n_shared_experts: Option<usize>,

    #[serde(default)]
    pub topk_group: Option<usize>,

    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,

    #[serde(default)]
    pub norm_topk_prob: Option<bool>,

    #[serde(default)]
    pub routed_scaling_factor: Option<f32>,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// Softplus initialization bounds retained for config-schema parity with
    /// upstream https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/nemotron_h.py. They do NOT participate in the
    /// `time_step_limit` default (which is always `(0.0, +inf)` when absent;
    /// see upstream PR #1026 / commit `6ddfdda`).
    #[serde(default)]
    pub time_step_min: Option<f32>,

    #[serde(default)]
    pub time_step_max: Option<f32>,
}

impl NemotronHConfig {
    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// Post-deserialization normalization (mirrors Python __post_init__).
    /// - Defaults time_step_limit to (0.0, +inf) when absent from the config.
    /// - Normalizes layers_block_type word names to single-char hybrid_override_pattern.
    /// - Sets num_hidden_layers from pattern length.
    pub fn post_init(&mut self) -> Result<(), String> {
        if self.chunk_size == 0 {
            return Err("chunk_size must be greater than zero".to_string());
        }

        // When time_step_limit is absent from the config, default to (0.0, +inf).
        // This matches upstream mlx-lm PR #1026 (commit 6ddfdda):
        //   if time_step_limit is None: time_step_limit = (0.0, float("inf"))
        // time_step_min / time_step_max are softplus initialisation bounds used in
        // the forward path — they are NOT the dt clamp bounds.
        if self.time_step_limit.is_none() {
            self.time_step_limit = Some((0.0, f32::INFINITY));
        }

        // Normalize layers_block_type (or its transformers alias layer_types)
        // word names to single-char codes.
        let block_types = self
            .layers_block_type
            .as_ref()
            .or(self.layer_types.as_ref());
        if self.hybrid_override_pattern.is_none()
            && let Some(block_types) = block_types
        {
            let mut pattern = Vec::with_capacity(block_types.len());
            for t in block_types {
                let Some((_, code)) = NEMOTRON_H_BLOCK_NAMES
                    .iter()
                    .find(|(name, _)| *name == t.as_str())
                else {
                    let accepted: Vec<&str> = NEMOTRON_H_BLOCK_NAMES
                        .iter()
                        .map(|(name, _)| *name)
                        .collect();
                    return Err(format!(
                        "Unknown block type name: {t:?}, expected any of {accepted:?}"
                    ));
                };
                pattern.push((*code).to_string());
            }
            self.hybrid_override_pattern = Some(pattern);
        }

        // Set num_hidden_layers from pattern length
        if let Some(ref pattern) = self.hybrid_override_pattern {
            self.num_hidden_layers = pattern.len();
        } else if self.num_hidden_layers == 0 {
            return Err(
                "the config must have hybrid_override_pattern, layers_block_type \
                 or layer_types to describe the layer stack"
                    .to_string(),
            );
        }

        Ok(())
    }
}

fn default_layer_norm_epsilon() -> f32 {
    1e-5
}

fn default_mamba_chunk_size() -> usize {
    128
}

fn default_true() -> bool {
    true
}

impl NemotronHConfig {
    /// Returns the effective time_step_limit, falling back to (0.0, +inf) if post_init
    /// was not called (should not happen in normal usage).
    pub fn effective_time_step_limit(&self) -> (f32, f32) {
        self.time_step_limit.unwrap_or((0.0, f32::INFINITY))
    }

    pub fn get_mamba_intermediate_size(&self) -> usize {
        self.mamba_num_heads * self.mamba_head_dim
    }

    pub fn get_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn get_conv_dim(&self) -> usize {
        let intermediate_size = self.get_mamba_intermediate_size();
        intermediate_size + 2 * self.n_groups * self.ssm_state_size
    }
}

// Block Types.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BlockType {
    Mamba,     // "M"
    Attention, // "*"
    MLP,       // "-"
    MoE,       // "E"
}

impl BlockType {
    pub fn from_str(s: &str) -> Self {
        match s {
            "M" => BlockType::Mamba,
            "*" => BlockType::Attention,
            "-" => BlockType::MLP,
            "E" => BlockType::MoE,
            _ => panic!("Unknown block type: {}", s),
        }
    }

    pub fn needs_cache(&self) -> bool {
        matches!(self, BlockType::Mamba | BlockType::Attention)
    }
}

// Cache Types.
pub struct NemotronMambaCache {
    pub conv_state: Option<UniquePtr<MlxArray>>,
    pub ssm_state: Option<UniquePtr<MlxArray>>,
}

impl NemotronMambaCache {
    pub fn new() -> Self {
        Self {
            conv_state: None,
            ssm_state: None,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        push_optional(snapshot, format!("{prefix}.conv_state"), &self.conv_state);
        push_optional(snapshot, format!("{prefix}.ssm_state"), &self.ssm_state);
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        self.conv_state = restore_optional(snapshot, format!("{prefix}.conv_state"));
        self.ssm_state = restore_optional(snapshot, format!("{prefix}.ssm_state"));
    }
}

impl Default for NemotronMambaCache {
    fn default() -> Self {
        Self::new()
    }
}

pub enum NemotronLayerCache {
    Attention(KVCache),
    Mamba(NemotronMambaCache),
}

impl NemotronLayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            NemotronLayerCache::Attention(kv) => kv.offset,
            NemotronLayerCache::Mamba(_) => 0,
        }
    }

    pub fn snapshot_into(
        &self,
        snapshot: &mut mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            NemotronLayerCache::Attention(kv) => {
                push_optional(snapshot, format!("{prefix}.attention.keys"), &kv.keys);
                push_optional(snapshot, format!("{prefix}.attention.values"), &kv.values);
            }
            NemotronLayerCache::Mamba(cache) => {
                cache.snapshot_into(snapshot, &format!("{prefix}.mamba"));
            }
        }
    }

    pub fn restore_from(
        &mut self,
        snapshot: &mlxcel_core::generate::ModelStateSnapshot,
        prefix: &str,
    ) {
        match self {
            NemotronLayerCache::Attention(kv) => {
                kv.keys = restore_optional(snapshot, format!("{prefix}.attention.keys"));
                kv.values = restore_optional(snapshot, format!("{prefix}.attention.values"));
                kv.offset = snapshot.token_len() as i32;
            }
            NemotronLayerCache::Mamba(cache) => {
                cache.restore_from(snapshot, &format!("{prefix}.mamba"));
            }
        }
    }
}

// MambaRMSNormGated - RMS norm with gating and group structure.
//
// Promotes the whole computation to float32, the same local defense against the
// M5 Max half-precision `x^2` NaN that `granitemoehybrid.rs` and `falcon_h1.rs`
// carry. Whether it is still needed after #1718 was measured, and the answer
// here is that the promotion stays.
//
// Measured on M1 Ultra with `nvidia-nemotron-3-nano-30b-a3b-4bit`, five runs per
// arm: 96.51 tok/s promoted against 97.31 native, ranges 96.34-96.63 and
// 97.14-97.46, disjoint but 1.008x. Outputs are token-identical between the arms
// once `--show-reasoning` is passed. `granitemoehybrid.rs` gets 1.079x from the
// same removal, which is worth the argument; 0.8% is not worth giving up a NaN
// defense whose coverage after #1718 is not established, because that fix
// changed the bridge's reduction helpers and not MLX's fused `fast_rms_norm`.
// Do not re-run this A/B without a reason the numbers above do not already give.
struct MambaRMSNormGated {
    weight: UniquePtr<MlxArray>,
    eps: f32,
    group_size: usize,
}

impl MambaRMSNormGated {
    fn forward(&self, x: &MlxArray, gate: Option<&MlxArray>) -> UniquePtr<MlxArray> {
        let orig_dtype = mlxcel_core::array_dtype(x);

        // Promote to float32 for the entire gated norm computation to prevent
        // NaN from float16 overflow in RMS norm (x^2 sum) and mixed-dtype
        // multiply on M5 Max (Metal GPU Family 4) NAx kernels.
        let x = mlxcel_core::astype(x, mlxcel_core::dtype::FLOAT32);
        let x = if let Some(g) = gate {
            let g_f32 = mlxcel_core::astype(g, mlxcel_core::dtype::FLOAT32);
            mlxcel_core::multiply(&x, &silu(&g_f32))
        } else {
            x
        };

        // Unflatten last dim into groups
        let shape = mlxcel_core::array_shape(&x);
        let ndim = shape.len();
        let last_dim = shape[ndim - 1] as usize;
        let num_groups = last_dim / self.group_size;

        let mut new_shape: Vec<i32> = shape[..ndim - 1].to_vec();
        new_shape.push(num_groups as i32);
        new_shape.push(self.group_size as i32);
        let x_grouped = mlxcel_core::reshape(&x, &new_shape);

        // Apply RMS norm per group in float32
        let group_weight =
            mlxcel_core::ones(&[self.group_size as i32], mlxcel_core::dtype::FLOAT32);
        let x_normed = mlxcel_core::fast_rms_norm(&x_grouped, &group_weight, self.eps);

        // Flatten back, apply weight, and cast back to original dtype
        let x_flat = mlxcel_core::reshape(&x_normed, &shape);
        let w_f32 = mlxcel_core::astype(&self.weight, mlxcel_core::dtype::FLOAT32);
        let result = mlxcel_core::multiply(&w_f32, &x_flat);
        mlxcel_core::astype(&result, orig_dtype)
    }
}

// Mamba2 Mixer for Nemotron-H.
struct NemotronHMamba2Mixer {
    num_heads: usize,
    #[allow(dead_code)]
    hidden_size: usize,
    ssm_state_size: usize,
    conv_kernel_size: usize,
    intermediate_size: usize,
    n_groups: usize,
    head_dim: usize,
    time_step_limit: (f32, f32),
    chunk_size: usize,
    conv_dim: usize,

    conv_weight: UniquePtr<MlxArray>,
    conv_bias: Option<UniquePtr<MlxArray>>,
    in_proj: UnifiedLinear,
    dt_bias: UniquePtr<MlxArray>,
    a_log: UniquePtr<MlxArray>,
    d_param: UniquePtr<MlxArray>,
    norm: MambaRMSNormGated,
    out_proj: UnifiedLinear,
}

impl NemotronHMamba2Mixer {
    fn forward(
        &self,
        hidden_states: &MlxArray,
        mut cache: Option<&mut NemotronMambaCache>,
    ) -> UniquePtr<MlxArray> {
        // Use fused C++ forward for single-token decode with existing cache
        let shape = mlxcel_core::array_shape(hidden_states);
        let seq_len = shape[1];
        if seq_len > 1 && !SSD_PREFILL_DISPATCH_LOGGED.swap(true, Ordering::Relaxed) {
            let sequence_tokens = seq_len as usize;
            let ssd_chunks = sequence_tokens / self.chunk_size
                + usize::from(!sequence_tokens.is_multiple_of(self.chunk_size));
            tracing::info!(
                sequence_tokens,
                ssm_chunk_size = self.chunk_size,
                ssd_chunks,
                "[NemotronH] chunked SSD prefill forward"
            );
        }
        if seq_len == 1
            && mlxcel_core::ssm_kernel_available()
            && is_affine_quantized(&self.in_proj)
            && is_affine_quantized(&self.out_proj)
            && cache
                .as_ref()
                .is_some_and(|c| c.conv_state.is_some() && c.ssm_state.is_some())
        {
            return self.forward_fused(hidden_states, cache.as_deref_mut().unwrap());
        }

        let projected = self.in_proj.forward(hidden_states);
        let (y, gate) = self.conv_ssm(&projected, cache);
        self.project_out(&y, &gate)
    }

    /// Whether a single-token step on this mixer may take the fused C++
    /// forward ([`Self::forward_fused`]) once its cache holds a state: the
    /// static half of [`Self::forward`]'s dispatch.
    ///
    /// Used by: the batched MTP verify (`nemotron_h_mtp_block_verify`), which
    /// cannot split a fused step into its projections.
    fn decode_step_may_fuse(&self) -> bool {
        mlxcel_core::ssm_kernel_available()
            && is_affine_quantized(&self.in_proj)
            && is_affine_quantized(&self.out_proj)
    }

    /// The stateful middle of the unfused forward: the causal convolution
    /// and the SSM step over `projected` (`in_proj`'s output, `[B, T, P]`),
    /// advancing `cache`. Returns `(y [B, T, intermediate], gate)`.
    ///
    /// Used by: [`Self::forward`], the batched MTP verify.
    fn conv_ssm(
        &self,
        projected: &MlxArray,
        mut cache: Option<&mut NemotronMambaCache>,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Split: gate, conv_input, dt
        let gate = slice_axis(projected, -1, 0, self.intermediate_size as i32);
        let conv_input = slice_axis(
            projected,
            -1,
            self.intermediate_size as i32,
            (self.intermediate_size + self.conv_dim) as i32,
        );
        let dt = slice_axis(
            projected,
            -1,
            (self.intermediate_size + self.conv_dim) as i32,
            -1,
        );

        // Conv with padding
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

        // Update conv cache.
        // The tail is a fresh buffer, scheduled now on a long prefill so the full
        // padded_input is not held until the caches are evaluated.
        if let Some(c) = cache.as_deref_mut() {
            c.conv_state = Some(mlxcel_core::utils::materialized_state_tail(
                &padded_input,
                (k - 1) as i32,
            ));
        }

        // Depthwise conv1d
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

        // Split conv output: hidden_states_ssm, B, C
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

        // SSM computation
        let ssm_state_ref = cache
            .as_ref()
            .and_then(|c| c.ssm_state.as_ref())
            .and_then(|s| s.as_ref());

        // Use fused Metal kernel for single-token decode when state is available
        let (y, new_state) = if seq_len == 1 && mlxcel_core::ssm_kernel_available() {
            if let Some(state) = ssm_state_ref {
                self.ssm_step_kernel(&hidden_ssm, &b, &c, &dt, state)
            } else {
                self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
            }
        } else {
            self.ssm_step(&hidden_ssm, &b, &c, &dt, ssm_state_ref)
        };

        // Update SSM state
        if let Some(c) = cache {
            c.ssm_state = Some(new_state);
        }

        // Reshape y back to [batch, seq, intermediate_size]
        let y = mlxcel_core::reshape(&y, &[batch, seq_len, self.intermediate_size as i32]);
        (y, gate)
    }

    /// The gated norm and the output projection of the unfused forward.
    fn project_out(&self, y: &MlxArray, gate: &MlxArray) -> UniquePtr<MlxArray> {
        let y_normed = self.norm.forward(y, Some(gate));
        let result = self.out_proj.forward(&y_normed);
        self.settle_output(result)
    }

    /// The unfused forward's clean-dtype boundary.
    ///
    /// Used by: [`Self::project_out`], the batched MTP verify.
    fn settle_output(&self, result: UniquePtr<MlxArray>) -> UniquePtr<MlxArray> {
        // Materialize at a clean dtype boundary ONLY where MLX dispatches its
        // NAx GEMM kernels: on M5 Max those kernels can fuse the lazy
        // float32/float16 SSM graph into NaN within one Metal command buffer.
        // The gate is MLX's own NAX flag rather than the sysctl brand string
        // (`is_m5_neural_accelerator`), because the failure belongs to the
        // kernel MLX picks, and the two views disagree on some hosts (#2806,
        // #3123); gating on the brand string left the boundary off on hosts
        // that run NAx. Elsewhere this per-mixer sync is pure decode-throughput
        // loss (it blocks cross-layer pipelining), so skip it. Decode never
        // reaches the prefill chunked-eval path (`needs_chunked_eval` is
        // `seq_len > 1`), so this is the only per-token eval to gate.
        if mlxcel_core::hardware::mlx_nax_available() {
            mlxcel_core::eval(&result);
        }

        result
    }

    /// SSM computation using the same approach as Mamba2's ssm_attn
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

        // Reshape inputs for multi-head processing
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

        nemotron_h_ssm_attn(
            &x,
            &self.a_log,
            &b,
            &c,
            &self.d_param,
            dt,
            &self.dt_bias,
            state,
            self.time_step_limit,
            self.chunk_size,
        )
    }

    /// Fused SSM step using Metal kernel (single-token decode only)
    /// Replaces ~55 individual FFI calls with a single Metal kernel invocation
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

        // Reshape inputs for multi-head processing (matching Python's shapes)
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

    /// Fully fused Mamba2 forward for single-token decode.
    /// Combines in_proj + conv + SSM kernel + gated norm + out_proj into one C++ call.
    fn forward_fused(
        &self,
        hidden_states: &MlxArray,
        cache: &mut NemotronMambaCache,
    ) -> UniquePtr<MlxArray> {
        let conv_state = cache.conv_state.as_ref().unwrap();
        let ssm_state = cache.ssm_state.as_ref().unwrap();

        let conv_bias_ptr = self
            .conv_bias
            .as_ref()
            .map(|b| b.as_ref().unwrap() as *const MlxArray)
            .unwrap_or(std::ptr::null());

        let mut output = mlxcel_core::UniquePtr::null();
        let mut new_conv_state = mlxcel_core::UniquePtr::null();
        let mut new_ssm_state = mlxcel_core::UniquePtr::null();

        // Extract weight references from UnifiedLinear quantized variants
        let (ip_w, ip_s, ip_b) = match &self.in_proj {
            UnifiedLinear::Quantized { weight, .. } => {
                (&weight.weight, &weight.scales, weight.biases_ptr())
            }
            _ => panic!("fused_mamba2_forward requires quantized in_proj"),
        };
        let (op_w, op_s, op_b) = match &self.out_proj {
            UnifiedLinear::Quantized { weight, .. } => {
                (&weight.weight, &weight.scales, weight.biases_ptr())
            }
            _ => panic!("fused_mamba2_forward requires quantized out_proj"),
        };

        unsafe {
            mlxcel_core::fused_mamba2_forward(
                hidden_states,
                // in_proj
                ip_w,
                ip_s,
                ip_b,
                // conv
                &self.conv_weight,
                conv_bias_ptr,
                // SSM params
                &self.a_log,
                &self.d_param,
                &self.dt_bias,
                // norm
                &self.norm.weight,
                // out_proj
                op_w,
                op_s,
                op_b,
                // cache
                conv_state.as_ref().unwrap(),
                ssm_state.as_ref().unwrap(),
                // config
                self.intermediate_size as i32,
                self.conv_dim as i32,
                self.conv_kernel_size as i32,
                self.num_heads as i32,
                self.head_dim as i32,
                self.n_groups as i32,
                self.ssm_state_size as i32,
                self.time_step_limit.0,
                self.time_step_limit.1,
                self.norm.eps,
                self.in_proj.group_size(),
                self.in_proj.bits(),
                // outputs
                &mut output,
                &mut new_conv_state,
                &mut new_ssm_state,
            );
        }

        // The C++ fused kernel builds new_conv_state via slice(padded_input, ...)
        // which is a lazy alias. Wrap with contiguous() to materialize a compact
        // buffer and drop the upstream padded_input graph reference.
        cache.conv_state = Some(mlxcel_core::contiguous(&new_conv_state, false));
        cache.ssm_state = Some(new_ssm_state);

        output
    }
}

/// Chunked SSD recurrence for Nemotron-H Mamba blocks.
///
/// The surrogate attention matrices are quadratic in their sequence dimension.
/// Processing and evaluating one configured chunk at a time bounds that transient
/// to `[batch, heads, chunk_size, chunk_size]` instead of the complete prompt.
#[allow(clippy::too_many_arguments)]
fn nemotron_h_ssm_attn(
    x: &MlxArray,
    a_log: &MlxArray,
    b: &MlxArray,
    c: &MlxArray,
    d: &MlxArray,
    dt: &MlxArray,
    dt_bias: &MlxArray,
    state: Option<&MlxArray>,
    time_step_limit: (f32, f32),
    chunk_size: usize,
) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
    // Each chunk is evaluated synchronously, which releases its quadratic
    // graph before the next one is built.
    chunked_ssd_scan(
        x,
        a_log,
        b,
        c,
        d,
        dt,
        dt_bias,
        state,
        time_step_limit,
        chunk_size,
        SsdEval::EveryChunk,
    )
}

// Attention.
struct NemotronHAttention {
    q_proj: UnifiedLinear,
    k_proj: UnifiedLinear,
    v_proj: UnifiedLinear,
    o_proj: UnifiedLinear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl SplitAttention for NemotronHAttention {
    fn split_shape(&self) -> SplitAttentionShape {
        SplitAttentionShape {
            num_heads: self.n_heads as i32,
            num_kv_heads: self.n_kv_heads as i32,
            head_dim: self.head_dim as i32,
            scale: self.scale,
        }
    }
    fn rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        _offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        (mlxcel_core::copy(q), mlxcel_core::copy(k))
    }
}
impl NemotronHAttention {
    fn forward_batched_decode(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
    ) -> UniquePtr<MlxArray> {
        let metadata = BatchedAttentionMetadata::from_kv_caches(
            caches,
            &vec![1; caches.len()],
            &vec![0; caches.len()],
        )
        .expect("valid hybrid attention metadata");
        let q = self.q_proj.forward(x);
        let k = self.k_proj.forward(x);
        let v = self.v_proj.forward(x);
        self.o_proj.forward(&forward_split_attention(
            self, &q, &k, &v, caches, &metadata, None,
        ))
    }

    fn forward(
        &self,
        x: &MlxArray,
        mask: Option<&MlxArray>,
        cache: Option<&mut KVCache>,
    ) -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(x);
        let batch = shape[0];
        let seq_len = shape[1];

        let queries = self.q_proj.forward(x);
        let keys = self.k_proj.forward(x);
        let values = self.v_proj.forward(x);

        let queries = mlxcel_core::reshape(
            &queries,
            &[batch, seq_len, self.n_heads as i32, self.head_dim as i32],
        );
        let keys = mlxcel_core::reshape(
            &keys,
            &[batch, seq_len, self.n_kv_heads as i32, self.head_dim as i32],
        );
        let values = mlxcel_core::reshape(
            &values,
            &[batch, seq_len, self.n_kv_heads as i32, self.head_dim as i32],
        );

        let queries = mlxcel_core::transpose_axes(&queries, &[0, 2, 1, 3]);
        let keys = mlxcel_core::transpose_axes(&keys, &[0, 2, 1, 3]);
        let values = mlxcel_core::transpose_axes(&values, &[0, 2, 1, 3]);

        let (keys, values) = if let Some(c) = cache {
            c.update_and_fetch(keys, values)
        } else {
            (keys, values)
        };

        // Scaled dot-product attention (MLX fast kernel, handles GQA internally)
        // A multi-token forward with no mask is a causal prefill; the
        // unmasked `attention_from_ptr` path is not causal, so take MLX's
        // maskless causal SDPA mode explicitly.
        let output = if mask.is_none() && seq_len > 1 {
            mlxcel_core::causal_attention(&queries, &keys, &values, self.scale, 0.0, 0)
        } else {
            let mask_ptr = mask
                .map(|m| m as *const MlxArray)
                .unwrap_or(std::ptr::null());
            unsafe {
                mlxcel_core::layers::attention_from_ptr(
                    &queries, &keys, &values, self.scale, mask_ptr, 0.0, 0,
                )
            }
        };

        let output = mlxcel_core::transpose_axes(&output, &[0, 2, 1, 3]);
        let output = mlxcel_core::reshape(&output, &[batch, seq_len, -1]);

        self.o_proj.forward(&output)
    }
}

// MLP with relu^2 activation.
struct NemotronHMLP {
    up_proj: UnifiedLinear,
    down_proj: UnifiedLinear,
}

impl NemotronHMLP {
    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let up = self.up_proj.forward(x);
        let relu_sq = relu_squared(&up);
        self.down_proj.forward(&relu_sq)
    }
}

/// Whether `l` is an affine-quantized linear, the only kind the fused Mamba2
/// decode kernel (`fused_mamba2_forward`) multiplies: it calls
/// `quantized_matmul` in affine mode. An nvfp4 export (issue #2665) has no
/// biases and takes the unfused path, whose `UnifiedLinear::forward` passes
/// the layer's own mode. Issue #2698 built NVFP4 support into this call and
/// into `fused_moe_forward` and measured it on gfx1151 with
/// `Nemotron-Cascade-2-30B-A3B-nvfp4`: decode 61.0 against 61.9 tok/s after
/// a 512-token prompt and 59.8 against 60.3 after 2048 (medians of three,
/// fused against unfused), so it was not kept. The fused calls halve the
/// per-step graph build (about 0.5 against 1.0 to 1.3 ms), but the engine's
/// decode loop already overlaps the build with the previous step's GPU work.
fn is_affine_quantized(l: &UnifiedLinear) -> bool {
    matches!(l, UnifiedLinear::Quantized { weight, .. } if weight.mode == "affine" && weight.biases.is_some())
}

/// Helper to extract raw weight/scales/biases pointers from UnifiedLinear
/// Returns null pointers for non-quantized linear layers
trait QuantizedWeightPtrs {
    fn weight_ptr(&self) -> *const MlxArray;
    fn scales_ptr(&self) -> *const MlxArray;
    fn biases_ptr(&self) -> *const MlxArray;
}

impl QuantizedWeightPtrs for UnifiedLinear {
    fn weight_ptr(&self) -> *const MlxArray {
        match self {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => {
                weight.weight.as_ref().unwrap() as *const MlxArray
            }
            UnifiedLinear::Regular(l) => l.weight.as_ref().unwrap() as *const MlxArray,
        }
    }
    fn scales_ptr(&self) -> *const MlxArray {
        match self {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => {
                weight.scales.as_ref().unwrap() as *const MlxArray
            }
            _ => std::ptr::null(),
        }
    }
    fn biases_ptr(&self) -> *const MlxArray {
        match self {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => weight.biases_ptr(),
            _ => std::ptr::null(),
        }
    }
}

trait QuantConfigAccessors {
    fn group_size(&self) -> i32;
    fn bits(&self) -> i32;
}

impl QuantConfigAccessors for UnifiedLinear {
    fn group_size(&self) -> i32 {
        match self {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => weight.group_size,
            _ => 64,
        }
    }
    fn bits(&self) -> i32 {
        match self {
            UnifiedLinear::Quantized { weight, .. }
            | UnifiedLinear::HadamardQuantized { weight, .. } => weight.bits,
            _ => 4,
        }
    }
}

/// Extract (weight, scales, biases) raw pointers from an expert plane.
/// Returns null pointers for the fields a plane does not carry: scales and
/// biases of a non-quantized plane, biases of a block-float (nvfp4, mxfp4)
/// one.
fn switch_linear_ptrs(sl: &SwitchLinear) -> (*const MlxArray, *const MlxArray, *const MlxArray) {
    match sl {
        SwitchLinear::Quantized {
            weight,
            scales,
            biases,
            ..
        } => (
            weight.as_ref().unwrap() as *const MlxArray,
            scales.as_ref().unwrap() as *const MlxArray,
            biases
                .as_ref()
                .map_or(std::ptr::null(), |b| b.as_ref().unwrap() as *const MlxArray),
        ),
        SwitchLinear::Regular { weight } => (
            weight.as_ref().unwrap() as *const MlxArray,
            std::ptr::null(),
            std::ptr::null(),
        ),
    }
}

/// The routed experts: `fc2(relu2(fc1(x)))` through `gather_qmm` (quantized
/// planes in any mode `SwitchLinear` loads: affine, nvfp4, mxfp4, mxfp8) or
/// `gather_mm` (bf16 planes).
struct SwitchMLP {
    fc1: SwitchLinear,
    fc2: SwitchLinear,
}

impl SwitchMLP {
    fn forward(&self, x: &MlxArray, indices: &MlxArray) -> UniquePtr<MlxArray> {
        // x: [tokens, hidden], indices: [tokens, top_k]
        let indices_shape = mlxcel_core::array_shape(indices);
        let x_shape = mlxcel_core::array_shape(x);
        // [tokens, 1, 1, hidden], the gather layout.
        let x_exp = mlxcel_core::reshape(x, &[x_shape[0], 1, 1, x_shape[1]]);

        // A prefill sorts its (token, expert) pairs by expert, as mlx-lm's
        // SwitchMLP does at 64 pairs and up, so each expert's rows are
        // contiguous and the backends take their sorted gather kernels (on
        // ROCm the expert-batched ones, issue #2665). Decode keeps the
        // unsorted layout.
        let _rows = mlxcel_core::fp4_runtime::routed_rows(indices_shape[0]);
        if indices_shape[0] * indices_shape[1] >= 64
            || self.fc1.uses_grouped_mxfp4_w4a4()
            || self.fc2.uses_grouped_mxfp4_w4a4()
        {
            let (sorted_x, sorted_idx, inv_order) = gather_sort(&x_exp, indices);
            let rhs = mlxcel_core::astype(&sorted_idx, mlxcel_core::dtype::UINT32);
            let h = self.fc1.forward(&sorted_x, &rhs, true);
            let h = relu_squared(&h);
            let out = self.fc2.forward(&h, &rhs, true);
            return scatter_unsort(&out, &inv_order, &indices_shape);
        }

        let h = self.fc1.forward(&x_exp, indices, false);
        let h = relu_squared(&h);
        let out = self.fc2.forward(&h, indices, false);

        // Squeeze middle dimension: [tokens, top_k, 1, hidden] -> [tokens, top_k, hidden]
        mlxcel_core::squeeze_axis(&out, -2)
    }
}

// MoE Gate and Block.
struct NemotronHMoEGate {
    weight: UniquePtr<MlxArray>,
    e_score_correction_bias: UniquePtr<MlxArray>,
    top_k: usize,
    routed_scaling_factor: f32,
    norm_topk_prob: bool,
}

impl NemotronHMoEGate {
    fn forward(&self, x: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Gate projection: x @ W^T
        let w_t = mlxcel_core::transpose(&self.weight);
        self.select(&mlxcel_core::matmul(x, &w_t))
    }

    /// The routing of gate logits `gates` (`[rows, experts]`): `(indices,
    /// scores)`.
    ///
    /// Used by: [`Self::forward`] and the MTP verify block, which forms the
    /// gate product itself (`nemotron_h_mtp_block_verify`).
    fn select(&self, gates: &MlxArray) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        // Use fused C++ gate function (matches Python @mx.compile group_expert_select)
        let mut indices = mlxcel_core::UniquePtr::null();
        let mut scores = mlxcel_core::UniquePtr::null();
        mlxcel_core::compiled_moe_gate(
            gates,
            &self.e_score_correction_bias,
            self.top_k as i32,
            self.routed_scaling_factor,
            self.norm_topk_prob,
            &mut indices,
            &mut scores,
        );

        (indices, scores)
    }
}

struct NemotronHMoE {
    gate: NemotronHMoEGate,
    switch_mlp: SwitchMLP,
    shared_experts: Option<NemotronHMLP>,
    /// Latent projection: hidden_size -> moe_latent_size (NemotronSuper)
    fc1_latent_proj: Option<UnifiedLinear>,
    /// Latent projection: moe_latent_size -> hidden_size (NemotronSuper)
    fc2_latent_proj: Option<UnifiedLinear>,
}

impl NemotronHMoE {
    /// Returns true when latent projection is active (NemotronSuper MoE).
    fn has_latent_proj(&self) -> bool {
        self.fc1_latent_proj.is_some()
    }

    fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        let orig_shape = mlxcel_core::array_shape(x);

        // Flatten to [n_tokens, hidden]
        let x_flat = if orig_shape.len() > 2 {
            let n: i32 = orig_shape[..orig_shape.len() - 1].iter().product();
            mlxcel_core::reshape(x, &[n, orig_shape[orig_shape.len() - 1]])
        } else {
            mlxcel_core::copy(x)
        };

        // `moe_down_kernel_available()` reads the down kernel's own port table,
        // the one fused MoE kernel `fused_moe_forward` can reach (its opt-in
        // `MLXCEL_FUSED_MOE_RELU2` branch reuses it for fc2). Metal, CUDA and,
        // since issue #2065, ROCm. The opt-in branch also needs the fc1
        // squared-ReLU port (Metal, and ROCm since #2069) and checks for both
        // itself through `fused_moe_relu2_kernels_available()`, declining to
        // its `gather_qmm` branch without them; the default branch launches no
        // custom kernel today. The term stays rather than being dropped for
        // that reason, so that a kernel added to the default branch later
        // cannot silently widen this gate to a backend without its port; on
        // such a backend this selects `forward_nonfused`, as the non-quantized
        // arm below already does (#1801).
        let use_fused = !self.has_latent_proj() && mlxcel_core::moe_down_kernel_available();

        // Try fused MoE forward (quantized path only, no latent projection)
        let result = if use_fused {
            // The fused kernels decode affine planes only, both with fc1's
            // packing; an nvfp4 (or other block-float) plane, which has no
            // biases, or an fc2 packed differently from fc1 takes the
            // gather_qmm path in `forward_nonfused`.
            if let (Some(fc1), Some(fc2)) = (
                self.switch_mlp
                    .fc1
                    .quantized_parts()
                    .filter(|p| p.mode == "affine"),
                self.switch_mlp
                    .fc2
                    .quantized_parts()
                    .filter(|p| p.mode == "affine"),
            ) && fc1.bits == fc2.bits
                && fc1.group_size == fc2.group_size
            {
                let (fc1_w, fc1_s, fc1_b) = (fc1.weight, fc1.scales, fc1.biases);
                let (fc2_w, fc2_s, fc2_b) = (fc2.weight, fc2.scales, fc2.biases);
                let (group_size, bits) = (&fc1.group_size, &fc1.bits);
                // Get shared expert weight pointers (nullable)
                let (sup_w, sup_s, sup_b, sdn_w, sdn_s, sdn_b) =
                    if let Some(ref shared) = self.shared_experts {
                        (
                            shared.up_proj.weight_ptr(),
                            shared.up_proj.scales_ptr(),
                            shared.up_proj.biases_ptr(),
                            shared.down_proj.weight_ptr(),
                            shared.down_proj.scales_ptr(),
                            shared.down_proj.biases_ptr(),
                        )
                    } else {
                        (
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                        )
                    };

                unsafe {
                    mlxcel_core::fused_moe_forward(
                        &x_flat,
                        &self.gate.weight,
                        &self.gate.e_score_correction_bias,
                        fc1_w,
                        fc1_s,
                        fc1_b,
                        fc2_w,
                        fc2_s,
                        fc2_b,
                        sup_w,
                        sup_s,
                        sup_b,
                        sdn_w,
                        sdn_s,
                        sdn_b,
                        self.gate.top_k as i32,
                        self.gate.routed_scaling_factor,
                        self.gate.norm_topk_prob,
                        *group_size,
                        *bits,
                    )
                    .expect("use_fused checked the port, so the launcher must not refuse")
                }
            } else {
                // Non-quantized without latent projection
                self.forward_nonfused(&x_flat)
            }
        } else {
            // Latent projection path (always non-fused)
            self.forward_nonfused(&x_flat)
        };

        // Reshape back
        if orig_shape.len() > 2 {
            mlxcel_core::reshape(&result, &orig_shape)
        } else {
            result
        }
    }

    /// Whether [`Self::forward`] takes the fused MoE kernel
    /// (`fused_moe_forward`) on this layer: the condition its dispatch
    /// checks, for a caller that has to know without running it.
    ///
    /// Used by: the batched MTP verify (`nemotron_h_mtp_block_verify`), which
    /// can split only the unfused forward into its sub-operations.
    fn takes_fused_kernel(&self) -> bool {
        let fc1 = self.switch_mlp.fc1.quantized_parts();
        let fc2 = self.switch_mlp.fc2.quantized_parts();
        !self.has_latent_proj()
            && mlxcel_core::moe_down_kernel_available()
            && matches!(
                (fc1, fc2),
                (Some(fc1), Some(fc2))
                    if fc1.mode == "affine"
                        && fc2.mode == "affine"
                        && fc1.bits == fc2.bits
                        && fc1.group_size == fc2.group_size
            )
    }

    /// The routed experts' outputs `y` (`[tokens, top_k, d]`) weighted by
    /// their routing `scores` and summed, in `out_dtype`.
    ///
    /// Used by: [`Self::forward_nonfused`], the batched MTP verify.
    fn combine_experts(
        &self,
        y: &MlxArray,
        scores: &MlxArray,
        out_dtype: i32,
    ) -> UniquePtr<MlxArray> {
        let mut scores_shape = mlxcel_core::array_shape(scores);
        scores_shape.push(1);
        let scores_exp = mlxcel_core::reshape(scores, &scores_shape);
        // Cast scores to y's dtype to avoid mixed float32×float16 multiply
        // which produces NaN on M5 Max (Metal GPU Family 4) NAx kernel.
        let scores_cast = mlxcel_core::astype(&scores_exp, mlxcel_core::array_dtype(y));
        let weighted = mlxcel_core::multiply(y, &scores_cast);
        let summed = mlxcel_core::sum_axis(&weighted, -2, false);

        // Cast back to input dtype (matching Python: .astype(y.dtype))
        mlxcel_core::astype(&summed, out_dtype)
    }

    /// Non-fused MoE forward with latent projection support.
    /// CRITICAL: shared expert uses original residuals (not latent-projected input).
    fn forward_nonfused(&self, x_flat: &MlxArray) -> UniquePtr<MlxArray> {
        // Gate always operates on the original hidden dim
        let (indices, scores) = self.gate.forward(x_flat);

        // Apply latent projection before routing to experts (skip copy when
        // no projection -- switch_mlp.forward takes &MlxArray)
        let projected;
        let expert_input: &MlxArray = if let Some(ref fc1) = self.fc1_latent_proj {
            projected = fc1.forward(x_flat);
            &projected
        } else {
            x_flat
        };

        let y = self.switch_mlp.forward(expert_input, &indices);
        let mut result = self.combine_experts(&y, &scores, mlxcel_core::array_dtype(x_flat));

        // Project back from latent to hidden dim
        if let Some(ref fc2) = self.fc2_latent_proj {
            result = fc2.forward(&result);
        }

        // Shared expert uses original residuals (not latent-projected input)
        if let Some(ref shared) = self.shared_experts {
            let shared_out = shared.forward(x_flat);
            result = mlxcel_core::add(&result, &shared_out);
        }

        result
    }
}

// Hybrid Block.
enum NemotronHMixer {
    Mamba(NemotronHMamba2Mixer),
    Attention(NemotronHAttention),
    MLP(NemotronHMLP),
    MoE(NemotronHMoE),
}

pub(crate) struct NemotronHBlock {
    norm: RMSNorm,
    block_type: BlockType,
    mixer: NemotronHMixer,
}

impl NemotronHBlock {
    /// Used by: the `nemotron_h_mtp` drafter, to hand its KV cache to the
    /// attention blocks only.
    pub(crate) fn block_type(&self) -> BlockType {
        self.block_type
    }

    /// Used by: the model's layer stack, and the `nemotron_h_mtp` drafter.
    pub(crate) fn forward(
        &self,
        x: &MlxArray,
        attn_mask: Option<&MlxArray>,
        mamba_cache: Option<&mut NemotronMambaCache>,
        kv_cache: Option<&mut KVCache>,
    ) -> UniquePtr<MlxArray> {
        let h = self.norm.forward(x);

        let out = match &self.mixer {
            NemotronHMixer::Mamba(m) => m.forward(&h, mamba_cache),
            NemotronHMixer::Attention(a) => a.forward(&h, attn_mask, kv_cache),
            NemotronHMixer::MLP(m) => m.forward(&h),
            NemotronHMixer::MoE(m) => m.forward(&h),
        };

        mlxcel_core::add(x, &out)
    }
}

impl NemotronHBlock {
    /// Build the block stored under `prefix` (`{prefix}.norm.weight` and
    /// `{prefix}.mixer.*`), draining the tensors it owns out of `weights`.
    /// `i` only names the layer in error messages.
    ///
    /// Used by: `NemotronHModel::from_weights`, and the `nemotron_h_mtp`
    /// drafter, whose attention and LatentMoE blocks are these blocks
    /// (issue #3260).
    pub(crate) fn from_weights(
        config: &NemotronHConfig,
        weights: &mut WeightMap,
        prefix: &str,
        i: usize,
        block_type: BlockType,
        group_size: i32,
        bits: i32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Norm
        let norm_weight = weights
            .remove(&format!("{}.norm.weight", prefix))
            .ok_or(format!("Missing norm weight for layer {}", i))?;
        let norm = RMSNorm::new(norm_weight, config.layer_norm_epsilon);

        // Mixer based on block type
        let mixer = match block_type {
            BlockType::Mamba => {
                let mixer_prefix = format!("{}.mixer", prefix);
                let intermediate_size = config.get_mamba_intermediate_size();
                let conv_dim = config.get_conv_dim();
                let mamba_group_size = intermediate_size / config.n_groups;

                let conv_weight = weights
                    .remove(&format!("{}.conv1d.weight", mixer_prefix))
                    .ok_or(format!("Missing conv1d weight for layer {}", i))?;
                let conv_bias = weights.remove(&format!("{}.conv1d.bias", mixer_prefix));

                let in_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.in_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;
                let out_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.out_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;

                let dt_bias = weights
                    .remove(&format!("{}.dt_bias", mixer_prefix))
                    .ok_or(format!("Missing dt_bias for layer {}", i))?;
                let a_log = weights
                    .remove(&format!("{}.A_log", mixer_prefix))
                    .ok_or(format!("Missing A_log for layer {}", i))?;
                let d_param = weights
                    .remove(&format!("{}.D", mixer_prefix))
                    .ok_or(format!("Missing D for layer {}", i))?;

                let norm_weight = weights
                    .remove(&format!("{}.norm.weight", mixer_prefix))
                    .ok_or(format!("Missing mixer norm weight for layer {}", i))?;

                NemotronHMixer::Mamba(NemotronHMamba2Mixer {
                    num_heads: config.mamba_num_heads,
                    hidden_size: config.hidden_size,
                    ssm_state_size: config.ssm_state_size,
                    conv_kernel_size: config.conv_kernel,
                    intermediate_size,
                    n_groups: config.n_groups,
                    head_dim: config.mamba_head_dim,
                    time_step_limit: config.effective_time_step_limit(),
                    chunk_size: config.chunk_size,
                    conv_dim,
                    conv_weight,
                    conv_bias,
                    in_proj,
                    dt_bias,
                    a_log,
                    d_param,
                    norm: MambaRMSNormGated {
                        weight: norm_weight,
                        eps: config.layer_norm_epsilon,
                        group_size: mamba_group_size,
                    },
                    out_proj,
                })
            }
            BlockType::Attention => {
                let mixer_prefix = format!("{}.mixer", prefix);
                let head_dim = config.get_head_dim();

                let q_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.q_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;
                let k_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.k_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;
                let v_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.v_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;
                let o_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.o_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;

                NemotronHMixer::Attention(NemotronHAttention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    n_heads: config.num_attention_heads,
                    n_kv_heads: config.num_key_value_heads,
                    head_dim,
                    scale: (head_dim as f32).powf(-0.5),
                })
            }
            BlockType::MLP => {
                let mixer_prefix = format!("{}.mixer", prefix);
                let up_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.up_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;
                let down_proj = UnifiedLinear::from_weights(
                    weights,
                    &format!("{}.down_proj", mixer_prefix),
                    group_size,
                    bits,
                )?;

                NemotronHMixer::MLP(NemotronHMLP { up_proj, down_proj })
            }
            BlockType::MoE => {
                let mixer_prefix = format!("{}.mixer", prefix);
                let n_routed = config.n_routed_experts.unwrap_or(1);
                let _moe_hidden = config
                    .moe_intermediate_size
                    .unwrap_or(config.intermediate_size);
                let top_k = config.num_experts_per_tok.unwrap_or(1);

                // Gate
                let gate_weight = weights
                    .remove(&format!("{}.gate.weight", mixer_prefix))
                    .ok_or(format!("Missing gate weight for layer {}", i))?;
                let e_score_bias = weights
                    .remove(&format!("{}.gate.e_score_correction_bias", mixer_prefix))
                    .unwrap_or_else(|| {
                        mlxcel_core::zeros(&[n_routed as i32], mlxcel_core::dtype::FLOAT32)
                    });

                // Switch MLP (quantized in any mode, or regular). The mode
                // follows from the planes as for the dense layers: affine
                // carries `.biases`, nvfp4 / mxfp4 / mxfp8 carry uint8
                // scales and none (issue #2665). The declared pair is
                // bounded first, as before (issue #958); a bf16 expert
                // plane carries no packing and stays loadable at any pair.
                let switch_linear = |fc: &str| -> Result<SwitchLinear, String> {
                    let fc_prefix = format!("{mixer_prefix}.switch_mlp.{fc}");
                    if !weights.contains_key(&format!("{fc_prefix}.weight")) {
                        return Err(format!("Missing switch_mlp.{fc}.weight for layer {i}"));
                    }
                    if weights.contains_key(&format!("{fc_prefix}.scales")) {
                        validate_expert_quantization_params(&fc_prefix, group_size, bits)?;
                        if !weights.contains_key(&format!("{fc_prefix}.biases"))
                            && !weights
                                .get(&format!("{fc_prefix}.scales"))
                                .is_some_and(|s| {
                                    mlxcel_core::array_dtype(s) == mlxcel_core::dtype::UINT8
                                })
                        {
                            return Err(format!("Missing switch_mlp.{fc}.biases for layer {i}"));
                        }
                    }
                    SwitchLinear::from_weights(weights, &fc_prefix, group_size, bits)
                };
                let fc1 = switch_linear("fc1")?;
                let fc2 = switch_linear("fc2")?;
                for fc in ["fc1", "fc2"] {
                    for leaf in ["weight", "scales", "biases", INV_GLOBAL_SCALE_LEAF] {
                        weights.remove(&format!("{mixer_prefix}.switch_mlp.{fc}.{leaf}"));
                    }
                }

                // Shared experts (optional, quantized)
                // An optional projection is absent only when its weight is.
                // A constructor error on a present weight (a runtime LoRA
                // term of the wrong width, a bad quantization layout) is the
                // load's error, not a missing layer (#2445).
                let optional_linear = |prefix: String| -> Result<Option<UnifiedLinear>, String> {
                    if !weights.contains_key(&format!("{prefix}.weight")) {
                        return Ok(None);
                    }
                    UnifiedLinear::from_weights(weights, &prefix, group_size, bits).map(Some)
                };
                let shared_experts = if config.n_shared_experts.is_some() {
                    let up_proj =
                        optional_linear(format!("{}.shared_experts.up_proj", mixer_prefix))?;
                    let down_proj =
                        optional_linear(format!("{}.shared_experts.down_proj", mixer_prefix))?;

                    if let (Some(up), Some(down)) = (up_proj, down_proj) {
                        Some(NemotronHMLP {
                            up_proj: up,
                            down_proj: down,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                // Latent projection layers (NemotronSuper)
                let (fc1_latent_proj, fc2_latent_proj) = if config.moe_latent_size.is_some() {
                    let fc1_lp = optional_linear(format!("{}.fc1_latent_proj", mixer_prefix))?;
                    let fc2_lp = optional_linear(format!("{}.fc2_latent_proj", mixer_prefix))?;
                    (fc1_lp, fc2_lp)
                } else {
                    (None, None)
                };

                NemotronHMixer::MoE(NemotronHMoE {
                    gate: NemotronHMoEGate {
                        weight: gate_weight,
                        e_score_correction_bias: e_score_bias,
                        top_k,
                        routed_scaling_factor: config.routed_scaling_factor.unwrap_or(1.0),
                        norm_topk_prob: config.norm_topk_prob.unwrap_or(false),
                    },
                    switch_mlp: SwitchMLP { fc1, fc2 },
                    shared_experts,
                    fc1_latent_proj,
                    fc2_latent_proj,
                })
            }
        };

        Ok(NemotronHBlock {
            norm,
            block_type,
            mixer,
        })
    }
}

const NEMOTRON_MAMBA_SLOTS: [&str; 2] = ["conv_state", "ssm_state"];

pub(crate) const NEMOTRON_H_LAYER_STATE_SNAPSHOT: LayerStateSnapshotSpec = LayerStateSnapshotSpec {
    family: "nemotron_h",
    label: "Nemotron-H",
    encoding: LayerStateEncoding::RecurrentHybrid {
        attention: Some("attention"),
        attention_modes: false,
        rotating: None,
        recurrent: Some("mamba"),
        skip_empty_index: true,
    },
};

/// Borrows the non-empty (`Attention` and `Mamba`) entries of a Nemotron-H
/// sequence's `[LayerState]` slice as a dense `Vec<NemotronLayerCache>` (skipping
/// `Empty` MLP/MoE blocks), returning every cache to its original layer slot on
/// drop.
struct LentNemotronCaches<'a> {
    state: &'a mut [LayerState],
    block_types: &'a [BlockType],
    caches: Vec<NemotronLayerCache>,
}

impl<'a> LentNemotronCaches<'a> {
    fn take(state: &'a mut [LayerState], block_types: &'a [BlockType]) -> Result<Self, String> {
        if state.len() != block_types.len() {
            return Err(format!(
                "Nemotron-H forward: {} layers of state, expected {}",
                state.len(),
                block_types.len()
            ));
        }
        for (layer_idx, (layer, bt)) in state.iter().zip(block_types).enumerate() {
            let ok = matches!(
                (bt, layer),
                (BlockType::Attention, LayerState::Kv(_))
                    | (BlockType::Mamba, LayerState::Recurrent(_))
                    | (BlockType::MLP | BlockType::MoE, LayerState::Empty)
            );
            if !ok {
                return Err(format!(
                    "Nemotron-H forward over a {} layer {layer_idx} for block {bt:?}",
                    layer.storage_name()
                ));
            }
        }
        let mut caches = Vec::new();
        for (layer, bt) in state.iter_mut().zip(block_types) {
            match bt {
                BlockType::Attention => match std::mem::replace(layer, LayerState::Empty) {
                    LayerState::Kv(kv) => caches.push(NemotronLayerCache::Attention(kv)),
                    _ => unreachable!("checked above"),
                },
                BlockType::Mamba => match layer {
                    LayerState::Recurrent(rec) => {
                        caches.push(NemotronLayerCache::Mamba(NemotronMambaCache {
                            conv_state: rec.take(NEMOTRON_MAMBA_SLOTS[0]),
                            ssm_state: rec.take(NEMOTRON_MAMBA_SLOTS[1]),
                        }))
                    }
                    _ => unreachable!("checked above"),
                },
                BlockType::MLP | BlockType::MoE => {}
            }
        }
        Ok(Self {
            state,
            block_types,
            caches,
        })
    }

    fn take_vec(&mut self) -> Vec<NemotronLayerCache> {
        std::mem::take(&mut self.caches)
    }

    fn replace(&mut self, caches: Vec<NemotronLayerCache>) {
        self.caches = caches;
    }
}

impl Deref for LentNemotronCaches<'_> {
    type Target = [NemotronLayerCache];

    fn deref(&self) -> &[NemotronLayerCache] {
        &self.caches
    }
}

impl DerefMut for LentNemotronCaches<'_> {
    fn deref_mut(&mut self) -> &mut [NemotronLayerCache] {
        &mut self.caches
    }
}

impl Drop for LentNemotronCaches<'_> {
    fn drop(&mut self) {
        let mut iter = self.caches.drain(..);
        for (layer, bt) in self.state.iter_mut().zip(self.block_types) {
            match bt {
                BlockType::Attention => {
                    if let Some(NemotronLayerCache::Attention(kv)) = iter.next() {
                        *layer = LayerState::Kv(kv);
                    }
                }
                BlockType::Mamba => {
                    if let Some(NemotronLayerCache::Mamba(mc)) = iter.next() {
                        match layer {
                            LayerState::Recurrent(rec) => {
                                rec.put(NEMOTRON_MAMBA_SLOTS[0], mc.conv_state);
                                rec.put(NEMOTRON_MAMBA_SLOTS[1], mc.ssm_state);
                            }
                            other => {
                                let mut rec = RecurrentState::with_slots(&NEMOTRON_MAMBA_SLOTS);
                                rec.put(NEMOTRON_MAMBA_SLOTS[0], mc.conv_state);
                                rec.put(NEMOTRON_MAMBA_SLOTS[1], mc.ssm_state);
                                *other = LayerState::Recurrent(rec);
                            }
                        }
                    }
                }
                BlockType::MLP | BlockType::MoE => {}
            }
        }
    }
}

/// Adopt the tensor scales an MLX-layout NVFP4 conversion keeps beside its
/// packed planes (issue #3260).
///
/// mlx-vlm's "native NVFP4" export of Nemotron 3.5 Super VL stores every
/// quantized plane as MLX `weight` (uint32 codes) and `scales` (uint8 E4M3
/// block scales) plus the checkpoint's per-tensor `weight_scale_2`, a scalar
/// on a dense linear and one value per expert on a stacked `switch_mlp`
/// plane. Nothing reads that name: the dense loader looks for
/// `{plane}.global_scale` and the expert loader for
/// `{plane}.inv_global_scale`, both post-matmul multipliers with exactly
/// `weight_scale_2`'s meaning (`y = (x @ W^T) * s2`), so left alone the scale
/// is dropped and every such layer runs off by it. This moves each one under
/// the name its loader reads.
///
/// A ModelOpt-layout plane (`weight_scale` beside `weight_scale_2`) is not
/// touched: the NVFP4 repack owns those and removes both keys. A plane with
/// no uint8 `scales` is left alone too.
///
/// Used by: [`NemotronHModel::sanitize_weights`], which the text model, the
/// Omni wrapper and the `nemotron_h_mtp` drafter all load through.
fn adopt_mlx_nvfp4_tensor_scales(weights: &mut WeightMap) -> Result<(), String> {
    const SUFFIX: &str = ".weight_scale_2";
    let planes: Vec<String> = weights
        .keys()
        .filter_map(|key| key.strip_suffix(SUFFIX))
        .filter(|plane| {
            !weights.contains_key(&format!("{plane}.weight_scale"))
                && weights
                    .get(&format!("{plane}.scales"))
                    .is_some_and(|s| mlxcel_core::array_dtype(s) == mlxcel_core::dtype::UINT8)
        })
        .map(str::to_string)
        .collect();
    for plane in planes {
        let Some(weight) = weights.get(&format!("{plane}.weight")) else {
            continue;
        };
        let stacked = mlxcel_core::array_shape(weight).len() == 3;
        let scale = weights
            .remove(&format!("{plane}{SUFFIX}"))
            .expect("key just enumerated");
        let scale = mlxcel_core::astype(&scale, mlxcel_core::dtype::FLOAT32);
        let (leaf, scale) = if stacked {
            (INV_GLOBAL_SCALE_LEAF, mlxcel_core::reshape(&scale, &[-1]))
        } else {
            let count: i32 = mlxcel_core::array_shape(&scale).iter().product();
            if count != 1 {
                return Err(format!(
                    "{plane}{SUFFIX}: a dense NVFP4 plane needs a single tensor scale, got {count} \
                     elements"
                ));
            }
            ("global_scale", scale)
        };
        let target = format!("{plane}.{leaf}");
        if weights.contains_key(&target) {
            return Err(format!(
                "{plane}: the checkpoint stores both weight_scale_2 and {leaf} for one NVFP4 plane"
            ));
        }
        weights.insert(target, scale);
    }
    Ok(())
}

// Full Model.
pub struct NemotronHModel {
    config: NemotronHConfig,
    embeddings: UnifiedEmbedding,
    layers: Vec<NemotronHBlock>,
    norm_f: RMSNorm,
    lm_head: UnifiedLinear,
    block_types: Vec<BlockType>,
    /// Fallback slot for id-less bare `forward` calls (CLI / benchmarks).
    fallback: RefCell<Vec<NemotronLayerCache>>,
    /// MTP verify widths proven to run as one block (issue #3878).
    mtp_block_widths: crate::models::mtp_block_verify::BlockVerifyWidths,
    /// Opaque C++ handle for full-model decode (0 = not registered).
    /// When non-zero, `forward_with_caches` uses `nemotron_decode_step`
    /// for single-token decode instead of the Rust per-layer loop.
    c_handle: u64,
}

impl Drop for NemotronHModel {
    fn drop(&mut self) {
        if self.c_handle != 0 {
            mlxcel_core::nemotron_free_model(self.c_handle);
            self.c_handle = 0;
        }
    }
}

impl NemotronHModel {
    fn batch_states_uniform(states: &[Vec<NemotronLayerCache>]) -> bool {
        (0..states[0].len()).all(|idx| {
            let rows: Vec<_> = states
                .iter()
                .filter_map(|row| match &row[idx] {
                    NemotronLayerCache::Mamba(c) => Some(c),
                    _ => None,
                })
                .collect();
            rows.is_empty()
                || (optional_rows_uniform(
                    &rows
                        .iter()
                        .map(|c| c.conv_state.as_deref())
                        .collect::<Vec<_>>(),
                ) && optional_rows_uniform(
                    &rows
                        .iter()
                        .map(|c| c.ssm_state.as_deref())
                        .collect::<Vec<_>>(),
                ))
        })
    }
    fn forward_native_batch(
        &self,
        input_ids: &MlxArray,
        states: &mut [Vec<NemotronLayerCache>],
    ) -> UniquePtr<MlxArray> {
        let batch = states.len();
        let mut h = self.embeddings.forward(input_ids);
        let mut cache_idx = 0;
        for layer in &self.layers {
            let normed = layer.norm.forward(&h);
            let output = match &layer.mixer {
                NemotronHMixer::Mamba(mixer) => {
                    let rows: Vec<_> = states
                        .iter()
                        .map(|row| match &row[cache_idx] {
                            NemotronLayerCache::Mamba(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    let mut stacked = NemotronMambaCache {
                        conv_state: stack_optional_rows(
                            &rows
                                .iter()
                                .map(|c| c.conv_state.as_deref())
                                .collect::<Vec<_>>(),
                        )
                        .into_option(),
                        ssm_state: stack_optional_rows(
                            &rows
                                .iter()
                                .map(|c| c.ssm_state.as_deref())
                                .collect::<Vec<_>>(),
                        )
                        .into_option(),
                    };
                    let output = mixer.forward(&normed, Some(&mut stacked));
                    let conv = split_rows(
                        stacked
                            .conv_state
                            .as_ref()
                            .expect("updated convolution state"),
                        batch,
                    );
                    let ssm = split_rows(
                        stacked.ssm_state.as_ref().expect("updated SSM state"),
                        batch,
                    );
                    for ((row, conv), ssm) in states.iter_mut().zip(conv).zip(ssm) {
                        row[cache_idx] = NemotronLayerCache::Mamba(NemotronMambaCache {
                            conv_state: Some(conv),
                            ssm_state: Some(ssm),
                        });
                    }
                    cache_idx += 1;
                    output
                }
                NemotronHMixer::Attention(attn) => {
                    let mut caches: Vec<_> = states
                        .iter_mut()
                        .map(|row| match &mut row[cache_idx] {
                            NemotronLayerCache::Attention(c) => c,
                            _ => unreachable!(),
                        })
                        .collect();
                    let output = attn.forward_batched_decode(&normed, &mut caches);
                    cache_idx += 1;
                    output
                }
                NemotronHMixer::MLP(mlp) => mlp.forward(&normed),
                NemotronHMixer::MoE(moe) => moe.forward(&normed),
            };
            h = mlxcel_core::add(&h, &output);
        }
        self.lm_head.forward(&self.norm_f.forward(&h))
    }

    /// Loaded normalized dimensions for single-slot request admission.
    pub(crate) fn request_memory_config(&self) -> (&NemotronHConfig, u64) {
        let dtype = match &self.embeddings {
            UnifiedEmbedding::Quantized(e)
            | UnifiedEmbedding::HadamardQuantized { table: e, .. } => {
                mlxcel_core::array_dtype(&e.scales)
            }
            UnifiedEmbedding::Regular(e) => mlxcel_core::array_dtype(&e.weight),
        };
        let bytes = if dtype == mlxcel_core::dtype::FLOAT16 || dtype == mlxcel_core::dtype::BFLOAT16
        {
            2
        } else if dtype == mlxcel_core::dtype::FLOAT32 {
            4
        } else {
            0
        };
        (&self.config, bytes)
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    pub fn make_caches(&self) -> Vec<NemotronLayerCache> {
        self.block_types
            .iter()
            .filter(|bt| bt.needs_cache())
            .map(|bt| match bt {
                BlockType::Mamba => NemotronLayerCache::Mamba(NemotronMambaCache::new()),
                BlockType::Attention => NemotronLayerCache::Attention(KVCache::new()),
                _ => unreachable!(),
            })
            .collect()
    }

    /// Number of layers in the model that need a persistent per-token cache
    /// (i.e. Mamba or Attention blocks). MLP blocks are stateless.
    ///
    /// Used by: Nemotron-H pipeline stage executor
    pub fn num_cache_layers(&self) -> usize {
        self.block_types
            .iter()
            .filter(|bt| bt.needs_cache())
            .count()
    }

    /// Return whether the `i`-th layer in the model stack carries a
    /// persistent cache (Mamba / Attention) or is stateless (MLP / MoE).
    ///
    /// Used by: Nemotron-H pipeline stage executor
    pub fn layer_needs_cache(&self, layer_idx: usize) -> bool {
        self.block_types
            .get(layer_idx)
            .is_some_and(|bt| bt.needs_cache())
    }

    /// Build a single [`NemotronLayerCache`] for the layer at `layer_idx`.
    /// Callers that want caches for a pipeline stage's layer range can
    /// invoke this once per stateful layer.
    ///
    /// Used by: Nemotron-H pipeline stage executor
    pub fn make_layer_cache(&self, layer_idx: usize) -> Option<NemotronLayerCache> {
        match self.block_types.get(layer_idx)? {
            BlockType::Mamba => Some(NemotronLayerCache::Mamba(NemotronMambaCache::new())),
            BlockType::Attention => Some(NemotronLayerCache::Attention(KVCache::new())),
            _ => None,
        }
    }

    /// Run a pipeline-stage forward pass that only touches layers in
    /// `layer_range`. See `JambaModel::forward_stage` for the semantics of
    /// `has_embedding` and `has_lm_head`.
    ///
    /// Caches: one entry per stateful layer inside `layer_range`, in layer
    /// order. The caller is responsible for persisting these across
    /// sequence-step boundaries (see the stage executor's
    /// `PointerOwnedCacheStore`).
    ///
    /// SSM design note — Mamba / Attention / MLP / MoE blocks are executed
    /// in full on the stage that owns them. Splitting a single Mamba block
    /// across stages is not permitted: the conv and SSM state are
    /// per-block and per-token, so the entire block must run on one
    /// device.
    ///
    /// Used by: Nemotron-H pipeline stage executor
    pub fn forward_stage(
        &self,
        inputs: &MlxArray,
        layer_range: std::ops::Range<usize>,
        has_embedding: bool,
        has_lm_head: bool,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        self.forward_stage_last_row(
            inputs,
            layer_range,
            has_embedding,
            has_lm_head,
            caches,
            None,
        )
    }

    /// [`Self::forward_stage`] for a request that samples only hidden row
    /// `last_pos` (a prefill): the final stage slices that row before the final
    /// norm and LM head and returns `[B, 1, vocab]` logits (#3081). `None`
    /// projects every position; a non-final stage ignores `last_pos`.
    ///
    /// Used by: Nemotron-H pipeline stage executor
    pub fn forward_stage_last_row(
        &self,
        inputs: &MlxArray,
        layer_range: std::ops::Range<usize>,
        has_embedding: bool,
        has_lm_head: bool,
        caches: &mut [NemotronLayerCache],
        last_pos: Option<usize>,
    ) -> UniquePtr<MlxArray> {
        let expected_caches: usize = layer_range
            .clone()
            .filter(|&abs| self.layer_needs_cache(abs))
            .count();
        assert_eq!(
            caches.len(),
            expected_caches,
            "nemotron_h forward_stage: cache count mismatch (expected {}, got {})",
            expected_caches,
            caches.len()
        );

        let mut h = if has_embedding {
            self.embeddings.forward(inputs)
        } else {
            mlxcel_core::copy(inputs)
        };

        // No attention mask, the same dispatch as the single-process model
        // (`hidden_layer_stack`): the prefill mask would be plain bottom-right
        // causal, so the attention layers take MLX's causal mode for a
        // multi-token forward (#3072). A stage that built an array mask ran a
        // different SDPA from the dense model (#2654).
        let attn_mask: Option<UniquePtr<MlxArray>> = None;

        let mut cache_idx = 0usize;
        for abs in layer_range.clone() {
            let layer = &self.layers[abs];
            let block_type = self.block_types[abs];
            if block_type.needs_cache() {
                let cache_entry = &mut caches[cache_idx];
                match (block_type, cache_entry) {
                    (BlockType::Mamba, NemotronLayerCache::Mamba(mc)) => {
                        h = layer.forward(&h, None, Some(mc), None);
                    }
                    (BlockType::Attention, NemotronLayerCache::Attention(kv)) => {
                        h = layer.forward(&h, attn_mask.as_deref(), None, Some(kv));
                    }
                    _ => {}
                }
                cache_idx += 1;
            } else {
                h = layer.forward(&h, None, None, None);
            }
        }

        if has_lm_head {
            let h = match last_pos {
                Some(pos) => mlxcel_core::generate::logits_at_position(&h, pos),
                None => h,
            };
            let h = self.norm_f.forward(&h);
            self.lm_head.forward(&h)
        } else {
            h
        }
    }

    /// Run every layer on pre-computed input embeddings and apply the final
    /// `norm_f`, returning the normalized hidden state `[B, L, hidden]`
    /// without the LM head. `caches` holds one entry per stateful layer
    /// (from [`Self::make_caches`]).
    ///
    /// Used by: Nemotron VoiceChat (fused text/audio/function input with two
    /// output heads, issue #1374)
    pub fn forward_embeds_to_hidden(
        &self,
        inputs_embeds: &MlxArray,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.forward_stage(inputs_embeds, 0..self.layers.len(), false, false, caches);
        self.norm_f.forward(&h)
    }

    /// Apply the LM head to an already `norm_f`-normalized hidden state.
    ///
    /// Used by: Nemotron VoiceChat (text head beside its function head)
    pub fn apply_lm_head(&self, hidden: &MlxArray) -> UniquePtr<MlxArray> {
        self.lm_head.forward(hidden)
    }

    /// Look up token embeddings without running the rest of the model.
    /// The VLM path needs raw embeddings to merge image features at
    /// `<image>` token positions before running the layer stack.
    ///
    /// Used by: Nemotron H Nano Omni VLM
    pub fn input_embeddings(&self, input_ids: &MlxArray) -> UniquePtr<MlxArray> {
        self.embeddings.forward(input_ids)
    }

    /// Hidden size of the text backbone, useful for shape sanity checks
    /// in VLM glue code.
    ///
    /// Used by: Nemotron H Nano Omni VLM
    pub fn hidden_size(&self) -> usize {
        self.config.hidden_size
    }

    pub fn forward_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        // Fast path: single-token decode via C++ full-forward when handle is active.
        // All Mamba layers are fused into one C++ call; attention KV is supplied from
        // (and updated back into) the Rust caches after the call.
        let shape = mlxcel_core::array_shape(inputs);
        let _seq_len = shape[1];
        // C++ full-forward decode available but disabled: hypothesis test showed
        // no speedup (19.2ms C++ vs 18.9ms Rust) — the bottleneck is GPU ops,
        // not graph build CPU overhead.
        // To re-enable: uncomment the block below.
        /*
        if seq_len == 1 && self.c_handle != 0 {
            let all_mamba_ready = caches.iter().all(|c| match c {
                NemotronLayerCache::Mamba(mc) => mc.conv_state.is_some() && mc.ssm_state.is_some(),
                NemotronLayerCache::Attention(_) => true,
            });
            if all_mamba_ready {
                return self.forward_decode_cpp(inputs, caches);
            }
        }
        */

        // Standard Rust path (prefill or fallback).
        if std::env::var("MLXCEL_PROFILE_FORWARD").is_ok() && shape[1] == 1 {
            self.forward_profiled(inputs, caches)
        } else {
            self.forward_rust(inputs, caches)
        }
    }

    /// Full-model single-token decode via `nemotron_decode_step`.
    ///
    /// The C++ kernel handles the embedding lookup, all 52 layers, and the
    /// lm_head projection in one call.  Mamba conv/ssm states are updated from
    /// the returned output arrays.  Attention KV caches are grown on the Rust
    /// side by running only the attention layers' norm + k/v projections using
    /// the post-decode hidden state from a lightweight Rust pass.
    ///
    /// # Known limitation
    ///
    /// The Rust-side KV update below requires per-attention-layer hidden states
    /// which are not returned by `nemotron_decode_step`.  Until C++ exposes KV
    /// output parameters, we run the full Rust forward after the C++ call and
    /// use *its* KV updates.  This doubles compute but keeps both paths
    /// consistent for the hypothesis / correctness test.  Once the C++ API is
    /// extended to return updated KV arrays, the Rust forward can be removed.
    // Retained for hypothesis testing; not called in production paths.
    #[allow(dead_code)]
    fn forward_decode_cpp(
        &self,
        inputs: &MlxArray,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        // -----------------------------------------------------------------------
        // Hypothesis-test execution order:
        //
        //   1. Copy pre-step mamba and KV arrays into owned UniquePtr snapshots.
        //      This prevents use-after-free: the Rust forward will drop the old
        //      arrays when it writes new state into the caches.
        //   2. Run `nemotron_decode_step` using the snapshots → C++ logits.
        //   3. Run the Rust forward pass to advance all caches (authoritative).
        //      Rust logits are discarded; C++ logits are returned.
        //
        // TODO: once nemotron_decode_step exposes KV output parameters we can
        //   skip the Rust forward entirely and write C++ outputs into the caches.
        // -----------------------------------------------------------------------

        let mamba_count = caches
            .iter()
            .filter(|c| matches!(c, NemotronLayerCache::Mamba(_)))
            .count();
        let attn_count = caches
            .iter()
            .filter(|c| matches!(c, NemotronLayerCache::Attention(_)))
            .count();

        // --- 1. Own snapshots of pre-step arrays so pointers stay valid after
        //        the Rust forward (which replaces arrays in-place) ---
        //
        // MLX arrays are ref-counted on the C++ side; `mlxcel_core::copy` creates
        // a shallow copy (same backing buffer, incremented refcount), so this is
        // cheap – it does NOT duplicate tensor data.
        let mamba_conv_snap: Vec<UniquePtr<MlxArray>> = caches
            .iter()
            .filter_map(|c| {
                if let NemotronLayerCache::Mamba(mc) = c {
                    mc.conv_state
                        .as_ref()
                        .map(|s| mlxcel_core::copy(s.as_ref().unwrap()))
                } else {
                    None
                }
            })
            .collect();
        let mamba_ssm_snap: Vec<UniquePtr<MlxArray>> = caches
            .iter()
            .filter_map(|c| {
                if let NemotronLayerCache::Mamba(mc) = c {
                    mc.ssm_state
                        .as_ref()
                        .map(|s| mlxcel_core::copy(s.as_ref().unwrap()))
                } else {
                    None
                }
            })
            .collect();

        let attn_keys_snap: Vec<UniquePtr<MlxArray>> = caches
            .iter()
            .filter_map(|c| {
                if let NemotronLayerCache::Attention(kv) = c {
                    kv.keys
                        .as_ref()
                        .map(|k| mlxcel_core::copy(k.as_ref().unwrap()))
                } else {
                    None
                }
            })
            .collect();
        let attn_values_snap: Vec<UniquePtr<MlxArray>> = caches
            .iter()
            .filter_map(|c| {
                if let NemotronLayerCache::Attention(kv) = c {
                    kv.values
                        .as_ref()
                        .map(|v| mlxcel_core::copy(v.as_ref().unwrap()))
                } else {
                    None
                }
            })
            .collect();

        let attn_offsets_snap: Vec<i32> = caches
            .iter()
            .filter_map(|c| {
                if let NemotronLayerCache::Attention(kv) = c {
                    Some(kv.offset)
                } else {
                    None
                }
            })
            .collect();

        // Build raw pointer slices from the owned snapshots (safe: snapshots outlive
        // the nemotron_decode_step call below).
        let mamba_conv_ptrs: Vec<*const MlxArray> = mamba_conv_snap
            .iter()
            .map(|a| a.as_ref().unwrap() as *const _)
            .collect();
        let mamba_ssm_ptrs: Vec<*const MlxArray> = mamba_ssm_snap
            .iter()
            .map(|a| a.as_ref().unwrap() as *const _)
            .collect();

        // For attention layers with no prior context, pass null.
        // attn_keys_snap / attn_values_snap may have fewer entries than attn_count
        // if some attention caches are empty.  Build dense arrays with null-fill.
        let mut attn_key_ptrs: Vec<*const MlxArray> = Vec::with_capacity(attn_count);
        let mut attn_val_ptrs: Vec<*const MlxArray> = Vec::with_capacity(attn_count);
        {
            let mut snap_idx = 0;
            for c in caches.iter() {
                if let NemotronLayerCache::Attention(kv) = c {
                    if kv.keys.is_some() {
                        attn_key_ptrs.push(attn_keys_snap[snap_idx].as_ref().unwrap() as *const _);
                        attn_val_ptrs
                            .push(attn_values_snap[snap_idx].as_ref().unwrap() as *const _);
                        snap_idx += 1;
                    } else {
                        attn_key_ptrs.push(std::ptr::null());
                        attn_val_ptrs.push(std::ptr::null());
                    }
                }
            }
        }

        // --- 2. C++ full-model decode with pre-step snapshots ---
        let mut mamba_conv_out: Vec<UniquePtr<MlxArray>> = (0..mamba_count)
            .map(|_| mlxcel_core::UniquePtr::null())
            .collect();
        let mut mamba_ssm_out: Vec<UniquePtr<MlxArray>> = (0..mamba_count)
            .map(|_| mlxcel_core::UniquePtr::null())
            .collect();
        let mut cpp_logits = mlxcel_core::UniquePtr::null();

        // SAFETY:
        //   - handle is valid (set by register_cpp_model, freed only in Drop).
        //   - all pointer slices reference arrays owned by {mamba,attn}_*_snap which
        //     live until the end of this function.
        //   - nemotron_decode_step does not take ownership of the pointed arrays.
        unsafe {
            mlxcel_core::nemotron_decode_step(
                self.c_handle,
                inputs,
                &mamba_conv_ptrs,
                &mamba_ssm_ptrs,
                &attn_key_ptrs,
                &attn_val_ptrs,
                &attn_offsets_snap,
                &mut cpp_logits,
                &mut mamba_conv_out,
                &mut mamba_ssm_out,
            );
        }

        // Update Mamba caches from C++ output.
        // The full-decode C++ kernel calls fused_mamba2_forward internally,
        // which builds conv states via slice(padded_input, ...) — a lazy alias.
        // Wrap each conv_state with contiguous() to materialize a compact buffer
        // and drop the upstream padded_input graph reference.
        let mut mamba_idx = 0;
        for c in caches.iter_mut() {
            if let NemotronLayerCache::Mamba(mc) = c {
                let raw_conv = std::mem::replace(
                    &mut mamba_conv_out[mamba_idx],
                    mlxcel_core::UniquePtr::null(),
                );
                mc.conv_state = Some(mlxcel_core::contiguous(&raw_conv, false));
                mc.ssm_state = Some(std::mem::replace(
                    &mut mamba_ssm_out[mamba_idx],
                    mlxcel_core::UniquePtr::null(),
                ));
                mamba_idx += 1;
            }
        }

        // Note: Attention KV caches are NOT updated by C++ path.
        // This is a hypothesis test — output will be incorrect after first attention layer.
        // For production use, C++ would need to return updated KV arrays.

        cpp_logits
    }

    /// Measure graph build + GPU eval separately (debug only)
    fn forward_profiled(
        &self,
        inputs: &MlxArray,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        let t0 = std::time::Instant::now();
        let logits = self.forward_rust(inputs, caches);
        let build_ms = t0.elapsed().as_nanos() as f64 / 1e6;

        let t1 = std::time::Instant::now();
        mlxcel_core::eval(&logits);
        let eval_ms = t1.elapsed().as_nanos() as f64 / 1e6;

        eprintln!(
            "[FORWARD] build: {:.2}ms, eval: {:.2}ms, total: {:.2}ms",
            build_ms,
            eval_ms,
            build_ms + eval_ms,
        );
        logits
    }

    /// Standard Rust layer-by-layer forward pass.
    fn forward_rust(
        &self,
        inputs: &MlxArray,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.embeddings.forward(inputs);
        self.forward_layer_stack(h, caches)
    }

    /// Run the full layer stack starting from a pre-computed hidden
    /// state. Used by the VLM path that produces multimodal embeddings
    /// upstream of the text backbone (Nemotron H Nano Omni).
    ///
    /// Used by: Nemotron H Nano Omni VLM
    pub fn forward_with_inputs_embeds(&self, inputs_embeds: &MlxArray) -> UniquePtr<MlxArray> {
        self.forward_with_inputs_embeds_and_sequence_id(inputs_embeds, None)
    }

    /// [`Self::forward_with_inputs_embeds`] on the state slot of `seq_id`
    /// (`None` is the single-sequence fallback slot). The server prefills a
    /// multimodal request through this so its recurrent and KV state land in
    /// the request's own slot, not the one every sequence shares.
    ///
    /// Used by: Nemotron H Nano Omni VLM
    pub fn forward_with_inputs_embeds_and_sequence_id(
        &self,
        inputs_embeds: &MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Nemotron-H", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_layer_stack(mlxcel_core::copy(inputs_embeds), &mut fallback)
    }

    /// Logits `[B, 1, vocab]` at `last_pos` for an embeddings prefill on the
    /// fallback slot. Slicing before the LM head keeps an image-heavy prompt
    /// from materializing full-vocab logits per position.
    ///
    /// Used by: Nemotron H Nano Omni VLM
    pub fn last_logits_with_inputs_embeds_and_sequence_id(
        &self,
        inputs_embeds: &MlxArray,
        seq_id: Option<mlxcel_core::cache::SequenceId>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Nemotron-H", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        let h = self.hidden_layer_stack(mlxcel_core::copy(inputs_embeds), &mut fallback);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.lm_head.forward(&row)
    }

    fn forward_layer_stack(
        &self,
        starting_hidden: UniquePtr<MlxArray>,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        let h = self.hidden_layer_stack(starting_hidden, caches);
        self.lm_head.forward(&h)
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only: the final-normed
    /// hidden state is sliced before the LM head, which acts per position.
    pub fn last_logits_with_caches(
        &self,
        inputs: &MlxArray,
        caches: &mut [NemotronLayerCache],
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let h = self.embeddings.forward(inputs);
        let h = self.hidden_layer_stack(h, caches);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        self.lm_head.forward(&row)
    }

    /// Every layer from a pre-computed hidden state, then the final norm.
    fn hidden_layer_stack(
        &self,
        starting_hidden: UniquePtr<MlxArray>,
        caches: &mut [NemotronLayerCache],
    ) -> UniquePtr<MlxArray> {
        let profile_blocks = std::env::var("MLXCEL_PROFILE_BLOCKS").is_ok();
        let mut mamba_ns = 0u128;
        let mut attn_ns = 0u128;
        let mut moe_ns = 0u128;

        let mut h = starting_hidden;

        let shape = mlxcel_core::array_shape(&h);
        let seq_len = shape[1];
        // No attention mask: the prefill mask would be plain bottom-right
        // causal (full attention, no window), so the attention layers take
        // MLX's maskless causal SDPA for multi-token inputs instead of reading
        // an `[L, L + offset]` array, as mlx-lm passes `"causal"`.
        let attn_mask: Option<UniquePtr<MlxArray>> = None;

        // On M5 Max (Metal GPU Family 4), the lazy evaluation graph for 52
        // hybrid SSM+MoE layers can exceed the Metal command buffer capacity,
        // causing a GPU hang.  Periodically evaluating the hidden state during
        // prefill (seq_len > 1) keeps the graph small.  During single-token
        // decode the graph is already tiny, so no intermediate eval is needed.
        let needs_chunked_eval = seq_len > 1 && !profile_blocks;
        let eval_interval = 8; // evaluate every 8 layers

        let mut cache_idx = 0;
        for (layer_num, (layer, &block_type)) in
            self.layers.iter().zip(self.block_types.iter()).enumerate()
        {
            let t0 = if profile_blocks {
                mlxcel_core::eval(&h);
                Some(std::time::Instant::now())
            } else {
                None
            };

            if block_type.needs_cache() {
                let cache_entry = &mut caches[cache_idx];
                match (block_type, cache_entry) {
                    (BlockType::Mamba, NemotronLayerCache::Mamba(mc)) => {
                        h = layer.forward(&h, None, Some(mc), None);
                    }
                    (BlockType::Attention, NemotronLayerCache::Attention(kv)) => {
                        h = layer.forward(&h, attn_mask.as_deref(), None, Some(kv));
                    }
                    _ => {}
                }
                cache_idx += 1;
            } else {
                h = layer.forward(&h, None, None, None);
            }

            if let Some(t0) = t0 {
                let layer_idx = if block_type.needs_cache() {
                    cache_idx - 1
                } else {
                    cache_idx
                };
                let bt = match block_type {
                    BlockType::Mamba => "M",
                    BlockType::Attention => "*",
                    BlockType::MoE => "E",
                    _ => "-",
                };
                eprint!("[{}{}]", bt, layer_idx);
                mlxcel_core::eval(&h);
                let e = t0.elapsed().as_nanos();
                eprintln!(" {:.1}ms", e as f64 / 1e6);
                match block_type {
                    BlockType::Mamba => mamba_ns += e,
                    BlockType::Attention => attn_ns += e,
                    BlockType::MoE => moe_ns += e,
                    _ => {}
                }
            } else if needs_chunked_eval && (layer_num + 1) % eval_interval == 0 {
                mlxcel_core::eval(&h);
                // Also evaluate Mamba cache states to prevent lazy graph issues
                // on M5 Max (Metal GPU Family 4).  The conv/ssm states are
                // separate outputs from the SSM computation that don't feed into
                // h, so eval(&h) alone doesn't materialize them.  Leaving them
                // as lazy arrays across Metal command buffer boundaries can cause
                // stale GPU buffer references on NAx architecture.
                for c in caches.iter() {
                    if let NemotronLayerCache::Mamba(mc) = c {
                        if let Some(ref cs) = mc.conv_state {
                            mlxcel_core::eval(cs);
                        }
                        if let Some(ref ss) = mc.ssm_state {
                            mlxcel_core::eval(ss);
                        }
                    }
                }
            }
        }

        if profile_blocks {
            let total = (mamba_ns + attn_ns + moe_ns).max(1);
            eprintln!(
                "[BLOCKS] M:{:.1}ms({:.0}%) A:{:.1}ms({:.0}%) E:{:.1}ms({:.0}%) T:{:.1}ms",
                mamba_ns as f64 / 1e6,
                mamba_ns as f64 * 100.0 / total as f64,
                attn_ns as f64 / 1e6,
                attn_ns as f64 * 100.0 / total as f64,
                moe_ns as f64 / 1e6,
                moe_ns as f64 * 100.0 / total as f64,
                total as f64 / 1e6,
            );
        }

        self.norm_f.forward(&h)
    }

    pub fn load(model_path: &str) -> Result<(Self, NemotronHConfig), Box<dyn std::error::Error>> {
        let path = Path::new(model_path);

        tracing::info!("[NemotronH] Loading config...");
        let config_path = path.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)?;
        let config_str = super::sanitize_config_json(&config_str);
        let mut config: NemotronHConfig = serde_json::from_str(&config_str)?;
        config
            .post_init()
            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

        let pattern = config
            .hybrid_override_pattern
            .as_ref()
            .ok_or("hybrid_override_pattern must be set (directly or via layers_block_type)")?;
        let block_types: Vec<BlockType> = pattern.iter().map(|s| BlockType::from_str(s)).collect();

        tracing::info!(
            "[NemotronH] Config loaded: {} layers ({} mamba, {} attention, {} mlp, {} moe)",
            config.num_hidden_layers,
            block_types
                .iter()
                .filter(|t| **t == BlockType::Mamba)
                .count(),
            block_types
                .iter()
                .filter(|t| **t == BlockType::Attention)
                .count(),
            block_types.iter().filter(|t| **t == BlockType::MLP).count(),
            block_types.iter().filter(|t| **t == BlockType::MoE).count()
        );
        tracing::info!(
            ssm_chunk_size = config.chunk_size,
            "[NemotronH] chunked SSD prefill dispatch enabled"
        );

        tracing::info!("[NemotronH] Loading weights from safetensors...");
        let weights = crate::models::load_text_weights(path, None)?;
        let model = Self::build_from_checkpoint(config.clone(), weights, block_types)?;

        tracing::info!("[NemotronH] Model loaded successfully");
        Ok((model, config))
    }

    /// Returns `Err` when the per-expert planes of one MoE projection disagree
    /// in shape or dtype, with the message `drain_expert_bank`
    /// builds for the offending expert key.
    pub fn sanitize_weights(
        weights: WeightMap,
        config: &NemotronHConfig,
    ) -> Result<WeightMap, String> {
        super::switch_layers::with_owned_stack_cache(
            |m| Self::prepare_weights(weights, config, m),
            std::convert::identity,
        )
    }

    pub(crate) fn build_from_checkpoint(
        config: NemotronHConfig,
        weights: WeightMap,
        block_types: Vec<BlockType>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        super::switch_layers::with_owned_stack_cache(
            |m| {
                let weights = Self::prepare_weights(weights, &config, m)?;
                tracing::info!("[NemotronH] Building model...");
                Self::from_weights(config, weights, block_types)
            },
            Into::into,
        )
    }

    fn prepare_weights(
        mut weights: WeightMap,
        config: &NemotronHConfig,
        materialized: &mut bool,
    ) -> Result<WeightMap, String> {
        // Filter out multi-token prediction (mtp.*) weights (NemotronSuper)
        weights.retain(|k, _| !k.starts_with("mtp."));
        adopt_mlx_nvfp4_tensor_scales(&mut weights)?;

        // Handle conv1d weight transpose
        let keys: Vec<String> = weights.keys().cloned().collect();
        for k in keys {
            if k.contains("conv1d.weight")
                && let Some(v) = weights.get(&k)
            {
                let shape = mlxcel_core::array_shape(v);
                if shape.len() >= 3 && shape[shape.len() - 1] != 1 {
                    let transposed = mlxcel_core::swap_axes(v, -1, -2);
                    weights.insert(k, transposed);
                }
            }
        }

        // The ModelOpt repack leaves block scales and a tensor scale beside
        // each packed weight. Stack them together to preserve the NVFP4 layout.
        //
        // Each stacked plane is evaluated as soon as it is built, which frees
        // its per-expert sources before the next plane is read (#4161). On
        // CUDA the drain does that itself, for the reasons given in
        // `switch_layers_materialize.rs` (#4211). This family evaluates its
        // stacks on every other backend too.
        if config.n_routed_experts.unwrap_or(0) > 0 {
            let weights = &mut weights;
            for layer in 0..config.num_hidden_layers {
                let mixer = format!("backbone.layers.{layer}.mixer");
                let experts = format!("{mixer}.experts");
                for (proj, fc) in [("up_proj", "fc1"), ("down_proj", "fc2")] {
                    if !weights.contains_key(&format!("{experts}.0.{proj}.weight")) {
                        continue;
                    }
                    let stacked_prefix = format!("{mixer}.switch_mlp.{fc}");
                    drain_expert_bank(
                        weights,
                        &experts,
                        proj,
                        &stacked_prefix,
                        materialized,
                        config.n_routed_experts,
                    )?;
                    *materialized = true;
                    eval_stacked_planes(weights, &stacked_prefix)?;
                }
            }
        }

        Ok(weights)
    }

    pub fn from_weights(
        config: NemotronHConfig,
        mut weights: WeightMap,
        block_types: Vec<BlockType>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        // Request admission samples MLX active allocations, not on-disk weight
        // sizes. Materialize the sanitized weight graph at the shared construction boundary so
        // --no-warmup (or a failed warmup) cannot make the first request see a
        // zero/partial resident baseline. Evaluate in place: no second weight
        // copy survives loading, and failure remains a startup load error.
        // This includes fused-adapter loading and the VLM/VoiceChat users of
        // this constructor; they only inherit eager startup, not admission.
        if cfg!(all(target_os = "macos", feature = "metal")) && mlxcel_core::default_device_is_gpu()
        {
            // Runtime adapters add arbitrary-rank f32 activation work not yet
            // modeled by admission. Fused adapters are ordinary weights below.
            if mlxcel_core::runtime_lora::has_pending() {
                mlxcel_core::runtime_lora::drain_unclaimed();
                return Err("Metal Nemotron-H request memory admission does not support runtime LoRA; use a fused adapter checkpoint instead".into());
            }
            for weight in weights.values() {
                mlxcel_core::try_eval(weight)?;
            }
            tracing::info!(
                resident_bytes = mlxcel_core::memory::active_memory(),
                "[NemotronH] materialized weights for request memory admission"
            );
        }

        // Get quantization parameters
        let group_size = config.group_size();
        let bits = config.bits();

        // Quantized Embeddings
        let embeddings =
            UnifiedEmbedding::from_weights(&weights, "backbone.embeddings", group_size, bits)?;

        // Build layers
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (i, &block_type) in block_types.iter().enumerate() {
            let prefix = format!("backbone.layers.{}", i);
            layers.push(NemotronHBlock::from_weights(
                &config,
                &mut weights,
                &prefix,
                i,
                block_type,
                group_size,
                bits,
            )?);
        }

        // Final norm
        let norm_f_weight = weights
            .remove("backbone.norm_f.weight")
            .ok_or("Missing final norm weight")?;
        let norm_f = RMSNorm::new(norm_f_weight, config.layer_norm_epsilon);

        // LM head (quantized)
        let lm_head = UnifiedLinear::from_weights(&weights, "lm_head", group_size, bits)?;

        // Create internal caches for LanguageModel trait compatibility
        let internal_caches: Vec<NemotronLayerCache> = block_types
            .iter()
            .filter(|bt| bt.needs_cache())
            .map(|bt| match bt {
                BlockType::Mamba => NemotronLayerCache::Mamba(NemotronMambaCache::new()),
                BlockType::Attention => NemotronLayerCache::Attention(KVCache::new()),
                _ => unreachable!(),
            })
            .collect();

        let mut model = Self {
            config,
            embeddings,
            layers,
            norm_f,
            lm_head,
            block_types,
            fallback: RefCell::new(internal_caches),
            mtp_block_widths: Default::default(),
            c_handle: 0,
        };

        // Register weights with the C++ full-forward engine.
        // This is a one-time cost that enables nemotron_decode_step for single-token decode.
        model.c_handle = model.register_cpp_model();

        Ok(model)
    }

    /// Collect all weight pointers and call `nemotron_register_model`.
    /// Returns the opaque handle, or 0 on failure.
    fn register_cpp_model(&self) -> u64 {
        // ---- per-layer norm weights (one per layer, in layer order) ----
        let norm_weights: Vec<*const MlxArray> = self
            .layers
            .iter()
            .map(|l| l.norm.weight.as_ref().unwrap() as *const MlxArray)
            .collect();

        // ---- block-type encoding (matches C++ enum: M=0, *=1, -=2, E=3) ----
        let block_type_ints: Vec<i32> = self
            .block_types
            .iter()
            .map(|bt| match bt {
                BlockType::Mamba => 0,
                BlockType::Attention => 1,
                BlockType::MLP => 2,
                BlockType::MoE => 3,
            })
            .collect();

        // ---- mamba weight pointers (12 per mamba layer) ----
        // Order: in_w, in_s, in_b, conv_w, conv_b, a_log, d, dt_bias,
        //        norm_w, out_w, out_s, out_b
        let mut mamba_weights: Vec<*const MlxArray> = Vec::new();
        for layer in &self.layers {
            if let NemotronHMixer::Mamba(m) = &layer.mixer {
                mamba_weights.push(m.in_proj.weight_ptr());
                mamba_weights.push(m.in_proj.scales_ptr());
                mamba_weights.push(m.in_proj.biases_ptr());
                mamba_weights.push(m.conv_weight.as_ref().unwrap() as *const MlxArray);
                mamba_weights.push(
                    m.conv_bias
                        .as_ref()
                        .map(|b| b.as_ref().unwrap() as *const MlxArray)
                        .unwrap_or(std::ptr::null()),
                );
                mamba_weights.push(m.a_log.as_ref().unwrap() as *const MlxArray);
                mamba_weights.push(m.d_param.as_ref().unwrap() as *const MlxArray);
                mamba_weights.push(m.dt_bias.as_ref().unwrap() as *const MlxArray);
                mamba_weights.push(m.norm.weight.as_ref().unwrap() as *const MlxArray);
                mamba_weights.push(m.out_proj.weight_ptr());
                mamba_weights.push(m.out_proj.scales_ptr());
                mamba_weights.push(m.out_proj.biases_ptr());
            }
        }

        // ---- MoE weight pointers (14 per MoE layer) ----
        // Order: gate_w, corr_bias,
        //        fc1_w, fc1_s, fc1_b, fc2_w, fc2_s, fc2_b,
        //        su_w, su_s, su_b, sd_w, sd_s, sd_b
        let mut moe_weights: Vec<*const MlxArray> = Vec::new();
        for layer in &self.layers {
            if let NemotronHMixer::MoE(m) = &layer.mixer {
                moe_weights.push(m.gate.weight.as_ref().unwrap() as *const MlxArray);
                moe_weights
                    .push(m.gate.e_score_correction_bias.as_ref().unwrap() as *const MlxArray);
                // fc1
                let (fc1_w, fc1_s, fc1_b) = switch_linear_ptrs(&m.switch_mlp.fc1);
                moe_weights.push(fc1_w);
                moe_weights.push(fc1_s);
                moe_weights.push(fc1_b);
                // fc2
                let (fc2_w, fc2_s, fc2_b) = switch_linear_ptrs(&m.switch_mlp.fc2);
                moe_weights.push(fc2_w);
                moe_weights.push(fc2_s);
                moe_weights.push(fc2_b);
                // shared-expert up_proj
                if let Some(ref se) = m.shared_experts {
                    moe_weights.push(se.up_proj.weight_ptr());
                    moe_weights.push(se.up_proj.scales_ptr());
                    moe_weights.push(se.up_proj.biases_ptr());
                    moe_weights.push(se.down_proj.weight_ptr());
                    moe_weights.push(se.down_proj.scales_ptr());
                    moe_weights.push(se.down_proj.biases_ptr());
                } else {
                    for _ in 0..6 {
                        moe_weights.push(std::ptr::null());
                    }
                }
            }
        }

        // ---- attention weight pointers (12 per attention layer) ----
        // Order: q_w, q_s, q_b, k_w, k_s, k_b, v_w, v_s, v_b, o_w, o_s, o_b
        let mut attn_weights: Vec<*const MlxArray> = Vec::new();
        for layer in &self.layers {
            if let NemotronHMixer::Attention(a) = &layer.mixer {
                attn_weights.push(a.q_proj.weight_ptr());
                attn_weights.push(a.q_proj.scales_ptr());
                attn_weights.push(a.q_proj.biases_ptr());
                attn_weights.push(a.k_proj.weight_ptr());
                attn_weights.push(a.k_proj.scales_ptr());
                attn_weights.push(a.k_proj.biases_ptr());
                attn_weights.push(a.v_proj.weight_ptr());
                attn_weights.push(a.v_proj.scales_ptr());
                attn_weights.push(a.v_proj.biases_ptr());
                attn_weights.push(a.o_proj.weight_ptr());
                attn_weights.push(a.o_proj.scales_ptr());
                attn_weights.push(a.o_proj.biases_ptr());
            }
        }

        // ---- embedding & lm_head pointers ----
        let (emb_w, emb_s, emb_b) = match &self.embeddings {
            UnifiedEmbedding::Quantized(q)
            | UnifiedEmbedding::HadamardQuantized { table: q, .. } => (
                q.weight.as_ref().unwrap() as *const MlxArray,
                q.scales.as_ref().unwrap() as *const MlxArray,
                q.biases
                    .as_ref()
                    .map(|b| b.as_ref().unwrap() as *const MlxArray)
                    .unwrap_or(std::ptr::null()),
            ),
            UnifiedEmbedding::Regular(e) => (
                e.weight.as_ref().unwrap() as *const MlxArray,
                std::ptr::null(),
                std::ptr::null(),
            ),
        };

        let final_norm_w = self.norm_f.weight.as_ref().unwrap() as *const MlxArray;

        let lm_head_b = self.lm_head.biases_ptr();

        let moe_top_k = self
            .layers
            .iter()
            .find_map(|l| {
                if let NemotronHMixer::MoE(m) = &l.mixer {
                    Some(m.gate.top_k as i32)
                } else {
                    None
                }
            })
            .unwrap_or(1);
        let moe_scaling = self
            .layers
            .iter()
            .find_map(|l| {
                if let NemotronHMixer::MoE(m) = &l.mixer {
                    Some(m.gate.routed_scaling_factor)
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        let moe_norm = self
            .layers
            .iter()
            .find_map(|l| {
                if let NemotronHMixer::MoE(m) = &l.mixer {
                    Some(m.gate.norm_topk_prob)
                } else {
                    None
                }
            })
            .unwrap_or(false);

        let first_attn = self.layers.iter().find_map(|l| {
            if let NemotronHMixer::Attention(a) = &l.mixer {
                Some(a)
            } else {
                None
            }
        });
        let (a_heads, a_kvh, a_hdim, a_scale) = first_attn
            .map(|a| {
                (
                    a.n_heads as i32,
                    a.n_kv_heads as i32,
                    a.head_dim as i32,
                    a.scale,
                )
            })
            .unwrap_or((0, 0, 0, 1.0));

        let group_size = self.config.group_size();
        let bits = self.config.bits();

        // SAFETY invariants for the unsafe block below:
        //   - All weight pointers were obtained from UniquePtr<MlxArray> that are owned
        //     by `self` (which outlives this call).
        //   - The C++ function stores pointers but does NOT take ownership; it is the
        //     caller's responsibility to keep the model alive while the handle is valid.
        //   - For non-quantized embeddings, we pass the weight pointer for both the
        //     scales and biases stubs.  The C++ side detects non-quantized case by
        //     checking `bits == 0` (passed via the `bits` argument).
        //   - `emb_s` / `emb_b` / `lm_head_s_ptr` are only non-null for quantized weights.
        //   - `nemotron_register_model` requires non-nullable `&MlxArray` refs for embed
        //     and lm_head scales/biases; for the non-quantized path we pass the weight
        //     array as a harmless stub (C++ ignores them when bits == 0).
        unsafe {
            // Resolve potentially null scale/bias pointers to concrete refs for the FFI
            // call (cxx bridge requires &T, not *const T for these parameters).
            let emb_w_ref: &MlxArray = &*emb_w;
            let emb_s_ref: &MlxArray = if emb_s.is_null() { emb_w_ref } else { &*emb_s };
            let emb_b_ref: &MlxArray = if emb_b.is_null() { emb_w_ref } else { &*emb_b };

            let lm_w_ptr = self.lm_head.weight_ptr();
            let lm_s_ptr = self.lm_head.scales_ptr();
            let lm_w_ref: &MlxArray = &*lm_w_ptr;
            let lm_s_ref: &MlxArray = if lm_s_ptr.is_null() {
                lm_w_ref
            } else {
                &*lm_s_ptr
            };

            mlxcel_core::nemotron_register_model(
                // embedding
                emb_w_ref,
                emb_s_ref,
                emb_b_ref,
                // final norm
                &*final_norm_w,
                // lm_head (biases nullable via *const MlxArray)
                lm_w_ref,
                lm_s_ref,
                lm_head_b,
                // per-layer norms
                &norm_weights,
                &block_type_ints,
                // mixer weights
                &mamba_weights,
                &moe_weights,
                &attn_weights,
                // config scalars
                self.config.layer_norm_epsilon,
                group_size,
                bits,
                // mamba config
                self.config.get_mamba_intermediate_size() as i32,
                self.config.get_conv_dim() as i32,
                self.config.conv_kernel as i32,
                self.config.mamba_num_heads as i32,
                self.config.mamba_head_dim as i32,
                self.config.n_groups as i32,
                self.config.ssm_state_size as i32,
                self.config.effective_time_step_limit().0,
                self.config.effective_time_step_limit().1,
                self.config.layer_norm_epsilon,
                // MoE config
                moe_top_k,
                moe_scaling,
                moe_norm,
                // attention config
                a_heads,
                a_kvh,
                a_hdim,
                0.0_f32, // a_rope: NemotronH uses no RoPE (positions embedded differently)
                a_scale,
            )
        }
    }
}

#[allow(dead_code)]
fn load_linear(
    weights: &mut WeightMap,
    prefix: &str,
) -> Result<Linear, Box<dyn std::error::Error>> {
    let weight = weights
        .remove(&format!("{}.weight", prefix))
        .ok_or(format!("Missing weight for {}", prefix))?;
    let bias = weights.remove(&format!("{}.bias", prefix));
    Ok(Linear::new(weight, bias))
}

// LanguageModel trait implementation.
impl LanguageModel for NemotronHModel {
    fn layer_state_kinds(&self) -> Option<Vec<LayerStateKind>> {
        Some(
            self.block_types
                .iter()
                .map(|bt| match bt {
                    BlockType::Attention => LayerStateKind::Full,
                    BlockType::Mamba => LayerStateKind::Recurrent,
                    BlockType::MLP | BlockType::MoE => LayerStateKind::None,
                })
                .collect(),
        )
    }

    fn make_layer_state(&self) -> Option<Vec<LayerState>> {
        Some(
            self.block_types
                .iter()
                .map(|bt| match bt {
                    BlockType::Attention => LayerState::Kv(KVCache::new()),
                    BlockType::Mamba => {
                        LayerState::Recurrent(RecurrentState::with_slots(&NEMOTRON_MAMBA_SLOTS))
                    }
                    BlockType::MLP | BlockType::MoE => LayerState::Empty,
                })
                .collect(),
        )
    }

    fn layer_state_snapshot_spec(&self) -> Option<LayerStateSnapshotSpec> {
        Some(NEMOTRON_H_LAYER_STATE_SNAPSHOT)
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
        check_forward_rows("Nemotron-H", &shape, rows, self.num_layers())?;
        if let [state] = rows {
            let mut caches = LentNemotronCaches::take(state, &self.block_types)?;
            return Ok(match (request.input_embeddings, request.last_pos) {
                (Some(embeds), Some(last_pos)) => {
                    let h = self.hidden_layer_stack(mlxcel_core::copy(embeds), &mut caches);
                    let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
                    self.lm_head.forward(&row)
                }
                (Some(embeds), None) => {
                    self.forward_layer_stack(mlxcel_core::copy(embeds), &mut caches)
                }
                (None, Some(last_pos)) => {
                    self.last_logits_with_caches(request.input_ids, &mut caches, last_pos)
                }
                (None, None) => self.forward_with_caches(request.input_ids, &mut caches),
            });
        }
        if request.input_embeddings.is_some() || request.last_pos.is_some() {
            return Err(
                "Nemotron-H forward: a multi-row batch takes token ids and returns every position"
                    .to_string(),
            );
        }
        let mut lent: Vec<LentNemotronCaches<'_>> = rows
            .iter_mut()
            .map(|state| LentNemotronCaches::take(state, &self.block_types))
            .collect::<Result<_, _>>()?;
        let mut typed: Vec<Vec<NemotronLayerCache>> =
            lent.iter_mut().map(LentNemotronCaches::take_vec).collect();
        let logits =
            if shape[1] != 1 || request.mask.is_some() || !Self::batch_states_uniform(&typed) {
                let outputs: Vec<_> = typed
                    .iter_mut()
                    .enumerate()
                    .map(|(row, state)| {
                        let input = mlxcel_core::slice(
                            request.input_ids,
                            &[row as i32, 0],
                            &[row as i32 + 1, shape[1]],
                        );
                        self.forward_with_caches(&input, state)
                    })
                    .collect();
                mlxcel_core::concatenate_many(&outputs.iter().map(|v| &**v).collect::<Vec<_>>(), 0)
            } else {
                self.forward_native_batch(request.input_ids, &mut typed)
            };
        for (row, caches) in lent.iter_mut().zip(typed) {
            row.replace(caches);
        }
        Ok(logits)
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_batched_with_ids(input_ids, None, batch_caches, mask)
    }

    fn forward_batched_with_ids(
        &self,
        input_ids: &MlxArray,
        seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let seq_len = crate::models::ssm_layer_state::check_legacy_batched_with_ids(
            "Nemotron-H",
            input_ids,
            seq_ids,
            batch_caches.len(),
        );
        if batch_caches.is_empty() {
            return crate::models::ssm_layer_state::empty_batched_logits(seq_len);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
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
        *self.fallback.borrow_mut() = NemotronHModel::make_caches(self);
        (0..self
            .block_types
            .iter()
            .filter(|bt| bt.needs_cache())
            .count())
            .map(|_| KVCache::new())
            .collect()
    }

    fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// No mode table: report the real storage so the server does not fall back to the configured
    /// table (issue #2790). Attention blocks keep an FP16 `KVCache`; Mamba, MLP and MoE blocks
    /// none.
    fn kv_cache_storage_modes(&self) -> Option<Vec<Option<mlxcel_core::cache::KVCacheMode>>> {
        crate::models::model_owned::table_less_storage_modes(self.config.num_hidden_layers, |idx| {
            match self.block_types.get(idx) {
                Some(BlockType::Attention) => LayerStateKind::Full,
                Some(BlockType::Mamba) => LayerStateKind::Recurrent,
                _ => LayerStateKind::None,
            }
        })
    }

    fn supports_batching(&self) -> bool {
        true
    }

    fn reset_runtime_state(&self) {
        *self.fallback.borrow_mut() = NemotronHModel::make_caches(self);
    }

    fn forward_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Nemotron-H", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.forward_with_caches(input_ids, &mut fallback)
    }

    fn forward_last_logits(
        &self,
        input_ids: &MlxArray,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let mut fallback = self.fallback.borrow_mut();
        self.last_logits_with_caches(input_ids, &mut fallback, last_pos)
    }

    fn forward_last_logits_with_sequence_id(
        &self,
        input_ids: &MlxArray,
        seq_id: Option<SequenceId>,
        _caches: &mut [KVCache],
        _mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        if let Some(id) = seq_id {
            refuse_sequence_id("Nemotron-H", id);
        }
        let mut fallback = self.fallback.borrow_mut();
        self.last_logits_with_caches(input_ids, &mut fallback, last_pos)
    }

    fn forward_last_logits_with_embeddings_and_sequence_id(
        &self,
        input_ids: &MlxArray,
        _input_embeddings: Option<&MlxArray>,
        seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.forward_last_logits_with_sequence_id(input_ids, seq_id, caches, mask, last_pos)
    }

    /// The input embedding table, shared with the bundled MTP head's drafter
    /// (issue #3260).
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embeddings.clone_shared())
    }

    /// The untied output head, shared with the bundled MTP head's drafter.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.lm_head.clone_shared())
    }

    fn supports_snapshot_reuse(&self) -> bool {
        true
    }

    fn supports_padded_prefill(&self) -> bool {
        false // Hybrid SSM model: padding tokens corrupt Mamba recurrent state
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        // The family stop table lives in the shared spec crate (#4190).
        mlxcel_model_spec::stop_tokens::canonical_stop_ids("nemotron_h")
    }
}

#[path = "nemotron_h_mtp_block_verify.rs"]
mod mtp_block_verify;
#[path = "nemotron_h_mtp_hooks.rs"]
mod mtp_hooks;
#[path = "nemotron_h_mtp_probe.rs"]
mod mtp_probe;
pub(crate) use mtp_hooks::NemotronSpeculativeCapture;

#[cfg(test)]
#[path = "nemotron_h_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "nemotron_h_cascade3_tests.rs"]
mod cascade3_tests;

#[cfg(test)]
#[path = "nemotron_h_mtp_verify_survey_tests.rs"]
mod mtp_verify_survey_tests;

#[cfg(test)]
#[path = "nemotron_h_mtp_block_verify_tests.rs"]
mod mtp_block_verify_tests;
