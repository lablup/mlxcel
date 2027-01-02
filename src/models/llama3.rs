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

//! Llama 3.1 model implementation using mlxcel-core
//!
//! This implements the standard Llama architecture for dense models
//! like Llama 3.1 8B Instruct.

use mlxcel_core::cache::{BatchedAttentionMetadata, SequenceId};
use mlxcel_core::generate::{BatchedDecodeKind, LanguageModel, RowSelection, select_rows};
use mlxcel_core::layers::{FusedQKVLinear, KVCache, RMSNorm, UnifiedEmbedding, UnifiedLinear};
use mlxcel_core::row_invariant::linear_whole_block as row_linear;
use mlxcel_core::utils::{pipeline_hint, slice_axis};
use mlxcel_core::weights::WeightMap;
use mlxcel_core::{MlxArray, UniquePtr};
use serde::Deserialize;
use std::path::Path;

use crate::models::projection_shapes::check_swiglu_shapes;
use crate::models::rope_utils::{Llama4QueryScale, RopeScalingKind};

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

    #[serde(default)]
    pub attention_bias: bool,

    #[serde(default)]
    pub mlp_bias: bool,

    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,

    #[serde(default)]
    pub rope_scaling: Option<RopeScaling>,

    /// Training context length, YaRN's fallback original context when neither
    /// `--yarn-orig-ctx` nor the block names one (#1472). Not read anywhere
    /// else on this path.
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,

    #[serde(default)]
    pub quantization: Option<Quantization>,

    /// ModelOpt metadata for NVFP4 checkpoints without an MLX quantization block.
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,

    #[serde(default)]
    pub tie_word_embeddings: bool,

    /// `config.json`'s `eos_token_id`, a single id or a list (#2715).
    ///
    /// Read so [`Llama3Model`] reports the checkpoint's own end-of-sequence
    /// ids instead of assuming the Llama 3 vocabulary: MiniCPM-2B in llama
    /// format (`vocab_size` 122753, `eos_token_id` 2) loads through this
    /// struct too. See [`Self::eos_token_ids`] for how the ids are resolved.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenId>,

    /// Rotate interleaved channel pairs `(2i, 2i+1)` instead of the split-half
    /// pairs `(i, i + dims/2)`.
    ///
    /// Deserialized from `config.json`, defaulting to `false`. This mirrors the
    /// reference implementation in
    /// [`mlx_lm/models/llama.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/llama.py),
    /// whose `ModelArgs` declares `rope_traditional: bool = False` and passes it
    /// straight into `initialize_rope`, so a checkpoint that declares the key
    /// now decodes here the way it decodes upstream instead of being silently
    /// rotated with the other convention.
    ///
    /// The default carries every existing checkpoint unchanged: no
    /// `mlx-community` Llama, Qwen2 or Qwen2.5 checkpoint declares the key, so
    /// they all keep the split-half rotation they load with today.
    ///
    /// A loader may still set the flag programmatically for a family whose
    /// upstream definition fixes the convention in code rather than in the
    /// config. That is what [`crate::models::helium`] does (upstream builds
    /// `nn.RoPE(head_dim, traditional=True, base=rope_theta)` and its
    /// `config.json` carries no `rope_traditional` key at all), which is why
    /// deserializing the key does not make `helium::ModelArgs::to_llama3_args`
    /// redundant.
    ///
    /// An explicit `null` parses as `false` rather than as an error. Until
    /// #931 this field was `#[serde(skip)]`, which ignored whatever the key
    /// held, so a config carrying `"rope_traditional": null` loaded fine;
    /// tolerating it keeps such a config loading instead of turning a
    /// previously-ignored key into a load failure. It also matches the
    /// reference, where a `None` is falsy and selects the split-half rotation.
    ///
    /// See [`Attention::forward`] for why setting this also disables the two
    /// fused RoPE fast paths.
    #[serde(default, deserialize_with = "deserialize_rope_traditional")]
    pub rope_traditional: bool,

    /// The checkpoint these args were read from, when the loader knows it.
    ///
    /// Not a `config.json` key: `#[serde(skip)]`, filled in by a loader that has
    /// the model directory in hand (see [`Self::set_checkpoint_label`]). It
    /// exists because `model_type` is the wrong thing to label a diagnostic
    /// with on two counts. It names the *architecture*, which is often not the
    /// checkpoint an operator would recognise (`models/internvl3-1b` parses its
    /// `text_config` into these args, so its `model_type` is `qwen2`), and it
    /// collides: two different `qwen2` checkpoints are one key to a warning
    /// deduplicated per model, so the second would degrade in silence.
    ///
    /// Nothing about inference reads this. It is diagnostics only.
    #[serde(skip)]
    pub checkpoint_label: Option<String>,
}

mlxcel_core::impl_rope_lifting_deserialize!(ModelArgs);

/// `config.json`'s `eos_token_id`, which may be a single int or a list of
/// ints. Same shape as `helium::TokenIdField`; serde fails the whole config
/// when one field does not match its declared type, so both forms have to be
/// accepted.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    Single(i32),
    Multiple(Vec<i32>),
}

impl EosTokenId {
    fn ids(&self) -> &[i32] {
        match self {
            Self::Single(id) => std::slice::from_ref(id),
            Self::Multiple(ids) => ids,
        }
    }
}

/// The Llama 3.x vocabulary size. Only a checkpoint with exactly this
/// vocabulary gets the Llama 3 end-of-sequence ids appended in
/// [`ModelArgs::eos_token_ids`].
const LLAMA3_VOCAB_SIZE: usize = 128_256;

/// Llama 3.x `<|end_of_text|>` and `<|eot_id|>`.
const LLAMA3_EOS_TOKEN_IDS: [i32; 2] = [128_001, 128_009];

/// Parse `rope_traditional`, mapping an explicit JSON `null` to `false`.
///
/// See [`ModelArgs::rope_traditional`] for why this one field tolerates `null`
/// where a plain `bool` would reject it.
fn deserialize_rope_traditional<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<bool>::deserialize(deserializer)?.unwrap_or(false))
}

/// The parsed `rope_scaling` block.
///
/// This used to be a local struct whose scheme field was `#[serde(rename =
/// "type")]`, which is not the spelling any Llama 3.x config uses: they all
/// write `rope_type`, so the field was `None` on every checkpoint the block was
/// meant to describe, and nothing read the rest of it either. It is now the
/// shared reader in [`crate::models::rope_utils`], which accepts both spellings
/// and tolerates a config carrying both. The alias keeps the name that
/// [`crate::models::qwen2`] re-exports.
pub use crate::models::rope_utils::RopeScalingSpec as RopeScaling;

#[derive(Debug, Clone, Deserialize)]
pub struct Quantization {
    pub group_size: i32,
    pub bits: i32,
}

fn default_rope_theta() -> f32 {
    10000.0
}

impl ModelArgs {
    /// The end-of-sequence ids [`Llama3Model`] reports (#2715).
    ///
    /// The ids `config.json` declares, de-duplicated and in order. For the
    /// Llama 3.x vocabulary (`vocab_size` 128256) whichever of 128001
    /// (`<|end_of_text|>`) and 128009 (`<|eot_id|>`) is missing is appended,
    /// so Llama 3 checkpoints stop exactly as they did when these two ids were
    /// hard-coded. Any other vocabulary gets only the declared ids, which may
    /// be none: 128001 is an ordinary token in larger non-Llama vocabularies,
    /// so inventing it there would end generation on a regular token (the
    /// hazard documented on `nemotron_nas::NemotronNASConfig`).
    pub fn eos_token_ids(&self) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        let declared = self.eos_token_id.as_ref().map_or(&[][..], EosTokenId::ids);
        let llama3_defaults: &[i32] = if self.vocab_size == LLAMA3_VOCAB_SIZE {
            &LLAMA3_EOS_TOKEN_IDS
        } else {
            &[]
        };
        for &id in declared.iter().chain(llama3_defaults) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
        ids
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn group_size(&self) -> i32 {
        self.quantization
            .as_ref()
            .map(|q| q.group_size)
            .or_else(|| {
                crate::models::sanitize::modelopt_nvfp4_group_size(
                    self.quantization_config.as_ref(),
                )
            })
            .unwrap_or(64)
    }

    pub fn bits(&self) -> i32 {
        self.quantization.as_ref().map(|q| q.bits).unwrap_or(4)
    }

    /// Record the checkpoint directory these args were read from.
    ///
    /// Call it wherever a loader parses a `config.json` (or a nested
    /// `text_config`) with the model directory in hand. It labels the
    /// `rope_scaling` diagnostics and nothing else; see
    /// [`Self::checkpoint_label`] for why the architecture name is not enough.
    pub fn set_checkpoint_label(&mut self, model_dir: &Path) {
        self.checkpoint_label = model_dir
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .filter(|name| !name.is_empty());
    }

    /// What a diagnostic should call this model.
    ///
    /// The checkpoint when a loader recorded one, the architecture otherwise.
    pub fn model_label(&self) -> &str {
        self.checkpoint_label.as_deref().unwrap_or(&self.model_type)
    }

    /// Resolve `rope_scaling` into the frequency table this checkpoint asks for.
    ///
    /// Computed once per model, not once per layer: the `llama3` table is a
    /// `powf` loop over `head_dim / 2` entries, and every decoder layer of a
    /// given model rotates with the same one. [`Llama3Model::from_weights`]
    /// calls this and hands each block a
    /// [`crate::models::rope_utils::RopeScalingKind::duplicate`].
    ///
    /// An unimplemented scheme warns and keeps the unscaled table rather than
    /// failing the load; see
    /// [`crate::models::rope_utils::RopeScalingKind::resolve`] for why a load
    /// error could not ship.
    pub fn rope_scaling_kind(&self) -> RopeScalingKind {
        RopeScalingKind::resolve(
            self.rope_scaling.as_ref(),
            self.head_dim(),
            self.rope_theta,
            self.max_position_embeddings.map(|n| n as f32),
            self.model_label(),
        )
    }
}

/// Opts a quantized prefill into `fused_causal_prefill_attention`. Read by the
/// gate in [`Attention::forward`].
pub(crate) const FUSED_CAUSAL_PREFILL_ENV: &str = "MLXCEL_ENABLE_FUSED_CAUSAL_PREFILL_ATTENTION";

/// Opts a quantized projection into `fused_qkv_project_split_rope`. Read inside
/// [`FusedQKVLinear::forward_split_rope`], not here.
pub(crate) const FUSED_QKV_SPLIT_ROPE_ENV: &str = "MLXCEL_ENABLE_FUSED_QKV_SPLIT_ROPE";

/// Opts the dense decode path into `forward_fused_rope_append`. Read inside
/// [`FusedQKVLinear::forward_fused_rope_append`], through
/// `mlxcel_core::layers::fused_rope_append_enabled`.
pub(crate) const FUSED_ROPE_APPEND_ENV: &str = "MLXCEL_FUSED_ROPE_APPEND";

/// Every environment variable that opts a checkpoint into a fused RoPE
/// launcher, in the order [`report_fused_rope_bypass_once`] narrows them.
///
/// The first two hardcode the split-half rotation and a unit position scale
/// inside C++ and take no flag, so `rope_traditional`, a position scale and a
/// frequency table each route around them. The third takes `traditional` and
/// the scale as real parameters, so only a frequency table routes around it,
/// which is why it is last rather than interleaved. Listing them once keeps the
/// gates in [`Attention::forward`], the notice in [`Attention::from_weights`]
/// and the tests reading the same set.
pub(crate) const FUSED_ROPE_ENV_VARS: [&str; 3] = [
    FUSED_CAUSAL_PREFILL_ENV,
    FUSED_QKV_SPLIT_ROPE_ENV,
    FUSED_ROPE_APPEND_ENV,
];

/// How many of [`FUSED_ROPE_ENV_VARS`] a bypass reason takes out.
///
/// `rope_traditional` and a position scale take the first two; a frequency
/// table takes all three.
const FUSED_ROPE_ENV_VARS_WITHOUT_TABLE_SUPPORT: usize = 2;

/// Whether a fused-RoPE variable is actually asking for its launcher.
///
/// The first two are presence-enabled, so `is_ok()` is the whole test.
/// `MLXCEL_FUSED_ROPE_APPEND` is tri-state (`0` disables, `1` enables, unset
/// takes the compiled-in default), so it counts only when it holds an explicit
/// truthy value: presence would report a lost kernel to someone who set it to
/// `0` precisely to not use one, and asking the gate would report one to every
/// Llama 3.1 run on a `rocm` build, where the default is on (#2145) and the
/// user never asked for anything.
fn fused_rope_launcher_requested(name: &str) -> bool {
    if name == FUSED_ROPE_APPEND_ENV {
        fused_rope_append_explicitly_requested(std::env::var(name).ok().as_deref())
    } else {
        std::env::var(name).is_ok()
    }
}

/// Pure decision behind the `MLXCEL_FUSED_ROPE_APPEND` arm of
/// [`fused_rope_launcher_requested`]: only an explicit truthy value counts.
/// Unset and unrecognised values take the compiled-in default, which is not a
/// request.
pub(crate) fn fused_rope_append_explicitly_requested(value: Option<&str>) -> bool {
    mlxcel_core::layers::fused_flag_explicit_value(value) == Some(true)
}

/// Print, at most once per process, that a checkpoint has been routed around a
/// fused RoPE launcher that an environment variable asked for.
///
/// Two properties trigger a bypass and both are named in `reasons`:
///
/// - `rope_traditional` or a `rope_scaling` position scale, because
///   `fused_causal_prefill_attention` and `fused_qkv_project_split_rope`
///   hardcode the split-half rotation and a unit scale inside C++ and take no
///   flag for either;
/// - a `rope_scaling` frequency table, because all three launchers derive their
///   frequencies from `rope_base` and none has a parameter that could receive a
///   precomputed table.
///
/// The two are reported against different variable sets, which is what
/// `bypasses_rope_append` selects: `forward_fused_rope_append` takes
/// `traditional` and the position scale as real parameters, so naming it in the
/// first case would report a kernel that was never lost.
///
/// Correctness does not depend on this: [`Attention::forward`] bypasses the
/// launchers regardless. What it buys is that the fallback is reported rather
/// than silent, which is the one real cost the bypass carries. The notice fires
/// only when a bypass reason holds *and* a variable explicitly asked for a fused
/// path, so a user who never sets the variables never sees it, including on a
/// `rocm` build where `MLXCEL_FUSED_ROPE_APPEND` defaults to on.
///
/// `eprintln!` rather than `tracing::warn!` on purpose: only the server installs
/// a `tracing` subscriber, so a `warn!` here is a no-op in the `mlxcel` CLI,
/// which is where this is most likely to be read.
fn report_fused_rope_bypass_once(reasons: &[&str], bypasses_rope_append: bool) {
    static NOTICE: std::sync::Once = std::sync::Once::new();

    if reasons.is_empty() {
        return;
    }

    let candidates = if bypasses_rope_append {
        &FUSED_ROPE_ENV_VARS[..]
    } else {
        &FUSED_ROPE_ENV_VARS[..FUSED_ROPE_ENV_VARS_WITHOUT_TABLE_SUPPORT]
    };
    let requested: Vec<&str> = candidates
        .iter()
        .copied()
        .filter(|name| fused_rope_launcher_requested(name))
        .collect();
    if requested.is_empty() {
        return;
    }

    NOTICE.call_once(|| {
        crate::cli_notice!(
            "note: this checkpoint sets {}, so the fused RoPE fast path(s) requested by {} are \
             bypassed. Those launchers build their rotary frequencies from a plain `rope_theta` \
             inside C++ and have no parameter for a precomputed frequency table; the two \
             quantized-projection launchers additionally hardcode the split-half rotation and a \
             unit position scale. Using one anyway would silently mis-rotate attention. The graph \
             path is used instead; it applies the correct rotation and costs a handful of extra \
             FFI calls per layer, not GPU work.",
            reasons.join(" and "),
            requested.join(" and ")
        );
    });
}

// Attention.
/// The row-invariant scope of one single-sequence forward over `input_ids
/// [B, L]` (or `input_embeddings [B, L, D]`), when `MLXCEL_MLA_ROW_INVARIANT`
/// is on (#3421): a token-only verify block then equals the decode steps it
/// stands for, as on the DeepSeek V3 family. `None`, and nothing changes,
/// when the variable is unset.
///
/// Used by: [`Llama3Model`] and `models::arcee::ArceeModel`.
pub(crate) fn verify_scope(
    input_ids: &MlxArray,
    input_embeddings: Option<&MlxArray>,
    mask: Option<&MlxArray>,
) -> Option<mlxcel_core::row_invariant::Scope> {
    let shape = mlxcel_core::array_shape(input_embeddings.unwrap_or(input_ids));
    crate::models::mla_batched::row_invariant_scope(&shape, mask.is_some())
}

pub struct Attention {
    /// Fused QKV projection: Q, K, V weights concatenated along output dim.
    /// Replaces separate q_proj, k_proj, v_proj for better NA utilization.
    pub qkv_proj: FusedQKVLinear,
    pub o_proj: UnifiedLinear,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub scale: f32,
    pub rope_dims: i32,
    pub rope_base: f32,
    /// See [`ModelArgs::rope_traditional`]. `false` unless the checkpoint's
    /// `config.json` declares the key or a loader sets it programmatically, so
    /// every family that used this attention before Helium keeps its graph.
    pub rope_traditional: bool,
    /// Position scale handed to `fast_rope`. `1.0` for every checkpoint except
    /// a `rope_scaling` block of type `linear`, where it is `1 / factor`.
    pub rope_scale: f32,
    /// The precomputed frequency table for a `rope_scaling` block that needs
    /// one, type `llama3` (#1355) or `yarn` (#1472).
    ///
    /// `None` restores the plain `base^(2i/d)` frequencies MLX derives from
    /// [`Self::rope_base`], which is what every checkpoint on this path used
    /// before the block was read. When it is `Some`, `rope_base` is unused: MLX
    /// takes either a base or a table, never both.
    pub rope_freqs: Option<UniquePtr<MlxArray>>,
    /// YaRN attention-magnitude multiplier applied to Q and K before the
    /// rotation (#1472). `1.0` (a skipped multiply, so the pre-YaRN graph is
    /// byte-identical) for every scheme but `yarn`.
    pub rope_mscale: f32,
    /// The Llama 4 per-position query scale (#4358), set only when the rope
    /// block declares a nonzero `llama_4_scaling_beta`: the `ministral3`
    /// decoder of the Mistral 3 VLM. `None` leaves the graph as it was.
    pub query_scale: Option<Llama4QueryScale>,
}

impl Attention {
    /// Whether the two fused RoPE launchers that build their own frequencies
    /// from `rope_base` can serve this checkpoint.
    ///
    /// `fused_causal_prefill_attention` and
    /// [`FusedQKVLinear::forward_split_rope`] both apply RoPE inside a C++
    /// launcher that takes `rope_base` and hardcodes `traditional = false`.
    /// Neither takes a rotation flag, a position scale or a frequency table, so
    /// those three properties that can move this model off the plain table route
    /// it to the graph path instead. See [`Self::forward`] for why the bypass is
    /// the right call rather than extending the bridge. A query scale (#4358)
    /// routes there too: the first launcher attends before Rust sees Q.
    ///
    /// The third launcher, `forward_fused_rope_append`, is gated separately: it
    /// takes `traditional` and `rope_scale` as real parameters, so only a
    /// frequency table routes around it.
    fn fused_rope_launchers_usable(&self) -> bool {
        !self.rope_traditional
            && self.rope_freqs.is_none()
            && self.rope_scale == 1.0
            && self.query_scale.is_none()
    }

    /// Apply [`Self::query_scale`] to rotated queries; row `i` starts at
    /// `offsets[i]`, and one offset serves every row.
    fn scale_queries(&self, q: UniquePtr<MlxArray>, offsets: &[i32]) -> UniquePtr<MlxArray> {
        match self.query_scale.and_then(|scale| scale.apply(&q, offsets)) {
            Some(scaled) => scaled,
            None => q,
        }
    }

    /// Rotate Q and K on the graph path.
    ///
    /// One place decides between `fast_rope` and `fast_rope_with_freqs` so the
    /// two calls cannot drift apart. MLX takes a base or a frequency table,
    /// never both, which is why the table branch drops `rope_base`.
    fn apply_rope(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offset: i32,
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.rope_freqs.as_ref() {
            Some(freqs) => {
                // YaRN magnitude correction (#1472): Q and K are scaled by
                // `rope_mscale` before the rotation so attention scores carry
                // mscale^2, matching upstream YarnRoPE. At 1.0 the multiply is
                // skipped and the llama3-table graph is byte-identical.
                let (q_scaled, k_scaled);
                let (q, k): (&MlxArray, &MlxArray) = if self.rope_mscale != 1.0 {
                    q_scaled = mlxcel_core::multiply_scalar(q, self.rope_mscale);
                    k_scaled = mlxcel_core::multiply_scalar(k, self.rope_mscale);
                    (&q_scaled, &k_scaled)
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_with_freqs(
                        q,
                        self.rope_dims,
                        self.rope_traditional,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_with_freqs(
                        k,
                        self.rope_dims,
                        self.rope_traditional,
                        self.rope_scale,
                        offset,
                        freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    self.rope_scale,
                    offset,
                ),
                mlxcel_core::fast_rope(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    self.rope_scale,
                    offset,
                ),
            ),
        }
    }

    /// Rotate Q and K on the batched decode / batched prefill path.
    ///
    /// The batched and single-sequence routes must select the same table from
    /// the same fields, or a sequence would decode differently depending on
    /// whether it was scheduled alone or in a batch. That is the same argument
    /// the rotation convention already carries here, now extended to the
    /// frequency table and the position scale.
    fn apply_rope_batched(
        &self,
        q: &MlxArray,
        k: &MlxArray,
        offsets: &[i32],
    ) -> (UniquePtr<MlxArray>, UniquePtr<MlxArray>) {
        match self.rope_freqs.as_ref() {
            Some(freqs) => {
                // Same YaRN magnitude correction as `apply_rope` (#1472); the
                // two routes must scale identically or a sequence would decode
                // differently depending on how it was scheduled.
                let (q_scaled, k_scaled);
                let (q, k): (&MlxArray, &MlxArray) = if self.rope_mscale != 1.0 {
                    q_scaled = mlxcel_core::multiply_scalar(q, self.rope_mscale);
                    k_scaled = mlxcel_core::multiply_scalar(k, self.rope_mscale);
                    (&q_scaled, &k_scaled)
                } else {
                    (q, k)
                };
                (
                    mlxcel_core::fast_rope_batched_with_freqs(
                        q,
                        self.rope_dims,
                        self.rope_traditional,
                        self.rope_scale,
                        offsets,
                        freqs,
                    ),
                    mlxcel_core::fast_rope_batched_with_freqs(
                        k,
                        self.rope_dims,
                        self.rope_traditional,
                        self.rope_scale,
                        offsets,
                        freqs,
                    ),
                )
            }
            None => (
                mlxcel_core::fast_rope_batched(
                    q,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    self.rope_scale,
                    offsets,
                ),
                mlxcel_core::fast_rope_batched(
                    k,
                    self.rope_dims,
                    self.rope_traditional,
                    self.rope_base,
                    self.rope_scale,
                    offsets,
                ),
            ),
        }
    }

    /// Dense attention with RoPE.
    ///
    /// Used by: Llama (`llama` / `mistral` checkpoints), Qwen2 / Qwen2.5 (which
    /// re-export this attention), Helium (which reuses it with
    /// `rope_traditional` set), the Llama-3.2-Vision (`mllama`) text decoder's
    /// self-attention layers, every VLM whose text backbone is `Llama3Model` or
    /// `Qwen2Model` (Pixtral, LLaVA, SmolVLM / Idefics3, Idefics2, InternVL,
    /// FastVLM, LocateAnything, dots.ocr), the `llama` and `mistral` pipeline
    /// stage executors, and the tensor-parallel Llama runtime.
    ///
    /// # Traditional RoPE and the fused fast paths
    ///
    /// Four code paths below can rotate Q and K, and all four must agree on the
    /// rotation convention and the frequency table, or the model decodes a
    /// different graph depending on an environment variable and on whether the
    /// checkpoint is quantized:
    ///
    /// 1. `fused_causal_prefill_attention` (quantized prefill, opt-in through
    ///    `MLXCEL_ENABLE_FUSED_CAUSAL_PREFILL_ATTENTION`),
    /// 2. [`FusedQKVLinear::forward_split_rope`] (quantized projection, opt-in
    ///    through `MLXCEL_ENABLE_FUSED_QKV_SPLIT_ROPE`),
    /// 3. [`FusedQKVLinear::forward_fused_rope_append`] (dense decode, opt-in
    ///    through `MLXCEL_FUSED_ROPE_APPEND` on Metal and CUDA, on by default
    ///    in a `rocm` build),
    /// 4. the graph fallback, which goes through [`Self::apply_rope`] and so
    ///    calls `fast_rope_with_freqs` when a table is present and `fast_rope`
    ///    otherwise.
    ///
    /// Only the fourth can express everything. The first two apply RoPE inside a
    /// C++ launcher that hardcodes `traditional = false` and a unit position
    /// scale (`mlx_cxx_bridge.cpp`, `fused_causal_prefill_attention` and
    /// `fused_qkv_project_split_rope`), and neither takes a flag, so there is no
    /// way to ask them for the interleaved rotation. Routing a traditional-RoPE
    /// model through either one applies the wrong rotation to correctly shaped
    /// tensors: nothing throws, the KV cache is the right shape, and the model
    /// emits fluent text out of a mis-rotated attention.
    ///
    /// The first two are therefore gated on
    /// [`Self::fused_rope_launchers_usable`], which is four conditions rather
    /// than one: `!rope_traditional`, no `rope_scaling` frequency table, a
    /// position scale of exactly `1.0`, and no query scale. The third launcher takes `traditional`
    /// and the scale as real parameters, so it is gated more narrowly, on the
    /// frequency table alone, which is the one thing it has no parameter for.
    ///
    /// ## Why the bypass stays, now that the flag is config-driven (#931)
    ///
    /// #930 introduced the bypass for a single family whose flag was fixed at
    /// load time and called extending the cxx bridge the better long-term fix.
    /// Deserializing the key (#931) makes the flag reachable from any Llama,
    /// Qwen2 or Qwen2.5 `config.json`, which is the point at which that call had
    /// to be re-made rather than inherited. The bypass stays, for reasons that
    /// are about what the launchers actually are:
    ///
    /// - Neither launcher is a fused kernel. Read the two C++ bodies: each is a
    ///   `quantized_matmul`, three `slice`s, `reshape`, `transpose` and
    ///   `fast::rope`, which is the same MLX graph the Rust fallback builds op
    ///   for op. What they save is roughly eleven cxx crossings per layer per
    ///   forward, not GPU work. So the "silent performance cliff" a bypass would
    ///   open is FFI call overhead, not throughput, and it is invisible next to
    ///   the quantized matmuls on either side of it.
    /// - Both are opt-in behind an environment variable and off by default, so
    ///   no configuration shipped today loses anything.
    /// - The flag would have to be threaded through a signature shared with
    ///   `fused_qkv_project_and_rope` and `fused_qkv_project_split_norm_rope`,
    ///   which hardcode the same constant and serve other families. Changing two
    ///   of the four leaves an inconsistent surface; changing all four adds a
    ///   parameter that is `false` at every call site in the tree and puts
    ///   families that are not part of this fix into the blast radius.
    /// - It could not be validated where it matters. No checkpoint in existence
    ///   pairs `rope_traditional` with the quantized Llama path, so an extended
    ///   bridge would ship on synthetic evidence, while the bypass is provable
    ///   from the launcher's own behavior (see
    ///   `the_fused_qkv_rope_launcher_cannot_express_traditional_rope` in
    ///   `helium_tests.rs`, which pins exactly that).
    ///
    /// What the bypass was missing was observability, and that is fixed rather
    /// than argued away: [`Attention::from_weights`] prints a one-time notice on
    /// stderr when a checkpoint that carries any bypass property (a traditional
    /// rotation, a `rope_scaling` position scale, or a `rope_scaling` frequency
    /// table) is loaded while an environment variable asked for a launcher that
    /// property routes around. The fallback is then a reported decision instead
    /// of a silent one. Revisit this if any launcher is ever promoted to
    /// default-on, or if any grows a genuine kernel behind it; both are
    /// conditions the notice makes visible.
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

        // Inside a row-invariant scope (`MLXCEL_MLA_ROW_INVARIANT=1`, #3421)
        // every step takes the composed graph below, whose projections are
        // row-invariant there; the fused launchers form their own products.
        let row_invariant = mlxcel_core::row_invariant::active();

        if l > 1
            && !row_invariant
            && mask.is_none()
            && cache.is_empty()
            && self.fused_rope_launchers_usable()
            && std::env::var(FUSED_CAUSAL_PREFILL_ENV).is_ok()
            && let (Some(qkv_weight), Some(o_weight)) = (
                self.qkv_proj.fused_quantized_weight(),
                self.o_proj.as_quantized_weight(),
            )
        {
            let mut output = UniquePtr::null();
            let mut k = UniquePtr::null();
            let mut v = UniquePtr::null();
            unsafe {
                mlxcel_core::fused_causal_prefill_attention(
                    x,
                    &qkv_weight.weight,
                    &qkv_weight.scales,
                    qkv_weight.biases_ptr(),
                    &o_weight.weight,
                    &o_weight.scales,
                    o_weight.biases_ptr(),
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rope_dims,
                    self.rope_base,
                    self.scale,
                    qkv_weight.group_size,
                    qkv_weight.bits,
                    &qkv_weight.mode,
                    &mut output,
                    &mut k,
                    &mut v,
                );
            }
            cache.update(k, v);
            return output;
        }

        let fused_split_rope = if self.fused_rope_launchers_usable() && !row_invariant {
            self.qkv_proj
                .forward_split_rope(x, self.rope_dims, self.rope_base, offset)
        } else {
            // The fused launcher hardcodes `traditional = false` and derives its
            // frequencies from `rope_base`; see the method doc comment. Skipping
            // it is what keeps the rotation correct.
            None
        };

        // Fused q/k RoPE + KV-append-layout kernel (#905). Unlike
        // `forward_split_rope` above, this one takes `traditional` as a real
        // parameter, so traditional-RoPE checkpoints reach it too. It emits
        // K/V in the dense `KVCache` slab layout `[B, Hkv, L, D]`, which is
        // what `cache.attend` below appends on both storages (dense
        // `update_and_fetch`, and the pool-backed `write_paged`, which takes
        // the same order); the paged-pool layout the kernel also supports
        // belongs to the batched paged decode path (#899) and is deliberately
        // not wired here. `MLXCEL_FUSED_ROPE_APPEND=0` falls back to the
        // reshape / transpose / `fast_rope` graph below.
        let fused_rope_append =
            if fused_split_rope.is_some() || self.rope_freqs.is_some() || row_invariant {
                // A `rope_scaling` table has no route into this kernel either: it
                // takes `rope_base` and builds its own frequencies in Metal.
                None
            } else {
                self.qkv_proj.forward_fused_rope_append(
                    x,
                    self.rope_dims,
                    self.rope_base,
                    self.rope_scale,
                    self.rope_traditional,
                    offset,
                    mlxcel_core::layers::FusedRopeDestLayout::DenseSlab,
                )
            };

        let (q, k, v) = if let Some((q, k, v)) = fused_split_rope {
            (q, k, v)
        } else if let Some((q, k, v)) = fused_rope_append {
            (q, k, v)
        } else {
            // Fallback for non-quantized weights: preserve the existing Rust path.
            let (q, k, v) = self.qkv_proj.forward(x);

            // Reshape to [batch, seq_len, n_heads, head_dim]
            let q = mlxcel_core::reshape(&q, &[b, l, self.num_heads, self.head_dim]);
            let k = mlxcel_core::reshape(&k, &[b, l, self.num_kv_heads, self.head_dim]);
            let v = mlxcel_core::reshape(&v, &[b, l, self.num_kv_heads, self.head_dim]);

            // Transpose to [batch, n_heads, seq_len, head_dim]
            let q = mlxcel_core::transpose_axes(&q, &[0, 2, 1, 3]);
            let k = mlxcel_core::transpose_axes(&k, &[0, 2, 1, 3]);
            let v = mlxcel_core::transpose_axes(&v, &[0, 2, 1, 3]);

            let (q, k) = self.apply_rope(&q, &k, offset);
            (q, k, v)
        };
        let q = self.scale_queries(q, &[offset]);

        // Attention dispatch is a property of the cache (#2171, ADR 0008): the
        // cache appends this step's K/V and picks the kernel from the storage
        // behind it (the pooled paged entry at a single unmasked token, the
        // Turbo dequant-first variants, or fused SDPA). Prefill (l > 1) and
        // masked steps never take the paged single-token kernel.
        //
        // A verify block in the row-invariant scope (#3421) appends and attends
        // one row at a time, as the decode steps it stands for do: a block
        // query count takes another SDPA kernel than one query.
        let attn_out =
            if b == 1 && l > 1 && mask.is_none() && mlxcel_core::row_invariant::in_verify_block() {
                let rows: Vec<UniquePtr<MlxArray>> = (0..l)
                    .map(|r| {
                        cache.attend(
                            &slice_axis(&q, 2, r, r + 1),
                            slice_axis(&k, 2, r, r + 1),
                            slice_axis(&v, 2, r, r + 1),
                            self.scale,
                            None,
                        )
                    })
                    .collect();
                let refs: Vec<&MlxArray> = rows.iter().map(|row| &**row).collect();
                mlxcel_core::concatenate_many(&refs, 2)
            } else {
                cache.attend(&q, k, v, self.scale, mask)
            };

        // Transpose back and reshape
        let attn_out = mlxcel_core::transpose_axes(&attn_out, &[0, 2, 1, 3]);
        let attn_out = mlxcel_core::reshape(&attn_out, &[b, l, self.num_heads * self.head_dim]);

        // Output projection
        row_linear(&self.o_proj, &attn_out)
    }

    /// Build the dense attention block from a checkpoint.
    ///
    /// Resolves `rope_scaling` on its own, so every caller gets the checkpoint's
    /// frequency table whether or not it knows the block exists. Use
    /// [`Self::from_weights_with_rope`] when building many blocks of one model,
    /// which is what [`Llama3Model::from_weights`] does so the table is computed
    /// once rather than once per layer.
    ///
    /// `rope_traditional` is carried over from [`ModelArgs`], where it is
    /// deserialized from `config.json` with a default of `false` and may also be
    /// set programmatically by a loader whose family fixes the convention in
    /// code (Helium). This is also where the one-time fused-path notice is
    /// emitted, because it is the only place that sees the flag off the hot
    /// path; [`Attention::forward`] explains what it reports and why.
    ///
    /// Used by: Llama (`llama` / `mistral` checkpoints), Qwen2 / Qwen2.5 (which
    /// re-export this attention), Helium (which reuses it with
    /// `rope_traditional` set), the Llama-3.2-Vision (`mllama`) text decoder's
    /// self-attention layers, every VLM whose text backbone is `Llama3Model` or
    /// `Qwen2Model` (Pixtral, LLaVA, SmolVLM / Idefics3, Idefics2, InternVL,
    /// FastVLM, LocateAnything, dots.ocr), the `llama` and `mistral` pipeline
    /// stage executors, and the tensor-parallel Llama runtime.
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::from_weights_with_rope(weights, args, prefix, &args.rope_scaling_kind())
    }

    /// [`Self::from_weights`] with an already-resolved frequency table.
    ///
    /// `rope` is [`RopeScalingKind::duplicate`]d into this block, so one model's
    /// worth of layers shares a single computation of the table.
    ///
    /// Returns an error when a supplied table does not match `args.head_dim()`.
    /// The signature does not tie the two together, and MLX turns the mismatch
    /// into an uncatchable C++ throw at the first generated token rather than
    /// into a load failure, so it is checked below.
    pub fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let head_dim = args.head_dim() as i32;
        let num_heads = args.num_attention_heads as i32;
        let num_kv_heads = args.num_kv_heads() as i32;

        let query_scale = Llama4QueryScale::resolve(args.rope_scaling.as_ref())
            .map_err(|err| format!("{prefix}: {err}"))?;
        let rope = rope.duplicate();
        let rope_scale = rope.scale();
        let rope_mscale = rope.attn_scale();
        let rope_freqs = match rope {
            RopeScalingKind::Llama3 { freqs } | RopeScalingKind::Yarn { freqs, .. } => Some(freqs),
            _ => None,
        };

        // MLX requires a supplied frequency table to be a 1D array of exactly
        // `dims / 2` entries and throws from C++ otherwise
        // (`mlx/fast.cpp`, `rope`). `fast_rope_with_freqs` is declared in the
        // cxx bridge returning a bare `UniquePtr<MlxArray>` rather than a
        // `Result`, so that throw would arrive as an uncatchable
        // `std::terminate` at the first generated token, not as a load error.
        // Nothing in this signature ties `rope` to `args` (the table is
        // resolved separately so one model's worth of layers can share it), so
        // the invariant is checked here rather than assumed. One FFI shape read
        // per layer at load.
        if let Some(freqs) = rope_freqs.as_ref() {
            let shape = mlxcel_core::array_shape(freqs);
            let expected = head_dim / 2;
            if shape.len() != 1 || shape[0] != expected {
                return Err(format!(
                    "{prefix}: rope_scaling frequency table has shape {shape:?}, but this block \
                     rotates {head_dim} dims and needs [{expected}]"
                ));
            }
        }

        let mut bypass_reasons: Vec<&str> = Vec::new();
        if args.rope_traditional {
            bypass_reasons.push("rope_traditional");
        }
        if rope_freqs.is_some() || rope_scale != 1.0 || query_scale.is_some() {
            bypass_reasons.push("a rope_scaling block");
        }
        report_fused_rope_bypass_once(&bypass_reasons, rope_freqs.is_some());

        // Fused QKV: concatenate q/k/v weights into one projection at load time
        let qkv_proj = FusedQKVLinear::from_weights_separate_with_width(
            weights,
            prefix,
            group_size,
            bits,
            num_heads,
            num_kv_heads,
            head_dim,
            args.hidden_size,
        )?;
        let o_proj = UnifiedLinear::from_weights_with_shape(
            weights,
            &format!("{}.o_proj", prefix),
            group_size,
            bits,
            args.num_attention_heads.saturating_mul(args.head_dim()),
            args.hidden_size,
        )?;

        Ok(Self {
            qkv_proj,
            o_proj,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_dims: head_dim,
            rope_base: crate::models::rope_overrides::resolve_base(args.rope_theta),
            rope_traditional: args.rope_traditional,
            rope_scale,
            rope_freqs,
            rope_mscale,
            query_scale,
        })
    }
}

// MLP (SwiGLU).
pub struct MLP {
    pub gate_proj: UnifiedLinear,
    pub up_proj: UnifiedLinear,
    pub down_proj: UnifiedLinear,
}

impl MLP {
    pub fn forward(&self, x: &MlxArray) -> UniquePtr<MlxArray> {
        // SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x))
        // Inside a row-invariant scope (#3421) the composed form below takes
        // the row-invariant products.
        if mlxcel_core::row_invariant::active() {
            let gate = row_linear(&self.gate_proj, x);
            let up = row_linear(&self.up_proj, x);
            let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
            return row_linear(&self.down_proj, &activated);
        }
        // Non-quantized path: fused compiled FP MLP (single compiled graph)
        if let Some(result) = mlxcel_core::layers::compiled_swiglu_mlp_fp16(
            x,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ) {
            return result;
        }

        // Quantized path: separate projections + compiled SwiGLU activation
        let gate = self.gate_proj.forward(x);
        let up = self.up_proj.forward(x);
        let activated = mlxcel_core::compiled_swiglu_activation(&gate, &up);
        self.down_proj.forward(&activated)
    }

    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::from_weights_with_widths(
            weights,
            args,
            prefix,
            args.hidden_size,
            args.intermediate_size,
        )
    }

    /// [`Self::from_weights`] for an MLP that takes `in_features` and is
    /// `intermediate_size` wide inside, instead of the decoder's widths. The
    /// output is always `args.hidden_size`.
    ///
    /// Used by: the Idefics2 connector
    pub(crate) fn from_weights_with_widths(
        weights: &WeightMap,
        args: &ModelArgs,
        prefix: &str,
        in_features: usize,
        intermediate_size: usize,
    ) -> Result<Self, String> {
        let group_size = args.group_size();
        let bits = args.bits();

        let gate_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.gate_proj", prefix),
            group_size,
            bits,
        )?;
        let up_proj =
            UnifiedLinear::from_weights(weights, &format!("{}.up_proj", prefix), group_size, bits)?;
        let down_proj = UnifiedLinear::from_weights(
            weights,
            &format!("{}.down_proj", prefix),
            group_size,
            bits,
        )?;

        check_swiglu_shapes(
            prefix,
            &gate_proj,
            &up_proj,
            &down_proj,
            in_features,
            intermediate_size,
            args.hidden_size,
        )?;

        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

// Transformer Block.
pub struct TransformerBlock {
    pub self_attn: Attention,
    pub mlp: MLP,
    pub input_layernorm: RMSNorm,
    pub post_attention_layernorm: RMSNorm,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &MlxArray,
        cache: &mut KVCache,
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Pre-norm attention
        let normed = self.input_layernorm.forward(x);
        let attn_out = self.self_attn.forward(&normed, cache, mask);

        // Residual join + pre-FFN norm in one dispatch (#905). `h` is the
        // residual stream carried to the second join; `normed` feeds the MLP.
        // `MLXCEL_FUSED_ADD_RMSNORM=0` restores the `add` + `fast_rms_norm`
        // pair this replaced.
        let (normed, h) =
            mlxcel_core::layers::fused_add_rms_norm(&self.post_attention_layernorm, &attn_out, x);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    /// Batched decode forward: batch norms + projections + FFN, per-sequence attention.
    ///
    /// `x` has shape `[B, T, hidden_dim]`, `caches[i]` is the KVCache for
    /// the i-th sequence. Returns `[B, T, hidden_dim]`.
    ///
    /// Used by: Llama3Model::forward_batched, NanbeigeModel::forward_batched_impl
    pub fn forward_batched(
        &self,
        x: &MlxArray,
        caches: &mut [&mut KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        // Batched pre-attention norm
        let normed = self.input_layernorm.forward(x);

        // Batched Q/K/V projection (fused single matmul)
        let (q, k, v) = self.self_attn.qkv_proj.forward(&normed);
        let seq_len = mlxcel_core::array_shape(&q)[1];
        let metadata = BatchedAttentionMetadata::uniform_kv_caches(caches, seq_len, 0)
            .expect("valid llama3 batched attention metadata");

        // Per-sequence attention still owns cache mutation, but positional
        // metadata and RoPE now stay on a batched path.
        let attn_concat = mlxcel_core::batched_decode::forward_split_attention(
            &self.self_attn,
            &q,
            &k,
            &v,
            caches,
            &metadata,
            mask,
        );

        // Batched output projection
        let attn_out = self.self_attn.o_proj.forward(&attn_concat);

        // Residual join + batched post-attention norm in one dispatch (#905).
        let (normed, h) =
            mlxcel_core::layers::fused_add_rms_norm(&self.post_attention_layernorm, &attn_out, x);
        let ff_out = self.mlp.forward(&normed);
        mlxcel_core::add(&h, &ff_out)
    }

    /// Build one decoder layer.
    ///
    /// Resolves `rope_scaling` per call. That is one `powf` loop over
    /// `head_dim / 2` entries, which is why the callers that build a single
    /// layer at a time (the `llama` and `mistral` pipeline stage executors, the
    /// `mllama` text decoder) can keep this entry point and still get the
    /// checkpoint's frequency table. [`Llama3Model::from_weights`] uses
    /// [`Self::from_weights_with_rope`] instead.
    pub fn from_weights(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
    ) -> Result<Self, String> {
        Self::from_weights_with_rope(weights, args, layer_idx, &args.rope_scaling_kind())
    }

    /// [`Self::from_weights`] with an already-resolved frequency table.
    pub fn from_weights_with_rope(
        weights: &WeightMap,
        args: &ModelArgs,
        layer_idx: usize,
        rope: &RopeScalingKind,
    ) -> Result<Self, String> {
        let prefix = format!("model.layers.{}", layer_idx);

        let self_attn = Attention::from_weights_with_rope(
            weights,
            args,
            &format!("{}.self_attn", prefix),
            rope,
        )?;
        let mlp = MLP::from_weights(weights, args, &format!("{}.mlp", prefix))?;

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

// Llama Model.
pub struct Llama3Model {
    pub embed_tokens: UnifiedEmbedding,
    pub layers: Vec<TransformerBlock>,
    pub norm: RMSNorm,
    pub lm_head: UnifiedLinear,
    /// What [`LanguageModel::eos_token_ids`] reports: [`ModelArgs::eos_token_ids`]
    /// at load, replaceable through [`Self::set_eos_token_ids`].
    eos_token_ids: Vec<i32>,
}

impl Llama3Model {
    /// Replace the end-of-sequence ids this model reports, as the loaders do
    /// for families whose ids come from sidecar files (`loading::special`).
    pub fn set_eos_token_ids(&mut self, ids: Vec<i32>) {
        self.eos_token_ids = ids;
    }

    /// Embeddings (or the caller's precomputed ones), every transformer layer
    /// and the final norm: the normalized hidden state `[B, L, hidden]` the LM
    /// head consumes.
    pub fn hidden_states(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.hidden_states_capturing(input_ids, input_embeddings, caches, mask, &[], &mut [])
    }

    /// [`Self::hidden_states`], also copying the residual stream after each
    /// layer named in `capture_layer_ids` into the matching slot of
    /// `captured` (before the final norm), for a DSpark drafter's `fc`
    /// projection (issue #3261).
    ///
    /// One body for both, so a speculative verify block and a generation
    /// step build the same graph: the capture keeps a handle to a value the
    /// forward computes anyway and changes nothing it computes. A layer id
    /// at or past the depth leaves its slot `None`.
    ///
    /// Used by: [`Self::hidden_states`], the DSpark speculative target
    /// (`models::dense_speculative`).
    pub(crate) fn hidden_states_capturing(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        capture_layer_ids: &[usize],
        captured: &mut [Option<UniquePtr<MlxArray>>],
    ) -> UniquePtr<MlxArray> {
        let _row_invariant = verify_scope(input_ids, input_embeddings, mask);
        // Use provided embeddings or compute from input_ids
        let mut h = if let Some(embeds) = input_embeddings {
            mlxcel_core::copy(embeds)
        } else {
            self.embed_tokens.forward(input_ids)
        };

        // Pass through transformer layers
        let n = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            h = layer.forward(&h, &mut caches[i], mask);
            // Recorded only under the block-versus-chain diagnostic (#3418).
            crate::models::speculative_exactness_diag::capture(i, "llama3", "layer output", &h);
            crate::models::dense_speculative::capture_layer(i, &h, capture_layer_ids, captured);
            pipeline_hint(&h, i, n);
        }

        // Final norm
        self.norm.forward(&h)
    }

    /// The LM head over normalized hidden states, as [`Self::forward`]
    /// applies it.
    ///
    /// Used by: the DSpark speculative target (`models::dense_speculative`).
    pub(crate) fn logits_from_hidden(&self, h: &MlxArray) -> UniquePtr<MlxArray> {
        row_linear(&self.lm_head, h)
    }

    /// Logits `[B, 1, vocab]` for position `last_pos` only.
    ///
    /// A prefill samples one position, so the hidden state is sliced before
    /// the LM head instead of projecting every prompt row through it and
    /// keeping one: at 512 prompt tokens that skips about 0.5 TFLOP of LM head
    /// for a 128k vocabulary (Llama 3) or 152k (Qwen2.5). The final norm and
    /// the head act on each position independently, so the row is the one the
    /// full forward would have produced.
    pub fn last_logits(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        let _row_invariant = verify_scope(input_ids, input_embeddings, mask);
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        let row = mlxcel_core::generate::logits_at_position(&h, last_pos);
        row_linear(&self.lm_head, &row)
    }

    /// Forward pass through the entire model
    pub fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let _row_invariant = verify_scope(input_ids, None, mask);
        let h = self.hidden_states(input_ids, None, caches, mask);
        row_linear(&self.lm_head, &h)
    }

    /// Forward pass with optional pre-computed embeddings (for VLM support)
    pub fn forward_with_embeddings_impl(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let _row_invariant = verify_scope(input_ids, input_embeddings, mask);
        let h = self.hidden_states(input_ids, input_embeddings, caches, mask);
        row_linear(&self.lm_head, &h)
    }

    /// Batched forward pass: batch compute-bound layers, per-sequence attention.
    ///
    /// `input_ids` has shape `[B, T]`. `batch_caches[i]` is the per-layer
    /// KV cache slice for the i-th sequence. Returns the logits of the
    /// positions `rows` selects: `[B, T, vocab_size]` for `RowSelection::All`
    /// (decode), `[B, 1, vocab_size]` for a prefill cohort.
    ///
    /// This is the explicit batched implementation that amortizes weight-loading
    /// bandwidth for embedding, normalization, linear projections, and FFN/MLP
    /// across all B sequences, while running attention per-sequence to handle
    /// different KV cache lengths.
    ///
    /// Used by: `forward_batched` and `forward_batched_last_rows` of
    /// Llama3Model and HeliumModel
    pub fn forward_batched_impl(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        rows: RowSelection<'_>,
    ) -> UniquePtr<MlxArray> {
        let b = batch_caches.len();

        // Batched embedding lookup: [B, 1] -> [B, 1, hidden_dim]
        let mut h = self.embed_tokens.forward(input_ids);

        // Pass through transformer layers with split-attention
        for layer_idx in 0..self.layers.len() {
            // Collect per-sequence caches for this layer
            let mut layer_caches: Vec<&mut KVCache> = batch_caches
                .iter_mut()
                .map(|caches| &mut caches[layer_idx])
                .collect();

            h = self.layers[layer_idx].forward_batched(&h, &mut layer_caches, mask);
        }

        // Batched final norm, then the positions the caller samples
        let h = select_rows(self.norm.forward(&h), rows);
        #[cfg(test)]
        super::prefill_test_support::record_projected_rows(mlxcel_core::array_shape(&h)[1]);

        // Batched lm_head: [B, 1, vocab_size]
        let logits = self.lm_head.forward(&h);

        // Sanity check in debug builds
        debug_assert_eq!(mlxcel_core::array_shape(&logits)[0], b as i32);

        logits
    }

    /// Get token embeddings (no sqrt scaling, unlike Gemma3)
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
        let mut args: ModelArgs = serde_json::from_str(&config_str)
            .map_err(|e| format!("Failed to parse config.json: {}", e))?;
        args.set_checkpoint_label(model_dir);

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
        let embed_tokens = UnifiedEmbedding::from_weights_with_shape(
            weights,
            "model.embed_tokens",
            group_size,
            bits,
            args.vocab_size,
            args.hidden_size,
        )?;

        // The `rope_scaling` frequency table is identical for every layer of a
        // model, so it is resolved once here and duplicated into each block
        // rather than recomputed `num_hidden_layers` times.
        let rope = args.rope_scaling_kind();

        // Load layers
        let mut layers = Vec::with_capacity(args.num_hidden_layers);
        for i in 0..args.num_hidden_layers {
            let layer = TransformerBlock::from_weights_with_rope(weights, args, i, &rope)?;
            layers.push(layer);
        }

        // Load final norm
        let norm_weight = get_weight_copy(weights, "model.norm.weight")?;
        let norm = RMSNorm::new(norm_weight, args.rms_norm_eps);

        // Load LM head
        let head_prefix = if args.tie_word_embeddings {
            // Use embedding weights for lm_head
            "model.embed_tokens"
        } else {
            "lm_head"
        };
        let lm_head = UnifiedLinear::from_weights_with_input_width(
            weights,
            head_prefix,
            group_size,
            bits,
            args.hidden_size,
        )?;

        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            eos_token_ids: args.eos_token_ids(),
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
impl mlxcel_core::batched_decode::SplitAttention for Attention {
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
        let (q, k) = self.apply_rope_batched(q, k, offsets);
        (self.scale_queries(q, offsets), k)
    }
}

impl LanguageModel for Llama3Model {
    fn batched_decode_kind(&self) -> BatchedDecodeKind {
        BatchedDecodeKind::Native
    }

    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        Llama3Model::forward(self, input_ids, caches, mask)
    }

    fn forward_with_embeddings(
        &self,
        input_ids: &MlxArray,
        input_embeddings: Option<&MlxArray>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        self.forward_with_embeddings_impl(input_ids, input_embeddings, caches, mask)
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
        _seq_id: Option<SequenceId>,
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
        _seq_id: Option<SequenceId>,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
        last_pos: usize,
    ) -> UniquePtr<MlxArray> {
        self.last_logits(input_ids, input_embeddings, caches, mask, last_pos)
    }

    fn embed_tokens(&self, input_ids: &MlxArray) -> Option<UniquePtr<MlxArray>> {
        Some(self.get_embed_tokens(input_ids))
    }

    /// The embedding table a DSpark drafter measures the target vocabulary
    /// on and, when its checkpoint ships none, borrows (issue #3261).
    fn embed_tokens_module(&self) -> Option<UnifiedEmbedding> {
        Some(self.embed_tokens.clone_shared())
    }

    /// The output head, for a drafter that ships no head of its own (the
    /// OpenBMB DSpark drafter for MiniCPM5). On a tied checkpoint this is the
    /// embedding matrix loaded as a linear layer, which is what this model
    /// projects through.
    fn lm_head_module(&self) -> Option<UnifiedLinear> {
        Some(self.lm_head.clone_shared())
    }

    fn make_caches(&self) -> Vec<KVCache> {
        Llama3Model::make_caches(self)
    }

    fn num_layers(&self) -> usize {
        self.layers.len()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        self.eos_token_ids.clone()
    }

    fn forward_batched(
        &self,
        input_ids: &MlxArray,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        if batch_caches.is_empty() {
            return mlxcel_core::zeros(&[0, 1, 1], mlxcel_core::dtype::FLOAT32);
        }
        self.forward_batched_impl(input_ids, batch_caches, mask, RowSelection::All)
    }

    fn forward_batched_last_rows(
        &self,
        input_ids: &MlxArray,
        _seq_ids: Option<&[SequenceId]>,
        batch_caches: &mut [&mut [KVCache]],
        mask: Option<&MlxArray>,
        positions: &[usize],
    ) -> Option<Result<UniquePtr<MlxArray>, String>> {
        Some(Ok(self.forward_batched_impl(
            input_ids,
            batch_caches,
            mask,
            RowSelection::PerRow(positions),
        )))
    }

    fn supports_batched_prefill(&self) -> bool {
        true
    }

    fn supports_maskless_padded_prefill(&self) -> bool {
        true
    }

    fn supports_paged_decode_backend(&self) -> bool {
        true
    }
}

#[cfg(test)]
#[path = "llama3_tests.rs"]
mod tests;
