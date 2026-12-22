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

//! Speculative drafter abstraction shared by both MTP and DFlash drafter
//! families being ported from `mlx-vlm`.
//!
//! ## Why a trait?
//!
//! The Gemma 4 Multi-Token Prediction (MTP) "assistant" drafter and the Qwen 3.5
//! DFlash drafter have different lifecycles, and neither can be driven as a
//! standalone model that owns its KV cache and emits tokens one at a time:
//!
//! - **MTP-style** (Gemma 4 assistant) — shares K/V from the target (no own
//!   KV cache), runs `K` small autoregressive forwards per draft block,
//!   keeps cross-attention queries RoPE-rotated at the bonus token's
//!   absolute position constant across the block, single verify per block,
//!   per-row tail-zero rollback.
//! - **DFlash-style** (Qwen 3.5 DFlash) — owns its KV cache, takes a
//!   multi-layer hidden-state concatenation from the target's captured
//!   layers as input, produces `block_size - 1` proposal tokens in a
//!   single masked forward, and on a hybrid Mamba+Transformer target
//!   (Qwen 3.5) requires GDN-aware rollback alongside the standard KV
//!   trim.
//!
//! The [`Drafter`] trait defined here unifies these shapes behind a single
//! interface so the round-loop drivers (sub-6 for MTP, sub-12 for DFlash) can drive any drafter uniformly. Each concrete drafter
//! overrides only the methods it actually needs and lets the trait's
//! default no-ops cover the rest.
//!
//! ## Upstream reference
//!
//! This module ports the public surface of
//! https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/speculative/drafters/__init__.py:
//!
//! ```python
//! KNOWN_DRAFTER_KINDS = {"dflash", "mtp"}
//! DRAFTER_KIND_BY_MODEL_TYPE = {
//!     "gemma4_assistant": "mtp",
//!     "gemma4_unified_assistant": "mtp",
//! }
//! DEFAULT_DRAFTER_KIND = "dflash"
//! ```
//!
//! The Rust port mirrors these constants and the [`resolve_drafter_kind`]
//! reconciliation semantics exactly. A third variant
//! [`DrafterKind::InternalMtp`] is added for the peer
//! (Qwen 3.5 / 3.6 built-in MTP head) per the in-issue amendment on;
//! see [`DrafterKind`] for details.
//!
//! ## Scope of this sub-issue
//!
//! This module ships **only** the trait, the kind enum, the auto-detector,
//! and the [`load_drafter`] factory shell. The concrete drafter
//! implementations land in later sub-issues:
//!
//! | Variant | Concrete impl | Wired by |
//! |---------|---------------|----------|
//! | [`DrafterKind::Mtp`] | `Gemma4AssistantDraftModel`, and (since issue #1165) `Qwen35MtpDraftModel` (`qwen3_5_mtp` model_type); the `glm4_moe_lite_mtp` drafter resolves to this kind here but is built by the binary crate's `mlxcel::models::drafter_loader` (issue #1326) | |
//! | [`DrafterKind::Dflash`] | `DFlashDraftModel` (Qwen 3.5 DFlash, LFM2 DSpark, and since issue #3261 the Red Hat Speculators and OpenBMB DSpark drafters for Qwen3 and Llama targets), and (since issue #1343) `MuseAssistantDrafter` (`muse_glimmer_assistant` model_type), and (since issue #1351) `LagunaDFlashDrafter` (`laguna` model_type), and (since issue #3374) `Inkling2DsparkDraftModel` (an Inkling 2 checkpoint with `mtp.safetensors`) | |
//! | [`DrafterKind::InternalMtp`] | `InternalMtpDrafter` | |
//!
//! Until those land, [`load_drafter`] returns a typed
//! [`DrafterError::NotYetImplemented`] error pointing at the responsible
//! sub-issue, so calling code gets a clear actionable message instead of
//! an opaque `unimplemented!` panic.

pub mod laguna_dflash;
pub mod masks;
pub mod raon_dflash2;

use crate::ffi::MlxArray;
use crate::generate::LanguageModel;
use crate::layers::{KVCache, UnifiedEmbedding, UnifiedLinear};
use crate::weights::WeightMap;
use cxx::UniquePtr;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub mod dflash;
/// Concrete Gemma 4 MTP "assistant" drafter implementation. Wired into
/// [`load_drafter`]'s `Mtp` arm.
pub mod gemma4_assistant;
/// Native Inkling chained-MTP head loaded from `model.mtp.layers.*` tensors.
pub mod inkling2_dspark;
pub mod inkling_mtp;
/// Centroid-routed sparse softmax LM head used by Gemma 4 E2B / E4B
/// assistant drafters. Wired into `Gemma4AssistantDraftModel` in sub-3
/// — landed here independently so the layer can
/// be unit-tested in isolation before integration.
pub mod masked_embedder;
/// Concrete Qwen 3.5 / 3.6 / 3.8 MTP drafter implementation (the split-out
/// `qwen3_5_mtp` head). Wired into [`load_drafter`]'s `Mtp` arm.
pub mod qwen3_5_mtp;
/// Test-only capture of this module's `tracing` output, used by the
/// assertions on [`resolve_drafter_kind`]'s operator-facing diagnostics.
#[cfg(test)]
mod test_log_capture;

/// Drafter shapes recognised by mlxcel.
///
/// Each variant selects a fundamentally different round-loop driver and a
/// different concrete drafter implementation. The corresponding string
/// names (used on the CLI and in `config.json`) are exposed through
/// [`DrafterKind::as_str`] / [`DrafterKind::from_str`]:
///
/// - `"dflash"` — external Qwen 3.5 DFlash drafter (5-layer, own KV cache,
///   multi-layer hidden input, single masked forward, GDN-aware rollback).
/// - `"mtp"` — external Gemma 4 MTP "assistant" drafter (4-layer, shares
///   K/V from target, autoregressive draft block, per-row tail-zero
///   rollback).
/// - `"internal-mtp"` — built-in MTP head carried by Qwen 3.5 / 3.6
///   checkpoints as `mtp.layers.0.*` weights; no separate drafter
///   checkpoint required. Added for the peer.
///
/// The enum is marked `#[non_exhaustive]` so adding new drafter shapes in
/// follow-up epics does not break downstream `match` exhaustiveness
/// assertions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DrafterKind {
    /// External DFlash drafter (e.g. `z-lab/Qwen3.5-4B-DFlash`). Default
    /// fallback when no other rule applies — matches upstream
    /// `DEFAULT_DRAFTER_KIND = "dflash"`.
    Dflash,
    /// External MTP "assistant" drafter (e.g.
    /// `mlx-community/gemma-4-31B-it-assistant-bf16`). Auto-detected
    /// from `model_type == "gemma4_assistant"`.
    Mtp,
    /// Built-in MTP head living inside the target checkpoint
    /// (`mtp.layers.0.*` weights on Qwen 3.5 / 3.6). Auto-detected by
    /// checkpoint inspection sub-H, not by drafter
    /// `model_type`.
    InternalMtp,
    /// Prompt lookup (#2176): proposals come from n-gram matches in the
    /// token context, so the drafter needs no checkpoint and no hidden
    /// states (`crate::speculative::prompt_lookup_drafter`). Selected on the
    /// CLI by `--prompt-lookup`, never by `--draft-kind`.
    PromptLookup,
    /// An ordinary full model drafting from its own KV caches (#2757):
    /// token-only like prompt lookup, driven by the same engine round loop
    /// (`crate::speculative::full_model_drafter`). Selected by `--draft-kind
    /// full-model`, or auto-detected when `--draft-model` names a directory
    /// with no DFlash-family marker and no MTP `model_type`
    /// ([`auto_detected_full_model_dir`]). The checkpoint loads through the
    /// binary's model loader, never through [`load_drafter`].
    FullModel,
}

impl DrafterKind {
    /// Canonical string name used on the CLI and in `config.json`.
    pub const fn as_str(self) -> &'static str {
        match self {
            DrafterKind::Dflash => "dflash",
            DrafterKind::Mtp => "mtp",
            DrafterKind::InternalMtp => "internal-mtp",
            DrafterKind::PromptLookup => "prompt-lookup",
            DrafterKind::FullModel => "full-model",
        }
    }
}

impl std::fmt::Display for DrafterKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parse a canonical drafter-kind name produced by [`DrafterKind::as_str`].
///
/// Implemented via the standard [`std::str::FromStr`] trait so CLI flag
/// parsing (sub-7) can use `"dflash".parse::<DrafterKind>()`
/// directly. Returns [`DrafterError::UnknownKind`] when the string does
/// not match any known variant.
impl std::str::FromStr for DrafterKind {
    type Err = DrafterError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "dflash" => Ok(DrafterKind::Dflash),
            "mtp" => Ok(DrafterKind::Mtp),
            "internal-mtp" => Ok(DrafterKind::InternalMtp),
            "prompt-lookup" => Ok(DrafterKind::PromptLookup),
            "full-model" => Ok(DrafterKind::FullModel),
            other => Err(DrafterError::UnknownKind {
                got: other.to_string(),
                known: KNOWN_DRAFTER_KINDS.iter().map(|s| s.to_string()).collect(),
            }),
        }
    }
}

/// Set of drafter kinds known to mlxcel. Used by CLI help text and to
/// build the "known kinds" hint in [`DrafterError::UnknownKind`].
///
/// Mirrors upstream `KNOWN_DRAFTER_KINDS = {"dflash", "mtp"}` plus
/// `"internal-mtp"` from the amendment for peer.
pub const KNOWN_DRAFTER_KINDS: &[&str] = &[
    "dflash",
    "mtp",
    "internal-mtp",
    "prompt-lookup",
    "full-model",
];

/// Why `<path>/config.json` cannot be used as a model config, or `None` when
/// it reads and parses as a JSON object. The kind resolver swallows these
/// failures (an unreadable config falls back to [`DEFAULT_DRAFTER_KIND`]),
/// so a surface that refuses or routes without loading the checkpoint
/// reports the real cause through this (#2754).
///
/// Used by: `mlxcel generate` (`resolve_offline_draft_route`),
/// `server::SpeculativeDispatch::resolve`, [`auto_detected_full_model_dir`].
pub fn drafter_config_problem(path: &Path) -> Option<String> {
    let config_path = path.join("config.json");
    let shown = config_path.display();
    let bytes = match fs::read(&config_path) {
        Ok(bytes) => bytes,
        Err(e) => return Some(format!("cannot read {shown}: {e}")),
    };
    match serde_json::from_slice::<serde_json::Value>(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    ) {
        Ok(value) if value.is_object() => None,
        Ok(_) => Some(format!("{shown} is not a JSON object")),
        Err(e) => Some(format!("{shown} is not valid JSON: {e}")),
    }
}

/// The `vocab_size` a checkpoint's `config.json` declares, top level or under
/// `text_config`.
///
/// Used by: [`full_model_vocab_problem`], `mlxcel generate`
/// (`run_offline_full_model`), `server::batch::BatchScheduler`.
pub fn checkpoint_vocab_size(path: &Path) -> Option<usize> {
    let bytes = fs::read(path.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_slice(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    )
    .ok()?;
    config
        .get("vocab_size")
        .or_else(|| config.get("text_config")?.get("vocab_size"))
        .and_then(serde_json::Value::as_u64)
        .map(|vocab| vocab as usize)
}

/// Why `draft_path` cannot propose tokens for `target_path` (#2757), or
/// `None` when the two can pair: a proposal is a token id the target
/// embeds during the verify forward, so a draft vocabulary larger than the
/// target's can index past the target's embedding table, and the verify
/// logits would then come from an out-of-range lookup. Read from the two
/// `config.json` files' `vocab_size` ([`checkpoint_vocab_size`]). A missing
/// value on either side is refused, because MLX's `take` has no bounds check
/// on an index past the table, so an unchecked pair would fail silently; the
/// message names the path. A draft vocabulary smaller than or equal to the
/// target's passes (Qwen 2.5 pads the 7B table past the 0.5B one, and the two share
/// a tokenizer): the opposite direction is handled at the drafter's input
/// ([`crate::speculative::full_model_drafter::DraftModelState::with_input_vocab`]).
/// Whether the two tokenizers agree is not checked here: a different
/// tokenizer costs acceptance, not correctness.
///
/// Used by: `mlxcel generate` (`run_offline_full_model`),
/// `server::SpeculativeDispatch::resolve`.
pub fn full_model_vocab_problem(draft_path: &Path, target_path: &Path) -> Option<String> {
    let declared = |side: &str, path: &Path| {
        checkpoint_vocab_size(path).ok_or_else(|| {
            format!(
                "the {side} config at {} declares no vocab_size at top level or under \
                 text_config, so the pair cannot be checked",
                path.display()
            )
        })
    };
    let draft = match declared("draft model's", draft_path) {
        Ok(vocab) => vocab,
        Err(problem) => return Some(problem),
    };
    let target = match declared("target's", target_path) {
        Ok(vocab) => vocab,
        Err(problem) => return Some(problem),
    };
    (draft > target).then(|| {
        format!(
            "the draft model's vocabulary ({draft} ids, {}) is larger than the target's ({target} \
             ids, {}); a proposal past the target's embedding table cannot be verified. Pair the \
             target with a drafter that shares its tokenizer",
            draft_path.display(),
            target_path.display()
        )
    })
}

/// Whether a `--draft-model <path>` that [`resolve_drafter_kind`] sent to the
/// DFlash default names an ordinary full model (#2757): no `--draft-kind` was
/// given, no `model_type` rule matched, the directory carries no DFlash-family
/// marker ([`dflash::is_dflash_drafter_dir`]) and its `config.json` reads as
/// a JSON object. The resolver keeps returning [`DEFAULT_DRAFTER_KIND`] for
/// that case, as upstream does, so the two surfaces that route a drafter
/// apply this one structural rule on top and send such a directory to
/// [`DrafterKind::FullModel`]. An unreadable config stays on the default,
/// where the caller reports [`drafter_config_problem`] instead.
///
/// Used by: `mlxcel generate` (`resolve_offline_draft_route`),
/// `server::SpeculativeDispatch::resolve`.
pub fn auto_detected_full_model_dir(
    path: &Path,
    explicit: Option<DrafterKind>,
    resolved: DrafterKind,
) -> bool {
    explicit.is_none()
        && resolved == DEFAULT_DRAFTER_KIND
        && !dflash::is_dflash_drafter_dir(path)
        && drafter_config_problem(path).is_none()
}

/// Default drafter kind selected when the drafter's `config.json` does not
/// declare a recognised `model_type` and the caller did not pass an
/// explicit override. Matches upstream `DEFAULT_DRAFTER_KIND = "dflash"`.
///
/// This is the right default because the Qwen 3.5 DFlash drafter's
/// `DFlashConfig` does not declare a dedicated `model_type` field —
/// auto-detect must fall back to DFlash for it to work without an
/// explicit `--draft-kind dflash` flag.
pub const DEFAULT_DRAFTER_KIND: DrafterKind = DrafterKind::Dflash;

/// Static map from `config.json::model_type` to the required
/// [`DrafterKind`]. Mirrors upstream
/// `DRAFTER_KIND_BY_MODEL_TYPE = {"gemma4_assistant": "mtp",
/// "gemma4_unified_assistant": "mtp"}`.
///
/// Returned as `&'static HashMap` so call sites can perform `.get()`
/// without rebuilding the map on every call. Built lazily on first
/// access via [`OnceLock`].
pub fn drafter_kind_by_model_type() -> &'static HashMap<&'static str, DrafterKind> {
    static MAP: OnceLock<HashMap<&'static str, DrafterKind>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m = HashMap::new();
        m.insert("gemma4_assistant", DrafterKind::Mtp);
        // The Gemma 4 Unified target ships its own MTP "assistant" drafter under
        // the `gemma4_unified_assistant` model_type. It loads with the same
        // `Gemma4AssistantDraftModel` class (identical centroid head + 4-layer
        // shared-K/V stack) and therefore resolves to the same MTP round loop.
        m.insert("gemma4_unified_assistant", DrafterKind::Mtp);
        // The Qwen 3.5 / 3.6 / 3.8 split-out MTP head (e.g.
        // mlx-community/Qwen3.8-27B-MTP-bf16). Without this entry a
        // `qwen3_5_mtp` drafter auto-resolves to the DFlash default and dies
        // in the generic loader with "Unsupported model type". Loads with
        // `Qwen35MtpDraftModel` via [`load_drafter`]'s per-model_type Mtp
        // dispatch.
        m.insert(QWEN35_MTP_MODEL_TYPE, DrafterKind::Mtp);
        // The GLM-4.7-Flash next-token-prediction block split out by
        // `mlxcel split-mtp` (issue #1326). The drafter model itself lives in
        // the `mlxcel` binary crate because it reuses the `glm4_moe_lite`
        // decoder block; [`load_drafter`] refuses it with a named error and
        // the binary-side `mlxcel::models::drafter_loader::load_drafter`
        // builds it. The kind still has to resolve here so `--draft-model`
        // auto-detects MTP without a `--draft-kind` flag.
        m.insert(GLM4_MOE_LITE_MTP_MODEL_TYPE, DrafterKind::Mtp);
        // The Qwen3.8-Flash-Next native MTP head (`qwen4_exp_mtp`, issue
        // #2880): built in the binary crate for the same reason as the GLM
        // drafter (it reuses the `qwen4_exp` QSA layer, MoE block and
        // hyper-connection mixer), refused by name in [`load_drafter`].
        m.insert(QWEN4_EXP_MTP_MODEL_TYPE, DrafterKind::Mtp);
        // A split Mellum MTP head (issue #3263), built in the binary crate
        // because it reuses the `mellum` decoder layer.
        m.insert(MELLUM_MTP_MODEL_TYPE, DrafterKind::Mtp);
        // The Nemotron-H native MTP head (`nemotron_h_mtp`, issue #3260):
        // built in the binary crate too (it reuses the Nemotron-H attention
        // and LatentMoE blocks), refused by name in [`load_drafter`].
        m.insert(NEMOTRON_H_MTP_MODEL_TYPE, DrafterKind::Mtp);
        // The Muse Glimmer assistant (issue #1343) is a DFlash-family block
        // drafter with its own `model_type`. It would resolve to the DFlash
        // default anyway; the explicit entry is what lets an explicit
        // `--draft-kind mtp` be warned about as a mismatch, and what
        // documents the pairing in the table above.
        m.insert(dflash::MUSE_ASSISTANT_MODEL_TYPE, DrafterKind::Dflash);
        // A split DeepSeek-V4.1 DSpark drafter (issue #3262), written by
        // upstream's `mtp_split.py` as `model_type: deepseek_v41_dspark`. Its
        // stages reuse the V4.1 decoder block, which `mlxcel-core` cannot
        // name, so the binary crate builds it and core refuses it by name.
        m.insert(DEEPSEEK_V41_DSPARK_MODEL_TYPE, DrafterKind::Dflash);
        m
    })
}

/// Errors that can occur during drafter resolution / loading.
///
/// Marked `#[non_exhaustive]` so adding new failure modes for future
/// drafter shapes (e.g. quantization mismatches for an MoE-flavored
/// drafter) does not break downstream `match` exhaustiveness.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DrafterError {
    /// User passed an unknown drafter kind string on the CLI.
    #[error("unknown drafter kind {got:?}; known: {}", known.join(", "))]
    UnknownKind { got: String, known: Vec<String> },

    /// I/O failure while peeking at the drafter's `config.json`. Treated as
    /// non-fatal by [`resolve_drafter_kind`]: an unreadable config falls
    /// back to [`DEFAULT_DRAFTER_KIND`] so the auto-detect path matches
    /// upstream's exception-swallowing behaviour exactly.
    #[error("failed to read drafter config at {path}: {source}")]
    ConfigIo {
        path: String,
        #[source]
        source: std::io::Error,
    },

    /// JSON parse failure on the drafter's `config.json`. Also non-fatal in
    /// [`resolve_drafter_kind`] — see [`DrafterError::ConfigIo`].
    #[error("failed to parse drafter config at {path}: {source}")]
    ConfigParse {
        path: String,
        #[source]
        source: serde_json::Error,
    },

    /// A concrete drafter arm has not yet been wired into [`load_drafter`].
    /// The error message names the responsible sub-issue so callers can
    /// follow the trail.
    #[error("drafter kind {kind} is not yet implemented; tracked by issue #{issue}")]
    NotYetImplemented { kind: DrafterKind, issue: u32 },

    /// Weight loading or model construction failed (missing key,
    /// quantization mismatch, etc.). Carries the underlying reason for
    /// operator triage. Used by the DFlash drafter load path.
    #[error("drafter load failed: {reason}")]
    LoadFailed { reason: String },

    /// The drafter could not be bound to the supplied target (e.g. the
    /// target lacks an `embed_tokens` capability that the drafter
    /// requires).
    #[error("drafter bind failed: {reason}")]
    BindFailed { reason: String },

    /// `draft_block` could not complete (e.g. missing target hidden,
    /// out-of-range `block_size`, sampling failure).
    #[error("drafter draft_block failed: {reason}")]
    DraftFailed { reason: String },

    /// The drafter produced non-finite draft scores in `rows` of a batched
    /// draft. Drafts only propose and verify decides the output, so the
    /// batched round loop stops drafting for the rest of the window and
    /// keeps verifying instead of failing every request in it (issue #4172).
    #[error("drafter produced non-finite draft scores in rows {rows:?}")]
    NonFiniteDraft { rows: Vec<usize> },

    /// Config-layer error surfaced from
    /// [`Gemma4AssistantConfig::normalize`](crate::drafter::gemma4_assistant::Gemma4AssistantConfig::normalize)
    /// and friends. Wraps a free-form reason string to keep the
    /// concrete-drafter modules free of new `thiserror` variants.
    #[error("drafter config error: {0}")]
    Config(String),

    /// Failure while loading drafter weights (missing tensor, malformed
    /// safetensors, etc.). Used by the Gemma 4 assistant drafter
    /// [`Gemma4AssistantDraftModel::from_weights`](crate::drafter::gemma4_assistant::Gemma4AssistantDraftModel::from_weights)
    /// path. Sibling of [`Self::LoadFailed`], kept distinct so the
    /// two drafter families surface different operator hints.
    #[error("drafter weight load failed: {reason}")]
    WeightLoad { reason: String },

    /// Caller invoked [`Drafter::set_shared_kv`] with a tensor count outside
    /// the documented set. The drafter currently accepts 2 (full-only) or 4
    /// (full + sliding) tensors per [`SharedKv`]'s documented layout.
    #[error(
        "shared_kv has {got} tensors but the Gemma 4 drafter expects one of {expected:?}; \
         see the `SharedKv` doc for the canonical layout"
    )]
    SharedKvShape {
        got: usize,
        expected: &'static [usize],
    },

    /// Drafter encountered a layer with a `layer_type` string that does not
    /// map to any shared-K/V bucket the round-loop set up. The two known
    /// buckets are `"full_attention"` and `"sliding_attention"`.
    #[error("drafter saw unknown layer_type {got:?}; expected full_attention or sliding_attention")]
    UnknownLayerType { got: String },

    /// Drafter has a layer of the named layer-type but the round-loop did
    /// not supply matching shared K/V tensors. Typically means the target's
    /// shared K/V capture and the drafter's `layer_types` field
    /// are out of sync.
    #[error(
        "drafter layer needs shared K/V for layer_type {layer_type:?} but the round-loop \
         did not provide it; expected the target to capture both full_attention and \
         sliding_attention slabs"
    )]
    MissingSharedKvForLayerType { layer_type: String },

    /// The target language model does not expose a feature the drafter
    /// needs. Most commonly: `embed_tokens` was never overridden (the
    /// default trait impl returns `None`).
    #[error("target language model is missing required feature: {feature}")]
    TargetMissingFeature { feature: &'static str },

    /// [`Drafter::draft_block`] was called before [`Drafter::bind`]. The
    /// upstream Python code asserts the same precondition with a runtime
    /// error.
    #[error(
        "Gemma 4 assistant drafter requires bind(target_model) to be called before \
         draft_block() so the drafter can use the target's input embeddings"
    )]
    BindNotCalled,

    /// [`Drafter::draft_block`] was called before [`Drafter::set_shared_kv`].
    /// The MTP round-loop must arm the drafter with the target's shared K/V
    /// at the start of each draft block.
    #[error(
        "Gemma 4 assistant drafter requires the MTP round-loop, but no shared K/V was set \
         before draft_block() — this typically means the DFlash round-loop ran instead. \
         Pass --draft-kind mtp on the CLI (or MLX_VLM_DRAFT_KIND=mtp on the server)"
    )]
    SetSharedKvNotCalled,

    /// [`Drafter::draft_block`] requires a `hidden` input for the MTP path
    /// (the target's last hidden, projected through `post_projection` on
    /// subsequent steps). The trait signature uses `Option<&MlxArray>` so
    /// DFlash callers that never need this argument can pass `None`; the
    /// MTP path rejects `None` here.
    #[error("Gemma 4 assistant drafter requires `hidden` to be Some(_) for the MTP path")]
    DraftBlockMissingHidden,

    /// A greedy-only drafter ([`Drafter::greedy_only`]) was asked to draft
    /// under a sampler that is not argmax. The LFM2 DSpark drafter (issue
    /// #1339) is trained for greedy chains and has no stochastic acceptance
    /// rule; dispatch declines such requests to classic decode before this
    /// can fire, so reaching it means a caller skipped that gate.
    #[error(
        "{kind} drafter is greedy-only (temperature 0 or top_k 1) and cannot draft under \
         temperature {temperature} / top_k {top_k}; serve the request with classic decode"
    )]
    GreedyOnly {
        kind: DrafterKind,
        temperature: f32,
        top_k: i32,
    },

    /// The drafter's `model_type` names a drafter whose model is built in
    /// the `mlxcel` binary crate (it reuses a target family's decoder block,
    /// which `mlxcel-core` cannot name). [`load_drafter`] refuses it so the
    /// directory never falls into the Gemma 4 assistant loader by default;
    /// the binary-side `mlxcel::models::drafter_loader::load_drafter` wrapper
    /// builds it and delegates everything else here.
    #[error(
        "drafter model_type {model_type:?} is built in the mlxcel binary crate; load it \
         through mlxcel::models::drafter_loader::load_drafter instead of \
         mlxcel_core::drafter::load_drafter"
    )]
    BinaryCrateDrafter { model_type: String },

    /// `--draft-kind mtp` named a target checkpoint (`model_type:
    /// "qwen4_exp"`) as its own drafter, but the checkpoint carries no
    /// `mtp.*` head tensors (issue #2917). Conversions that drop the head
    /// need the split `qwen4_exp_mtp` drafter directory instead.
    #[error(
        "{path} is a qwen4_exp target checkpoint without an embedded MTP head (no mtp.* \
         tensors); pass a split qwen4_exp_mtp drafter directory as the drafter, or a \
         conversion that keeps the mtp.* tensors"
    )]
    NoEmbeddedMtpHead { path: String },

    /// The checkpoint passed as the drafter declares a bundled MTP head in
    /// its config, but mlxcel has no built-in drafter runtime for that
    /// family (issue #2400). [`load_drafter`] returns this by name instead
    /// of falling into the Gemma 4 assistant loader, whose weight-inventory
    /// error would blame the wrong family. `hint` carries the family's
    /// remedy.
    #[error(
        "the {model_type} checkpoint carries a bundled MTP head, but mlxcel has no MTP \
         drafter runtime for that family: {hint}"
    )]
    NoBundledDrafterRuntime {
        model_type: String,
        hint: &'static str,
    },
}

/// Subset of the drafter's `config.json` that [`resolve_drafter_kind`] and
/// [`peek_qwen35_mtp_configured_block_size`] need. Unknown / extra fields
/// are ignored.
#[derive(Debug, Deserialize)]
struct DrafterConfigPeek {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    block_size: Option<usize>,
}

/// `model_type` value that identifies a Qwen 3.5 MTP drafter checkpoint
/// (see [`qwen3_5_mtp::Qwen35MtpConfig`]). Named so the block-size peek
/// below and the kind map in [`drafter_kind_by_model_type`] cannot drift
/// independently. Public so the binary-side drafter loader, which installs
/// the YaRN table core cannot build (issue #3479), dispatches on the same
/// spelling.
pub const QWEN35_MTP_MODEL_TYPE: &str = "qwen3_5_mtp";

/// `model_type` value that identifies a GLM-4.7-Flash MTP drafter directory
/// produced by `mlxcel split-mtp` (issue #1326). Public so the binary-side
/// drafter loader dispatches on the same spelling the kind map registers.
pub const GLM4_MOE_LITE_MTP_MODEL_TYPE: &str = "glm4_moe_lite_mtp";

/// `model_type` value that identifies a Qwen3.8-Flash-Next (`qwen4_exp`)
/// native MTP drafter directory (upstream `Qwen4ExpMTPConfig`, issue #2880).
/// Public for the same reason as [`GLM4_MOE_LITE_MTP_MODEL_TYPE`]: the drafter
/// is built by the binary crate's `mlxcel::models::drafter_loader`.
pub const QWEN4_EXP_MTP_MODEL_TYPE: &str = "qwen4_exp_mtp";

/// `model_type` of a split Mellum MTP head (upstream `MellumMTPSplitter`,
/// issue #3263). The drafter reuses the `mellum` decoder layer, so the binary
/// crate's `mlxcel::models::drafter_loader` builds it and core refuses it by
/// name.
pub const MELLUM_MTP_MODEL_TYPE: &str = "mellum_mtp";

/// `model_type` of a Mellum target checkpoint. Passed as its own drafter, a
/// checkpoint that bundles the `mtp.*` head resolves to [`DrafterKind::Mtp`]
/// through the generic bundled-MTP detection and is built by the binary crate
/// (issue #3263).
pub const MELLUM_MODEL_TYPE: &str = "mellum";

/// `model_type` of a Qwen3.8-Flash-Next (`qwen4_exp`) target checkpoint.
/// Passed as its own drafter, a checkpoint that keeps its `mtp.*` head
/// resolves to [`DrafterKind::Mtp`] (issue #2917); the binary crate's
/// `mlxcel::models::drafter_loader` builds the head from those tensors.
pub const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";

/// Every `model_type` spelling that loads on the `qwen4_exp` implementation
/// (issue #3767): Qwen3.8-Flash-Next (`qwen4_exp`), and Qwen4-35B-A3B
/// (`qwen4_moe`, with `qwen4_moe_text` for a text-only export), which
/// transformers defines as subclasses of the `Qwen4Exp*` classes.
///
/// This list is the single place a new alias is added. Every gate that used
/// to compare the literal `"qwen4_exp"` (detection, the registry aliases,
/// prompt-cache snapshot sizing, SSD expert streaming and its prepare
/// command, embedded MTP head detection) goes through
/// [`is_qwen4_exp_family_model_type`] or [`config_is_qwen4_exp_family`].
pub const QWEN4_EXP_FAMILY_MODEL_TYPES: [&str; 3] =
    [QWEN4_EXP_MODEL_TYPE, "qwen4_moe", "qwen4_moe_text"];

/// Whether `model_type` loads on the `qwen4_exp` implementation.
#[must_use]
pub fn is_qwen4_exp_family_model_type(model_type: &str) -> bool {
    QWEN4_EXP_FAMILY_MODEL_TYPES.contains(&model_type)
}

/// Whether a parsed `config.json` declares a `qwen4_exp`-family checkpoint
/// at its top level. See [`QWEN4_EXP_FAMILY_MODEL_TYPES`].
#[must_use]
pub fn config_is_qwen4_exp_family(config: &serde_json::Value) -> bool {
    config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(is_qwen4_exp_family_model_type)
}

/// `model_type` values of the DeepSeek-V4.1 text checkpoints: the nested VLM
/// export and the text-only export. Both can carry the DSpark head bundled in
/// `mtp.{0..num_nextn_predict_layers}.*` (issue #3262).
pub const DEEPSEEK_V41_MODEL_TYPES: [&str; 2] = ["deepseek_v41", "deepseek_v41_text"];

/// `model_type` of a split DeepSeek-V4.1 DSpark drafter directory, the layout
/// upstream's `mtp_split.py` (`DeepseekV41DsparkSplitter`) writes. The drafter
/// itself is built by the binary crate because its stages reuse the V4.1
/// decoder block; see [`DrafterError::BinaryCrateDrafter`].
pub const DEEPSEEK_V41_DSPARK_MODEL_TYPE: &str = "deepseek_v41_dspark";

/// Number of DSpark stages a DeepSeek-V4.1 config declares, from
/// `n_mtp_layers` (a split drafter) or `num_nextn_predict_layers` (the target
/// checkpoint), root level or under `text_config`.
fn deepseek_v41_stage_count(config: &serde_json::Value) -> Option<usize> {
    let scope = |value: &serde_json::Value, key: &str| {
        value
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    scope(config, "n_mtp_layers")
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| scope(text, "n_mtp_layers"))
        })
        .or_else(|| scope(config, "num_nextn_predict_layers"))
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| scope(text, "num_nextn_predict_layers"))
        })
        .filter(|&stages| stages > 0)
}

/// Whether `name` is a Markov-head tensor of the LAST DSpark stage
/// (`mtp.{stages - 1}.markov_head.*` on the published packs, with or without
/// the `language_model.` wrapper).
fn is_last_deepseek_v41_dspark_tensor(name: &str, stages: usize) -> bool {
    let name = name.strip_prefix("language_model.").unwrap_or(name);
    name.starts_with(&format!("mtp.{}.markov_head.", stages - 1))
}

/// Whether `path` is a DeepSeek-V4.1 DSpark drafter (issue #3262): a split
/// `deepseek_v41_dspark` directory, or a `deepseek_v41` / `deepseek_v41_text`
/// target checkpoint whose last bundled stage stores its `markov_head.*`
/// tensors. The tensor probe follows [`has_qwen4_exp_mtp_tensors`] and reads
/// the index and safetensors headers only.
///
/// Used by: [`resolve_drafter_kind`], [`load_drafter`],
/// [`dflash::is_dflash_drafter_dir`], the binary-side
/// `mlxcel::models::drafter_loader`, and the block-size peek in the binary
/// crate.
pub fn is_deepseek_v41_dspark_dir(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    ) else {
        return false;
    };
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|text| text.get("model_type"))
                .and_then(serde_json::Value::as_str)
        });
    if model_type == Some(DEEPSEEK_V41_DSPARK_MODEL_TYPE) {
        return true;
    }
    if !model_type.is_some_and(|mt| DEEPSEEK_V41_MODEL_TYPES.contains(&mt)) {
        return false;
    }
    let Some(stages) = deepseek_v41_stage_count(&config) else {
        return false;
    };
    crate::weights::dir_has_tensor_name(path, |name| {
        is_last_deepseek_v41_dspark_tensor(name, stages)
    })
    .unwrap_or(false)
}

/// The target parts a DeepSeek-V4.1 DSpark drafter borrows at bind time
/// (issue #3262): the target's token table (the anchor and mask rows are
/// embedded with it), the LM head the stage output is projected through
/// (`None` when the checkpoint ties it to the token table), and the numbers a
/// pairing check needs. The handles are lazy-array clones, so they share the
/// target's buffers without copying.
///
/// Lives in core so [`LanguageModel::deepseek_v41_dspark_binding`] can name it;
/// the drafter that consumes it lives in the binary crate because its stages
/// reuse the V4.1 decoder block.
pub struct DeepseekV41DsparkBinding {
    pub embed_tokens: UnifiedEmbedding,
    /// `None` for a tied checkpoint; the drafter then uses
    /// `embed_tokens.as_linear`.
    pub lm_head: Option<UnifiedLinear>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    /// Depth of the target's transformer stack, for the tap bound.
    pub num_layers: usize,
}

/// The default verify width of a DeepSeek-V4.1 DSpark drafter (issue #3262):
/// `runtime_block_size`, else `min(2, verify_block)`, where
/// `verify_block = dspark_block_size + 1` (the published pack declares 5, so
/// the trained width is 6 and the default runtime width is 2). `None` for any
/// directory that is not a V4.1 DSpark drafter.
///
/// Used by: `resolve_draft_block_size_detailed` in the binary crate.
pub fn peek_deepseek_v41_dspark_configured_block_size(path: &Path) -> Option<usize> {
    if !is_deepseek_v41_dspark_dir(path) {
        return None;
    }
    let bytes = fs::read(path.join("config.json")).ok()?;
    let config = serde_json::from_slice::<serde_json::Value>(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    )
    .ok()?;
    let read = |key: &str| {
        config
            .get(key)
            .or_else(|| config.get("text_config")?.get(key))
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    let block = read("block_size").filter(|&n| n > 0).or_else(|| {
        read("dspark_block_size")
            .filter(|&n| n > 0)
            .and_then(|n| n.checked_add(1))
    })?;
    Some(
        read("runtime_block_size")
            .filter(|&n| n > 0)
            .unwrap_or(block.min(2)),
    )
}

/// Tensor-name prefixes of the `qwen4_exp` MTP head in every checkpoint
/// layout: raw Hugging Face (`mtp.`), the canonical text layout
/// (`model.mtp.`) and the mlx-vlm VLM wrapper (`language_model.mtp.`),
/// the three upstream's drafter `sanitize` strips.
pub const QWEN4_EXP_MTP_PREFIXES: [&str; 3] = ["mtp.", "model.mtp.", "language_model.mtp."];

/// The `qwen4_exp` MTP head's tensor predicate (issue #2917). The target's
/// sanitize skips exactly these keys and the drafter keeps exactly these,
/// so both delegate here.
///
/// Used by: [`resolve_drafter_kind`] (through
/// [`has_qwen4_exp_mtp_tensors`]), `mlxcel::models::qwen4_exp_sanitize`
/// (`is_mtp_key`), `Qwen4ExpMtpDraftModel::from_target_checkpoint`.
pub fn is_qwen4_exp_mtp_tensor_name(name: &str) -> bool {
    strip_qwen4_exp_mtp_prefix(name).is_some()
}

/// `name` without its `qwen4_exp` MTP head prefix, or `None` when `name` is
/// not a head tensor (or quantization module path).
pub fn strip_qwen4_exp_mtp_prefix(name: &str) -> Option<&str> {
    QWEN4_EXP_MTP_PREFIXES
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
}

/// Whether the checkpoint at `path` stores any `qwen4_exp` MTP head tensor.
/// Reads the index and the safetensors headers only; with an index, only
/// the shards it maps head tensors to are opened.
pub fn has_qwen4_exp_mtp_tensors(path: &Path) -> Result<bool, DrafterError> {
    crate::weights::dir_has_tensor_name(path, is_qwen4_exp_mtp_tensor_name)
        .map_err(|reason| DrafterError::WeightLoad { reason })
}

/// `model_type` value that identifies a Nemotron-H native MTP drafter
/// directory (upstream `NemotronHMTPConfig`, issue #3260). Public for the
/// same reason as [`GLM4_MOE_LITE_MTP_MODEL_TYPE`]: the drafter is built by
/// the binary crate's `mlxcel::models::drafter_loader`.
pub const NEMOTRON_H_MTP_MODEL_TYPE: &str = "nemotron_h_mtp";

/// `model_type` spellings of the Nemotron-H target checkpoints that can keep
/// the head inline: Nemotron 3.5 Super VL (`nemotron_h_omni`), the Nano Omni
/// wrapper, and a text-only Nemotron-H. Passed as its own drafter, one that
/// stores the head's tensors resolves to [`DrafterKind::Mtp`].
pub const NEMOTRON_H_TARGET_MODEL_TYPES: [&str; 3] =
    ["nemotron_h_omni", "nemotron_h_nano_omni", "nemotron_h"];

/// Whether `model_type` is one of [`NEMOTRON_H_TARGET_MODEL_TYPES`].
pub fn is_nemotron_h_target_model_type(model_type: &str) -> bool {
    NEMOTRON_H_TARGET_MODEL_TYPES.contains(&model_type)
}

/// Tensor-name prefixes of the Nemotron-H MTP head in a target checkpoint,
/// the two upstream's splitter selects (`language_model.mtp.` in a VLM pack,
/// `mtp.` in a text checkpoint). The longer one is tried first.
pub const NEMOTRON_H_MTP_PREFIXES: [&str; 2] = ["language_model.mtp.", "mtp."];

/// `name` without its Nemotron-H MTP head prefix, or `None` when `name` is
/// not a head tensor.
///
/// Used by: [`has_nemotron_h_mtp_tensors`] and the binary crate's
/// `NemotronHMtpDraftModel` (the filtered load and its sanitize).
pub fn strip_nemotron_h_mtp_prefix(name: &str) -> Option<&str> {
    NEMOTRON_H_MTP_PREFIXES
        .iter()
        .find_map(|prefix| name.strip_prefix(prefix))
}

/// Whether the checkpoint at `path` stores any Nemotron-H MTP head tensor.
/// Reads the index and the safetensors headers only, like
/// [`has_qwen4_exp_mtp_tensors`].
pub fn has_nemotron_h_mtp_tensors(path: &Path) -> Result<bool, DrafterError> {
    crate::weights::dir_has_tensor_name(path, |name| strip_nemotron_h_mtp_prefix(name).is_some())
        .map_err(|reason| DrafterError::WeightLoad { reason })
}

/// `model_type` values of the dense Qwen 3.5 / 3.6 / 3.8 base checkpoints
/// that can carry their MTP head inline (issue #2400). `qwen3_5` is the
/// multimodal export, whose text geometry (and `mtp_num_hidden_layers`) sits
/// under `text_config`; `qwen3_5_text` is the text-only export, whose root
/// config *is* the text config (issue scope extension, Neywa-Labs/mlx-vlm#2677).
pub const QWEN35_BASE_MODEL_TYPES: [&str; 2] = ["qwen3_5", "qwen3_5_text"];

/// `model_type` values of the MoE Qwen 3.5 base checkpoints. They declare a
/// bundled MTP head but the dense-only drafter cannot execute it, so
/// [`load_drafter`] refuses them by name.
pub const QWEN35_MOE_BASE_MODEL_TYPES: [&str; 2] = ["qwen3_5_moe", "qwen3_5_moe_text"];

/// Prefix of a bundled MTP head tensor in a raw Hugging Face base checkpoint
/// (`mtp.fc.weight`, `mtp.layers.0.*`). The three published Qwen 3.5 / 3.6 /
/// 3.8 base layouts store the head at the root under this prefix.
pub const NATIVE_MTP_TENSOR_PREFIX: &str = "mtp.";

/// Whether `name` is a tensor of a base checkpoint's bundled MTP head.
///
/// Used by: [`has_native_mtp_tensors`], `Qwen35MtpDraftModel::from_base_checkpoint`
/// (the index-filtered load).
pub fn is_native_mtp_tensor_name(name: &str) -> bool {
    name.starts_with(NATIVE_MTP_TENSOR_PREFIX)
}

/// Whether the checkpoint at `path` stores any `mtp.*` tensor. Reads the
/// index and the safetensors headers only; with an index, only the shards it
/// maps head tensors to are opened.
fn has_native_mtp_tensors(path: &Path) -> Result<bool, DrafterError> {
    crate::weights::dir_has_tensor_name(path, is_native_mtp_tensor_name)
        .map_err(|reason| DrafterError::WeightLoad { reason })
}

/// Whether `path/config.json` (root, or its `text_config`) declares an MTP
/// head depth. Reads `mtp_num_hidden_layers` (Qwen 3.5 / 3.6 / 3.8,
/// GLM-4.7-Flash) and `num_nextn_predict_layers` (DeepSeek-V3 style). The
/// file is read leniently: a missing or malformed config answers `false`,
/// matching [`resolve_drafter_kind`]'s fallback policy.
fn config_declares_mtp_layers(path: &Path) -> bool {
    let Ok(bytes) = fs::read(path.join("config.json")) else {
        return false;
    };
    let Ok(config) = serde_json::from_slice::<serde_json::Value>(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    ) else {
        return false;
    };
    let scope_declares = |scope: &serde_json::Value| {
        ["mtp_num_hidden_layers", "num_nextn_predict_layers"]
            .iter()
            .any(|key| {
                scope
                    .get(*key)
                    .and_then(serde_json::Value::as_u64)
                    .is_some_and(|layers| layers > 0)
            })
    };
    scope_declares(&config) || config.get("text_config").is_some_and(scope_declares)
}

/// The named refusal for a base checkpoint whose bundled MTP head has no
/// built-in drafter runtime (issue #2400). `glm4_moe_lite` has a splitter
/// (`mlxcel split-mtp`); the MoE Qwen families have neither a split head nor
/// a dense drafter that could run one.
fn no_bundled_drafter_runtime(model_type: &str) -> DrafterError {
    let hint = match model_type {
        "glm4_moe_lite" => {
            "split the head out with `mlxcel split-mtp` and pass the resulting \
             glm4_moe_lite_mtp directory as --draft-model"
        }
        "qwen3_5_moe" | "qwen3_5_moe_text" => {
            "the MTP drafter implements only the dense decoder layer; serve this model \
             without --draft-model"
        }
        _ => {
            "serve the target without --draft-model, or pass a split drafter directory \
              built for this family"
        }
    };
    DrafterError::NoBundledDrafterRuntime {
        model_type: model_type.to_string(),
        hint,
    }
}

fn read_drafter_config_peek(model_path: &Path) -> Option<DrafterConfigPeek> {
    let cfg_path = model_path.join("config.json");
    let bytes = fs::read(&cfg_path).ok()?;
    serde_json::from_slice::<DrafterConfigPeek>(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    )
    .ok()
}

/// Read `model_path/config.json` and return the `model_type` field if it
/// exists. Returns `Ok(None)` when the file is missing OR unparseable —
/// this mirrors upstream's blanket `(FileNotFoundError, json.JSONDecodeError,
/// OSError) -> None` behaviour, which is load-bearing for the DFlash
/// fallback path (DFlash configs intentionally omit `model_type`).
///
/// Used by: `load_drafter`, the server's drafter admission gate, the binary
/// crate's `models::drafter_loader::load_drafter` (which needs the type name
/// to pick the `glm4_moe_lite_mtp` constructor core cannot build itself).
pub fn peek_drafter_model_type(model_path: &Path) -> Result<Option<String>, DrafterError> {
    Ok(read_drafter_config_peek(model_path).and_then(|peek| peek.model_type))
}

/// Top-level `block_size` of `model_path/config.json`, but ONLY when its
/// `model_type` is exactly `expected_model_type`. The narrow peeks below are
/// thin wrappers so a same-named field in an unrelated drafter shape can
/// never be misinterpreted as a block-size hint.
fn peek_configured_block_size_for(model_path: &Path, expected_model_type: &str) -> Option<usize> {
    let peek = read_drafter_config_peek(model_path)?;
    if peek.model_type.as_deref() != Some(expected_model_type) {
        return None;
    }
    peek.block_size
}

/// Read `model_path/config.json` and return its top-level `block_size`
/// field, but ONLY when `model_type == "qwen3_5_mtp"`. This is a
/// deliberately narrow peek, not a general block-size reader, so a
/// same-named field in an unrelated drafter shape can never be
/// misinterpreted as a block-size hint.
///
/// Used by `resolve_draft_block_size` in the `mlxcel` binary crate's
/// `cli::speculative_args` module (not reachable from this doc comment,
/// `mlxcel-core` sits below `mlxcel` in the dependency graph) so the
/// operator-visible `--draft-block-size` default for an MTP drafter
/// reflects the specific checkpoint's own configured value (the published
/// `mlx-community/Qwen3.8-27B-MTP-bf16` declares `3`) rather than the flat
/// Gemma-4-derived constant (`4`) that was previously applied to every
/// `DrafterKind::Mtp` drafter regardless of family. Issue #1165 hardening:
/// the PR's own measurement showed block 3 (drafter-configured)
/// outperforming block 4 (the flat constant) on the published pairing
/// (16.48 vs 13.81 tok/s, 0.591 vs 0.465 acceptance, see
/// `docs/benchmark_results/versions/v0.5.2.md#qwen38-mtp-m1ultra-2026-08-16`), so shipping
/// the flat constant as the silent default was shipping the slower
/// measured configuration.
///
/// Returns `None` (falls back to the flat per-kind default) when the
/// config is missing, unparseable, not a Qwen 3.5 MTP drafter, or declares
/// no explicit `block_size` (the checkpoint then derives one from
/// `mtp_num_hidden_layers` at full load time, which this lightweight peek
/// does not replicate).
pub fn peek_qwen35_mtp_configured_block_size(model_path: &Path) -> Option<usize> {
    peek_configured_block_size_for(model_path, QWEN35_MTP_MODEL_TYPE)
}

/// Read `model_path/config.json` and return its top-level `block_size`
/// field, but ONLY when `model_type == "glm4_moe_lite_mtp"`, the same
/// narrow peek [`peek_qwen35_mtp_configured_block_size`] performs for its
/// family and for the same reason: `mlxcel split-mtp` writes the block size
/// the checkpoint was split for (`num_nextn_predict_layers + 1`, or
/// `--block-size`), and the operator-visible `--draft-block-size` default
/// should reflect that rather than the flat Gemma-4-derived constant.
///
/// Used by `resolve_draft_block_size` in the `mlxcel` binary crate.
pub fn peek_glm4_moe_lite_mtp_configured_block_size(model_path: &Path) -> Option<usize> {
    peek_configured_block_size_for(model_path, GLM4_MOE_LITE_MTP_MODEL_TYPE)
}

/// Default verify width of a Mellum MTP head at `model_path` (issue #3263):
/// a split `mellum_mtp` directory's `block_size` (upstream default 2), or
/// `num_nextn_predict_layers + 1` for a `mellum` checkpoint that declares its
/// bundled head. The verify replays each row as a classic decode step, so a
/// wider block only adds rejected steps. `None` for any other directory.
///
/// Used by: `resolve_draft_block_size` in the `mlxcel` binary crate.
pub fn peek_mellum_mtp_configured_block_size(model_path: &Path) -> Option<usize> {
    let bytes = fs::read(model_path.join("config.json")).ok()?;
    let config: serde_json::Value = serde_json::from_slice(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    )
    .ok()?;
    let as_usize = |value: Option<&serde_json::Value>| {
        value
            .and_then(serde_json::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    match config
        .get("model_type")
        .and_then(serde_json::Value::as_str)?
    {
        MELLUM_MTP_MODEL_TYPE => Some(as_usize(config.get("block_size")).unwrap_or(2)),
        MELLUM_MODEL_TYPE => as_usize(config.get("num_nextn_predict_layers"))
            .filter(|&depth| depth > 0)
            .map(|depth| depth + 1),
        _ => None,
    }
}

/// Derive Inkling's default verify width (`num_mtp_layers + 2`) from its
/// target-shaped config. Inkling deliberately has no drafter-only model_type.
pub fn peek_inkling_mtp_configured_block_size(model_path: &Path) -> Option<usize> {
    let config = inkling_mtp::InklingMtpConfig::from_dir(model_path).ok()?;
    Some(config.block_size())
}

/// Default verify width of the DSpark drafter bundled with the Inkling 2
/// checkpoint at `model_path` (issue #3374): its trained `block_size`, one
/// anchor and `block_size - 1` proposals. `None` for any other directory.
///
/// Used by: `resolve_draft_block_size` in the `mlxcel` binary crate.
pub fn peek_inkling2_dspark_configured_block_size(model_path: &Path) -> Option<usize> {
    inkling2_dspark::peek_configured_block_size(model_path)
}

/// The default verify width of a DFlash2 drafter at `model_path`: for the
/// Raon-1 mini one (issue #3436) [`raon_dflash2::DEFAULT_VERIFY_WIDTH`], for
/// a mixed-hidden one (issue #3771)
/// [`raon_dflash2::MIXED_HIDDEN_DEFAULT_VERIFY_WIDTH`], for a non-causal
/// Muse Glimmer one (issue #4133)
/// [`raon_dflash2::LAYER_OUTPUT_DEFAULT_VERIFY_WIDTH`], read with any
/// quantization block set aside. All are measured widths, not the
/// checkpoint's trained `block_size`, which verifies more rows than it
/// accepts. A DFlash2 config that does not parse keeps the
/// Raon width (the load reports why it fails); `None` for any other
/// directory.
///
/// Used by: `resolve_draft_block_size` in the `mlxcel` binary crate.
pub fn peek_raon_dflash2_default_block_size(model_path: &Path) -> Option<usize> {
    if let Some(config) = raon_dflash2::RaonDFlash2Config::from_dir(model_path) {
        return Some(config.default_verify_width());
    }
    // The width does not depend on how the weights are stored: a packed
    // `fractional_q4` drafter (the Glimmer 1.5 INT4 assistant, converted by
    // the binary crate's loader, issue #4133) reads its width with the
    // quantization block set aside.
    let mut json = raon_dflash2::RaonDFlash2Config::read_dir_json(model_path)?;
    if !raon_dflash2::RaonDFlash2Config::is_raon_dflash2_config(&json) {
        return None;
    }
    if let Some(root) = json.as_object_mut() {
        root.remove("quantization");
        root.remove("quantization_config");
    }
    Some(
        raon_dflash2::RaonDFlash2Config::from_json(&json)
            .map_or(raon_dflash2::DEFAULT_VERIFY_WIDTH, |c| {
                c.default_verify_width()
            }),
    )
}

/// Read the default verify width of an LFM2 DSpark drafter at `model_path`
/// (issue #1339): `min(block_size + 1, runtime_block_size)`, with a missing
/// `runtime_block_size` reading as the eight-row default
/// ([`dflash::DSPARK_DEFAULT_VERIFY_WIDTH`]).
///
/// Returns `None` for anything that is not a DSpark drafter (a plain DFlash
/// checkpoint included, whose `block_size` already counts the bonus row and
/// keeps the flat DFlash default), or when the config is missing or
/// unparseable. Same narrow-peek discipline as
/// [`peek_qwen35_mtp_configured_block_size`]: the DSpark `block_size` counts
/// proposals, so reading it as a verify width would run the drafter one row
/// short of its trained block.
///
/// Used by: `resolve_draft_block_size` in the `mlxcel` binary crate.
pub fn peek_dspark_configured_block_size(model_path: &Path) -> Option<usize> {
    let bytes = fs::read(model_path.join("config.json")).ok()?;
    let json: serde_json::Value = serde_json::from_slice(
        &mlxcel_model_spec::config::sanitize_config_json_bytes(&bytes),
    )
    .ok()?;
    if !dflash::is_dflash_drafter_config(&json) {
        return None;
    }
    let config = dflash::DFlashConfig::from_json(&json).ok()?;
    config.is_dspark().then(|| config.runtime_verify_width())
}

/// Reconcile the caller's `kind` choice with the drafter's actual
/// `config.json::model_type`.
///
/// Semantics:
///
/// - `kind == None`: auto-detect. Read `model_type`. If it maps to a known
///   kind via [`drafter_kind_by_model_type`], return that. Otherwise
///   return [`DEFAULT_DRAFTER_KIND`].
/// - `kind == Some(k)` and the drafter's `model_type` maps to a different
///   kind `expected`: emit `tracing::warn!` and **honor the explicit
///   choice** (`k`). The warning surfaces the mismatch so an operator
///   debugging weird draft behaviour can immediately see they may have
///   the wrong drafter; the choice itself is left to the caller because
///   they presumably know what they're doing.
/// - `kind == Some(k)` and the drafter's `model_type` either matches `k`
///   or is unknown: return `k` unchanged. This is the path Qwen 3.5
///   DFlash takes (`DFlashConfig` has no dedicated `model_type` field).
///
/// ## Deviation from upstream
///
/// Upstream `mlx-vlm` *overrides* the user's choice when it disagrees
/// with `model_type`. mlxcel intentionally honors the explicit choice
/// instead, because:
///
/// 1. The explicit CLI flag (`--draft-kind`) is a clear user signal that
///    should not be silently rewritten — silent overrides make failures
///    harder to attribute.
/// 2. A warning gives the operator enough information to course-correct
///    on the next run if the explicit choice was a mistake.
/// 3. The override-on-mismatch path would mask checkpoint corruption or
///    a `model_type` field that has drifted from convention; honoring
///    the explicit choice makes such drift fail closer to its source.
pub fn resolve_drafter_kind(
    model_path: &Path,
    kind: Option<DrafterKind>,
) -> Result<DrafterKind, DrafterError> {
    let model_type = peek_drafter_model_type(model_path)?;
    let expected = model_type
        .as_deref()
        .and_then(|mt| drafter_kind_by_model_type().get(mt).copied());

    if kind.is_none()
        && matches!(model_type.as_deref(), Some("inkling_mm_model" | "inkling"))
        && inkling_mtp::has_inkling_mtp_tensors(model_path)?
    {
        tracing::info!(
            drafter = %model_path.display(),
            resolved = %DrafterKind::Mtp,
            "Auto-detected Inkling MTP from model.mtp.layers.* tensors"
        );
        return Ok(DrafterKind::Mtp);
    }

    // An Inkling 2 checkpoint passed as its own drafter (issue #3374): its
    // bundled DSpark is a DFlash-kind drafter, detected by `mtp_config` and
    // `mtp.safetensors` as upstream's `load_drafter` does.
    if kind.is_none()
        && model_type
            .as_deref()
            .is_some_and(|mt| inkling2_dspark::INKLING2_MODEL_TYPES.contains(&mt))
        && inkling2_dspark::is_inkling2_dspark_dir(model_path)
    {
        tracing::info!(
            drafter = %model_path.display(),
            resolved = %DrafterKind::Dflash,
            "Auto-detected the Inkling 2 bundled DSpark drafter from mtp_config and mtp.safetensors"
        );
        return Ok(DrafterKind::Dflash);
    }

    // A `qwen4_exp` target checkpoint passed as its own drafter (issue
    // #2917): detected by the head's tensors, like Inkling above. An explicit
    // `--draft-kind mtp` on a checkpoint without them is refused by name; any
    // other explicit kind is honored without probing.
    if model_type
        .as_deref()
        .is_some_and(is_qwen4_exp_family_model_type)
        && matches!(kind, None | Some(DrafterKind::Mtp))
    {
        if has_qwen4_exp_mtp_tensors(model_path)? {
            tracing::info!(
                drafter = %model_path.display(),
                model_type = model_type.as_deref().unwrap_or_default(),
                resolved = %DrafterKind::Mtp,
                "Auto-detected the embedded MTP head of a qwen4_exp-family checkpoint from mtp.* \
                 tensors"
            );
            return Ok(DrafterKind::Mtp);
        }
        if kind == Some(DrafterKind::Mtp) {
            return Err(DrafterError::NoEmbeddedMtpHead {
                path: model_path.display().to_string(),
            });
        }
    }

    // A Nemotron-H target checkpoint passed as its own drafter (issue #3260):
    // `Mtp` only when the head's tensors exist. A conversion that dropped
    // them keeps the resolution it had, and is kept out of the generic
    // bundled-MTP rule below for that reason.
    if model_type
        .as_deref()
        .is_some_and(is_nemotron_h_target_model_type)
        && matches!(kind, None | Some(DrafterKind::Mtp))
        && has_nemotron_h_mtp_tensors(model_path)?
    {
        tracing::info!(
            drafter = %model_path.display(),
            model_type = model_type.as_deref().unwrap_or_default(),
            resolved = %DrafterKind::Mtp,
            "Auto-detected the embedded MTP head of a Nemotron-H checkpoint from mtp.* tensors"
        );
        return Ok(DrafterKind::Mtp);
    }

    // A DeepSeek-V4.1 checkpoint passed as its own drafter (issue #3262): its
    // bundled `mtp.*` DSpark stages are a DFlash-kind drafter, detected by the
    // last stage's `markov_head.*` tensors plus the config's stage count. This
    // arm MUST stay above the generic bundled-MTP block below: `deepseek_v41`
    // declares `num_nextn_predict_layers: 3`, so that generic rule would
    // otherwise capture the checkpoint and resolve it to `Mtp`, and the DSpark
    // head never loads under the correct kind. A split `deepseek_v41_dspark`
    // directory also lands here (its `model_type` marker alone is enough), for
    // the same reason.
    if kind.is_none() && is_deepseek_v41_dspark_dir(model_path) {
        tracing::info!(
            drafter = %model_path.display(),
            resolved = %DrafterKind::Dflash,
            "Auto-detected the DeepSeek-V4.1 bundled DSpark drafter from its mtp.* stages"
        );
        return Ok(DrafterKind::Dflash);
    }

    // Generic bundled-MTP detection (issue #2400). It sits after every
    // model-specific arm above (Gemma 4 assistant via the kind map, Inkling,
    // Inkling 2 DSpark, qwen4_exp, and the DeepSeek-V4.1 DSpark arm of issue
    // #3262) and only runs when the kind map has no entry, so a family that
    // carries its own bundled drafter is never captured here. `qwen4_exp` is
    // excluded explicitly because its dedicated arm intentionally keeps the
    // pre-#2917 resolution for a head-less conversion. A base checkpoint is a
    // native MTP source when its config declares an MTP depth (root or
    // `text_config`) or when it stores `mtp.*` tensors; a split drafter
    // directory already maps through `drafter_kind_by_model_type` and is
    // skipped by `expected.is_none()`.
    if kind.is_none()
        && expected.is_none()
        && !model_type
            .as_deref()
            .is_some_and(is_qwen4_exp_family_model_type)
        && !model_type
            .as_deref()
            .is_some_and(is_nemotron_h_target_model_type)
        && (config_declares_mtp_layers(model_path) || has_native_mtp_tensors(model_path)?)
    {
        tracing::info!(
            drafter = %model_path.display(),
            model_type = ?model_type,
            resolved = %DrafterKind::Mtp,
            "Auto-detected a base checkpoint's bundled MTP head from its config or mtp.* tensors"
        );
        return Ok(DrafterKind::Mtp);
    }

    match (kind, expected) {
        (None, Some(exp)) => {
            tracing::info!(
                drafter = %model_path.display(),
                model_type = ?model_type,
                resolved = %exp,
                "Auto-detected --draft-kind from drafter model_type"
            );
            Ok(exp)
        }
        (None, None) => {
            tracing::info!(
                drafter = %model_path.display(),
                model_type = ?model_type,
                resolved = %DEFAULT_DRAFTER_KIND,
                "Auto-detected --draft-kind using default fallback (no \
                 dedicated model_type in drafter config)"
            );
            Ok(DEFAULT_DRAFTER_KIND)
        }
        (Some(user), Some(exp)) if exp != user => {
            tracing::warn!(
                drafter = %model_path.display(),
                model_type = ?model_type,
                expected = %exp,
                got = %user,
                "Explicit --draft-kind disagrees with drafter model_type; \
                 honoring the explicit choice (see resolve_drafter_kind \
                 docs for rationale)"
            );
            Ok(user)
        }
        (Some(user), _) => Ok(user),
    }
}

/// Shared K/V tensors handed to an MTP-style drafter by the target.
///
/// Borrowed (`&'a MlxArray`) rather than owned so the target retains
/// ownership of its KV cache contents — the drafter is forbidden from
/// mutating them in place. This is foundational scaffolding; the exact
/// shape of the shared K/V transfer is finalised by sub-2 (Gemma 4
/// target-side speculative hooks). Until then, the slice carries the
/// upstream `[k_full, v_full, k_swa, v_swa]` four-tensor convention
/// (Gemma 4's last full-attention + last sliding-window-attention layer
/// K/V pair) so a placeholder drafter can wire in without further changes
/// to the trait surface.
///
/// No-op for DFlash and InternalMtp (both have their own KV cache).
pub struct SharedKv<'a> {
    /// Borrowed shared K/V tensors from the target. Layout finalised.
    pub tensors: &'a [&'a MlxArray],
}

impl<'a> SharedKv<'a> {
    /// Convenience constructor for tests and future drafter impls.
    pub fn new(tensors: &'a [&'a MlxArray]) -> Self {
        Self { tensors }
    }
}

// Manual Debug impl because `MlxArray` is an opaque FFI type that does not
// derive `Debug`. We render only the tensor count, which is the only
// scalar metadata callers reliably want in log lines (the array bodies
// themselves are GPU-resident and not safe to read on the dispatch
// thread).
impl<'a> std::fmt::Debug for SharedKv<'a> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedKv")
            .field("num_tensors", &self.tensors.len())
            .finish()
    }
}

/// Speculative drafter abstraction shared by MTP, DFlash, and InternalMtp
/// shapes.
///
/// The trait surface is **object-safe**: all returned references and
/// borrowed parameters use erased mlxcel-core types (`MlxArray`,
/// `KVCache`, `WeightMap`, `SamplingConfig`) rather than generic
/// associated types, so [`load_drafter`] can return `Box<dyn Drafter>`.
///
/// ### Method matrix
///
/// | Method                | MTP                              | DFlash                          | InternalMtp                     |
/// |-----------------------|----------------------------------|---------------------------------|---------------------------------|
/// | [`bind`]              | required                         | required                        | required                        |
/// | [`set_shared_kv`]     | required                         | no-op (default)                 | no-op (default)                 |
/// | [`set_shared_kv_batched`] | required for B>1 MTP         | no-op (default)                 | no-op (default)                 |
/// | [`make_cache`]        | empty vec (default)              | required (own KV cache)         | required (own KV cache)         |
/// | [`reset`]             | no-op (default)                  | required                        | required                        |
/// | [`draft_block`]       | K autoregressive forwards        | single masked forward           | K autoregressive forwards       |
/// | [`sanitize`]          | drop assistant-specific keys     | drop `mtp.*` from target ckpts  | pass-through (handled upstream) |
///
/// Default no-op methods let each concrete impl focus on only the
/// methods it actually overrides, while the round-loop drivers can call
/// the full surface uniformly without `match`-on-kind dispatch.
///
/// [`bind`]: Drafter::bind
/// [`set_shared_kv`]: Drafter::set_shared_kv
/// [`make_cache`]: Drafter::make_cache
/// [`reset`]: Drafter::reset
/// [`draft_block`]: Drafter::draft_block
/// [`sanitize`]: Drafter::sanitize
/// Per-component wall-clock attribution for one drafter's `draft_block`
/// steps (issue #1185, Phase 0).
///
/// ## The measurement problem this type exists to state honestly
///
/// MLX is lazily evaluated. Inside a drafter step the only synchronization
/// is the `eval` before the sampled id is read back to the host, so timing
/// the stages as written attributes almost everything to that last bucket:
/// the earlier timers measure graph *construction*, not the GPU work they
/// name. A profile collected that way is not wrong, it just does not
/// answer "which component dominates".
///
/// So there are two modes, and the log line says which one produced the
/// numbers:
///
/// - **Default (no extra syncs).** `total_ms` is the honest per-step cost,
///   identical to what the round loop already charges as `draft_ms`. The
///   component fields are graph-build time and are reported for
///   completeness, not for ranking.
/// - **`MLXCEL_MTP_DRAFT_PROFILE=1`.** Each component evaluates before the
///   next begins, so its timer captures its own GPU work and the split is
///   real. The cost is that the syncs break pipelining, so `total_ms` in
///   this mode runs *above* the unprofiled step cost. The gap between the
///   two totals is itself the measurement: it is what pipelining buys.
///
/// Ranking Phases 1 through 4 of #1185 needs the profiled split; quoting a
/// step cost needs the unprofiled total. Neither number substitutes for
/// the other, and reporting one as the other is the error this doc exists
/// to prevent.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftForwardCost {
    /// Token id upload plus the borrowed target embedding lookup.
    pub ids_ms: f64,
    /// Everything from the pre-FC norms through the decoder layers and the
    /// final norm.
    pub layers_ms: f64,
    /// The borrowed target LM head projection.
    pub lm_head_ms: f64,
    /// Last-position slice plus `fused_sample`.
    pub sample_ms: f64,
    /// `eval` plus the `item_i32` device-to-host readback.
    pub readback_ms: f64,
}

impl DraftForwardCost {
    pub fn components_ms(&self) -> f64 {
        self.ids_ms + self.layers_ms + self.lm_head_ms + self.sample_ms + self.readback_ms
    }

    pub fn merge(&mut self, other: &Self) {
        self.ids_ms += other.ids_ms;
        self.layers_ms += other.layers_ms;
        self.lm_head_ms += other.lm_head_ms;
        self.sample_ms += other.sample_ms;
        self.readback_ms += other.readback_ms;
    }

    /// Name of the largest component.
    pub fn dominant(&self) -> &'static str {
        [
            ("ids", self.ids_ms),
            ("layers", self.layers_ms),
            ("lm_head", self.lm_head_ms),
            ("sample", self.sample_ms),
            ("readback", self.readback_ms),
        ]
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(name, _)| name)
        .unwrap_or("none")
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DraftStepProfile {
    /// `draft_block` steps folded into [`Self::step`].
    pub steps: usize,
    /// Component split for the `draft_block` steps.
    pub step: DraftForwardCost,
    /// Drafter forwards outside `draft_block`: the accept hook's append
    /// forward and the prefill seed. Counted separately because the round
    /// loop charges them to a different bucket (`accept_hook_ms`) and
    /// folding them into the step split makes the components sum above the
    /// step total, which is exactly the accounting error this field exists
    /// to prevent.
    pub other_forwards: usize,
    /// Component split for those non-step forwards.
    pub other: DraftForwardCost,
    /// Wall-clock across `draft_block` steps, measured end to end rather
    /// than as the sum of [`Self::step`]'s components, so a gap between the
    /// two is visible instead of silently absorbed.
    pub total_ms: f64,
    /// Whether the components were separated by explicit `eval` calls. When
    /// false, treat the component fields as graph-build time only.
    pub synchronized: bool,
}

impl DraftStepProfile {
    /// Mean `draft_block` step cost, or 0 when nothing was measured.
    pub fn per_step_ms(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.total_ms / self.steps as f64
        }
    }

    /// Fold `other` into `self`. `synchronized` is sticky-false: mixing a
    /// profiled run with an unprofiled one yields the weaker claim.
    pub fn merge(&mut self, other: &Self) {
        self.steps += other.steps;
        self.step.merge(&other.step);
        self.other_forwards += other.other_forwards;
        self.other.merge(&other.other);
        self.total_ms += other.total_ms;
        self.synchronized = self.synchronized && other.synchronized;
    }

    /// Name of the largest step component, or `None` when nothing was
    /// measured or the split is not trustworthy.
    pub fn dominant_component(&self) -> Option<&'static str> {
        if self.steps == 0 || !self.synchronized {
            return None;
        }
        Some(self.step.dominant())
    }
}

/// `MLXCEL_MTP_DRAFT_PROFILE`: evaluate each drafter-step component before
/// the next begins, so [`DraftStepProfile`]'s split is real GPU time
/// rather than graph-build time.
///
/// Off by default because the extra syncs break pipelining and inflate the
/// step cost. Read once per process.
pub fn draft_step_profiling_enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("MLXCEL_MTP_DRAFT_PROFILE")
            .map(|v| {
                let v = v.trim().to_ascii_lowercase();
                matches!(v.as_str(), "1" | "true" | "yes" | "on")
            })
            .unwrap_or(false)
    })
}

/// One live row of a [`Drafter::draft_rows`] call.
pub struct RowDraftInput<'a> {
    /// The row's index in the window [`Drafter::begin_rows`] opened.
    pub row: usize,
    pub last_bonus: i32,
    /// Committed rows left out just before `hidden`, because the newest
    /// [`Drafter::context_window`] rows make them invisible. Nonzero only when
    /// `hidden` holds at least that many rows.
    pub skipped: usize,
    /// `[1, S, dim]` target hidden rows committed since the row's last draft.
    pub hidden: &'a MlxArray,
}

/// What [`Drafter::draft_rows`] proposes, unevaluated.
pub struct RowDrafts {
    /// `[rows, block_size - 1]` int32 proposals.
    pub tokens: UniquePtr<MlxArray>,
    /// `[rows]` int32 flags, 0 where a row's draft scores were not finite.
    pub finite: UniquePtr<MlxArray>,
}

pub trait Drafter {
    /// Bind the drafter to its target for embed and LM-head resolution.
    ///
    /// Both shapes use this: MTP captures the target's `embed_tokens` and
    /// the bonus-token RoPE position so cross-attention queries can be
    /// rotated at the right absolute position; DFlash uses the target
    /// only to size the per-layer hidden concatenation. The trait takes
    /// `&dyn LanguageModel` so the caller can pass any concrete model
    /// (text or VLM) without monomorphisation.
    ///
    /// Returns `Err` if the target lacks a feature the drafter needs
    /// (e.g. no `embed_tokens` override for MTP).
    fn bind(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError>;

    /// Validate that this drafter is compatible with the supplied target
    /// **before** [`Self::bind`] is called.
    ///
    /// This is the dimension/vocabulary compatibility gate. The MTP
    /// assistant drafter consumes the target's last backbone hidden state
    /// concatenated with the target's token embeddings as a
    /// `2 × backbone_hidden_size` input, so its `backbone_hidden_size` MUST
    /// equal the target's text hidden size and its LM-head vocabulary MUST
    /// match the target vocabulary. A mismatched pairing (e.g. a 12B Unified
    /// target fed an assistant built for a different backbone) would either
    /// crash deep inside the first `draft_block` matmul or — worse — produce
    /// silently wrong drafts. Catching it here yields a clear, actionable
    /// operator error at dispatch time instead.
    ///
    /// The default implementation is a no-op (`Ok(())`); shapes that do not
    /// require a strict dimension match (DFlash, InternalMtp) keep the
    /// default. Concrete MTP drafters override this to compare
    /// `backbone_hidden_size` / vocab against the bound target.
    #[allow(unused_variables)]
    fn validate_target_compat(&self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }

    /// Inform the drafter of the target's freshly-captured shared K/V
    /// tensors at the start of a new draft block.
    ///
    /// **MTP-only.** Default implementation is a no-op so DFlash and
    /// InternalMtp do not need to override.
    ///
    /// - `shared_kv`: borrowed shared K/V tensors from the target's
    ///   last full-attention and last sliding-window layers.
    /// - `kv_offset`: absolute position offset of the shared K/V slice
    ///   in the target's KV cache (used to RoPE-rotate the drafter's
    ///   cross-attention queries at the bonus token's absolute position).
    /// - `position`: absolute position of the bonus token whose
    ///   prediction the drafter is extending.
    /// - `left_padding`: per-row left-padding extent in the shared K/V
    ///   (used by the batched MTP path; B=1 callers pass 0).
    #[allow(unused_variables)]
    fn set_shared_kv(
        &mut self,
        shared_kv: SharedKv<'_>,
        kv_offset: usize,
        position: usize,
        left_padding: usize,
    ) -> Result<(), DrafterError> {
        Ok(())
    }

    /// Batched variant of [`Self::set_shared_kv`] that preserves per-row
    /// cache positions and padding metadata.
    ///
    /// **MTP-only.** The default collapses per-row metadata to scalar
    /// maxima and calls [`Self::set_shared_kv`], preserving compatibility
    /// for non-batched drafters and tests. Concrete B>1 MTP drafters should
    /// override this so masks and RoPE anchors use each row's logical
    /// position instead of the longest row's value.
    ///
    /// - `kv_offset_per_row`: logical per-row post-rollback cache offsets.
    /// - `position_per_row`: per-row frozen bonus-token RoPE anchors.
    /// - `kv_valid_len_per_row`: per-row valid prefix lengths in the shared
    ///   K/V slabs.
    /// - `left_padding_per_row`: per-row left-padding extents in the shared
    ///   K/V slabs.
    #[allow(unused_variables)]
    fn set_shared_kv_batched(
        &mut self,
        shared_kv: SharedKv<'_>,
        kv_offset_per_row: &[usize],
        position_per_row: &[usize],
        kv_valid_len_per_row: &[usize],
        left_padding_per_row: &[usize],
    ) -> Result<(), DrafterError> {
        let kv_offset = kv_offset_per_row.iter().copied().max().unwrap_or(0);
        let position = position_per_row.iter().copied().max().unwrap_or(0);
        let left_padding = left_padding_per_row.iter().copied().max().unwrap_or(0);
        self.set_shared_kv(shared_kv, kv_offset, position, left_padding)
    }

    /// Create the drafter's own KV cache (one slot per drafter layer).
    ///
    /// **DFlash- and InternalMtp-only.** Default returns an empty `Vec`
    /// because MTP has no own KV cache — its only recurrent state is the
    /// target's last hidden, projected through `post_projection`.
    fn make_cache(&self) -> Vec<KVCache> {
        Vec::new()
    }

    /// Prefill a **stateful** MTP drafter's own cache from the target's
    /// prompt hidden states, and compute its first seed proposal.
    ///
    /// **Qwen 3.5 MTP only.** The Qwen MTP head accumulates one cache entry
    /// per emitted target position; its history begins with the shifted
    /// prompt (`prompt_tokens[1..] ++ first_bonus`) paired with the target's
    /// post-final-norm hidden for the whole prompt (`[1, P, H]`). The MTP
    /// round loop calls this once, on the first round of a session, and only
    /// when the target advertised a full prompt hidden
    /// ([`crate::speculative::mtp::target::MtpVerifyOutput::verify_hidden_full`]).
    /// Stateless drafters (Gemma 4 assistant, DFlash) keep the no-op
    /// default; a hook failure degrades draft quality only — the round loop
    /// logs and continues with an empty drafter history.
    #[allow(unused_variables)]
    fn prefill_from_target_hidden(
        &mut self,
        prompt_tokens: &[i32],
        hidden: &MlxArray,
        first_bonus: i32,
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<(), DrafterError> {
        Ok(())
    }

    /// Per-component attribution for the drafter steps run so far, when
    /// this drafter collects it (issue #1185, Phase 0).
    ///
    /// `None` is "this drafter does not instrument its step", not "the
    /// step was free". Only the Qwen 3.5 MTP drafter implements it today;
    /// the round loop logs whatever it gets and omits the fields
    /// otherwise, so adding a second implementation needs no round-loop
    /// change.
    fn draft_profile(&self) -> Option<DraftStepProfile> {
        None
    }

    /// Whether this drafter proposes from the token context alone and never
    /// reads the target's hidden states, so the engine's token-only round
    /// loop (`engine::DirectEngine::generate_with_drafter`) can drive it over
    /// any model. Prompt lookup is such a drafter; the MTP and DFlash heads
    /// are not.
    fn drafts_from_tokens_only(&self) -> bool {
        false
    }

    /// Whether the token-only round loop may pipeline its next round without
    /// a proposal: submit that one-token forward from the still-unread
    /// target token, before the host knows it. The round after a pipelined
    /// one cannot carry a proposal (its lookup ran on a context that lacked
    /// the in-flight token), so a drafter says yes only when a proposal is
    /// unlikely to be lost. Asked after a [`Self::draft_block`] that returned
    /// nothing. The default never pipelines.
    fn pipelines_plain_rounds(&self) -> bool {
        false
    }

    /// The round loop asked [`Self::draft_block`] for a proposal but runs no
    /// forward for that call (it reads the in-flight step instead and asks
    /// again next round): undo whatever per-round accounting the call did.
    /// The default keeps none.
    #[allow(unused_variables)]
    fn retract_draft(&mut self, draft: &[i32]) {}

    /// Extend a **stateful** MTP drafter's cache after a verify round.
    ///
    /// **Qwen 3.5 MTP only.** Called by the MTP round loop after the
    /// speculative walk and the target-side rollback, with the target's full
    /// post-final-norm verify hidden (`[1, block, H]`, one slot per verify
    /// position), the round's draft proposals, the walk's `accepted` count,
    /// and the emitted `new_tokens`. The drafter trims the rejected in-round
    /// cache tail, appends the accepted tokens (paired with the target's
    /// true hidden), and precomputes the next round's seed proposal.
    /// Stateless drafters keep the no-op default; failures degrade draft
    /// quality only.
    #[allow(unused_variables)]
    fn accept_verified_tokens(
        &mut self,
        verify_hidden: &MlxArray,
        draft_tokens: &[i32],
        accepted: usize,
        new_tokens: &[i32],
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<(), DrafterError> {
        Ok(())
    }

    /// Whether [`Self::extend_history`] keeps this drafter's own history in
    /// step with the target after classic decode steps that no round drafted
    /// (issue #3425). The MTP round loop falls back to classic decode only
    /// for a drafter that says yes. The default says no.
    fn extends_history_without_draft(&self) -> bool {
        false
    }

    /// Append target-emitted tokens that no round drafted: the classic decode
    /// steps the MTP round loop ran instead of a round (issue #3425).
    /// `hidden` (`[1, n, H]`) holds the target's hidden at each step's input
    /// position and `tokens` (`n` ids) the token each step emitted, so row
    /// `i` pairs with `tokens[i]` as [`Self::accept_verified_tokens`] pairs a
    /// verify row with the token after it. The drafter appends them and
    /// precomputes the next round's seed. Called only when
    /// [`Self::extends_history_without_draft`] is true; failures degrade
    /// draft quality only.
    #[allow(unused_variables)]
    fn extend_history(
        &mut self,
        hidden: &MlxArray,
        tokens: &[i32],
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<(), DrafterError> {
        Err(DrafterError::DraftFailed {
            reason: "this drafter has no history to extend".to_string(),
        })
    }

    /// Reset the drafter's own KV cache between full generation calls.
    ///
    /// **DFlash- and InternalMtp-only** by original design; this trait
    /// default (`Ok(())`, a no-op) is what the Gemma 4 assistant MTP
    /// drafter uses, since it has no own KV cache to reset (shares K/V from
    /// the target instead). The Qwen 3.5 MTP drafter (issue #1165) is the
    /// exception: it DOES own accumulated KV history and overrides this to
    /// destroy it on every reset (see `Qwen35MtpDraftModel::reset`), so
    /// "default no-op for MTP" no longer holds for every `DrafterKind::Mtp`
    /// implementation, only for the ones that do not override it.
    #[allow(unused_variables)]
    fn reset(&mut self, target: &dyn LanguageModel) -> Result<(), DrafterError> {
        Ok(())
    }

    /// Target-layer hidden states this drafter expects for DFlash.
    ///
    /// DFlash checkpoints carry their own `target_layer_ids` in
    /// `config.json`; larger Qwen 3.5 drafts use a different capture list
    /// than the 4B default. The round-loop and server prefill paths consult
    /// this optional slice to pass the checkpoint-specific list through the
    /// target verify hooks. Non-DFlash drafters return `None`.
    fn dflash_target_layer_ids(&self) -> Option<&[usize]> {
        None
    }

    /// The vocabulary a DFlash-family drafter proposes token ids in, as its
    /// `config.json` declares it (`vocab_size`), when known (issue #3261).
    ///
    /// A proposal is embedded by the target during the verify forward, so a
    /// target whose own gate admits more than one drafter family compares
    /// this with its vocabulary and refuses a mismatch by name. `None`, the
    /// default, leaves that check unmeasured rather than guessed.
    ///
    /// Used by: the server and offline DFlash drivers for the Qwen3 and
    /// Llama targets (`DFlashTargetModel::drafter_pairing_error`).
    fn dflash_vocab_size(&self) -> Option<usize> {
        None
    }

    /// Drafter checkpoint's configured speculative block size, when known.
    ///
    /// MTP uses this to mirror upstream adaptive block sizing: a user may
    /// request a larger `--draft-block-size`, but Gemma-style assistants
    /// start at their configured depth and only expand after recent
    /// acceptance proves the configured prefix is usually fully accepted.
    fn configured_block_size(&self) -> Option<usize> {
        None
    }

    /// Whether the drafter should always honor a user-requested block size
    /// instead of using the adaptive configured-depth warm-up.
    ///
    /// Upstream Qwen 3.5 MTP sets `prefer_requested_block_size = True`.
    /// Gemma 4 assistant leaves this false.
    fn prefer_requested_block_size(&self) -> bool {
        false
    }

    /// Whether the draft is a function of the context alone (no sampler
    /// draws), so the DFlash round loop may accept it under sampling by
    /// sampling each verify row and comparing (issue #3436; see
    /// `dflash::sampled_verify`). The default keeps the argmax walk.
    fn supports_sampled_verify(&self) -> bool {
        false
    }

    /// How many of the newest context positions this drafter keeps, when it
    /// keeps a bounded window (the Raon DFlash2 drafter's
    /// `swa_window_size`, issue #3436). A target may then capture only that
    /// many of the newest prompt rows at prefill and report the rest through
    /// [`Self::skip_context`]. `None` (the default) wants every row.
    fn context_window(&self) -> Option<usize> {
        None
    }

    /// The first hidden handed to a draft call after [`Self::reset`] starts
    /// `positions` rows into the prompt, because the target captured only
    /// the newest [`Self::context_window`] rows. A drafter that tracks
    /// absolute positions advances past them; the default ignores it.
    #[allow(unused_variables)]
    fn skip_context(&mut self, positions: usize) {}

    /// Whether this drafter can only draft under an argmax sampler.
    ///
    /// The LFM2 DSpark drafter (issue #1339) chains its block through a
    /// Markov head trained for greedy decoding and has no stochastic
    /// acceptance rule, so any request with `temperature > 0` and
    /// `top_k != 1` must be served by classic decode. Dispatch reads this
    /// before taking the drafter and declines with one named log line; a
    /// drafter that is asked anyway answers
    /// [`DrafterError::GreedyOnly`]. Every other drafter keeps the default.
    fn greedy_only(&self) -> bool {
        false
    }

    /// Whether this drafter is a DSpark drafter on the DFlash backbone: an
    /// LFM2 / LFM2.5 one (issue #1339), or a Red Hat Speculators or OpenBMB
    /// one for a dense Qwen3 or Llama target (issue #3261).
    ///
    /// DSpark and the Qwen 3.5 DFlash drafters share [`DrafterKind::Dflash`],
    /// one loader and one round loop, and differ in the target they can read:
    /// a DSpark `fc` projection is sized for the residual streams of the
    /// target it was published against (LFM2's, in the case this gate was
    /// written for), a DFlash one for Qwen 3.5's. The server's DFlash
    /// target gate reads this to refuse an LFM2 target paired with a plain
    /// DFlash drafter before any forward runs. [`Self::validate_target_compat`]
    /// cannot make that call itself: it sees the target as a
    /// [`LanguageModel`], which carries no architecture string, so a DFlash
    /// drafter has no way to tell an LFM2 target from the Qwen 3.5 one it was
    /// published for. Left unrefused, the pairing lands as an MLX shape throw
    /// inside the drafter forward, and an MLX C++ exception crossing the cxx
    /// bridge aborts the process instead of failing the request.
    fn is_dspark(&self) -> bool {
        false
    }

    /// Whether this drafter is the Muse Glimmer assistant (issue #1343).
    ///
    /// Same role as [`Self::is_dspark`] for the third DFlash-family drafter:
    /// its `encoder.fc` reads the Muse Glimmer residual streams at a width
    /// no other target produces, and a Muse target can run no other
    /// drafter, so the server's DFlash target gate reads this to refuse a
    /// mismatched pairing by name before any forward runs.
    fn is_muse_assistant(&self) -> bool {
        false
    }

    /// Whether this drafter is a Poolside Laguna DFlash drafter (issue #1351).
    ///
    /// Same role as [`Self::is_dspark`]: its `fc` reads five Laguna residual
    /// streams through `aux_hidden_norms`, and a Laguna target can run no
    /// other DFlash-family drafter, so the server's DFlash target gate reads
    /// this to refuse a mismatched pairing by name before any forward runs.
    fn is_laguna_dflash(&self) -> bool {
        false
    }

    /// Whether this drafter is the DSpark drafter bundled with an Inkling 2
    /// checkpoint (issue #3374). Same role as [`Self::is_laguna_dflash`]: it
    /// reads Inkling 2 pre-layer captures, so the target gate pairs it with
    /// an Inkling 2 target only.
    fn is_inkling2_dspark(&self) -> bool {
        false
    }

    /// Whether this drafter is the DSpark drafter bundled with a DeepSeek-V4.1
    /// checkpoint (issue #3262). Same role as [`Self::is_inkling2_dspark`]: its
    /// stage `main_proj` reads the HyperConnection-mean captures of the V4.1
    /// layers it taps, so the target gate pairs it with a DeepSeek-V4.1 target
    /// only. It is not [`Self::is_dspark`]: that flag keeps naming the LFM2 /
    /// LFM2.5 and dense Qwen3 / Llama DSpark drafters, which this one does not
    /// share a target width with.
    fn is_deepseek_v41_dspark(&self) -> bool {
        false
    }

    /// Whether this drafter is the Raon-1 mini DFlash2 speculator (issue
    /// #3436). Same role as [`Self::is_laguna_dflash`]: its `fc` reads the
    /// four mHC streams of five Raon layers, so the target gate pairs it with
    /// a Raon-1 mini target only.
    fn is_raon_dflash2(&self) -> bool {
        false
    }

    /// Whether this drafter is a DFlash2 drafter whose `fc` reads one
    /// `hidden_size` row per tap layer: the layer's output collapsed by the
    /// target's hyper-connection mixer (the SpecForge Qwen4-35B-A3B drafter,
    /// issue #3771), or the residual output of a single-stream target that
    /// declares `LanguageModel::feeds_dflash2_layer_outputs` (the Muse
    /// Glimmer DFlash2 drafters, issue #4133). Same role as
    /// [`Self::is_raon_dflash2`]: the target gate pairs it with a `qwen4_exp`
    /// or Muse Glimmer target only, the drafter's own width checks tell those
    /// two apart, and a Raon-1 mini target never admits it.
    fn is_mixed_hidden_dflash2(&self) -> bool {
        false
    }

    /// Whether [`Self::draft_block_batched`] serves a B > 1 window. `true`
    /// keeps every drafter that predates the hook on the batched burst its
    /// target allows; a B = 1 drafter (the DFlash2 one, issue #4133) says
    /// `false`, so a target that runs batched windows for another drafter
    /// (Muse Glimmer's assistant, issue #4132) keeps this one on its B = 1
    /// burst instead of failing the window at the first draft.
    fn drafts_batched(&self) -> bool {
        true
    }

    /// Whether [`Self::draft_rows`] serves a window whose rows hold separate
    /// contexts (issue #4260), which the round loop over per-row target
    /// caches (`dflash::round_loop_rows`) needs.
    fn drafts_rows(&self) -> bool {
        false
    }

    /// Start a window of `rows` rows with empty contexts. Called after
    /// [`Self::reset`]; the next `reset` ends it.
    fn begin_rows(&mut self, _rows: usize) {}

    /// Draft `block_size - 1` tokens for each of `rows`, which are the rows of
    /// the window still running, in ascending order. Each brings the hidden
    /// rows it committed since its previous draft, so the counts differ. The
    /// default refuses; see [`Self::drafts_rows`].
    fn draft_rows(
        &mut self,
        rows: &[RowDraftInput<'_>],
        _block_size: usize,
        _sampler: &crate::generate::SamplingConfig,
    ) -> Result<RowDrafts, DrafterError> {
        Err(DrafterError::DraftFailed {
            reason: format!(
                "draft_rows not implemented for kind = {:?} ({} rows)",
                self.kind(),
                rows.len()
            ),
        })
    }

    /// Produce a draft block of proposal tokens.
    ///
    /// Semantics are kind-specific:
    ///
    /// - **MTP**: `K = block_size` autoregressive small forwards. `hidden`
    ///   carries the target's last hidden, used as the single recurrent
    ///   state alongside the bonus token's embedding. Returns
    ///   `block_size` proposal tokens.
    /// - **DFlash**: a single masked forward with `block_size`
    ///   placeholder positions. `hidden` carries the multi-layer
    ///   concatenation of the target's captured layer hiddens (e.g.,
    ///   layers `[1, 8, 15, 22, 29]` for Qwen 3.5). Returns
    ///   `block_size - 1` proposal tokens (the first masked position is
    ///   used as scaffolding for the rest of the block).
    /// - **InternalMtp**: K autoregressive forwards driven by the
    ///   target's built-in `mtp.layers.0.*` head. `hidden` is the
    ///   target's last hidden.
    ///
    /// - `last_bonus`: the verified bonus token whose prediction the
    ///   drafter is extending (the right-most token from the previous
    ///   round).
    /// - `hidden`: optional target-hidden input. `None` is permitted at
    ///   bring-up time for tests; concrete drafters reject `None` if
    ///   their kind requires the hidden state.
    /// - `block_size`: caller's target draft block length.
    /// - `sampler`: sampling configuration applied to each proposal step.
    ///
    /// Note: token type is `i32` to match
    /// [`LanguageModel::eos_token_ids`] /
    /// `generated_tokens: Vec<i32>` throughout the crate.
    fn draft_block(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<Vec<i32>, DrafterError>;

    /// Propose a draft **tree** rather than a chain.
    ///
    /// The default wraps [`Self::draft_block`] into a linear tree, so every
    /// drafter can serve the tree path from day one and a drafter that
    /// branches overrides this. That degenerate case is not just a
    /// convenience: it is what makes the tree wiring testable, because a
    /// linear tree must produce byte-identical output to the chain path it
    /// subsumes, and any divergence is the wiring rather than the topology
    /// (issue #1204).
    ///
    /// Branching needs a confidence signal the drafter already computes and
    /// discards: its per-step logits are reduced to an argmax today, and the
    /// runner-up at an uncertain step is exactly the alternative worth
    /// spending a verify position on.
    fn draft_tree(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<crate::speculative::mtp::tree::DraftTree, DrafterError> {
        let drafts = self.draft_block(last_bonus, hidden, block_size, sampler)?;
        Ok(crate::speculative::mtp::tree::DraftTree::linear(
            last_bonus, &drafts,
        ))
    }

    /// Produce a draft block as a device-side token array.
    ///
    /// DFlash can feed proposal tokens directly into the target verify graph,
    /// matching the upstream `mx.concatenate([bonus, draft_tokens])` path and
    /// avoiding an early device→host synchronization before verify. The
    /// default preserves compatibility for other drafters by falling back to
    /// [`Self::draft_block`] and rebuilding a `[1, K]` int32 array.
    ///
    /// Used by: DFlash round loop; non-DFlash drafters use the default bridge.
    fn draft_block_array(
        &mut self,
        last_bonus: i32,
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<UniquePtr<MlxArray>, DrafterError> {
        let tokens = self.draft_block(last_bonus, hidden, block_size, sampler)?;
        Ok(crate::ffi::from_slice_i32(
            &tokens,
            &[1, tokens.len() as i32],
        ))
    }

    /// Produce a batched draft block of proposal tokens (B > 1).
    ///
    /// Mirrors [`Self::draft_block`] but accepts a per-row bonus slice and
    /// a `[B, T, dim]` hidden tensor. Returns a per-row proposal matrix:
    /// `out[r]` is the proposal sequence for row `r`, with length
    /// `block_size - 1` (DFlash) or `block_size` (MTP / InternalMtp).
    ///
    /// ** (DFlash B>1 path)**: implemented by `DFlashDrafter`.
    /// MTP / InternalMtp drafters return [`DrafterError::DraftFailed`] by
    /// default — their batched paths land in their own respective sub-issues.
    ///
    /// - `last_bonus`: per-row bonus tokens, length `B`.
    /// - `hidden`: optional target-hidden input with leading batch dim
    ///   `B`. `None` is permitted at bring-up time for tests; concrete
    ///   batched drafters reject `None` if their kind requires the
    ///   hidden state.
    /// - `block_size`: caller's target draft block length.
    /// - `sampler`: sampling configuration applied to each proposal step.
    ///
    /// Default implementation returns
    /// [`DrafterError::DraftFailed`] with a "batched-not-implemented"
    /// message so drafters opt in to batched support explicitly.
    #[allow(unused_variables)]
    fn draft_block_batched(
        &mut self,
        last_bonus: &[i32],
        hidden: Option<&MlxArray>,
        block_size: usize,
        sampler: &crate::generate::SamplingConfig,
    ) -> Result<Vec<Vec<i32>>, DrafterError> {
        Err(DrafterError::DraftFailed {
            reason: format!(
                "draft_block_batched not implemented for kind = {:?}; \
                 B > 1 path requires per-drafter override",
                self.kind()
            ),
        })
    }

    /// Drop weight keys that this drafter kind must not carry into
    /// runtime (mutates `weights` in place).
    ///
    /// Examples by kind:
    ///
    /// - **MTP**: drop assistant-specific keys that the upstream
    ///   `Gemma4AssistantDraftModel.sanitize` removes.
    /// - **DFlash**: drop the target's `mtp.*` keys when reusing a
    ///   Qwen 3.5 / 3.6 checkpoint that carries an internal MTP head
    ///   the runtime path is not going to use. Matches
    ///   https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/qwen3_5.py#L308-L313
    ///   (`weights.pop("lm_head.weight", None)` and friends).
    /// - **InternalMtp**: pass-through. The actual `mtp.*` extraction
    ///   happens sub-B *before* the drafter sees
    ///   the weight map.
    fn sanitize(&mut self, weights: &mut WeightMap) -> Result<(), DrafterError>;

    /// Returns the kind of this drafter. Useful for diagnostic logging
    /// and for round-loop dispatch when the driver does not already know
    /// which kind it received from [`load_drafter`].
    fn kind(&self) -> DrafterKind;
}

/// Returned by [`load_drafter`].
///
/// Yields a boxed trait object plus the resolved [`DrafterKind`]. Callers
/// should use the returned kind for downstream dispatch rather than
/// trusting any original kind argument, because [`resolve_drafter_kind`]
/// may have overridden the user's choice.
pub type LoadedDrafter = (Box<dyn Drafter>, DrafterKind);

/// Factory entrypoint: load a drafter from a model directory, reconciling
/// the caller's optional `kind` with the drafter's `config.json`.
///
/// The signature is final and downstream sub-issues
/// fill in their concrete arms in this function. Until those arms land,
/// each variant returns [`DrafterError::NotYetImplemented`] referencing
/// the responsible sub-issue, so the round-loop driver and the CLI
/// flag plumbing (sub-7) can wire against this signature today.
///
/// Auto-detection (`kind == None`) is delegated to
/// [`resolve_drafter_kind`].
pub fn load_drafter(path: &Path, kind: Option<DrafterKind>) -> Result<LoadedDrafter, DrafterError> {
    let resolved = resolve_drafter_kind(path, kind)?;
    match resolved {
        DrafterKind::Dflash => {
            // Three concrete families share the kind and the round loop. The
            // Muse Glimmer assistant (issue #1343) and the Poolside Laguna
            // drafter (issue #1351: fused qkv, per-head gate, sliding-window
            // context) declare their own `model_type`; everything else (Qwen
            // 3.5 DFlash, LFM2 DSpark) loads through `DFlashDrafter`.
            let model_type = peek_drafter_model_type(path)?;
            // The DeepSeek-V4.1 bundled DSpark drafter (issue #3262) is built
            // by the binary crate: its stages reuse the V4.1 decoder block,
            // attention, MoE and HyperConnections, which core cannot name.
            // Refuse it by name before any of the fallbacks below, or a
            // `deepseek_v41` target checkpoint would reach `DFlashDrafter`
            // and fail on an inventory of Qwen-shaped weights.
            if is_deepseek_v41_dspark_dir(path) {
                return Err(DrafterError::BinaryCrateDrafter {
                    model_type: model_type
                        .clone()
                        .unwrap_or_else(|| "deepseek_v41".to_string()),
                });
            }
            if model_type.as_deref() == Some(dflash::MUSE_ASSISTANT_MODEL_TYPE) {
                let drafter = dflash::MuseAssistantDrafter::load(path)?;
                return Ok((Box::new(drafter), resolved));
            }
            if raon_dflash2::RaonDFlash2Config::is_raon_dflash2_dir(path) {
                let drafter = raon_dflash2::RaonDFlash2Drafter::load(path)?;
                return Ok((Box::new(drafter), resolved));
            }
            if laguna_dflash::LagunaDFlashConfig::is_laguna_dflash_dir(path) {
                let drafter = laguna_dflash::LagunaDFlashDrafter::load(path)?;
                return Ok((Box::new(drafter), resolved));
            }
            // An Inkling 2 checkpoint passed as its own drafter: the bundled
            // `mtp.safetensors` DSpark (issue #3374).
            if inkling2_dspark::is_inkling2_dspark_dir(path) {
                let drafter = inkling2_dspark::Inkling2DsparkDraftModel::from_path(path)?;
                return Ok((Box::new(drafter), resolved));
            }
            let drafter = dflash::drafter::DFlashDrafter::load(path)?;
            Ok((Box::new(drafter), resolved))
        }
        DrafterKind::Mtp => {
            // Two concrete MTP drafter families share the kind; dispatch on
            // the drafter's own `model_type`. `qwen3_5_mtp` loads the Qwen
            // MTP head; the Gemma 4 assistant loader remains the fallback for
            // the two `gemma4*_assistant` spellings AND for unknown/missing
            // model_types under an explicit `--draft-kind mtp` (preserving
            // the pre-existing behavior for hand-rolled Gemma fixtures).
            let model_type = peek_drafter_model_type(path)?;
            match model_type.as_deref() {
                Some("inkling_mm_model" | "inkling") => {
                    let model = inkling_mtp::InklingMtpDraftModel::from_path(path)?;
                    Ok((Box::new(model), resolved))
                }
                // Without YaRN: a `rope_parameters` block naming `yarn` is
                // applied by the binary crate's `drafter_loader`, which every
                // binary caller goes through (issue #3479).
                Some(QWEN35_MTP_MODEL_TYPE) => {
                    let model = qwen3_5_mtp::Qwen35MtpDraftModel::from_path(path)?;
                    Ok((Box::new(model), resolved))
                }
                // A dense Qwen 3.5 / 3.6 / 3.8 base checkpoint passed as its
                // own drafter (issue #2400): build the head from the inline
                // `mtp.*` tensors. `qwen3_5_text` is the text-only export
                // whose root config is the text config.
                Some(mt) if QWEN35_BASE_MODEL_TYPES.contains(&mt) => {
                    let model = qwen3_5_mtp::Qwen35MtpDraftModel::from_base_checkpoint(path)?;
                    Ok((Box::new(model), resolved))
                }
                // The MoE base checkpoints declare a bundled head, but the
                // drafter is dense-only. Refuse by name rather than falling
                // into the Gemma 4 assistant loader below.
                Some(mt) if QWEN35_MOE_BASE_MODEL_TYPES.contains(&mt) => {
                    Err(no_bundled_drafter_runtime(mt))
                }
                // Built in the binary crate (it reuses the glm4_moe_lite
                // decoder block). Refuse by name rather than letting the
                // directory fall into the Gemma 4 assistant loader below,
                // whose weight-inventory error would blame the wrong family.
                Some(GLM4_MOE_LITE_MTP_MODEL_TYPE) => Err(DrafterError::BinaryCrateDrafter {
                    model_type: GLM4_MOE_LITE_MTP_MODEL_TYPE.to_string(),
                }),
                // Same arrangement for the Qwen3.8-Flash-Next head (#2880):
                // its decoder layer is the binary crate's `qwen4_exp` QSA
                // layer, so core refuses by name and the binary loader builds it.
                Some(QWEN4_EXP_MTP_MODEL_TYPE) => Err(DrafterError::BinaryCrateDrafter {
                    model_type: QWEN4_EXP_MTP_MODEL_TYPE.to_string(),
                }),
                // The same head embedded in the target checkpoint (#2917).
                Some(mt) if is_qwen4_exp_family_model_type(mt) => {
                    Err(DrafterError::BinaryCrateDrafter {
                        model_type: mt.to_string(),
                    })
                }
                // The Mellum MTP head, split or bundled in the target
                // checkpoint (issue #3263): it runs the binary crate's
                // `mellum` decoder layer.
                Some(mt @ (MELLUM_MTP_MODEL_TYPE | MELLUM_MODEL_TYPE)) => {
                    Err(DrafterError::BinaryCrateDrafter {
                        model_type: mt.to_string(),
                    })
                }
                // The Nemotron-H head (#3260), split or embedded in its
                // target checkpoint: its layers are the binary crate's
                // Nemotron-H blocks.
                Some(mt)
                    if mt == NEMOTRON_H_MTP_MODEL_TYPE || is_nemotron_h_target_model_type(mt) =>
                {
                    Err(DrafterError::BinaryCrateDrafter {
                        model_type: mt.to_string(),
                    })
                }
                _ => {
                    // A base checkpoint with a declared bundled head but no
                    // built-in runtime (`deepseek_v3`, `glm4_moe_lite`, …,
                    // issue #2400) must not reach the Gemma 4 assistant
                    // loader: its weight-inventory error would blame the
                    // wrong family. Hand-rolled Gemma fixtures declare no MTP
                    // depth and keep the fallback.
                    if config_declares_mtp_layers(path) {
                        return Err(no_bundled_drafter_runtime(
                            model_type.as_deref().unwrap_or("unknown"),
                        ));
                    }
                    let model = gemma4_assistant::Gemma4AssistantDraftModel::from_path(path)?;
                    Ok((Box::new(model), resolved))
                }
            }
        }
        // Remaining variant lands in peer — returning a typed
        // error rather than `unimplemented!()` here gives users an
        // actionable hint instead of a panic.
        DrafterKind::InternalMtp => Err(DrafterError::NotYetImplemented {
            kind: resolved,
            issue: 640,
        }),
        // Built in-process from a `PromptLookupConfig`; there is no
        // checkpoint to load (`--prompt-lookup` on the CLI).
        DrafterKind::PromptLookup => Err(DrafterError::LoadFailed {
            reason: "prompt-lookup drafting needs no checkpoint; construct \
                     speculative::prompt_lookup_drafter::PromptLookupDrafter directly"
                .to_string(),
        }),
        // An ordinary full model loads through the binary's model loader;
        // `speculative::full_model_drafter::FullModelDrafter` wraps it.
        DrafterKind::FullModel => Err(DrafterError::LoadFailed {
            reason: "a full-model drafter is an ordinary checkpoint; load it with the model \
                     loader and wrap it in speculative::full_model_drafter::FullModelDrafter"
                .to_string(),
        }),
    }
}

/// Acceptance counters a token-only drafter reports, in the shape the
/// server's per-request `timings` block and the CLI summary consume.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenOnlyCounts {
    /// `draft_block` calls that a forward followed.
    pub rounds: usize,
    /// Rounds that proposed at least one token.
    pub drafted_rounds: usize,
    pub proposed_draft_tokens: usize,
    pub accepted_draft_tokens: usize,
}

/// A [`Drafter`] whose proposals come from the token context alone
/// ([`Drafter::drafts_from_tokens_only`]), as the server's token-only rows
/// and the engine's round loop drive it: prompt lookup (#2255) and the
/// full-model drafter (#2757). On top of the base trait it takes the tokens
/// plain steps emitted, which the scheduler reports lazily before the next
/// [`Drafter::draft_block`] rather than through
/// [`Drafter::accept_verified_tokens`], and reports its acceptance counters.
pub trait TokenOnlyDrafter: Drafter {
    /// Extend the context with `tokens` that plain (non-verify) steps
    /// emitted since the last call, in order, before the next ask.
    fn observe_emitted(&mut self, tokens: &[i32]);

    /// Acceptance counters so far.
    fn counts(&self) -> TokenOnlyCounts;
}

impl std::fmt::Debug for dyn Drafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Drafter")
            .field("kind", &self.kind())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr as _;
    use tempfile::tempdir;

    /// Call the resolver. Every test in this module must go through this
    /// helper (or [`load`]) rather than calling the real function, because
    /// `test_log_capture::install` has to have completed before any thread
    /// reaches the resolver's tracing callsites. Skipping it reintroduces the
    /// intermittent failure in the log assertions below that #1023 removed;
    /// `test_log_capture` documents the mechanism and a guard test enforces
    /// this rule.
    fn resolve(path: &Path, kind: Option<DrafterKind>) -> Result<DrafterKind, DrafterError> {
        test_log_capture::install();
        super::resolve_drafter_kind(path, kind)
    }

    /// Load a drafter. Same install ordering requirement as [`resolve`],
    /// which the factory reaches through.
    fn load(path: &Path, kind: Option<DrafterKind>) -> Result<LoadedDrafter, DrafterError> {
        test_log_capture::install();
        super::load_drafter(path, kind)
    }

    /// Helper: write a `config.json` with the given `model_type` into a
    /// fresh temp dir and return its path. Mirrors the smallest-possible
    /// fixture the upstream `_peek_drafter_model_type` consumes.
    fn write_drafter_config(dir: &tempfile::TempDir, model_type: Option<&str>) {
        let content = match model_type {
            Some(mt) => format!(r#"{{"model_type": "{mt}"}}"#),
            None => "{}".to_string(),
        };
        fs::write(dir.path().join("config.json"), content).expect("write config.json");
    }

    // ----- DrafterKind round-tripping --------------------------------------

    #[test]
    fn drafter_kind_string_roundtrip_for_all_variants() {
        for &kind in &[
            DrafterKind::Dflash,
            DrafterKind::Mtp,
            DrafterKind::InternalMtp,
            DrafterKind::PromptLookup,
            DrafterKind::FullModel,
        ] {
            let s = kind.as_str();
            assert_eq!(
                DrafterKind::from_str(s).expect("from_str"),
                kind,
                "round-trip via {s:?}"
            );
        }
    }

    #[test]
    fn drafter_kind_from_str_rejects_unknown() {
        let err = DrafterKind::from_str("bogus").expect_err("must reject");
        match err {
            DrafterError::UnknownKind { got, known } => {
                assert_eq!(got, "bogus");
                assert!(known.iter().any(|s| s == "dflash"));
                assert!(known.iter().any(|s| s == "mtp"));
                assert!(known.iter().any(|s| s == "internal-mtp"));
            }
            other => panic!("expected UnknownKind, got {other:?}"),
        }
    }

    #[test]
    fn known_drafter_kinds_match_canonical_strings() {
        // Every variant's canonical name must appear in KNOWN_DRAFTER_KINDS
        // so CLI help text stays in sync with the enum.
        for &kind in &[
            DrafterKind::Dflash,
            DrafterKind::Mtp,
            DrafterKind::InternalMtp,
            DrafterKind::PromptLookup,
            DrafterKind::FullModel,
        ] {
            assert!(
                KNOWN_DRAFTER_KINDS.contains(&kind.as_str()),
                "{} missing from KNOWN_DRAFTER_KINDS",
                kind.as_str()
            );
        }
    }

    #[test]
    fn default_drafter_kind_matches_upstream_dflash() {
        assert_eq!(DEFAULT_DRAFTER_KIND, DrafterKind::Dflash);
    }

    #[test]
    fn drafter_kind_by_model_type_maps_gemma4_assistant_to_mtp() {
        let map = drafter_kind_by_model_type();
        assert_eq!(map.get("gemma4_assistant"), Some(&DrafterKind::Mtp));
        // The Gemma 4 Unified assistant resolves to the same MTP round loop.
        assert_eq!(map.get("gemma4_unified_assistant"), Some(&DrafterKind::Mtp));
        // The Qwen 3.5 / 3.6 / 3.8 split-out MTP head also resolves to the
        // MTP round loop (upstream `"qwen3_5_mtp": "mtp"`).
        assert_eq!(map.get("qwen3_5_mtp"), Some(&DrafterKind::Mtp));
        // The GLM-4.7-Flash split-out MTP block (issue #1326).
        assert_eq!(map.get("glm4_moe_lite_mtp"), Some(&DrafterKind::Mtp));
        // The Muse Glimmer assistant (issue #1343) is the one DFlash-family
        // drafter with a dedicated model_type.
        assert_eq!(
            map.get("muse_glimmer_assistant"),
            Some(&DrafterKind::Dflash)
        );
        // The Qwen3.8-Flash-Next native MTP head (issue #2880).
        assert_eq!(map.get("qwen4_exp_mtp"), Some(&DrafterKind::Mtp));
        assert_eq!(
            map.get(DEEPSEEK_V41_DSPARK_MODEL_TYPE),
            Some(&DrafterKind::Dflash)
        );
        // The split Mellum MTP head (issue #3263).
        assert_eq!(map.get(MELLUM_MTP_MODEL_TYPE), Some(&DrafterKind::Mtp));
        // The Nemotron-H native MTP head (issue #3260).
        assert_eq!(map.get("nemotron_h_mtp"), Some(&DrafterKind::Mtp));
        assert_eq!(map.len(), 9);
    }

    #[test]
    fn qwen4_exp_mtp_resolves_to_mtp_kind_and_is_refused_by_name_here() {
        // `--draft-model <qwen4_exp_mtp dir>` auto-detects MTP without a
        // `--draft-kind` flag, and the core loader names the binary-side
        // builder instead of falling into the Gemma 4 assistant loader.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen4_exp_mtp"));
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(err, DrafterError::BinaryCrateDrafter { ref model_type } if model_type == "qwen4_exp_mtp"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn mellum_heads_default_to_their_configured_verify_width() {
        let split = tempdir().unwrap();
        write_drafter_config(&split, Some(MELLUM_MTP_MODEL_TYPE));
        assert_eq!(peek_mellum_mtp_configured_block_size(split.path()), Some(2));
        let bundled = tempdir().unwrap();
        fs::write(
            bundled.path().join("config.json"),
            r#"{"model_type": "mellum", "num_nextn_predict_layers": 1}"#,
        )
        .unwrap();
        assert_eq!(
            peek_mellum_mtp_configured_block_size(bundled.path()),
            Some(2)
        );
        let other = tempdir().unwrap();
        write_drafter_config(&other, Some("qwen3_5_mtp"));
        assert_eq!(peek_mellum_mtp_configured_block_size(other.path()), None);
    }

    #[test]
    fn mellum_heads_resolve_to_mtp_and_are_refused_by_name_here() {
        // Issue #3263: a split `mellum_mtp` head, and a `mellum` target that
        // bundles its `mtp.*` head passed again as its own drafter, both
        // resolve to MTP and are built by the binary crate.
        let split = tempdir().unwrap();
        write_drafter_config(&split, Some(MELLUM_MTP_MODEL_TYPE));
        let bundled = tempdir().unwrap();
        fs::write(
            bundled.path().join("config.json"),
            r#"{"model_type": "mellum", "num_nextn_predict_layers": 1}"#,
        )
        .unwrap();
        write_one_tensor(&bundled.path().join("model.safetensors"), "mtp.fc.weight");
        for (dir, model_type) in [
            (&split, MELLUM_MTP_MODEL_TYPE),
            (&bundled, MELLUM_MODEL_TYPE),
        ] {
            assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
            let err = load(dir.path(), None).expect_err("must refuse");
            assert!(
                matches!(err, DrafterError::BinaryCrateDrafter { model_type: ref mt } if mt == model_type),
                "unexpected error: {err}"
            );
        }
    }

    /// A one-tensor safetensors file whose header names `name`.
    fn write_one_tensor(path: &Path, name: &str) {
        let mut header =
            format!("{{\"{name}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}}}");
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        fs::write(path, bytes).expect("write safetensors");
    }

    #[test]
    fn qwen4_exp_target_with_mtp_tensors_resolves_to_mtp_and_is_refused_by_name_here() {
        // Issue #2917: the target checkpoint passed again as its own drafter.
        for name in [
            "mtp.fc_hidden.weight",
            "model.mtp.fc_hidden.weight",
            "language_model.mtp.fc_hidden.weight",
        ] {
            let dir = tempdir().unwrap();
            write_drafter_config(&dir, Some("qwen4_exp"));
            write_one_tensor(&dir.path().join("model.safetensors"), name);
            assert!(
                super::has_qwen4_exp_mtp_tensors(dir.path()).unwrap(),
                "{name}"
            );
            assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
            assert_eq!(
                resolve(dir.path(), Some(DrafterKind::Mtp)).unwrap(),
                DrafterKind::Mtp
            );
            let err = load(dir.path(), None).expect_err("must refuse");
            assert!(
                matches!(err, DrafterError::BinaryCrateDrafter { ref model_type } if model_type == "qwen4_exp"),
                "unexpected error: {err}"
            );
        }
    }

    /// Issue #3767: `qwen4_moe` (Qwen4-35B-A3B) is the same architecture as
    /// `qwen4_exp`, and every embedded-head gate takes the whole family. A
    /// literal compare against `"qwen4_exp"` here would send a `qwen4_moe`
    /// checkpoint that keeps its head (the official repository,
    /// `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`) into the wrong loader, and a
    /// head-less one that still declares `mtp_num_hidden_layers`
    /// (`mlx-community/Qwen4-35B-A3B-4bit`) into the generic bundled-MTP rule.
    #[test]
    fn every_qwen4_exp_family_model_type_takes_the_embedded_head_gates() {
        assert!(QWEN4_EXP_FAMILY_MODEL_TYPES.contains(&QWEN4_EXP_MODEL_TYPE));
        assert!(QWEN4_EXP_FAMILY_MODEL_TYPES.contains(&"qwen4_moe"));
        assert!(!is_qwen4_exp_family_model_type("qwen4_exp_mtp"));
        assert!(!is_qwen4_exp_family_model_type("qwen3_5_moe"));
        for model_type in QWEN4_EXP_FAMILY_MODEL_TYPES {
            assert!(is_qwen4_exp_family_model_type(model_type));
            assert!(config_is_qwen4_exp_family(
                &serde_json::json!({"model_type": model_type})
            ));

            // With the head: detected from its tensors, built by the binary crate.
            let dir = tempdir().unwrap();
            write_drafter_config(&dir, Some(model_type));
            write_one_tensor(
                &dir.path().join("model.safetensors"),
                "mtp.fc_hidden.weight",
            );
            assert_eq!(
                resolve(dir.path(), None).unwrap(),
                DrafterKind::Mtp,
                "{model_type}"
            );
            let err = load(dir.path(), None).expect_err("must refuse");
            assert!(
                matches!(err, DrafterError::BinaryCrateDrafter { model_type: ref named } if named == model_type),
                "{model_type}: unexpected error: {err}"
            );

            // Without it, but with the depth still declared in the config:
            // not an MTP drafter, and `--draft-kind mtp` names the missing head.
            let dir = tempdir().unwrap();
            fs::write(
                dir.path().join("config.json"),
                format!(
                    r#"{{"model_type": "{model_type}", "text_config": {{"mtp_num_hidden_layers": 1}}}}"#
                ),
            )
            .unwrap();
            write_one_tensor(
                &dir.path().join("model.safetensors"),
                "model.embed_tokens.weight",
            );
            assert_eq!(
                resolve(dir.path(), None).unwrap(),
                DEFAULT_DRAFTER_KIND,
                "{model_type}"
            );
            let err = resolve(dir.path(), Some(DrafterKind::Mtp)).expect_err("no head");
            assert!(
                matches!(err, DrafterError::NoEmbeddedMtpHead { .. }),
                "{model_type}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn qwen4_exp_target_without_mtp_tensors_keeps_the_old_resolution() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen4_exp"));
        write_one_tensor(
            &dir.path().join("model.safetensors"),
            "language_model.model.embed_tokens.weight",
        );
        assert!(!super::has_qwen4_exp_mtp_tensors(dir.path()).unwrap());
        // No `--draft-kind`: the default fallback, exactly as before #2917.
        assert_eq!(resolve(dir.path(), None).unwrap(), DEFAULT_DRAFTER_KIND);
        // Another explicit kind is honored without probing.
        assert_eq!(
            resolve(dir.path(), Some(DrafterKind::FullModel)).unwrap(),
            DrafterKind::FullModel
        );
        // `--draft-kind mtp` names the missing head.
        let err = resolve(dir.path(), Some(DrafterKind::Mtp)).expect_err("no head");
        assert!(
            matches!(err, DrafterError::NoEmbeddedMtpHead { ref path } if path == &dir.path().display().to_string()),
            "unexpected error: {err}"
        );
        assert!(err.to_string().contains("qwen4_exp_mtp"), "{err}");
    }

    /// The generic bundled-MTP rule must not capture the `qwen4_exp` target:
    /// its dedicated arm deliberately keeps the old DFlash-default
    /// resolution when the checkpoint's text config declares an MTP depth but
    /// the conversion dropped the head tensors (#2917).
    #[test]
    fn qwen4_exp_config_declaring_mtp_depth_without_tensors_keeps_the_old_resolution() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen4_exp", "text_config": {"mtp_num_hidden_layers": 1}}"#,
        )
        .unwrap();
        write_one_tensor(
            &dir.path().join("model.safetensors"),
            "language_model.model.embed_tokens.weight",
        );
        assert_eq!(resolve(dir.path(), None).unwrap(), DEFAULT_DRAFTER_KIND);
    }

    #[test]
    fn nemotron_h_target_with_mtp_tensors_resolves_to_mtp_and_is_refused_by_name_here() {
        // Issue #3260: the target checkpoint passed again as its own drafter.
        for (model_type, name) in [
            (
                "nemotron_h_omni",
                "language_model.mtp.layers.0.eh_proj.weight",
            ),
            (
                "nemotron_h_nano_omni",
                "language_model.mtp.layers.0.eh_proj.weight",
            ),
            ("nemotron_h", "mtp.layers.0.eh_proj.weight"),
        ] {
            let dir = tempdir().unwrap();
            write_drafter_config(&dir, Some(model_type));
            write_one_tensor(&dir.path().join("model.safetensors"), name);
            assert!(
                super::has_nemotron_h_mtp_tensors(dir.path()).unwrap(),
                "{name}"
            );
            assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
            assert_eq!(
                resolve(dir.path(), Some(DrafterKind::Mtp)).unwrap(),
                DrafterKind::Mtp
            );
            let err = load(dir.path(), None).expect_err("must refuse");
            assert!(
                matches!(err, DrafterError::BinaryCrateDrafter { model_type: ref mt } if mt == model_type),
                "unexpected error: {err}"
            );
        }
    }

    /// A conversion that dropped the head does not resolve to `Mtp`, even
    /// when its text config still declares the head's depth: the generic
    /// bundled-MTP rule must not capture it.
    #[test]
    fn nemotron_h_target_without_mtp_tensors_does_not_resolve_to_mtp() {
        for config in [
            r#"{"model_type": "nemotron_h_omni", "llm_config": {"num_nextn_predict_layers": 1}}"#,
            r#"{"model_type": "nemotron_h_omni", "text_config": {"num_nextn_predict_layers": 1}}"#,
            r#"{"model_type": "nemotron_h", "num_nextn_predict_layers": 1}"#,
        ] {
            let dir = tempdir().unwrap();
            fs::write(dir.path().join("config.json"), config).unwrap();
            write_one_tensor(
                &dir.path().join("model.safetensors"),
                "language_model.backbone.embeddings.weight",
            );
            assert!(!super::has_nemotron_h_mtp_tensors(dir.path()).unwrap());
            assert_eq!(
                resolve(dir.path(), None).unwrap(),
                DEFAULT_DRAFTER_KIND,
                "{config}"
            );
        }
    }

    #[test]
    fn nemotron_h_mtp_split_resolves_to_mtp_kind_and_is_refused_by_name_here() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("nemotron_h_mtp"));
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(err, DrafterError::BinaryCrateDrafter { ref model_type } if model_type == "nemotron_h_mtp"),
            "unexpected error: {err}"
        );
        assert_eq!(
            super::strip_nemotron_h_mtp_prefix("language_model.mtp.layers.1.norm.weight"),
            Some("layers.1.norm.weight")
        );
        assert_eq!(
            super::strip_nemotron_h_mtp_prefix("mtp.layers.1.norm.weight"),
            Some("layers.1.norm.weight")
        );
        assert_eq!(
            super::strip_nemotron_h_mtp_prefix("language_model.backbone.norm_f.weight"),
            None
        );
    }

    #[test]
    fn qwen4_exp_head_probe_names_a_missing_indexed_shard() {
        // The index maps the head to a shard that is not on disk: the probe
        // fails with a weight-load error naming that shard.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen4_exp"));
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            r#"{"weight_map": {"mtp.fc_hidden.weight": "model-mtp-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        let err = resolve(dir.path(), None).expect_err("missing shard");
        assert!(
            matches!(err, DrafterError::WeightLoad { ref reason } if reason.contains("model-mtp-00001-of-00001.safetensors")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn qwen4_exp_mtp_prefix_predicate_matches_the_three_layouts_only() {
        assert_eq!(
            super::strip_qwen4_exp_mtp_prefix("mtp.layers.0.mlp.switch_mlp.gate_proj"),
            Some("layers.0.mlp.switch_mlp.gate_proj")
        );
        assert_eq!(
            super::strip_qwen4_exp_mtp_prefix("model.mtp.fc_hidden.weight"),
            Some("fc_hidden.weight")
        );
        assert_eq!(
            super::strip_qwen4_exp_mtp_prefix("language_model.mtp.fc_hidden.weight"),
            Some("fc_hidden.weight")
        );
        for other in [
            "language_model.model.layers.0.mlp.gate.weight",
            "model.layers.0.mtp.weight",
            "mtpx.weight",
        ] {
            assert!(!super::is_qwen4_exp_mtp_tensor_name(other), "{other}");
        }
    }

    #[test]
    fn glm4_moe_lite_mtp_resolves_to_mtp_kind() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("glm4_moe_lite_mtp"));
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    // ----- Bundled MTP detection from a base checkpoint (issue #2400) ------

    #[test]
    fn qwen35_base_config_with_mtp_layers_resolves_to_mtp() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1}}"#,
        )
        .unwrap();
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
    }

    #[test]
    fn deepseek_v3_config_with_num_nextn_predict_layers_resolves_to_mtp() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "deepseek_v3", "num_nextn_predict_layers": 1}"#,
        )
        .unwrap();
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
    }

    #[test]
    fn qwen35_text_root_config_with_mtp_layers_resolves_to_mtp() {
        let dir = tempdir().unwrap();
        // The text-only export has no nested text_config: the root is the
        // text config (Neywa-Labs/mlx-vlm#2677).
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1}"#,
        )
        .unwrap();
        write_one_tensor(&dir.path().join("model.safetensors"), "mtp.fc.weight");
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
    }

    #[test]
    fn bundled_mtp_tensor_presence_alone_resolves_to_mtp() {
        // A native checkpoint that does not declare the depth in its config
        // is still detected from the mtp.* tensors.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen3_5_text"));
        write_one_tensor(&dir.path().join("model.safetensors"), "mtp.fc.weight");
        assert_eq!(resolve(dir.path(), None).unwrap(), DrafterKind::Mtp);
    }

    #[test]
    fn plain_dflash_dir_still_resolves_to_dflash() {
        // No MTP depth in the config and no mtp.* tensors: the DFlash default
        // is untouched by the generic rule.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        write_one_tensor(
            &dir.path().join("model.safetensors"),
            "layers.0.self_attn.q_proj.weight",
        );
        assert_eq!(resolve(dir.path(), None).unwrap(), DEFAULT_DRAFTER_KIND);
    }

    #[test]
    fn load_refuses_deepseek_v3_bundled_head_by_name() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "deepseek_v3", "num_nextn_predict_layers": 1}"#,
        )
        .unwrap();
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(
                err,
                DrafterError::NoBundledDrafterRuntime { ref model_type, .. }
                    if model_type == "deepseek_v3"
            ),
            "unexpected error: {err}"
        );
        assert!(!err.to_string().contains("gemma"), "{err}");
    }

    #[test]
    fn load_refuses_qwen35_moe_text_bundled_head_by_name() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_moe_text", "mtp_num_hidden_layers": 1}"#,
        )
        .unwrap();
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(
                err,
                DrafterError::NoBundledDrafterRuntime { ref model_type, .. }
                    if model_type == "qwen3_5_moe_text"
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn load_refuses_glm4_moe_lite_target_with_the_split_mtp_hint() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "glm4_moe_lite", "num_nextn_predict_layers": 1}"#,
        )
        .unwrap();
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(
                err,
                DrafterError::NoBundledDrafterRuntime { ref model_type, .. }
                    if model_type == "glm4_moe_lite"
            ),
            "unexpected error: {err}"
        );
        assert!(err.to_string().contains("split-mtp"), "{err}");
    }

    #[test]
    fn peek_configured_block_size_reads_the_glm4_moe_lite_mtp_value() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "glm4_moe_lite_mtp", "block_size": 2}"#,
        )
        .expect("write config.json");
        assert_eq!(
            super::peek_glm4_moe_lite_mtp_configured_block_size(dir.path()),
            Some(2)
        );
        // The Qwen peek must not read the GLM value, and vice versa.
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(dir.path()),
            None
        );
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_mtp", "block_size": 3}"#,
        )
        .expect("write config.json");
        assert_eq!(
            super::peek_glm4_moe_lite_mtp_configured_block_size(dir.path()),
            None
        );
    }

    #[test]
    fn load_drafter_refuses_glm4_moe_lite_mtp_by_name() {
        // The GLM drafter is built in the binary crate; the core loader must
        // name that rather than fall into the Gemma 4 assistant loader and
        // report a weight-inventory error about the wrong family.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("glm4_moe_lite_mtp"));
        let err = load(dir.path(), None).expect_err("must refuse");
        assert!(
            matches!(err, DrafterError::BinaryCrateDrafter { .. }),
            "unexpected error: {err}"
        );
        assert!(err.to_string().contains("drafter_loader"), "{err}");
    }

    #[test]
    fn auto_detect_qwen3_5_mtp_resolves_to_mtp() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen3_5_mtp"));
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    // ----- peek_qwen35_mtp_configured_block_size ---------------------------

    #[test]
    fn peek_configured_block_size_reads_the_qwen35_mtp_value() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "qwen3_5_mtp", "block_size": 3}"#,
        )
        .expect("write config.json");
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(dir.path()),
            Some(3)
        );
    }

    #[test]
    fn peek_configured_block_size_ignores_other_model_types() {
        // A same-named `block_size` field on an unrelated (or Gemma 4)
        // drafter must never be misread as a Qwen 3.5 MTP hint.
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "gemma4_assistant", "block_size": 7}"#,
        )
        .expect("write config.json");
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(dir.path()),
            None
        );
    }

    #[test]
    fn peek_configured_block_size_is_none_when_absent_missing_or_unparseable() {
        // No block_size field at all.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen3_5_mtp"));
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(dir.path()),
            None
        );

        // Missing config.json entirely.
        let empty_dir = tempdir().unwrap();
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(empty_dir.path()),
            None
        );

        // Malformed JSON.
        let bad_dir = tempdir().unwrap();
        fs::write(bad_dir.path().join("config.json"), "not json").expect("write config.json");
        assert_eq!(
            super::peek_qwen35_mtp_configured_block_size(bad_dir.path()),
            None
        );
    }

    #[test]
    fn load_drafter_routes_qwen3_5_mtp_to_qwen_loader() {
        // A `qwen3_5_mtp` model_type must dispatch into
        // `Qwen35MtpDraftModel::from_path`, not the Gemma 4 assistant loader.
        // The bare fixture (no text_config) fails inside the Qwen config
        // normalize with a message naming `text_config`, which the Gemma
        // loader's error does not produce for this model_type.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("qwen3_5_mtp"));
        let err = load(dir.path(), None).expect_err("bare fixture has no text_config");
        match err {
            DrafterError::Config(msg) => {
                assert!(
                    msg.contains("Qwen35MtpConfig"),
                    "expected the Qwen MTP loader's config error, got: {msg}"
                );
            }
            other => panic!("expected Config error from the Qwen MTP loader, got {other:?}"),
        }
    }

    // ----- resolve_drafter_kind -------------------------------------------

    #[test]
    fn auto_detect_gemma4_assistant_resolves_to_mtp() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("gemma4_assistant"));
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    #[test]
    fn auto_detect_gemma4_unified_assistant_resolves_to_mtp() {
        // The Gemma 4 Unified 12B drafter ships model_type
        // `gemma4_unified_assistant`; it must auto-detect to the MTP round
        // loop exactly like the non-unified `gemma4_assistant`.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("gemma4_unified_assistant"));
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    #[test]
    fn auto_detect_unknown_model_type_falls_back_to_dflash_default() {
        // DFlash config.json intentionally omits `model_type`, so the
        // resolver MUST fall back to DEFAULT_DRAFTER_KIND (Dflash).
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Dflash);
    }

    #[test]
    fn auto_detect_unrecognised_model_type_falls_back_to_dflash_default() {
        // Some random model_type the map doesn't know about -> still DFlash.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("some_unknown_model_type_v2"));
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Dflash);
    }

    /// The structural rule the two routing surfaces apply on top of the
    /// resolver (#2757): a readable config with no DFlash-family marker and
    /// no `--draft-kind` is an ordinary full model; a DFlash directory, an
    /// explicit kind, an MTP resolution and an unreadable config are not.
    /// Python writes `time_step_limit: [0.0, Infinity]` into a Mamba2 config as
    /// a bare token (#4207). The byte readers here take it like the loader does,
    /// so the vocabulary check runs instead of reporting an unreadable config.
    #[test]
    fn a_bare_infinity_does_not_make_a_config_unreadable() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"vocab_size": 131072, "mtp_num_hidden_layers": 1, "time_step_limit": [0.0, Infinity]}"#,
        )
        .expect("write config");
        assert_eq!(drafter_config_problem(dir.path()), None);
        assert_eq!(checkpoint_vocab_size(dir.path()), Some(131_072));
        assert!(config_declares_mtp_layers(dir.path()));
    }

    #[test]
    fn auto_detected_full_model_dir_applies_only_to_the_unmarked_default() {
        let ordinary = tempdir().unwrap();
        write_drafter_config(&ordinary, Some("qwen3"));
        assert!(auto_detected_full_model_dir(
            ordinary.path(),
            None,
            DrafterKind::Dflash
        ));
        assert!(!auto_detected_full_model_dir(
            ordinary.path(),
            Some(DrafterKind::Dflash),
            DrafterKind::Dflash
        ));
        assert!(!auto_detected_full_model_dir(
            ordinary.path(),
            None,
            DrafterKind::Mtp
        ));

        let dflash = tempdir().unwrap();
        fs::write(
            dflash.path().join("config.json"),
            r#"{"model_type": "qwen3", "dflash_config": {"mask_token_id": 1}}"#,
        )
        .unwrap();
        assert!(!auto_detected_full_model_dir(
            dflash.path(),
            None,
            DrafterKind::Dflash
        ));

        let missing = tempdir().unwrap();
        assert!(!auto_detected_full_model_dir(
            missing.path(),
            None,
            DrafterKind::Dflash
        ));
        assert!(
            drafter_config_problem(missing.path())
                .is_some_and(|problem| problem.contains("config.json"))
        );
        let malformed = tempdir().unwrap();
        fs::write(malformed.path().join("config.json"), "[1, 2]").unwrap();
        assert!(!auto_detected_full_model_dir(
            malformed.path(),
            None,
            DrafterKind::Dflash
        ));
        assert!(
            drafter_config_problem(malformed.path())
                .is_some_and(|problem| problem.contains("not a JSON object"))
        );
    }

    #[test]
    fn auto_detect_missing_config_falls_back_to_dflash_default() {
        // No config.json at all: upstream swallows the FileNotFoundError
        // and falls back to DEFAULT_DRAFTER_KIND; we must do the same.
        let dir = tempdir().unwrap();
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Dflash);
    }

    #[test]
    fn auto_detect_malformed_config_falls_back_to_dflash_default() {
        // Garbage that is not valid JSON. Upstream swallows
        // json.JSONDecodeError; we must do the same so a corrupt
        // drafter dir does not break auto-detect.
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("config.json"), "not valid json").unwrap();
        let resolved = resolve(dir.path(), None).unwrap();
        assert_eq!(resolved, DrafterKind::Dflash);
    }

    #[test]
    fn explicit_kind_passes_through_when_model_type_agrees() {
        // model_type == "gemma4_assistant", caller passes Mtp -> Mtp.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("gemma4_assistant"));
        let resolved = resolve(dir.path(), Some(DrafterKind::Mtp)).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    #[test]
    fn explicit_kind_passes_through_when_model_type_is_unmapped() {
        // model_type not in the map -> trust the explicit kind. This is
        // the DFlash path (DFlash configs have no dedicated model_type).
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let resolved = resolve(dir.path(), Some(DrafterKind::Dflash)).unwrap();
        assert_eq!(resolved, DrafterKind::Dflash);

        // Also: an explicit Mtp against an unmapped config must pass
        // through unchanged (no "expected" to override against).
        let resolved = resolve(dir.path(), Some(DrafterKind::Mtp)).unwrap();
        assert_eq!(resolved, DrafterKind::Mtp);
    }

    #[test]
    fn warn_and_honor_explicit_kind_when_disagreeing_with_model_type() {
        // model_type == "gemma4_assistant" maps to Mtp, but the caller
        // explicitly asked for DFlash. Resolver MUST honor the explicit
        // choice (DFlash) and emit a `tracing::warn!` so the operator
        // sees the mismatch. This pins the acceptance
        // criterion verbatim: "when the caller passes
        // Some(DrafterKind::Dflash) but the model_type says
        // gemma4_assistant, the resolver returns Dflash and emits a
        // tracing::warn!".
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("gemma4_assistant"));
        let (resolved, logs) =
            test_log_capture::capture(|| resolve(dir.path(), Some(DrafterKind::Dflash)).unwrap());
        assert_eq!(
            resolved,
            DrafterKind::Dflash,
            "explicit choice must be honored"
        );
        assert!(
            logs.contains("Explicit --draft-kind disagrees with drafter model_type"),
            "captured: {logs:?}"
        );
    }

    #[test]
    fn warn_also_fires_when_explicit_mtp_disagrees_against_unmapped_inverse() {
        // This is the symmetric mismatch: caller passes Mtp but the
        // drafter's model_type maps to something else. Per the design
        // note in resolve_drafter_kind, the warn fires only when the
        // model_type maps to a *known* kind that differs from the
        // caller's. If model_type is unknown / absent, no warn fires
        // because there is nothing to disagree with. This test pins
        // that boundary.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let (resolved, logs) =
            test_log_capture::capture(|| resolve(dir.path(), Some(DrafterKind::Mtp)).unwrap());
        assert_eq!(resolved, DrafterKind::Mtp);
        assert!(
            !logs.contains("Explicit --draft-kind disagrees"),
            "no warn should fire when model_type is unknown / absent, captured: {logs:?}"
        );
    }

    #[test]
    fn auto_detect_emits_info_log_for_default_fallback() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let (resolved, logs) = test_log_capture::capture(|| resolve(dir.path(), None).unwrap());
        assert_eq!(resolved, DEFAULT_DRAFTER_KIND);
        assert!(
            logs.contains("Auto-detected --draft-kind using default fallback"),
            "captured: {logs:?}"
        );
    }

    // ----- load_drafter ---------------------------------------------------

    #[test]
    fn load_drafter_dflash_fails_without_weights_with_typed_load_error() {
        // The stub `config.json` is present but no safetensors files
        // accompany it. `DFlashDrafter::load` must surface a typed
        // `LoadFailed` (not `NotYetImplemented` — DFlash is wired in). Pin this to make sure a future re-stub of the
        // `Dflash` arm cannot silently regress to `NotYetImplemented`.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let err = load(dir.path(), Some(DrafterKind::Dflash))
            .expect_err("load_drafter must fail on a config-only fixture with no safetensors");
        match err {
            DrafterError::LoadFailed { reason } => {
                // Reason is implementation-defined; the typed variant
                // is what matters for the contract.
                assert!(!reason.is_empty(), "LoadFailed reason must not be empty");
            }
            DrafterError::NotYetImplemented { .. } => {
                panic!("DFlash must NOT be NotYetImplemented after the drafter lands");
            }
            other => panic!("expected LoadFailed, got {other:?}"),
        }
    }

    #[test]
    fn load_drafter_routes_mtp_to_gemma4_assistant() {
        // The Mtp arm is wired. With a fixture that has the
        // gemma4_assistant `model_type` but no full text_config, the
        // factory should reach into Gemma4AssistantDraftModel::from_path
        // and fail at config parsing (no text_config) rather than the
        // earlier NotYetImplemented short-circuit. That proves the arm
        // now dispatches into the concrete impl.
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, Some("gemma4_assistant"));
        let err = load(dir.path(), None).expect_err("stub config has no text_config");
        match err {
            DrafterError::NotYetImplemented { .. } => panic!(
                "Mtp arm should no longer return NotYetImplemented; \
 wired the concrete loader"
            ),
            DrafterError::ConfigParse { .. } | DrafterError::Config(_) => {
                // Expected: factory got past the stub gate and into the
                // concrete loader, where the bare fixture fails parse /
                // normalize.
            }
            other => panic!("expected ConfigParse / Config after Mtp dispatch, got {other:?}"),
        }
    }

    #[test]
    fn load_drafter_returns_typed_not_yet_implemented_for_internal_mtp() {
        let dir = tempdir().unwrap();
        write_drafter_config(&dir, None);
        let err = load(dir.path(), Some(DrafterKind::InternalMtp)).expect_err("stub");
        match err {
            DrafterError::NotYetImplemented { kind, issue } => {
                assert_eq!(kind, DrafterKind::InternalMtp);
                assert_eq!(issue, 640);
            }
            other => panic!("expected NotYetImplemented, got {other:?}"),
        }
    }

    // ----- Trait object-safety --------------------------------------------

    /// Compile-time assertion that [`Drafter`] is object-safe — i.e. we
    /// can hold a `Box<dyn Drafter>`. If a future trait edit accidentally
    /// adds a generic method or a Self-by-value method, this will fail
    /// to compile and fence the regression at the trait boundary
    /// instead of at every call site. This is the foundational
    /// invariant the rest depends on.
    #[test]
    fn drafter_trait_is_object_safe() {
        struct StubDrafter;
        impl Drafter for StubDrafter {
            fn bind(&mut self, _t: &dyn LanguageModel) -> Result<(), DrafterError> {
                Ok(())
            }
            fn draft_block(
                &mut self,
                _last_bonus: i32,
                _hidden: Option<&MlxArray>,
                _block_size: usize,
                _sampler: &crate::generate::SamplingConfig,
            ) -> Result<Vec<i32>, DrafterError> {
                Ok(Vec::new())
            }
            fn sanitize(&mut self, _w: &mut WeightMap) -> Result<(), DrafterError> {
                Ok(())
            }
            fn kind(&self) -> DrafterKind {
                DrafterKind::Dflash
            }
        }

        // The cast itself is the object-safety check. If `Drafter` is not
        // object-safe, `Box::new(StubDrafter) as Box<dyn Drafter>` does
        // not compile.
        let boxed: Box<dyn Drafter> = Box::new(StubDrafter);
        assert_eq!(boxed.kind(), DrafterKind::Dflash);
    }

    /// Verify that default no-op methods on the trait actually work
    /// without an override. This is the contract that lets each concrete
    /// drafter only implement the methods it cares about.
    #[test]
    fn default_no_op_methods_are_safe_to_call() {
        struct MinimalDrafter;
        impl Drafter for MinimalDrafter {
            fn bind(&mut self, _t: &dyn LanguageModel) -> Result<(), DrafterError> {
                Ok(())
            }
            fn draft_block(
                &mut self,
                _last_bonus: i32,
                _hidden: Option<&MlxArray>,
                _block_size: usize,
                _sampler: &crate::generate::SamplingConfig,
            ) -> Result<Vec<i32>, DrafterError> {
                Ok(Vec::new())
            }
            fn sanitize(&mut self, _w: &mut WeightMap) -> Result<(), DrafterError> {
                Ok(())
            }
            fn kind(&self) -> DrafterKind {
                DrafterKind::Mtp
            }
        }

        let mut d = MinimalDrafter;
        // make_cache default = empty Vec
        assert!(d.make_cache().is_empty());
        // Default no-ops do not need a real LanguageModel; we can't
        // construct one in this unit test without pulling the FFI, so
        // the contract is exercised in the trait object-safety check
        // above plus the make_cache assertion here.
        let _ = &mut d;
    }
}

#[cfg(test)]
mod draft_step_profile_tests {
    use super::{DraftForwardCost, DraftStepProfile};

    fn cost(ids: f64, layers: f64, lm_head: f64, sample: f64, readback: f64) -> DraftForwardCost {
        DraftForwardCost {
            ids_ms: ids,
            layers_ms: layers,
            lm_head_ms: lm_head,
            sample_ms: sample,
            readback_ms: readback,
        }
    }

    #[test]
    fn components_sum_the_five_buckets() {
        assert_eq!(cost(1.0, 2.0, 4.0, 8.0, 16.0).components_ms(), 31.0);
    }

    #[test]
    fn dominant_names_the_largest_bucket() {
        assert_eq!(cost(1.0, 2.0, 4.0, 8.0, 16.0).dominant(), "readback");
        // The measured M1 Ultra shape: the drafter's own layers dominate,
        // with the borrowed LM head second.
        assert_eq!(cost(34.3, 387.1, 111.8, 0.7, 32.8).dominant(), "layers");
    }

    #[test]
    fn an_unsynchronized_profile_refuses_to_name_a_dominant_component() {
        // Without the per-stage evals every stage but the readback measures
        // graph-build time, so naming a winner would be a false claim. This
        // is the guard that keeps the log line honest by default.
        let profile = DraftStepProfile {
            steps: 48,
            step: cost(2.6, 7.0, 0.2, 0.3, 491.3),
            total_ms: 501.6,
            synchronized: false,
            ..DraftStepProfile::default()
        };
        assert_eq!(profile.dominant_component(), None);

        let synced = DraftStepProfile {
            synchronized: true,
            ..profile
        };
        assert_eq!(synced.dominant_component(), Some("readback"));
    }

    #[test]
    fn a_profile_with_no_steps_names_nothing_and_divides_by_nothing() {
        let empty = DraftStepProfile {
            synchronized: true,
            ..DraftStepProfile::default()
        };
        assert_eq!(empty.dominant_component(), None);
        assert_eq!(empty.per_step_ms(), 0.0);
    }

    #[test]
    fn per_step_ms_divides_the_wall_clock_by_the_step_count() {
        let profile = DraftStepProfile {
            steps: 48,
            total_ms: 567.8,
            synchronized: true,
            ..DraftStepProfile::default()
        };
        assert!((profile.per_step_ms() - 11.829).abs() < 1e-3);
    }

    #[test]
    fn merging_keeps_the_buckets_apart_and_weakens_synchronized() {
        // The bucket separation is the fix for an accounting error that
        // shipped in the first cut: the accept hook's forward landed in the
        // step components, making them sum to 2.3x the step total.
        let mut a = DraftStepProfile {
            steps: 2,
            step: cost(1.0, 1.0, 1.0, 1.0, 1.0),
            other_forwards: 4,
            other: cost(2.0, 2.0, 0.0, 0.0, 0.0),
            total_ms: 10.0,
            synchronized: true,
        };
        let b = DraftStepProfile {
            steps: 3,
            step: cost(1.0, 1.0, 1.0, 1.0, 1.0),
            other_forwards: 1,
            other: cost(1.0, 1.0, 0.0, 0.0, 0.0),
            total_ms: 20.0,
            synchronized: false,
        };
        a.merge(&b);
        assert_eq!(a.steps, 5);
        assert_eq!(a.other_forwards, 5);
        assert_eq!(a.step.components_ms(), 10.0);
        assert_eq!(a.other.components_ms(), 6.0);
        assert_eq!(a.total_ms, 30.0);
        assert!(
            !a.synchronized,
            "mixing a profiled run with an unprofiled one must yield the weaker claim"
        );
    }
}
