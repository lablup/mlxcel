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

//! Control-frame wire protocol for live disaggregated serving (#126 B3b2a).
//!
//! The KV cache itself rides a [`TransportMessage::TensorData`] handoff frame
//! (see [`super::handoff_impl`]). This module adds the small JSON control frames
//! that surround it so a request can flow client -> prefill node -> decode node
//! -> client across real processes:
//!
//! 1. [`PrefillRequestFrame`] (`serve.prefill_request`): the client (a router,
//!    or the test harness standing in for one) sends a request's prompt token
//!    ids, sampling policy, token budget, and a `reply_to` address to a prefill
//!    node.
//! 2. [`DecodeMetaFrame`] (`serve.decode_meta`): the prefill node forwards the
//!    per-request coordination metadata (budget, sampling, `reply_to`) to the
//!    decode node, sent immediately before the KV handoff frame so the decode
//!    node knows how to continue the sequence and where to return its tokens.
//! 3. [`ResultFrame`] (`serve.result`): a node returns generated tokens to the
//!    request's `reply_to`. The prefill node returns its
//!    [`ResultPhase::FirstToken`]; the decode node returns the
//!    [`ResultPhase::Continuation`]. The client concatenates the two halves, the
//!    same split a [`StreamBridge`] merges in a full router deployment (B3b2b).
//!
//! Each names the router process that asked by its [`RouterEpoch`], and the
//! router takes no result without its own.
//!
//! All three are carried as [`TransportMessage::Control`] with a JSON payload,
//! matching the existing convention of riding cache metadata inside JSON (the KV
//! tensor bytes stay raw on the binary `TensorData` frame). The control payloads are
//! tiny (token ids and sampling scalars), so JSON keeps them debuggable without
//! a measurable cost.
//!
//! [`TransportMessage::TensorData`]: crate::distributed::transport::TransportMessage::TensorData
//! [`TransportMessage::Control`]: crate::distributed::transport::TransportMessage::Control
//! [`StreamBridge`]: super::stream_bridge::StreamBridge

use std::fmt;
use std::num::NonZeroU64;

use anyhow::{Context, Result, bail};
use bytes::Bytes;
use serde::{Deserialize, Serialize};

use mlxcel_core::generate::SamplingConfig;
use mlxcel_core::sampling::TokenBiasMap;

use crate::distributed::handshake_warn::{HandshakeWarnClass, handshake_warn_allowed};
use crate::distributed::kv_cache_serde::{SerializableSamplingState, SerializableTokenBiasEntry};
use crate::distributed::peer_identity::PeerMatcher;
use crate::distributed::peer_text::loggable_peer_text;
use crate::distributed::transport::TransportMessage;

/// Control operation tag for a [`PrefillRequestFrame`].
pub const OP_PREFILL_REQUEST: &str = "serve.prefill_request";
/// Control operation tag for a [`DecodeMetaFrame`].
pub const OP_DECODE_META: &str = "serve.decode_meta";
/// Control operation tag for a [`ResultFrame`].
pub const OP_RESULT: &str = "serve.result";

/// The random number of one router process (#4428).
///
/// It travels with a request, and every answer returns it, so the router can
/// tell the answers to its own requests from frames that another cluster member
/// caused: request ids are sequential, this has 62 random bits. Only the router
/// makes one. A node copies it from the frame it answers.
///
/// Who knows it can forge results, so its `Debug` output does not show it. The
/// prefill and decode peers of the router learn it, see the threat model in
/// `docs/distributed.md`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RouterEpoch(NonZeroU64);

impl RouterEpoch {
    /// The epoch of a new router.
    pub fn random() -> Self {
        let random = uuid::Uuid::new_v4().as_u128() as u64;
        Self(NonZeroU64::new(random).unwrap_or(NonZeroU64::MIN))
    }

    fn from_le_bytes(bytes: [u8; 8]) -> Option<Self> {
        NonZeroU64::new(u64::from_le_bytes(bytes)).map(Self)
    }

    #[cfg(test)]
    pub(crate) const fn for_tests(epoch: u64) -> Self {
        Self(NonZeroU64::new(epoch).unwrap())
    }
}

impl fmt::Debug for RouterEpoch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("RouterEpoch(..)")
    }
}

/// The request that an answer belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct RequestKey {
    pub router_epoch: RouterEpoch,
    pub request_id: u64,
}

/// A prefill-role work request a client (router) sends to a prefill node.
///
/// The disaggregated path is text-only over the pool-backed Fp16 families, so a
/// request is fully described by its prompt token ids, sampling policy, and
/// per-request token budget. `reply_to` is the listener address the node returns
/// its [`ResultFrame`]s to (the router, or the test harness standing in for one),
/// and `request_id` correlates the frames that belong to one request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefillRequestFrame {
    /// The router that asks. Every answer returns it.
    pub router_epoch: RouterEpoch,
    /// Correlates the request's frames (decode meta, results) across nodes.
    pub request_id: u64,
    /// Prompt token ids to prefill.
    pub prompt_tokens: Vec<i32>,
    /// Sampling policy for the request (mirrors the decode-relevant
    /// [`SamplingConfig`] fields; see [`sampling_to_serializable`]).
    pub sampling: SerializableSamplingState,
    /// Maximum tokens to generate (counted across the prefill first token and
    /// the decode continuation).
    pub max_tokens: u64,
    /// Listener address (`host:port`) the nodes return [`ResultFrame`]s to.
    /// A router bound to `0.0.0.0` or `[::]` sends that address; the prefill node
    /// replaces it with the one the request came from.
    pub reply_to: String,
    /// Router-chosen decode node (`host:port`) this prefill should hand the KV
    /// cache off to (issue #201).
    ///
    /// When `Some`, the prefill node forwards the [`DecodeMetaFrame`] and KV
    /// handoff to this address so the router balances the decode pool too.
    /// When `None` (also a frame without the field), the prefill node falls back
    /// to its own statically configured `--decode-peers` target.
    #[serde(default)]
    pub decode_target: Option<String>,
}

/// The per-request coordination metadata a prefill node forwards to a decode
/// node, sent immediately before the KV handoff frame.
///
/// The KV handoff frame carries the cache, the prompt token history, and the
/// prefill node's first generated token. The request's budget, sampling policy,
/// and `reply_to` travel with the node holding the client connection, so the
/// prefill node forwards them here for the decode node to continue with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecodeMetaFrame {
    /// Copied from [`PrefillRequestFrame::router_epoch`].
    pub router_epoch: RouterEpoch,
    /// Correlates with the originating [`PrefillRequestFrame::request_id`].
    pub request_id: u64,
    /// Maximum tokens to generate (matches the originating request budget).
    pub max_tokens: u64,
    /// Sampling policy for the decode continuation.
    pub sampling: SerializableSamplingState,
    /// Listener address the decode node returns its [`ResultFrame`] to.
    pub reply_to: String,
}

/// Which half of the generated stream a [`ResultFrame`] carries.
///
/// A disaggregated request's output is split: the prefill node samples the first
/// token, the decode node generates the continuation. The client orders the two
/// halves by phase before concatenating, the same split a [`StreamBridge`] merges
/// in a full router deployment.
///
/// [`StreamBridge`]: super::stream_bridge::StreamBridge
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResultPhase {
    /// The prefill node's first sampled token.
    FirstToken,
    /// The decode node's continuation (tokens after the first), ending the
    /// stream.
    Continuation,
}

/// Generated tokens a node returns to a request's `reply_to`.
///
/// `tokens` are the detokenized text pieces in order; `done` marks the terminal
/// frame of the request (the decode node sets it on the continuation); `error`
/// carries a generation error message instead of tokens when one occurred;
/// `generated_tokens` carries the worker's authoritative model-token count for
/// usage accounting (issue #387).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResultFrame {
    /// Copied from the frame this answers. The router drops a result without
    /// its own epoch.
    pub router_epoch: RouterEpoch,
    /// Correlates with the originating [`PrefillRequestFrame::request_id`].
    pub request_id: u64,
    /// Which half of the stream this frame carries.
    pub phase: ResultPhase,
    /// Detokenized text pieces, in generation order.
    pub tokens: Vec<String>,
    /// Token ids parallel to `tokens`. A missing id is encoded as `-1`;
    /// frames from older workers default to an empty list.
    #[serde(default)]
    pub token_ids: Vec<i32>,
    /// Stream sequence number of the FIRST token in this frame (issue #199).
    ///
    /// The decode role streams its continuation incrementally as multiple
    /// frames; the router uses this tag to detect gaps or reordering across
    /// the transport. Numbering starts at 1 for the first continuation token
    /// (sequence 0 is the prefill first token). `0` on frames that carry no
    /// continuation position (the first-token result, terminal/error frames
    /// without tokens, and frames from older senders via `serde(default)`),
    /// which the receiver treats as "unchecked".
    #[serde(default)]
    pub start_sequence: u64,
    /// `true` on the terminal frame of the request.
    pub done: bool,
    /// A generation error message, if the node hit one.
    pub error: Option<String>,
    /// The worker's authoritative count of model tokens this node generated for
    /// the request (issue #387).
    ///
    /// The prefill node sets it on its [`ResultPhase::FirstToken`] frame (the
    /// number of tokens it sampled: normally 1, or 0 on an immediate EOS at
    /// prefill); the decode node sets it on its terminal
    /// [`ResultPhase::Continuation`] frame (the number of tokens it generated
    /// after the handoff). The router sums the per-node counts to report
    /// `usage.completion_tokens`, which is exact even for byte-fallback
    /// tokenizers (e.g. Gemma `<0xXX>` byte sequences) where counting emitted
    /// detokenized text pieces under-counts: a single character can take several
    /// model tokens yet surface as one text piece, and a byte-fallback first
    /// token can surface as none.
    ///
    /// `None` on intermediate continuation frames (only the terminal frame
    /// carries the decode total) and on frames from a sender predating this
    /// field (decoded via `serde(default)`). When no frame in the stream carries
    /// a count, the router falls back to counting emitted text pieces.
    #[serde(default)]
    pub generated_tokens: Option<u64>,
    /// Whether the prefill node has a prompt-cache store (#2715).
    ///
    /// Single node reports `usage.prompt_tokens_details` exactly when its
    /// prompt-cache store exists, and in a disaggregated deployment that store
    /// lives on the worker, so the router reports the worker's setting rather
    /// than its own. The prefill node sets it on its successful
    /// [`ResultPhase::FirstToken`] frame; error frames and decode frames carry
    /// `None`, as does a frame from a sender predating this field (decoded
    /// via `serde(default)`), in which case the router falls back to its own
    /// `config.prompt_cache.is_enabled()`.
    #[serde(default)]
    pub prompt_cache_enabled: Option<bool>,
}

macro_rules! json_control_frame {
    ($ty:ty, $op:expr) => {
        impl $ty {
            /// The control operation tag this frame is carried under.
            pub const OPERATION: &'static str = $op;

            /// Encode this frame as a [`TransportMessage::Control`] ready to send.
            pub fn encode(&self) -> Result<TransportMessage> {
                let payload = serde_json::to_vec(self)?;
                Ok(TransportMessage::Control {
                    operation: Self::OPERATION.to_string(),
                    payload: Bytes::from(payload),
                })
            }

            /// Decode this frame from a control payload.
            pub fn decode(payload: &[u8]) -> Result<Self> {
                Ok(serde_json::from_slice(payload)?)
            }
        }
    };
}

pub(crate) const CANCEL_REQUEST: &str = "serve.cancel_request.v1";

/// Tell a decode node that the client of a request has left.
pub(crate) fn cancel_request(
    RequestKey {
        router_epoch,
        request_id,
    }: RequestKey,
) -> TransportMessage {
    let epoch = router_epoch.0.get().to_le_bytes();
    TransportMessage::Control {
        operation: CANCEL_REQUEST.into(),
        payload: Bytes::from([epoch, request_id.to_le_bytes()].concat()),
    }
}

/// The request that the payload of a [`cancel_request`] names.
pub(crate) fn cancelled_request(payload: &[u8]) -> Result<RequestKey> {
    let (Some((epoch, id)), 16) = (payload.split_first_chunk::<8>(), payload.len()) else {
        bail!("invalid cancellation");
    };
    Ok(RequestKey {
        router_epoch: RouterEpoch::from_le_bytes(*epoch).context("invalid cancellation")?,
        request_id: u64::from_le_bytes(id.try_into()?),
    })
}

impl DecodeMetaFrame {
    pub(crate) fn key(&self) -> RequestKey {
        RequestKey {
            router_epoch: self.router_epoch,
            request_id: self.request_id,
        }
    }
}

/// Report a frame the prefill role dropped. A peer can cause one per frame, so the
/// warnings have a budget and the rest is logged at debug. Text of the peer in
/// `what` must be bounded, see [`loggable_peer_text`].
pub(super) fn warn_prefill_intake(what: std::fmt::Arguments<'_>) {
    if handshake_warn_allowed(HandshakeWarnClass::PrefillIntake) {
        tracing::warn!("{what}");
    } else {
        tracing::debug!("{what}");
    }
}

/// Report a request that does not decode. The error can repeat a long string of it.
pub(super) fn warn_undecodable_request(error: &anyhow::Error) {
    warn_prefill_intake(format_args!(
        "prefill role: dropping undecodable prefill request frame (if its router runs another \
         mlxcel version, upgrade routers, prefill and decode nodes together): {}",
        loggable_peer_text(&format!("{error:#}"))
    ));
}

/// What the refusal of a request needs of it. Decoding it takes no memory for the
/// rest, which can be large.
///
/// Used by: the limits of a prefill node on requests, and its shutdown.
#[derive(Deserialize)]
pub(super) struct RequestHead {
    router_epoch: RouterEpoch,
    request_id: u64,
    pub reply_to: String,
}

impl RequestHead {
    pub fn decode(payload: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(payload)?)
    }

    pub fn key(&self) -> RequestKey {
        RequestKey {
            router_epoch: self.router_epoch,
            request_id: self.request_id,
        }
    }

    /// See [`PrefillRequestFrame::accepted_from`].
    pub fn accepted_from(mut self, router: &str) -> Option<Self> {
        bind_return_address(self.request_id, &mut self.reply_to, router).then_some(self)
    }
}

/// Make `router` the return address of a request that names it. Another address is
/// reported and refused.
fn bind_return_address(request_id: u64, reply_to: &mut String, router: &str) -> bool {
    if !PeerMatcher::literal(reply_to).matches(router) {
        warn_prefill_intake(format_args!(
            "prefill role: request {request_id} dropped, its return address {} is not the \
             authenticated router's, {router}",
            loggable_peer_text(reply_to)
        ));
        return false;
    }
    router.clone_into(reply_to);
    true
}

impl PrefillRequestFrame {
    /// Accept a request that `router`, an authenticated identity, sent, or
    /// `None` if it names another return address: an answer goes to the peer
    /// that asked, never to an address its frame names.
    ///
    /// An unspecified IP stands for "the address you see me connect from", as
    /// in the handshake. `reply_to` becomes the identity, so that everything
    /// derived from the request, on the decode node too, has a concrete address.
    ///
    /// Used by: the prefill role loop. Its refusals use [`RequestHead`].
    pub(crate) fn accepted_from(mut self, router: &str) -> Option<Self> {
        bind_return_address(self.request_id, &mut self.reply_to, router).then_some(self)
    }
}

json_control_frame!(PrefillRequestFrame, OP_PREFILL_REQUEST);
json_control_frame!(DecodeMetaFrame, OP_DECODE_META);
json_control_frame!(ResultFrame, OP_RESULT);

/// Split a [`TransportMessage::Control`] into its operation tag and payload,
/// rejecting a [`TransportMessage::TensorData`] frame (which belongs on the KV
/// handoff path, not the control path).
pub fn control_parts(message: TransportMessage) -> Result<(String, Bytes)> {
    match message {
        TransportMessage::Control { operation, payload } => Ok((operation, payload)),
        TransportMessage::TensorData { tensor_id, .. } => {
            let tensor_id = loggable_peer_text(&tensor_id);
            bail!("expected a control frame, got TensorData('{tensor_id}')")
        }
    }
}

/// Copy the decode-relevant fields of a live [`SamplingConfig`] into the
/// serializable mirror carried on the wire.
///
pub fn sampling_to_serializable(config: &SamplingConfig) -> SerializableSamplingState {
    let mut token_bias: Vec<_> = config
        .token_bias
        .iter()
        .map(|(&token_id, &bias)| SerializableTokenBiasEntry {
            token_id,
            bias_bits: bias.to_bits(),
            byte_fragment: config.token_bias.is_byte_fragment(token_id),
        })
        .collect();
    token_bias.sort_unstable_by_key(|entry| entry.token_id);

    SerializableSamplingState {
        temperature: config.temperature,
        top_k: config.top_k,
        top_p: config.top_p,
        min_p: config.min_p,
        seed: config.seed,
        repetition_penalty: config.repetition_penalty,
        dry_multiplier: config.dry_multiplier,
        dry_base: config.dry_base,
        dry_allowed_length: config.dry_allowed_length,
        dry_penalty_last_n: config.dry_penalty_last_n,
        dry_sequence_breakers: config.dry_sequence_breakers.clone(),
        frequency_penalty: config.frequency_penalty,
        presence_penalty: config.presence_penalty,
        top_n_sigma: config.top_n_sigma,
        typical_p: config.typical_p,
        p_less: config.p_less,
        penalty_last_n: config.penalty_last_n,
        visual_prefix_len: config.visual_prefix_len,
        stop_token_ids: config.stop_token_ids.clone(),
        token_bias,
        loop_detection: config.loop_detection,
        reasoning_budget: -1,
        thinking_enter_block_on_start: false,
        mirostat: config.mirostat,
        mirostat_tau: config.mirostat_tau,
        mirostat_eta: config.mirostat_eta,
        dynatemp_range: config.dynatemp_range,
        dynatemp_exponent: config.dynatemp_exponent,
        adaptive_target: config.adaptive_target,
        adaptive_decay: config.adaptive_decay,
        min_keep: config.min_keep,
        dry_breaker_heads: (*config.dry_breaker_heads).clone(),
    }
}

/// Reconstruct a live [`SamplingConfig`] from the serializable wire mirror.
pub fn sampling_from_serializable(state: &SerializableSamplingState) -> SamplingConfig {
    let mut token_bias = TokenBiasMap::new();
    for entry in &state.token_bias {
        let bias = f32::from_bits(entry.bias_bits);
        if entry.byte_fragment {
            token_bias.insert_byte_fragment(entry.token_id, bias);
        } else {
            token_bias.insert(entry.token_id, bias);
        }
    }

    SamplingConfig {
        temperature: state.temperature,
        top_k: state.top_k,
        top_p: state.top_p,
        min_p: state.min_p,
        seed: state.seed,
        repetition_penalty: state.repetition_penalty,
        dry_multiplier: state.dry_multiplier,
        dry_base: state.dry_base,
        dry_allowed_length: state.dry_allowed_length,
        dry_penalty_last_n: state.dry_penalty_last_n,
        dry_sequence_breakers: state.dry_sequence_breakers.clone(),
        frequency_penalty: state.frequency_penalty,
        presence_penalty: state.presence_penalty,
        top_n_sigma: state.top_n_sigma,
        typical_p: state.typical_p,
        p_less: state.p_less,
        penalty_last_n: state.penalty_last_n,
        visual_prefix_len: state.visual_prefix_len,
        stop_token_ids: state.stop_token_ids.clone(),
        token_bias,
        loop_detection: state.loop_detection,
        mirostat: state.mirostat,
        mirostat_tau: state.mirostat_tau,
        mirostat_eta: state.mirostat_eta,
        dynatemp_range: state.dynatemp_range,
        dynatemp_exponent: state.dynatemp_exponent,
        adaptive_target: state.adaptive_target,
        adaptive_decay: state.adaptive_decay,
        min_keep: state.min_keep,
        dry_breaker_heads: std::sync::Arc::new(state.dry_breaker_heads.clone()),
        // XTC is not yet part of the wire frame; the decode node
        // keeps the disabled baseline (`xtc_probability == 0.0`) until this
        // is wired into `SerializableSamplingState` as a follow-up. The
        // request-level `ignore_eos` flag (#1436) is likewise not represented
        // by this mirror; carrying the already-resolved token-bias map preserves
        // language bias but does not synthesize EOS suppression on this path.
        xtc_probability: Default::default(),
        xtc_threshold: Default::default(),
        xtc_special_token_ids: Default::default(),
    }
}

#[cfg(test)]
#[path = "serving_protocol_tests.rs"]
mod tests;
