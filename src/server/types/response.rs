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

//! OpenAI and llama-server compatible response types

use crate::server::ReasoningAliasField;
use serde::Serialize;

// ---------------------------------------------------------------------------
// Logprobs structures
// ---------------------------------------------------------------------------

/// Top-logprob alternative for a single token position (chat completions)
#[derive(Debug, Clone, Serialize)]
pub struct TopLogprob {
    /// Text representation of the token
    pub token: String,
    /// Log probability of this token
    pub logprob: f32,
    /// UTF-8 byte encoding of the token text (`null` for non-UTF-8 tokens)
    pub bytes: Option<Vec<u8>>,
}

/// Log probability data for a single generated token (chat completions)
#[derive(Debug, Clone, Serialize)]
pub struct TokenLogprob {
    /// Text representation of the token
    pub token: String,
    /// Log probability of this token
    pub logprob: f32,
    /// UTF-8 byte encoding of the token text (`null` for non-UTF-8 tokens)
    pub bytes: Option<Vec<u8>>,
    /// Top-k alternative tokens at this position (empty when `top_logprobs` is 0)
    pub top_logprobs: Vec<TopLogprob>,
}

/// Logprobs container for chat completion choices
#[derive(Debug, Clone, Serialize)]
pub struct ChatLogprobs {
    /// Per-token log probability data for the generated content
    pub content: Option<Vec<TokenLogprob>>,
}

/// Logprobs container for legacy text completion choices
#[derive(Debug, Clone, Serialize)]
pub struct CompletionLogprobs {
    /// Decoded token strings; a token holding part of a multi-byte character
    /// is reported as its raw bytes in OpenAI's legacy `bytes:\xNN` form
    pub tokens: Vec<String>,
    /// Log probability of each token
    pub token_logprobs: Vec<f32>,
    /// Character offset of each token within the completion text
    pub text_offset: Vec<usize>,
    /// Top-k alternatives at each position (each entry is `null` or a map of
    /// token→logprob, keyed the same way as `tokens`)
    pub top_logprobs: Vec<Option<std::collections::HashMap<String, f32>>>,
}

/// Breakdown of prompt tokens by origin.
///
/// Present in the response body as `usage.prompt_tokens_details` when the
/// prompt-prefix cache is active. Omitted (`null` / absent) when the cache
/// feature is disabled so that clients relying on the `null` sentinel do not
/// need any changes (wire compatibility for disabled mode).
#[derive(Debug, Clone, Serialize)]
pub struct PromptTokensDetails {
    /// Number of prompt tokens that were served directly from the KV prefix
    /// cache, bypassing recomputation in the prefill stage.
    pub cached_tokens: u64,
}

/// Token usage statistics
#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    /// Breakdown of prompt-token origins. `None` when the prompt-prefix cache
    /// feature is disabled (preserves wire compatibility for disabled mode).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

/// Chat completion choice
#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
    /// Log probabilities for output tokens; `null` when not requested
    pub logprobs: Option<ChatLogprobs>,
}

/// Chat message in response.
///
/// `content` is always serialized (as a string or JSON `null`) so the shape
/// matches the OpenAI / llama.cpp / vLLM convention: when the assistant
/// turn is a tool call with no accompanying text, `content` comes back as
/// explicit `null` rather than `""`. Routers that key on `content.is_null()`
/// to distinguish tool-only turns rely on this distinction
/// (`continuum-router/src/core/tool_calling/response.rs:21`,
/// `src/core/tool_calling/streaming.rs:258`).
#[derive(Debug, Clone, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: Option<String>,
    /// Reasoning / thinking scratchpad surfaced for thinking models (Qwen-style
    /// `<think>…</think>`, Gemma 4 `<|channel>thought…<channel|>`). Present only
    /// when the model produced reasoning; omitted otherwise so non-thinking
    /// responses keep the existing wire shape. Mirrors the OpenAI / vLLM
    /// `reasoning_content` convention and matches the streaming path's
    /// `delta.reasoning_content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// OpenRouter-compatible alias for `reasoning_content`. When enabled,
    /// both fields carry identical text and are omitted together otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tool calls made by the assistant (present when finish_reason is "tool_calls")
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallResponse>>,
    /// Structured Florence-2 task output (issue #1073): the parsed boxes,
    /// quad boxes, polygons, or OCR regions as JSON, in the shape built by
    /// `crate::models::florence2::structured_task_json`. `content` carries
    /// the same answer as human-readable text (identical to the CLI's
    /// output), so a standard OpenAI client keeps working while a
    /// coordinate-aware client reads this field instead of re-parsing the
    /// formatted string. mlxcel-specific extension following the same
    /// optional-field convention as `reasoning_content`: present only on
    /// Florence-2 responses, omitted everywhere else so the wire shape is
    /// unchanged for every other model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub florence2_result: Option<serde_json::Value>,
    /// Set only when `true`: this generation produced tokens but `content`
    /// came back empty anyway, with everything routed to `reasoning_content`
    /// instead. A reasoning model that exhausts `max_tokens` (or a
    /// `reasoning_budget`) before closing its thinking block leaves exactly
    /// this shape, and without this field it is indistinguishable from a
    /// clean, intentionally empty response. Mirrors
    /// `reasoning_display::is_reasoning_only`, which already names this
    /// condition for the CLI (#1721); this is the same condition surfaced on
    /// the HTTP API, which previously only logged it, and only for the
    /// narrower primed-thinking case (#467). Never `Some(false)`; omitted
    /// (`None`) otherwise so every existing client's wire shape is unchanged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_only: Option<bool>,
}

/// A single tool call in the response (OpenAI format)
#[derive(Debug, Clone, Serialize)]
pub struct ToolCallResponse {
    /// Unique tool call ID (format: "call_" + random string)
    pub id: String,
    /// Always "function"
    #[serde(rename = "type")]
    pub call_type: String,
    /// Function call details
    pub function: ToolCallFunctionResponse,
}

/// Function name + arguments in a tool call response
#[derive(Debug, Clone, Serialize)]
pub struct ToolCallFunctionResponse {
    /// Function name
    pub name: String,
    /// Stringified JSON arguments
    pub arguments: String,
}

/// Chat completion response
#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub system_fingerprint: Option<String>,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
    /// The b10621 `timings` block for this request (issue #1314), the same
    /// object the native `/completion` route answers with, `draft_*` keys
    /// included.
    ///
    /// Present only when a drafter executed at least one verify round, so a
    /// deployment that runs no drafter answers the byte-identical body it
    /// always did. Built by
    /// [`chat_timings`](super::native_completion::chat_timings), which owns
    /// that rule.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<super::native_completion::NativeTimings>,
}

impl ChatCompletionResponse {
    pub fn new(
        id: String,
        model: String,
        content: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: Option<String>,
    ) -> Self {
        Self::new_with_logprobs(
            id,
            model,
            content,
            prompt_tokens,
            completion_tokens,
            finish_reason,
            None,
        )
    }

    pub fn new_with_logprobs(
        id: String,
        model: String,
        content: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: Option<String>,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        Self {
            id,
            object: "chat.completion".to_string(),
            created: crate::server::clock::unix_seconds_now(),
            model,
            system_fingerprint: None,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: Some(content),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    florence2_result: None,
                    reasoning_only: None,
                },
                finish_reason,
                logprobs,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: None,
            },
            timings: None,
        }
    }

    /// Create a response with tool calls.
    ///
    /// When `content` is empty, the serialized message sets `content` to
    /// JSON `null` (per OpenAI / llama.cpp / vLLM convention for tool-only
    /// assistant turns). A non-empty `content` is preserved verbatim so
    /// mixed-content responses (text preamble + tool call) still round-trip.
    /// `finish_reason` is automatically set to "tool_calls".
    pub fn new_with_tool_calls(
        id: String,
        model: String,
        content: String,
        tool_calls: Vec<ToolCallResponse>,
        prompt_tokens: usize,
        completion_tokens: usize,
        logprobs: Option<ChatLogprobs>,
    ) -> Self {
        let message_content = if content.is_empty() {
            None
        } else {
            Some(content)
        };
        Self {
            id,
            object: "chat.completion".to_string(),
            created: crate::server::clock::unix_seconds_now(),
            model,
            system_fingerprint: None,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: message_content,
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: Some(tool_calls),
                    florence2_result: None,
                    reasoning_only: None,
                },
                finish_reason: Some("tool_calls".to_string()),
                logprobs,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: None,
            },
            timings: None,
        }
    }

    /// Populate `usage.prompt_tokens_details.cached_tokens` from the
    /// generation result's `cached_tokens` field. When `cached_tokens == 0`
    /// and `cache_enabled == false`, the details field is left as `None` to
    /// preserve wire compatibility. When `cache_enabled == true`, the field is
    /// always set (possibly to zero for a cold-miss request) so clients can
    /// distinguish "cache off" from "cache on but no hit".
    ///
    /// Used by: chat.rs (both streaming and non-streaming paths)
    #[must_use]
    pub fn with_cached_tokens(mut self, cached_tokens: usize, cache_enabled: bool) -> Self {
        if cache_enabled {
            self.usage.prompt_tokens_details = Some(PromptTokensDetails {
                cached_tokens: cached_tokens as u64,
            });
        }
        self
    }

    /// Attach this request's b10621 `timings` block (issue #1314), as built by
    /// [`chat_timings`](super::native_completion::chat_timings). `None` leaves
    /// the key absent, which is the whole wire shape of a non-speculative
    /// deployment. Chaining mirrors [`Self::with_cached_tokens`].
    ///
    /// Used by: chat.rs (non-streaming path)
    #[must_use]
    pub fn with_timings(
        mut self,
        timings: Option<super::native_completion::NativeTimings>,
    ) -> Self {
        self.timings = timings;
        self
    }

    /// Attach reasoning / thinking scratchpad text to the first choice's
    /// message as `reasoning_content`. `None` leaves the field absent (it is
    /// `#[serde(skip_serializing_if = "Option::is_none")]`), so non-thinking
    /// responses keep the existing wire shape. This is the non-streaming
    /// counterpart to the streaming `delta.reasoning_content` chunks; both are
    /// derived from the same `StreamFilter` so the two endpoints surface
    /// identical reasoning. Chaining mirrors `with_cached_tokens`.
    ///
    /// Used by: chat.rs (non-streaming path)
    #[must_use]
    pub fn with_reasoning_content(self, reasoning: Option<String>) -> Self {
        self.with_reasoning_content_alias_field(reasoning, ReasoningAliasField::Reasoning)
    }

    /// Attach reasoning while honoring the configured Chat Completions alias policy.
    #[must_use]
    pub fn with_reasoning_content_alias_field(
        mut self,
        reasoning: Option<String>,
        alias_field: ReasoningAliasField,
    ) -> Self {
        if let Some(choice) = self.choices.first_mut() {
            choice.message.reasoning = alias_field
                .emits_reasoning()
                .then(|| reasoning.clone())
                .flatten();
            choice.message.reasoning_content = reasoning;
        }
        self
    }

    /// Attach the structured Florence-2 task output (issue #1073) to the
    /// first choice's message as the `florence2_result` extension field.
    /// `None` leaves the field absent
    /// (`#[serde(skip_serializing_if = "Option::is_none")]`), so every
    /// non-Florence-2 response keeps the existing wire shape. Chaining
    /// mirrors `with_reasoning_content`.
    ///
    /// Used by: chat.rs (non-streaming path)
    #[must_use]
    pub fn with_florence2_result(mut self, structured: Option<serde_json::Value>) -> Self {
        if let Some(choice) = self.choices.first_mut() {
            choice.message.florence2_result = structured;
        }
        self
    }

    /// Flag a generation that produced tokens but left `content` empty because
    /// everything stayed in `reasoning_content` (see [`ChatMessage::reasoning_only`]
    /// for why this needs a dedicated field rather than being inferred from
    /// `finish_reason` plus an empty `content`). `false` leaves the field absent,
    /// so the common case keeps the existing wire shape. Chaining mirrors
    /// `with_florence2_result`.
    ///
    /// Used by: chat.rs (non-streaming path)
    #[must_use]
    pub fn with_reasoning_only(mut self, reasoning_only: bool) -> Self {
        if let Some(choice) = self.choices.first_mut() {
            choice.message.reasoning_only = reasoning_only.then_some(true);
        }
        self
    }
}

/// Text completion choice
#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    /// Log probabilities for output tokens; `null` when not requested
    pub logprobs: Option<CompletionLogprobs>,
}

/// Text completion response
#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub system_fingerprint: Option<String>,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

impl CompletionResponse {
    pub fn new(
        id: String,
        model: String,
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: Option<String>,
    ) -> Self {
        Self::new_with_logprobs(
            id,
            model,
            text,
            prompt_tokens,
            completion_tokens,
            finish_reason,
            None,
        )
    }

    pub fn new_with_logprobs(
        id: String,
        model: String,
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: Option<String>,
        logprobs: Option<CompletionLogprobs>,
    ) -> Self {
        Self {
            id,
            object: "text_completion".to_string(),
            created: crate::server::clock::unix_seconds_now(),
            model,
            system_fingerprint: None,
            choices: vec![CompletionChoice {
                index: 0,
                text,
                finish_reason,
                logprobs,
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: None,
            },
        }
    }

    /// Populate `usage.prompt_tokens_details.cached_tokens`, exactly as
    /// [`ChatCompletionResponse::with_cached_tokens`] does (#1473).
    ///
    /// `/v1/completions` gained prompt-cache coverage with #1473, and a cache
    /// that is only faster is a cache a client cannot verify: with the cache
    /// enabled the field is always set, so zero means "on, cold" rather than
    /// "off".
    ///
    /// Used by: completions.rs (both the streaming and non-streaming paths)
    #[must_use]
    pub fn with_cached_tokens(mut self, cached_tokens: usize, cache_enabled: bool) -> Self {
        if cache_enabled {
            self.usage.prompt_tokens_details = Some(PromptTokensDetails {
                cached_tokens: cached_tokens as u64,
            });
        }
        self
    }
}

/// Error response
#[derive(Debug, Clone, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
    /// HTTP status code (not serialized — used by IntoResponse)
    #[serde(skip)]
    pub status: axum::http::StatusCode,
}

#[derive(Debug, Clone, Serialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub code: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub estimated_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_bytes: Option<u64>,
}

impl ErrorResponse {
    pub fn new(message: impl Into<String>, error_type: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::BAD_REQUEST,
        }
    }

    pub fn service_unavailable(message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: "server_busy".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    /// Build a `504 Gateway Timeout` error. Used by the audio endpoints when the
    /// dedicated worker thread does not reply within the configured per-request
    /// timeout, so a stuck or pathologically slow request frees its blocking
    /// thread and returns a structured error instead of hanging.
    pub fn gateway_timeout(message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: "server_timeout".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::GATEWAY_TIMEOUT,
        }
    }

    /// Build a `500 Internal Server Error`. Used by routes that hit a
    /// server-side failure (a panicked worker task, a malformed provider
    /// result, a response-builder error) rather than a problem with the
    /// request itself, so the status reflects the fault's true owner.
    pub fn internal_server_error(message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: "server_error".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    /// Build a `499 Client Closed Request`, the non-standard status nginx logs
    /// when the client went away before the response was ready.
    ///
    /// Defensive (issue #1766): the video-frames fallback maps its
    /// `Cancelled` error here, which no route receives today, because the
    /// routes' token is cancelled only by its drop guard while the handler
    /// future is being dropped. If a later caller cancels while still
    /// polling, the status keeps that request out of the 400s, which would
    /// blame the client.
    pub fn client_closed_request() -> Self {
        Self {
            error: ErrorDetail {
                message: "The client closed the connection before the request finished.".into(),
                error_type: "client_closed_request".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::from_u16(499)
                .unwrap_or(axum::http::StatusCode::BAD_REQUEST),
        }
    }

    /// Build b10621's `ERROR_TYPE_NOT_SUPPORTED`: a `501` whose error type is
    /// the `not_supported_error` string upstream emits.
    ///
    /// Distinct from [`Self::not_implemented`], whose `not_implemented` type is
    /// mlxcel's own spelling for "this deployment has no model for that". This
    /// one is for a capability the loaded model genuinely cannot have, which is
    /// how `POST /infill` refuses a checkpoint with no fill-in-the-middle
    /// tokens (#1442), and a client matching on upstream's type string keeps
    /// working.
    pub fn not_supported(message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: "not_supported_error".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::NOT_IMPLEMENTED,
        }
    }

    /// Build a `501 Not Implemented` error. Used by the audio endpoints to
    /// report that no model is loaded for the requested audio direction while
    /// the request itself parsed successfully.
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self {
            error: ErrorDetail {
                message: message.into(),
                error_type: "not_implemented".into(),
                code: None,
                estimated_bytes: None,
                budget_bytes: None,
            },
            status: axum::http::StatusCode::NOT_IMPLEMENTED,
        }
    }
}

impl axum::response::IntoResponse for ErrorResponse {
    fn into_response(self) -> axum::response::Response {
        (self.status, axum::Json(self)).into_response()
    }
}

/// One entry of a [`TokenizeResponse`].
///
/// b10621 answers `/tokenize` with a flat id array by default and with one
/// `{id, piece}` object per token when the request set `with_pieces`. The two
/// shapes share the `tokens` key, so the element type is what varies (#1442).
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum TokenizeEntry {
    /// The default shape: the token id on its own.
    Id(i32),
    /// The `with_pieces` shape. `piece` is a JSON string when the token's bytes
    /// are valid UTF-8 and an array of byte values when they are not, which is
    /// how a client reassembles text across a token that carries part of a
    /// multi-byte character.
    Piece { id: i32, piece: serde_json::Value },
}

/// Tokenize response (POST /tokenize)
#[derive(Debug, Clone, Serialize)]
pub struct TokenizeResponse {
    pub tokens: Vec<TokenizeEntry>,
}

/// Detokenize response (POST /detokenize)
#[derive(Debug, Clone, Serialize)]
pub struct DetokenizeResponse {
    pub content: String,
}

/// Transcription/translation response (POST /v1/audio/transcriptions and
/// /v1/audio/translations).
///
/// The default `json` response format serializes to `{ "text": ... }`; the
/// optional fields are populated only for `verbose_json` and are omitted
/// otherwise.
#[derive(Debug, Clone, Serialize)]
pub struct AudioTranscriptionResponse {
    /// Recognized text.
    pub text: String,
    /// Detected or supplied source language (verbose responses only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Source audio duration in seconds (verbose responses only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f32>,
    /// Per-window transcript segments (verbose responses only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segments: Option<Vec<TranscriptionSegment>>,
}

/// One transcript segment as serialized by the OpenAI-compatible
/// `verbose_json` response.
#[derive(Debug, Clone, Serialize)]
pub struct TranscriptionSegment {
    /// Zero-based segment index.
    pub id: usize,
    /// Window start offset in mel frames (100 per second), as OpenAI reports it.
    pub seek: usize,
    /// Segment start in seconds.
    pub start: f32,
    /// Segment end in seconds.
    pub end: f32,
    /// Segment text.
    pub text: String,
}

/// The resolved side-model capability block of `GET /props` (#1452).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ServerCapabilities {
    /// Whether generation routes serve requests.
    pub generation: bool,
    /// The b10621 mode flag that restricted this server, `null` when none did.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub serving_mode: Option<&'static str>,
    /// The embedding worker, absent when none is loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingCapability>,
    /// The rerank worker, absent when none is loaded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reranking: Option<RerankCapability>,
}

/// What the loaded embedding checkpoint resolved.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct EmbeddingCapability {
    pub model: String,
    /// Width of one vector.
    pub dim: usize,
    /// The pooling really in force: `cls`, `mean`, `max` or `lasttoken`.
    pub pooling: String,
    /// The `--embd-normalize` value an unqualified request gets.
    pub embd_normalize: i32,
    /// Whether the family returns one vector per token.
    pub multi_vector: bool,
}

/// What the loaded reranker resolved.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RerankCapability {
    pub model: String,
    /// `sequence_classifier`, `generative_text` or `generative_vl`.
    pub kind: String,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- Usage serialization ------------------------------------

    /// When `prompt_tokens_details` is `None` the field must be omitted from
    /// the JSON output entirely (wire compatibility for disabled-cache mode).
    #[test]
    fn usage_without_cache_omits_prompt_tokens_details() {
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            prompt_tokens_details: None,
        };
        let json = serde_json::to_value(&usage).unwrap();
        assert!(
            !json
                .as_object()
                .unwrap()
                .contains_key("prompt_tokens_details"),
            "prompt_tokens_details must be absent when None"
        );
        assert_eq!(json["prompt_tokens"], 10);
        assert_eq!(json["completion_tokens"], 5);
        assert_eq!(json["total_tokens"], 15);
    }

    /// When `prompt_tokens_details` is `Some`, the field must be present and
    /// carry the correct `cached_tokens` value.
    #[test]
    fn usage_with_cache_includes_prompt_tokens_details() {
        let usage = Usage {
            prompt_tokens: 100,
            completion_tokens: 20,
            total_tokens: 120,
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens: 64 }),
        };
        let json = serde_json::to_value(&usage).unwrap();
        assert_eq!(json["prompt_tokens_details"]["cached_tokens"], 64);
    }

    /// `with_cached_tokens` must populate the field when `cache_enabled=true`.
    #[test]
    fn with_cached_tokens_sets_details_when_cache_enabled() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "hi".to_string(),
            50,
            10,
            Some("stop".to_string()),
        )
        .with_cached_tokens(32, true);

        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 32);
    }

    /// `with_cached_tokens` must leave the field absent when `cache_enabled=false`.
    #[test]
    fn with_cached_tokens_omits_details_when_cache_disabled() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "hi".to_string(),
            50,
            10,
            Some("stop".to_string()),
        )
        .with_cached_tokens(99, false);

        let json = serde_json::to_value(&resp).unwrap();
        assert!(
            !json["usage"]
                .as_object()
                .unwrap()
                .contains_key("prompt_tokens_details"),
            "prompt_tokens_details must be absent when cache is disabled"
        );
    }

    /// `with_cached_tokens` with zero and `cache_enabled=true` should still
    /// emit the field (cold miss on a cache-enabled server).
    #[test]
    fn with_cached_tokens_zero_with_cache_enabled_emits_field() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "hi".to_string(),
            50,
            10,
            Some("stop".to_string()),
        )
        .with_cached_tokens(0, true);

        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    }

    // -- reasoning_content (thinking-scratchpad surface) --------

    /// A plain response (no reasoning) must omit `reasoning_content` so the
    /// wire shape is unchanged for non-thinking models.
    #[test]
    fn reasoning_content_absent_when_none() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "the answer".to_string(),
            10,
            5,
            Some("stop".to_string()),
        )
        .with_reasoning_content(None);

        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert!(
            !message
                .as_object()
                .unwrap()
                .contains_key("reasoning_content"),
            "reasoning_content must be absent when None, got: {message}"
        );
        assert!(
            !message.as_object().unwrap().contains_key("reasoning"),
            "reasoning must be absent when reasoning_content is absent, got: {message}"
        );
        assert_eq!(message["content"], "the answer");
    }

    /// When reasoning is present, `with_reasoning_content` must surface it on
    /// the first choice's message as `reasoning_content`.
    #[test]
    fn reasoning_content_present_when_some() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "the answer".to_string(),
            10,
            5,
            Some("stop".to_string()),
        )
        .with_reasoning_content(Some("let me think about hash tables".to_string()));

        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert_eq!(
            message["reasoning_content"],
            "let me think about hash tables"
        );
        assert_eq!(message["reasoning"], message["reasoning_content"]);
        assert_eq!(message["content"], "the answer");
    }

    #[test]
    fn reasoning_alias_field_none_suppresses_alias() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "the answer".to_string(),
            10,
            5,
            Some("stop".to_string()),
        )
        .with_reasoning_content_alias_field(
            Some("private scratchpad".to_string()),
            ReasoningAliasField::None,
        );

        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], "private scratchpad");
        assert!(
            !message.as_object().unwrap().contains_key("reasoning"),
            "the disabled alias must be omitted, got: {message}"
        );
    }

    // -- florence2_result (structured task output, issue #1073) --

    /// A non-Florence-2 response must omit `florence2_result` entirely so
    /// the wire shape is unchanged for every other model.
    #[test]
    fn florence2_result_absent_when_none() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "hello".to_string(),
            10,
            5,
            Some("stop".to_string()),
        )
        .with_florence2_result(None);

        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert!(
            !message
                .as_object()
                .unwrap()
                .contains_key("florence2_result"),
            "florence2_result must be absent when None, got: {message}"
        );
    }

    /// A Florence-2 response carries both the rendered text in `content` and
    /// the structured coordinates in `florence2_result`, side by side.
    #[test]
    fn florence2_result_present_alongside_text_content() {
        let structured = serde_json::json!({
            "task": "<OD>",
            "kind": "bboxes",
            "bboxes": [[9.6, 54.1, 316.5, 474.1]],
            "labels": ["cat"],
        });
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "cat: [9.6, 54.1, 316.5, 474.1]".to_string(),
            581,
            25,
            Some("stop".to_string()),
        )
        .with_florence2_result(Some(structured));

        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert_eq!(message["content"], "cat: [9.6, 54.1, 316.5, 474.1]");
        assert_eq!(message["florence2_result"]["task"], "<OD>");
        assert_eq!(message["florence2_result"]["kind"], "bboxes");
        assert_eq!(message["florence2_result"]["bboxes"][0][0], 9.6);
        assert_eq!(message["florence2_result"]["labels"][0], "cat");
    }

    // -- OpenAI/llama.cpp/vLLM tool-call content=null shape --
    //
    // continuum-router documents the target OpenAI/llama.cpp format with
    // `"content": null` for tool-only assistant turns
    // (`src/core/tool_calling/response.rs:21`). These tests lock the wire
    // shape so the router's null-check consumers keep working.

    #[test]
    fn tool_only_turn_serializes_content_as_null() {
        let tool_call = ToolCallResponse {
            id: "call_abc".to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunctionResponse {
                name: "get_current_time".to_string(),
                arguments: "{\"format\":\"human\"}".to_string(),
            },
        };
        let resp = ChatCompletionResponse::new_with_tool_calls(
            "chatcmpl-1".to_string(),
            "g4".to_string(),
            String::new(),
            vec![tool_call],
            10,
            5,
            None,
        );
        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert!(
            message["content"].is_null(),
            "tool-only turn must serialize content as JSON null, got: {}",
            message
        );
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            message["tool_calls"][0]["function"]["name"],
            "get_current_time"
        );
    }

    #[test]
    fn tool_call_with_text_preamble_preserves_content() {
        // Mixed responses (text + tool call) must keep the preamble string
        // intact; the null treatment is reserved for empty-content tool-only
        // turns. Round-trip the OpenAI "content alongside tool_calls" shape.
        let tool_call = ToolCallResponse {
            id: "call_xyz".to_string(),
            call_type: "function".to_string(),
            function: ToolCallFunctionResponse {
                name: "calculator".to_string(),
                arguments: "{\"expression\":\"2+2\"}".to_string(),
            },
        };
        let resp = ChatCompletionResponse::new_with_tool_calls(
            "chatcmpl-2".to_string(),
            "g4".to_string(),
            "Let me compute that.".to_string(),
            vec![tool_call],
            10,
            8,
            None,
        );
        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert_eq!(message["content"], "Let me compute that.");
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn regular_response_serializes_content_as_string() {
        let resp = ChatCompletionResponse::new(
            "chatcmpl-3".to_string(),
            "g4".to_string(),
            "hello world".to_string(),
            5,
            3,
            Some("stop".to_string()),
        );
        let json = serde_json::to_value(&resp).unwrap();
        let message = &json["choices"][0]["message"];
        assert_eq!(message["content"], "hello world");
        assert!(
            message.get("tool_calls").is_none() || message["tool_calls"].is_null(),
            "non-tool response must omit tool_calls field"
        );
    }

    #[test]
    fn regular_response_with_empty_content_serializes_as_empty_string() {
        // A regular (non-tool) response with explicitly empty text stays a
        // string — the null treatment is specific to tool-only turns. This
        // prevents a refactor from accidentally broadening the null rule.
        let resp = ChatCompletionResponse::new(
            "chatcmpl-4".to_string(),
            "g4".to_string(),
            String::new(),
            5,
            0,
            Some("length".to_string()),
        );
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["choices"][0]["message"]["content"], "");
    }

    // -- with_reasoning_only --------------------------------------

    /// `with_reasoning_only(true)` must set the field and serialize it.
    #[test]
    fn with_reasoning_only_true_sets_and_serializes_field() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            String::new(),
            50,
            10,
            Some("length".to_string()),
        )
        .with_reasoning_only(true);

        assert_eq!(resp.choices[0].message.reasoning_only, Some(true));
        let json = serde_json::to_value(&resp).unwrap();
        assert_eq!(json["choices"][0]["message"]["reasoning_only"], true);
    }

    /// `with_reasoning_only(false)` must leave the field absent, so the common
    /// (not-reasoning-only) case keeps the existing wire shape byte for byte.
    #[test]
    fn with_reasoning_only_false_omits_field() {
        let resp = ChatCompletionResponse::new(
            "id".to_string(),
            "model".to_string(),
            "the answer".to_string(),
            50,
            10,
            Some("stop".to_string()),
        )
        .with_reasoning_only(false);

        assert_eq!(resp.choices[0].message.reasoning_only, None);
        let json = serde_json::to_value(&resp).unwrap();
        assert!(
            !json["choices"][0]["message"]
                .as_object()
                .unwrap()
                .contains_key("reasoning_only"),
            "reasoning_only must be absent when false"
        );
    }
}
