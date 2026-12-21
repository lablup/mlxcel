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

//! Chat template processing for OpenAI-compatible messages
//!
//! Applies Jinja2 chat templates from tokenizer_config.json to format
//! conversation messages into model-specific prompts.
//!
//! # Template environment
//!
//! Every render goes through [`configure_environment`], the single funnel where
//! the minijinja environment gets its limits and its template-facing callables.
//! Templates published on HuggingFace are written against `transformers`, which
//! is Jinja2 on CPython, so the environment provides what those templates assume
//! exists:
//!
//! * `raise_exception(msg)`: the template refusing a caller-supplied value.
//!   Errors it raises carry a [`TemplateRejection`] source so the caller can tell
//!   them apart from an engine-side render failure.
//! * `strftime_now(format)`: the current time in the host zone, formatted with
//!   `format`, for templates that stamp a date into a system prompt.
//! * `tojson(value, ensure_ascii=..., indent=..., separators=..., sort_keys=...)`: an
//!   mlxcel-owned filter that shadows minijinja's builtin and reproduces CPython
//!   `json.dumps` byte for byte, defaulting to `ensure_ascii=False` the way
//!   `transformers` does. The builtin rejects every kwarg but `indent` and emits
//!   compact JSON, which both breaks tool-calling templates outright and, where
//!   it does render, tokenizes differently from the provider's own prompt. The
//!   implementation and its exact CPython semantics live in
//!   [`super::chat_template_json`].
//! * Python string, dict and list methods (`.split()`, `.strip()`, `.items()`,
//!   `.get()`, …) through minijinja's unknown-method callback.

#[path = "chat_template_role_order.rs"]
mod role_order;

use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use minijinja::{Environment, ErrorKind, Value};
use serde::{Deserialize, Serialize};

use super::chat_template_kwargs::ChatTemplateKwargs;
use super::tool_calls::{self, ToolCallFormat};
use super::types::request::Tool;

/// A message in the conversation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Borrowed serialization shape for templates that require typed text parts.
///
/// The explicit, exhaustive destructuring in [`From`] makes adding a field to
/// [`ChatMessage`] a compile error here until that field is preserved in this
/// rendering shape as well.
#[derive(Serialize)]
struct TypedTextChatMessage<'a> {
    role: &'a str,
    content: [TypedTextContentPart<'a>; 1],
}

#[derive(Serialize)]
struct TypedTextContentPart<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
}

impl<'a> From<&'a ChatMessage> for TypedTextChatMessage<'a> {
    fn from(message: &'a ChatMessage) -> Self {
        let ChatMessage { role, content } = message;
        Self {
            role,
            content: [TypedTextContentPart {
                kind: "text",
                text: content,
            }],
        }
    }
}

/// Sentinel attached as the [`std::error::Error::source`] of every error a
/// chat template raises through the `raise_exception(...)` callable.
///
/// A template calls `raise_exception` to refuse a **caller-supplied** value it
/// does not accept: an unknown `reasoning_effort`, an unsupported role, a role
/// order it forbids. That is a 400-class client error and must be told apart
/// from an engine-side render failure (an unimplemented filter, a malformed
/// template), which is a server-side limitation that legitimately degrades to
/// `chat_request::render_simple_fallback`.
///
/// `minijinja::ErrorKind::InvalidOperation` cannot be that discriminator on its
/// own: minijinja raises the same kind for genuine engine problems, so keying
/// on the kind would convert real render failures into 400s, which is the
/// opposite mistake. Keying on the message text is worse still, since a template
/// author picks that wording freely. Attaching this sentinel instead gives an
/// exact, type-level answer with no string matching, recovered by
/// [`template_rejection_message`].
///
/// The sentinel survives to the render call site. minijinja's VM annotates a
/// propagating error with file and line information in place (`process_err` in
/// `minijinja::vm`) rather than replacing it, and the few paths that do wrap
/// (include, loop recursion, `super()`) attach the original through
/// `with_source`, so the sentinel stays reachable through `source()` links in
/// every case. `template_rejection_message` walks the whole chain rather than
/// checking one level for exactly that reason.
#[derive(Debug, Clone)]
pub struct TemplateRejection {
    message: String,
}

impl TemplateRejection {
    /// Cap on the template message copied into the client-facing 400.
    ///
    /// Rejection messages routinely interpolate the offending caller value
    /// (`'Unexpected reasoning effort ' ~ reasoning_effort ~ ...`), so the text
    /// is partly client-controlled. Bounding the copy keeps a multi-megabyte
    /// kwarg value out of the HTTP error body. It also bounds what reaches the
    /// server log on this path: [`super::chat_request`]'s
    /// `reject_if_template_rejection` logs this already-truncated message at
    /// `INFO` and then returns, so the untruncated `WARN ... using fallback`
    /// line its caller would otherwise log is unreachable for a
    /// `raise_exception` rejection. That `WARN` line still fires, untruncated,
    /// for a genuine render failure that degrades to the fallback prompt
    /// instead of being rejected.
    const MAX_MESSAGE_CHARS: usize = 512;

    pub(super) fn new(message: &str) -> Self {
        Self {
            message: truncate_chars(message, Self::MAX_MESSAGE_CHARS),
        }
    }

    /// The template's own message, truncated to [`Self::MAX_MESSAGE_CHARS`].
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl std::fmt::Display for TemplateRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the chat template rejected this request")
    }
}

impl std::error::Error for TemplateRejection {}

/// Recover a template's own rejection message from a render error.
///
/// Returns `Some` only when the render failed because the template itself
/// called `raise_exception(...)` (see [`TemplateRejection`]), and `None` for
/// every engine-side failure. Callers use this to split a client error (400,
/// message echoed back) from a server-side render limitation (fall back to a
/// plain prompt, as before).
///
/// Works on the `anyhow::Error` returned by the `apply*` entry points: those
/// add a `Context` layer over the `minijinja::Error`, and `anyhow`'s chain
/// walks `source()` links, so the sentinel is reachable from the outermost
/// error.
// Used by: chat_request
pub fn template_rejection_message(err: &anyhow::Error) -> Option<&str> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<TemplateRejection>())
        .map(TemplateRejection::message)
}

/// Flatten chat-template content items to the text a template without media
/// content items receives: the `text` of every item, in order, joined with no
/// separator. A plain string passes through unchanged; media items carry no
/// text and drop out.
///
/// One definition for both fronts (issue #1766). The server's typed-message
/// render flattens every message through it, and the CLI flattens its user
/// turn through it whenever it renders without a content list, so two
/// video-frames fallback clips reach an `image`-less template as the same text
/// from `mlxcel generate` and from `/v1/chat/completions`.
///
/// Used by: `server::chat_request` (`build_chat_messages_with_thinking` and
/// `build_raw_json_messages_with_thinking`), `commands::generate`
/// (`CliPromptMedia::flattened_text`) and `server::deepseek_v32_chat`
/// (content-part lists).
pub fn flatten_template_text(content: &serde_json::Value) -> String {
    match content {
        serde_json::Value::String(text) => text.clone(),
        serde_json::Value::Array(parts) => parts
            .iter()
            .filter_map(|part| part.get("text").and_then(serde_json::Value::as_str))
            .collect(),
        _ => String::new(),
    }
}

type ImageCountValidator = fn(&str, usize) -> Result<()>;

fn image_count_validator_for(family: crate::models::ModelType) -> Option<ImageCountValidator> {
    match family {
        crate::models::ModelType::GraniteDoclingVLM => {
            Some(crate::multimodal::granite_docling_prompt::check_placeholders)
        }
        crate::models::ModelType::OxrVL => Some(crate::vision::oxr_vl::check_placeholders),
        _ => None,
    }
}

/// Chat template processor
#[derive(Clone)]
pub struct ChatTemplateProcessor {
    template: String,
    compiled_template:
        Arc<OnceLock<std::result::Result<Environment<'static>, ChatTemplateCompileError>>>,
    role_order: Arc<role_order::RoleOrderProbes>,
    bos_token: String,
    eos_token: String,
    add_generation_prompt: bool,
    /// Whether typed [`ChatMessage`] renders must express text as content parts.
    ///
    /// Some multimodal checkpoint templates silently drop a plain string even
    /// though they render an equivalent typed text part.  This is detected once
    /// while loading the checkpoint and never changes the raw JSON contract.
    wrap_string_content: bool,
    /// Cached result of `supports_tools()` introspection.
    /// `None` means not yet computed.
    supports_tools_cached: Option<bool>,
    /// The tool-call format a forced `tool_choice` can grammar-constrain on
    /// this template (#1319), detected once at construction from the template
    /// text by [`detect_forced_tool_call_format`]. `None` for templates whose
    /// wire shape is not a fixed JSON wrapper (ATEM, XML dialects, Gemma 4,
    /// ...) and for templates without tool markers.
    forced_tool_call_format: Option<ToolCallFormat>,
    /// Default value for the `enable_thinking` Jinja kwarg when the request
    /// (or its server-side merge with CLI/env defaults) does not provide one.
    ///
    /// Mirrors upstream `TokenizerWrapper.apply_chat_template`'s
    /// `enable_thinking=self.has_thinking` default added in mlx-lm PR #1114
    /// Plumbed in by `server::startup::resolve_chat_template`
    /// from [`crate::tokenizer::ThinkingMarkers::has_thinking`] right after
    /// the tokenizer loads — so a thinking model defaults to `enable_thinking=true`
    /// while a non-thinking model defaults to `false`.
    ///
    /// `false` is the conservative earlier default and is kept for any
    /// path that constructs a processor without a corresponding tokenizer
    /// (template-string overrides, `Default`, tests).
    default_enable_thinking: bool,
    /// The model uses the closed thinking block for ordinary chat or transcription.
    prefer_direct_answers: bool,
    /// Text appended to a *generation* render whose output stops at a bare
    /// role opener the checkpoint's own processor completes in Python.
    ///
    /// LLM-jp-VL is the case this exists for: its shipped `chat_template.jinja`
    /// ends an `add_generation_prompt` render at `<|start|>assistant`, and
    /// `LLMjpVLProcessor.apply_chat_template` then does
    /// `text += "<|channel|>final<|message|>"`. A bare template render is
    /// therefore an incomplete prompt, and the model is left to pick a Harmony
    /// channel instead of being told to answer in `final`.
    ///
    /// Keyed on the model family rather than on the trailing text alone,
    /// because other Harmony templates (gpt-oss) also end at
    /// `<|start|>assistant` and must NOT be forced onto the final channel. It
    /// applies only when `add_generation_prompt` is true and the render really
    /// does end at the opener, so a history render (the prompt cache's
    /// boundary snapshot) and a template that already emitted the channel are
    /// both left alone.
    generation_prompt_suffix: Option<GenerationPromptSuffix>,
    /// How the server numbers image tags in each message for a family whose
    /// template renders `content` as a string (#3265).
    ///
    /// Phi-3V and Phi-4MM templates drop image parts, so the server writes each
    /// image's `<|image_N|>` tag into the message the image came from, numbered
    /// across the whole conversation. Without this the runtime inserts every
    /// tag at the first user turn. Keyed on the model family, like
    /// [`Self::generation_prompt_suffix`], and set only when the template does
    /// not render image parts itself.
    numbered_image_tags: Option<NumberedImageTags>,
    /// DeepSeek-VL2 formats each message with its checkpoint processor.
    pub(crate) deepseek_vl2: Option<super::deepseek_vl2_chat::Renderer>,
    image_count_validator: Option<ImageCountValidator>,
    /// A native, code-rendered chat format that replaces the Jinja template
    /// entirely (#1338).
    ///
    /// Kimi K3 ships no template: its XTML chat format is rendered in code and
    /// emits token ids directly. When this is `Some`, the request-preparation
    /// path branches into the native renderer and never touches
    /// `self.template`; the processor is still the object the routes hold, so
    /// tool support, the thinking default and the kwargs plumbing all keep one
    /// answer per loaded model. Attached by `AppState` at construction from the
    /// loaded tokenizer, so every route and every test that builds an
    /// `AppState` gets the same wiring.
    kimi_k3: Option<Arc<super::kimi_k3_chat::KimiK3Renderer>>,
    /// Qwen4 (`qwen4_moe`) data-segment encoder (issue #3767). The Jinja
    /// template still renders; this encodes a render whose message text was
    /// marked as data, so control-token spellings a user typed stay ordinary
    /// text as they do in the reference tokenizer. `None` for every other
    /// family. Attached by `AppState` beside the native renderers.
    qwen4_segments: Option<Arc<super::qwen4_chat_segments::Qwen4SegmentEncoder>>,
    /// The loaded tokenizer's vocabulary family is Kimi K3 but [`Self::kimi_k3`]
    /// is `None` (#1743 security review).
    ///
    /// `KimiK3Renderer::new` requires all six control-token spellings named in
    /// the vocabulary; a checkpoint whose `added_tokens_decoder` names only
    /// some of them (the structural four, say) still has a live control block
    /// that `MlxcelTokenizer::encode` recognizes with special parsing on, but
    /// gets no renderer to keep message text away from it. Falling back to the
    /// generic template in that case is the same fail-open shape the router
    /// path was fixed for in a6aac844, just reached through `AppState`
    /// instead of the disaggregated router. `prepare_chat_request_with_cache`
    /// refuses the request instead of reaching that fallback when this is set.
    kimi_k3_family_unrenderable: bool,
    /// The model is a Qwen4 one (or loaded a Qwen4 tiktoken vocabulary) but
    /// no [`Self::qwen4_segments`] encoder could be attached (issue #3770).
    /// The flat path would recognize control-token spellings in message
    /// text, so request preparation refuses instead, as for
    /// [`Self::kimi_k3_family_unrenderable`].
    qwen4_segments_unavailable: bool,
    /// The native DeepSeek-V4 prompt encoder (#3205), the Rust port of the
    /// checkpoint family's official `encoding_dsv4.py`.
    ///
    /// The DeepSeek-V4 checkpoint template never reads `tools`, `tool_calls`,
    /// tool results or `reasoning_effort`, so when this is `Some` the
    /// request-preparation path renders through the encoder instead of
    /// `self.template`. `self.template` stays the checkpoint's own (the
    /// thinking-marker inference still reads it). Attached by `AppState` at
    /// construction when the model is `deepseek_v4`, the template is the
    /// checkpoint's own rather than an operator override, and that template
    /// does not already render DSML itself; see
    /// `state::attach_native_chat_renderer_for_model`.
    deepseek_v4: Option<Arc<super::deepseek_v4_chat::DeepSeekV4Renderer>>,
    /// The code-defined renderer `tokenizer_config.json` names through
    /// `chat_template_type` (DeepSeek-V3.2, issue #4123). When `Some`, every
    /// render goes through it and `self.template` is only its identity
    /// marker. See [`super::chat_template_type`].
    native_template: Option<super::chat_template_type::NativeChatTemplate>,
    /// The template came from `--chat-template` / `--chat-template-file`
    /// rather than from the checkpoint. A native renderer that stands in for a
    /// checkpoint's template (DeepSeek-V4) is not attached over an operator's
    /// explicit choice.
    template_is_override: bool,
    /// Keep typed media parts in the raw message content instead of flattening
    /// a request with audio into `<|mlxcel_ordered_audio_N|>` sentinels.
    ///
    /// The sentinel form exists for the families whose post-render step
    /// materializes those ordinals (Inkling, Gemma3n, Phi-4MM). A template that
    /// renders `type == "audio"` itself, such as LFM3-Omni's, instead needs the
    /// typed part to reach it, or the placeholder never appears in the prompt
    /// and the per-family expansion has nothing to expand (#3216).
    keeps_typed_media_content: bool,
    /// The checkpoint's `reasoning_effort_steering` block (Raon-1 mini,
    /// #3435): the effort levels the model steers by, read from
    /// `config.json` next to the template. `Some` means a request's
    /// reasoning effort also reaches the model, not only the template; see
    /// [`crate::server::reasoning_steering`].
    reasoning_effort_steering:
        Option<Arc<crate::models::reasoning_effort_steering::ReasoningEffortSteering>>,
    #[cfg(test)]
    template_compile_count: Arc<std::sync::atomic::AtomicUsize>,
}

/// A `(opener, suffix)` completion rule for a generation render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationPromptSuffix {
    /// The bare opener the template's generation render ends with.
    pub opener: &'static str,
    /// The text the checkpoint's own processor appends after it.
    pub suffix: &'static str,
}

impl GenerationPromptSuffix {
    /// Append `suffix` when `rendered` ends exactly at `opener`.
    fn apply(&self, rendered: String) -> String {
        if rendered.ends_with(self.opener) {
            let mut completed = rendered;
            completed.push_str(self.suffix);
            completed
        } else {
            rendered
        }
    }
}

/// The completion rule a model family needs, or `None` for the overwhelming
/// majority whose template renders a complete generation prompt on its own.
fn generation_prompt_suffix_for(
    family: crate::models::ModelType,
) -> Option<GenerationPromptSuffix> {
    match family {
        crate::models::ModelType::LlmJpVLM => Some(GenerationPromptSuffix {
            opener: crate::multimodal::llmjp_vl_prompt::LLMJP_ASSISTANT_OPENER,
            suffix: crate::multimodal::llmjp_vl_prompt::LLMJP_GENERATION_PROMPT_SUFFIX,
        }),
        _ => None,
    }
}

/// The image tag a family's runtime turns into an image slot, written by the
/// server into each message for templates that render `content` as a string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberedImageTags {
    /// Phi-3V: `<|image_N|>` followed by a newline, the spelling
    /// `phi3v_prompt::ensure_phi3v_image_tags` inserts.
    Phi3V,
    /// Phi-4MM: `<|image_N|>` with no separator, the spelling
    /// `phi4mm_prompt::prepare_phi4mm_prompt_tokens` normalizes.
    Phi4MM,
}

impl NumberedImageTags {
    /// The tag for the conversation's `ordinal`-th image (1-based).
    pub fn tag(self, ordinal: usize) -> String {
        format!("<|image_{ordinal}|>")
    }

    /// What follows a tag the server inserts.
    pub fn separator(self) -> &'static str {
        match self {
            Self::Phi3V => "\n",
            Self::Phi4MM => "",
        }
    }
}

/// The per-message image tag numbering a model family needs, or `None` for
/// every family whose runtime places image tokens some other way.
fn numbered_image_tags_for(family: crate::models::ModelType) -> Option<NumberedImageTags> {
    match family {
        crate::models::ModelType::Phi3VLM => Some(NumberedImageTags::Phi3V),
        crate::models::ModelType::Phi4MMVLM => Some(NumberedImageTags::Phi4MM),
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct ChatTemplateCompileError {
    kind: ErrorKind,
    detail: String,
    name: Option<String>,
    line: Option<usize>,
}

impl From<minijinja::Error> for ChatTemplateCompileError {
    fn from(err: minijinja::Error) -> Self {
        Self {
            kind: err.kind(),
            detail: err.to_string(),
            name: err.name().map(str::to_string),
            line: err.line(),
        }
    }
}

impl std::fmt::Display for ChatTemplateCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.detail)?;
        write!(f, " ({:?}", self.kind)?;
        if let Some(name) = &self.name {
            write!(f, ", template {name}")?;
        }
        if let Some(line) = self.line {
            write!(f, ", line {line}")?;
        }
        write!(f, ")")
    }
}

impl std::error::Error for ChatTemplateCompileError {}

impl ChatTemplateProcessor {
    /// Create a new processor by loading template from tokenizer_config.json or chat_template.jinja
    pub fn from_model_path(model_path: &Path) -> Result<Option<Self>> {
        let family = crate::models::get_model_type(model_path).ok();
        if family == Some(crate::models::ModelType::DeepSeekVL2) {
            let renderer = super::deepseek_vl2_chat::Renderer::from_dir(model_path)?;
            let mut processor = Self::with_template(renderer.name().to_owned());
            processor.deepseek_vl2 = Some(renderer);
            return Ok(Some(processor));
        }
        // The Qwen4 official layout keeps its conventional tokenizer config
        // and Jinja template in `tokenizer-compat/` (issue #3767). When the
        // tokenizer is loaded from there, the template and the special-token
        // names are read from there too; the root `tokenizer_config.json`
        // describes the remote-code tokenizer and carries no template.
        let compat_dir = crate::tokenizer::tokenizer_compat_dir(model_path);
        let template_dir = compat_dir.as_deref().unwrap_or(model_path);
        let config_path = template_dir.join("tokenizer_config.json");
        let config: Option<serde_json::Value> = if config_path.exists() {
            let content = std::fs::read_to_string(&config_path)
                .with_context(|| format!("Failed to read {:?}", config_path))?;
            Some(
                serde_json::from_str(&content)
                    .with_context(|| "Failed to parse tokenizer_config.json")?,
            )
        } else {
            None
        };

        // Read tokenizer_config.json plus the two standalone template formats.
        // Some models (e.g. Gemma 4 MLX Community quantizations) have an empty
        // string for chat_template in tokenizer_config.json but ship a separate
        // .jinja file. Others (e.g. Idefics2) ship only a chat_template.json
        // (`{"chat_template": "..."}`), the newer transformers convention.
        //
        // LLaVA interleave checkpoints can ship both: a legacy string-only
        // tokenizer template and a processor-aware standalone JSON template.
        // Transformers selects the latter for image messages. Prefer a
        // standalone typed-content template over the legacy config value so
        // CLI/server image requests render the same logical prompt.
        let config_template = config
            .as_ref()
            .and_then(|c| c.get("chat_template"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);
        let jinja_template = std::fs::read_to_string(template_dir.join("chat_template.jinja"))
            .ok()
            .filter(|s| !s.trim().is_empty());
        let json_template = std::fs::read_to_string(template_dir.join("chat_template.json"))
            .ok()
            .and_then(|content| serde_json::from_str::<serde_json::Value>(&content).ok())
            .and_then(|value| value.get("chat_template")?.as_str().map(String::from))
            .filter(|s| !s.is_empty());
        let typed_standalone = jinja_template
            .as_ref()
            .filter(|template| template_renders_typed_image_content(template))
            .or_else(|| {
                json_template
                    .as_ref()
                    .filter(|template| template_renders_typed_image_content(template))
            })
            .cloned();
        let template = typed_standalone
            .or(config_template)
            .or(jinja_template)
            .or(json_template);

        // `chat_template_type` (issue #4123): a code-defined renderer named by
        // the tokenizer config replaces the checkpoint's template, with
        // mlx-lm's precedence. No mlxcel family declares a default type.
        if let Some(native) =
            super::chat_template_type::resolve(config.as_ref(), None, template.is_some())
        {
            let mut processor = Self::with_template(native.template_source().to_string());
            processor.native_template = Some(native);
            processor.bos_token = config
                .as_ref()
                .and_then(|c| extract_token(c, "bos_token"))
                .unwrap_or_default();
            processor.eos_token = config
                .as_ref()
                .and_then(|c| extract_token(c, "eos_token"))
                .unwrap_or_default();
            processor.attach_reasoning_effort_steering_from(model_path);
            return Ok(Some(processor));
        }
        // Nemotron-Parse (issue #1369): the Hub checkpoint ships a
        // `chat_template.jinja` that prints `message['content']` raw. For the
        // image request this family requires, content is a typed list, so the
        // shipped template would render the list itself (base64 page bytes
        // included) as the decoder seed. The built-in template renders the
        // text parts only, which is what the shipped one does for a plain
        // string, so it replaces the checkpoint's for this family.
        // Unlimited-OCR is overridden too: its MLX conversion ships
        // DeepSeek-OCR's template, whose trailing space the reference never
        // renders (see `UNLIMITED_OCR_CHAT_TEMPLATE`).
        let template = if matches!(
            family,
            Some(
                crate::models::ModelType::NemotronParseVLM
                    | crate::models::ModelType::NemotronParseV35VLM
                    | crate::models::ModelType::UnlimitedOcrVLM
            )
        ) {
            None
        } else {
            template
        };

        // GLM-5 Next (issue #2403): the mlx-community conversion ships a
        // text-only template that turns every image or video part into a
        // "you are unable to process this" reminder. The release template
        // renders the `<|begin_of_image|><|image|><|end_of_image|>` and
        // `<|begin_of_video|><|video|><|end_of_video|>` blocks the prompt
        // expansion fills, so it replaces any template without them.
        let template = if family == Some(crate::models::ModelType::Glm5NextVLM)
            && !template
                .as_deref()
                .is_some_and(|t| t.contains(GLM5_NEXT_IMAGE_MARKER))
        {
            Some(GLM5_NEXT_CHAT_TEMPLATE.to_string())
        } else {
            template
        };

        // Converted V4.1 packs without a template use direct chat by default.
        // Explicit thinking requests still select the full upstream reasoning prompt.
        let prefer_direct_answers = family == Some(crate::models::ModelType::MiniCPMOcrVLM)
            || (template.is_none()
                && matches!(
                    family,
                    Some(
                        crate::models::ModelType::DeepSeekV41
                            | crate::models::ModelType::DeepSeekV41VLM
                    )
                ));

        // A conversion can legitimately lose the template. Fall back to a
        // built-in only after every declared source has come up empty, so this
        // can never shadow what a checkpoint actually ships.
        // The bundled Qwen4 template (issue #3770) is keyed on the raw
        // `model_type` and the tiktoken-only layout, not on `family`: the
        // `qwen4_exp` checkpoints share that `ModelType` and render a
        // different template.
        let template = match template {
            Some(template) => template,
            None => match builtin_chat_template(family)
                .or_else(|| super::qwen4_bundled_template::bundled_qwen4_template(model_path))
            {
                Some(builtin) => builtin.to_string(),
                None => return Ok(None),
            },
        };

        // Extract special tokens
        let bos_token = config
            .as_ref()
            .and_then(|c| extract_token(c, "bos_token"))
            .unwrap_or_default();
        let eos_token = config
            .as_ref()
            .and_then(|c| extract_token(c, "eos_token"))
            .unwrap_or_default();

        let template = preprocess_template(template);
        let forced_tool_call_format = detect_forced_tool_call_format(&template);
        let mut processor = Self {
            template,
            compiled_template: Arc::new(OnceLock::new()),
            role_order: Default::default(),
            bos_token,
            eos_token,
            add_generation_prompt: true,
            wrap_string_content: false,
            supports_tools_cached: None,
            forced_tool_call_format,
            default_enable_thinking: false,
            prefer_direct_answers,
            generation_prompt_suffix: family.and_then(generation_prompt_suffix_for),
            numbered_image_tags: None,
            deepseek_vl2: None,
            image_count_validator: family.and_then(image_count_validator_for),
            kimi_k3: None,
            qwen4_segments: None,
            kimi_k3_family_unrenderable: false,
            qwen4_segments_unavailable: false,
            deepseek_v4: None,
            native_template: None,
            template_is_override: false,
            keeps_typed_media_content: family == Some(crate::models::ModelType::Lfm3Omni),
            reasoning_effort_steering: None,
            #[cfg(test)]
            template_compile_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        };
        processor.wrap_string_content = template_requires_typed_text_content(&processor);
        processor.attach_reasoning_effort_steering_from(model_path);
        processor.numbered_image_tags = family
            .and_then(numbered_image_tags_for)
            .filter(|_| !processor.supports_image_content());
        Ok(Some(processor))
    }

    /// Create a processor with a custom template string
    pub fn with_template(template: String) -> Self {
        let template = preprocess_template(template);
        let forced_tool_call_format = detect_forced_tool_call_format(&template);
        Self {
            template,
            compiled_template: Arc::new(OnceLock::new()),
            role_order: Default::default(),
            bos_token: String::new(),
            eos_token: String::new(),
            add_generation_prompt: true,
            wrap_string_content: false,
            supports_tools_cached: None,
            forced_tool_call_format,
            default_enable_thinking: false,
            prefer_direct_answers: false,
            generation_prompt_suffix: None,
            numbered_image_tags: None,
            deepseek_vl2: None,
            image_count_validator: None,
            kimi_k3: None,
            qwen4_segments: None,
            kimi_k3_family_unrenderable: false,
            qwen4_segments_unavailable: false,
            deepseek_v4: None,
            native_template: None,
            template_is_override: false,
            keeps_typed_media_content: false,
            reasoning_effort_steering: None,
            #[cfg(test)]
            template_compile_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }

    /// Use the active checkpoint's marker contract even with a custom template.
    pub(crate) fn attach_image_count_validator(&mut self, model_path: &Path) {
        self.image_count_validator = crate::models::get_model_type(model_path)
            .ok()
            .and_then(image_count_validator_for);
    }

    pub(crate) fn validate_image_placeholders(&self, prompt: &str, count: usize) -> Result<()> {
        if let Some(validate) = self.image_count_validator {
            validate(prompt, count)?;
        }
        Ok(())
    }

    /// [`Self::with_template`] for an operator template override
    /// (`--chat-template` / `--chat-template-file`). Recorded so a native
    /// renderer that replaces a checkpoint's own template (DeepSeek-V4, #3205)
    /// is not attached over the operator's explicit choice.
    pub fn with_override_template(template: String) -> Self {
        let mut processor = Self::with_template(template);
        processor.template_is_override = true;
        processor
    }

    /// Whether the template came from an operator override rather than the
    /// checkpoint. See [`Self::with_override_template`].
    pub fn template_is_override(&self) -> bool {
        self.template_is_override
    }

    /// Whether this processor renders with the generic fallback template
    /// rather than one the checkpoint or an override supplied. That is what
    /// [`Self::default`] and `resolve_chat_template` yield for a checkpoint
    /// that ships no template, so a front end can tell a likely base model
    /// from the already-loaded processor without re-reading the model
    /// directory.
    #[must_use]
    pub fn is_generic_default(&self) -> bool {
        self.template == preprocess_template(default_chat_template().to_string())
    }

    /// Install a generation-prompt completion rule.
    ///
    /// [`Self::from_model_path`] installs the rule its checkpoint needs; this
    /// exists so a caller that built the processor from a template string
    /// (tests, template overrides) can opt into the same completion.
    pub fn with_generation_prompt_suffix(mut self, rule: GenerationPromptSuffix) -> Self {
        self.generation_prompt_suffix = Some(rule);
        self
    }

    /// The generation-prompt completion rule in force, if any.
    pub fn generation_prompt_suffix(&self) -> Option<GenerationPromptSuffix> {
        self.generation_prompt_suffix
    }

    /// The per-message image tag numbering in force, if any.
    pub fn numbered_image_tags(&self) -> Option<NumberedImageTags> {
        self.numbered_image_tags
    }

    /// Complete a render that stopped at a bare role opener.
    ///
    /// A history render (`add_generation_prompt == false`) is never completed:
    /// the prompt cache keys its boundary snapshot on that render and the last
    /// assistant turn there is already terminated.
    fn complete_generation_prompt(&self, rendered: String, add_generation_prompt: bool) -> String {
        match self.generation_prompt_suffix {
            Some(rule) if add_generation_prompt => rule.apply(rendered),
            _ => rendered,
        }
    }

    /// Attach the native Kimi K3 XTML renderer (#1338).
    ///
    /// Called once, at `AppState` construction, when the loaded tokenizer is a
    /// K3 tiktoken vocabulary. From then on this processor reports itself as
    /// tool-capable and thinking-by-default, and the request-preparation path
    /// renders through [`Self::kimi_k3`] rather than through the template.
    pub(crate) fn attach_kimi_k3(&mut self, renderer: Arc<super::kimi_k3_chat::KimiK3Renderer>) {
        self.kimi_k3 = Some(renderer);
    }

    /// Read the checkpoint's `reasoning_effort_steering` block from
    /// `model_dir/config.json` (#3435). A block that does not validate is
    /// left unattached with a warning: the model load refuses it by name.
    pub(crate) fn attach_reasoning_effort_steering_from(&mut self, model_dir: &Path) {
        use crate::models::reasoning_effort_steering::ReasoningEffortSteering;
        match ReasoningEffortSteering::from_model_dir(model_dir) {
            Ok(steering) => self.reasoning_effort_steering = steering.map(Arc::new),
            Err(err) => tracing::warn!("reasoning_effort_steering not attached: {err}"),
        }
    }

    /// Attach a steering block directly (tests).
    #[cfg(test)]
    pub(crate) fn set_reasoning_effort_steering(
        &mut self,
        steering: Option<crate::models::reasoning_effort_steering::ReasoningEffortSteering>,
    ) {
        self.reasoning_effort_steering = steering.map(Arc::new);
    }

    /// The model's reasoning-effort steering block, when it declares one.
    pub(crate) fn reasoning_effort_steering(
        &self,
    ) -> Option<&crate::models::reasoning_effort_steering::ReasoningEffortSteering> {
        self.reasoning_effort_steering.as_deref()
    }

    /// Attach the Qwen4 data-segment encoder (issue #3767).
    pub(crate) fn attach_qwen4_segments(
        &mut self,
        encoder: Arc<super::qwen4_chat_segments::Qwen4SegmentEncoder>,
    ) {
        self.qwen4_segments = Some(encoder);
    }

    /// The Qwen4 data-segment encoder, when the loaded checkpoint is one
    /// whose reference tokenizer encodes message text as data.
    pub(crate) fn qwen4_segments(
        &self,
    ) -> Option<&Arc<super::qwen4_chat_segments::Qwen4SegmentEncoder>> {
        self.qwen4_segments.as_ref()
    }

    /// Record that the model needs the Qwen4 data-segment encoder but none
    /// could be attached (issue #3770).
    pub(crate) fn mark_qwen4_segments_unavailable(&mut self) {
        self.qwen4_segments_unavailable = true;
    }

    /// Whether request preparation must refuse because the Qwen4
    /// data-segment encoder is required but missing.
    pub(crate) fn qwen4_segments_unavailable(&self) -> bool {
        self.qwen4_segments_unavailable
    }

    /// The native Kimi K3 renderer, when one is attached.
    ///
    /// This is the single "is the native XTML path active" predicate for the
    /// server side, mirroring `MlxcelTokenizer::kimi_k3_control_ids` on the
    /// tokenizer side.
    pub(crate) fn kimi_k3(&self) -> Option<&Arc<super::kimi_k3_chat::KimiK3Renderer>> {
        self.kimi_k3.as_ref()
    }

    /// Record that the loaded tokenizer's vocabulary family is Kimi K3 but no
    /// renderer could be attached (#1743 security review). See
    /// [`Self::kimi_k3_family_unrenderable`] on the field for why this must
    /// not be treated the same as an ordinary template checkpoint.
    pub(crate) fn mark_kimi_k3_family_unrenderable(&mut self) {
        self.kimi_k3_family_unrenderable = true;
    }

    /// Whether request preparation must refuse rather than fall back to the
    /// generic template: the family is Kimi K3 (gated the same way the
    /// disaggregated router gates it, on the vocabulary family rather than on
    /// `kimi_k3_control_ids()`) and [`Self::kimi_k3`] is `None`.
    pub(crate) fn kimi_k3_family_unrenderable(&self) -> bool {
        self.kimi_k3_family_unrenderable
    }

    /// Attach the native DeepSeek-V4 prompt encoder (#3205).
    ///
    /// Called once, at `AppState` construction. From then on this processor
    /// reports itself as tool-capable and the request-preparation path
    /// renders through [`Self::deepseek_v4`] rather than through the template.
    pub(crate) fn attach_deepseek_v4(
        &mut self,
        renderer: Arc<super::deepseek_v4_chat::DeepSeekV4Renderer>,
    ) {
        self.deepseek_v4 = Some(renderer);
    }

    /// The native DeepSeek-V4 encoder, when one is attached: the single "is
    /// the native DeepSeek-V4 path active" predicate for the server side.
    pub(crate) fn deepseek_v4(&self) -> Option<&Arc<super::deepseek_v4_chat::DeepSeekV4Renderer>> {
        self.deepseek_v4.as_ref()
    }

    /// The code-defined renderer selected by `chat_template_type`, if any.
    pub fn native_template(&self) -> Option<super::chat_template_type::NativeChatTemplate> {
        self.native_template
    }

    /// Set whether to add a generation prompt at the end
    pub fn set_add_generation_prompt(&mut self, add: bool) {
        self.add_generation_prompt = add;
    }

    /// Whether a generation prompt is appended to a primary render.
    ///
    /// The native renderer path needs the same answer the Jinja path takes
    /// from this field, so it is readable as well as writable.
    pub fn add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    /// Set the default value of the `enable_thinking` Jinja kwarg.
    ///
    /// Mirrors upstream `TokenizerWrapper.apply_chat_template`'s
    /// `enable_thinking=self.has_thinking` defaulting (mlx-lm PR #1114).
    /// Callers should pass `true` when the underlying tokenizer recognizes
    /// any think marker pair (single or multi token) — see
    /// [`crate::tokenizer::ThinkingMarkers::has_thinking`].
    ///
    /// The default is `false` for backward compatibility with earlier
    /// behavior so callers that do not explicitly enable this still see the
    /// historic default; `server::startup` opts into the upstream-aligned
    /// default for thinking models.
    pub fn set_default_enable_thinking(&mut self, value: bool) {
        self.default_enable_thinking = value;
    }

    /// The `enable_thinking` default the template context starts from, or
    /// `None` to leave the key undefined.
    ///
    /// Every template gets the tokenizer-derived default, with one exception
    /// (issue #3767). The Qwen4 template treats `enable_thinking` as
    /// tri-state: it opens with `enable_thinking | default(none)`, and an
    /// unset value defers to `reasoning_effort`, while an explicit `true`
    /// next to `reasoning_effort="off"` is a conflict the template raises on.
    /// Injecting the thinking default `true` there would turn the documented
    /// `reasoning_effort="off"` kwarg into that conflict. For such a template
    /// a `true` default is therefore left undefined, which renders the same
    /// prompt whenever no effort is given (the template's own default is
    /// `high`). A `false` default is the operator's or the tokenizer's "no
    /// thinking" and still reaches the template as `false`. An explicit
    /// kwarg always overrides either.
    fn context_enable_thinking_default(&self) -> Option<bool> {
        let tri_state = self.template.contains("enable_thinking | default(none)")
            || self.template.contains("enable_thinking|default(none)");
        if tri_state && self.default_enable_thinking {
            None
        } else {
            Some(self.default_enable_thinking)
        }
    }

    /// Read the default value of the `enable_thinking` Jinja kwarg.
    ///
    /// Used by:
    /// `server::chat_template::build_template_context` (chat-template
    /// rendering path) and tests that verify the upstream-aligned default.
    pub fn default_enable_thinking(&self) -> bool {
        // Kimi K3's think channel is structural: the reference renderer's
        // `thinking` default is `true` and there is no template to introspect.
        if self.kimi_k3.is_some() {
            return true;
        }
        self.default_enable_thinking
    }

    /// Raw Jinja template source post-preprocessing.
    ///
    /// Used by the prompt-cache key composer to hash
    /// a stable identifier of the rendering pipeline into `template_sig`. The
    /// returned slice is the exact string used as the minijinja template, so
    /// any non-determinism that depends on template text will be captured.
    ///
    /// Used by: server/prompt_cache/key::template_sig
    pub fn template_source(&self) -> &str {
        &self.template
    }

    /// Return how many times this processor has compiled its template.
    ///
    /// Test-only instrumentation for issue #1235. Keeping the counter on the
    /// processor avoids global test-order coupling while proving both render
    /// entry points share the same cached environment.
    #[cfg(test)]
    fn template_compile_count(&self) -> usize {
        self.template_compile_count
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn compiled_environment(&self) -> Result<&Environment<'static>> {
        const CHAT_TEMPLATE_NAME: &str = "chat";

        match self.compiled_template.get_or_init(|| {
            #[cfg(test)]
            self.template_compile_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);

            compile_chat_template_environment(CHAT_TEMPLATE_NAME, &self.template)
                .map_err(ChatTemplateCompileError::from)
        }) {
            Ok(env) => Ok(env),
            Err(err) => {
                Err(anyhow::Error::new(err.clone()).context("Failed to parse chat template"))
            }
        }
    }

    fn render_template(&self, context: minijinja::Value) -> Result<String> {
        let tmpl = self.compiled_environment()?.get_template("chat")?;
        tmpl.render(context)
            .with_context(|| "Failed to render chat template")
    }

    /// Default tool-call output format implied by this template.
    ///
    /// Muse Glimmer's pinned template declares the ATEM grammar directly, so
    /// template identity is enough to select ATEM without relying on route-
    /// local parser ordering. The native DeepSeek-V4 encoder teaches the
    /// model DSML, so an attached encoder selects `deepseek_v4` (#3205), the
    /// analogue of mlx-vlm's processor-declared `tool_parser_type`. The
    /// native `deepseek_v32` template teaches DSML too and selects the same
    /// parser (#4123).
    pub fn default_tool_call_format(&self) -> Option<ToolCallFormat> {
        tool_calls::infer_default_tool_call_format(
            None,
            self.native_dsml_model_type(),
            Some(&self.template),
        )
    }

    /// The model type whose native renderer teaches DSML tool calls, if one
    /// renders this processor's prompts.
    fn native_dsml_model_type(&self) -> Option<&'static str> {
        if self.deepseek_v4.is_some() {
            return Some("deepseek_v4");
        }
        match self.native_template? {
            super::chat_template_type::NativeChatTemplate::DeepSeekV32 => Some("deepseek_v32"),
        }
    }

    /// Resolve a tool-call format while preserving an explicit operator choice.
    pub fn resolve_tool_call_format(
        &self,
        explicit: Option<ToolCallFormat>,
    ) -> Option<ToolCallFormat> {
        tool_calls::resolve_tool_call_format(
            explicit,
            None,
            self.native_dsml_model_type(),
            Some(&self.template),
        )
    }

    /// The tool-call format a forced `tool_choice` (`"required"` or a named
    /// function, #1319) can grammar-constrain on this template.
    ///
    /// Only formats whose emitted call is a JSON object inside a fixed wrapper
    /// qualify, because that wrapper can be spelled as a Lark grammar around
    /// the tool schemas before generation: Hermes (`<tool_call>`), Mistral
    /// Nemo (`[TOOL_CALLS]`) and Llama 3 (`<|python_tag|>` / `"parameters":`).
    /// Every other template, including ATEM ones for which
    /// [`default_tool_call_format`](Self::default_tool_call_format) reports
    /// `Atem`, returns `None` and gets the instruction and tool narrowing only.
    pub fn forced_tool_call_format(&self) -> Option<ToolCallFormat> {
        // DSML has no JSON wire shape to force, and the template the marker
        // scan read is not the one this request renders with (#3205).
        if self.deepseek_v4.is_some() || self.native_dsml_model_type().is_some() {
            return None;
        }
        self.forced_tool_call_format
    }

    /// Name to expose as the active tool-call parser for diagnostics.
    ///
    /// An explicit parser name wins. Otherwise, a family-specific format name
    /// (currently `atem` for Muse Glimmer) is preferred, falling back to the
    /// generic auto-detecting `mlxcel` parser when the template merely supports
    /// tools.
    pub fn tool_call_parser_name(&self, explicit: Option<&str>) -> Option<String> {
        if let Some(name) = explicit.map(str::trim).filter(|name| !name.is_empty()) {
            return Some(name.to_string());
        }
        self.default_tool_call_format()
            .map(|format| format.as_str().to_string())
            .or_else(|| self.supports_tools_hint().then(|| "mlxcel".to_string()))
    }

    /// Detect the Gemma-4 "thinking channel" chat template.
    ///
    /// Its `add_generation_prompt` block emits a CLOSED
    /// `<|channel>thought\n<channel|>` scaffold when
    /// `not enable_thinking | default(false)` and a bare `<|turn>model\n` when
    /// thinking is enabled. `transformers`/jinja2 renders the CLOSED scaffold by
    /// default (no `enable_thinking` kwarg), which primes the model to answer
    /// directly; the bare ending is the reasoning-on prompt where the model
    /// opens its own channel.
    ///
    /// The detection is intentionally conservative: it requires BOTH the
    /// `<|channel>thought` marker AND the `not enable_thinking` guard that
    /// define this branch, so Qwen3's `<think>` path and other non-Gemma
    /// templates never match.
    fn is_gemma4_thinking_channel_template(&self) -> bool {
        self.template.contains("<|channel>thought") && self.template.contains("not enable_thinking")
    }

    /// Whether this template's own thinking-OFF branch is the correct
    /// interactive default, so the tokenizer-derived `has_thinking` heuristic
    /// (which flips `enable_thinking=true` to avoid Qwen3's empty
    /// `<think></think>` block, mlx-lm PR #1114) must NOT apply.
    ///
    /// True for the Gemma-4 thinking-channel template (issue #686): its
    /// thinking-OFF branch renders a well-formed CLOSED priming channel
    /// (`<|turn>model\n<|channel>thought\n<channel|>`) that makes the model
    /// answer directly, exactly matching `transformers`' no-`enable_thinking`
    /// default. Forcing `enable_thinking=true` there instead renders a bare
    /// `<|turn>model\n`, which drives quantized Gemma 4 into an open reasoning
    /// channel that greedy-decodes to `<pad>` spam. The pre-#686 code both
    /// forced that default AND appended an OPEN `<|channel>thought\n` marker,
    /// so the interactive default never reached the closed scaffold.
    ///
    /// Used by: `commands::generate` and `server::startup` before flipping the
    /// `enable_thinking` default for a thinking-marker tokenizer.
    pub fn wants_thinking_default_off(&self) -> bool {
        self.prefer_direct_answers || self.is_gemma4_thinking_channel_template()
    }

    /// Detect a chat template that gates its `<think>` block on a bare
    /// `thinking` boolean instead of the conventional `enable_thinking`
    /// kwarg mlxcel forwards by default.
    ///
    /// Verified against the upstream `deepseek-ai/DeepSeek-V3.2-Exp`
    /// template (`deepseek_v32`; `glm_moe_dsa` derives its config handling
    /// from the same model but ships its own `enable_thinking`-based
    /// template on GLM-5.2 and is unaffected):
    /// <https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/assets/chat_template.jinja>
    ///
    /// ```text
    /// {% if not thinking is defined %}
    ///   {% set thinking = false %}
    /// {% endif %}
    /// ...
    /// {%- if message['prefix'] is defined and message['prefix'] and thinking %}
    /// ```
    ///
    /// mlxcel only ever populates `enable_thinking` in the template context
    /// (see [`build_template_context`]), so on this template family `thinking`
    /// is never defined by the request or the server default and the
    /// `{% if not thinking is defined %}{% set thinking = false %}{% endif %}`
    /// guard silently pins it to `false` regardless of what the caller asked
    /// for. Detecting the `{% if not thinking is defined %}` idiom lets
    /// [`build_template_context`] also surface a `thinking` alias mirroring
    /// the resolved `enable_thinking` value, without hard-coding on the model
    /// architecture name — any future template that adopts the same idiom is
    /// covered automatically.
    ///
    /// The check matches the literal `not thinking is defined` substring, or,
    /// as mlx-lm's `_infer_thinking_kwarg` does since mlx-lm#1974, a
    /// ` thinking is defined` test in a template that never mentions
    /// `enable_thinking` (`{% if thinking is defined and thinking %}`). A
    /// template that reads `enable_thinking` keeps getting that kwarg alone:
    /// GLM-5.2's `glm_moe_dsa` template declares `enable_thinking is not
    /// defined`, and `"is not defined"` is not `"is defined"` preceded by
    /// `not `, so it matches neither form.
    fn wants_bare_thinking_alias(&self) -> bool {
        self.template.contains("not thinking is defined")
            || (self.template.contains(" thinking is defined")
                && !self.template.contains("enable_thinking"))
    }

    /// Detect a chat template that gates reasoning on a `thinking_mode`
    /// string variable rather than the conventional boolean `enable_thinking`
    /// kwarg mlxcel forwards by default (issue #775).
    ///
    /// Some HuggingFace chat templates check `thinking_mode == "enabled"` (or
    /// similar string comparisons) instead of the `enable_thinking` boolean.
    /// mlxcel never populates `thinking_mode`, so such templates silently take
    /// their non-thinking branch regardless of what the caller asked for.
    ///
    /// The check is a conservative substring scan for the literal identifier
    /// `thinking_mode` anywhere in the template source, mirroring the style of
    /// [`wants_bare_thinking_alias`] and the other template-introspection
    /// heuristics in this file. It may false-positive on a template that
    /// merely mentions the string in a comment, but never false-negatives on a
    /// template that reads the variable — and a spurious kwarg is harmless
    /// since Jinja silently ignores unreferenced context entries.
    fn wants_thinking_mode_alias(&self) -> bool {
        self.template.contains("thinking_mode")
    }

    /// The string literal this template gates `thinking_mode` on, or `None`
    /// when the template never mentions the variable.
    ///
    /// #811 hardcoded `"enabled"`, which is one family's convention. The
    /// DeepSeek-V4 family uses another: alias the variable through `default()`
    /// and compare the alias against `'thinking'` (issue #819). Injecting the
    /// wrong sentinel is silent, because a template that does not recognise
    /// the value simply takes its non-thinking branch, so a caller who asked
    /// for reasoning gets a normal completion and no error.
    ///
    /// Falls back to `"enabled"` whenever the template's gate cannot be read
    /// unambiguously, which keeps every template that works today working.
    fn thinking_mode_sentinel(&self) -> Option<String> {
        if !self.wants_thinking_mode_alias() {
            return None;
        }
        Some(
            derive_thinking_mode_sentinel(&self.template)
                .unwrap_or_else(|| DEFAULT_THINKING_MODE_SENTINEL.to_string()),
        )
    }

    /// Return whether the template uses the `tools` variable, without caching.
    ///
    /// Uses a conservative string-based heuristic so it can be called from
    /// contexts where only a shared reference is available (e.g. the `/health`
    /// route handler, which holds `Arc<ChatTemplateProcessor>`).
    ///
    /// Returns `true` when the template source contains well-known tool-related
    /// markers.  May produce both false-negatives and (rarely) false-positives —
    /// e.g., when both `tools` and `function` appear in unrelated parts of the
    /// template such as comments.  Use `supports_tools()` for ground-truth
    /// introspection when `&mut self` is available.
    ///
    /// Used by: routes/health
    pub fn supports_tools_hint(&self) -> bool {
        // The K3 XTML format renders tool declarations, tool calls and tool
        // results natively, so there is no template text to probe. The native
        // DeepSeek-V4 encoder does the same in DSML (#3205); its checkpoint
        // template is the one that never reads `tools`.
        self.kimi_k3.is_some()
            || self.deepseek_v4.is_some()
            || self.native_template.is_some()
            || self.template_mentions_tools()
    }

    /// Conservative string-based heuristic for whether the Jinja template
    /// references the `tools` variable.  Shared between [`supports_tools_hint`]
    /// (cheap, `&self`) and [`compute_supports_tools`] (used as a fallback
    /// when the render-comparison probe errors out).
    fn template_mentions_tools(&self) -> bool {
        self.template.contains("for tool in tools")
            || self.template.contains("tools | tojson")
            || self.template.contains("tools|tojson")
            || (self.template.contains("tools") && self.template.contains("function"))
    }

    /// Check if the template uses the `tools` variable.
    ///
    /// Returns true when the template produces different output when `tools`
    /// is set vs. `None`.  The result is computed once by rendering the
    /// template with a sentinel tool and comparing output, then cached.
    ///
    /// Falls back to the string-heuristic if template rendering fails.
    pub fn supports_tools(&mut self) -> bool {
        if self.kimi_k3.is_some() || self.deepseek_v4.is_some() || self.native_template.is_some() {
            return true;
        }
        if let Some(cached) = self.supports_tools_cached {
            return cached;
        }
        let result = self.compute_supports_tools();
        self.supports_tools_cached = Some(result);
        result
    }

    /// Inner computation for `supports_tools` — tries template rendering
    /// introspection and falls back to string heuristics on failure.
    fn compute_supports_tools(&self) -> bool {
        // Sentinel tool used for the probe render
        let sentinel_tool = Tool {
            tool_type: "function".to_string(),
            function: super::types::request::FunctionDefinition {
                name: "__test__".to_string(),
                description: Some("test".to_string()),
                parameters: None,
            },
        };

        let probe_messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        let with_tools = self.apply(&probe_messages, Some(&[sentinel_tool]));
        let without_tools = self.apply(&probe_messages, None);

        match (with_tools, without_tools) {
            (Ok(with), Ok(without)) => with != without,
            _ => {
                // Rendering failed — fall back to string heuristic
                self.template_mentions_tools()
            }
        }
    }

    /// Check if the template handles multimodal content with image items.
    ///
    /// Returns true when the Jinja2 template iterates over content items and
    /// checks for `type == 'image'`, as Gemma3 VLM templates do.  Templates
    /// without this pattern expect `content` to be a plain string.
    pub fn supports_image_content(&self) -> bool {
        self.deepseek_vl2.is_some()
            || self.template.contains("'image'")
            || self.template.contains("\"image\"")
    }

    /// Check if the template handles multimodal content with video items.
    ///
    /// Returns true when the Jinja2 template iterates over content items and
    /// checks for `type == 'video'`, as the Gemma 4 templates do (they emit a
    /// `<|video|>` marker per video item). Templates without this pattern
    /// expect `content` to be a plain string.
    pub fn supports_video_content(&self) -> bool {
        self.template.contains("'video'") || self.template.contains("\"video\"")
    }

    /// Check if the template handles multimodal content with audio items.
    ///
    /// Returns true when the Jinja2 template iterates over content items and
    /// checks for `type == 'audio'`, as the Gemma 4 audio templates do (they
    /// emit an `<|audio|>` marker per audio item). Templates without this
    /// pattern expect `content` to be a plain string, so the CLI keeps the
    /// audio block out of the rendered prompt and lets the per-family token
    /// expansion place it instead.
    pub fn supports_audio_content(&self) -> bool {
        self.template.contains("'audio'") || self.template.contains("\"audio\"")
    }

    /// Whether raw message content must keep typed media parts for this
    /// processor instead of the ordered-sentinel flattening.
    ///
    /// See [`Self::keeps_typed_media_content`] for why a template that renders
    /// the typed part itself needs this.
    // Used by: chat_request::build_raw_json_messages_with_thinking
    pub fn keeps_typed_media_content(&self) -> bool {
        self.keeps_typed_media_content
    }

    /// Check whether the template source mentions the variable `name`.
    ///
    /// Same shape of heuristic as [`Self::supports_image_content`] above: a raw
    /// substring probe over the template source rather than a parse. It gates
    /// whether an OpenAI-standard request field is forwarded as a template
    /// kwarg at all, so a false positive costs one unused Jinja context entry
    /// and a false negative leaves the pre-existing "field has no effect"
    /// behavior in place. Neither can change a rendered prompt for a template
    /// that does not read the name.
    // Used by: chat_request
    pub fn template_mentions(&self, name: &str) -> bool {
        // The native K3 renderer has no template source to probe. It reads
        // `thinking` / `enable_thinking` and `thinking_effort` /
        // `reasoning_effort` from the merged kwargs, so those four names are
        // the ones it "mentions"; `map_reasoning_control_kwargs` needs
        // `reasoning_effort` to answer true or a request's portable reasoning
        // effort would never reach the renderer. Every other name stays false,
        // which keeps unrelated request fields from being forwarded as kwargs
        // that nothing reads.
        if self.kimi_k3.is_some() {
            return matches!(
                name,
                "thinking" | "enable_thinking" | "thinking_effort" | "reasoning_effort"
            );
        }
        // The native DeepSeek-V4 encoder (#3205) reads the same thinking pair
        // and the portable `reasoning_effort`; its checkpoint template
        // mentions none of them except through the `thinking_mode` sentinel,
        // so answering from the template would drop a request's effort.
        if self.deepseek_v4.is_some() {
            return matches!(name, "thinking" | "enable_thinking" | "reasoning_effort");
        }
        if let Some(native) = self.native_template {
            return native.reads_kwarg(name);
        }
        self.template.contains(name)
    }

    /// Apply the chat template with raw JSON messages (for multimodal content).
    ///
    /// This allows passing messages with list-type content entries (e.g.,
    /// `[{"type": "image"}, {"type": "text", "text": "..."}]`) that Jinja2
    /// templates like Gemma3 VLM can iterate over.
    ///
    /// When `tools` is `Some`, the tool definitions are passed to the Jinja2
    /// template context, enabling tool-calling prompt formatting.
    ///
    /// Thin wrapper that delegates to [`Self::apply_raw_with_kwargs`] with
    /// empty kwargs. Preserved for legacy callers and tests.
    // Used by: chat_request, routes/chat
    pub fn apply_raw(
        &self,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
    ) -> Result<String> {
        self.apply_raw_with_kwargs(messages, tools, &ChatTemplateKwargs::new())
    }

    /// Apply the chat template with raw JSON messages and additional Jinja
    /// kwargs.
    ///
    /// Every key in `kwargs` is forwarded to the minijinja template context
    /// under its original name (with a handful of canonical keys such as
    /// `enable_thinking` overriding our default context entries so templates
    /// that rely on those names see the operator-provided value). This is the
    /// plumbing path used's `preserve_thinking` feature and
    /// generalizes to any future kwarg a HuggingFace chat template expects.
    ///
    /// When a kwarg key duplicates an already-provided context entry
    /// (`messages`, `bos_token`, `eos_token`, `add_generation_prompt`,
    /// `tools`), the kwarg value wins — this lets operators override defaults
    /// if a template ships with unusual expectations.
    // Used by: chat_request, routes/chat
    pub fn apply_raw_with_kwargs(
        &self,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
    ) -> Result<String> {
        self.apply_raw_inner(messages, tools, kwargs, self.add_generation_prompt)
    }

    /// Render the raw-JSON message list as pure conversation **history**:
    /// identical to [`Self::apply_raw_with_kwargs`] except that
    /// `add_generation_prompt` is forced to `false`.
    ///
    /// This is the history-boundary render the prompt cache keys its
    /// boundary snapshot on (issue #1143). Its output is prefix-stable across
    /// turns: a template renders each message independently and concatenates,
    /// so turn N's history render is a text prefix of turn N+1's prompt no
    /// matter what generation-prompt scaffold, thinking priming, or
    /// history-side thinking strip the template applies at the tail.
    ///
    /// Used by: chat_request::prepare_chat_request_with_cache
    pub fn apply_raw_history_with_kwargs(
        &self,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
    ) -> Result<String> {
        self.apply_raw_inner(messages, tools, kwargs, false)
    }

    fn apply_raw_inner(
        &self,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        if let Some(renderer) = &self.deepseek_vl2 {
            return Ok(renderer.turns(messages, add_generation_prompt)?.concat());
        }
        if let Some(native) = self.native_template {
            return native.render(
                messages,
                tools,
                kwargs,
                self.default_enable_thinking,
                add_generation_prompt,
            );
        }
        if let Some(messages) = messages.as_array() {
            let folds =
                self.role_order_folds(messages.iter().map(|m| m["role"].as_str().unwrap_or("")));
            if folds.needed() {
                return self.render_raw(
                    &folds.apply(messages.clone()),
                    tools,
                    kwargs,
                    add_generation_prompt,
                );
            }
        }
        self.render_raw(messages, tools, kwargs, add_generation_prompt)
    }

    fn render_raw(
        &self,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        // Convert serde_json::Value to minijinja::Value
        let messages_val = minijinja::Value::from(minijinja::value::Serde(messages));

        // Leave `tools` UNDEFINED when the request carries no tools, and count
        // an explicit empty list as no tools (issue #1597). Three guard shapes
        // ship in the local template corpus and only an absent key satisfies
        // all three:
        //
        //   1. `tools is defined and tools is not none` (DeepSeek V3 style,
        //      Youtu-LLM) and `tools is not none` after a
        //      `{%- if not tools is defined %}{%- set tools = none %}{%- endif %}`
        //      default (Llama 3.1 / 3.2 / 3.3 / 4) are both TRUE for a defined
        //      empty list, so the previous always-an-empty-list context
        //      rendered a tool-calling preamble with an empty function list on
        //      every plain chat request.
        //   2. `tools is iterable and tools | length > 0` after a
        //      `{%- set tools = [] %}` default (Nemotron, MiMo) is why the
        //      value must not be `none` either: minijinja 2.24's `iterable`
        //      test is `Value::try_iter().is_ok()`, which succeeds for `none`,
        //      while `| length` of `none` errors, so the render would abort and
        //      degrade to the simple fallback prompt. That template family
        //      defaults an undefined `tools` to `[]` itself, so undefined is
        //      safe for it.
        //
        // This is also llama-server's rule: it builds a null JSON value for an
        // empty tool array and minja sets the context key only when that value
        // is non-null. transformers passes `tools=None`, which renders
        // identically to undefined for every guard shape above.
        let tools_val = tools
            .filter(|t| !t.is_empty())
            .map(|v| minijinja::Value::from(minijinja::value::Serde(v)));

        let context = build_template_context(
            messages_val,
            &self.bos_token,
            &self.eos_token,
            add_generation_prompt,
            tools_val,
            kwargs,
            self.context_enable_thinking_default(),
            self.wants_bare_thinking_alias(),
            self.thinking_mode_sentinel().as_deref(),
        );

        // Render directly: minijinja reproduces the template's own
        // enable_thinking branches faithfully (issue #686), so no post-render
        // Gemma-4 patching is applied. The `enable_thinking` value reaches the
        // template through `build_template_context` above.
        let rendered = self.render_template(context)?;
        Ok(self.complete_generation_prompt(rendered, add_generation_prompt))
    }

    /// Apply the chat template to messages.
    ///
    /// When `tools` is `Some`, the tool definitions are passed to the Jinja2
    /// template context, enabling tool-calling prompt formatting.
    ///
    /// Thin wrapper that delegates to [`Self::apply_with_kwargs`] with empty
    /// kwargs. Preserved for legacy callers and tests.
    // Used by: chat_request, routes/chat
    pub fn apply(&self, messages: &[ChatMessage], tools: Option<&[Tool]>) -> Result<String> {
        self.apply_with_kwargs(messages, tools, &ChatTemplateKwargs::new())
    }

    /// Apply the chat template with additional Jinja kwargs.
    ///
    /// See [`Self::apply_raw_with_kwargs`] for kwarg semantics. Non-thinking
    /// models silently ignore unknown kwargs (the template simply does not
    /// reference them), so it is safe to pass `preserve_thinking` or similar
    /// keys universally.
    // Used by: chat_request, routes/chat
    pub fn apply_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
    ) -> Result<String> {
        self.apply_inner(messages, tools, kwargs, self.add_generation_prompt)
    }

    /// Typed-message counterpart of [`Self::apply_raw_history_with_kwargs`]:
    /// renders the conversation as history only, with `add_generation_prompt`
    /// forced to `false`.
    ///
    /// Used by: chat_request::prepare_chat_request_with_cache
    pub fn apply_history_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
    ) -> Result<String> {
        self.apply_inner(messages, tools, kwargs, false)
    }

    fn apply_inner(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        if let Some(renderer) = &self.deepseek_vl2 {
            return Ok(renderer
                .turns(&serde_json::to_value(messages)?, add_generation_prompt)?
                .concat());
        }
        if let Some(native) = self.native_template {
            return native.render(
                &serde_json::to_value(messages)?,
                tools,
                kwargs,
                self.default_enable_thinking,
                add_generation_prompt,
            );
        }
        // Same `tools` rule as `apply_raw_inner`: the key is absent when the
        // request carries no tools, and an explicit empty list counts as no
        // tools (issue #1597). See that function for why undefined rather than
        // `none` or an empty list is the value that every shipped guard shape
        // agrees on.
        let tools_val = tools
            .filter(|t| !t.is_empty())
            .map(|v| minijinja::Value::from(minijinja::value::Serde(v)));

        let wrapped_messages = self.wrap_string_content.then(|| {
            messages
                .iter()
                .map(TypedTextChatMessage::from)
                .collect::<Vec<_>>()
        });
        let folds = self.role_order_folds(messages.iter().map(|m| m.role.as_str()));
        if folds.needed() {
            let raw: serde_json::Result<Vec<_>> = match wrapped_messages.as_ref() {
                Some(messages) => messages.iter().map(serde_json::to_value).collect(),
                None => messages.iter().map(serde_json::to_value).collect(),
            };
            return self.render_raw(&folds.apply(raw?), tools, kwargs, add_generation_prompt);
        }
        let messages_val = match wrapped_messages.as_ref() {
            Some(messages) => minijinja::Value::from(minijinja::value::Serde(messages)),
            None => minijinja::Value::from(minijinja::value::Serde(messages)),
        };
        let context = build_template_context(
            messages_val,
            &self.bos_token,
            &self.eos_token,
            add_generation_prompt,
            tools_val,
            kwargs,
            self.context_enable_thinking_default(),
            self.wants_bare_thinking_alias(),
            self.thinking_mode_sentinel().as_deref(),
        );

        // Render directly: minijinja reproduces the template's own
        // enable_thinking branches faithfully (issue #686), so no post-render
        // Gemma-4 patching is applied. The `enable_thinking` value reaches the
        // template through `build_template_context` above.
        let rendered = self.render_template(context)?;
        Ok(self.complete_generation_prompt(rendered, add_generation_prompt))
    }
}

fn compile_chat_template_environment(
    template_name: &'static str,
    template: &str,
) -> std::result::Result<Environment<'static>, minijinja::Error> {
    let mut env = Environment::new();
    configure_environment(&mut env)?;
    env.add_template_owned(template_name.to_string(), template.to_string())?;
    Ok(env)
}

/// Build the minijinja template context merging the standard chat fields with
/// caller-provided kwargs.
///
/// Standard fields (`messages`, `bos_token`, `eos_token`,
/// `add_generation_prompt`, `tools`) are **reserved** from kwargs overlay: a
/// request cannot overwrite the canonical conversation or tool list by
/// smuggling those keys through `chat_template_kwargs`. Four of the five are
/// also always present; `tools` is passed as `None` and left out of the context
/// entirely when the request carries no tools, because shipped templates branch
/// on whether the key is defined at all (issue #1597). It stays reserved in
/// that case, so a kwargs `tools` entry cannot fill the slot the request left
/// empty.
///
/// `enable_thinking` defaults to `default_enable_thinking` (upstream PR #1114) — `true` when the underlying tokenizer recognizes a
/// think marker pair, `false` otherwise.  The default is overridable through
/// `kwargs` (the same mechanism that lets's `preserve_thinking` reach the template).  Any other kwarg key — including future
/// template-specific hints — is passed through unchanged.
///
/// When `bare_thinking_alias` is `true` (see
/// [`ChatTemplateProcessor::wants_bare_thinking_alias`]), the same resolved
/// `enable_thinking` value is also mirrored into a bare `thinking` key, unless
/// the caller already supplied an explicit `thinking` kwarg — that override
/// always wins.
///
/// When `thinking_mode_sentinel` is `Some` (see
/// [`ChatTemplateProcessor::thinking_mode_sentinel`]) and the resolved
/// `enable_thinking` value is `true`, that literal is injected as
/// `thinking_mode`
/// into the context, unless the caller already supplied an explicit
/// `thinking_mode` kwarg (that override always wins). Nothing is injected
/// when thinking is disabled — templates default the variable themselves in
/// that case (issue #775).
/// The sentinel #811 established, and the fallback when a template's gate
/// cannot be read unambiguously (issue #819).
const DEFAULT_THINKING_MODE_SENTINEL: &str = "enabled";

/// Read a leading single- or double-quoted string literal.
fn leading_string_literal(s: &str) -> Option<String> {
    let mut chars = s.chars();
    let quote = chars.next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &s[quote.len_utf8()..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

/// Whether `haystack` ends with `ident` as a whole word rather than as the
/// tail of a longer identifier, so `enable_thinking_mode` does not match
/// `thinking_mode`.
fn ends_with_ident(haystack: &str, ident: &str) -> bool {
    let Some(head) = haystack.strip_suffix(ident) else {
        return false;
    };
    !head
        .chars()
        .next_back()
        .is_some_and(|c| c.is_alphanumeric() || c == '_')
}

/// Derive the literal a template compares `thinking_mode` against.
///
/// Handles both known conventions: a direct `thinking_mode == "enabled"`, and
/// the aliased `{% set mode = thinking_mode|default('chat') %}` followed by
/// `mode == 'thinking'`. Returns `None` when the gate is absent or ambiguous,
/// leaving the caller to fall back.
///
/// The `default(...)` argument is deliberately not a candidate. It is the
/// template's OFF value (`'chat'` for DeepSeek-V4), so injecting it would be
/// worse than injecting nothing.
fn derive_thinking_mode_sentinel(template: &str) -> Option<String> {
    // Identifiers carrying the value: the variable, plus any `set` alias of it.
    let mut idents = vec!["thinking_mode".to_string()];
    for seg in template.split("set ").skip(1) {
        let Some((lhs, rhs)) = seg.split_once('=') else {
            continue;
        };
        let name = lhs.trim();
        if !name.is_empty()
            && name.chars().all(|c| c.is_alphanumeric() || c == '_')
            && rhs.trim_start().starts_with("thinking_mode")
        {
            idents.push(name.to_string());
        }
    }

    // Literals those identifiers are compared against, on either side of `==`.
    let mut lits: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut idx = 0usize;
    while let Some(off) = template[idx..].find("==") {
        let at = idx + off;
        let left = template[..at].trim_end();
        let right = template[at + 2..].trim_start();
        if idents.iter().any(|i| ends_with_ident(left, i))
            && let Some(lit) = leading_string_literal(right)
        {
            lits.insert(lit);
        }
        if let Some(lit) = trailing_string_literal(left)
            && idents.iter().any(|i| starts_with_ident(right, i))
        {
            lits.insert(lit);
        }
        idx = at + 2;
    }

    match lits.len() {
        1 => lits.into_iter().next(),
        _ => None,
    }
}

/// Read a trailing single- or double-quoted string literal.
fn trailing_string_literal(s: &str) -> Option<String> {
    let quote = s.chars().next_back()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let head = &s[..s.len() - quote.len_utf8()];
    let start = head.rfind(quote)?;
    Some(head[start + quote.len_utf8()..].to_string())
}

/// Whether `haystack` starts with `ident` as a whole word.
fn starts_with_ident(haystack: &str, ident: &str) -> bool {
    let Some(tail) = haystack.strip_prefix(ident) else {
        return false;
    };
    !tail
        .chars()
        .next()
        .is_some_and(|c| c.is_alphanumeric() || c == '_')
}

fn build_template_context(
    messages: minijinja::Value,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
    tools: Option<minijinja::Value>,
    kwargs: &ChatTemplateKwargs,
    default_enable_thinking: Option<bool>,
    bare_thinking_alias: bool,
    thinking_mode_sentinel: Option<&str>,
) -> minijinja::Value {
    // Start with the default context fields.
    //
    // Invariant for this block (issue #1597): insert a key unconditionally only
    // when no shipped template can branch on its mere definedness. `messages`,
    // `bos_token`, `eos_token` and `add_generation_prompt` qualify because
    // templates read them for their value, never through `is defined`, and a
    // missing one would change the rendered conversation rather than select a
    // branch. `enable_thinking` is unconditional by contract (issues #686 and
    // #1114): it is the tested per-request override point, and the templates
    // that read it read its boolean value. `tools` is the exception this
    // invariant was written for: three guard families in the local corpus
    // select their tool-calling preamble on `tools is defined` or
    // `tools is not none`, so a defined empty list rendered that preamble on
    // every plain chat request. A future key that any template tests with
    // `is defined` belongs on the conditional side as well. Below this block,
    // `thinking` (issue #512) and `thinking_mode` (issues #775 and #819) are
    // already conditional, and `tool_choice` and `documents` are never inserted
    // at all.
    let mut ctx: std::collections::BTreeMap<&str, minijinja::Value> =
        std::collections::BTreeMap::new();
    ctx.insert("messages", messages);
    ctx.insert("bos_token", minijinja::Value::from(bos_token));
    ctx.insert("eos_token", minijinja::Value::from(eos_token));
    ctx.insert(
        "add_generation_prompt",
        minijinja::Value::from(add_generation_prompt),
    );
    if let Some(tools) = tools {
        ctx.insert("tools", tools);
    }
    // Tokenizer-derived default: `has_thinking` for thinking models, `false`
    // otherwise (upstream PR #1114). Overridden below by any
    // matching kwarg from the request / server-default merge.
    //
    // `None` leaves the key undefined: a template that reads an unset
    // `enable_thinking` as a third state (Qwen4, issue #3767) must not be
    // handed the thinking default as if the caller had asked for it. See
    // `ChatTemplateProcessor::context_enable_thinking_default`.
    if let Some(default_enable_thinking) = default_enable_thinking {
        ctx.insert(
            "enable_thinking",
            minijinja::Value::from(default_enable_thinking),
        );
    }

    // Overlay kwargs. Canonical prompt-construction keys are reserved so a
    // client cannot smuggle a replacement `messages` array, swap `tools`, or
    // flip `add_generation_prompt` through the request-side kwargs pass-through.
    // Only `enable_thinking` (an intentional, tested override point) and any
    // non-reserved key (e.g. `preserve_thinking`, future template hints)
    // actually reach the Jinja context.
    //
    // `tools` stays reserved even when the request carried none and the key was
    // therefore left out above (issue #1597): the empty tool set is the
    // server-managed answer, so a kwargs entry must not be able to define the
    // key the request deliberately left undefined.
    //
    // We rebuild the map with owned String keys after merging so the final
    // minijinja::Value owns all its entries.
    const RESERVED_KEYS: &[&str] = &[
        "messages",
        "bos_token",
        "eos_token",
        "add_generation_prompt",
        "tools",
    ];
    let mut owned: std::collections::BTreeMap<String, minijinja::Value> =
        ctx.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    // Security (M-1): collect all reserved-key override attempts into a
    // single bounded log line to prevent log-amplification DoS via
    // attacker-controlled very-long kwargs keys. Keys are truncated to
    // 64 chars before logging.
    let mut dropped_keys: Vec<String> = Vec::new();
    for (k, v) in kwargs.as_map() {
        if RESERVED_KEYS.contains(&k.as_str()) {
            dropped_keys.push(truncate_key_for_log(k));
            continue;
        }
        owned.insert(
            k.clone(),
            minijinja::Value::from(minijinja::value::Serde(v)),
        );
    }
    if !dropped_keys.is_empty() {
        tracing::warn!(
            "chat_template_kwargs keys [{}] are reserved for the server-managed \
             template context and will be ignored; remove them from the request \
             body or server default",
            dropped_keys.join(", ")
        );
    }

    // Fully-resolved `enable_thinking` value: the request/server-default
    // kwarg if present, otherwise the tokenizer-derived server default.
    // Shared by both alias mechanisms below.
    let effective_enable_thinking = kwargs
        .get("enable_thinking")
        .and_then(serde_json::Value::as_bool)
        // An undefined default is only ever chosen for a `true` one.
        .unwrap_or(default_enable_thinking.unwrap_or(true));

    // Model-aware `thinking` alias (issue #512): templates detected by
    // `wants_bare_thinking_alias` (e.g. the upstream deepseek_v32 template)
    // gate their `<think>` block on a bare `thinking` boolean rather than the
    // conventional `enable_thinking` kwarg mlxcel forwards above. Mirror the
    // fully-resolved `enable_thinking` value into `thinking` so toggling
    // reasoning actually has an effect on that template family. An explicit
    // `thinking` kwarg from the request/server default is a non-reserved key
    // already merged into `owned` by the loop above, so it always wins over
    // this derived alias.
    if bare_thinking_alias && !owned.contains_key("thinking") {
        owned.insert(
            "thinking".to_string(),
            minijinja::Value::from(effective_enable_thinking),
        );
    }

    // Model-aware `thinking_mode` alias (issue #775): templates detected by
    // `wants_thinking_mode_alias` gate reasoning on a `thinking_mode` string
    // variable rather than the boolean `enable_thinking`. When thinking is
    // enabled, inject the literal the template actually gates on (#819) so
    // those templates actually
    // take their thinking branch, unless the caller already supplied an
    // explicit `thinking_mode` kwarg (that override always wins). Inject
    // nothing when thinking is disabled — templates default the variable
    // themselves in that case, and there is no well-known "disabled" spelling
    // to standardize on across template families.
    if let Some(sentinel) = thinking_mode_sentinel
        && effective_enable_thinking
        && !owned.contains_key("thinking_mode")
    {
        owned.insert(
            "thinking_mode".to_string(),
            minijinja::Value::from(sentinel),
        );
    }

    minijinja::Value::from(minijinja::value::Serde(&owned))
}

/// Security (M-1): truncate an attacker-controlled kwargs key to at most 64
/// Unicode scalar values before including it in a log message.
///
/// An adversary can supply kwargs keys that are hundreds of kilobytes long.
/// Logging them verbatim (e.g. via `{:?}`) multiplies that size by the number
/// of reserved keys checked per request.  Bounding the logged representation
/// keeps each log record small regardless of input.
fn truncate_key_for_log(key: &str) -> String {
    const MAX_CHARS: usize = 64;
    truncate_chars(key, MAX_CHARS)
}

/// Bound a partly caller-controlled string to `max_chars` Unicode scalar
/// values, appending an ellipsis when anything was dropped, and replace every
/// control character (`\n`, `\r`, `\t`, the ANSI `ESC` that opens a terminal
/// escape sequence, ...) with a plain space.
///
/// Shared by [`truncate_key_for_log`] and [`TemplateRejection::new`]: both take
/// text an HTTP client can grow without limit and put it somewhere with a cost
/// per byte (a log record, an error body), and both land in a single-line
/// plaintext `tracing_subscriber::fmt` record or an HTTP error body. Without
/// the filter, a caller value carrying a newline can forge a fake log line and
/// one carrying an ANSI escape can rewrite terminal/log-viewer state in
/// `--log-file` output; filtering both call sites here closes that sink in one
/// place instead of at each of the two. Compare
/// `src/server/florence2_worker.rs`'s `validate_task_input`, which rejects a
/// control character outright: that call sits at a request boundary that can
/// afford to refuse the request, while this one bounds text already accepted
/// and headed for a log/error sink, so it filters instead.
fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars().map(|c| if c.is_control() { ' ' } else { c });
    let truncated: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{truncated}\u{2026}")
    } else {
        truncated
    }
}

/// Strip HuggingFace `transformers` Jinja2 extensions that minijinja does not
/// implement.
///
/// `{% generation %}...{% endgeneration %}` is a transformers extension used
/// to mark assistant-generation regions for token-level masking. It has no
/// effect on the rendered prompt, so we simply drop both delimiters so the
/// template parses cleanly under minijinja. Affected models: SmolLM3, and
/// any other HF template that adopts this marker.
fn template_renders_typed_image_content(template: &str) -> bool {
    let processor = ChatTemplateProcessor::with_template(template.to_string());
    if !processor.supports_image_content() {
        return false;
    }
    let with_image = serde_json::json!([{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": "__mlxcel_text_probe__"},
        ],
    }]);
    let text_only = serde_json::json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": "__mlxcel_text_probe__"},
        ],
    }]);
    match (
        processor.apply_raw(&with_image, None),
        processor.apply_raw(&text_only, None),
    ) {
        (Ok(with_image), Ok(text_only)) => {
            with_image.contains("__mlxcel_text_probe__")
                && text_only.contains("__mlxcel_text_probe__")
                && with_image != text_only
        }
        _ => false,
    }
}

const TEXT_CONTENT_PROBE_MARKER: &str = "__mlxcel_text_probe__";

/// Detect a checkpoint template that accepts typed text parts but drops strings.
///
/// Both probes go through the raw renderer so this decision cannot observe or
/// recursively trigger the typed-message adaptation it controls.  Any render
/// error is treated conservatively as no adaptation.
fn template_requires_typed_text_content(processor: &ChatTemplateProcessor) -> bool {
    let string_content = serde_json::json!([{
        "role": "user",
        "content": TEXT_CONTENT_PROBE_MARKER,
    }]);
    let typed_content = serde_json::json!([{
        "role": "user",
        "content": [{"type": "text", "text": TEXT_CONTENT_PROBE_MARKER}],
    }]);
    match (
        processor.apply_raw(&string_content, None),
        processor.apply_raw(&typed_content, None),
    ) {
        (Ok(string_render), Ok(typed_render)) => {
            !string_render.contains(TEXT_CONTENT_PROBE_MARKER)
                && typed_render.contains(TEXT_CONTENT_PROBE_MARKER)
        }
        _ => false,
    }
}

fn preprocess_template(template: String) -> String {
    // Handle all whitespace-control variants of the two delimiters. Using
    // explicit replaces keeps this allocation-light and regex-free.
    let variants: &[&str] = &[
        "{% generation %}",
        "{%- generation %}",
        "{% generation -%}",
        "{%- generation -%}",
        "{% endgeneration %}",
        "{%- endgeneration %}",
        "{% endgeneration -%}",
        "{%- endgeneration -%}",
    ];
    let mut out = template;
    for v in variants {
        if out.contains(v) {
            out = out.replace(v, "");
        }
    }
    // Some chat templates (e.g. Granite 4 Vision) write the image marker as a
    // multi-line string literal — `"<image>\n"` split across two source lines —
    // which minijinja renders as empty/whitespace instead of the marker, so the
    // per-model image-token expansion never finds a placeholder and mis-places
    // the image. Normalize such literals to an escaped single-line form.
    for marker in ["<image>", "<video>", "<audio>"] {
        let multiline = format!("\"{marker}\n\"");
        let escaped = format!("\"{marker}\\n\"");
        if out.contains(&multiline) {
            out = out.replace(&multiline, &escaped);
        }
    }
    out = preprocess_python_conditional_expressions(out);
    out
}

/// Rewrite Python/Jinja2 expression forms used by some HF templates into the
/// block syntax MiniJinja accepts today.
///
/// Muse Glimmer's checkpoint template is a single-line HF Jinja template that
/// uses Python's `a if cond else b` expression form in `{% set %}` and `{{ }}`
/// sites. MiniJinja rejects that syntax at parse time, while the equivalent
/// whitespace-trimmed block form renders identically.
fn preprocess_python_conditional_expressions(mut out: String) -> String {
    let replacements: &[(&str, &str)] = &[
        (
            "{%- set fn = tool.function if tool.function is defined else tool -%}",
            "{%- if tool.function is defined -%}{%- set fn = tool.function -%}{%- else -%}{%- set fn = tool -%}{%- endif -%}",
        ),
        (
            "{%- set nd = tool_namespace_descriptions if tool_namespace_descriptions is defined else {} -%}",
            "{%- if tool_namespace_descriptions is defined -%}{%- set nd = tool_namespace_descriptions -%}{%- else -%}{%- set nd = {} -%}{%- endif -%}",
        ),
        (
            "{%- set rs = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' -%}",
            "{%- if reasoning_strength is defined and reasoning_strength -%}{%- set rs = reasoning_strength -%}{%- else -%}{%- set rs = 'high' -%}{%- endif -%}",
        ),
        (
            "{%- set kc = knowledge_cutoff if knowledge_cutoff is defined and knowledge_cutoff else '2026-01-04' -%}",
            "{%- if knowledge_cutoff is defined and knowledge_cutoff -%}{%- set kc = knowledge_cutoff -%}{%- else -%}{%- set kc = '2026-01-04' -%}{%- endif -%}",
        ),
        (
            "{%- set end_token = '<|eom|>' if (not loop.last and messages[loop.index0 + 1]['role'] == role) else '<|eot|>' -%}",
            "{%- if not loop.last and messages[loop.index0 + 1]['role'] == role -%}{%- set end_token = '<|eom|>' -%}{%- else -%}{%- set end_token = '<|eot|>' -%}{%- endif -%}",
        ),
        (
            "{%- set rns = namespace(name=tcid if tcid else '') -%}",
            "{%- if tcid -%}{%- set rns = namespace(name=tcid) -%}{%- else -%}{%- set rns = namespace(name='') -%}{%- endif -%}",
        ),
        (
            "{{- ('<|eot|>' if end_turn else '<|eom|>') -}}",
            "{%- if end_turn -%}<|eot|>{%- else -%}<|eom|>{%- endif -%}",
        ),
        ("args is not mapping", "not (args is mapping)"),
        ("v is not string", "not (v is string)"),
    ];
    for (from, to) in replacements {
        if out.contains(from) {
            out = out.replace(from, to);
        }
    }
    out
}

/// Configure a minijinja environment with common settings and Python-compat methods.
fn configure_environment(env: &mut Environment<'_>) -> std::result::Result<(), minijinja::Error> {
    // Whitespace settings live in the syntax config since minijinja 3; the
    // delimiters stay at their defaults.
    let syntax = env
        .syntax()
        .to_builder()
        .keep_trailing_newline(true)
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()?;
    env.set_syntax(syntax);

    // Bound rendering cost as defense-in-depth against denial-of-service from a
    // pathological chat template (e.g. deeply nested or effectively unbounded
    // `{% for %}` loops). `set_fuel` caps the number of VM instructions a single
    // render may execute; once the budget is exhausted minijinja returns an
    // `ErrorKind::OutOfFuel` error rather than spinning on CPU/memory. Both
    // render call sites propagate that error via `Result` (`apply*`), and the
    // load-time `supports_tools` probe already degrades to a string heuristic on
    // render failure, so exhaustion never panics on any path.
    //
    // Template source is operator-controlled today (the model the operator loads
    // at startup, or the `--chat-template` flag), so this is a low-severity
    // preventive control; it becomes materially important in a multi-tenant
    // deployment where untrusted parties could cause arbitrary models — and thus
    // arbitrary templates — to be loaded.
    //
    // The budget is deliberately generous. Real templates — including tool-rich
    // Qwen/Nemotron-style templates rendered over long multi-turn histories —
    // execute well under ~1M instructions (verified against every locally
    // available model template via `test_all_local_model_templates_render`),
    // while an unbounded loop blows past 50M almost immediately, bounding a
    // malicious render to a fraction of a second of CPU instead of forever. Note
    // that fuel bounds instruction *count*, not output size, so it does not by
    // itself cap memory from a single very large emit; that is out of scope.
    env.set_fuel(Some(50_000_000));

    // A template calls `raise_exception` to refuse a caller-supplied value, not
    // because mlxcel failed to render it. Attach a `TemplateRejection` sentinel
    // as the error's source so `template_rejection_message` can recognise that
    // intent at the type level; without it the only signals are
    // `ErrorKind::InvalidOperation` (which minijinja also raises for genuine
    // engine problems) and the message text (which the template author writes).
    // The `minijinja::Error` keeps the full untruncated message for the log.
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<Value, minijinja::Error> {
            let rejection = TemplateRejection::new(&msg);
            Err(
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, msg)
                    .with_source(rejection),
            )
        },
    );

    env.add_function("strftime_now", |format: String| -> String {
        crate::server::clock::strftime_now(&format)
    });

    // Shadow minijinja's builtin `tojson` with a CPython `json.dumps` compatible
    // one. Published chat templates are written against `transformers`, where
    // `tojson` IS `json.dumps`, so they call it with `json.dumps` keyword
    // arguments (`ensure_ascii`, `sort_keys`, `separators`) that the builtin
    // rejects outright, and they expect `json.dumps` spacing (`{"a": 1}`) where
    // the builtin emits serde_json's compact form (`{"a":1}`). The first failure
    // mode aborts the render and degrades the request to the generic
    // `User:/Assistant:` prompt; the second is silent and only shows up as
    // different token ids than the provider's own tokenization. See
    // [`super::chat_template_json`] for the exact semantics implemented.
    env.add_filter("tojson", super::chat_template_json::python_tojson);

    // Handle Python methods not natively supported by minijinja.
    //
    // Many HuggingFace chat templates use Python-style string and dict
    // methods (`.split()`, `.strip()`, `.startswith()`, `.get()`, `.items()`
    // …) that are standard in Python/Jinja2 but not built into minijinja's
    // value types. Without these shims, rendering silently falls back to
    // the `to_prompt()` "User: ... Assistant:" format, and the model echoes
    // those labels instead of producing a real response.
    //
    // Scope: cover every method encountered in the chat templates we ship
    // against (Gemma 4, Qwen 3, GLM 4/5, Jamba, Exaone 4, olmo 3, …).
    env.set_unknown_method_callback(|_state, value, method, args| {
        use minijinja::value::ValueKind;

        // --- String methods ---------------------------------------------
        if value.kind() == ValueKind::String {
            let s = value.as_str().unwrap_or_default();
            let arg_str = || args.first().and_then(|a| a.as_str()).unwrap_or_default();

            // `chars` argument for strip/lstrip/rstrip. `None` → whitespace.
            let strip_chars = args.first().and_then(|a| a.as_str());
            let strip_matches = |s: &str| -> String {
                match strip_chars {
                    None => s.trim().to_string(),
                    Some(chars) => s.trim_matches(|c: char| chars.contains(c)).to_string(),
                }
            };
            let lstrip_matches = |s: &str| -> String {
                match strip_chars {
                    None => s.trim_start().to_string(),
                    Some(chars) => s
                        .trim_start_matches(|c: char| chars.contains(c))
                        .to_string(),
                }
            };
            let rstrip_matches = |s: &str| -> String {
                match strip_chars {
                    None => s.trim_end().to_string(),
                    Some(chars) => s.trim_end_matches(|c: char| chars.contains(c)).to_string(),
                }
            };

            match method {
                "split" => {
                    let sep = arg_str();
                    // Python `s.split()` with no arg splits on any whitespace
                    // and drops empty strings; `s.split(sep)` splits on sep.
                    let parts: Vec<Value> = if sep.is_empty() {
                        s.split_whitespace()
                            .map(|p| Value::from(p.to_string()))
                            .collect()
                    } else {
                        s.split(sep).map(|p| Value::from(p.to_string())).collect()
                    };
                    return Ok(Value::from(parts));
                }
                "rsplit" => {
                    let sep = arg_str();
                    let parts: Vec<Value> = if sep.is_empty() {
                        s.split_whitespace()
                            .map(|p| Value::from(p.to_string()))
                            .collect()
                    } else {
                        s.rsplit(sep).map(|p| Value::from(p.to_string())).collect()
                    };
                    return Ok(Value::from(parts));
                }
                "strip" => return Ok(Value::from(strip_matches(s))),
                "lstrip" => return Ok(Value::from(lstrip_matches(s))),
                "rstrip" => return Ok(Value::from(rstrip_matches(s))),
                "startswith" => {
                    let prefix = arg_str();
                    return Ok(Value::from(s.starts_with(prefix)));
                }
                "endswith" => {
                    let suffix = arg_str();
                    return Ok(Value::from(s.ends_with(suffix)));
                }
                "index" | "find" => {
                    // Python `str.index(sub)` / `str.find(sub)`: return the
                    // character index of the first occurrence. `index` raises on
                    // absence; `find` returns -1. Used by the Granite 4 Vision
                    // template's image-position dispatcher.
                    let sub = arg_str();
                    match s.find(sub) {
                        Some(byte_idx) => {
                            let char_idx = s[..byte_idx].chars().count() as i64;
                            return Ok(Value::from(char_idx));
                        }
                        None if method == "find" => return Ok(Value::from(-1i64)),
                        None => {
                            return Err(minijinja::Error::new(
                                ErrorKind::InvalidOperation,
                                "substring not found",
                            ));
                        }
                    }
                }
                "replace" => {
                    let old = args.first().and_then(|a| a.as_str()).unwrap_or_default();
                    let new = args.get(1).and_then(|a| a.as_str()).unwrap_or_default();
                    return Ok(Value::from(s.replace(old, new)));
                }
                "upper" => return Ok(Value::from(s.to_uppercase())),
                "lower" => return Ok(Value::from(s.to_lowercase())),
                "title" => {
                    // Simple title-case: uppercase first letter of each word.
                    let mut result = String::with_capacity(s.len());
                    let mut prev_alphabetic = false;
                    for ch in s.chars() {
                        if ch.is_alphabetic() {
                            if prev_alphabetic {
                                result.extend(ch.to_lowercase());
                            } else {
                                result.extend(ch.to_uppercase());
                            }
                            prev_alphabetic = true;
                        } else {
                            result.push(ch);
                            prev_alphabetic = false;
                        }
                    }
                    return Ok(Value::from(result));
                }
                "capitalize" => {
                    // Python `s.capitalize()` — uppercase first char, lowercase the rest.
                    let mut chars = s.chars();
                    let result = match chars.next() {
                        Some(first) => {
                            let mut out = String::with_capacity(s.len());
                            out.extend(first.to_uppercase());
                            out.extend(chars.flat_map(|c| c.to_lowercase()));
                            out
                        }
                        None => String::new(),
                    };
                    return Ok(Value::from(result));
                }
                "casefold" => {
                    // Python `s.casefold()` — approximation via lowercase.
                    return Ok(Value::from(s.to_lowercase()));
                }
                "swapcase" => {
                    let result: String = s
                        .chars()
                        .flat_map(|c| {
                            if c.is_uppercase() {
                                c.to_lowercase().collect::<Vec<_>>()
                            } else if c.is_lowercase() {
                                c.to_uppercase().collect::<Vec<_>>()
                            } else {
                                vec![c]
                            }
                        })
                        .collect();
                    return Ok(Value::from(result));
                }
                "join" => {
                    // Python `sep.join(iterable)` — called as method on the
                    // separator string, with the iterable as the argument.
                    let Some(iter_arg) = args.first() else {
                        return Err(minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "str.join() requires an iterable argument",
                        ));
                    };
                    let iter = iter_arg.try_iter().map_err(|_| {
                        minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "str.join() argument is not iterable",
                        )
                    })?;
                    let parts: Vec<String> = iter
                        .map(|v| {
                            v.as_str()
                                .map(String::from)
                                .unwrap_or_else(|| v.to_string())
                        })
                        .collect();
                    return Ok(Value::from(parts.join(s)));
                }
                "isdigit" => {
                    return Ok(Value::from(
                        !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()),
                    ));
                }
                "isalpha" => {
                    return Ok(Value::from(
                        !s.is_empty() && s.chars().all(|c| c.is_alphabetic()),
                    ));
                }
                "isalnum" => {
                    return Ok(Value::from(
                        !s.is_empty() && s.chars().all(|c| c.is_alphanumeric()),
                    ));
                }
                "isspace" => {
                    return Ok(Value::from(
                        !s.is_empty() && s.chars().all(|c| c.is_whitespace()),
                    ));
                }
                "isupper" => {
                    return Ok(Value::from(
                        s.chars().any(|c| c.is_uppercase()) && !s.chars().any(|c| c.is_lowercase()),
                    ));
                }
                "islower" => {
                    return Ok(Value::from(
                        s.chars().any(|c| c.is_lowercase()) && !s.chars().any(|c| c.is_uppercase()),
                    ));
                }
                "count" => {
                    let needle = arg_str();
                    if needle.is_empty() {
                        return Ok(Value::from(0_i64));
                    }
                    return Ok(Value::from(s.matches(needle).count() as i64));
                }
                _ => {}
            }
        }

        // --- Map (dict) methods -----------------------------------------
        if value.kind() == ValueKind::Map {
            match method {
                // Python-style `dict.get(key[, default])`: returns the
                // value at `key` or `default`, or Python `None` when the
                // key is absent and no explicit default was supplied.
                // `None` remains falsy, so `m.get('a') or m.get('b')`
                // chains keep working while `is none` / `is defined`
                // now match CPython Jinja semantics for missing keys.
                "get" => {
                    let Some(key) = args.first() else {
                        return Err(minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            "dict.get() requires at least one argument",
                        ));
                    };
                    let default = args.get(1).cloned().unwrap_or_else(|| Value::from(()));
                    return match value.get_item(key) {
                        Ok(v) if v.is_undefined() => Ok(default),
                        Ok(v) => Ok(v),
                        Err(_) => Ok(default),
                    };
                }
                // Python-style `dict.items()` / `keys()` / `values()` —
                // return flat sequences usable directly in `{% for %}`.
                "items" => {
                    let mut pairs: Vec<Value> = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            let v = value.get_item(&k).unwrap_or(Value::UNDEFINED);
                            pairs.push(Value::from(vec![k, v]));
                        }
                    }
                    return Ok(Value::from(pairs));
                }
                "keys" => {
                    let mut keys: Vec<Value> = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            keys.push(k);
                        }
                    }
                    return Ok(Value::from(keys));
                }
                "values" => {
                    let mut vals: Vec<Value> = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            if let Ok(v) = value.get_item(&k) {
                                vals.push(v);
                            }
                        }
                    }
                    return Ok(Value::from(vals));
                }
                _ => {}
            }
        }

        Err(minijinja::Error::from(ErrorKind::UnknownMethod))
    });
    Ok(())
}

/// Extract a token from config, handling both string and object formats
fn extract_token(config: &serde_json::Value, key: &str) -> Option<String> {
    config.get(key).and_then(|v| {
        if v.is_string() {
            v.as_str().map(String::from)
        } else if v.is_object() {
            // Some configs use {"content": "<token>"}
            v.get("content").and_then(|c| c.as_str()).map(String::from)
        } else {
            None
        }
    })
}

/// Jina VLM's own chat template, transcribed from `jinaai/jina-vlm`'s
/// `chat_template.jinja` for minijinja.
///
/// Every turn renders as `" <Role>: <text> "` and the generation prompt is
/// `"Assistant:"`. The doubled space between turns is upstream's, not a typo:
/// the template emits a trailing space after each turn's text and a leading one
/// before the next turn. The checkpoint sets `always_start_with_space`, so the
/// leading space applies to the first turn too.
///
/// `content` arrives either flattened to a string (the text-only path) or as
/// the list of typed parts the server builds for any request carrying media.
/// The list branch mirrors upstream's `content['type']` loop and emits the
/// literal `<|image|>` (upstream's `image_prompt_token`) per image part, which
/// is the marker the Jina VLM runtime splices the processor-built image blocks
/// at. Concatenating the list with `+` instead would raise a minijinja type
/// error and drop every image request onto the generic fallback prompt.
const JINA_VLM_CHAT_TEMPLATE: &str = concat!(
    "{%- for message in messages %}",
    "{{- ' ' + (message['role'] | capitalize) + ': ' }}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] + ' ' }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'image' %}{{- '<|image|>' }}",
    "{%- elif part['type'] == 'text' %}{{- part['text'] + ' ' }}",
    "{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}{{- 'Assistant:' }}{%- endif %}"
);

/// Florence-2's serving template (issue #1073): the messages' text, verbatim.
///
/// Florence-2 is not a chat model. Its encoder consumes a task prompt such as
/// `<CAPTION>` or `<CAPTION_TO_PHRASE_GROUNDING> a green car`, which the
/// seq2seq worker parses with the same `parse_task_prompt` the CLI `-p` flag
/// uses; the fifteen task markers are expanded to trained English sentences
/// by the task processor, never tokenized as-is. Any role prefix or
/// generation prompt a conventional template adds would break that parse, so
/// this template emits only the text content: strings verbatim, typed
/// content lists as their `text` parts (the `image` parts travel out-of-band
/// as pixels into the encoder; Florence-2 has no image placeholder token).
/// Multi-message requests concatenate, so anything beyond a single user
/// message carrying the task prompt is rejected downstream by the task
/// parser with a message listing the valid markers.
const FLORENCE2_CHAT_TEMPLATE: &str = concat!(
    "{%- for message in messages %}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'text' %}{{- part['text'] }}{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{%- endfor %}"
);

/// GOT-OCR 2.0's serving template (issue #1359).
///
/// `stepfun-ai/GOT-OCR2_0` ships no template, and the generic
/// `User:`/`Assistant:` fallback renders a framing the model never saw. The
/// checkpoint's `modeling_GOT.py::chat` builds one fixed MPT-style conversation
/// instead, and this reproduces it byte-for-byte: the system turn is a constant
/// carrying eight literal spaces of the reference's Python source indentation,
/// `<|im_end|>` closes a turn with no newline after it, and the generation
/// prompt is `<|im_start|>assistant\n`.
///
/// The system turn is emitted unconditionally and a caller-supplied `system`
/// message is dropped rather than rendered. That is not politeness: the vision
/// features are scattered onto placeholders in a prompt whose prefix the model
/// saw on every training example, and substituting a client's system text there
/// degrades OCR accuracy with no error to point at.
///
/// The image block is not rendered here. It carries 256 `<imgpad>` tokens whose
/// count has to match the tower's feature rows, so
/// [`crate::multimodal::got_ocr_prompt::build_got_prompt`] splices it into the
/// user turn after rendering, the way every other token-level VLM family in the
/// tree does.
const GOT_OCR_CHAT_TEMPLATE: &str = concat!(
    "<|im_start|>system\n",
    "        You should follow the instructions carefully and explain your answers in detail.<|im_end|>",
    "{%- for message in messages %}",
    "{%- if message['role'] != 'system' %}",
    "{{- '<|im_start|>' + message['role'] + '\n' }}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'text' %}{{- part['text'] }}{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{{- '<|im_end|>' }}",
    "{%- endif %}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
);

/// Unlimited-OCR's serving template: the messages' text, joined by one space,
/// with nothing after the last message.
///
/// This is mlx-vlm's `UnlimitedOCRProcessor.default_chat_template`, which is
/// what mlx-vlm renders whatever the checkpoint ships, and it matches
/// `baidu/Unlimited-OCR`'s own prompts (`<image>document parsing.`) and its
/// `format_messages`, which strips the rendered prompt. The
/// `mlx-community/Unlimited-OCR-4bit` conversion instead ships DeepSeek-OCR's
/// template, `{{message['content']}} ` with a space after every message, so
/// the prompt ended in a space token (id 223) the reference never feeds: 898
/// prompt tokens for mlx-vlm's 897 on a 1920x1280 page, and the model then
/// opened its answer with an invented date line. Typed content renders its
/// `text` parts; the page images reach the prompt as tokens after BOS, the
/// position mlx-vlm's single `<image>` marker takes.
const UNLIMITED_OCR_CHAT_TEMPLATE: &str = concat!(
    "{%- for message in messages %}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'text' %}{{- part['text'] }}{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{%- if not loop.last %}{{- ' ' }}{%- endif %}",
    "{%- endfor %}"
);

/// PLaMo 2.1 VL's serving template (issue #1380).
///
/// `pfnet/plamo-2.1-2b-vl` ships no chat template: its processor joins the
/// text of every message with newlines and wraps the result in one fixed
/// Japanese instruction template (`_apply_ja01_template`), with no roles. This
/// renders that template with no image markers;
/// [`crate::multimodal::plamo2_vl_prompt::build_plamo2_vl_prompt`] then places
/// one `<plamo:image>` per image after the `### 指示:` line, which is where the
/// bare CLI text gets them too. The template already ends with the response
/// opener, so `add_generation_prompt` changes nothing.
const PLAMO2_VL_CHAT_TEMPLATE: &str = concat!(
    // The header is an expression, not template text: the `{%-` that opens
    // the loop would otherwise trim the newline after `### 指示:`.
    "{{- '以下はタスクを説明する指示で、文脈を説明した入力とペアになっています。要求を適切に補完するよう応答を書いてください。\\n\\n### 指示:\\n' }}",
    "{%- for message in messages %}",
    "{%- if not loop.first %}{{- '\n' }}{%- endif %}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'text' %}{{- part['text'] }}{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{%- endfor %}",
    "{{- '\n\n### 応答:\n' }}"
);

/// MiniCPM-V 4.6 and MiniCPM-o's fallback template: plain ChatML turns with
/// the assistant opener as the generation prompt (issue #2547).
///
/// The model store's `minicpm-v-4.6-bf16` copy ships no template. The image
/// expansion (`minicpmv46_prompt`, `minicpmo_prompt`) wraps a prompt with no
/// ChatML turn in `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`,
/// which is what `mlxcel generate` gets for the bare question. The generic
/// `User:`/`Assistant:` template rendered a prompt the expansion then wrapped a
/// second time, so the server prompt carried both framings (88 tokens against
/// the CLI's 82 for one image). Rendering the same ChatML turn here lets the
/// expansion open the user turn instead, so the two fronts build one prompt.
/// Text parts of a typed content list are rendered and image items dropped,
/// as the images travel as tokens spliced in after rendering.
const MINICPM_CHATML_TEMPLATE: &str = concat!(
    "{%- for message in messages %}",
    "{{- '<|im_start|>' + message['role'] + '\n' }}",
    "{%- if message['content'] is string %}",
    "{{- message['content'] }}",
    "{%- else %}",
    "{%- for part in message['content'] %}",
    "{%- if part['type'] == 'text' %}{{- part['text'] }}{%- endif %}",
    "{%- endfor %}",
    "{%- endif %}",
    "{{- '<|im_end|>\n' }}",
    "{%- endfor %}",
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %}"
);

/// The release GLM-5 Next template, bundled for checkpoints whose own
/// template cannot render media (issue #2403).
pub(crate) const GLM5_NEXT_CHAT_TEMPLATE: &str = include_str!("glm5_next_chat_template.jinja");

/// The marker a GLM-5 Next template must emit for an image part.
const GLM5_NEXT_IMAGE_MARKER: &str = "<|begin_of_image|>";

/// A chat template for a checkpoint that ships none of its own.
///
/// Reached only when `tokenizer_config.json`, `chat_template.jinja` and
/// `chat_template.json` are all silent. `jinaai/jina-vlm-mlx` is the case that
/// forced this: the MLX conversion dropped upstream's `chat_template.jinja`, and
/// the generic `User:\n\nAssistant: ` fallback then renders a prompt shape the
/// model never saw. On that checkpoint the difference is not subtle: asked for
/// the capital of France it answers "17" under the generic template and "Paris"
/// under its own. Florence-2 checkpoints ship a plain BART tokenizer config
/// with no template either, and the generic fallback's `User:` prefix would
/// break the task-marker parse, so the family carries its own text-verbatim
/// template here.
///
/// Family detection goes through [`crate::models::get_model_type`] rather
/// than reading `model_type` raw, so the match is definitionally in sync
/// with the routing decision: the same JSON sanitization and lowercase
/// normalization that pick the model's worker also pick its template. A raw
/// string read here would let a checkpoint that routes to a family through
/// the normalized path (mixed casing, tolerated JSON) silently fall back to
/// the generic `User:`/`Assistant:` template, which for Florence-2 rejects
/// every request at the task-marker parse.
fn builtin_chat_template(family: Option<crate::models::ModelType>) -> Option<&'static str> {
    match family? {
        crate::models::ModelType::DeepSeekV41 | crate::models::ModelType::DeepSeekV41VLM => {
            Some(include_str!("deepseek_v41_chat_template.jinja"))
        }
        crate::models::ModelType::JinaVLM => Some(JINA_VLM_CHAT_TEMPLATE),
        crate::models::ModelType::Florence2VLM => Some(FLORENCE2_CHAT_TEMPLATE),
        // Same text-verbatim contract: the rendered text is the task prompt
        // that seeds the decoder, and the page travels out-of-band.
        crate::models::ModelType::NemotronParseVLM
        | crate::models::ModelType::NemotronParseV35VLM => Some(FLORENCE2_CHAT_TEMPLATE),
        crate::models::ModelType::GotOcrVLM => Some(GOT_OCR_CHAT_TEMPLATE),
        crate::models::ModelType::Plamo2VLM => Some(PLAMO2_VL_CHAT_TEMPLATE),
        crate::models::ModelType::UnlimitedOcrVLM => Some(UNLIMITED_OCR_CHAT_TEMPLATE),
        crate::models::ModelType::MiniCPMOcrVLM
        | crate::models::ModelType::MiniCPMV46VLM
        | crate::models::ModelType::MiniCPMV47VLM
        | crate::models::ModelType::MiniCPMOVLM => Some(MINICPM_CHATML_TEMPLATE),
        _ => None,
    }
}

/// Default fallback template for models without chat_template
pub fn default_chat_template() -> &'static str {
    r#"{% for message in messages %}{% if message.role == 'system' %}System: {{ message.content }}

{% elif message.role == 'user' %}User: {{ message.content }}

{% elif message.role == 'assistant' %}Assistant: {{ message.content }}

{% endif %}{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"#
}

/// Read the grammar-capable tool-call format off a template's text (#1319).
///
/// This is deliberately a marker scan rather than a render probe: the markers
/// are the literal wrapper strings the template teaches the model to emit, so
/// their presence is the same evidence the parsers rely on. Dialects that
/// reuse a JSON format's block tags around a non-JSON body are excluded by
/// their own distinctive markers, because forcing a JSON object into those
/// tags would produce output the model was never trained to emit:
///
/// * Qwen3-Coder / Functionary (`<function=`), GLM-4.7 (`<arg_key>`) and
///   Laguna-style XML (`<function_name>`) share Hermes's `<tool_call>` tags.
/// * Bracketed Mistral (`[TOOL_CALLS]name[ARGS]{...}`) shares Nemo's
///   `[TOOL_CALLS]` marker.
/// * ATEM templates are namespaced XML and never qualify, even though the
///   default format resolver reports them as `Atem`.
fn detect_forced_tool_call_format(template: &str) -> Option<ToolCallFormat> {
    if tool_calls::infer_default_tool_call_format(None, None, Some(template))
        == Some(ToolCallFormat::Atem)
    {
        return None;
    }
    if template.contains("<tool_call>") {
        let xml_body = template.contains("<function=")
            || template.contains("<arg_key>")
            || template.contains("<function_name>");
        return (!xml_body).then_some(ToolCallFormat::Hermes);
    }
    if template.contains("[TOOL_CALLS]") {
        return (!template.contains("[ARGS]")).then_some(ToolCallFormat::MistralNemo);
    }
    if template.contains("<|python_tag|>") || template.contains("\"parameters\":") {
        return Some(ToolCallFormat::Llama3);
    }
    None
}

impl Default for ChatTemplateProcessor {
    fn default() -> Self {
        Self::with_template(default_chat_template().to_string())
    }
}

impl std::fmt::Debug for ChatTemplateProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplateProcessor")
            .field("bos_token", &self.bos_token)
            .field("eos_token", &self.eos_token)
            .field("add_generation_prompt", &self.add_generation_prompt)
            .field("supports_tools_cached", &self.supports_tools_cached)
            .field("forced_tool_call_format", &self.forced_tool_call_format)
            .field("compiled_template", &self.compiled_template.get().is_some())
            .field("kimi_k3", &self.kimi_k3.is_some())
            .field("deepseek_v4", &self.deepseek_v4.is_some())
            .field("native_template", &self.native_template)
            .field("template_is_override", &self.template_is_override)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "deepseek_vl2_chat_tests.rs"]
mod deepseek_vl2_chat_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oxr_image_placeholders_follow_the_checkpoint_with_a_template_override() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "checkpoint template",
        )
        .unwrap();
        for family in ["oxr", "qwen3"] {
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::json!({"model_type": family}).to_string(),
            )
            .unwrap();
            let shipped = ChatTemplateProcessor::from_model_path(dir.path())
                .unwrap()
                .unwrap();
            let (_, custom) = crate::server::state::attach_native_chat_renderer_for_model(
                crate::tokenizer::MlxcelTokenizer::stub(),
                ChatTemplateProcessor::with_template("operator template".into()),
                Some(dir.path()),
            );
            for processor in [shipped, custom] {
                for (prompt, images) in [("hi", 0), ("<image> <image>", 2)] {
                    processor
                        .validate_image_placeholders(prompt, images)
                        .unwrap();
                }
                for (prompt, images, expected) in [
                    ("hi", 1, "0 <image> placeholders for 1 images"),
                    ("<image>", 0, "1 <image> placeholders for 0 images"),
                ] {
                    let result = processor.validate_image_placeholders(prompt, images);
                    if family == "oxr" {
                        assert!(result.unwrap_err().to_string().contains(expected));
                    } else {
                        result.unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn keeps_typed_media_content_is_set_for_the_lfm3_omni_family() {
        // LFM3-Omni's template renders `type == "audio"` (and image/video)
        // itself, so its request messages keep the typed parts (#3216). Every
        // other family keeps the ordered-sentinel flattening used by its
        // post-render materializer.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{% if item['type'] == 'audio' %}<|vision_start|><|audio|><|vision_end|>{% endif %}",
        )
        .unwrap();
        for (family, expected) in [("lfm3_omni", true), ("qwen3", false)] {
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::json!({"model_type": family}).to_string(),
            )
            .unwrap();
            let processor = ChatTemplateProcessor::from_model_path(dir.path())
                .unwrap()
                .unwrap();
            assert_eq!(
                processor.keeps_typed_media_content(),
                expected,
                "family {family}"
            );
        }
    }

    #[test]
    fn deepseek_v41_missing_template_renders_the_trained_chat_turn() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"deepseek_v41_text"}"#,
        )
        .unwrap();
        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .unwrap()
            .unwrap();
        assert!(processor.wants_thinking_default_off());
        let messages = serde_json::json!([{"role":"user", "content":"Hello"}]);
        let mut kwargs = ChatTemplateKwargs::new();
        let prompt = processor
            .apply_raw_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>"
        );
        kwargs.set("enable_thinking", true.into());
        let prompt = processor
            .apply_raw_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(prompt.contains("Reasoning Effort: 75"));
        assert!(prompt.ends_with("<｜User｜>Hello<｜Assistant｜><think>"));
    }

    #[test]
    fn generic_default_is_true_only_for_the_fallback_template() {
        assert!(ChatTemplateProcessor::default().is_generic_default());
        let custom = ChatTemplateProcessor::with_template(
            "{% for m in messages %}{{ m.content }}{% endfor %}".to_string(),
        );
        assert!(!custom.is_generic_default());

        let shipped = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            shipped.path().join("tokenizer_config.json"),
            r#"{"chat_template": "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"}"#,
        )
        .expect("write config");
        let loaded = ChatTemplateProcessor::from_model_path(shipped.path())
            .expect("load")
            .expect("template present");
        assert!(!loaded.is_generic_default());

        // A checkpoint with no template resolves to the default processor,
        // which is what the in-process server holds for a base model.
        let bare = tempfile::tempdir().expect("tempdir");
        let resolved = ChatTemplateProcessor::from_model_path(bare.path())
            .expect("load")
            .unwrap_or_default();
        assert!(resolved.is_generic_default());
    }

    fn fresh_render_context(
        processor: &ChatTemplateProcessor,
        messages_val: minijinja::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let mut env = Environment::new();
        configure_environment(&mut env)?;

        env.add_template("chat", &processor.template)
            .with_context(|| "Failed to parse chat template")?;

        let tmpl = env.get_template("chat")?;
        // Mirrors the production rule in `apply_raw_inner` / `apply_inner`: no
        // tools and an explicit empty list both leave `tools` undefined in the
        // context (issue #1597). Keep this expression identical to theirs, or
        // these helpers stop reproducing what the server renders.
        let tools_val = tools
            .filter(|t| !t.is_empty())
            .map(|v| minijinja::Value::from(minijinja::value::Serde(v)));
        let context = build_template_context(
            messages_val,
            &processor.bos_token,
            &processor.eos_token,
            add_generation_prompt,
            tools_val,
            kwargs,
            processor.context_enable_thinking_default(),
            processor.wants_bare_thinking_alias(),
            processor.thinking_mode_sentinel().as_deref(),
        );

        tmpl.render(context)
            .with_context(|| "Failed to render chat template")
    }

    fn fresh_typed_render(
        processor: &ChatTemplateProcessor,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        fresh_render_context(
            processor,
            minijinja::Value::from(minijinja::value::Serde(messages)),
            tools,
            kwargs,
            add_generation_prompt,
        )
    }

    fn fresh_raw_render(
        processor: &ChatTemplateProcessor,
        messages: &serde_json::Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        add_generation_prompt: bool,
    ) -> Result<String> {
        fresh_render_context(
            processor,
            minijinja::Value::from(minijinja::value::Serde(messages)),
            tools,
            kwargs,
            add_generation_prompt,
        )
    }

    #[test]
    fn cached_template_is_shared_by_typed_and_raw_render_paths() {
        let template = r#"{% for message in messages %}[{{ message.role }}:{{ message.content }}]{% endfor %}{% if add_generation_prompt %}[GEN]{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let typed = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
        }];
        let raw = serde_json::json!([{"role": "user", "content": "hello"}]);

        assert_eq!(processor.template_compile_count(), 0);

        let typed_prompt = processor.apply(&typed, None).expect("typed render");
        let typed_history = processor
            .apply_history_with_kwargs(&typed, None, &ChatTemplateKwargs::new())
            .expect("typed history render");
        let raw_prompt = processor.apply_raw(&raw, None).expect("raw render");
        let raw_history = processor
            .apply_raw_history_with_kwargs(&raw, None, &ChatTemplateKwargs::new())
            .expect("raw history render");

        assert_eq!(typed_prompt, "[user:hello][GEN]");
        assert_eq!(typed_history, "[user:hello]");
        assert_eq!(raw_prompt, typed_prompt);
        assert_eq!(raw_history, typed_history);
        assert_eq!(
            processor.template_compile_count(),
            1,
            "typed and raw render paths must reuse the same compiled template"
        );
    }

    #[test]
    fn cached_template_render_is_byte_identical_to_fresh_environment_render() {
        let template = r#"{% if tools %}[TOOLS={{ tools | tojson(sort_keys=true) }}]{% endif %}{% if preserve_thinking %}[KEEP]{% endif %}{% for message in messages %}[{{ message.role }}={{ message.content }}]{% endfor %}{% if add_generation_prompt %}[ASSIST]{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let typed = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "be exact".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
            },
        ];
        let raw = serde_json::json!([
            {"role": "system", "content": "be exact"},
            {"role": "user", "content": "hello"}
        ]);
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "lookup".to_string(),
                description: Some("Look up facts".to_string()),
                parameters: Some(serde_json::json!({"type": "object"})),
            },
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"preserve_thinking": true}"#).unwrap();

        assert_eq!(
            processor
                .apply_with_kwargs(&typed, Some(&tools), &kwargs)
                .expect("cached typed render"),
            fresh_typed_render(&processor, &typed, Some(&tools), &kwargs, true)
                .expect("fresh typed render")
        );
        assert_eq!(
            processor
                .apply_history_with_kwargs(&typed, Some(&tools), &kwargs)
                .expect("cached typed history render"),
            fresh_typed_render(&processor, &typed, Some(&tools), &kwargs, false)
                .expect("fresh typed history render")
        );
        assert_eq!(
            processor
                .apply_raw_with_kwargs(&raw, Some(&tools), &kwargs)
                .expect("cached raw render"),
            fresh_raw_render(&processor, &raw, Some(&tools), &kwargs, true)
                .expect("fresh raw render")
        );
        assert_eq!(
            processor
                .apply_raw_history_with_kwargs(&raw, Some(&tools), &kwargs)
                .expect("cached raw history render"),
            fresh_raw_render(&processor, &raw, Some(&tools), &kwargs, false)
                .expect("fresh raw history render")
        );
        assert_eq!(processor.template_compile_count(), 1);
    }

    #[test]
    fn cached_template_is_thread_safe_and_compiles_once_under_concurrent_renders() {
        let processor = Arc::new(ChatTemplateProcessor::with_template(
            r#"{% for message in messages %}{{ message.role }}:{{ message.content }};{% endfor %}"#
                .to_string(),
        ));
        let expected = "user:hello;";

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..16 {
                let processor = Arc::clone(&processor);
                handles.push(scope.spawn(move || {
                    processor
                        .apply(
                            &[ChatMessage {
                                role: "user".to_string(),
                                content: "hello".to_string(),
                            }],
                            None,
                        )
                        .expect("render")
                }));
            }
            for handle in handles {
                assert_eq!(handle.join().expect("thread joined"), expected);
            }
        });

        assert_eq!(
            processor.template_compile_count(),
            1,
            "concurrent renders must race through OnceLock into one compile"
        );
    }

    #[test]
    fn cached_template_preserves_rejection_sentinel_and_engine_failure_split() {
        let reject = ChatTemplateProcessor::with_template(
            "{{ raise_exception('refuse ' ~ messages[0].role) }}".to_string(),
        );
        let typed = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
        }];
        let raw = serde_json::json!([{"role": "user", "content": "hello"}]);

        let typed_err = reject
            .apply(&typed, None)
            .expect_err("typed render must reject");
        assert_eq!(
            template_rejection_message(&typed_err),
            Some("refuse user"),
            "typed render must preserve the TemplateRejection source"
        );
        let raw_err = reject
            .apply_raw(&raw, None)
            .expect_err("raw render must reject");
        assert_eq!(
            template_rejection_message(&raw_err),
            Some("refuse user"),
            "raw render must preserve the TemplateRejection source"
        );
        assert_eq!(reject.template_compile_count(), 1);

        let engine_failure =
            ChatTemplateProcessor::with_template("{{ missing | no_such_filter }}".to_string());
        let err = engine_failure
            .apply(&typed, None)
            .expect_err("unknown filter is an engine failure");
        assert!(
            template_rejection_message(&err).is_none(),
            "engine-side failures must still be eligible for fallback"
        );
        assert_eq!(engine_failure.template_compile_count(), 1);
    }

    #[test]
    fn cached_template_parse_failure_is_not_retried_or_misclassified() {
        let processor = ChatTemplateProcessor::with_template("{% for m in messages %}".to_string());
        let raw = serde_json::json!([{"role": "user", "content": "hello"}]);

        for _ in 0..2 {
            let err = processor
                .apply_raw(&raw, None)
                .expect_err("malformed template must fail to parse");
            assert!(
                template_rejection_message(&err).is_none(),
                "parse failures must remain engine failures, got: {err:#}"
            );
            assert!(
                format!("{err:#}").contains("Failed to parse chat template"),
                "parse context must be preserved, got: {err:#}"
            );
        }

        assert_eq!(
            processor.template_compile_count(),
            1,
            "a malformed immutable template should not be reparsed after the first failure"
        );
    }

    #[test]
    fn cloned_processor_reuses_the_same_cached_template() {
        let processor = ChatTemplateProcessor::with_template("{{ messages[0].content }}".into());
        let cloned = processor.clone();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "shared".to_string(),
        }];

        assert_eq!(processor.apply(&messages, None).unwrap(), "shared");
        assert_eq!(cloned.apply(&messages, None).unwrap(), "shared");
        assert_eq!(
            processor.template_compile_count(),
            1,
            "clone must share the per-template cache instead of starting a second one"
        );
        assert_eq!(cloned.template_compile_count(), 1);
    }

    #[test]
    #[ignore = "micro-benchmark; run explicitly with --ignored --nocapture"]
    fn cached_template_performance_smoke_reports_delta() {
        let template = r#"{% for message in messages %}{% if message.role == 'system' %}<|system|>{{ message.content }}{% elif message.role == 'user' %}<|user|>{{ message.content }}{% else %}<|assistant|>{{ message.content }}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "be concise".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "summarize the cache change".repeat(8),
            },
        ];
        let kwargs = ChatTemplateKwargs::new();
        let iterations = 400usize;

        let fresh_start = std::time::Instant::now();
        let mut fresh_last = String::new();
        for _ in 0..iterations {
            fresh_last = fresh_typed_render(&processor, &messages, None, &kwargs, true).unwrap();
        }
        let fresh_elapsed = fresh_start.elapsed();

        let cached_start = std::time::Instant::now();
        let mut cached_last = String::new();
        for _ in 0..iterations {
            cached_last = processor
                .apply_with_kwargs(&messages, None, &kwargs)
                .expect("cached render");
        }
        let cached_elapsed = cached_start.elapsed();

        assert_eq!(cached_last, fresh_last);
        assert_eq!(processor.template_compile_count(), 1);
        eprintln!(
            "chat template cache smoke: iterations={iterations} fresh={fresh_elapsed:?} cached={cached_elapsed:?}"
        );
    }

    /// A checkpoint that ships no template at all still has to render the
    /// prompt shape its model was trained on.
    #[test]
    fn a_template_less_jina_vlm_checkpoint_falls_back_to_its_own_template() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "jvlm"}"#).unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let rendered = processor
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "Describe the image.".to_string(),
                }],
                None,
            )
            .expect("render");
        assert_eq!(rendered, " User: Describe the image. Assistant:");
    }

    /// Any server request carrying an image renders `content` as a list of
    /// typed parts, so the built-in template has to walk it the way upstream's
    /// `chat_template.jinja` does instead of concatenating it as a string.
    #[test]
    fn a_typed_image_content_list_renders_the_image_marker_in_place() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "jvlm"}"#).unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let rendered = processor
            .apply_raw(
                &serde_json::json!([{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "Describe the image."},
                    ],
                }]),
                None,
            )
            .expect("render");
        assert_eq!(rendered, " User: <|image|>Describe the image. Assistant:");
    }

    #[test]
    fn a_system_turn_is_rendered_before_the_user_turn_without_doubling_the_marker() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "jvlm"}"#).unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let rendered = processor
            .apply_raw(
                &serde_json::json!([
                    {"role": "system", "content": "Be brief."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": "What is this?"},
                        ],
                    },
                ]),
                None,
            )
            .expect("render");
        assert_eq!(
            rendered,
            " System: Be brief.  User: <|image|>What is this? Assistant:"
        );
        assert!(
            !rendered.contains("Assistant: Assistant:"),
            "got {rendered:?}"
        );
    }

    /// Florence-2's built-in template (issue #1073) must hand the task
    /// prompt to the seq2seq worker verbatim: no role prefix and no
    /// generation prompt, because `parse_task_prompt` requires the string to
    /// begin with a task marker exactly as the CLI `-p` flag receives it.
    #[test]
    fn a_florence2_checkpoint_renders_the_task_prompt_verbatim() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "florence2"}"#,
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let rendered = processor
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "<CAPTION>".to_string(),
                }],
                None,
            )
            .expect("render");
        assert_eq!(rendered, "<CAPTION>");
    }

    /// A Florence-2 request always carries an image, so `content` arrives as
    /// typed parts; only the text part reaches the encoder prompt (the image
    /// travels out-of-band as pixels, there is no placeholder token), and an
    /// input-taking task keeps its input text attached.
    #[test]
    fn a_florence2_typed_content_list_renders_only_the_text_part() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "florence2"}"#,
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let rendered = processor
            .apply_raw(
                &serde_json::json!([{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "<CAPTION_TO_PHRASE_GROUNDING> a green car"},
                    ],
                }]),
                None,
            )
            .expect("render");
        assert_eq!(rendered, "<CAPTION_TO_PHRASE_GROUNDING> a green car");
    }

    /// Nemotron-Parse (issue #1369): the Hub checkpoint ships a
    /// `chat_template.jinja` that prints `message['content']` raw, which for
    /// the typed image request would render the whole content list as the
    /// decoder seed. The built-in text-only template must win, so only the
    /// task prompt reaches the worker.
    #[test]
    fn a_nemotron_parse_checkpoint_template_is_replaced_by_the_text_only_builtin() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "nemotron_parse"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("a built-in template is supplied");
        let prompt = "</s><s><predict_bbox><predict_classes><output_markdown>";
        let rendered = processor
            .apply_raw(
                &serde_json::json!([{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                        {"type": "text", "text": prompt},
                    ],
                }]),
                None,
            )
            .expect("render");
        assert_eq!(rendered, prompt);
    }

    /// Built-in template selection must ride the same normalization as model
    /// routing (`get_model_type` lowercases `model_type` and sanitizes the
    /// JSON), so a checkpoint that routes to Florence-2 through the
    /// normalized path can never fall back to the generic template, whose
    /// `User:` prefix would make the task parser reject every request.
    #[test]
    fn builtin_template_selection_follows_model_type_normalization() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type": "Florence2"}"#,
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .expect("template resolution succeeds")
            .expect("the mixed-case model_type still selects the built-in template");
        let rendered = processor
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "<OD>".to_string(),
                }],
                None,
            )
            .expect("render");
        assert_eq!(rendered, "<OD>");
    }

    #[test]
    fn a_declared_template_is_never_shadowed_by_the_built_in() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "jvlm"}"#).unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "SHIPPED{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .unwrap()
            .unwrap();
        let rendered = processor
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "hi".to_string(),
                }],
                None,
            )
            .unwrap();
        assert!(rendered.starts_with("SHIPPED"), "got {rendered:?}");
    }

    #[test]
    fn an_unknown_template_less_model_still_reports_no_template() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
        assert!(
            ChatTemplateProcessor::from_model_path(dir.path())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn standalone_typed_template_overrides_legacy_string_template() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"chat_template":"legacy={{ messages[0]['content'] }}"}"#,
        )
        .unwrap();
        std::fs::write(
            directory.path().join("chat_template.json"),
            serde_json::json!({
                "chat_template": "{% for item in messages[0]['content'] %}{% if item['type'] == 'image' %}<image>{% else %}{{ item['text'] }}{% endif %}{% endfor %}"
            })
            .to_string(),
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(directory.path())
            .unwrap()
            .unwrap();
        assert!(processor.supports_image_content());
        let rendered = processor
            .apply_raw(
                &serde_json::json!([{
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": "describe"},
                    ],
                }]),
                None,
            )
            .unwrap();
        assert_eq!(rendered, "<image>describe");
        let text_only = processor
            .apply_raw(
                &serde_json::json!([{
                    "role": "user",
                    "content": [{"type": "text", "text": "hello"}],
                }]),
                None,
            )
            .unwrap();
        assert_eq!(text_only, "hello");
    }

    #[test]
    fn tokenizer_config_only_legacy_template_keeps_existing_precedence() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("tokenizer_config.json"),
            r#"{"chat_template":"legacy={{ messages[0]['content'] }}"}"#,
        )
        .unwrap();

        let processor = ChatTemplateProcessor::from_model_path(directory.path())
            .unwrap()
            .unwrap();
        assert!(!processor.supports_image_content());
        assert_eq!(
            processor
                .apply(
                    &[ChatMessage {
                        role: "user".to_string(),
                        content: "hello".to_string(),
                    }],
                    None,
                )
                .unwrap(),
            "legacy=hello"
        );
    }

    #[test]
    fn malformed_or_untyped_standalone_template_falls_back_to_legacy_config() {
        for standalone in [
            r#"{"chat_template":"{% if broken %}"}"#,
            r#"{"chat_template":"standalone={{ messages[0]['content'] }}"}"#,
            r#"{"not_chat_template":"ignored"}"#,
        ] {
            let directory = tempfile::tempdir().unwrap();
            std::fs::write(
                directory.path().join("tokenizer_config.json"),
                r#"{"chat_template":"legacy={{ messages[0]['content'] }}"}"#,
            )
            .unwrap();
            std::fs::write(directory.path().join("chat_template.json"), standalone).unwrap();

            let processor = ChatTemplateProcessor::from_model_path(directory.path())
                .unwrap()
                .unwrap();
            assert!(!processor.supports_image_content());
            assert_eq!(
                processor
                    .apply(
                        &[ChatMessage {
                            role: "user".to_string(),
                            content: "hello".to_string(),
                        }],
                        None,
                    )
                    .unwrap(),
                "legacy=hello"
            );
        }
    }

    #[test]
    fn supports_audio_content_detects_audio_branch() {
        // A Gemma-4-style template that handles `type == 'audio'` is detected,
        // so the CLI renders the `<|audio|>` marker into the user turn instead
        // of relying on the per-family expansion fallback (issue #436).
        let with_audio = ChatTemplateProcessor::with_template(
            "{% if item['type'] == 'audio' %}<|audio|>{% endif %}".to_string(),
        );
        assert!(with_audio.supports_audio_content());

        // A plain string-content template is not flagged as audio-capable.
        let without_audio = ChatTemplateProcessor::with_template(
            "{{ messages[0].role }}: {{ messages[0].content }}".to_string(),
        );
        assert!(!without_audio.supports_audio_content());
    }

    #[test]
    fn test_default_template() {
        let processor = ChatTemplateProcessor::default();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert!(result.contains("User: Hello"));
        assert!(result.ends_with("Assistant: "));
    }

    #[test]
    fn test_chatml_template() {
        let template = r#"{% for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hello".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert!(result.contains("<|im_start|>user"));
        assert!(result.contains("Hello<|im_end|>"));
        assert!(result.contains("<|im_start|>assistant"));
    }

    #[test]
    fn test_apply_with_tools_none_still_works() {
        let processor = ChatTemplateProcessor::default();
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Hi".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert!(result.contains("User: Hi"));
    }

    /// One `hi` user turn, in both the typed and the raw-JSON shape the two
    /// render paths take. Shared by the issue #1597 guard-shape tests below.
    fn one_user_turn() -> (Vec<ChatMessage>, serde_json::Value) {
        (
            vec![ChatMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
            }],
            serde_json::json!([{"role": "user", "content": "hi"}]),
        )
    }

    /// A single named function tool, enough to make any guard shape fire.
    fn one_tool(name: &str) -> Vec<Tool> {
        vec![Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: name.to_string(),
                description: Some("test".to_string()),
                parameters: Some(serde_json::json!({"type": "object"})),
            },
        }]
    }

    /// Issue #1597, guard shape 1 of 3: DeepSeek V3 / Youtu-LLM.
    ///
    /// `tools is defined and tools is not none` is true for a defined empty
    /// list, so passing `tools` as an always-present empty vector rendered the
    /// tool-calling preamble with an empty function list on every plain chat
    /// request. An absent key makes the guard false, which is what transformers
    /// (`tools=None`) and llama-server (key unset) both produce.
    #[test]
    fn deepseek_style_tools_guard_stays_false_without_tools() {
        const TEMPLATE: &str = "{% if tools is defined and tools is not none %}TOOLS{% endif %}\
{% for m in messages %}{{ m.content }}{% endfor %}";
        let processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
        let (typed, raw) = one_user_turn();

        assert_eq!(processor.apply(&typed, None).unwrap(), "hi");
        assert_eq!(processor.apply(&typed, Some(&[])).unwrap(), "hi");
        assert_eq!(processor.apply_raw(&raw, None).unwrap(), "hi");
        assert_eq!(processor.apply_raw(&raw, Some(&[])).unwrap(), "hi");

        let tools = one_tool("get_weather");
        assert_eq!(processor.apply(&typed, Some(&tools)).unwrap(), "TOOLShi");
        assert_eq!(processor.apply_raw(&raw, Some(&tools)).unwrap(), "TOOLShi");
    }

    /// Issue #1597, guard shape 2 of 3: Llama 3.1 / 3.2 / 3.3 / 4.
    ///
    /// The template defaults `tools` to `none` only when it is undefined and
    /// then branches on `tools is not none`, so a defined empty list took the
    /// tool branch and prepended `Environment: ipython` plus the "Given the
    /// following functions" user preamble to every plain chat request.
    #[test]
    fn llama_style_tools_guard_stays_false_without_tools() {
        const TEMPLATE: &str = "{%- if not tools is defined %}{%- set tools = none %}{%- endif %}\
{% if tools is not none %}TOOLS{% endif %}\
{% for m in messages %}{{ m.content }}{% endfor %}";
        let processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
        let (typed, raw) = one_user_turn();

        assert_eq!(processor.apply(&typed, None).unwrap(), "hi");
        assert_eq!(processor.apply(&typed, Some(&[])).unwrap(), "hi");
        assert_eq!(processor.apply_raw(&raw, None).unwrap(), "hi");

        let tools = one_tool("get_weather");
        assert_eq!(processor.apply(&typed, Some(&tools)).unwrap(), "TOOLShi");
    }

    /// Issue #1597, guard shape 3 of 3: Nemotron / MiMo.
    ///
    /// This is the shape that forbids `none` as the no-tools value. The
    /// template defaults an undefined `tools` to `[]` itself and then tests
    /// `tools is iterable and tools | length > 0`; minijinja's `iterable` test
    /// is true for `none` while `| length` of `none` errors, so a `none` would
    /// abort the render and silently degrade the prompt to the simple
    /// fallback. Undefined keeps this family on its normal path.
    #[test]
    fn nemotron_style_tools_guard_renders_without_error_when_undefined() {
        const TEMPLATE: &str = "{%- if not tools is defined %}{%- set tools = [] %}{%- endif %}\
{% if tools is iterable and tools | length > 0 %}TOOLS{% endif %}\
{% for m in messages %}{{ m.content }}{% endfor %}";
        let processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
        let (typed, raw) = one_user_turn();

        assert_eq!(processor.apply(&typed, None).unwrap(), "hi");
        assert_eq!(processor.apply(&typed, Some(&[])).unwrap(), "hi");
        assert_eq!(processor.apply_raw(&raw, None).unwrap(), "hi");

        let tools = one_tool("get_weather");
        assert_eq!(processor.apply(&typed, Some(&tools)).unwrap(), "TOOLShi");
    }

    /// Issue #1597: the history-boundary render the prompt cache snapshots on
    /// takes the same rule, so a cached boundary and the prompt it is a prefix
    /// of cannot disagree about whether the tool preamble is there.
    #[test]
    fn history_render_leaves_tools_undefined_without_tools() {
        const TEMPLATE: &str = "{% if tools is defined and tools is not none %}TOOLS{% endif %}\
{% for m in messages %}{{ m.content }}{% endfor %}";
        let processor = ChatTemplateProcessor::with_template(TEMPLATE.to_string());
        let (typed, raw) = one_user_turn();
        let kwargs = ChatTemplateKwargs::new();

        assert_eq!(
            processor
                .apply_history_with_kwargs(&typed, None, &kwargs)
                .unwrap(),
            "hi"
        );
        assert_eq!(
            processor
                .apply_history_with_kwargs(&typed, Some(&[]), &kwargs)
                .unwrap(),
            "hi"
        );
        assert_eq!(
            processor
                .apply_raw_history_with_kwargs(&raw, None, &kwargs)
                .unwrap(),
            "hi"
        );
    }

    /// Issue #1597 against the two shipped checkpoints, without loading a
    /// single weight: `from_model_path` reads only the template files, so this
    /// reproduces exactly what `/apply-template` answers, and it is the cheap
    /// gate for the prompt strings that `tests/apply_template_tools_parity.rs`
    /// re-checks over HTTP. Gated on the local `models/` tree.
    ///
    /// The Llama comparison replaces the `Today Date:` line, which the template
    /// resolves through `strftime_now` at render time. The per-case
    /// `enable_thinking` default is what `server::startup` derives from the
    /// tokenizer's think markers (upstream PR #1114): true for Youtu, whose
    /// template primes an empty `<think></think>` block when the value is
    /// defined and false, and false for Llama 3.2, whose template never reads
    /// the variable.
    #[test]
    #[ignore = "requires local models/ directory; run with --ignored"]
    fn local_checkpoint_templates_render_the_transformers_prompt_without_tools() {
        let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mlx");
        let cases: [(&str, bool, &str); 2] = [
            (
                "youtu-llm-2b-4bit",
                true,
                "<|begin_of_text|><|User|>The Fibonacci sequence begins with<|Assistant|>",
            ),
            (
                "llama-3.2-1b-4bit",
                false,
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: <DATE>\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nThe Fibonacci sequence begins with<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            ),
        ];
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "The Fibonacci sequence begins with".to_string(),
        }];

        for (name, enable_thinking, oracle) in cases {
            let directory = models.join(name);
            if !directory.exists() {
                eprintln!("skip: {} not found", directory.display());
                continue;
            }
            let mut processor = ChatTemplateProcessor::from_model_path(&directory)
                .expect("read template")
                .expect("checkpoint carries a chat template");
            processor.set_default_enable_thinking(enable_thinking);

            for tools in [None, Some(&[][..])] {
                let rendered = processor.apply(&messages, tools).expect("render");
                let normalized = rendered
                    .split('\n')
                    .map(|line| match line.starts_with("Today Date: ") {
                        true => "Today Date: <DATE>".to_string(),
                        false => line.to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                assert_eq!(
                    normalized, oracle,
                    "{name} must render the transformers prompt for tools = {tools:?}"
                );
            }

            let with_tools = processor
                .apply(&messages, Some(&one_tool("get_weather")))
                .expect("render with one tool");
            assert!(
                with_tools.contains("get_weather"),
                "{name} must still declare a tool that was actually sent"
            );
        }
    }

    /// Issue #2761: VLM prompt parity keeps the server-wide thinking default.
    /// `gemma-4-e2b-it-4bit`'s tokenizer carries think markers, so the template
    /// `load_model_chat_template` returns (the one `mlxcel generate`, the server
    /// and the image trace render) opens a system turn with `<|think|>` for a
    /// plain user turn. transformers and mlx-vlm leave `enable_thinking` off;
    /// `MLXCEL_TRACE_ENABLE_THINKING=0` reproduces that through
    /// `set_default_enable_thinking(false)`, which must drop the turn. Gated on
    /// the local `models/` tree; `MLXCEL_REQUIRE_MODELS=1` makes a missing
    /// checkpoint fail.
    #[test]
    #[ignore = "requires local models/ directory; run with --ignored"]
    fn local_gemma4_template_thinks_by_default_and_not_when_disabled() {
        let directory =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mlx/gemma-4-e2b-it-4bit");
        if !directory.exists() {
            let reason = format!("{} not found", directory.display());
            if std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0") {
                panic!("MLXCEL_REQUIRE_MODELS is set: {reason}");
            }
            eprintln!("skip: {reason}");
            return;
        }
        let tokenizer = crate::tokenizer::load_tokenizer(&directory).expect("load tokenizer");
        let mut processor =
            crate::server::chat_front::load_model_chat_template(&directory, &tokenizer)
                .expect("checkpoint carries a chat template");
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Describe the image.".to_string(),
        }];

        let thinking = processor.apply(&messages, None).expect("render");
        assert!(
            thinking.contains("<|turn>system\n<|think|>"),
            "the loaded default must render the think turn: {thinking:?}"
        );
        assert!(
            processor.default_enable_thinking(),
            "the think markers must turn the default on"
        );

        processor.set_default_enable_thinking(false);
        let plain = processor.apply(&messages, None).expect("render");
        assert!(
            !plain.contains("<|think|>"),
            "enable_thinking=false must drop the think turn: {plain:?}"
        );
        assert!(plain.ends_with("<|turn>model\n"), "{plain:?}");
    }

    #[test]
    fn test_apply_with_tools_passes_to_template() {
        // Template that explicitly uses tools
        let template = r#"{% if tools %}Tools: {{ tools | length }}{% endif %}
{% for message in messages %}{{ message.role }}: {{ message.content }}
{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"#;

        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "Call a tool".to_string(),
        }];

        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: None,
            },
        }];

        let result = processor.apply(&messages, Some(&tools)).unwrap();
        assert!(result.contains("Tools: 1"));
    }

    #[test]
    fn test_tojson_filter_serializes_tools_into_prompt() {
        // Regression: Qwen3-Coder's official chat template serializes the tools
        // array into the prompt with `{{ tools | tojson }}`. The `tojson` filter
        // is gated behind minijinja's `json` feature; without it the template
        // fails to render and the processor falls back to a default template
        // that drops the tools section entirely, so the model never learns
        // which tools exist and stops emitting tool calls.
        let template = r#"{% if tools %}<tools>{{ tools | tojson }}</tools>{% endif %}
{% for m in messages %}{{ m.content }}{% endfor %}"#;

        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "get_weather".to_string(),
                description: Some("Get weather".to_string()),
                parameters: None,
            },
        }];

        let result = processor.apply(&messages, Some(&tools)).unwrap();
        // The custom `<tools>[...]` markup only survives if the real template
        // rendered; a render-failure fallback would drop it. `[` confirms
        // `tojson` emitted a JSON array rather than erroring on an unknown filter.
        assert!(
            result.contains("<tools>["),
            "tojson must serialize the tools array into the prompt: {result}"
        );
        assert!(result.contains("get_weather"));
    }

    #[test]
    fn test_tool_parameter_key_order_preserved_through_render() {
        // Regression (Issue 7): serde_json's default `Map` is a `BTreeMap`,
        // which alphabetizes object keys. Tool parameter schemas therefore
        // rendered into the prompt in a DIFFERENT order than the client sent
        // (e.g. grep's `pattern, include` became `include, pattern`), shifting
        // Qwen3-Coder's tool-selection logits at temperature 0 and producing
        // worse tool choices than mlx-serve (which preserves wire order). The
        // `preserve_order` serde_json feature keeps insertion order.
        //
        // Deserialize from a wire JSON string with deliberately
        // non-alphabetical keys so the test fails if BTreeMap sorting returns.
        let tools: Vec<Tool> = serde_json::from_str(
            r#"[{"type":"function","function":{"name":"grep","parameters":{"properties":{"pattern":{"type":"string"},"include":{"type":"string"}}}}}]"#,
        )
        .unwrap();

        let template = r#"{{ tools | tojson }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "x".to_string(),
        }];

        let result = processor.apply(&messages, Some(&tools)).unwrap();
        let pattern_idx = result.find("pattern").expect("pattern key present");
        let include_idx = result.find("include").expect("include key present");
        assert!(
            pattern_idx < include_idx,
            "tool parameter keys must render in wire order (pattern before include), got: {result}"
        );
    }

    /// Render a template that only exercises filters, with one throwaway message.
    fn render_filter_only(template: &str) -> String {
        ChatTemplateProcessor::with_template(template.to_string())
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "x".to_string(),
                }],
                None,
            )
            .expect("template must render")
    }

    /// One tool, used by the Laguna- and Inkling-shaped template tests below.
    fn sample_tool() -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "set_config".to_string(),
                description: Some("Set config".to_string()),
                parameters: None,
            },
        }
    }

    // -----------------------------------------------------------------------
    // Forced tool-choice format detection (#1319)
    // -----------------------------------------------------------------------

    #[test]
    fn forced_tool_call_format_detects_hermes_marker() {
        // The Qwen2.5 / Qwen3 / Hermes shape: the template teaches the model
        // the `<tool_call>{json}</tool_call>` wrapper in its tools preamble.
        let template = concat!(
            r#"{% if tools %}For each function call, return a json object within "#,
            r#"<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "#,
            r#""arguments": <args-json-object>}\n</tool_call>{% endif %}"#,
            r#"{% for m in messages %}{{ m.content }}{% endfor %}"#,
        );
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        assert_eq!(
            processor.forced_tool_call_format(),
            Some(ToolCallFormat::Hermes)
        );
        // The default resolver has no opinion on Hermes templates; the forced
        // format is the more specific answer and does not disturb it.
        assert_eq!(processor.default_tool_call_format(), None);
    }

    #[test]
    fn forced_tool_call_format_detects_mistral_nemo_and_llama3_markers() {
        let nemo = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}{% if m.tool_calls %}[TOOL_CALLS] [{{ m.tool_calls | tojson }}]{% endif %}{{ m.content }}{% endfor %}"#.to_string(),
        );
        assert_eq!(
            nemo.forced_tool_call_format(),
            Some(ToolCallFormat::MistralNemo)
        );

        let llama = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}{% if m.tool_calls %}{{ '{"name": "' + m.tool_calls[0].function.name + '", "parameters": ' }}{{ m.tool_calls[0].function.arguments | tojson }}}{% endif %}{{ m.content }}{% endfor %}"#.to_string(),
        );
        assert_eq!(
            llama.forced_tool_call_format(),
            Some(ToolCallFormat::Llama3)
        );

        let python_tag = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}<|python_tag|>{{ m.content }}{% endfor %}"#.to_string(),
        );
        assert_eq!(
            python_tag.forced_tool_call_format(),
            Some(ToolCallFormat::Llama3)
        );
    }

    #[test]
    fn forced_tool_call_format_is_none_for_atem_template() {
        // Muse Glimmer's template declares the ATEM grammar: namespaced XML,
        // no JSON wrapper to force. The default resolver still reports ATEM so
        // the parser side keeps working.
        let template = concat!(
            r#"{% for m in messages %}{{ m.content }}{% endfor %}"#,
            r#"<atem:function_calls><atem:invoke name="f"></atem:invoke></atem:function_calls>"#,
        );
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        assert_eq!(processor.forced_tool_call_format(), None);
        assert_eq!(
            processor.default_tool_call_format(),
            Some(ToolCallFormat::Atem)
        );
    }

    #[test]
    fn forced_tool_call_format_is_none_for_xml_body_dialects_and_plain_templates() {
        // Qwen3-Coder reuses Hermes's block tags around an XML body.
        let qwen3_coder = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}<tool_call>\n<function={{ m.content }}>\n<parameter=x>1</parameter>\n</function>\n</tool_call>{% endfor %}"#.to_string(),
        );
        assert_eq!(qwen3_coder.forced_tool_call_format(), None);

        // GLM-4.7 likewise: `<tool_call>NAME<arg_key>...`.
        let glm = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}<tool_call>{{ m.content }}<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>{% endfor %}"#.to_string(),
        );
        assert_eq!(glm.forced_tool_call_format(), None);

        // Bracketed Mistral shares `[TOOL_CALLS]` but is not a JSON array.
        let bracketed = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}[TOOL_CALLS]{{ m.content }}[ARGS]{}{% endfor %}"#.to_string(),
        );
        assert_eq!(bracketed.forced_tool_call_format(), None);

        // Gemma 4's `<|tool_call>call:name{...}<tool_call|>` is not `<tool_call>`.
        let gemma4 = ChatTemplateProcessor::with_template(
            r#"{% for m in messages %}<|tool_call>call:{{ m.content }}{}<tool_call|>{% endfor %}"#
                .to_string(),
        );
        assert_eq!(gemma4.forced_tool_call_format(), None);

        // A template with no tool markers at all.
        assert_eq!(
            ChatTemplateProcessor::default().forced_tool_call_format(),
            None
        );
    }

    #[test]
    fn tojson_default_matches_python_json_dumps() {
        // CPython `json.dumps` puts a space after every `,` and `:`; minijinja's
        // builtin emits serde_json's compact form. A bare `x | tojson` is the
        // most common shape in published templates (Laguna's
        // `<available_tools>` block among them), so this is the difference that
        // silently changes token ids on an otherwise successful render.
        let out = render_filter_only(r#"{{ {"b": [1, 2.5], "a": "e"} | tojson }}"#);
        assert_eq!(out, r#"{"b": [1, 2.5], "a": "e"}"#);
    }

    #[test]
    fn tojson_sort_keys_and_compact_separators() {
        // thinkingmachines/Inkling-Small calls
        // `tojson(sort_keys=true, separators=(",", ":"))`. Under the builtin
        // filter both kwargs are rejected outright and the whole render fails.
        let out = render_filter_only(
            r#"{{ {"b": [1, 2.5], "a": "e"} | tojson(sort_keys=true, separators=(",", ":")) }}"#,
        );
        assert_eq!(out, r#"{"a":"e","b":[1,2.5]}"#);
    }

    #[test]
    fn tojson_ensure_ascii_escapes_non_ascii() {
        // `json.dumps(..., ensure_ascii=True)`: lowercase `\uXXXX`, and a
        // surrogate pair for anything above the BMP.
        let out = render_filter_only(
            "{{ {\"e\": \"\u{e9}\", \"emoji\": \"\u{1f600}\"} | tojson(ensure_ascii=True) }}",
        );
        assert_eq!(out, r#"{"e": "\u00e9", "emoji": "\ud83d\ude00"}"#);
    }

    #[test]
    fn tojson_ensure_ascii_defaults_to_false_like_transformers() {
        // CPython's own default is `True`, but `transformers` renders chat
        // templates with `ensure_ascii=False`, so that is the default here.
        let out = render_filter_only("{{ {\"e\": \"\u{e9}\"} | tojson }}");
        assert_eq!(out, "{\"e\": \"\u{e9}\"}");
    }

    #[test]
    fn tojson_indent_uses_python_item_separators() {
        // With `indent` set, CPython drops the trailing space after `,` (each
        // item is already on its own line) but keeps `": "` between key and
        // value.
        let out = render_filter_only(r#"{{ {"a": 1, "b": [1, 2]} | tojson(indent=2) }}"#);
        assert_eq!(out, "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ]\n}");
    }

    #[test]
    fn laguna_template_renders_tool_call_history() {
        // Shape of poolside/Laguna-XS-2.1's chat_template.jinja: a bare
        // `tool | tojson` for the declarations, and
        // `tojson(ensure_ascii=False) if v is not string else v` for each
        // tool-call argument. The kwarg makes minijinja's builtin abort the
        // render, which drops the request to the generic `User:/Assistant:`
        // fallback prompt and loses the tool-call history entirely.
        let template = concat!(
            r#"{% if tools %}<available_tools>"#,
            r#"{% for tool in tools %}{{ tool | tojson }}{% endfor %}"#,
            r#"</available_tools>{% endif %}"#,
            r#"{% for message in messages %}{% if message.tool_calls %}"#,
            r#"{% for call in message.tool_calls %}"#,
            r#"<tool_call><function_name>{{ call.function.name }}</function_name>"#,
            r#"{% for k, v in call.function.arguments.items() %}"#,
            r#"<arg_key>{{ k }}</arg_key>"#,
            r#"<arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>"#,
            r#"{% endfor %}</tool_call>{% endfor %}"#,
            r#"{% else %}{{ message.content }}{% endif %}{% endfor %}"#,
        );

        let messages = serde_json::json!([
            {"role": "user", "content": "configure it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "set_config",
                        "arguments": {"payload": {"x": 1}, "note": "plain"}
                    }
                }]
            }
        ]);

        let tools = vec![sample_tool()];
        let out = ChatTemplateProcessor::with_template(template.to_string())
            .apply_raw(&messages, Some(&tools))
            .expect("Laguna-shaped template must render");

        // A structured argument is serialized with Python spacing.
        assert!(
            out.contains(r#"<arg_value>{"x": 1}</arg_value>"#),
            "structured tool-call argument must serialize with json.dumps spacing: {out}"
        );
        // A string argument bypasses `tojson` entirely and stays unquoted.
        assert!(
            out.contains("<arg_value>plain</arg_value>"),
            "string tool-call argument must render raw: {out}"
        );
        // The declarations block uses the bare filter, so Python spacing again.
        assert!(
            out.contains(
                r#"<available_tools>{"type": "function", "function": {"name": "set_config", "description": "Set config"}}</available_tools>"#
            ),
            "tool declarations must serialize with json.dumps spacing: {out}"
        );
        // The fallback prompt would have swallowed the markup above.
        assert!(!out.contains("Assistant:"), "must not fall back: {out}");
    }

    #[test]
    fn laguna_rendered_call_parses_as_glm47() {
        // The rendered tool-call history is the shape `parse_tool_calls` reads
        // back as the GLM-4.7 grammar (#4086).
        let template = concat!(
            r#"{% for message in messages %}{% if message.tool_calls %}"#,
            r#"{% for call in message.tool_calls %}"#,
            r#"<tool_call><function_name>{{ call.function.name }}</function_name>"#,
            r#"{% for k, v in call.function.arguments.items() %}"#,
            r#"<arg_key>{{ k }}</arg_key>"#,
            r#"<arg_value>{{ v | tojson(ensure_ascii=False) if v is not string else v }}</arg_value>"#,
            r#"{% endfor %}</tool_call>{% endfor %}"#,
            r#"{% else %}{{ message.content }}{% endif %}{% endfor %}"#,
        );
        let messages = serde_json::json!([
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "set_config",
                        "arguments": {"payload": {"x": 1}, "note": "plain"}
                    }
                }]
            }
        ]);
        let out = ChatTemplateProcessor::with_template(template.to_string())
            .apply_raw(&messages, None)
            .expect("Laguna-shaped template must render");
        let parsed = tool_calls::parse_tool_calls(&out, None);
        assert_eq!(parsed.format, Some(ToolCallFormat::Glm47));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "set_config");
        let args: serde_json::Value =
            serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
        assert_eq!(args["note"], "plain");
        assert_eq!(args["payload"], serde_json::json!({"x": 1}));
    }

    #[test]
    fn inkling_template_renders_tool_declarations() {
        // Shape of thinkingmachines/Inkling-Small's chat_template.jinja.
        let template = concat!(
            r#"{% if tools %}<|content_xml|>"#,
            r#"{{ tools | tojson(sort_keys=true, separators=(",", ":")) }}"#,
            r#"{% endif %}"#,
        );

        let tools = vec![sample_tool()];
        let out = ChatTemplateProcessor::with_template(template.to_string())
            .apply(
                &[ChatMessage {
                    role: "user".to_string(),
                    content: "hi".to_string(),
                }],
                Some(&tools),
            )
            .expect("Inkling-shaped template must render");

        // `sort_keys` reaches every nesting level: `function` before `type` at
        // the top, `description` before `name` inside.
        assert_eq!(
            out,
            r#"<|content_xml|>[{"function":{"description":"Set config","name":"set_config"},"type":"function"}]"#
        );
    }

    #[test]
    fn tojson_does_not_html_escape_tool_schemas() {
        // minijinja's builtin rewrites `<`, `>`, `&` and `'` as `\uXXXX` so its
        // output can be inlined into HTML. A chat prompt is not HTML, and
        // `transformers` does not do it, so a JSON Schema `pattern` containing
        // a comparison operator must survive verbatim.
        let out = render_filter_only(r#"{{ {"pattern": "a < b && c > d, isn't it"} | tojson }}"#);
        assert_eq!(out, r#"{"pattern": "a < b && c > d, isn't it"}"#);
    }

    #[test]
    fn tojson_rejects_unknown_keyword_arguments() {
        // `assert_all_used` is still called: a template asking for something
        // unimplemented must fail loudly rather than silently render output the
        // author did not ask for.
        let err = ChatTemplateProcessor::with_template(
            r#"{{ {"a": 1} | tojson(cls="Encoder") }}"#.to_string(),
        )
        .apply(
            &[ChatMessage {
                role: "user".to_string(),
                content: "x".to_string(),
            }],
            None,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("cls"),
            "unknown kwarg must be reported: {err:#}"
        );
    }

    #[test]
    fn test_supports_tools_detection() {
        // Template that uses tools — rendering differs with/without tools
        let with_tools =
            r#"{% if tools %}[TOOLS]{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"#;
        let mut processor = ChatTemplateProcessor::with_template(with_tools.to_string());
        assert!(processor.supports_tools());
        // Second call must return cached result
        assert!(processor.supports_tools());

        // Template without tools — rendering is identical with/without tools
        let without = r#"{% for m in messages %}{{ m.content }}{% endfor %}"#;
        let mut processor = ChatTemplateProcessor::with_template(without.to_string());
        assert!(!processor.supports_tools());
    }

    #[test]
    fn test_supports_tools_caching() {
        let template =
            r#"{% if tools %}[TOOLS]{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"#;
        let mut processor = ChatTemplateProcessor::with_template(template.to_string());
        // Not cached yet
        assert!(processor.supports_tools_cached.is_none());
        // First call computes
        let _ = processor.supports_tools();
        // Now cached
        assert!(processor.supports_tools_cached.is_some());
    }

    #[test]
    fn test_dict_get_method_present_key() {
        // Python-style dict.get('key') should return the value when present.
        let template = r#"{{ messages[0].get('content') }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello world".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "hello world");
    }

    #[test]
    fn test_dict_get_method_missing_key_is_falsy() {
        // Missing key should be falsy so `get('a') or get('b')` works.
        let template = r#"{% if messages[0].get('missing_field') %}HAS{% else %}NONE{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "NONE");
    }

    #[test]
    fn test_dict_get_method_missing_key_is_none_and_defined() {
        let template = r#"none={{ messages[0].get('missing_field') is none }} defined={{ messages[0].get('missing_field') is defined }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "none=True defined=True");
    }

    #[test]
    fn test_dict_get_method_preserves_present_null_and_falsy_values() {
        let template = r#"null_none={{ messages[0].get('null_value') is none }} false_value={{ messages[0].get('flag') == false }} zero_value={{ messages[0].get('count') == 0 }} empty_value={{ messages[0].get('label') == '' }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = serde_json::json!([{
            "role": "user",
            "content": "hi",
            "null_value": null,
            "flag": false,
            "count": 0,
            "label": ""
        }]);
        let result = processor
            .apply_raw_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert_eq!(
            result.trim(),
            "null_none=True false_value=True zero_value=True empty_value=True"
        );
    }

    #[test]
    fn test_dict_get_method_or_chain() {
        // `m.get('a') or m.get('b')` — the Gemma 4 idiom.
        let template = r#"{{ messages[0].get('reasoning') or messages[0].get('content') }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "fallback value".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "fallback value");
    }

    #[test]
    fn test_dict_get_method_with_default() {
        // `m.get('missing', 'default')` — two-arg form.
        let template = r#"{{ messages[0].get('missing', 'fallback') }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "fallback");
    }

    #[test]
    fn test_string_strip_default_whitespace() {
        let template = r#"{{ messages[0].content.strip() }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "  hello  ".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "hello");
    }

    #[test]
    fn test_string_strip_with_chars() {
        // Python: `"\n\nhello\n".strip('\n')` → `"hello"`
        let template = r#"{{ messages[0].content.strip('\n') }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "\n\nhello\n".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "hello");
    }

    #[test]
    fn test_string_lstrip_rstrip() {
        // Pad the output so we can assert on exact leading/trailing content
        // without being confused by minijinja's whitespace-control modes.
        let template_l = r#"[{{ messages[0].content.lstrip('\n') }}]"#;
        let template_r = r#"[{{ messages[0].content.rstrip('\n') }}]"#;
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "\n\nhello\n\n".to_string(),
        }];
        let pl = ChatTemplateProcessor::with_template(template_l.to_string());
        assert_eq!(pl.apply(&messages, None).unwrap().trim(), "[hello\n\n]");
        let pr = ChatTemplateProcessor::with_template(template_r.to_string());
        assert_eq!(pr.apply(&messages, None).unwrap().trim(), "[\n\nhello]");
    }

    #[test]
    fn test_string_startswith_endswith() {
        let template = r#"{% if messages[0].content.startswith('<tool>') %}T{% else %}F{% endif %}{% if messages[0].content.endswith('</tool>') %}T{% else %}F{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "<tool>call</tool>".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "TT");
    }

    #[test]
    fn test_string_replace() {
        let template = r#"{{ messages[0].content.replace('foo', 'bar') }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "foo and foo".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        assert_eq!(result.trim(), "bar and bar");
    }

    #[test]
    fn test_map_items_iteration() {
        // `{% for k, v in d.items() %}` — destructuring iteration.
        let template = r#"{% for k, v in messages[0].items() %}{{ k }}={{ v }};{% endfor %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let result = processor.apply(&messages, None).unwrap();
        // Order is stable for struct-derived maps (serde preserves field order).
        assert!(result.contains("role=user"));
        assert!(result.contains("content=hi"));
    }

    #[test]
    fn test_qwen3_template_thinking_chain_renders() {
        // Representative fragment from Qwen 3 / Jamba templates — uses
        // `.strip('\n')`, `.split()`, `.lstrip()`, `.startswith()`,
        // `.endswith()` all in the same expression.
        let template = r#"{%- set content = messages[0].content.split('</think>')[-1].lstrip('\n') -%}
{%- if messages[0].content.startswith('<tool_response>') and messages[0].content.endswith('</tool_response>') -%}
TOOL
{%- else -%}
{{ content.strip('\n') }}
{%- endif -%}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "<think>\nplanning\n</think>\n\nthe answer\n".to_string(),
        }];
        let result = processor
            .apply(&messages, None)
            .expect("Qwen 3 style template must render");
        assert_eq!(result.trim(), "the answer");
    }

    #[test]
    fn test_gemma4_template_renders() {
        // Regression guard for the Gemma 4 chat template, which uses
        // `message.get('reasoning')` idioms that require unknown_method_callback
        // support for dict.get().
        let template = r#"{{- bos_token -}}
{%- for message in messages -%}
    {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}
    {%- if thinking_text -%}
        <|channel>thought
{{ thinking_text }}
<channel|>
    {%- endif -%}
    <|turn>{{ message['role'] }}
{{ message['content'] }}<turn|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|turn>model
{%- endif -%}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "containerization question".to_string(),
        }];
        let result = processor
            .apply(&messages, None)
            .expect("Gemma 4 template must render successfully");
        assert!(result.contains("<|turn>user"));
        assert!(result.contains("containerization question"));
        assert!(result.contains("<|turn>model"));
    }

    #[test]
    fn test_pathological_template_is_bounded_by_fuel() {
        // Defense-in-depth: a maliciously expensive template (here, a nested
        // loop whose iteration count dwarfs the fuel budget) must be terminated
        // by minijinja's fuel ceiling rather than running until CPU/memory
        // exhaustion. The control case uses the identical template shape with
        // tiny bounds, proving the failure below is the fuel ceiling and not a
        // parse/structural error. Nested *bounded* ranges (rather than one
        // enormous `range(...)`) keep per-iteration allocation small while still
        // exceeding the budget near-instantly — each loop pass costs fuel via
        // the `Iterate` instruction even with an empty body.
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        let bounded = ChatTemplateProcessor::with_template(
            "{% for a in range(3) %}{% for b in range(3) %}{% endfor %}{% endfor %}".to_string(),
        );
        assert!(
            bounded.apply(&messages, None).is_ok(),
            "a small bounded nested loop must render within the fuel budget"
        );

        let pathological = ChatTemplateProcessor::with_template(
            "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}"
                .to_string(),
        );
        let err = pathological
            .apply(&messages, None)
            .expect_err("an unbounded loop must be terminated by the fuel budget");
        // Confirm the failure is specifically fuel exhaustion (not some other
        // render error) by inspecting the underlying minijinja error kind
        // through the anyhow context chain — asserting the kind is more precise
        // and durable than substring-matching the rendered message.
        let kind = err.downcast_ref::<minijinja::Error>().map(|e| e.kind());
        assert_eq!(
            kind,
            Some(ErrorKind::OutOfFuel),
            "expected ErrorKind::OutOfFuel, got: {err:#}"
        );
    }

    /// Renders every locally-available model's chat template with a few
    /// representative message patterns and reports all failures at the end.
    ///
    /// Marked `#[ignore]` because it requires the developer's `models/`
    /// directory, which is not present in CI. Run with:
    ///
    /// ```text
    /// cargo test --release --lib -p mlxcel test_all_local_model_templates_render -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "requires local models/ directory; run with --ignored"]
    fn test_all_local_model_templates_render() {
        let models_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models");
        if !models_dir.exists() {
            eprintln!("skip: {} not found", models_dir.display());
            return;
        }

        // Three canonical scenarios exercising different template branches:
        //   simple          — single user turn (default path)
        //   system          — system + user (system-message branch)
        //   multi_turn_think — multi-turn with `<think>...</think>`,
        //                       exercising `.split('</think>')` + friends
        let scenarios: Vec<(&str, Vec<ChatMessage>)> = vec![
            (
                "simple",
                vec![ChatMessage {
                    role: "user".into(),
                    content: "Hello, what is 2+2?".into(),
                }],
            ),
            (
                "system",
                vec![
                    ChatMessage {
                        role: "system".into(),
                        content: "You are a helpful assistant.".into(),
                    },
                    ChatMessage {
                        role: "user".into(),
                        content: "Hi".into(),
                    },
                ],
            ),
            (
                "multi_turn_think",
                vec![
                    ChatMessage {
                        role: "user".into(),
                        content: "What is 2+2?".into(),
                    },
                    ChatMessage {
                        role: "assistant".into(),
                        content: "<think>\nLet me calculate.\n</think>\n\n2+2 equals 4.".into(),
                    },
                    ChatMessage {
                        role: "user".into(),
                        content: "And 3+3?".into(),
                    },
                ],
            ),
        ];

        // Errors raised by the template itself via `raise_exception(...)`
        // are intentional rejections (e.g. "system role not supported",
        // "roles must alternate"). They indicate the template is WORKING,
        // just for a scenario it explicitly refuses. We want the audit to
        // flag only genuine engine/unknown-method failures.
        let is_intentional_reject = |err: &str| -> bool {
            const INTENTIONAL_PHRASES: &[&str] = &[
                "System role not supported",
                "System messages not supported",
                "must alternate",
                "Only user and assistant roles",
                "does not support tool",
            ];
            INTENTIONAL_PHRASES.iter().any(|p| err.contains(p))
        };

        let mut failures: Vec<(String, String, String)> = Vec::new();
        let mut intentional: Vec<(String, String, String)> = Vec::new();
        let mut passed = 0usize;
        let mut skipped = 0usize;
        let mut models_checked = 0usize;

        let mut entries: Vec<_> = std::fs::read_dir(&models_dir)
            .expect("read models/")
            .flatten()
            .filter(|e| e.file_type().map(|ft| ft.is_dir()).unwrap_or(false))
            .collect();
        entries.sort_by_key(|e| e.file_name());

        for entry in entries {
            let path = entry.path();
            let model_name = path.file_name().unwrap().to_string_lossy().to_string();

            let processor = match ChatTemplateProcessor::from_model_path(&path) {
                Ok(Some(p)) => p,
                Ok(None) => {
                    skipped += 1;
                    continue; // no chat template shipped
                }
                Err(e) => {
                    failures.push((model_name.clone(), "load".into(), format!("{e:#}")));
                    continue;
                }
            };

            models_checked += 1;

            for (scenario_name, messages) in &scenarios {
                match processor.apply(messages, None) {
                    Ok(_) => passed += 1,
                    Err(e) => {
                        let msg = format!("{e:#}");
                        if is_intentional_reject(&msg) {
                            intentional.push((
                                model_name.clone(),
                                (*scenario_name).to_string(),
                                msg,
                            ));
                        } else {
                            failures.push((model_name.clone(), (*scenario_name).to_string(), msg));
                        }
                    }
                }
            }
        }

        eprintln!();
        eprintln!("=== chat template render audit ===");
        eprintln!("models checked:          {models_checked}");
        eprintln!("scenarios passed:        {passed}");
        eprintln!("intentional rejections:  {}", intentional.len());
        eprintln!("skipped (no template):   {skipped}");
        eprintln!("failures:                {}", failures.len());

        if !intentional.is_empty() {
            eprintln!();
            eprintln!("--- intentional template rejections (expected) ---");
            for (model, scenario, err) in &intentional {
                let first_line = err.lines().next().unwrap_or("");
                eprintln!("  {model}::{scenario} — {first_line}");
            }
        }

        if !failures.is_empty() {
            eprintln!();
            eprintln!("--- failures ---");
            for (model, scenario, err) in &failures {
                let first_line = err.lines().next().unwrap_or("");
                eprintln!("  {model}::{scenario} — {first_line}");
            }
            panic!(
                "{} model/scenario combinations failed to render",
                failures.len()
            );
        }
    }

    #[test]
    fn test_apply_raw_with_tools() {
        let template = r#"{% if tools %}[TOOLS]{% endif %}{% for message in messages %}{{ message.role }}: {{ message.content }}
{% endfor %}"#;

        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = serde_json::json!([
            {"role": "user", "content": "hi"}
        ]);

        let tools = vec![Tool {
            tool_type: "function".to_string(),
            function: crate::server::types::request::FunctionDefinition {
                name: "test_fn".to_string(),
                description: None,
                parameters: None,
            },
        }];

        let result = processor.apply_raw(&messages, Some(&tools)).unwrap();
        assert!(result.contains("[TOOLS]"));

        // Without tools
        let result_no_tools = processor.apply_raw(&messages, None).unwrap();
        assert!(!result_no_tools.contains("[TOOLS]"));
    }

    #[test]
    fn test_apply_with_kwargs_exposes_preserve_thinking() {
        // verify that kwargs reach the Jinja template under the
        // provided names. The template branches on preserve_thinking to emit
        // a marker we can assert on.
        let template = r#"{% if preserve_thinking %}[KEEP]{% else %}[STRIP]{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        // preserve_thinking=true
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"preserve_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.contains("[KEEP]"));
        assert!(!out.contains("[STRIP]"));

        // preserve_thinking=false explicitly
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"preserve_thinking": false}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.contains("[STRIP]"));

        // No kwarg: defaults to the template's `preserve_thinking` check
        // (undefined/false → [STRIP]).
        let out = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(out.contains("[STRIP]"));
    }

    #[test]
    fn test_apply_with_kwargs_passes_through_arbitrary_keys() {
        // A future-proof sanity check: a template that references a
        // hypothetical `custom_flag` kwarg must see the value we pass.
        let template = r#"flag={{ custom_flag }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"custom_flag": 42}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.contains("flag=42"));
    }

    // -- enable_thinking default plumbing -----------------------

    #[test]
    fn default_enable_thinking_defaults_to_false_for_back_compat() {
        // Pre- behavior: a freshly constructed processor leaves
        // `enable_thinking` at `false` so callers that never opt in see the
        // historic default.
        let template = r#"{% if enable_thinking %}[THINK]{% else %}[NOTHINK]{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        assert!(!processor.default_enable_thinking());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.contains("[NOTHINK]"),
            "back-compat default must keep enable_thinking=false; got: {out:?}"
        );
    }

    #[test]
    fn set_default_enable_thinking_flips_default_for_thinking_models() {
        // upstream PR #1114: when the tokenizer recognizes a
        // think marker pair, the chat-template default flips to `true`. The
        // request must then render the THINK branch without setting any
        // kwarg.
        let template = r#"{% if enable_thinking %}[THINK]{% else %}[NOTHINK]{% endif %}"#;
        let mut processor = ChatTemplateProcessor::with_template(template.to_string());
        processor.set_default_enable_thinking(true);
        assert!(processor.default_enable_thinking());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.contains("[THINK]"),
            "default_enable_thinking=true must flip the template default; got: {out:?}"
        );
    }

    #[test]
    fn kwargs_enable_thinking_false_overrides_default_true() {
        // Even with the upstream-aligned default of `true`, an explicit
        // kwarg `enable_thinking=false` must win. This is the reverse of
        // `test_apply_with_kwargs_allows_overriding_enable_thinking` and
        // guards the per-request override symmetry.
        let template = r#"{% if enable_thinking %}[THINK]{% else %}[NOTHINK]{% endif %}"#;
        let mut processor = ChatTemplateProcessor::with_template(template.to_string());
        processor.set_default_enable_thinking(true);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": false}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.contains("[NOTHINK]"),
            "explicit kwarg must override the upstream-aligned default; got: {out:?}"
        );
    }

    #[test]
    fn apply_raw_with_kwargs_honours_default_enable_thinking() {
        // The multimodal raw-JSON path (`apply_raw_with_kwargs`) shares the
        // build_template_context plumbing, so the upstream-aligned default
        // must reach it too.
        let template = r#"{% if enable_thinking %}[THINK]{% else %}[NOTHINK]{% endif %}"#;
        let mut processor = ChatTemplateProcessor::with_template(template.to_string());
        processor.set_default_enable_thinking(true);
        let raw = serde_json::json!([{"role": "user", "content": "hi"}]);
        let out = processor
            .apply_raw_with_kwargs(&raw, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.contains("[THINK]"),
            "default must reach raw-JSON rendering path too; got: {out:?}"
        );
    }

    #[test]
    fn test_apply_with_kwargs_allows_overriding_enable_thinking() {
        // enable_thinking defaults to false for backward compat. Confirm
        // kwargs can override that default without a dedicated plumbing
        // path — critical for future `enable_thinking` support.
        let template = r#"{% if enable_thinking %}[THINK]{% else %}[NOTHINK]{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.contains("[THINK]"),
            "enable_thinking kwarg must override default, got: {out:?}"
        );
    }

    #[test]
    fn test_apply_raw_with_kwargs_exposes_preserve_thinking() {
        // Multimodal-path parity: apply_raw_with_kwargs must plumb kwargs too.
        let template = r#"{% if preserve_thinking %}[KEEP]{% else %}[STRIP]{% endif %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = serde_json::json!([{"role": "user", "content": "hi"}]);
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"preserve_thinking": true}"#).unwrap();
        let out = processor
            .apply_raw_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.contains("[KEEP]"));
    }

    #[test]
    fn test_kwargs_cannot_override_reserved_messages_key() {
        // Regression guard: a request-side kwarg `messages` must NOT replace
        // the real conversation. Template echoes content of the first message
        // so we can detect replacement attempts.
        let template = r#"[{{ messages[0].content }}]"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let real_messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "real-user-content".to_string(),
        }];
        let hostile_kwargs = ChatTemplateKwargs::from_json_str(
            r#"{"messages": [{"role": "user", "content": "INJECTED"}]}"#,
        )
        .unwrap();
        let out = processor
            .apply_with_kwargs(&real_messages, None, &hostile_kwargs)
            .expect("render must succeed");
        assert!(
            out.contains("real-user-content"),
            "real messages must survive kwargs overlay; got: {out:?}"
        );
        assert!(
            !out.contains("INJECTED"),
            "kwarg `messages` must NOT replace the real conversation; got: {out:?}"
        );
    }

    #[test]
    fn test_kwargs_cannot_override_reserved_tools_key() {
        // Regression guard: a kwarg `tools` must NOT change the tool set the
        // template iterates over. The template writes `T` per tool so an
        // override from an empty real-tools slice would be detectable.
        let template = r#"{% for t in tools %}T{% endfor %}{% for m in messages %}{{ m.content }}{% endfor %}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        // Request no tools in the real context.
        let hostile_kwargs = ChatTemplateKwargs::from_json_str(
            r#"{"tools": [{"type":"function","function":{"name":"injected","description":null,"parameters":null}}]}"#,
        )
        .unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &hostile_kwargs)
            .expect("render must succeed");
        assert!(
            !out.contains("T"),
            "kwarg `tools` must NOT populate the template tool list; got: {out:?}"
        );
        assert!(out.contains("hi"));
    }

    #[test]
    fn test_kwargs_cannot_flip_reserved_add_generation_prompt() {
        // Regression guard: a kwarg `add_generation_prompt` must NOT override
        // the server-managed value. Template renders a marker only when
        // add_generation_prompt is true.
        let template = r#"{% if add_generation_prompt %}GEN{% else %}NOGEN{% endif %}"#;
        let mut processor = ChatTemplateProcessor::with_template(template.to_string());
        processor.set_add_generation_prompt(false);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let hostile_kwargs =
            ChatTemplateKwargs::from_json_str(r#"{"add_generation_prompt": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &hostile_kwargs)
            .expect("render must succeed");
        assert!(
            out.contains("NOGEN"),
            "kwarg must not flip add_generation_prompt; got: {out:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Security M-1: reserved-key filtering — truncation and aggregation
    // -----------------------------------------------------------------------

    #[test]
    fn truncate_key_for_log_short_key_unchanged() {
        // A key within the 64-char limit must come back unchanged.
        let key = "messages";
        assert_eq!(truncate_key_for_log(key), "messages");
    }

    #[test]
    fn truncate_key_for_log_exactly_64_chars_unchanged() {
        let key: String = "x".repeat(64);
        let out = truncate_key_for_log(&key);
        assert_eq!(out.len(), 64, "exactly-64-char key must not be truncated");
        assert!(
            !out.contains('\u{2026}'),
            "no ellipsis for exactly-64-char key"
        );
    }

    #[test]
    fn truncate_key_for_log_long_key_gets_ellipsis() {
        // A key longer than 64 chars must be truncated and have the ellipsis appended.
        let key: String = "a".repeat(400_000);
        let out = truncate_key_for_log(&key);
        // The result is 64 ASCII chars + 3-byte UTF-8 ellipsis (U+2026).
        assert!(
            out.ends_with('\u{2026}'),
            "truncated key must end with ellipsis"
        );
        // The visible character count is 64 'a's + 1 ellipsis = 65 chars.
        assert_eq!(out.chars().count(), 65);
    }

    #[test]
    fn truncate_key_for_log_multibyte_chars_counted_by_char() {
        // Use CJK characters (3 bytes each in UTF-8) to confirm we count
        // Unicode scalar values, not bytes.
        let key: String = "\u{4e2d}".repeat(65); // 65 Chinese chars
        let out = truncate_key_for_log(&key);
        assert!(out.ends_with('\u{2026}'));
        assert_eq!(out.chars().count(), 65); // 64 CJK + ellipsis
    }

    // -----------------------------------------------------------------------
    // Issue #1175 follow-up: truncate_chars control-character filtering, and
    // the 512-char TemplateRejection message cap it feeds.
    // -----------------------------------------------------------------------

    #[test]
    fn truncate_chars_filters_control_characters() {
        // A caller-supplied value carrying a newline or an ANSI escape must
        // not reach a single-line plaintext log record intact: either can
        // forge a fake log line or rewrite terminal/log-viewer state in
        // `--log-file` output. Each control character becomes one space
        // rather than being dropped, so the visible character count is
        // unchanged.
        let hostile = "line one\nline two\x1b[31mred\x1b[0m\ttabbed";
        let out = truncate_chars(hostile, 1000);
        assert!(!out.contains('\n'), "newline must be filtered: {out:?}");
        assert!(!out.contains('\x1b'), "ESC must be filtered: {out:?}");
        assert!(!out.contains('\t'), "tab must be filtered: {out:?}");
        assert_eq!(out.chars().count(), hostile.chars().count());
    }

    #[test]
    fn template_rejection_message_caps_at_512_chars() {
        // Pin the cap named in `TemplateRejection::MAX_MESSAGE_CHARS`: a
        // message longer than 512 chars must come back truncated with a
        // trailing ellipsis, and never longer than 512 chars plus that
        // ellipsis.
        let long_message: String = "a".repeat(1000);
        let rejection = TemplateRejection::new(&long_message);
        let msg = rejection.message();
        assert_eq!(
            msg.chars().count(),
            513, // 512 chars + 1 ellipsis character
            "message must be capped at 512 chars plus the ellipsis, got: {msg:?}"
        );
        assert!(msg.ends_with('\u{2026}'));
    }

    #[test]
    fn template_rejection_message_multibyte_boundary_does_not_panic() {
        // The 512th character is the first of a run of 3-byte-in-UTF-8 CJK
        // characters, so the byte offset a naive `&s[..512]` slice would cut
        // at (byte 512) falls in the middle of that character's encoding
        // (which starts at byte 511). `chars().take()` makes that panic
        // impossible today, but nothing stops a later refactor to byte
        // slicing from reintroducing it, so this pins the char-counted
        // behavior directly at the boundary that would break first.
        let mut long_message = "x".repeat(511);
        long_message.push_str(&"\u{4e2d}".repeat(200));
        let rejection = TemplateRejection::new(&long_message);
        let msg = rejection.message();
        assert_eq!(
            msg.chars().count(),
            513, // 511 'x' + 1 CJK char = 512, + 1 ellipsis
            "got: {msg:?}"
        );
        assert!(msg.ends_with('\u{2026}'));
    }

    #[test]
    fn template_rejection_message_filters_control_characters() {
        // Fixing `truncate_chars` fixes both of its call sites at once: a
        // rejection message a template interpolates from caller input (e.g.
        // `raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~
        // '...')`) must not carry a raw newline or ANSI escape into the
        // `INFO`-level "Chat template rejected the request" log line or the
        // client-facing 400 body.
        let hostile = "Unexpected reasoning effort evil\nWARN fake log line injected\x1b[0m";
        let rejection = TemplateRejection::new(hostile);
        let msg = rejection.message();
        assert!(!msg.contains('\n'), "newline must be filtered: {msg:?}");
        assert!(!msg.contains('\x1b'), "ESC must be filtered: {msg:?}");
    }

    #[test]
    fn m1_multiple_reserved_key_overrides_all_filtered_correctly() {
        // Supplying kwargs for three reserved keys — `messages`, `tools`, and
        // `add_generation_prompt` — must:
        //   1. Not panic.
        //   2. Still render the real messages unchanged (no injection).
        //   3. The normal kwarg key (`preserve_thinking`) still reaches the template.
        let template =
            r#"{% if preserve_thinking %}KEEP{% else %}STRIP{% endif %}|{{ messages[0].content }}"#;
        let processor = ChatTemplateProcessor::with_template(template.to_string());
        let real_messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "real".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(
            r#"{
                "messages": [{"role":"user","content":"INJECTED"}],
                "tools": [{"type":"function","function":{"name":"bad","description":null,"parameters":null}}],
                "add_generation_prompt": false,
                "preserve_thinking": true
            }"#,
        )
        .unwrap();
        let out = processor
            .apply_with_kwargs(&real_messages, None, &kwargs)
            .expect("render must succeed despite reserved-key kwargs");

        // Reserved keys must be silently dropped.
        assert!(out.contains("real"), "real message content must survive");
        assert!(
            !out.contains("INJECTED"),
            "injected messages must be blocked"
        );
        // Non-reserved kwarg must still reach the template.
        assert!(
            out.contains("KEEP"),
            "preserve_thinking=true must reach template"
        );
    }

    #[test]
    fn minicpm_ocr_uses_its_non_thinking_default() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"minicpm_ocr"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{% if enable_thinking %}<think>{% else %}<think>\n\n</think>\n\n{% endif %}",
        )
        .unwrap();
        let processor = ChatTemplateProcessor::from_model_path(dir.path())
            .unwrap()
            .unwrap();
        assert!(processor.wants_thinking_default_off());
    }

    // ----- Gemma 4 enable_thinking priming fix -----
    //
    // These tests cover issue #686: the Gemma 4 thinking-channel template must
    // render EXACTLY what transformers/jinja2 renders for each `enable_thinking`
    // value. The default (and `enable_thinking=false`) render a CLOSED
    // `<|channel>thought\n<channel|>` scaffold (the model answers directly);
    // `enable_thinking=true` renders a bare `<|turn>model\n`. The pre-#686 code
    // forced the thinking default on for this family AND appended an OPEN
    // `<|channel>thought\n` marker, which drove the model into an open reasoning
    // channel that greedy-decoded to `<pad>` spam.

    /// Minimal Gemma-4-shaped template that reproduces the generation-prompt
    /// block: opens `<|turn>model\n` and emits the CLOSED
    /// `<|channel>thought\n<channel|>` scaffold behind `not enable_thinking`.
    /// Mirrors the upstream template's explicit `\n` literals inside
    /// whitespace-stripped blocks.
    const GEMMA4_LIKE_TEMPLATE: &str = "{{- bos_token -}}<|turn>user\n\
        {{- messages[0].content -}}<turn|>\n\
        {{- '<|turn>model\\n' -}}\
        {%- if not enable_thinking | default(false) -%}\
        {{- '<|channel>thought\\n<channel|>' -}}\
        {%- endif -%}";

    #[test]
    fn is_gemma4_thinking_channel_template_detects_gemma4_shape() {
        let gemma4 = ChatTemplateProcessor::with_template(GEMMA4_LIKE_TEMPLATE.to_string());
        assert!(gemma4.is_gemma4_thinking_channel_template());
        assert!(gemma4.wants_thinking_default_off());

        // Plain default (no channel marker) must NOT trigger, guarding against
        // false positives on non-Gemma templates such as Qwen3's <think> path.
        let plain = ChatTemplateProcessor::default();
        assert!(!plain.is_gemma4_thinking_channel_template());
        assert!(!plain.wants_thinking_default_off());

        // A template with `<|channel>` but no `not enable_thinking` guard
        // (hypothetical unconditional priming) must also not trigger.
        let unconditional = r#"<|turn>model
<|channel>thought
<channel|>"#;
        let p = ChatTemplateProcessor::with_template(unconditional.to_string());
        assert!(!p.is_gemma4_thinking_channel_template());
    }

    #[test]
    fn gemma4_default_renders_closed_thinking_channel() {
        // Issue #686: the interactive default (no enable_thinking kwarg) must
        // end with the CLOSED scaffold so the model answers directly. This is
        // the exact ending transformers renders for `apply_chat_template` with
        // no `enable_thinking`, and the pad-collapse repro when it is missing.
        let gemma4 = ChatTemplateProcessor::with_template(GEMMA4_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = gemma4.apply(&messages, None).unwrap();
        assert!(
            out.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
            "default must end with the CLOSED thinking-channel scaffold; got: {out:?}"
        );
    }

    #[test]
    fn gemma4_generation_prompt_matches_transformers_for_all_thinking_values() {
        let gemma4 = ChatTemplateProcessor::with_template(GEMMA4_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        // enable_thinking=false: CLOSED scaffold (direct answer).
        let closed = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": false}"#).unwrap();
        let rendered_closed = gemma4.apply_with_kwargs(&messages, None, &closed).unwrap();
        assert!(
            rendered_closed.ends_with("<|turn>model\n<|channel>thought\n<channel|>"),
            "enable_thinking=false must end with the CLOSED scaffold; got: {rendered_closed:?}"
        );

        // enable_thinking=true: BARE `<|turn>model\n` so the model opens its
        // own channel. No OPEN `<|channel>thought\n` is appended (matches
        // transformers; the pre-#686 patch is removed).
        let open = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let rendered_open = gemma4.apply_with_kwargs(&messages, None, &open).unwrap();
        assert!(
            rendered_open.ends_with("<|turn>model\n"),
            "enable_thinking=true must end with the bare model turn; got: {rendered_open:?}"
        );
        assert!(
            !rendered_open.contains("<|channel>thought"),
            "enable_thinking=true must NOT emit any thinking channel; got: {rendered_open:?}"
        );
    }

    #[test]
    fn gemma4_default_enable_thinking_true_still_renders_bare_no_patch() {
        // Even if a caller forces default_enable_thinking=true, the render must
        // faithfully follow the template (bare `<|turn>model\n`) with NO
        // post-render open-channel append. `wants_thinking_default_off` is the
        // guard the generate/startup paths use so they never force this on for
        // the Gemma-4 family in the first place.
        let mut gemma4 = ChatTemplateProcessor::with_template(GEMMA4_LIKE_TEMPLATE.to_string());
        gemma4.set_default_enable_thinking(true);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = gemma4
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.ends_with("<|turn>model\n"),
            "forced default_enable_thinking=true must still render bare; got: {out:?}"
        );
        assert!(
            !out.contains("<|channel>thought"),
            "no post-render open-channel priming may be appended; got: {out:?}"
        );
    }

    #[test]
    fn non_gemma_thinking_templates_are_unaffected() {
        // Qwen3-shaped template uses <think> / </think>, not <|channel>, so it
        // must never be detected as the Gemma-4 family and `enable_thinking=true`
        // flows through untouched.
        let qwen = r#"{% if enable_thinking %}<think>
{% endif %}{{ messages[0].content }}"#;
        let processor = ChatTemplateProcessor::with_template(qwen.to_string());
        assert!(!processor.wants_thinking_default_off());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.starts_with("<think>"));
        assert!(!out.contains("<|channel>thought"));
    }

    // ----- DeepSeek-V3.2 bare `thinking` alias (issue #512) -----
    //
    // The upstream `deepseek_v32` chat template gates its `<think>` block on
    // a bare `thinking` boolean rather than the conventional `enable_thinking`
    // kwarg mlxcel forwards by default, so without this alias toggling
    // reasoning has no effect on that template family. This trimmed template
    // reproduces the relevant idiom from the real
    // `deepseek-ai/DeepSeek-V3.2-Exp` chat_template.jinja: the "is this
    // variable even defined" default-setting guard, and the final
    // generation-prompt branch that opens/closes the think block.

    const DEEPSEEK_V32_LIKE_TEMPLATE: &str = r#"{% if not thinking is defined %}{% set thinking = false %}{% endif %}{% for m in messages %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}{% if not thinking %}</think>{% else %}<think>{% endif %}{% endif %}"#;

    #[test]
    fn wants_bare_thinking_alias_detects_deepseek_v32_shape() {
        let dsv32 = ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        assert!(dsv32.wants_bare_thinking_alias());

        // GLM-5.2's `glm_moe_dsa` template already reads the conventional
        // `enable_thinking` kwarg directly (`enable_thinking is not defined`)
        // — it must NOT be mistaken for the bare-`thinking` shape.
        let glm5 = r#"{%- if (enable_thinking is not defined or enable_thinking) -%}THINK{%- endif -%}{{ messages[0].content }}"#;
        let glm5_processor = ChatTemplateProcessor::with_template(glm5.to_string());
        assert!(!glm5_processor.wants_bare_thinking_alias());

        // Plain default / Qwen3-style `enable_thinking` templates must not
        // trigger either — no behavior change for other model families.
        let plain = ChatTemplateProcessor::default();
        assert!(!plain.wants_bare_thinking_alias());

        let qwen = r#"{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}"#;
        let qwen_processor = ChatTemplateProcessor::with_template(qwen.to_string());
        assert!(!qwen_processor.wants_bare_thinking_alias());
    }

    #[test]
    fn bare_thinking_alias_mirrors_enable_thinking_true() {
        let processor =
            ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.ends_with("<think>"),
            "enable_thinking=true must alias to thinking=true; got: {out:?}"
        );
    }

    #[test]
    fn bare_thinking_alias_mirrors_enable_thinking_false() {
        let processor =
            ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": false}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.ends_with("</think>"),
            "enable_thinking=false must alias to thinking=false; got: {out:?}"
        );
    }

    #[test]
    fn bare_thinking_alias_honours_default_enable_thinking_when_kwarg_absent() {
        // upstream PR #1114: a thinking model with no request-side kwarg
        // still resolves `enable_thinking` from the tokenizer-derived
        // default, and that resolved value must reach the bare-`thinking`
        // alias too.
        let mut processor =
            ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        processor.set_default_enable_thinking(true);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.ends_with("<think>"),
            "default_enable_thinking=true must flip the bare thinking alias too; got: {out:?}"
        );
    }

    #[test]
    fn explicit_thinking_kwarg_overrides_derived_alias() {
        // An operator/template-author who already knows to send the real
        // `thinking` key must be able to override the derived alias.
        let processor =
            ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs =
            ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true, "thinking": false}"#)
                .unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.ends_with("</think>"),
            "explicit thinking kwarg must win over the derived alias; got: {out:?}"
        );
    }

    #[test]
    fn bare_thinking_alias_reaches_apply_raw_with_kwargs_too() {
        // Multimodal-path parity: apply_raw_with_kwargs shares
        // build_template_context, so the alias must reach it as well.
        let processor =
            ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        let raw = serde_json::json!([{"role": "user", "content": "hi"}]);
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_raw_with_kwargs(&raw, None, &kwargs)
            .unwrap();
        assert!(
            out.ends_with("<think>"),
            "apply_raw_with_kwargs must also receive the bare thinking alias; got: {out:?}"
        );
    }

    #[test]
    fn bare_thinking_alias_is_noop_for_other_model_families() {
        // Regression guard for "no behavior change for non-DeepSeek-V3.2
        // models": a Qwen3-shaped template reading the conventional
        // `enable_thinking` kwarg must render identically whether or not
        // this alias mechanism exists, and never see a `thinking` variable
        // materialize in its context.
        let qwen = r#"{% if thinking is defined %}HAS_BARE_THINKING{% elif enable_thinking %}<think>{% else %}<no_think>{% endif %}{{ messages[0].content }}"#;
        let processor = ChatTemplateProcessor::with_template(qwen.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.starts_with("<think>"));
        assert!(!out.contains("HAS_BARE_THINKING"));
    }

    // ----- `thinking_mode` string-variable alias (issue #775) -----
    //
    // Some chat templates gate reasoning on a `thinking_mode` STRING variable
    // rather than the boolean `enable_thinking` mlxcel forwards by default. As
    // with the bare `thinking` alias above, without this mechanism such
    // templates silently take their non-thinking branch regardless of what
    // the caller asked for.

    /// Gates its output on `thinking_mode == "enabled"`, defaulting safely
    /// when the variable is undefined (as a real-world template would).
    const THINKING_MODE_LIKE_TEMPLATE: &str = r#"{% if thinking_mode is defined and thinking_mode == "enabled" %}<think>{% else %}<no_think>{% endif %}{{ messages[0].content }}"#;

    /// Reports whether `thinking_mode` was defined at all (and its value),
    /// so tests can distinguish "nothing injected" from "injected as some
    /// falsy/other value".
    const THINKING_MODE_PRESENCE_TEMPLATE: &str = r#"{% if thinking_mode is defined %}DEFINED:{{ thinking_mode }}{% else %}UNDEFINED{% endif %}{{ messages[0].content }}"#;

    #[test]
    fn wants_thinking_mode_alias_detects_identifier() {
        let tm = ChatTemplateProcessor::with_template(THINKING_MODE_LIKE_TEMPLATE.to_string());
        assert!(tm.wants_thinking_mode_alias());

        // Templates that never reference the identifier must not trigger.
        let plain = ChatTemplateProcessor::default();
        assert!(!plain.wants_thinking_mode_alias());

        let qwen = r#"{% if enable_thinking %}<think>{% endif %}{{ messages[0].content }}"#;
        let qwen_processor = ChatTemplateProcessor::with_template(qwen.to_string());
        assert!(!qwen_processor.wants_thinking_mode_alias());

        let dsv32 = ChatTemplateProcessor::with_template(DEEPSEEK_V32_LIKE_TEMPLATE.to_string());
        assert!(!dsv32.wants_thinking_mode_alias());
    }

    /// The real DeepSeek-V4-flash gate, verbatim in shape: alias the variable
    /// through `default()`, then compare the alias against `'thinking'`.
    /// `THINKING_MODE_LIKE_TEMPLATE` above compares `thinking_mode` directly
    /// against `"enabled"`, which is the convention #811 was written for, so
    /// it cannot see this one.
    const DEEPSEEK_V4_LIKE_TEMPLATE: &str = r#"{%- set mode = thinking_mode|default('chat') -%}{%- if mode == 'thinking' -%}<think>{%- else -%}</think>{%- endif -%}{{ messages[0].content }}"#;

    /// The same check against the checkpoint's own `chat_template.jinja`
    /// rather than a reduction of it, so the inline shape above cannot quietly
    /// drift from the file it stands in for. Skips when the checkpoint is
    /// absent.
    #[test]
    fn issue_819_real_checkpoint_template_opens_the_thinking_branch() {
        let path = std::path::Path::new("models/deepseek-v4-flash-4bit/chat_template.jinja");
        let Ok(template) = std::fs::read_to_string(path) else {
            eprintln!("Skipping: {} not present", path.display());
            return;
        };
        let processor = ChatTemplateProcessor::with_template(template);
        assert!(processor.wants_thinking_mode_alias());

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let enabled = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        let explicit =
            ChatTemplateKwargs::from_json_str(r#"{"thinking_mode": "thinking"}"#).unwrap();
        let thinking = processor
            .apply_with_kwargs(&messages, None, &explicit)
            .unwrap();
        eprintln!("[819] enable_thinking=true tail: {:?}", tail(&enabled));
        eprintln!("[819] thinking_mode=thinking tail: {:?}", tail(&thinking));

        assert!(
            enabled.ends_with("<think>"),
            "real template with enable_thinking=true must open the thinking \
             branch (issue #819); got tail {:?}",
            tail(&enabled)
        );
        assert!(
            thinking.ends_with("<think>"),
            "an explicit thinking_mode=thinking must also open it; got tail {:?}",
            tail(&thinking)
        );
        assert_eq!(
            enabled, thinking,
            "the derived sentinel must reach the same render as the explicit \
             workaround callers use today"
        );
    }

    fn tail(s: &str) -> String {
        s.chars()
            .rev()
            .take(24)
            .collect::<String>()
            .chars()
            .rev()
            .collect()
    }

    /// The derivation must be conservative: anything it cannot read
    /// unambiguously falls back to `"enabled"`, so every template that worked
    /// before #819 keeps working. Guessing would be worse than the bug it
    /// replaces, because a wrong sentinel is silent.
    #[test]
    fn thinking_mode_sentinel_falls_back_when_the_gate_is_not_readable() {
        let sentinel =
            |t: &str| ChatTemplateProcessor::with_template(t.to_string()).thinking_mode_sentinel();

        // No mention of the variable: no injection at all.
        assert_eq!(sentinel(r#"{{ messages[0].content }}"#), None);

        // Mentioned but never compared: nothing to derive.
        assert_eq!(
            sentinel(r#"{{ thinking_mode }}{{ messages[0].content }}"#).as_deref(),
            Some("enabled")
        );

        // Two different gate literals: ambiguous, so do not guess.
        assert_eq!(
            sentinel(
                r#"{% if thinking_mode == 'deep' %}a{% elif thinking_mode == 'light' %}b{% endif %}"#
            )
            .as_deref(),
            Some("enabled")
        );

        // The #811 convention is untouched.
        assert_eq!(
            sentinel(THINKING_MODE_LIKE_TEMPLATE).as_deref(),
            Some("enabled")
        );

        // The same literal compared twice is still unambiguous, which is the
        // real DeepSeek-V4 shape (it gates on 'thinking' in two places).
        assert_eq!(
            sentinel(
                r#"{%- set m = thinking_mode|default('chat') -%}{% if m == 'thinking' %}a{% endif %}{% if m == 'thinking' %}b{% endif %}"#
            )
            .as_deref(),
            Some("thinking")
        );

        // Reversed comparison order.
        assert_eq!(
            sentinel(r#"{% if 'thinking' == thinking_mode %}a{% endif %}"#).as_deref(),
            Some("thinking")
        );

        // A longer identifier that merely ends in the variable's name must not
        // be mistaken for it.
        assert_eq!(
            sentinel(r#"{{ thinking_mode }}{% if my_thinking_mode == 'x' %}a{% endif %}"#)
                .as_deref(),
            Some("enabled")
        );

        // The default() argument is the OFF value and must never be chosen;
        // injecting it would be worse than injecting nothing.
        assert_eq!(
            sentinel(r#"{%- set m = thinking_mode|default('chat') -%}{% if m == 'thinking' %}a{% endif %}"#)
                .as_deref(),
            Some("thinking")
        );
    }

    /// #811's precedence rules survive the change: an explicit kwarg still
    /// wins over the derived sentinel, and nothing is injected when thinking
    /// is off.
    #[test]
    fn derived_sentinel_keeps_811_precedence() {
        let processor = ChatTemplateProcessor::with_template(DEEPSEEK_V4_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        // Explicit kwarg wins, even one the template does not recognise.
        let kwargs = ChatTemplateKwargs::from_json_str(
            r#"{"enable_thinking": true, "thinking_mode": "chat"}"#,
        )
        .unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("</think>"),
            "an explicit thinking_mode must override the derived one; got: {out:?}"
        );

        // Thinking off: inject nothing, let the template default itself.
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": false}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("</think>"),
            "thinking disabled must render the non-thinking branch; got: {out:?}"
        );
    }

    /// Issue #819: the sentinel is derived from the template, so the
    /// DeepSeek-V4 gate opens. Before the fix this rendered the non-thinking
    /// branch with no error, which is why the bug survived: a caller who asked
    /// for reasoning simply got a normal completion.
    #[test]
    fn issue_819_deepseek_v4_gate_opens_from_a_derived_sentinel() {
        let processor = ChatTemplateProcessor::with_template(DEEPSEEK_V4_LIKE_TEMPLATE.to_string());
        assert!(
            processor.wants_thinking_mode_alias(),
            "the template references thinking_mode, so the alias must engage"
        );

        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();

        assert_eq!(
            processor.thinking_mode_sentinel().as_deref(),
            Some("thinking"),
            "the sentinel must come from the template's own gate, not the \
             hardcoded \"enabled\""
        );
        assert!(
            out.starts_with("<think>"),
            "enable_thinking=true must open the thinking branch; got: {out:?}"
        );

        // The documented workaround, and the behaviour a fix must produce.
        let explicit =
            ChatTemplateKwargs::from_json_str(r#"{"thinking_mode": "thinking"}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &explicit)
            .unwrap();
        assert!(
            out.starts_with("<think>"),
            "an explicit thinking_mode=thinking must open the thinking branch; got: {out:?}"
        );
    }

    #[test]
    fn thinking_mode_alias_injects_enabled_when_thinking_enabled() {
        let processor =
            ChatTemplateProcessor::with_template(THINKING_MODE_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("<think>"),
            "enable_thinking=true must inject thinking_mode=\"enabled\"; got: {out:?}"
        );
    }

    #[test]
    fn thinking_mode_alias_injects_nothing_when_thinking_disabled() {
        let processor =
            ChatTemplateProcessor::with_template(THINKING_MODE_PRESENCE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];

        // Explicit enable_thinking=false.
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": false}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("UNDEFINED"),
            "thinking disabled must inject nothing, not even a falsy value; got: {out:?}"
        );

        // No kwarg at all — default_enable_thinking defaults to false.
        let out_default = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out_default.starts_with("UNDEFINED"),
            "thinking disabled by default must inject nothing; got: {out_default:?}"
        );
    }

    #[test]
    fn thinking_mode_alias_honours_default_enable_thinking_when_kwarg_absent() {
        // Mirrors bare_thinking_alias_honours_default_enable_thinking_when_kwarg_absent:
        // a thinking model with no request-side kwarg still resolves
        // enable_thinking from the tokenizer-derived default, and that
        // resolved value must reach the thinking_mode alias too.
        let mut processor =
            ChatTemplateProcessor::with_template(THINKING_MODE_LIKE_TEMPLATE.to_string());
        processor.set_default_enable_thinking(true);
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let out = processor
            .apply_with_kwargs(&messages, None, &ChatTemplateKwargs::new())
            .unwrap();
        assert!(
            out.starts_with("<think>"),
            "default_enable_thinking=true must flip the thinking_mode alias too; got: {out:?}"
        );
    }

    #[test]
    fn explicit_thinking_mode_kwarg_overrides_derived_alias() {
        // A client that already knows to send thinking_mode directly must be
        // able to override the derived alias, even when thinking is enabled.
        let processor =
            ChatTemplateProcessor::with_template(THINKING_MODE_LIKE_TEMPLATE.to_string());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(
            r#"{"enable_thinking": true, "thinking_mode": "disabled"}"#,
        )
        .unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("<no_think>"),
            "client-supplied thinking_mode kwarg must win over the derived alias; got: {out:?}"
        );
    }

    #[test]
    fn thinking_mode_alias_reaches_apply_raw_with_kwargs_too() {
        // Multimodal-path parity: apply_raw_with_kwargs shares
        // build_template_context, so the alias must reach it as well.
        let processor =
            ChatTemplateProcessor::with_template(THINKING_MODE_LIKE_TEMPLATE.to_string());
        let raw = serde_json::json!([{"role": "user", "content": "hi"}]);
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_raw_with_kwargs(&raw, None, &kwargs)
            .unwrap();
        assert!(
            out.starts_with("<think>"),
            "apply_raw_with_kwargs must also receive the thinking_mode alias; got: {out:?}"
        );
    }

    #[test]
    fn thinking_mode_alias_is_noop_for_other_model_families() {
        // Regression guard: a template that never references thinking_mode
        // must render identically whether or not this alias mechanism
        // exists.
        let qwen = r#"{% if enable_thinking %}<think>{% else %}<no_think>{% endif %}{{ messages[0].content }}"#;
        let processor = ChatTemplateProcessor::with_template(qwen.to_string());
        assert!(!processor.wants_thinking_mode_alias());
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let kwargs = ChatTemplateKwargs::from_json_str(r#"{"enable_thinking": true}"#).unwrap();
        let out = processor
            .apply_with_kwargs(&messages, None, &kwargs)
            .unwrap();
        assert!(out.starts_with("<think>"));
    }

    /// `strftime_now` honours its format argument on the real render path
    /// (it used to return `%d %b %Y` whatever the template asked for).
    #[test]
    fn strftime_now_renders_the_requested_format() {
        let messages = vec![ChatMessage {
            role: "user".to_string(),
            content: "hi".to_string(),
        }];
        let render = |template: &str| {
            ChatTemplateProcessor::with_template(template.to_string())
                .apply(&messages, None)
                .unwrap()
        };

        let iso = render(r#"{{ strftime_now("%Y-%m-%d") }}"#);
        let b = iso.as_bytes();
        assert!(
            iso.len() == 10
                && b[4] == b'-'
                && b[7] == b'-'
                && b.iter()
                    .enumerate()
                    .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit()),
            "expected YYYY-MM-DD, got {iso:?}"
        );
        // A malformed directive renders instead of failing the request.
        assert_eq!(render(r#"{{ strftime_now("%J") }}"#), "%J");
    }
}

#[cfg(test)]
#[path = "chat_template_text_wrap_tests.rs"]
mod text_wrap_tests;

#[cfg(test)]
#[path = "chat_template_thinking_alias_tests.rs"]
mod thinking_alias_tests;
