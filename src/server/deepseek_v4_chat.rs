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
//
// The prompt format rendered here is derived from `encoding/encoding_dsv4.py`
// in deepseek-ai/DeepSeek-V4-Flash-0731
// (https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731/blob/main/encoding/encoding_dsv4.py),
// Copyright (c) 2023 DeepSeek, licensed under the MIT License; see NOTICE. The
// request-side normalization follows `encode_deepseek_v4_prompt` in
// Blaizzy/mlx-vlm `mlx_vlm/models/deepseek_v4/processing_deepseek_v4.py`.

//! Native DeepSeek-V4 prompt encoder (#3205).
//!
//! DeepSeek ships the DeepSeek-V4 chat format as Python code, not as a Jinja
//! template: the checkpoint's `chat_template.jinja` never reads `tools`,
//! `tool_calls`, `role == "tool"` or `reasoning_effort`, so rendering through
//! it tells the model no tool exists, drops tool history, and renders every
//! effort level alike. This module is a text-only Rust port of the reference
//! `encode_messages` and its helpers (`render_message`, `render_tools`,
//! `tools_from_openai_format`, `tool_calls_from_openai_format`,
//! `encode_arguments_to_dsml`, `merge_tool_messages`,
//! `sort_tool_results_by_call_order`, `find_last_user_index`,
//! `_drop_thinking_messages`), behind the same normalization mlx-vlm's
//! `encode_deepseek_v4_prompt` applies to an OpenAI request.
//!
//! Not ported, because no OpenAI-shaped request can reach them: the
//! `developer` and `latest_reminder` roles (mlxcel's [`Role`] has neither), the
//! quick-instruction `task` tokens (`<｜action｜>`, `<｜query｜>`, ...), the
//! `wo_eos` flag, a per-message `response_format`, and the `context` /
//! `add_default_bos_token` arguments (mlxcel always renders a whole
//! conversation, so the BOS is always emitted). The decoding half
//! (`parse_message_from_completion_text`) is the `deepseek_v4` tool-call
//! format in `tool_calls::deepseek_v4`.
//!
//! The renderer produces text. Its token ids are the text encoded the way the
//! Jinja path encodes a rendered prompt ([`tokenize_prompt_for_generation`]:
//! special-token spellings recognized, no second BOS because the prompt
//! already starts with `<｜begin▁of▁sentence｜>`), which is also how mlx-vlm
//! encodes the reference's output (`tokenizer.encode(prompt,
//! add_special_tokens=False)`).
//!
//! [`tokenize_prompt_for_generation`]: crate::server::model_provider::tokenize_prompt_for_generation
//!
//! Used by: `server::chat_request` (every chat route, `/apply-template`,
//! `/chat/completions/input_tokens`, `mlxcel run` / `mlxcel chat` through the
//! in-process server).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::tokenizer::MlxcelTokenizer;

use super::chat_template_json::python_json_dumps;
use super::types::Role;
use super::types::request::{ContentPart, Message, MessageContent, Tool};

// ============================================================
// Special tokens (encoding_dsv4.py)
// ============================================================

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
/// `｜` is U+FF5C FULLWIDTH VERTICAL LINE, not ASCII `|`.
pub const DSML_TOKEN: &str = "｜DSML｜";
pub const USER_SP_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_SP_TOKEN: &str = "<｜Assistant｜>";

// ============================================================
// Templates (encoding_dsv4.py), verbatim
// ============================================================

const TOOL_CALL_TEMPLATE: &str =
    "<{dsml_token}invoke name=\"{name}\">\n{arguments}\n</{dsml_token}invoke>";
const TOOL_CALLS_TEMPLATE: &str =
    "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>";
const TOOL_CALLS_BLOCK_NAME: &str = "tool_calls";
const TOOL_OUTPUT_TEMPLATE: &str = "<tool_result>{content}</tool_result>";
const P_DSML_TEMPLATE: &str =
    "<{dsml_token}parameter name=\"{key}\" string=\"{is_str}\">{value}</{dsml_token}parameter>";

/// `REASONING_EFFORT_PROMPTS["high"]`, prepended at message index 0 in
/// thinking mode.
const REASONING_EFFORT_HIGH: &str = "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n\
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\n\
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

/// `REASONING_EFFORT_PROMPTS["max"]`. The U+2014 EM DASH is part of the
/// trained prompt; keep it.
const REASONING_EFFORT_MAX: &str = "Reasoning Effort: Beyond maximum \u{2014} exhaustive, relentless, and uncompromising.\n\
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.\n\
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.\n\n";

/// The three levels the reference defines, in its own order. `low` is the
/// default and adds nothing.
pub const REASONING_EFFORT_LEVELS: [&str; 3] = ["low", "high", "max"];

const TOOLS_TEMPLATE: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}tool_calls>" block like the following:

<{dsml_token}tool_calls>
<{dsml_token}invoke name="$TOOL_NAME">
<{dsml_token}parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}parameter>
...
</{dsml_token}invoke>
<{dsml_token}invoke name="$TOOL_NAME2">
...
</{dsml_token}invoke>
</{dsml_token}tool_calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"#;

/// Map a portable OpenAI-style `reasoning_effort` onto the three levels
/// DeepSeek-V4 defines, or `None` when the name is not one of them.
///
/// The table is `REASONING_EFFORT_LEVELS` in mlx-vlm's
/// `processing_deepseek_v4.py`, which also lower-cases the request value:
/// `minimal` / `low` are `low`, `medium` / `high` are `high`, `xhigh` / `max`
/// are `max`. `none` is not a level: it means "thinking off" and is handled by
/// the caller before this map is consulted.
///
/// Used by: chat_request
pub fn map_portable_reasoning_effort(effort: &str) -> Option<&'static str> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => Some("low"),
        "medium" | "high" => Some("high"),
        "xhigh" | "max" => Some("max"),
        _ => None,
    }
}

/// Everything the renderer takes besides the messages and the tool list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsV4RenderOptions {
    /// Keep the trailing `<｜Assistant｜><think>` / `<｜Assistant｜></think>`
    /// generation prompt. `false` strips it, as `encode_deepseek_v4_prompt`
    /// does, which is the history form the prompt cache keys on.
    pub add_generation_prompt: bool,
    /// `thinking_mode="thinking"` when true, `"chat"` otherwise.
    pub thinking: bool,
    /// One of [`REASONING_EFFORT_LEVELS`], or `None` for the default `low`.
    /// Only rendered in thinking mode.
    pub reasoning_effort: Option<&'static str>,
}

/// A rendered DeepSeek-V4 prompt: the text and its token ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub text: String,
    pub ids: Vec<i32>,
}

/// The native DeepSeek-V4 renderer, bound to one loaded tokenizer.
pub struct DeepSeekV4Renderer {
    tokenizer: Arc<MlxcelTokenizer>,
}

impl std::fmt::Debug for DeepSeekV4Renderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeekV4Renderer").finish_non_exhaustive()
    }
}

impl DeepSeekV4Renderer {
    pub fn new(tokenizer: Arc<MlxcelTokenizer>) -> Self {
        Self { tokenizer }
    }

    /// The tokenizer the prompt is encoded with.
    pub fn tokenizer(&self) -> &Arc<MlxcelTokenizer> {
        &self.tokenizer
    }

    /// Render one conversation and encode it.
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Tool]>,
        opts: &DsV4RenderOptions,
    ) -> Result<RenderedPrompt> {
        let text = encode_prompt_text(messages, tools, opts)?;
        let ids =
            crate::server::model_provider::tokenize_prompt_for_generation(&self.tokenizer, &text)?;
        Ok(RenderedPrompt { text, ids })
    }
}

// ============================================================
// Normalized message model
// ============================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DsRole {
    System,
    User,
    Assistant,
}

#[derive(Debug, Clone)]
enum Block {
    Text(String),
    ToolResult {
        tool_use_id: String,
        content: String,
    },
}

#[derive(Debug, Clone)]
struct DsToolCall {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Clone)]
struct DsMessage {
    role: DsRole,
    /// System and assistant text. Users render from `blocks`.
    content: String,
    reasoning: Option<String>,
    tool_calls: Vec<DsToolCall>,
    /// `content_blocks` of a (merged) user message.
    blocks: Vec<Block>,
    /// The `## Tools` section, on the leading system message only.
    has_tools: bool,
}

impl DsMessage {
    fn new(role: DsRole, content: String) -> Self {
        Self {
            role,
            content,
            reasoning: None,
            tool_calls: Vec::new(),
            blocks: Vec::new(),
            has_tools: false,
        }
    }
}

/// Flatten a message's content to text, as mlx-vlm's `_content_to_text` does
/// for text parts (joined with no separator). The mlxcel DeepSeek-V4 port is
/// text-only, so a media part is refused rather than silently dropped.
fn content_text(content: &MessageContent, index: usize) -> Result<String> {
    if let MessageContent::Parts(parts) = content {
        for part in parts {
            let kind = match part {
                ContentPart::Text { .. } => continue,
                ContentPart::ImageUrl { .. } => "image_url",
                ContentPart::VideoUrl { .. } => "video_url",
                ContentPart::InputAudio { .. } => "input_audio",
                ContentPart::AudioUrl { .. } => "audio_url",
            };
            bail!(
                "DeepSeek-V4 chat rendering is text-only: message {index} carries a {kind} \
                 content part"
            );
        }
    }
    Ok(content.text())
}

/// `encode_deepseek_v4_prompt`'s preparation plus `merge_tool_messages`.
///
/// Tools are attached to the leading system message, synthesized with empty
/// content when the request has none. Every `user` and `tool` message becomes
/// a user message with content blocks, and a run of them merges into one:
/// a tool result appends a `tool_result` block to a preceding user message,
/// and a user message appends a text block to one.
fn normalize(messages: &[Message], tools: Option<&[Tool]>) -> Result<Vec<DsMessage>> {
    let mut merged: Vec<DsMessage> = Vec::with_capacity(messages.len() + 1);
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    if has_tools && messages.first().map(|m| &m.role) != Some(&Role::System) {
        let mut system = DsMessage::new(DsRole::System, String::new());
        system.has_tools = true;
        merged.push(system);
    }
    for (index, message) in messages.iter().enumerate() {
        let text = content_text(&message.content, index)?;
        match message.role {
            Role::System => {
                let mut system = DsMessage::new(DsRole::System, text);
                system.has_tools = has_tools && index == 0;
                merged.push(system);
            }
            Role::Assistant => {
                let mut assistant = DsMessage::new(DsRole::Assistant, text);
                assistant.reasoning = message.reasoning.clone();
                assistant.tool_calls = message
                    .tool_calls
                    .iter()
                    .flatten()
                    .map(|call| DsToolCall {
                        id: call.id.clone(),
                        name: call.function.name.clone(),
                        arguments: call.function.arguments.clone(),
                    })
                    .collect();
                merged.push(assistant);
            }
            Role::User | Role::Tool => {
                let block = if message.role == Role::Tool {
                    Block::ToolResult {
                        tool_use_id: message.tool_call_id.clone().unwrap_or_default(),
                        content: text,
                    }
                } else {
                    Block::Text(text)
                };
                match merged.last_mut() {
                    Some(last) if last.role == DsRole::User => last.blocks.push(block),
                    _ => {
                        let mut user = DsMessage::new(DsRole::User, String::new());
                        user.blocks.push(block);
                        merged.push(user);
                    }
                }
            }
        }
    }
    Ok(merged)
}

/// `sort_tool_results_by_call_order`: within each user message, the tool
/// results are reordered to follow the `tool_calls` order of the most recent
/// assistant message that made calls. A result whose id is not among those
/// calls sorts as position 0; the sort is stable, like Python's `sorted`.
fn sort_tool_results_by_call_order(messages: &mut [DsMessage]) {
    // A map rather than a list scan: both the call count and the result count
    // come from the request, so the lookup must not be linear in either.
    let mut order: HashMap<String, usize> = HashMap::new();
    for message in messages.iter_mut() {
        match message.role {
            DsRole::Assistant if !message.tool_calls.is_empty() => {
                order.clear();
                for (position, call) in message.tool_calls.iter().enumerate() {
                    if !call.id.is_empty() {
                        // A later duplicate id overwrites, as the reference's dict does.
                        order.insert(call.id.clone(), position);
                    }
                }
            }
            DsRole::User => {
                let results = message
                    .blocks
                    .iter()
                    .filter(|b| matches!(b, Block::ToolResult { .. }))
                    .count();
                if results < 2 || order.is_empty() {
                    continue;
                }
                let rank = |block: &Block| match block {
                    Block::ToolResult { tool_use_id, .. } => {
                        order.get(tool_use_id).copied().unwrap_or(0)
                    }
                    Block::Text(_) => 0,
                };
                let mut sorted: Vec<Block> = message
                    .blocks
                    .iter()
                    .filter(|b| matches!(b, Block::ToolResult { .. }))
                    .cloned()
                    .collect();
                sorted.sort_by_key(rank);
                let mut sorted = sorted.into_iter();
                for block in &mut message.blocks {
                    if matches!(block, Block::ToolResult { .. })
                        && let Some(next) = sorted.next()
                    {
                        *block = next;
                    }
                }
            }
            _ => {}
        }
    }
}

/// `find_last_user_index`, or `None` for `-1`.
fn find_last_user_index(messages: &[DsMessage]) -> Option<usize> {
    messages.iter().rposition(|m| m.role == DsRole::User)
}

// ============================================================
// Rendering
// ============================================================

/// `str.format` for the fixed templates above: every `{name}` is replaced in
/// one left-to-right pass, so a substituted value is never re-scanned (a tool
/// schema containing `{dsml_token}` stays literal, as in Python).
///
/// Used by: this module and `server::deepseek_v32_chat`.
pub(crate) fn format_template(template: &str, values: &[(&str, &str)]) -> String {
    let mut out = String::with_capacity(template.len() + 64);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let replaced = after.find('}').and_then(|close| {
            let key = &after[..close];
            values
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| (*value, close))
        });
        match replaced {
            Some((value, close)) => {
                out.push_str(value);
                rest = &after[close + 1..];
            }
            None => {
                out.push('{');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `render_tools(tools_from_openai_format(tools))`: each function definition
/// as `json.dumps(..., ensure_ascii=False)`, one per line.
fn render_tools(tools: &[Tool]) -> Result<String> {
    let mut schemas = Vec::with_capacity(tools.len());
    for tool in tools {
        schemas.push(python_json_dumps(&serde_json::to_value(&tool.function)?)?);
    }
    let schemas = schemas.join("\n");
    Ok(format_template(
        TOOLS_TEMPLATE,
        &[
            ("tool_schemas", schemas.as_str()),
            ("dsml_token", DSML_TOKEN),
            ("thinking_start_token", THINKING_START_TOKEN),
            ("thinking_end_token", THINKING_END_TOKEN),
        ],
    ))
}

/// `encode_arguments_to_dsml`: one `parameter` element per top-level key of
/// the call's JSON arguments, `string="true"` with the raw text for a JSON
/// string and `string="false"` with `json.dumps` of anything else.
///
/// Arguments that do not parse as JSON render as one `arguments` string
/// parameter holding the raw text, as the reference does. Arguments that parse
/// but are not an object (`[1, 2]`, `3`) make the reference raise
/// (`AttributeError` on `.items()`); they take the unparseable branch here, so
/// a client that sent them still gets a prompt.
///
/// DeepSeek-V3.2's `encode_arguments_to_dsml` is the same function with the
/// same parameter template, so `server::deepseek_v32_chat` calls this one.
pub(crate) fn encode_arguments_to_dsml(arguments: &str) -> Result<String> {
    let entries: Vec<(String, Value)> = match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => map.into_iter().collect(),
        _ => vec![(
            "arguments".to_string(),
            Value::String(arguments.to_string()),
        )],
    };
    let mut parts = Vec::with_capacity(entries.len());
    for (key, value) in &entries {
        let (is_str, rendered) = match value {
            Value::String(text) => ("true", text.clone()),
            other => ("false", python_json_dumps(other)?),
        };
        parts.push(format_template(
            P_DSML_TEMPLATE,
            &[
                ("dsml_token", DSML_TOKEN),
                ("key", key.as_str()),
                ("is_str", is_str),
                ("value", rendered.as_str()),
            ],
        ));
    }
    Ok(parts.join("\n"))
}

fn render_tool_calls(calls: &[DsToolCall]) -> Result<String> {
    let mut invokes = Vec::with_capacity(calls.len());
    for call in calls {
        let arguments = encode_arguments_to_dsml(&call.arguments)?;
        invokes.push(format_template(
            TOOL_CALL_TEMPLATE,
            &[
                ("dsml_token", DSML_TOKEN),
                ("name", call.name.as_str()),
                ("arguments", arguments.as_str()),
            ],
        ));
    }
    let joined = invokes.join("\n");
    Ok(format_template(
        TOOL_CALLS_TEMPLATE,
        &[
            ("dsml_token", DSML_TOKEN),
            ("tc_block_name", TOOL_CALLS_BLOCK_NAME),
            ("tool_calls", joined.as_str()),
        ],
    ))
}

/// The prompt text the reference `encode_deepseek_v4_prompt` returns for an
/// OpenAI request: `messages` plus the effective `tools`, in thinking or chat
/// mode, with the generation prompt kept or stripped.
///
/// Split from [`DeepSeekV4Renderer::render`] so the golden tests can compare
/// text without a tokenizer.
pub(crate) fn encode_prompt_text(
    messages: &[Message],
    tools: Option<&[Tool]>,
    opts: &DsV4RenderOptions,
) -> Result<String> {
    let effort = opts.reasoning_effort.unwrap_or("low");
    let effort_prompt = match effort {
        "low" => "",
        "high" => REASONING_EFFORT_HIGH,
        "max" => REASONING_EFFORT_MAX,
        other => bail!(
            "Unsupported DeepSeek-V4 reasoning effort {other:?}; supported values are {:?}",
            REASONING_EFFORT_LEVELS
        ),
    };
    let tools = tools.filter(|t| !t.is_empty());
    let mut messages = normalize(messages, tools)?;
    sort_tool_results_by_call_order(&mut messages);

    // `encode_messages`: a request with tools never drops earlier reasoning.
    let drop_thinking = !messages.iter().any(|m| m.has_tools);
    let thinking = opts.thinking;
    let last_user = find_last_user_index(&messages);
    // `_drop_thinking_messages` keeps every message of these roles and removes
    // `reasoning_content` from assistant messages before the last user
    // message; `render_message` then renders an assistant's thinking part
    // only after the last user message, so the removal needs no separate pass.
    let after_last_user = |index: usize| last_user.is_none_or(|last| index > last);

    let mut prompt = String::from(BOS_TOKEN);
    for (index, message) in messages.iter().enumerate() {
        if index == 0 && thinking {
            prompt.push_str(effort_prompt);
        }
        match message.role {
            DsRole::System => {
                prompt.push_str(&message.content);
                if message.has_tools
                    && let Some(tools) = tools
                {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
            }
            DsRole::User => {
                prompt.push_str(USER_SP_TOKEN);
                let parts: Vec<String> = message
                    .blocks
                    .iter()
                    .map(|block| match block {
                        Block::Text(text) => text.clone(),
                        Block::ToolResult { content, .. } => {
                            format_template(TOOL_OUTPUT_TEMPLATE, &[("content", content.as_str())])
                        }
                    })
                    .collect();
                prompt.push_str(&parts.join("\n\n"));
            }
            DsRole::Assistant => {
                if thinking && (!drop_thinking || after_last_user(index)) {
                    if let Some(reasoning) = &message.reasoning {
                        prompt.push_str(reasoning);
                    }
                    prompt.push_str(THINKING_END_TOKEN);
                }
                prompt.push_str(&message.content);
                if !message.tool_calls.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tool_calls(&message.tool_calls)?);
                }
                prompt.push_str(EOS_TOKEN);
            }
        }

        // Transition tokens: only before an assistant turn or at the end.
        if messages
            .get(index + 1)
            .is_some_and(|next| next.role != DsRole::Assistant)
        {
            continue;
        }
        if message.role == DsRole::User {
            prompt.push_str(ASSISTANT_SP_TOKEN);
            let open = thinking && (!drop_thinking || last_user.is_some_and(|last| index >= last));
            prompt.push_str(if open {
                THINKING_START_TOKEN
            } else {
                THINKING_END_TOKEN
            });
        }
    }

    if !opts.add_generation_prompt {
        for suffix in [THINKING_START_TOKEN, THINKING_END_TOKEN] {
            let generation = format!("{ASSISTANT_SP_TOKEN}{suffix}");
            if let Some(stripped) = prompt.strip_suffix(generation.as_str()) {
                let keep = stripped.len();
                prompt.truncate(keep);
                break;
            }
        }
    }
    Ok(prompt)
}

#[cfg(test)]
#[path = "deepseek_v4_chat_tests.rs"]
mod deepseek_v4_chat_tests;
