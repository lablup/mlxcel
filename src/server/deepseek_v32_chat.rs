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
// The prompt format rendered here is a port of
// `mlx_lm/chat_templates/deepseek_v32.py` in ml-explore/mlx-lm (MIT License).

//! Native DeepSeek-V3.2 chat template (`chat_template_type: deepseek_v32`,
//! issue #4123).
//!
//! DeepSeek-V3.2 checkpoints ship no Jinja template. Their
//! `tokenizer_config.json` names a Python renderer instead, and mlx-lm loads
//! `mlx_lm/chat_templates/deepseek_v32.py` for it. This module ports that
//! file's `apply_chat_template`, `encode_messages`, `render_message`,
//! `drop_thinking_messages` and `find_last_user_index` over the raw JSON
//! message list the chat-template processor renders. The DSML helpers shared
//! with DeepSeek-V4 (`format_template`, `encode_arguments_to_dsml`, the token
//! spellings) come from [`super::deepseek_v4_chat`].
//!
//! The model answers with the `<｜DSML｜function_calls>` block taught here.
//! `tool_calls::deepseek_v4` parses it (the V4 grammar in a differently named
//! block), and the processor selects that format for this template
//! (`ChatTemplateProcessor::default_tool_call_format`).
//!
//! Deliberate differences from the reference, each where the reference would
//! raise or print Python-specific text:
//!
//! - A `null` or missing `content` renders as empty text (Python's
//!   `str.format` would print `None`), and a content-part list renders its
//!   text parts joined, as every other mlxcel template path flattens it.
//! - An assistant's reasoning is read from `reasoning_content`, else from
//!   `reasoning` (the field mlxcel's request types also accept).
//! - Tool-call `arguments` may arrive as a JSON object (the server normalizes
//!   them); it is serialized back to the JSON text the reference parses.
//! - In thinking mode the reference's `drop_thinking_messages` removes
//!   `developer` messages before the last user turn and then indexes the
//!   shortened list with the original indices, which fails its own bounds
//!   assertion. This port renders the shortened list.
//!
//! Used by: `server::chat_template_type` (the processor's native-template
//! dispatch, reached by `mlxcel generate` and every server chat route).

use anyhow::{Result, bail};
use serde_json::Value;

use super::chat_template::flatten_template_text;
use super::chat_template_json::python_json_dumps;
use super::deepseek_v4_chat::{
    ASSISTANT_SP_TOKEN, BOS_TOKEN, DSML_TOKEN, EOS_TOKEN, THINKING_END_TOKEN, THINKING_START_TOKEN,
    USER_SP_TOKEN, encode_arguments_to_dsml, format_template,
};

const TOOLS_SYSTEM_TEMPLATE: &str = r#"## Tools

You have access to a set of tools you can use to answer the user's question.
You can invoke functions by writing a "<{dsml_token}function_calls>" block like the following as part of your reply to the user:
<{dsml_token}function_calls>
<{dsml_token}invoke name="$FUNCTION_NAME">
<{dsml_token}parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}parameter>
...
</{dsml_token}invoke>
<{dsml_token}invoke name="$FUNCTION_NAME2">
...
</{dsml_token}invoke>
</{dsml_token}function_calls>

String and scalar parameters should be specified as is without any escaping or quotes, while lists and objects should use JSON format. The "string" attribute should be set to "true" for string type parameters and "false" for other types (numbers, booleans, arrays, objects).

If the thinking_mode is enabled, then after function results you should strongly consider outputting a thinking block. Here is an example:

<{dsml_token}function_calls>
...
</{dsml_token}function_calls>

<function_results>
...
</function_results>

{thinking_start_token}...thinking about results{thinking_end_token}

Here are the functions available in JSONSchema format:
<functions>
{tool_schemas}
</functions>
"#;

const RESPONSE_FORMAT_TEMPLATE: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}";
const TOOL_CALL_TEMPLATE: &str =
    "<{dsml_token}invoke name=\"{name}\">\n{arguments}\n</{dsml_token}invoke>";
const TOOL_CALLS_TEMPLATE: &str =
    "<{dsml_token}function_calls>\n{tool_calls}\n</{dsml_token}function_calls>";

/// `apply_chat_template(messages, add_generation_prompt=..., tools=...,
/// enable_thinking=...)`.
///
/// `enable_thinking: None` is the reference's default `thinking_mode`
/// ("thinking"); `Some(false)` selects "chat". `tools` are OpenAI tool
/// objects (`{"type": "function", "function": {...}}`) or bare function
/// definitions; an empty list counts as none.
pub fn apply_chat_template(
    messages: &[Value],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
    add_generation_prompt: bool,
) -> Result<String> {
    let thinking = enable_thinking.unwrap_or(true);
    let tools = tools.filter(|t| !t.is_empty());
    let kept: Vec<&Value> = if thinking {
        drop_thinking_messages(messages)
    } else {
        messages.iter().collect()
    };
    // The reference recomputes the last user index and rescans back to the
    // owning assistant for every message; both are computed once here so a
    // long history renders in time linear in its length.
    let last_user = find_last_user_index(&kept);
    let mut prompt = String::from(BOS_TOKEN);
    let mut last_non_tool: Option<usize> = None;
    for index in 0..kept.len() {
        let at = Position {
            index,
            last_user,
            last_non_tool,
        };
        prompt.push_str(&render_message(at, &kept, thinking, tools)?);
        if role(kept[index]) != "tool" {
            last_non_tool = Some(index);
        }
    }
    if !add_generation_prompt && messages.last().is_some_and(|m| role(m) == "user") {
        let generation = format!("{ASSISTANT_SP_TOKEN}{THINKING_START_TOKEN}");
        if let Some(stripped) = prompt.strip_suffix(generation.as_str()) {
            let keep = stripped.len();
            prompt.truncate(keep);
        }
    }
    Ok(prompt)
}

fn role(message: &Value) -> &str {
    message.get("role").and_then(Value::as_str).unwrap_or("")
}

/// The message's text: a string as is, a content-part list as its joined
/// text parts, anything else (absent, `null`) as empty.
fn content(message: &Value) -> String {
    match message.get("content") {
        Some(Value::String(text)) => text.clone(),
        Some(parts @ Value::Array(_)) => flatten_template_text(parts),
        _ => String::new(),
    }
}

fn tool_calls(message: &Value) -> &[Value] {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// `find_last_user_index`: the last `user` or `developer` message.
fn find_last_user_index(messages: &[&Value]) -> Option<usize> {
    messages
        .iter()
        .rposition(|m| matches!(role(m), "user" | "developer"))
}

/// `drop_thinking_messages`: keep `user`, `system` and `tool` messages and
/// everything from the last user turn on; keep earlier assistant messages
/// (their `reasoning_content` is never rendered before the last user turn, so
/// the copy without it renders identically); drop everything else.
fn drop_thinking_messages(messages: &[Value]) -> Vec<&Value> {
    let refs: Vec<&Value> = messages.iter().collect();
    let last_user = find_last_user_index(&refs);
    refs.into_iter()
        .enumerate()
        .filter(|(index, message)| {
            matches!(role(message), "user" | "system" | "tool" | "assistant")
                || last_user.is_none_or(|last| *index >= last)
        })
        .map(|(_, message)| message)
        .collect()
}

/// `render_tools(tools_from_openai_format(tools))`.
fn render_tools(tools: &[Value]) -> Result<String> {
    let mut schemas = Vec::with_capacity(tools.len());
    for tool in tools {
        schemas.push(python_json_dumps(tool.get("function").unwrap_or(tool))?);
    }
    let schemas = schemas.join("\n");
    Ok(format_template(
        TOOLS_SYSTEM_TEMPLATE,
        &[
            ("tool_schemas", schemas.as_str()),
            ("dsml_token", DSML_TOKEN),
            ("thinking_start_token", THINKING_START_TOKEN),
            ("thinking_end_token", THINKING_END_TOKEN),
        ],
    ))
}

fn render_response_format(format: &Value) -> Result<String> {
    let schema = python_json_dumps(format)?;
    Ok(format_template(
        RESPONSE_FORMAT_TEMPLATE,
        &[("schema", schema.as_str())],
    ))
}

/// The tools and response format a `system` or `developer` message carries:
/// the request's tools win over the message's own `tools`, as
/// `tools = tools or msg.get("tools")` does.
fn render_preamble(message: &Value, tools: Option<&[Value]>) -> Result<String> {
    let mut out = String::new();
    let tools = tools.or_else(|| {
        message
            .get("tools")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .filter(|t| !t.is_empty())
    });
    if let Some(tools) = tools {
        out.push_str("\n\n");
        out.push_str(&render_tools(tools)?);
    }
    // Python truthiness, as the reference's `if response_format:`.
    let truthy = |value: &&Value| match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    };
    if let Some(format) = message.get("response_format").filter(truthy) {
        out.push_str("\n\n");
        out.push_str(&render_response_format(format)?);
    }
    Ok(out)
}

/// `tool_calls_template` over every call of an assistant message.
fn render_tool_calls(calls: &[Value]) -> Result<String> {
    let mut invokes = Vec::with_capacity(calls.len());
    for call in calls {
        let function = call.get("function").unwrap_or(call);
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        let arguments = match function.get("arguments") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Null) | None => "{}".to_string(),
            Some(other) => python_json_dumps(other)?,
        };
        let arguments = encode_arguments_to_dsml(&arguments)?;
        invokes.push(format_template(
            TOOL_CALL_TEMPLATE,
            &[
                ("dsml_token", DSML_TOKEN),
                ("name", name),
                ("arguments", arguments.as_str()),
            ],
        ));
    }
    let joined = invokes.join("\n");
    Ok(format_template(
        TOOL_CALLS_TEMPLATE,
        &[("dsml_token", DSML_TOKEN), ("tool_calls", joined.as_str())],
    ))
}

/// Where a message sits in the rendered list, precomputed by the caller.
#[derive(Debug, Clone, Copy)]
struct Position {
    index: usize,
    /// `find_last_user_index` over the whole list.
    last_user: Option<usize>,
    /// The last message before `index` whose role is not `tool`.
    last_non_tool: Option<usize>,
}

/// `render_message(index, messages, thinking_mode, tools)`.
fn render_message(
    at: Position,
    messages: &[&Value],
    thinking: bool,
    tools: Option<&[Value]>,
) -> Result<String> {
    let Position {
        index,
        last_user,
        last_non_tool,
    } = at;
    let message = messages[index];
    let is_last_user = last_user == Some(index);
    let close_or_open = |open: bool| {
        if open {
            THINKING_START_TOKEN
        } else {
            THINKING_END_TOKEN
        }
    };
    let mut prompt = String::new();
    match role(message) {
        "system" => {
            prompt.push_str(&content(message));
            prompt.push_str(&render_preamble(message, tools)?);
        }
        "developer" => {
            let text = content(message);
            if text.is_empty() {
                bail!("DeepSeek-V3.2 chat template: developer message {index} has no content");
            }
            let mut body = render_preamble(message, tools)?;
            body.push_str("\n\n# The user's message is: ");
            body.push_str(&text);
            prompt.push_str(USER_SP_TOKEN);
            prompt.push_str(&body);
            prompt.push_str(ASSISTANT_SP_TOKEN);
            prompt.push_str(close_or_open(is_last_user && thinking));
        }
        "user" => {
            prompt.push_str(USER_SP_TOKEN);
            prompt.push_str(&content(message));
            prompt.push_str(ASSISTANT_SP_TOKEN);
            prompt.push_str(close_or_open(is_last_user && thinking));
        }
        "tool" => {
            let Some(assistant_index) = last_non_tool else {
                bail!("DeepSeek-V3.2 chat template: tool message {index} follows no assistant");
            };
            let assistant = messages[assistant_index];
            let calls = tool_calls(assistant);
            let order = index - assistant_index;
            if role(assistant) != "assistant" || calls.len() < order {
                bail!(
                    "DeepSeek-V3.2 chat template: tool message {index} has no matching tool call"
                );
            }
            if order == 1 {
                prompt.push_str("\n\n<function_results>");
            }
            prompt.push_str("\n<result>");
            prompt.push_str(&content(message));
            prompt.push_str("</result>");
            if order == calls.len() {
                prompt.push_str("\n</function_results>\n\n");
                let open = thinking && last_user.is_none_or(|last| index >= last);
                prompt.push_str(close_or_open(open));
            }
        }
        "assistant" => {
            let calls = tool_calls(message);
            if thinking && last_user.is_none_or(|last| index > last) {
                let reasoning = message
                    .get("reasoning_content")
                    .or_else(|| message.get("reasoning"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if reasoning.is_empty() && calls.is_empty() {
                    bail!(
                        "DeepSeek-V3.2 chat template: in thinking mode, assistant message {index} \
                         after the last user message needs reasoning_content or tool_calls"
                    );
                }
                prompt.push_str(reasoning);
                prompt.push_str(THINKING_END_TOKEN);
            }
            prompt.push_str(&content(message));
            if !calls.is_empty() {
                prompt.push_str("\n\n");
                prompt.push_str(&render_tool_calls(calls)?);
            }
            prompt.push_str(EOS_TOKEN);
        }
        other => bail!("DeepSeek-V3.2 chat template: unknown role {other:?} at message {index}"),
    }
    Ok(prompt)
}

#[cfg(test)]
#[path = "deepseek_v32_chat_tests.rs"]
mod tests;
