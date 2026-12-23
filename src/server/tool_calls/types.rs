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

//! Internal types for tool call parsing and detection.
//!
//! Used by: tool_calls::parser, tool_calls::formats, routes/chat

use std::cell::Cell;
use std::str::FromStr;

/// A parsed tool call extracted from model output.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ParsedToolCall {
    /// Function name
    pub name: String,
    /// Arguments as a JSON string
    pub arguments: String,
    /// Call id emitted by the model (e.g. Mistral's `id` field). When `Some`,
    /// response builders reuse it instead of minting a fresh id.
    pub id: Option<String>,
}

/// The format detected in the model output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallFormat {
    /// ATEM (Muse/Onyx): `<atem:function_calls>` wrapping one or more
    /// `<atem:invoke name="fn">` blocks with `<atem:parameter name="k">v`
    /// `</atem:parameter>` values.
    Atem,
    /// Inkling: `<|message_model|>NAME<|content_invoke_tool_json|>`
    /// `{"name": ..., "args": {...}}<|end_message|>`.
    Inkling,
    /// Hermes/Qwen: `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
    Hermes,
    /// Llama 3.x: `{"name": ..., "parameters": ...}` possibly with `<|python_tag|>`
    Llama3,
    /// Mistral Nemo: `[TOOL_CALLS] [{"name": ..., "arguments": ...}]`
    MistralNemo,
    /// Mistral (bracketed): `[TOOL_CALLS]NAME[ARGS]{json}`, used by Ministral
    /// 2410 and later, Mistral Small 3, Magistral, and Devstral.
    Mistral,
    /// Functionary v3.1: `<function=name>{"key": "val"}</function>`
    FunctionaryV31,
    /// Functionary v3.2: `>>>name\n{"key": "val"}`
    FunctionaryV32,
    /// Command R7B: `Action: fn_name\nAction Input: {"key": "val"}`
    CommandR,
    /// Granite 3.x: the native `<|tool_call|>[{"name": ..., "arguments": ...}]`
    /// list, or `<response><tool_call>...</tool_call></response>`
    Granite,
    /// Gemma 4: `<|tool_call>call:name{key:<|"|>val<|"|>}<tool_call|>`
    Gemma4,
    /// Function-calling Gemma: `<start_function_call>call:name{key:value,
    /// key2:<escape>text<escape>}<end_function_call>`. Shares the
    /// `call:name{...}` call syntax with [`Gemma4`](ToolCallFormat::Gemma4)
    /// but uses distinct wrapper markers and a different string-escaping
    /// convention (`<escape>...<escape>` rather than `<|"|>...<|"|>`).
    FunctionGemma,
    /// Generic JSON: raw `{"name": ..., "arguments": ...}` object
    GenericJson,
    /// MiniMax M2: `<invoke name="fn_name"><parameter name="k">v</parameter></invoke>`
    MinimaxM2,
    /// MiniMax M3: a namespaced XML dialect where every tag is prefixed with
    /// the literal namespace token `]<]minimax[>[`, e.g.
    /// `]<]minimax[>[<tool_call>]<]minimax[>[<invoke name="NAME">`
    /// `]<]minimax[>[<param>value]<]minimax[>[</param>]<]minimax[>[</invoke>`
    /// `]<]minimax[>[</tool_call>`. Parameters nest (repeated tags and explicit
    /// `item` tags form arrays; mixed text plus child elements route the text to
    /// a `$text` field) and values are coerced against the request tool schema.
    MinimaxM3,
    /// Qwen3-Coder: `<tool_call><function=name><parameter=key>val</parameter></function></tool_call>`
    ///
    /// Named for the family that introduced it (the format is spelled out in
    /// the Qwen3-Coder chat template), and matches the parser name vLLM and
    /// SGLang use (`--tool-call-parser qwen3_coder`). The parser keys on the
    /// markup, not the model, so it also handles newer Qwen models that share
    /// this template (Qwen3.5 / Qwen3.6).
    Qwen3Coder,
    /// Harmony (GPT-OSS): channel-structured output where a tool call is a
    /// `commentary` message targeting `to=functions.NAME`, e.g.
    /// `<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{…}<|call|>`.
    /// The `analysis` channel carries chain-of-thought (routed to
    /// `reasoning_content`) and the `final` channel carries the visible answer.
    Harmony,
    /// Kimi K2: sectioned marker format `<|tool_calls_section_begin|>...<|tool_calls_section_end|>`
    /// wrapping one or more `<|tool_call_begin|>...<|tool_call_end|>` calls
    /// (the per-call wrapper is optional; an unwrapped section body is parsed
    /// as a single call). Each call is shaped
    /// `functions.NAME:INDEX<|tool_call_argument_begin|>{json arguments}`,
    /// e.g. `functions.get_weather:0<|tool_call_argument_begin|>{"location": "Paris"}`.
    KimiK2,
    /// Pythonic (Llama-family pythonic tool use, some Nemotron templates):
    /// a bracketed Python-like call, e.g. `[get_weather(city="Paris", days=2)]`,
    /// wrapped in `<|tool_call_start|>` / `<|tool_call_end|>` markers (the
    /// corresponding tool-list template marker is `<|tool_list_start|>`).
    /// Single call per message.
    Pythonic,
    /// GLM-4.7 generation (families `glm4_moe`, `glm4_moe_lite`, `glm_moe_dsa`,
    /// `glm4v_moe`): an XML-ish key/value grammar sharing the Hermes
    /// `<tool_call>` / `</tool_call>` block tags but with a non-JSON body of
    /// `NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>` argument pairs.
    /// Values are coerced against the request tool schema (a `string`-typed
    /// parameter keeps its raw text; others are JSON/loose-literal parsed).
    Glm47,
    /// Kimi K3: the XTML tag language built from the `<|open|>` / `<|close|>` /
    /// `<|sep|>` control tokens. A tool call is
    /// `<|open|>call tool="NAME" index="N"<|sep|>` wrapping one
    /// `<|open|>argument key="K" type="T"<|sep|>VALUE<|close|>argument<|sep|>`
    /// per argument (or a single `<|open|>json type="object"<|sep|>` block),
    /// inside a `<|open|>tools<|sep|>` ... `<|close|>tools<|sep|>` section.
    /// Argument values are typed by the `type` attribute rather than inferred.
    KimiK3,
    /// LongCat-Flash (`longcat_flash`, `longcat_flash_ngram`, `longcat_flash_sparse`): structurally
    /// identical to [`Glm47`](ToolCallFormat::Glm47) but with the distinct tags
    /// `<longcat_tool_call>`, `<longcat_arg_key>`, and `<longcat_arg_value>`; a
    /// block body that starts with `{` is treated as a raw JSON tool object.
    Longcat,
    /// MiniCPM5 (`minicpm5_moe`): bare XML function calls taught by the
    /// checkpoint's `chat_template.jinja`,
    /// `<function name="NAME"><param name="KEY">VALUE</param></function>`,
    /// with values wrapped in `<![CDATA[...]]>` when they contain `<`, `&`
    /// or a newline. Values are coerced against the request tool schema.
    MiniCPM5,
    /// DeepSeek-V4 DSML (#3205): a `<｜DSML｜tool_calls>` block (the `｜` is
    /// U+FF5C, not ASCII `|`) wrapping one `<｜DSML｜invoke name="NAME">`
    /// element per call, each holding
    /// `<｜DSML｜parameter name="KEY" string="true|false">VALUE</｜DSML｜parameter>`
    /// elements:
    ///
    /// ```text
    /// <｜DSML｜tool_calls>
    /// <｜DSML｜invoke name="get_weather">
    /// <｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
    /// <｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
    /// </｜DSML｜invoke>
    /// </｜DSML｜tool_calls>
    /// ```
    ///
    /// A `string="true"` value is the string verbatim; any other value is JSON,
    /// kept as raw text when it does not parse.
    DeepSeekV4,
}

impl ToolCallFormat {
    /// Canonical lower-case identifier for diagnostics and tests.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Atem => "atem",
            Self::Inkling => "inkling",
            Self::Hermes => "hermes",
            Self::Llama3 => "llama3",
            Self::MistralNemo => "mistral_nemo",
            Self::Mistral => "mistral",
            Self::FunctionaryV31 => "functionary_v31",
            Self::FunctionaryV32 => "functionary_v32",
            Self::CommandR => "command_r",
            Self::Granite => "granite",
            Self::Gemma4 => "gemma4",
            Self::FunctionGemma => "function_gemma",
            Self::GenericJson => "generic_json",
            Self::MinimaxM2 => "minimax_m2",
            Self::MinimaxM3 => "minimax_m3",
            Self::Qwen3Coder => "qwen3_coder",
            Self::Harmony => "harmony",
            Self::KimiK2 => "kimi_k2",
            Self::KimiK3 => "kimi_k3",
            Self::Pythonic => "pythonic",
            Self::Glm47 => "glm47",
            Self::Longcat => "longcat",
            Self::MiniCPM5 => "minicpm5",
            Self::DeepSeekV4 => "deepseek_v4",
        }
    }
}

impl std::fmt::Display for ToolCallFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ToolCallFormat {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "atem" => Ok(Self::Atem),
            "inkling" => Ok(Self::Inkling),
            "hermes" => Ok(Self::Hermes),
            "llama3" | "llama_3" => Ok(Self::Llama3),
            "mistral_nemo" | "mistral-nemo" => Ok(Self::MistralNemo),
            "mistral" => Ok(Self::Mistral),
            "functionary_v31" | "functionary-v31" => Ok(Self::FunctionaryV31),
            "functionary_v32" | "functionary-v32" => Ok(Self::FunctionaryV32),
            "command_r" | "command-r" => Ok(Self::CommandR),
            "granite" => Ok(Self::Granite),
            "gemma4" | "gemma_4" => Ok(Self::Gemma4),
            "function_gemma" | "function-gemma" => Ok(Self::FunctionGemma),
            "generic_json" | "generic-json" => Ok(Self::GenericJson),
            "minimax_m2" | "minimax-m2" => Ok(Self::MinimaxM2),
            "minimax_m3" | "minimax-m3" => Ok(Self::MinimaxM3),
            "qwen3_coder" | "qwen3-coder" => Ok(Self::Qwen3Coder),
            "harmony" => Ok(Self::Harmony),
            "kimi_k2" | "kimi-k2" => Ok(Self::KimiK2),
            "kimi_k3" | "kimi-k3" => Ok(Self::KimiK3),
            "pythonic" => Ok(Self::Pythonic),
            "glm47" | "glm4.7" | "glm-4.7" | "laguna" => Ok(Self::Glm47),
            "longcat" => Ok(Self::Longcat),
            "minicpm5" | "minicpm5_moe" | "minicpm5-moe" | "minicpm_5" | "minicpm-5" => {
                Ok(Self::MiniCPM5)
            }
            "deepseek_v4" | "deepseek-v4" | "dsml" => Ok(Self::DeepSeekV4),
            _ => Err(()),
        }
    }
}

/// Result of parsing model output for tool calls.
#[derive(Debug, Clone)]
pub struct ToolCallParseResult {
    /// The detected format (if any)
    pub format: Option<ToolCallFormat>,
    /// Extracted tool calls
    pub tool_calls: Vec<ParsedToolCall>,
    /// Diagnostics for claimed call regions that did not decode or match a declared tool.
    pub errors: Vec<String>,
    /// The reply's visible content (may be empty). From `parse_tool_calls*`
    /// this is the stream filter replayed over the reply (#4082), the text a
    /// streaming client receives; a single format parser fills it with the
    /// text outside its calls, which the entry points replace.
    pub content: String,
    /// Chain-of-thought / scratchpad text that the format carries inline and
    /// that should surface as `reasoning_content` rather than `content`.
    ///
    /// Only formats whose reasoning is interleaved with the tool call in a
    /// single stream populate this (currently Harmony / GPT-OSS, whose
    /// `analysis` channel is the reasoning). For families where reasoning is a
    /// separable `<think>` / `<|channel>` block, the routes recover it from the
    /// raw text via the shared `StreamFilter`, so this stays `None`.
    pub reasoning_content: Option<String>,
}

impl ToolCallParseResult {
    /// Returns true if tool calls were found.
    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// A token-limited generation or a partially successful batch is not a failure.
    pub fn failed(&self, finish_reason: &str) -> bool {
        !self.errors.is_empty() && self.tool_calls.is_empty() && finish_reason != "length"
    }

    /// Create an empty result (no tool calls found).
    pub fn none(content: String) -> Self {
        Self {
            format: None,
            tool_calls: Vec::new(),
            errors: Vec::new(),
            content,
            reasoning_content: None,
        }
    }
}

thread_local! {
    /// The running parse replaces the format parsers' `content`
    /// ([`UnreadContent`]).
    static CONTENT_UNREAD: Cell<bool> = const { Cell::new(false) };
}

/// Marks a parse that never reads a format parser's
/// [`ToolCallParseResult::content`], and restores the previous mark on drop.
///
/// The dispatcher (`parser::parse_reply`) replaces that content with the
/// stream filter's, or returns none at all, so inside it the parsers leave
/// the field empty instead of building text that is thrown away (#4085).
/// Their calls, diagnostics, format and `reasoning_content` are the same
/// either way; called directly, a parser still returns its own content.
pub(super) struct UnreadContent {
    previous: bool,
    // The guard must restore the mark on the thread where it was installed.
    _thread: std::marker::PhantomData<*mut ()>,
}

impl UnreadContent {
    pub(super) fn enter() -> Self {
        Self {
            previous: CONTENT_UNREAD.replace(true),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for UnreadContent {
    fn drop(&mut self) {
        CONTENT_UNREAD.set(self.previous);
    }
}

/// Whether the caller of a format parser reads its `content`
/// ([`UnreadContent`]).
pub(super) fn content_is_read() -> bool {
    !CONTENT_UNREAD.get()
}

/// A format parser's `content`: `build()` when it is read, empty otherwise.
pub(super) fn parser_content(build: impl FnOnce() -> String) -> String {
    if content_is_read() {
        build()
    } else {
        String::new()
    }
}
