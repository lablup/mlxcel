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

//! Core output parsing logic for tool call extraction.
//!
//! Tries each known format in sequence. If tools were requested and the
//! output matches a known pattern, structured tool calls are extracted.
//!
//! Used by: routes/chat, tool_calls::mod

use super::types::{ToolCallFormat, ToolCallParseResult};
use super::{atem, deepseek_v4, formats, function_tags, granite_native, inkling, wrapper_tags};
use crate::server::types::request::Tool;

/// Strip thinking/reasoning blocks from model output before parsing.
///
/// Handles two formats:
/// - `<think>...</think>` — DeepSeek R1, Granite 3.3, etc.
/// - `<|channel>...<channel|>` — Gemma 4 thinking channels
///
/// Also handles the **prompt-primed** Gemma 4 case: when the chat template's
/// generation prompt ended with `<|channel>thought\n` (open), the model's
/// generated text starts inside the thinking channel and only carries the
/// closing `<channel|>` — no matching `<|channel>` is ever emitted. Without
/// this case, every token before the first `<channel|>` leaks into the
/// user-visible content. Treat a leading (pre-first-`<|channel>`) `<channel|>`
/// as the close of an implicit open.
///
/// Used by: tool_calls::parser
/// (open, close) thinking-marker pairs by family: Qwen-style
/// `<think>...</think>` and Gemma 4 `<|channel>...<channel|>`.
///
/// Shared by [`strip_thinking`], which removes them, and
/// [`thinking_marker_pair`], which reports which one a generation used, so the
/// two cannot disagree about what delimits a thinking block.
pub(crate) const THINKING_MARKER_PAIRS: [(&str, &str); 10] = [
    ("<think>", "</think>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|channel>", "<channel|>"),
    // Kimi K3 XTML. The close marker is what the primed-open pass keys on: the
    // generation prompt ends with the open tag, so the model emits only the
    // close.
    ("<|open|>think<|sep|>", "<|close|>think<|sep|>"),
    // Kimi-VL-Thinking (#2464): `◁think▷...◁/think▷` ahead of the answer.
    ("◁think▷", "◁/think▷"),
    // IFM K2-Horizon (#3299), one pair per `reasoning_effort`. The template
    // primes the open, so the primed-open pass keys on the close, as for K3.
    ("<ifm|think>", "</ifm|think>"),
    ("<ifm|think_fast>", "</ifm|think_fast>"),
    ("<ifm|think_faster>", "</ifm|think_faster>"),
    // Tencent Hy4 (#2354). The template primes the open, as for K3.
    ("<think:opensource>", "</think:opensource>"),
    // Mistral reasoning checkpoints (Magistral, Ministral reasoning; #3209).
    ("[THINK]", "[/THINK]"),
];

fn has_inkling_primed_boundary(text: &str) -> bool {
    let Some((first, rest)) = text.split_once(inkling::END_MESSAGE) else {
        return false;
    };
    // An explicitly opened text segment is an answer, not a scratchpad the
    // prompt opened. Preserve it when a second answer segment follows.
    !first.contains("<|content_text|>")
        && rest.contains(inkling::MESSAGE)
        && rest.contains("<|content_text|>")
}

fn strip_thinking(text: &str) -> String {
    strip_thinking_with(text, false)
}

/// Stands where a removed thinking block separated text that would read as
/// a Granite `<response>` / `</response>` tag once joined (#4019). The stream
/// filter sees the block between them, so the tag is text there; the seam
/// keeps the parsers from deciding it as a wrapper, and is removed from the
/// content and calls they return. A Unicode noncharacter: a reply that
/// spells it itself gets no seam, so the model's own character is kept on
/// both paths ([`SeamScope`]).
const THINKING_SEAM: char = '\u{FDD0}';

thread_local! {
    /// The text the current parse hands the format parsers carries
    /// [`THINKING_SEAM`]s that [`strip_reasoning`] inserted.
    static SEAMED_PARSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks a parse whose text carries inserted [`THINKING_SEAM`]s for the
/// cleanup that removes them, and restores the previous mark on drop.
struct SeamScope {
    previous: bool,
    // The guard must restore the mark on the thread where it was installed.
    _thread: std::marker::PhantomData<*mut ()>,
}

impl SeamScope {
    fn enter(seamed: bool) -> Self {
        Self {
            previous: SEAMED_PARSE.replace(seamed),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for SeamScope {
    fn drop(&mut self) {
        SEAMED_PARSE.set(self.previous);
    }
}

/// `text` without the [`THINKING_SEAM`]s the current parse inserted. Outside
/// such a parse the character is the model's, and is kept.
fn without_seams(text: &str) -> std::borrow::Cow<'_, str> {
    if SEAMED_PARSE.get() && text.contains(THINKING_SEAM) {
        std::borrow::Cow::Owned(text.replace(THINKING_SEAM, ""))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

/// Whether removing a thinking block right after `before` needs a
/// [`THINKING_SEAM`]: `before` ends inside a Granite wrapper tag, or with a
/// `<response>` and whitespace, which the block keeps from wrapping what
/// follows it on the stream.
fn needs_thinking_seam(before: &str) -> bool {
    use super::wrapper_tags::{GRANITE_CLOSE, GRANITE_OPEN};
    let split = |tag: &str| (2..tag.len()).any(|n| before.ends_with(&tag[..n]));
    split(GRANITE_OPEN) || split(GRANITE_CLOSE) || before.trim_end().ends_with(GRANITE_OPEN)
}

/// Remove thinking blocks, as [`strip_thinking`]; with `seam`, mark where a
/// removed block kept a Granite wrapper tag from forming ([`THINKING_SEAM`]).
fn strip_thinking_with(text: &str, seam: bool) -> String {
    let pairs: &[(&str, &str)] = &THINKING_MARKER_PAIRS;

    // Prompt-primed pass: when a close marker appears with no opening marker
    // before it, the generation prompt primed the open (Gemma 4
    // `<|channel>thought\n` or a Qwen-style `<think>\n`), so the model output
    // starts inside the block and carries only the close. Strip everything up
    // to and including that first bare close, for both families. Runs before
    // the balanced-pair pass so any later `open...close` blocks still get
    // handled uniformly, and so a primed `</think>` close is stripped on the
    // non-streaming path the same way `/v1/responses`, `/v1/anthropic`, and the
    // streaming filter already handle it.
    let mut result = text.to_string();
    for &(open, close) in pairs {
        if let Some(close_pos) = result.find(close)
            && !result[..close_pos].contains(open)
            && (open != "<|content_thinking|>" || has_inkling_primed_boundary(&result))
        {
            result = result[close_pos + close.len()..].to_string();
        }
    }
    for &(open, close) in pairs {
        let mut new_result = String::with_capacity(result.len());
        let mut remaining = result.as_str();
        while let Some(start) = remaining.find(open) {
            new_result.push_str(&remaining[..start]);
            if let Some(end) = remaining[start..].find(close) {
                remaining = &remaining[start + end + close.len()..];
                if seam && needs_thinking_seam(&new_result) {
                    new_result.push(THINKING_SEAM);
                }
            } else {
                // Unclosed tag -- strip everything after it
                remaining = "";
            }
        }
        new_result.push_str(remaining);
        result = new_result;
    }
    result
}

/// Remove model-specific structural markers from content text.
///
/// Called when tool-call parsing was attempted but no tool calls were found,
/// or when cleaning content extracted alongside tool calls.  Strips markers
/// that would otherwise leak into the response content.
///
/// Note that matched `<|channel>...<channel|>` blocks are removed earlier
/// by [`strip_thinking`]; this function only cleans *stray* markers (e.g.
/// a dangling `<channel|>` the model emits without a matching open tag,
/// which happens with Gemma 4 non-thinking mode).
///
/// Used by: tool_calls::parser
pub(super) fn clean_content_markers(text: &str) -> String {
    let text = atem::strip_atem_markup(text);
    // Only a structural `<tool_call>` block is call syntax in a Qwen4 reply
    // with tool-call provenance (#3933), and spelled ones are masked. Other
    // families' call blocks there are text the model wrote, which the stream
    // filter delivers as content too, so they are kept.
    let text = if crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance() {
        strip_hermes_tool_blocks(&text)
    } else {
        strip_tool_blocks(&text)
            .replace("<|tool_call>", "")
            .replace("<tool_call|>", "")
    };
    without_seams(&text)
        .replace("<turn|>", "")
        .replace("<|turn>", "")
        .replace("<|think|>", "")
        .replace("<channel|>", "")
        .replace("<|channel>", "")
        .replace("<|message_model|>", "")
        .replace("<|content_text|>", "")
        .replace("<|end_message|>", "")
        // Kimi K3: a stray `response` tag when the model closed the channel
        // without opening it, or opened it without closing, and the outer
        // per-turn `message` close, which the model always emits (#1743
        // security review: it is in no strip table upstream of this one and
        // was reaching `message.content` verbatim).
        .replace("<|open|>response<|sep|>", "")
        .replace("<|close|>response<|sep|>", "")
        .replace("<|close|>message<|sep|>", "")
        // Answer wrappers (#2394): Aya Vision `<|START_RESPONSE|>` /
        // `<|END_RESPONSE|>`, GLM-4.xV `<|begin_of_box|>` / `<|end_of_box|>`.
        // Mirrors the `Strip` rows in the streaming `CHAT_DELIMITERS`.
        .replace("<|START_RESPONSE|>", "")
        .replace("<|END_RESPONSE|>", "")
        .replace("<|begin_of_box|>", "")
        .replace("<|end_of_box|>", "")
        .replace("<|eom|>", "")
        .replace("<|eot|>", "")
        .trim()
        .to_string()
}

/// Drop every family's tool-call block that did not become a call, as the
/// streaming filter suppresses it (see [`clean_content_markers`]).
fn strip_tool_blocks(text: &str) -> String {
    // Kimi K3: a leftover tool-call block, contents included, reaches this
    // pass on the no-tools request path (`should_parse_tool_calls` is false,
    // so `try_kimi_k3` never runs) or when the claim predicate in
    // `formats::try_kimi_k3` declined. Dropped whole so it agrees with what
    // the streaming `CHAT_DELIMITERS` table suppresses for the same markers
    // (#1743 security review).
    let text = formats::strip_kimi_k3_tools_block(text);
    // Hermes: a `<tool_call>` block that reached this pass was not parsed into
    // a call (no-tools request, unknown function, malformed or unclosed JSON).
    // The streaming filter suppresses it in every one of those cases, so the
    // non-streamed content drops it too instead of echoing call syntax (#2394,
    // the #1743 rule).
    // MiniMax M3: a namespaced block `try_minimax_m3` did not turn into a call
    // (no-tools request, unknown function). Dropped before the Hermes pass,
    // which would otherwise keep the `]<]minimax[>[` token in front of the
    // embedded `<tool_call>` as content (#2464).
    let text = strip_blocks(&text, MINIMAX_M3_TOOL_OPEN, MINIMAX_M3_TOOL_CLOSE);
    // DeepSeek-V4 DSML (#3205): a `<｜DSML｜tool_calls>` block that did not
    // become a call (no-tools request, undeclared tool, malformed or
    // unterminated invoke) is dropped whole, contents included, for the same
    // reason as the Hermes block below. The streaming `CHAT_DELIMITERS` table
    // suppresses the same block.
    let text = strip_blocks(
        &text,
        deepseek_v4::DSML_BLOCK_OPEN,
        deepseek_v4::DSML_BLOCK_CLOSE,
    );
    // Hermes and MiniMax M2 blocks in one pass: each runs to its own close,
    // as the stream filter ends it (#3973).
    let text = strip_block_pairs(
        &text,
        &[
            (
                wrapper_tags::MINIMAX_BLOCK_OPEN,
                wrapper_tags::MINIMAX_BLOCK_CLOSE,
            ),
            ("<tool_call>", "</tool_call>"),
        ],
    );
    // Llama 3.x: a `<|python_tag|>` call `try_llama3` did not parse (no-tools
    // request, unknown function, malformed JSON), dropped for the same reason
    // as the Hermes block above (#2470).
    let text = strip_python_tag_blocks(&text);
    // Granite 3.x: a `<|tool_call|>` list that did not become a call, through
    // the end of its JSON value, as the stream filter suppresses it (#4018).
    let text = granite_native::strip_regions(&text);
    // Inkling: an invoke message that did not become a call (no-tools
    // request, unknown function, malformed body) is dropped whole, as the
    // streaming filter suppresses it.
    inkling::strip_invoke_messages(&text)
}

/// Strip GLM-4.1V-Thinking's `<answer>` / `</answer>` wrapper from cleaned
/// content (#2394), the non-streamed counterpart of
/// [`StreamFilter::with_answer_wrapper`](super::stream_filter::StreamFilter::with_answer_wrapper).
///
/// Not part of [`clean_structural_tokens`]: for every other model the tags are
/// ordinary text a prompt may ask for, so callers apply this only when
/// [`super::answer_wrapper_enabled`] holds for the loaded tokenizer.
#[must_use]
pub fn strip_answer_wrapper(content: &str) -> String {
    let markers = super::stream_filter::ANSWER_WRAPPER;
    if !markers.iter().any(|marker| content.contains(marker)) {
        return content.to_string();
    }
    let mut out = content.to_string();
    for marker in markers {
        out = out.replace(marker, "");
    }
    out.trim().to_string()
}

/// MiniMax M3's namespaced tool-call block tags; the streaming
/// `CHAT_DELIMITERS` table carries the same two rows.
const MINIMAX_M3_TOOL_OPEN: &str = "]<]minimax[>[<tool_call>";
const MINIMAX_M3_TOOL_CLOSE: &str = "]<]minimax[>[</tool_call>";

/// Drop every `open...close` block, and an unclosed one through the end of the
/// text, plus any stray `close`.
fn strip_blocks(text: &str, open: &str, close: &str) -> String {
    if !text.contains(open) && !text.contains(close) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find(open) {
        out.push_str(&rest[..start]);
        let after = &rest[start + open.len()..];
        rest = match after.find(close) {
            Some(end) => &after[end + close.len()..],
            None => "",
        };
    }
    out.push_str(rest);
    out.replace(close, "")
}

/// Drop every `open...close` block of `pairs`, each through its own close
/// (or the end of the text when unclosed), plus any stray close, in one pass
/// over the `<` bytes.
fn strip_block_pairs(text: &str, pairs: &[(&str, &str)]) -> String {
    if !pairs
        .iter()
        .any(|(open, close)| text.contains(open) || text.contains(close))
    {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut at = 0;
    while let Some(rel) = text[at..].find('<') {
        let pos = at + rel;
        let rest = &text[pos..];
        if let Some((open, close)) = pairs.iter().find(|(open, _)| rest.starts_with(open)) {
            out.push_str(&text[from..pos]);
            let body = pos + open.len();
            match text[body..].find(close) {
                Some(end) => {
                    at = body + end + close.len();
                    from = at;
                }
                None => return out,
            }
            continue;
        }
        if let Some((_, close)) = pairs.iter().find(|(_, close)| rest.starts_with(close)) {
            out.push_str(&text[from..pos]);
            at = pos + close.len();
            from = at;
            continue;
        }
        at = pos + 1;
    }
    out.push_str(&text[from..]);
    out
}

/// Drop every Hermes `<tool_call>...</tool_call>` block, and an unclosed one
/// through the end of the text, plus any stray close tag.
fn strip_hermes_tool_blocks(text: &str) -> String {
    strip_blocks(text, "<tool_call>", "</tool_call>")
}

/// Drop every Llama 3.x `<|python_tag|>` call through its `<|eom_id|>` close,
/// or through the end of the text when unclosed, plus any stray close.
fn strip_python_tag_blocks(text: &str) -> String {
    strip_blocks(text, "<|python_tag|>", "<|eom_id|>")
}

/// Strip all known structural tokens (thinking blocks and stray turn/think
/// markers) from a raw model output.
///
/// This is the non-streaming counterpart to
/// [`StreamFilter`](super::stream_filter::StreamFilter) and should be applied
/// to any chat response text before it is returned to the client, regardless
/// of whether tool-call parsing is enabled.  Without this pass, Gemma 4 leaks
/// `<channel|>`, `<turn|>`, and related markers into plain chat content when
/// no tools are present in the request.
// Used by: routes/chat (non-streaming path)
pub fn clean_structural_tokens(raw: &str) -> String {
    // Harmony (gpt-oss) owns its whole channel stream, exactly as on the
    // tool-call path in `parse_tool_calls`; without this the `analysis`
    // channel and its markup reached a no-tools `message.content` (#2394).
    let without_thinking = strip_thinking(raw);
    if let Some(result) = formats::try_harmony(without_thinking.trim()) {
        return result.content;
    }
    let (content, _) = atem::split_muse_channels(&without_thinking);
    clean_content_markers(&content)
}

/// The open/close marker pair `raw` used for its thinking block, if any.
///
/// The `--reasoning-format none` and `deepseek-legacy` placements keep the
/// thinking block in `message.content` **with its tags** (issue #1447), and
/// the tags are family-specific: Qwen-style `<think>` / `</think>` and Gemma 4
/// `<|channel>` / `<channel|>`. Detected from the close marker, because a
/// generation prompt can prime the open one so that only the close appears in
/// the generated text.
///
/// The pair list is the same one [`strip_thinking`] removes, so the two cannot
/// disagree about which markers delimit a thinking block.
// Used by: routes/chat (non-streaming path, --reasoning-format)
#[must_use]
pub fn thinking_marker_pair(raw: &str) -> Option<(&'static str, &'static str)> {
    THINKING_MARKER_PAIRS.iter().copied().find(|(open, close)| {
        if *open == "<|content_thinking|>" {
            raw.contains(open) || has_inkling_primed_boundary(raw)
        } else {
            raw.contains(close)
        }
    })
}

/// The canonical marker pair whose CLOSE marker is `close` (#1470).
///
/// The streaming path learns which family it is in from the close marker the
/// prompt primed, exactly as [`thinking_marker_pair`] learns it from the close
/// marker present in the raw text. Both read the same table, so the streamed
/// delimiters and the non-streaming ones cannot disagree.
// Used by: routes/chat (streaming path, --reasoning-format)
#[must_use]
pub fn thinking_marker_pair_for_close(close: &str) -> Option<(&'static str, &'static str)> {
    THINKING_MARKER_PAIRS
        .iter()
        .copied()
        .find(|(_, candidate)| *candidate == close)
}

/// Rebuild the `--reasoning-format none` / `deepseek-legacy` content form:
/// the thinking block, tags included, followed by the answer.
///
/// Built from the already-cleaned `answer` rather than from the raw text,
/// because the raw text also carries the tool-call syntax the parser removed;
/// restoring it would report the same call twice, once as `message.content`
/// and once as `message.tool_calls`. Reconstructing from the extracted
/// `reasoning` also preserves the Gemma 4 `<|channel>` delimiters, which
/// [`clean_content_markers`] strips out of the raw form.
///
/// Falls back to `answer` unchanged when the generation carried no thinking
/// block or no recognizable marker pair, which is what both placements want:
/// with no thoughts there is nothing to keep.
///
/// A model that emitted visible text *before* opening a thinking block has
/// that text ordered after the block here; every family mlxcel supports opens
/// the block first (often primed by the generation prompt), so this has no
/// effect in practice.
// Used by: routes/chat (non-streaming path, --reasoning-format)
#[must_use]
pub fn content_with_thinking_block(raw: &str, answer: &str, reasoning: Option<&str>) -> String {
    match (thinking_marker_pair(raw), reasoning) {
        (Some((open, close)), Some(thoughts)) => {
            let gap = post_close_whitespace(raw, close);
            format!("{open}{thoughts}{close}{gap}{answer}")
        }
        _ => answer.to_owned(),
    }
}

/// The whitespace the model emitted between its close marker and its answer.
///
/// `answer` comes from the parser, which trims it, so rebuilding from
/// `{open}{thoughts}{close}{answer}` alone drops that run (#1470). It is real
/// model output, and `--reasoning-format none` exists to keep the generation
/// unparsed, so the streamed form (which passes the bytes through verbatim)
/// and the non-streaming form disagreed by exactly those bytes: a model
/// answering `</think>\n\n2 plus 2 equals 4.` streamed the two newlines and
/// reported the answer without them.
fn post_close_whitespace<'a>(raw: &'a str, close: &str) -> &'a str {
    let Some(start) = raw.find(close).map(|i| i + close.len()) else {
        return "";
    };
    let rest = &raw[start..];
    &rest[..rest.len() - rest.trim_start().len()]
}

/// One entry of the ordered format table [`parse_tool_calls`] walks.
///
/// Most format parsers read only the generated text. The two XML grammars that
/// spell an argument's type nowhere in their markup (MiniMax M2 and
/// Qwen3-Coder) also need the request's `tools` to type each value by its
/// declared schema, so the table carries both shapes rather than being an array
/// of one `fn(&str)` pointer type. The variant says only which arguments an
/// entry takes; dispatch is still the table order, top to bottom, and moving a
/// parser between the variants does not move it in that order.
enum FormatParser {
    /// Parses the text alone.
    Plain(fn(&str) -> Option<ToolCallParseResult>),
    /// Parses the text against the request's tool schemas.
    WithTools(fn(&str, Option<&[Tool]>) -> Option<ToolCallParseResult>),
    /// A parser that claims replies by a `<tool_call>` block (or MiniMax
    /// M2's `<invoke>`): it yields when the reply's first call is a bare
    /// `<function=` block, whose family owns the reply on the stream too
    /// (#3968).
    Wrapper(&'static FormatParser),
    /// The Granite 3.x `<|tool_call|>` list, which reads the text with its
    /// lists in place when it owns the reply (#4018).
    GraniteNative,
}

impl FormatParser {
    fn run(&self, text: &str, tools: Option<&[Tool]>) -> Option<ToolCallParseResult> {
        match self {
            Self::Plain(parse) => parse(text),
            Self::WithTools(parse) => parse(text, tools),
            Self::Wrapper(parser) => parser.run(text, tools),
            Self::GraniteNative => None,
        }
    }
}

/// MiniMax M2, which [`parse_tool_calls`] also names when it gives the reply
/// to M2 ahead of the other `<tool_call>` parsers.
static MINIMAX_M2: FormatParser = FormatParser::WithTools(formats::try_minimax_m2);

/// Where a reasoning block still open at the end of `text` starts:
/// `(open_at, body_at)`, the byte offsets of its open marker and of its body.
/// `primed` means the prompt opened one, so the text starts inside it until
/// the first close marker; an unclosed primed block is `(0, 0)`.
///
/// Walks the same marker pairs [`strip_thinking`] removes, the way it pairs
/// them: a close with no open before it ends a primed block, and an open is
/// closed only by its own family's close.
fn unclosed_reasoning(text: &str, primed: bool) -> Option<(usize, usize)> {
    let earliest_close = |from: usize| {
        THINKING_MARKER_PAIRS
            .iter()
            .filter(|(open, _)| {
                *open != "<|content_thinking|>" || has_inkling_primed_boundary(text)
            })
            .filter_map(|(_, close)| text[from..].find(close).map(|i| from + i + close.len()))
            .min()
    };
    let mut pos = 0usize;
    // The block the scan is inside: (open_at, body_at, its close marker, or
    // `None` for a primed block any family's close ends).
    let mut inside: Option<(usize, usize, Option<&str>)> = primed.then_some((0, 0, None));
    // Next occurrence of each pair's open marker at or after the scan
    // position, re-searched only once the scan has moved past it, so an
    // output with many blocks is scanned once per pair rather than once per
    // pair per block.
    let mut next_open: [Option<Option<usize>>; THINKING_MARKER_PAIRS.len()] =
        [None; THINKING_MARKER_PAIRS.len()];
    if !primed {
        // `strip_thinking`'s primed pass: a close before any open ends a
        // block the prompt opened.
        let first_open = THINKING_MARKER_PAIRS
            .iter()
            .filter_map(|(open, _)| text.find(open))
            .min()
            .unwrap_or(text.len());
        if let Some(end) = earliest_close(0).filter(|&end| end <= first_open) {
            pos = end;
        }
    }
    loop {
        match inside {
            Some((open_at, body_at, close)) => {
                let end = match close {
                    Some(close) => text[body_at..]
                        .find(close)
                        .map(|i| body_at + i + close.len()),
                    None => earliest_close(body_at),
                };
                match end {
                    Some(end) => {
                        pos = end;
                        inside = None;
                    }
                    None => return Some((open_at, body_at)),
                }
            }
            None => {
                let (at, open, close) = THINKING_MARKER_PAIRS
                    .iter()
                    .zip(next_open.iter_mut())
                    .filter_map(|(&(open, close), cached)| {
                        if cached.is_none_or(|found| found.is_some_and(|at| at < pos)) {
                            *cached = Some(text[pos..].find(open).map(|i| pos + i));
                        }
                        cached.flatten().map(|at| (at, open, close))
                    })
                    .min_by_key(|&(at, open, _)| (at, std::cmp::Reverse(open.len())))?;
                inside = Some((at, at + open.len(), Some(close)));
            }
        }
    }
}

/// The tool-call block that ends an unclosed reasoning body, if the body ends
/// with a complete one and nothing but whitespace after it (#3209 rule 3).
///
/// The block starts at the last open marker before the trailing end marker,
/// and must not contain another end marker: a block followed by more text,
/// including a second end marker, was reasoning, as
/// [`StreamFilter`](super::stream_filter::StreamFilter) decides it.
fn tail_tool_block(body: &str) -> Option<&str> {
    let (opens, closes) = super::stream_filter::reasoning_tool_markers();
    let trimmed = body.trim_end();
    let close = closes
        .iter()
        .filter(|close| trimmed.ends_with(**close))
        .max_by_key(|close| close.len())?;
    let before_close = &trimmed[..trimmed.len() - close.len()];
    // The opener that ends last starts the block; on a tie (MiniMax M3's
    // namespaced `<tool_call>` ends where its embedded Hermes tag ends), the
    // longer one.
    let (open_at, open_end) = opens
        .iter()
        .filter_map(|open| before_close.rfind(open).map(|at| (at, at + open.len())))
        .max_by_key(|&(at, end)| (end, std::cmp::Reverse(at)))?;
    let inner = &before_close[open_end..];
    if closes.iter().any(|close| inner.contains(close)) {
        return None;
    }
    Some(&trimmed[open_at..])
}

/// Markers of the families that route their own channels (Kimi K3 XTML,
/// Harmony, Muse / ATEM, Inkling). A primed reasoning output that never
/// closes still reaches their parsers whole, as before #3209, so their
/// channel routing is unchanged.
const OWN_CHANNEL_MARKERS: &[&str] = &[
    "<|open|>",
    "<|close|>",
    "<|channel|>",
    "<|message|>",
    "<|start|>assistant",
    "<atem:",
    "<|message_model|>",
    "<|content_invoke_tool_json|>",
];

/// The text the format parsers see: thinking blocks removed, and a reasoning
/// block still open at the end reduced to the tool call it ends with, if any
/// (#3209 rules 3 and 4). Balanced blocks, and an example call inside them,
/// are removed whole by [`strip_thinking`] (rules 1 and 2).
///
/// With `seam`, a removed block that keeps a Granite wrapper tag from forming
/// leaves a [`THINKING_SEAM`] ([`strip_thinking_with`]).
fn strip_reasoning(raw_output: &str, primed_open_thinking: bool, seam: bool) -> String {
    let Some((open_at, body_at)) = unclosed_reasoning(raw_output, primed_open_thinking) else {
        return strip_thinking_with(raw_output, seam);
    };
    let primed_unclosed = open_at == 0 && body_at == 0;
    if primed_unclosed && OWN_CHANNEL_MARKERS.iter().any(|m| raw_output.contains(m)) {
        return strip_thinking_with(raw_output, seam);
    }
    // A primed block that never closes is the whole output; `strip_thinking`
    // finds no marker in it and would hand all of it to the parsers.
    let mut visible = if primed_unclosed {
        String::new()
    } else {
        strip_thinking_with(raw_output, seam)
    };
    if let Some(call) = tail_tool_block(&raw_output[body_at..]) {
        visible.push_str(call);
    }
    visible
}

/// Parse model output for tool calls, trying each known format in order.
///
/// `tools` is the set of tools that were passed in the request.  When
/// provided, the parser will filter out any calls to functions not in
/// the tool set.
///
/// Returns a `ToolCallParseResult` which may contain zero or more parsed
/// calls.
///
/// This is [`parse_tool_calls_with_context`] for a prompt that did not prime
/// an open reasoning block.
pub fn parse_tool_calls(raw_output: &str, tools: Option<&[Tool]>) -> ToolCallParseResult {
    parse_tool_calls_with_context(raw_output, tools, false)
}

/// [`parse_tool_calls`] with the reasoning state the prompt left open
/// (#3209).
///
/// A tool call inside a reasoning block is reasoning text unless it ends the
/// output:
///
/// 1. A call in a reasoning block that closes later is never executed.
/// 2. A reasoning close also ends a call block still open inside it.
/// 3. A complete call that ends an unclosed reasoning block (explicit open,
///    or `primed_open_thinking`), with only whitespace after it, is executed.
/// 4. Anything else inside an unclosed reasoning block is reasoning.
///
/// The streaming [`StreamFilter`](super::stream_filter::StreamFilter) holds
/// the same blocks back and releases them as reasoning by the same rules, so
/// `reasoning_content` and the executed calls agree across both paths.
/// Harmony, Muse/ATEM, Inkling and Kimi K3 route their own channels and are
/// unchanged.
///
/// Used by: `routes::chat` (both paths), `routes::responses`,
/// `routes::responses_run`, `routes::responses_mcp_loop`, `routes::anthropic`
/// (both paths) and `in_process::chat` (`mlxcel run`), with the primed state
/// each computes for its stream filter.
pub fn parse_tool_calls_with_context(
    raw_output: &str,
    tools: Option<&[Tool]>,
    primed_open_thinking: bool,
) -> ToolCallParseResult {
    parse_with_origins(raw_output, tools, primed_open_thinking, |_| {})
}

/// Streaming routes keep origins alongside the final parse, not in the public call records.
pub(crate) fn parse_tool_calls_for_stream(
    raw_output: &str,
    tools: Option<&[Tool]>,
    primed_open_thinking: bool,
) -> (ToolCallParseResult, Vec<usize>) {
    let mut origins = Vec::new();
    let parsed = parse_with_origins(raw_output, tools, primed_open_thinking, |start| {
        origins.push(start);
    });
    (parsed, origins)
}

/// Split Qwen4's masked output into visible spans before scanning for Inkling
/// frames. Inkling's preserved frame terminators cannot close Qwen4 reasoning.
fn qwen4_inkling_spans(text: &str, primed: bool) -> Vec<(usize, &str)> {
    let (open, close) = THINKING_MARKER_PAIRS[0];
    let mut spans = Vec::new();
    let mut pos = 0;
    match text.find(close) {
        Some(end) if primed || text.find(open).is_none_or(|start| end < start) => {
            pos = end + close.len();
        }
        None if primed => return spans,
        _ => {}
    }
    while let Some(start) = text[pos..].find(open) {
        let start = pos + start;
        spans.push((pos, &text[pos..start]));
        let body = start + open.len();
        let Some(end) = text[body..].find(close) else {
            return spans;
        };
        pos = body + end + close.len();
    }
    spans.push((pos, &text[pos..]));
    spans
}

fn parse_with_origins(
    raw_output: &str,
    tools: Option<&[Tool]>,
    primed_open_thinking: bool,
    mut record_origin: impl FnMut(usize),
) -> ToolCallParseResult {
    // Inkling (#3228) closes thinking and invoke messages with the same
    // `<|end_message|>`, so its calls are taken from the raw output before the
    // thinking pass, which would otherwise pair a thinking open with the
    // close of a later call. Qwen4 can first exclude reasoning using its own
    // control markers. The remaining text goes through the usual cleanup.
    // A Qwen4 reply whose tool-call delimiters follow control-id provenance
    // (#3933) can hold a call only inside a structural `<tool_call>` block:
    // every other family's call grammar there is text the model spelled.
    let qwen4_tool_calls = crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance();
    let mut qwen4_visible = None;
    if !qwen4_tool_calls && raw_output.contains(inkling::INVOKE) {
        let qwen4 = crate::server::qwen4_output_markers::has_qwen4_parse_provenance();
        let spans = if qwen4 {
            qwen4_inkling_spans(raw_output, primed_open_thinking)
        } else {
            vec![(0, raw_output)]
        };
        let names = tools.map(|tools| tools.iter().map(|t| t.function.name.as_str()).collect());
        let (calls, rest, errors) = inkling::extract_calls(spans, |call, start| {
            if let Some(names) = &names {
                let Some(name) = resolve_tool_name(&call.name, names) else {
                    return false;
                };
                call.name = name.to_string();
            }
            record_origin(start);
            true
        });
        if !calls.is_empty() || (declares_tools(tools) && !errors.is_empty()) {
            return report_errors(
                ToolCallParseResult {
                    errors,
                    format: Some(ToolCallFormat::Inkling),
                    tool_calls: calls,
                    content: clean_content_markers(strip_thinking(&rest).trim()),
                    reasoning_content: None,
                },
                tools,
            );
        }
        if qwen4 {
            qwen4_visible = Some(rest);
        }
    }

    // Strip thinking blocks first; an unclosed one keeps only a tail call.
    // A reply that spells the seam character itself gets no seam, so the
    // cleanup never drops a character the model wrote (#4019).
    let seam = !raw_output.contains(THINKING_SEAM);
    let cleaned = match qwen4_visible {
        Some(visible) => strip_thinking(&visible),
        None => strip_reasoning(raw_output, primed_open_thinking, seam),
    };
    let _seams = SeamScope::enter(seam && cleaned.contains(THINKING_SEAM));
    let text = cleaned.trim();

    if text.is_empty() {
        // All generation was thinking-channel content (common when the Gemma 4
        // generation prompt primes an open `<|channel>thought\n` and the
        // model fills it for the whole window). Returning the raw bytes here
        // would leak every token of reasoning into the user-visible content;
        // return empty content instead so the response is a clean "model
        // thought but produced no answer" rather than a wall of `<|channel>`
        // markers.
        return ToolCallParseResult::none(String::new());
    }

    // Kimi K3's XTML markers are unique to it (`<|open|>TAG<|sep|>`), so it
    // declines cleanly on every other family's output and can run first. Like
    // Harmony below it owns the whole stream: it routes the `response` channel
    // to `content` and the `tools` section to tool calls, so returning its
    // result unconditionally is what keeps XTML markup out of the content on
    // the no-tool-call path.
    if !qwen4_tool_calls
        && let Some(result) = formats::try_kimi_k3(text).or_else(|| formats::try_harmony(text))
    {
        return finish_parse(result, tools);
    }

    // Granite 3.x `<|tool_call|>` lists (#4018): the stream suppresses each
    // one through the end of its JSON value whichever family owns the reply,
    // so the other parsers read the text without them. A list that is the
    // reply's first call is parsed from the full text at Granite's place in
    // the order below.
    let granite_first = !qwen4_tool_calls && granite_native::owns_reply(text);
    let without_granite_lists;
    let full_text = text;
    let text = if qwen4_tool_calls {
        text
    } else {
        // In a reply the list does not own, a marker inside another
        // family's call block is that call's text on the stream, so only the
        // lists outside those blocks are dropped and a call that quotes the
        // marker in its arguments keeps them.
        without_granite_lists = if granite_first {
            granite_native::strip_regions(text)
        } else {
            granite_native::strip_unowned_regions(text)
        };
        without_granite_lists.trim()
    };

    // A Mistral `[TOOL_CALLS]` call with only prose before it owns the
    // reply: the streamer reads everything after the marker as Mistral
    // calls, and the stream filter suppresses it as one region through the
    // next exit marker, so another family's markup after the call is neither
    // a call nor content (#4019). The prose before it is content (#4038).
    if !qwen4_tool_calls
        && let Some(at) = formats::mistral_call_start(text)
        && let Some(mut result) = formats::try_mistral_bracket(&text[at..])
            .or_else(|| formats::try_mistral_nemo(&text[at..]))
            .filter(ToolCallParseResult::has_tool_calls)
    {
        let region = &text[at + formats::TOOL_CALLS_MARKER.len()..];
        let after = function_tags::later_family_region_end(region).map_or("", |end| &region[end..]);
        result.content = clean_content_markers(&format!("{}{after}", &text[..at]));
        return finish_parse(result, tools);
    }

    // Namespaced grammars precede the generic parsers whose markers they embed.
    // GLM and Hermes also share wrappers; GLM declines Hermes JSON bodies.
    use FormatParser::{GraniteNative, Plain, WithTools, Wrapper};
    let parsers: &[FormatParser] = &[
        Plain(atem::try_atem),
        Plain(deepseek_v4::try_deepseek_v4),
        WithTools(formats::try_minimax_m3),
        Wrapper(&WithTools(formats::try_glm47)),
        WithTools(formats::try_longcat),
        GraniteNative, // <|tool_call|>[{..}]: Granite 3.x's own list
        Wrapper(&Plain(formats::try_granite)), // <response><tool_call>: more specific than bare Hermes
        Plain(formats::try_gemma4), // <|tool_call>call:...: pipe-delimited, before Hermes
        Plain(formats::try_function_gemma), // <start_function_call>call:... (distinct markers from Gemma 4)
        Wrapper(&Plain(formats::try_hermes)), // <tool_call>: Hermes/Qwen/DeepSeek
        Wrapper(&MINIMAX_M2), // <invoke name=...><parameter name=...>...</parameter></invoke>
        WithTools(formats::try_minicpm5), // <function name=...><param name=...>...</param></function>
        Plain(formats::try_kimi_k2), // <|tool_calls_section_begin|>...<|tool_calls_section_end|>
        // [TOOL_CALLS]NAME[ARGS]{json}; declines (returns None) without [ARGS], so the
        // older JSON-array format below still falls through to try_mistral_nemo.
        Plain(formats::try_mistral_bracket),
        Plain(formats::try_mistral_nemo), // [TOOL_CALLS]
        // <function=name>{json} and <function=name><parameter=key>val</parameter>:
        // the reply's first deciding `<function=` call picks one of the two
        // (`function_tags`), the way the stream filter does.
        WithTools(function_tags::try_functionary_reply),
        WithTools(function_tags::try_qwen3_coder_reply),
        Plain(formats::try_functionary_v32), // >>>name\n
        // <|tool_call_start|>[func(arg=value)]<|tool_call_end|> — pythonic, before generic JSON
        Plain(formats::try_pythonic),
        Plain(formats::try_llama3), // {"name": ..., "parameters": ...}
        Plain(formats::try_generic_json), // {"name": ..., "arguments": ...}
        Plain(formats::try_command_r), // Action: / Action Input: is the least specific
    ];
    // The bodies a structural Qwen `<tool_call>` can carry. Spelled
    // `<tool_call>` and stray `<function=` text is already masked.
    let qwen4_parsers: &[FormatParser] = &[
        Plain(formats::try_hermes),
        Plain(formats::try_functionary_v31),
        WithTools(formats::try_qwen3_coder),
    ];
    let parsers = if qwen4_tool_calls {
        qwen4_parsers
    } else {
        parsers
    };

    // A reply whose first call is a bare `<function=` block belongs to that
    // block's family even when a `<tool_call>` follows: the stream filter
    // has already suppressed the block by then (#3968).
    let bare_first = !qwen4_tool_calls
        && declares_tools(tools)
        && function_tags::bare_call_owns_reply(text, tools);
    // A first `<invoke name=` before any `<tool_call>` gives the reply to
    // MiniMax M2 ahead of the other `<tool_call>` parsers, as the stream
    // suppresses it as a call before a `<tool_call>` arrives (#3973).
    // Only an invoke that yields a declared call is a call attempt: one in
    // prose ("write <invoke name=NAME>") leaves a later `<tool_call>` to
    // its parser, as a bare block without a call does (#3968); only the
    // content then differs from the stream's.
    let invoke_first = !qwen4_tool_calls
        && declares_tools(tools)
        && wrapper_tags::invoke_first(text)
        && minimax_m2_names_a_declared_tool(text, tools);
    // A first `<tool_call>` wrapping `<function=` is the reply's first call:
    // the incremental streamer has streamed it, and the stream filter has
    // decided its family, before a later `<invoke name=` arrives, so MiniMax
    // M2 does not take the reply from it (#3973 security review).
    let wrapped_function_first = !qwen4_tool_calls
        && declares_tools(tools)
        && !wrapper_tags::invoke_first(text)
        && function_tags::first_function_call(text, tools).is_some_and(|first| !first.bare);

    // A request without tools never fails, so a parser that only rejected
    // regions falls through to the plain-content path, as does an
    // undelimited Pythonic match whose names are all undeclared: that scan
    // claims `[name(...)]` anywhere in prose, which is not a call attempt.
    for parser in parsers {
        if let Wrapper(inner) = parser {
            let minimax = std::ptr::eq(*inner, &MINIMAX_M2);
            if bare_first || (invoke_first && !minimax) || (wrapped_function_first && minimax) {
                continue;
            }
        }
        let parsed = match parser {
            GraniteNative if granite_first => {
                granite_native::try_granite_native(full_text, clean_content_markers)
            }
            GraniteNative => None,
            _ => parser.run(text, tools),
        };
        let Some(result) = parsed else {
            continue;
        };
        if !result.has_tool_calls() && (!declares_tools(tools) || result.errors.is_empty()) {
            continue;
        }
        let result = finish_parse(result, tools);
        if result.tool_calls.is_empty() && is_prose_pythonic_match(&result, text) {
            continue;
        }
        return result;
    }

    // No tool calls found: return cleaned content (thinking blocks and
    // model-specific markers stripped) so callers never see raw control tokens.
    let (content, reasoning_content) = atem::split_muse_channels(text);
    let mut result = ToolCallParseResult::none(clean_content_markers(&content));
    result.reasoning_content = reasoning_content;
    result
}

/// Whether MiniMax M2 parses at least one call naming a declared tool.
fn minimax_m2_names_a_declared_tool(text: &str, tools: Option<&[Tool]>) -> bool {
    let Some(parsed) = formats::try_minimax_m2(text, tools) else {
        return false;
    };
    let names = tools
        .unwrap_or_default()
        .iter()
        .map(|tool| tool.function.name.as_str())
        .collect();
    parsed
        .tool_calls
        .iter()
        .any(|call| resolve_tool_name(&call.name, &names).is_some())
}

/// Apply request-level validation and log diagnostics once, after format selection.
fn finish_parse(mut result: ToolCallParseResult, tools: Option<&[Tool]>) -> ToolCallParseResult {
    result.content = owner_content(result.content);
    // A seam can land inside a call's text (a `<think>` block in an argument
    // string): the call keeps what the model wrote around the block.
    if SEAMED_PARSE.get() {
        for call in &mut result.tool_calls {
            for field in [&mut call.name, &mut call.arguments] {
                if let std::borrow::Cow::Owned(clean) = without_seams(field) {
                    *field = clean;
                }
            }
        }
    }
    if let Some(tools) = tools {
        let names = tools
            .iter()
            .map(|tool| tool.function.name.as_str())
            .collect();
        result.tool_calls.retain_mut(|call| {
            if let Some(name) = resolve_tool_name(&call.name, &names) {
                call.name = name.to_string();
                true
            } else {
                result.errors.push(format!("{UNKNOWN_TOOL}{}", call.name));
                false
            }
        });
    }
    report_errors(result, tools)
}

/// The owning family's content without what the stream filter suppresses
/// whichever family owns the reply (#4019): a DeepSeek-V4 DSML block that
/// held no DSML call (outside Qwen4 tool-call provenance, where it is text
/// the model wrote), and any [`THINKING_SEAM`].
fn owner_content(content: String) -> String {
    let dsml = !crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance()
        && (content.contains(deepseek_v4::DSML_BLOCK_OPEN)
            || content.contains(deepseek_v4::DSML_BLOCK_CLOSE));
    let content = match without_seams(&content) {
        std::borrow::Cow::Owned(clean) => clean,
        std::borrow::Cow::Borrowed(_) => content,
    };
    if !dsml {
        return content;
    }
    strip_blocks(
        &content,
        deepseek_v4::DSML_BLOCK_OPEN,
        deepseek_v4::DSML_BLOCK_CLOSE,
    )
    .trim()
    .to_string()
}

fn declares_tools(tools: Option<&[Tool]>) -> bool {
    tools.is_some_and(|tools| !tools.is_empty())
}

/// An undelimited Pythonic scan whose only rejections are undeclared names.
fn is_prose_pythonic_match(result: &ToolCallParseResult, text: &str) -> bool {
    result.format == Some(ToolCallFormat::Pythonic)
        && !text.contains(formats::PYTHONIC_OPEN)
        && result
            .errors
            .iter()
            .all(|error| error.starts_with(UNKNOWN_TOOL))
}

const UNKNOWN_TOOL: &str = "unknown tool ";

fn report_errors(mut result: ToolCallParseResult, tools: Option<&[Tool]>) -> ToolCallParseResult {
    if !declares_tools(tools) {
        result.errors.clear();
    } else if let Some(format) = result.format {
        for error in &result.errors {
            tracing::warn!(%format, %error, "Rejected tool call");
        }
    }
    result
}

/// The name the request accepts for a call, or `None` when it drops
/// the call. A bare name that matches a registered tool is kept; otherwise
/// the leading namespace segment (e.g. `functions.`) is stripped and the rest
/// kept when it matches. Shared with the incremental streamer (#2396) so a
/// streamed call carries the name the final parse reports.
pub(super) fn resolve_tool_name<'a>(
    name: &'a str,
    tool_names: &std::collections::HashSet<&str>,
) -> Option<&'a str> {
    if tool_names.contains(name) {
        return Some(name);
    }
    let (_, stripped) = name.split_once('.')?;
    tool_names.contains(stripped).then_some(stripped)
}

/// Generate a unique tool call ID in the format `call_` + random alphanumeric.
pub fn generate_tool_call_id() -> String {
    let id = uuid::Uuid::new_v4().to_string().replace('-', "");
    format!("call_{}", &id[..24])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::types::request::{FunctionDefinition, Tool};

    #[test]
    fn strip_hermes_blocks_drops_closed_unclosed_and_stray_tags() {
        assert_eq!(strip_hermes_tool_blocks("plain text"), "plain text");
        assert_eq!(
            strip_hermes_tool_blocks("a<tool_call>{}</tool_call>b"),
            "ab"
        );
        assert_eq!(strip_hermes_tool_blocks("a<tool_call>{\"x\":"), "a");
        assert_eq!(strip_hermes_tool_blocks("a</tool_call>b"), "ab");
        assert_eq!(
            strip_hermes_tool_blocks("</tool_call>x<tool_call>{}</tool_call>y"),
            "xy"
        );
    }

    fn make_tool(name: &str) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        }
    }

    #[test]
    fn parse_hermes_format() {
        let output =
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn parse_with_thinking_blocks() {
        let output = r#"<think>Let me check the weather API.</think>
<tool_call>{"name": "get_weather", "arguments": {"location": "Tokyo"}}</tool_call>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn parse_filters_unknown_tools() {
        let output = r#"<tool_call>{"name": "unknown_fn", "arguments": {}}</tool_call>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn prose_and_undelimited_calls_without_a_tool_region_stay_content() {
        let tools = [make_tool("known")];
        for text in ["Count them with [len(items)] in Python.", "[len(items)]"] {
            let result = parse_tool_calls(text, Some(&tools));
            assert!(!result.failed("stop"), "{text}: {result:?}");
            assert!(result.tool_calls.is_empty());
            assert!(result.errors.is_empty(), "{text}: {result:?}");
            assert_eq!(result.content, text);
        }
        // Without declared tools nothing is a failure, and the text around a
        // malformed region stays content.
        let result = parse_tool_calls(r#"visible <tool_call>{"name":1}</tool_call>"#, None);
        assert!(!result.failed("stop"));
        assert!(result.content.contains("visible"));
    }

    #[test]
    fn rejected_calls_only_fail_complete_generations_without_a_usable_call() {
        let tools = [make_tool("known")];
        let invalid = r#"<tool_call>{"name":1}</tool_call>"#;
        let valid = r#"<tool_call>{"name":"known","arguments":{}}</tool_call>"#;
        for body in [
            invalid,
            r#"<tool_call>{"name":"known","arguments":[1]}</tool_call>"#,
            // A block the reply ends in before its arguments: the streamer
            // never started it. One that ends after them keeps the started
            // call (#4019).
            r#"<tool_call>{"name":"known""#,
            "<tool_call>not JSON</tool_call>",
        ] {
            let result = parse_tool_calls(&format!("visible {body}"), Some(&tools));
            assert!(result.failed("stop"), "{body}: {result:?}");
            assert!(!result.failed("length"));
            assert_eq!(result.content.trim(), "visible");
        }
        let started = parse_tool_calls(
            r#"visible <tool_call>{"name":"known","arguments":{}"#,
            Some(&tools),
        );
        assert_eq!(started.tool_calls.len(), 1);
        assert!(!started.failed("stop"));
        let mixed = parse_tool_calls(&format!("{invalid}{valid}"), Some(&tools));
        assert_eq!(mixed.errors.len(), 1);
        assert_eq!(mixed.tool_calls.len(), 1);
        assert!(!mixed.failed("stop"));

        let unknown = r#"<tool_call>{"name":"other","arguments":{}}</tool_call>"#;
        let result = parse_tool_calls(unknown, Some(&tools));
        assert_eq!(result.errors, ["unknown tool other"]);
        assert!(result.failed("stop"));
        assert!(!parse_tool_calls(invalid, None).failed("stop"));
        assert!(!parse_tool_calls(invalid, Some(&[])).failed("stop"));
    }

    #[test]
    fn parse_no_tools_provided_accepts_all() {
        let output = r#"<tool_call>{"name": "any_fn", "arguments": {"x": 1}}</tool_call>"#;
        let result = parse_tool_calls(output, None);
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "any_fn");
    }

    #[test]
    fn parse_plain_text_returns_none() {
        let output = "Hello, how can I help you?";
        let result = parse_tool_calls(output, None);
        assert!(!result.has_tool_calls());
        assert_eq!(result.content, output);
    }

    #[test]
    fn parse_mistral_nemo_format() {
        let output = r#"[TOOL_CALLS] [{"name": "search", "arguments": {"query": "rust"}}]"#;
        let tools = vec![make_tool("search")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "search");
        // Regression: the old JSON-array format must still resolve to
        // MistralNemo, proving try_mistral_bracket correctly falls through.
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::MistralNemo)
        );
    }

    #[test]
    fn parse_mistral_bracket_format() {
        let output = r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Mistral)
        );
    }

    #[test]
    fn parse_mistral_bracket_filters_unknown_tools() {
        let output = r#"[TOOL_CALLS]unknown_fn[ARGS]{}"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_functionary_v31_format() {
        let output = r#"<function=get_weather>{"location": "Berlin"}</function>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn parse_generic_json_format() {
        let output = r#"{"name": "calc", "arguments": {"expr": "2+2"}}"#;
        let tools = vec![make_tool("calc")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "calc");
    }

    #[test]
    fn parse_command_r_format() {
        let output = "Action: search\nAction Input: {\"query\": \"rust\"}";
        let tools = vec![make_tool("search")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "search");
    }

    #[test]
    fn parse_granite_format() {
        let output = r#"<response><tool_call>{"name": "get_info", "arguments": {"id": 42}}</tool_call></response>"#;
        let tools = vec![make_tool("get_info")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_info");
    }

    #[test]
    fn parse_deepseek_format_via_hermes() {
        // DeepSeek uses <tool_call> (Hermes style) after <think> blocks
        let output = "<think>Reasoning step.</think>\n<tool_call>{\"name\": \"fn\", \"arguments\": {\"k\": \"v\"}}</tool_call>";
        let tools = vec![make_tool("fn")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "fn");
    }

    #[test]
    fn parse_pythonic_single_quoted_literals() {
        let output = "<|tool_call_start|>[get_weather(location='Warsaw', verbose=True, fallback=None)]<|tool_call_end|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({"location": "Warsaw", "verbose": true, "fallback": null})
        );
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Pythonic)
        );
    }

    #[test]
    fn parse_gemma4_format() {
        let output = "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Tokyo");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Gemma4)
        );
    }

    #[test]
    fn parse_gemma4_filters_unknown_tools() {
        let output = "<|tool_call>call:unknown_fn{key:<|\"|>val<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    // -- Function-calling Gemma --

    #[test]
    fn parse_function_gemma_format() {
        let output = "<start_function_call>call:get_weather{location:<escape>Tokyo<escape>}<end_function_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Tokyo");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::FunctionGemma)
        );
    }

    #[test]
    fn parse_function_gemma_filters_unknown_tools() {
        let output =
            "<start_function_call>call:unknown_fn{key:<escape>val<escape>}<end_function_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_function_gemma_not_confused_with_gemma4() {
        // Regression guard: both formats share the `call:name{...}` call
        // syntax but use distinct wrapper markers and string escaping, so
        // neither parser must claim the other's output.
        let gemma4_output = "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(gemma4_output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Gemma4)
        );

        let function_gemma_output = "<start_function_call>call:get_weather{location:<escape>Tokyo<escape>}<end_function_call>";
        let result = parse_tool_calls(function_gemma_output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::FunctionGemma)
        );
    }

    #[test]
    fn parse_granite_takes_precedence_over_hermes() {
        // Granite format wraps in <response>; must be matched by Granite handler, not Hermes
        let output =
            r#"<response><tool_call>{"name": "fn", "arguments": {}}</tool_call></response>"#;
        let tools = vec![make_tool("fn")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Granite)
        );
    }

    #[test]
    fn generate_tool_call_id_format() {
        let id = generate_tool_call_id();
        assert!(id.starts_with("call_"));
        assert_eq!(id.len(), 29); // "call_" (5) + 24 hex chars
    }

    #[test]
    fn strip_thinking_removes_think_blocks() {
        let input = "<think>reasoning here</think>actual content";
        let result = strip_thinking(input);
        assert_eq!(result, "actual content");
    }

    #[test]
    fn strip_thinking_handles_multiple_blocks() {
        let input = "<think>first</think>middle<think>second</think>end";
        let result = strip_thinking(input);
        assert_eq!(result, "middleend");
    }

    #[test]
    fn strip_thinking_handles_unclosed_tag() {
        let input = "<think>unclosed thinking";
        let result = strip_thinking(input);
        assert_eq!(result, "");
    }

    #[test]
    fn strip_thinking_passes_through_no_tags() {
        let input = "no thinking tags here";
        let result = strip_thinking(input);
        assert_eq!(result, input);
    }

    // -- Gemma 4 channel/thinking block stripping --

    #[test]
    fn strip_thinking_removes_gemma4_channel() {
        let input = "<|channel>thought\nI should search.<channel|>actual content";
        let result = strip_thinking(input);
        assert_eq!(result, "actual content");
    }

    #[test]
    fn strip_thinking_handles_unclosed_channel() {
        let input = "<|channel>thought\nunclosed channel";
        let result = strip_thinking(input);
        assert_eq!(result, "");
    }

    #[test]
    fn strip_thinking_handles_both_think_and_channel() {
        let input = "<think>think block</think><|channel>thought\nchannel block<channel|>final";
        let result = strip_thinking(input);
        assert_eq!(result, "final");
    }

    #[test]
    fn strip_thinking_primed_qwen_close_only() {
        // Prompt-primed `<think>\n`: the model output carries only the closing
        // `</think>` (no opening `<think>`), so the close-only block must be
        // stripped the same way the primed Gemma 4 `<channel|>` case is. This
        // matches the responses/anthropic split and chat's streaming filter.
        let input = "reasoning text</think>\n\nHello!";
        let result = strip_thinking(input);
        assert_eq!(result, "\n\nHello!");
    }

    #[test]
    fn clean_structural_tokens_handles_inkling_thinking_and_answer_wrappers() {
        let raw = concat!(
            "<|content_thinking|>Plan.<|end_message|>",
            "<|message_model|><|content_text|>Answer.<|end_message|>"
        );
        assert_eq!(clean_structural_tokens(raw), "Answer.");
    }

    #[test]
    fn clean_structural_tokens_handles_primed_inkling_close() {
        let raw = "Plan from prompt-open scratchpad.<|end_message|><|message_model|><|content_text|>Answer.";
        assert_eq!(clean_structural_tokens(raw), "Answer.");
    }

    #[test]
    fn clean_structural_tokens_preserves_inkling_answer_closed_by_end_message() {
        let raw = "<|message_model|><|content_text|>Answer.<|end_message|>";
        assert_eq!(clean_structural_tokens(raw), "Answer.");
        assert_eq!(thinking_marker_pair(raw), None);
    }

    #[test]
    fn consecutive_inkling_text_segments_keep_the_published_empty_join() {
        let raw = concat!(
            "<|message_model|><|content_text|>First <|end_message|>",
            "<|message_model|><|content_text|>second.<|end_message|>"
        );
        assert_eq!(clean_structural_tokens(raw), "First second.");
        assert_eq!(thinking_marker_pair(raw), None);
    }

    #[test]
    fn clean_structural_tokens_primed_qwen_close_only() {
        // The full non-streaming content path: a primed `<think>` close-only
        // output yields the clean answer, not the leaked reasoning + marker.
        let cleaned = clean_structural_tokens("reasoning text</think>\n\nHello!");
        assert_eq!(cleaned, "Hello!");
    }

    #[test]
    fn clean_structural_tokens_splits_muse_recipient_channels() {
        let raw = concat!(
            "to=self<|message|>The image is orange.<|eom|>",
            "<|start|>assistant to=user<|message|>orange<|eot|>"
        );
        assert_eq!(clean_structural_tokens(raw), "orange");
    }

    #[test]
    fn tool_enabled_muse_final_answer_splits_recipient_channels() {
        let raw = concat!(
            "to=self<|message|>Use the tool result.<|eom|>",
            "<|start|>assistant to=user<|message|>Seoul is sunny.<|eot|>"
        );
        let tools = vec![make_tool("get_weather")];
        let parsed = parse_tool_calls(raw, Some(&tools));
        assert!(!parsed.has_tool_calls());
        assert_eq!(parsed.content, "Seoul is sunny.");
        assert_eq!(
            parsed.reasoning_content.as_deref(),
            Some("Use the tool result.")
        );
    }

    // -- Gemma 4 full-path parse tests --

    #[test]
    fn gemma4_thinking_only() {
        let output = "<|channel>thought\nI should search.<channel|><turn|>";
        let result = parse_tool_calls(output, None);
        assert!(!result.has_tool_calls());
        assert_eq!(result.content, "");
    }

    #[test]
    fn gemma4_thinking_then_content() {
        let output = "<|channel>thought\nPlanning.<channel|>Here is the answer.<turn|>";
        let result = parse_tool_calls(output, None);
        assert!(!result.has_tool_calls());
        assert_eq!(result.content, "Here is the answer.");
    }

    #[test]
    fn gemma4_thinking_then_tool_call() {
        let output = "<|channel>thought\nI need to search.<channel|>\
                       <|tool_call>call:web_search{query:<|\"|>rust<|\"|>}<tool_call|><turn|>";
        let tools = vec![make_tool("web_search")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "web_search");
        assert_eq!(result.content, "");
    }

    #[test]
    fn gemma4_content_then_tool_call() {
        let output = "Let me search.\
                       <|tool_call>call:web_search{query:<|\"|>rust<|\"|>}<tool_call|><turn|>";
        let tools = vec![make_tool("web_search")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.content, "Let me search.");
    }

    #[test]
    fn gemma4_multiple_tool_calls() {
        let output = "<|tool_call>call:search{query:<|\"|>rust<|\"|>}<tool_call|>\
                       <|tool_call>call:calc{expr:<|\"|>2+2<|\"|>}<tool_call|><turn|>";
        let tools = vec![make_tool("search"), make_tool("calc")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "calc");
    }

    #[test]
    fn gemma4_strips_trailing_turn() {
        // Content followed by <turn|> with no tool calls
        let output = "Here is the answer.<turn|>";
        let result = parse_tool_calls(output, None);
        assert!(!result.content.contains("<turn|>"));
        assert_eq!(result.content, "Here is the answer.");
    }

    #[test]
    fn gemma4_strips_trailing_turn_with_tools() {
        // Content + tool call + <turn|> — content must not contain <turn|>
        let output = "Content<|tool_call>call:fn{key:<|\"|>v<|\"|>}<tool_call|><turn|>";
        let tools = vec![make_tool("fn")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert!(!result.content.contains("<turn|>"));
        assert_eq!(result.content, "Content");
    }

    #[test]
    fn clean_content_markers_strips_all() {
        let input = "<|turn>content<turn|><|think|>";
        let result = clean_content_markers(input);
        assert_eq!(result, "content");
    }

    /// #3933: the Qwen4 provenance carve-out in `clean_content_markers` must
    /// leave every other family unchanged, so without provenance each
    /// family's unparsed call block is still dropped from the content.
    #[test]
    fn clean_content_markers_still_drops_every_family_tool_block_without_provenance() {
        assert!(!crate::server::qwen4_output_markers::has_qwen4_tool_call_provenance());
        assert_eq!(
            clean_content_markers(r#"a <tool_call>{"name": "f"}</tool_call> b"#),
            "a  b"
        );
        assert_eq!(
            clean_content_markers(r#"a <|python_tag|>{"name": "f", "parameters": {}}"#),
            "a"
        );
        assert_eq!(
            clean_content_markers("a <|tool_call>call:f{}<tool_call|> b"),
            "a call:f{} b"
        );
    }

    /// #1743 security review: the outer per-turn `<|close|>message<|sep|>`
    /// closer reaches `message.content` on the non-thinking non-streaming
    /// path (no `<|open|>` / `<|close|>` / `<|sep|>` bare-marker sweep runs
    /// here the way it does inside `formats::strip_kimi_k3_markers`, so
    /// leaving it out of this table let it survive verbatim).
    #[test]
    fn clean_content_markers_strips_kimi_k3_message_close() {
        let input = "the answer<|close|>message<|sep|>";
        assert_eq!(clean_content_markers(input), "the answer");
    }

    /// #1743 security review: a no-tools request (`should_parse_tool_calls`
    /// false) never reaches `formats::try_kimi_k3`, so a stray K3 tool-call
    /// block previously reached `message.content` raw, disagreeing with what
    /// the streaming `CHAT_DELIMITERS` table suppresses for the same
    /// generation.
    #[test]
    fn clean_structural_tokens_drops_a_leftover_kimi_k3_tools_block() {
        let raw = concat!(
            "the answer ",
            "<|open|>tools<|sep|>",
            r#"<|open|>call tool="get_weather" index="1"<|sep|>"#,
            r#"<|open|>argument key="location" type="string"<|sep|>Seoul<|close|>argument<|sep|>"#,
            "<|close|>call<|sep|><|close|>tools<|sep|>",
            "<|close|>message<|sep|>",
        );
        let cleaned = clean_structural_tokens(raw);
        assert_eq!(cleaned, "the answer");
        for leaked in ["get_weather", "Seoul", "<|open|>", "<|close|>"] {
            assert!(!cleaned.contains(leaked), "leaked {leaked:?}: {cleaned:?}");
        }
    }

    // -- Prompt-primed Gemma 4 (enable_thinking=true) --
    //
    // When the chat template ends the generation prompt with an OPEN
    // `<|channel>thought\n` marker, the model's generated text begins inside
    // the thinking channel and only carries the closing `<channel|>` — no
    // matching open is ever emitted. `strip_thinking` must recognize that
    // lonely close as the end of the primed thinking block.

    #[test]
    fn strip_thinking_prompt_primed_close_drops_preceding_thinking() {
        // Model wrote scratchpad notes, then closed the channel the prompt
        // primed, then wrote its real answer. The scratchpad has no matching
        // `<|channel>` in the generated text (the open was in the prompt).
        let input = "*   Goal: …\n    *   Steps …<channel|>Here is the answer.";
        let result = strip_thinking(input);
        assert_eq!(result, "Here is the answer.");
    }

    #[test]
    fn strip_thinking_prompt_primed_close_then_tool_call() {
        // Same shape but the post-thinking content is a Gemma 4 tool call.
        // The parser below extracts the call; strip_thinking is only
        // responsible for dropping the prompt-primed thinking prefix.
        let input = "thinking about it<channel|><|tool_call>call:fn{k:<|\"|>v<|\"|>}<tool_call|>";
        let result = strip_thinking(input);
        assert_eq!(result, "<|tool_call>call:fn{k:<|\"|>v<|\"|>}<tool_call|>");
    }

    #[test]
    fn strip_thinking_preserves_balanced_channel_after_orphan_close() {
        // A close without a preceding open strips; a second balanced
        // `<|channel>…<channel|>` block afterwards strips normally too.
        let input = "prompt thinking<channel|>middle<|channel>more thought<channel|>tail";
        let result = strip_thinking(input);
        assert_eq!(result, "middletail");
    }

    // -- MiniMax M2 --

    #[test]
    fn parse_minimax_m2_single_call() {
        let output = "<invoke name=\"get_weather\">\n<parameter name=\"location\">Paris</parameter>\n</invoke>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::MinimaxM2)
        );
    }

    #[test]
    fn parse_minimax_m2_parallel_calls() {
        // Multiple <invoke> blocks = parallel tool calls (the fix in PR #1171)
        let output = "<invoke name=\"search\">\n<parameter name=\"query\">weather</parameter>\n</invoke>\n<invoke name=\"read_file\">\n<parameter name=\"path\">/tmp/test.txt</parameter>\n</invoke>";
        let tools = vec![make_tool("search"), make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "read_file");
    }

    #[test]
    fn parse_minimax_m2_filters_unknown_tools() {
        let output = "<invoke name=\"unknown_fn\">\n<parameter name=\"k\">v</parameter>\n</invoke>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    // -- MiniMax M3 (namespaced XML) --

    const M3_NS: &str = "]<]minimax[>[";

    #[test]
    fn parse_minimax_m3_end_to_end() {
        let output = format!(
            "{M3_NS}<tool_call>{M3_NS}<invoke name=\"get_weather\">{M3_NS}<location>Paris{M3_NS}</location>{M3_NS}</invoke>{M3_NS}</tool_call>"
        );
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(&output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        // The distinctive namespace token must win over try_minimax_m2, which
        // matches the embedded `<invoke name=` substring.
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::MinimaxM3)
        );
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn parse_minimax_m3_parallel_invokes() {
        let output = format!(
            "{M3_NS}<tool_call>\
             {M3_NS}<invoke name=\"search\">{M3_NS}<query>rust{M3_NS}</query>{M3_NS}</invoke>\
             {M3_NS}<invoke name=\"read_file\">{M3_NS}<path>a.rs{M3_NS}</path>{M3_NS}</invoke>\
             {M3_NS}</tool_call>"
        );
        let tools = vec![make_tool("search"), make_tool("read_file")];
        let result = parse_tool_calls(&output, Some(&tools));
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "read_file");
    }

    #[test]
    fn parse_minimax_m3_filters_unknown_tools() {
        let output = format!(
            "{M3_NS}<tool_call>{M3_NS}<invoke name=\"unknown_fn\">{M3_NS}<x>1{M3_NS}</x>{M3_NS}</invoke>{M3_NS}</tool_call>"
        );
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(&output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_minimax_m3_slashed_keys_keep_undeclared_and_malformed_handling() {
        // Slashed parameter keys do not change how an undeclared invoke name is
        // reported: the call is dropped and the rejection stays an error.
        let undeclared = format!(
            "{M3_NS}<tool_call>{M3_NS}<invoke name=\"unknown_fn\">{M3_NS}<a/b>1{M3_NS}</a/b>{M3_NS}</invoke>{M3_NS}</tool_call>"
        );
        let tools = vec![make_tool("get_weather"), make_tool("search")];
        let result = parse_tool_calls(&undeclared, Some(&tools));
        assert!(!result.has_tool_calls());
        assert!(
            result.errors.iter().any(|e| e.contains("unknown_fn")),
            "{:?}",
            result.errors
        );

        // A `<x/>` tag (no self-closing form) or an unclosed slashed key only
        // absorbs the rest of its own invoke body: the enclosing `</invoke>` is
        // still found, so the next invoke parses intact.
        let malformed = format!(
            "{M3_NS}<tool_call>\
             {M3_NS}<invoke name=\"get_weather\">{M3_NS}<x/>{M3_NS}<location>Paris{M3_NS}</location>{M3_NS}</invoke>\
             {M3_NS}<invoke name=\"search\">{M3_NS}<a/b>open{M3_NS}</invoke>\
             {M3_NS}<invoke name=\"search\">{M3_NS}<query>rust{M3_NS}</query>{M3_NS}</invoke>\
             {M3_NS}</tool_call>"
        );
        let result = parse_tool_calls(&malformed, Some(&tools));
        assert_eq!(result.tool_calls.len(), 3, "{:?}", result.errors);
        let args: Vec<serde_json::Value> = result
            .tool_calls
            .iter()
            .map(|c| serde_json::from_str(&c.arguments).unwrap())
            .collect();
        assert_eq!(args[0], serde_json::json!({"x/": {"location": "Paris"}}));
        assert_eq!(args[1], serde_json::json!({"a/b": "open"}));
        assert_eq!(args[2], serde_json::json!({"query": "rust"}));
    }

    #[test]
    fn parse_minimax_m3_does_not_affect_hermes_or_generic_json() {
        // Regression: adding the M3 parser must not change how plain Hermes and
        // generic-JSON tool calls are detected.
        let hermes =
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        let tools = vec![make_tool("get_weather")];
        let r = parse_tool_calls(hermes, Some(&tools));
        assert_eq!(
            r.format,
            Some(crate::server::tool_calls::ToolCallFormat::Hermes)
        );

        // A bare JSON object with `name` + `arguments` is claimed by the JSON
        // parsers (Llama3 accepts `arguments` too, so it wins over GenericJson —
        // pre-existing order). The M3 parser must not steal it or change this.
        let generic = r#"{"name": "calc", "arguments": {"expr": "2+2"}}"#;
        let tools2 = vec![make_tool("calc")];
        let r2 = parse_tool_calls(generic, Some(&tools2));
        assert!(r2.has_tool_calls());
        assert_eq!(r2.tool_calls[0].name, "calc");
        assert_ne!(
            r2.format,
            Some(crate::server::tool_calls::ToolCallFormat::MinimaxM3),
            "a plain JSON tool call must not be claimed by the M3 parser"
        );
    }

    // -- Kimi K2 --

    #[test]
    fn parse_kimi_k2_single_call() {
        let output = "<|tool_calls_section_begin|>\
                       <|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"location\": \"Paris\"}<|tool_call_end|>\
                       <|tool_calls_section_end|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::KimiK2)
        );
    }

    #[test]
    fn parse_kimi_k2_multiple_calls() {
        let output = "<|tool_calls_section_begin|>\
                       <|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>{\"query\": \"weather\"}<|tool_call_end|>\
                       <|tool_call_begin|>functions.read_file:1<|tool_call_argument_begin|>{\"path\": \"/tmp/test.txt\"}<|tool_call_end|>\
                       <|tool_calls_section_end|>";
        let tools = vec![make_tool("search"), make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "search");
        assert_eq!(result.tool_calls[1].name, "read_file");
    }

    #[test]
    fn parse_kimi_k2_filters_unknown_tools() {
        let output = "<|tool_calls_section_begin|>\
                       <|tool_call_begin|>functions.unknown_fn:0<|tool_call_argument_begin|>{}<|tool_call_end|>\
                       <|tool_calls_section_end|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    // -- Pythonic --

    #[test]
    fn parse_pythonic_format() {
        let output = r#"<|tool_call_start|>[get_weather(city="Paris", days=2)]<|tool_call_end|>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 2);
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Pythonic)
        );
    }

    #[test]
    fn parse_pythonic_filters_unknown_tools() {
        let output = "<|tool_call_start|>[unknown_fn(x=1)]<|tool_call_end|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_pythonic_does_not_steal_json_tool_call() {
        // Regression guard: `try_pythonic` runs before the JSON parsers and its
        // call regex `\[(\w+)\(...\)\]` scans anywhere, so a valid JSON tool
        // call whose string argument merely CONTAINS a `[word(...)]` substring
        // must not be re-routed to the bracketed inner name. Here the real call
        // is `search`, and `calc` (which appears inside the query string) is
        // also a registered tool, so the parser must still return `search`.
        let output = r#"{"name": "search", "arguments": {"query": "[calc(x=1)]"}}"#;
        let tools = vec![make_tool("search"), make_tool("calc")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(
            result.tool_calls[0].name, "search",
            "a JSON `search` call must not be mis-parsed as the bracketed `calc`"
        );
        assert_ne!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Pythonic),
            "a JSON tool call must be claimed by a JSON parser, not the pythonic one"
        );
    }

    #[test]
    fn parse_tool_calls_empty_after_strip_returns_empty_content() {
        // Previously we fell back to `raw_output` when stripping emptied the
        // text, which leaked the scratchpad back into the visible response.
        // Now the empty result is respected so the user sees nothing rather
        // than a wall of thinking markers when the model ran past budget
        // inside a primed channel.
        let raw = "thinking that never closes the channel";
        let result = parse_tool_calls(raw, None);
        // The prep-step in strip_thinking finds no `<channel|>` and leaves
        // text as-is, so for this specific input nothing is stripped.
        assert_eq!(result.content, "thinking that never closes the channel");

        // But when the prompt-primed orphan close IS present and consumes
        // everything, content stays empty (no fallback to raw).
        let raw2 = "all thinking<channel|>";
        let result2 = parse_tool_calls(raw2, None);
        assert_eq!(result2.content, "");
    }

    // ----------------------------------------------------------------
    // Qwen3-Coder XML tool-call format (issue: agentic clients break
    // because tool calls land in `content` instead of `tool_calls`)
    // ----------------------------------------------------------------

    fn arg_obj(call: &crate::server::tool_calls::ParsedToolCall) -> serde_json::Value {
        serde_json::from_str(&call.arguments).expect("arguments must be valid JSON")
    }

    #[test]
    fn qwen3_coder_single_call_single_param() {
        let output = "<tool_call>\n<function=get_weather>\n<parameter=location>\nSan Francisco\n</parameter>\n</function>\n</tool_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(arg_obj(&result.tool_calls[0])["location"], "San Francisco");
        // Pure tool-call response: no leaked content.
        assert_eq!(result.content, "");
    }

    #[test]
    fn qwen3_coder_single_call_multiple_params_with_type_coercion() {
        let output = "<tool_call><function=search><parameter=query>rust async</parameter><parameter=limit>5</parameter><parameter=fuzzy>true</parameter></function></tool_call>";
        let tools = vec![make_tool("search")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        let args = arg_obj(&result.tool_calls[0]);
        assert_eq!(args["query"], "rust async");
        assert_eq!(args["limit"], 5); // coerced to integer
        assert_eq!(args["fuzzy"], true); // coerced to boolean
    }

    #[test]
    fn qwen3_coder_multiple_calls_in_one_response() {
        let output = "<tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call><tool_call><function=read_file><parameter=path>b.rs</parameter></function></tool_call>";
        let tools = vec![make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(arg_obj(&result.tool_calls[0])["path"], "a.rs");
        assert_eq!(arg_obj(&result.tool_calls[1])["path"], "b.rs");
    }

    #[test]
    fn qwen3_coder_value_with_whitespace_newlines_and_quotes() {
        // A code-snippet parameter: internal whitespace, newlines, and quotes
        // must survive into a valid JSON string.
        let output = "<tool_call><function=write_file><parameter=path>main.rs</parameter><parameter=content>\nfn main() {\n    println!(\"hi\");\n}\n</parameter></function></tool_call>";
        let tools = vec![make_tool("write_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        let args = arg_obj(&result.tool_calls[0]);
        assert_eq!(args["path"], "main.rs");
        assert_eq!(args["content"], "fn main() {\n    println!(\"hi\");\n}");
    }

    #[test]
    fn qwen3_coder_empty_parameter_value() {
        let output =
            "<tool_call><function=set_note><parameter=text></parameter></function></tool_call>";
        let tools = vec![make_tool("set_note")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(arg_obj(&result.tool_calls[0])["text"], "");
    }

    #[test]
    fn qwen3_coder_malformed_missing_closing_tags_keeps_prior_calls() {
        // First call is well-formed; the second opener is truncated mid-stream.
        // The good call must still be returned (no panic, no total discard).
        let output = "<tool_call><function=read_file><parameter=path>a.rs</parameter></function></tool_call><tool_call><function=read_file";
        let tools = vec![make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(arg_obj(&result.tool_calls[0])["path"], "a.rs");
    }

    #[test]
    fn qwen3_coder_zero_parameter_call() {
        // No `<parameter=` body at all: must still parse as a no-arg call,
        // not fall through to raw content.
        let output = "<tool_call><function=list_files></function></tool_call>";
        let tools = vec![make_tool("list_files")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "list_files");
        assert_eq!(result.tool_calls[0].arguments, "{}");
    }

    #[test]
    fn qwen3_coder_does_not_regress_functionary_v31_json_body() {
        // Functionary v3.1 shares the `<function=` opener but has a JSON body.
        // It must still be claimed by the functionary parser, not mis-parsed
        // by the Qwen3-Coder parser into empty args.
        let output = r#"<function=get_weather>{"location": "Berlin"}</function>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(arg_obj(&result.tool_calls[0])["location"], "Berlin");
    }

    #[test]
    fn parse_qwen3_coder_passes_request_schema_to_parser() {
        // End to end through the dispatcher: the request schema must reach the
        // Qwen3-Coder parser, or a string-typed ZIP code loses its leading zero.
        let output = "<tool_call><function=forecast><parameter=zip>02134</parameter><parameter=days>3</parameter></function></tool_call>";
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"zip": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["zip", "days"]
        });
        let tools = vec![make_tool_with_schema("forecast", schema)];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Qwen3Coder)
        );
        let args = arg_obj(&result.tool_calls[0]);
        assert_eq!(args["zip"], "02134");
        assert!(args["zip"].is_string());
        assert_eq!(args["days"], 3);
    }

    #[test]
    fn parse_minimax_m2_passes_request_schema_to_parser() {
        let output =
            "<invoke name=\"forecast\">\n<parameter name=\"zip\">02134</parameter>\n</invoke>";
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"zip": {"type": "string"}}
        });
        let tools = vec![make_tool_with_schema("forecast", schema)];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::MinimaxM2)
        );
        assert_eq!(arg_obj(&result.tool_calls[0])["zip"], "02134");
    }

    #[test]
    fn parse_qwen3_coder_still_runs_after_functionary_v31() {
        // Threading `tools` through the table must not reorder it: a JSON body
        // is still Functionary v3.1's, an XML body is still Qwen3-Coder's.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"location": {"type": "string"}}
        });
        let tools = vec![make_tool_with_schema("get_weather", schema)];

        let json_body = r#"<function=get_weather>{"location": "Paris"}</function>"#;
        let functionary = parse_tool_calls(json_body, Some(&tools));
        assert_eq!(
            functionary.format,
            Some(crate::server::tool_calls::ToolCallFormat::FunctionaryV31)
        );
        assert_eq!(arg_obj(&functionary.tool_calls[0])["location"], "Paris");

        let xml_body = "<tool_call><function=get_weather><parameter=location>Paris</parameter></function></tool_call>";
        let qwen = parse_tool_calls(xml_body, Some(&tools));
        assert_eq!(
            qwen.format,
            Some(crate::server::tool_calls::ToolCallFormat::Qwen3Coder)
        );
        assert_eq!(arg_obj(&qwen.tool_calls[0])["location"], "Paris");
    }

    // -- namespace normalization tests -----------------------------------------

    #[test]
    fn filter_by_tools_strips_leading_namespace() {
        // Gemma 4 can emit `functions.get_weather` when the registered tool is
        // `get_weather`. The filter must strip the `functions.` prefix and
        // emit the call with the bare name so downstream serialisation produces
        // the correct function name.
        let output =
            "<|tool_call>call:functions.get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(
            result.has_tool_calls(),
            "namespaced call should pass the filter"
        );
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(
            result.tool_calls[0].name, "get_weather",
            "name must be normalised to the bare form"
        );
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn filter_by_tools_bare_name_unchanged() {
        // Bare names (no dot) must continue to work as before.
        let output = "<|tool_call>call:get_weather{location:<|\"|>Tokyo<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
    }

    #[test]
    fn filter_by_tools_unknown_namespaced_name_dropped() {
        // `functions.unknown_fn` is not in the registered tool set even after
        // stripping, so it must be dropped.
        let output = "<|tool_call>call:functions.unknown_fn{key:<|\"|>val<|\"|>}<tool_call|>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(
            !result.has_tool_calls(),
            "unknown namespaced call must be dropped"
        );
    }

    // -- Harmony (GPT-OSS) end-to-end --------------------------------------------

    #[test]
    fn parse_harmony_tool_call() {
        let output = "<|channel|>analysis<|message|>Read the file first.<|end|>\
                      <|start|>assistant<|channel|>commentary to=functions.read_file \
                      <|constrain|>json<|message|>{\"path\": \"/etc/hosts\"}<|call|>";
        let tools = vec![make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "read_file");
        assert_eq!(arg_obj(&result.tool_calls[0])["path"], "/etc/hosts");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Harmony)
        );
        // Channel markup must never leak into content.
        assert_eq!(result.content, "");
        assert!(!result.content.contains("<|channel|>"));
        // Analysis channel surfaces as reasoning_content.
        assert_eq!(
            result.reasoning_content.as_deref(),
            Some("Read the file first.")
        );
    }

    #[test]
    fn parse_harmony_filters_unknown_tools() {
        let output = "<|channel|>commentary to=functions.unknown_fn \
                      <|constrain|>json<|message|>{}<|call|>";
        let tools = vec![make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_harmony_no_tools_accepts_all() {
        let output = "<|channel|>commentary to=functions.any_fn \
                      <|constrain|>json<|message|>{\"x\": 1}<|call|>";
        let result = parse_tool_calls(output, None);
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "any_fn");
    }

    #[test]
    fn parse_harmony_multiple_calls() {
        let output = "<|channel|>commentary to=functions.a <|constrain|>json\
                      <|message|>{\"x\": 1}<|call|><|start|>assistant<|channel|>\
                      commentary to=functions.b <|constrain|>json<|message|>{\"y\": 2}<|call|>";
        let tools = vec![make_tool("a"), make_tool("b")];
        let result = parse_tool_calls(output, Some(&tools));
        assert_eq!(result.tool_calls.len(), 2);
        assert_eq!(result.tool_calls[0].name, "a");
        assert_eq!(result.tool_calls[1].name, "b");
    }

    #[test]
    fn parse_harmony_final_only_does_not_leak_markup() {
        // Tools were requested but the model answered directly via `final`.
        // Without the up-front Harmony handling this markup would leak through
        // the fall-through content cleaner.
        let output = "<|channel|>analysis<|message|>Thinking.<|end|><|start|>assistant\
                      <|channel|>final<|message|>Hello there!<|return|>";
        let tools = vec![make_tool("read_file")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
        assert_eq!(result.content, "Hello there!");
        assert_eq!(result.reasoning_content.as_deref(), Some("Thinking."));
        assert!(!result.content.contains("<|channel|>"));
    }

    // -- GLM-4.7 / LongCat end-to-end + ordering ---------------------------------

    fn make_tool_with_schema(name: &str, schema: serde_json::Value) -> Tool {
        Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: Some(schema),
            },
        }
    }

    #[test]
    fn parse_glm47_primary_end_to_end() {
        let output = "<tool_call>get_weather\
                      <arg_key>location</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Glm47)
        );
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn parse_glm47_string_coercion_threads_schema() {
        // The parser must hand the request schema to try_glm47 so a string-typed
        // param keeps its numeric-looking raw text.
        let output = "<tool_call>lookup\
                      <arg_key>zip</arg_key>\n<arg_value>75001</arg_value>\n</tool_call>";
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"zip": {"type": "string"}}
        });
        let tools = vec![make_tool_with_schema("lookup", schema)];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["zip"], "75001");
        assert!(args["zip"].is_string());
    }

    #[test]
    fn parse_glm47_filters_unknown_tools() {
        let output = "<tool_call>unknown_fn\
                      <arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(!result.has_tool_calls());
    }

    #[test]
    fn parse_hermes_json_body_routes_to_hermes_not_glm47() {
        // Regression guard for the shared `<tool_call>` tags: a genuine Hermes
        // JSON body must route to try_hermes (format Hermes), never be claimed by
        // the GLM parser that now runs ahead of it.
        let output =
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#;
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Hermes),
            "a Hermes JSON body must not be claimed by the GLM parser"
        );
    }

    #[test]
    fn parse_longcat_primary_end_to_end() {
        let output = "<longcat_tool_call>get_weather\
                      <longcat_arg_key>location</longcat_arg_key>\n\
                      <longcat_arg_value>Paris</longcat_arg_value>\n</longcat_tool_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Longcat)
        );
        let args: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
        assert_eq!(args["location"], "Paris");
    }

    #[test]
    fn parse_glm47_does_not_regress_qwen3_coder() {
        // Qwen3-Coder wraps `<function=...>` in `<tool_call>`. GLM runs first but
        // must decline it so the Qwen3-Coder parser in the loop still claims it.
        let output = "<tool_call><function=get_weather><parameter=location>Paris</parameter></function></tool_call>";
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "get_weather");
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Qwen3Coder)
        );
    }

    #[test]
    fn parse_glm47_does_not_regress_generic_json() {
        // A bare JSON object with `name` + `arguments` must still be claimed by a
        // JSON parser, not the GLM parser.
        let output = r#"{"name": "calc", "arguments": {"expr": "2+2"}}"#;
        let tools = vec![make_tool("calc")];
        let result = parse_tool_calls(output, Some(&tools));
        assert!(result.has_tool_calls());
        assert_eq!(result.tool_calls[0].name, "calc");
        assert_ne!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::Glm47),
            "a plain JSON tool call must not be claimed by the GLM parser"
        );
    }

    // -- Kimi K3 XTML --

    /// The whole shape a thinking-mode K3 turn produces: the generation prompt
    /// primed the open think tag, so the model's own output starts with the
    /// reasoning body.
    const K3_TURN: &str = concat!(
        "weighing the options<|close|>think<|sep|>",
        "<|open|>response<|sep|>Checking now.<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        r#"<|open|>call tool="get_weather" index="1"<|sep|>"#,
        r#"<|open|>argument key="location" type="string"<|sep|>Seoul<|close|>argument<|sep|>"#,
        r#"<|open|>argument key="days" type="number"<|sep|>3<|close|>argument<|sep|>"#,
        "<|close|>call<|sep|><|close|>tools<|sep|>",
    );

    #[test]
    fn reasoning_and_tool_call_stream_markers() {
        // Streaming: the shared filter splits the same token stream into the
        // reasoning and content channels and suppresses the tool-call block.
        let mut filter =
            crate::server::tool_calls::stream_filter::StreamFilter::new_primed_open_thinking();
        let mut content = String::new();
        let mut reasoning = String::new();
        for ch in K3_TURN.chars() {
            let out = filter.feed(ch.encode_utf8(&mut [0u8; 4]));
            content.push_str(out.content.as_deref().unwrap_or_default());
            reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
        }
        let out = filter.flush();
        content.push_str(out.content.as_deref().unwrap_or_default());
        reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
        assert_eq!(reasoning, "weighing the options");
        assert_eq!(content, "Checking now.");

        // Non-streaming: the same text through the parser yields the answer,
        // the tool call, and typed arguments, with no markup left anywhere.
        let tools = vec![make_tool("get_weather")];
        let result = parse_tool_calls(K3_TURN, Some(&tools));
        assert_eq!(
            result.format,
            Some(crate::server::tool_calls::ToolCallFormat::KimiK3)
        );
        assert_eq!(result.content, "Checking now.");
        assert!(!result.content.contains("<|"));
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(result.tool_calls[0].name, "get_weather");
        let arguments: serde_json::Value =
            serde_json::from_str(&result.tool_calls[0].arguments).expect("arguments are JSON");
        assert_eq!(arguments["location"], serde_json::json!("Seoul"));
        assert_eq!(arguments["days"], serde_json::json!(3));

        // `strip_thinking` owns the think block on this path, so the reasoning
        // is already gone by the time the K3 parser runs; the streaming filter
        // above is what surfaces it.
        assert!(
            strip_thinking(K3_TURN)
                .trim_start()
                .starts_with("<|open|>response")
        );
    }

    #[test]
    fn parse_kimi_k3_filters_calls_to_undeclared_tools() {
        let tools = vec![make_tool("something_else")];
        let result = parse_tool_calls(K3_TURN, Some(&tools));
        assert!(!result.has_tool_calls());
        // The answer still comes through: a filtered call must not take the
        // content with it.
        assert_eq!(result.content, "Checking now.");
    }

    #[test]
    fn kimi_k3_thinking_pair_is_recognized_by_the_shared_helpers() {
        assert_eq!(
            thinking_marker_pair(K3_TURN),
            Some(("<|open|>think<|sep|>", "<|close|>think<|sep|>"))
        );
        let closed = format!("<|open|>think<|sep|>{K3_TURN}");
        assert!(!strip_thinking(&closed).contains("weighing the options"));
    }
}
