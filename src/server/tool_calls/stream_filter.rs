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

//! Streaming content filter for model-specific structural tokens.
//!
//! Prevents model-internal structural tokens (`<think>`, `</think>`,
//! `<|channel>`, `<|tool_call>`, `<tool_call>`, `<turn|>`, etc.) from leaking
//! into SSE content deltas during streaming generation.
//!
//! The filter operates as a state machine on decoded text fragments (after
//! `StreamingDecodeState` has resolved UTF-8 boundaries).  It buffers text
//! at delimiter boundaries to handle the case where a delimiter straddles
//! two decode fragments.
//!
//! **Supported families:**
//! - Qwen-style reasoning: `<think>` / `</think>` — Qwen3.x, Exaone4, Hunyuan, GLM4, etc.
//! - Kimi-VL-Thinking reasoning: `◁think▷` / `◁/think▷`
//! - Mistral reasoning: `[THINK]` / `[/THINK]` — Magistral, Ministral reasoning
//! - Hermes-style tool calls: `<tool_call>` / `</tool_call>` — Qwen/DeepSeek tool call format
//! - Mistral Nemo: `[TOOL_CALLS]` — one-shot start marker (rest of output is tool call JSON)
//! - Gemma 4: `<|channel>thought` / `<channel|>` with a bare `<|channel>`
//!   malformed-output fallback, `<|tool_call>` / `<tool_call|>`, `<|think|>`,
//!   `<|turn>` / `<turn|>`
//! - Function-calling Gemma: `<start_function_call>` / `<end_function_call>`,
//!   a distinct marker family from Gemma 4, sharing only the inner
//!   `call:name{...}` syntax
//! - Llama 3.x: `<|python_tag|>` tool calls, closed by `<|eom_id|>` or end of
//!   stream. The bare-JSON form carries no marker and is not held back.
//! - Granite 3.x: `<|tool_call|>` lists, closed by the end of their JSON value
//!   (`stream_filter_granite.rs`)
//! - ATEM (Muse/Onyx): `<atem:function_calls>` plus attribute-bearing
//!   `<atem:invoke name=...>` / `<atem:parameter name=...>` tags
//! - DeepSeek-V3.2 DSML: `<｜DSML｜function_calls>` / `</｜DSML｜function_calls>`
//! - DeepSeek-V4 DSML: `<｜DSML｜tool_calls>` / `</｜DSML｜tool_calls>` (U+FF5C
//!   fullwidth bars), suppressed whole like the Hermes block
//! - gpt-oss Harmony: `<|channel|>NAME ...<|message|>` headers routed the way
//!   `formats::try_harmony` routes them (`analysis` to reasoning, `final` and
//!   recipient-less `commentary` to content, a `to=` recipient to a tool call),
//!   with `<|end|>` / `<|return|>` / `<|call|>` closing a message once Harmony
//!   output has been seen; from then on no other family's marker changes
//!   state, and a header is held for at most `MAX_HEADER_HOLD` bytes
//! - Output wrappers stripped wherever they appear: Aya Vision
//!   `<|START_RESPONSE|>` / `<|END_RESPONSE|>` and GLM-4.xV
//!   `<|begin_of_box|>` / `<|end_of_box|>`
//! - GLM-4.1V-Thinking `<answer>` / `</answer>`, stripped from content only
//!   when the caller enables it with [`StreamFilter::with_answer_wrapper`]
//!   (the tokenizer defines both as added tokens): elsewhere they are ordinary
//!   text that prompts and eval harnesses ask models to write
//!
//! **Tool markup is never content (#1743):** a tool-call block is suppressed
//! whether or not the request declared `tools` and whether or not it is closed
//! by end of stream. The non-streamed content is this filter replayed over
//! the whole reply (`tool_calls::reply_content::final_reply`, #4082), so both
//! shapes agree instead of echoing raw call syntax as text.
//!
//! **Whitespace around structure (#2394, #2464):** trailing whitespace of the
//! content is held until visible text arrives, then emitted in front of it; it
//! is dropped at end of stream and at the end of a Harmony message, so the
//! whitespace before a final tool call never streams and nothing is retracted.
//! Whitespace after a tool call with no visible text before it is dropped as
//! leading whitespace. The newlines a model emits after closing a thinking
//! block are trimmed, matching the trimmed non-streamed content, and reported
//! in [`FilterOutput::post_thinking_gap`] so `--reasoning-format none` can
//! still stream them after the close marker. Harmony bodies are trimmed and
//! joined with `\n`, content and `analysis` reasoning alike, as `try_harmony`
//! joins them.
//!
//! **Tool-call suppression behavior:** when the filter enters `ToolCall` state,
//! all subsequent tokens are suppressed from `delta.content`. The tool-call
//! payload is accumulated by the caller (routes/chat) and materialized as
//! `tool_calls` fields on the final SSE chunk with `finish_reason=tool_calls`.
//! Partial marker matches at token boundaries are buffered until the full
//! marker can be confirmed (no premature suppression or leakage).
//!
//! The non-streaming counterpart (`tool_calls::parser::strip_thinking`) already
//! handles these families; this filter keeps the streaming path consistent.
//!
//! Used by: routes/chat (streaming path)

use super::formats::{self, HarmonyRoute};
use super::inkling;

/// Split output from [`StreamFilter::feed`] / [`StreamFilter::flush`].
///
/// `content` is text that should be emitted to the client as
/// `delta.content`; `reasoning` is text that belongs inside a scratchpad /
/// thinking block (e.g. `<think>…</think>` for Qwen-style models or
/// `<|channel>thought\n…<channel|>` for Gemma 4) and should be emitted as
/// `delta.reasoning_content` so downstream routers and UIs can display a
/// "thinking" status without parsing model-specific markers. Both are `None`
/// when the fragment was fully buffered or fell inside a tool-call block
/// (tool calls are materialized by the non-streaming parser path, not here).
///
/// `suppressed_positions` counts how many input **tokens** (i.e. `feed()`
/// calls) were consumed by delimiter matching in this call. When a
/// control-token sequence fires (e.g. `<tool_call>`, `</tool_call>`), the
/// matched bytes are drained from the buffer without producing any text
/// output. If the caller is tracking per-token logprobs or other
/// position-sensitive bookkeeping, it must emit an empty-text placeholder
/// event for each suppressed position so that the downstream position index
/// stays aligned with the actual token stream.
///
/// This mirrors the upstream mlx-lm fix (PR #1170, commit `aa4f880`):
///
/// ```python
/// if tok.match is not None:
///     popped = [buffered_stream.pop() for _ in tok.match]
///     for t in reversed(popped):
///         buffered_stream.append(replace(t, text=""))
/// ```
///
/// In that code each element of `tok.match` is one token ID (one token
/// position). The equivalent here counts how many `feed()` calls contributed
/// text to the matched delimiter span — **not** just the number of complete
/// delimiter matches. For single-token delimiters the two counts are
/// identical; for multi-token delimiters (e.g. a Gemma 4 `<|channel>thought`
/// marker spread across two tokens, or any delimiter that straddles two
/// consecutive `feed()` calls), this correctly counts each contributing token.
/// Callers that do not track per-token positions can ignore this field.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilterOutput {
    pub content: Option<String>,
    pub reasoning: Option<String>,
    /// Number of input token positions (i.e. `feed()` calls) consumed by
    /// delimiter matching in this call, with no text emitted. Callers that
    /// track per-token positions (e.g. logprobs alignment for streaming tool
    /// calls) should emit one empty-text placeholder event per suppressed
    /// position so the downstream position index stays in sync with the
    /// actual token stream.
    ///
    /// For most calls this is `0`. It is non-zero only when a complete
    /// delimiter (e.g. `<tool_call>`, `</tool_call>`) was matched and
    /// consumed during this `feed()` invocation, **counting each `feed()`
    /// call that contributed bytes to the matched span**.
    pub suppressed_positions: usize,
    /// Total number of input token positions (i.e. `feed()` calls) consumed
    /// from the internal buffer during this call — both text that was emitted
    /// to `content` / `reasoning` **and** delimiter matches (suppressed text).
    ///
    /// `consumed_positions >= suppressed_positions` always holds.
    /// `consumed_positions - suppressed_positions` gives the number of token
    /// positions whose text was emitted (not suppressed) in this call.
    ///
    /// Callers that maintain a per-token side-buffer (e.g. a logprob queue
    /// parallel to the text buffer) can use this to drain the corresponding
    /// entries in lockstep: drop `consumed_positions - suppressed_positions`
    /// emitted entries, then pop `suppressed_positions` entries for placeholder
    /// chunks.
    pub consumed_positions: usize,
    /// The canonical thinking-block delimiters matched in this call (#1470).
    ///
    /// `--reasoning-format none` and `deepseek-legacy` keep the thoughts in
    /// `message.content` **with their tags**, and the streaming path has no raw
    /// text to recover them from: the filter consumes a delimiter as it matches
    /// it. Reporting the pair here lets the route re-emit the same markers the
    /// non-streaming `content_with_thinking_block` rebuilds, so the two shapes
    /// stay byte-identical.
    ///
    /// The value is the CANONICAL marker for the family, not the literal text
    /// matched: Gemma 4's opener is consumed as `<|channel>thought` but the
    /// non-streaming form writes `<|channel>`, and the two must agree. `None`
    /// for a reasoning family the non-streaming content form does not delimit
    /// either (the Muse `to=self` channel).
    pub thinking_open: Option<&'static str>,
    /// The canonical close marker matched in this call; see
    /// [`thinking_open`](Self::thinking_open).
    pub thinking_close: Option<&'static str>,
    /// Newlines dropped from the start of the answer right after a thinking
    /// block closed (#2394). They are not `content`, so the default stream
    /// matches the trimmed non-streamed answer, but `--reasoning-format none`
    /// and `deepseek-legacy` rebuild the block with the gap that followed the
    /// close marker (#1470) and must stream these bytes after it.
    pub post_thinking_gap: Option<String>,
}

/// The canonical thinking marker pair a matched delimiter belongs to (#1470).
///
/// Deliberately the same marker pairs `tool_calls::parser::THINKING_MARKER_PAIRS`
/// carries, because the streamed markers have to equal the ones the
/// non-streaming content form writes. A family absent from that list reports
/// `None` here and is undelimited on both paths.
///
/// Kimi K3's pair was missing here until #1743's security review: the open
/// was still echoed correctly under `--reasoning-format none` because
/// `ThinkingDelimiterEcho` resolves it separately, from the primed close
/// marker via `thinking_marker_pair_for_close` rather than through this
/// function, but the close never was, since `FilterOutput::thinking_close`
/// is populated only from a match reported here.
fn canonical_thinking_pair(delimiter: &str) -> Option<(&'static str, &'static str)> {
    match delimiter {
        "<think>" | "</think>" => Some(("<think>", "</think>")),
        "<|content_thinking|>" | "<|end_message|>" => {
            Some(("<|content_thinking|>", "<|end_message|>"))
        }
        "<|channel>thought" | "<|channel>" | "<channel|>" => Some(("<|channel>", "<channel|>")),
        "<|open|>think<|sep|>" | "<|close|>think<|sep|>" => {
            Some(("<|open|>think<|sep|>", "<|close|>think<|sep|>"))
        }
        "◁think▷" | "◁/think▷" => Some(("◁think▷", "◁/think▷")),
        "<think:opensource>" | "</think:opensource>" => {
            Some(("<think:opensource>", "</think:opensource>"))
        }
        "<ifm|think>" | "</ifm|think>" => Some(("<ifm|think>", "</ifm|think>")),
        "<ifm|think_fast>" | "</ifm|think_fast>" => Some(("<ifm|think_fast>", "</ifm|think_fast>")),
        "<ifm|think_faster>" | "</ifm|think_faster>" => {
            Some(("<ifm|think_faster>", "</ifm|think_faster>"))
        }
        "[THINK]" | "[/THINK]" => Some(("[THINK]", "[/THINK]")),
        _ => None,
    }
}

impl FilterOutput {
    /// Convenience constructor for a content-only emit.
    pub fn content(text: String) -> Self {
        Self {
            content: Some(text),
            reasoning: None,
            suppressed_positions: 0,
            consumed_positions: 0,
            thinking_open: None,
            thinking_close: None,
            post_thinking_gap: None,
        }
    }

    /// Convenience constructor for a reasoning-only emit.
    pub fn reasoning(text: String) -> Self {
        Self {
            content: None,
            reasoning: Some(text),
            suppressed_positions: 0,
            consumed_positions: 0,
            thinking_open: None,
            thinking_close: None,
            post_thinking_gap: None,
        }
    }

    /// Convenience constructor for a suppressed-positions-only emit.
    ///
    /// Used when a delimiter match consumed one or more token positions but
    /// produced no text output. Callers that track per-token positions should
    /// emit `n` empty-text placeholder events to preserve position alignment.
    pub fn suppressed(n: usize) -> Self {
        Self {
            content: None,
            reasoning: None,
            suppressed_positions: n,
            consumed_positions: n,
            thinking_open: None,
            thinking_close: None,
            post_thinking_gap: None,
        }
    }

    /// `true` when the filter produced no output at all (no text and no
    /// suppressed positions).
    pub fn is_empty(&self) -> bool {
        self.content.is_none() && self.reasoning.is_none() && self.suppressed_positions == 0
    }
}

/// Action to take when a delimiter is matched.
#[derive(Debug, Clone, Copy)]
enum DelimiterAction {
    /// Enter thinking state — suppress content until exit.
    EnterThinking,
    /// Exit thinking state — resume content emission.
    ExitThinking,
    /// Enter tool call state — suppress content until exit.
    EnterToolCall,
    /// Enter an Inkling invoke message with a recognized recipient header.
    EnterInklingInvoke,
    /// Exit tool call state — resume content emission.
    ExitToolCall,
    /// A Muse `to=user<|message|>` (or recipient-less `<|start|>assistant<|message|>`)
    /// header: visible content follows, trimmed and `\n`-joined across Muse messages.
    EnterMuseContent,
    /// A Muse `to=self<|message|>` header: reasoning follows, trimmed and
    /// `\n`-joined across Muse messages.
    EnterMuseThinking,
    /// A Muse `to=<tool><|message|>` header: tool-call body is suppressed until
    /// `<|eom|>` / `<|eot|>` or the next Muse header.
    EnterMuseToolCall,
    /// End a Muse recipient-oriented message (`<|eom|>` / `<|eot|>`) and resume
    /// visible content while re-arming boundary `to=<recipient><|message|>` headers.
    ExitMuseMessage,
    /// Strip the delimiter but don't change state.
    Strip,
    /// Enter an ATEM tool-call block and increment ATEM nesting depth.
    EnterAtemBlock,
    /// Exit an ATEM tool-call block and decrement ATEM nesting depth.
    ExitAtemBlock,
    /// Enter an ATEM invoke tag and increment ATEM nesting depth.
    EnterAtemInvoke,
    /// Exit an ATEM invoke tag and decrement ATEM nesting depth.
    ExitAtemInvoke,
    /// Enter an ATEM parameter tag and increment ATEM nesting depth.
    EnterAtemParameter,
    /// Exit an ATEM parameter tag and decrement ATEM nesting depth.
    ExitAtemParameter,
    /// A Harmony `final` / recipient-less `commentary` header: visible content
    /// follows, and Harmony terminators become live.
    EnterHarmonyContent,
    /// A Harmony `analysis` header: reasoning follows.
    EnterHarmonyThinking,
    /// A Harmony header that routes to a tool call (a `to=` recipient) or to a
    /// channel `try_harmony` drops: suppress the body.
    EnterHarmonySuppressed,
    /// `<|end|>` / `<|return|>` / `<|call|>` after Harmony output: the message
    /// is over, and nothing outside a message body is visible.
    ExitHarmonyMessage,
    /// A bare Qwen3-Coder `<function=NAME>` opener (#3959): suppress the
    /// block through `</function>`.
    EnterBareFunction,
    /// A bare `<function=` opener with no matchable name: drop it, keep the
    /// prose around it.
    DropBareOpener,
    /// A bare opener in a reply Functionary v3.1 claims: suppress the block
    /// through `</function>`.
    EnterBareFunctionary,
    /// The `</function>` that ends a bare block.
    ExitBareFunction,
    /// A bare opener past `QWEN3_CODER_MAX_CALLS`, or a tagged call block
    /// past `TAGGED_MAX_CALLS` (#4147): suppress the rest.
    EnterBareCapped,
    /// A Granite `<response>` that wraps a JSON `<tool_call>` (#3973):
    /// strip it, and the next `</response>` in content.
    EnterGraniteWrapper,
    /// The `</response>` that closes a Granite wrapper: strip it.
    ExitGraniteWrapper,
    /// A bare MiniMax M2 `<invoke name=` in a reply M2 owns (#3973):
    /// suppress the block through `</invoke>`.
    EnterMinimaxInvoke,
    /// A bare MiniCPM5 `<function name="...">` in a reply MiniCPM5 owns:
    /// suppress the block through `</function>`.
    EnterMiniCPM5Function,
    MiniCpmCdata(bool),
}

const ATEM_DYNAMIC_OPENERS: &[(&str, DelimiterAction)] = &[
    ("<atem:invoke", DelimiterAction::EnterAtemInvoke),
    ("<atem:parameter", DelimiterAction::EnterAtemParameter),
];

const MUSE_ASSISTANT_TO: &str = "<|start|>assistant to=";
const MUSE_MESSAGE: &str = "<|message|>";

/// gpt-oss Harmony channel header opener. The header runs to
/// [`HARMONY_MESSAGE`] and names the channel plus any `to=` recipient and
/// `<|constrain|>` hint, so it is matched dynamically like the Muse header.
/// Double-pipe, so it never collides with Gemma 4's `<|channel>` / `<channel|>`.
const HARMONY_CHANNEL: &str = "<|channel|>";
const HARMONY_MESSAGE: &str = "<|message|>";
/// The role header that precedes every Harmony message after the first; it is
/// consumed together with the `<|channel|>` header that follows it.
const HARMONY_ASSISTANT: &str = "<|start|>assistant";
const HARMONY_ASSISTANT_CHANNEL: &str = "<|start|>assistant<|channel|>";
/// Harmony message terminators. Live only once Harmony output has been seen:
/// `<|end|>` is also Phi-3's end-of-turn token, which must keep passing through
/// for every other family.
const HARMONY_TERMINATORS: &[&str] = &["<|end|>", "<|return|>", "<|call|>"];
/// The part every DeepSeek DSML block delimiter row spells (#3205, #4123).
const DSML_MARK: &str = "｜DSML｜";

/// Whether a delimiter row is a DSML block row (`<｜DSML｜...` or
/// `</｜DSML｜...`). A byte comparison, not a substring search: this runs
/// for every row on every filter step.
fn is_dsml_row(delim: &str) -> bool {
    let bytes = delim.as_bytes();
    [1usize, 2].iter().any(|&at| {
        bytes
            .get(at..)
            .is_some_and(|rest| rest.starts_with(DSML_MARK.as_bytes()))
    })
}

/// GLM-4.1V-Thinking's answer wrapper: it follows `</think>` with
/// `<answer>...</answer>`, both dedicated tokenizer tokens (ids 151347 /
/// 151348). Unlike the `<|...|>` markers in [`CHAT_DELIMITERS`] these are
/// ordinary text for every other model (prompts ask for `<answer>` tags), so
/// they are stripped only under [`StreamFilter::with_answer_wrapper`], and
/// only from content, streamed or replayed for a non-streamed reply
/// (`reply_content::ReplyFilterConfig`). `<a` / `</a` stay distinct from every table entry
/// at the byte where they could collide (`<atem:` diverges at byte 2).
pub(super) const ANSWER_WRAPPER: &[&str] = &["<answer>", "</answer>"];

/// Bytes of one fed fragment appended to the buffer per drain (#4019): a
/// whole reply fed at once is drained in slices this long, so the delimiter
/// searches stay linear. Longer than any single token's text.
const DRAIN_SLICE_BYTES: usize = 256;

/// Longest header text, in bytes after the opener and before `<|message|>`,
/// that a pending Muse or Harmony header may hold back. Real headers
/// (`commentary to=functions.NAME <|constrain|>json`) are far shorter; text
/// that runs past this without reaching `<|message|>` is not a header, so the
/// hold, and the buffer every `feed()` scans, stays bounded.
const MAX_HEADER_HOLD: usize = 256;

/// Delimiter table shared across reasoning model families.
///
/// Ordering notes:
/// `find_earliest_delimiter` selects by byte position first, then by longest
/// delimiter on ties, so the array order is NOT load-bearing for correctness.
/// The entries below follow a documentation convention that mirrors the probe
/// ordering in `thinking_budget::resolve_thinking_token_ids` and makes the
/// intent of each group clear:
/// - Qwen-style markers (`<think>` / `</think>`) appear before Gemma 4
///   markers to mirror the probe ordering in
///   `thinking_budget::resolve_thinking_token_ids`.  No Qwen delimiter
///   prefix-matches any Gemma 4 delimiter, so the order has no runtime effect.
/// - `</tool_call>` (Hermes exit) appears before `<tool_call>` (Hermes enter)
///   as a documentation convention: the closer is listed before the opener.
///   Because matching selects by earliest byte position, ordering cannot cause
///   the enter tag to win over the exit tag when both appear at the same offset
///   (they cannot — they are different strings at different positions).
/// - Gemma 4 `<|tool_call>` / `<tool_call|>` appear before the plain Hermes
///   `<tool_call>` / `</tool_call>` entries because the Gemma 4 open tag
///   (`<|tool_call>`) is a prefix-extension of the Hermes open tag
///   (`<tool_call>` inside `<|tool_call>`).  Probing Gemma 4 first avoids
///   a spurious Hermes match inside Gemma 4 output.  This IS a correctness
///   guard: both tags match at the same position, so the longest-delimiter
///   tiebreak selects `<|tool_call>` (12 bytes) over `<tool_call>` (11 bytes).
/// - `[TOOL_CALLS]` (Mistral Nemo) is a one-shot entry marker — no exit marker
///   exists; all subsequent content (the JSON array) is tool-call payload.
///   It is placed after the `<tag>` families so angle-bracket markers still
///   benefit from the tighter (shorter) partial-match window that `<` gives.
/// - Kimi K2 `<|tool_calls_section_end|>` / `<|tool_calls_section_begin|>` —
///   exit before enter, matching the Hermes convention above. Neither prefix-
///   collides with any other entry: `<|tool_call>` (Gemma 4) requires a `>`
///   immediately after `tool_call`, whereas Kimi's markers continue with
///   `s_section_...`, so the two families never partial-match each other.
/// - Pythonic `<|tool_call_start|>` is **enter-only on purpose** — see the
///   comment on its entry below for why an `<|tool_call_end|>` exit row must
///   NOT be added. It does not prefix-collide with Gemma 4's `<|tool_call>`
///   either: they diverge at `_start` vs `>` immediately after `tool_call`.
/// - Function-calling Gemma `<start_function_call>` / `<end_function_call>`:
///   exit before enter, mirroring the Hermes convention above. Neither marker
///   shares a prefix with any other entry in this table (the closest is
///   Gemma 4's `<|tool_call>` / `<tool_call|>`, which start with `<|` / `<t`
///   rather than `<s` / `<e`), so this family cannot partial-match another.
/// - Kimi K3 XTML (`<|open|>TAG<|sep|>` / `<|close|>TAG<|sep|>`) contributes
///   seven entries: the `think` pair drives the reasoning split, the
///   `response` pair is stripped (it wraps the visible answer rather than
///   hiding it), the `tools` pair brackets the tool-call block, and the
///   `<|close|>message<|sep|>` closer for the outer per-turn wrapper is
///   stripped the same way `response` is. That closer has no opener of its
///   own to pair with here (the wrapper is opened by the generation prompt or
///   a prior turn's history, never by the model), and the model always emits
///   it, so leaving it out let it reach `delta.content` verbatim (#1743
///   security review). They cannot partial-match any other entry: every other
///   `<|`-prefixed marker in this table continues with `c`, `t`, `s`, `e` or
///   `m` at byte 2, while K3's continue with `o` and `c` and then diverge
///   again on the tag name (`think` / `response` / `tools` / `message`). Nor
///   do they contain another entry as a substring: `>think<` is not
///   `<think>`. All seven stay under the existing longest delimiter, so the
///   partial-match window is unchanged.
/// - Llama 3.x `<|python_tag|>` / `<|eom_id|>`: `<|p` starts no other entry,
///   and `<|eom_id|>` diverges from Muse's `<|eom|>` at byte 5, so the
///   partial-match window resolves both; both stay under the longest
///   delimiter.
/// - ATEM `<atem:function_calls>` is a regular fixed delimiter. The
///   attribute-bearing `<atem:invoke ...>` and `<atem:parameter ...>` openers
///   are matched dynamically from their fixed prefixes so arbitrary names do
///   not grow the delimiter buffer before suppression begins.
///
/// TODO: Consider extracting this into a startup-time configurable
/// owned by the model worker so new reasoning families don't require a rebuild.
const CHAT_DELIMITERS: &[(&str, DelimiterAction)] = &[
    // Muse/Onyx recipient-oriented channels. The prompt may prime the first
    // `<|start|>assistant`, leaving generation to begin at `[ws]to=<recipient><|message|>`
    // (matched dynamically at Muse message boundaries).
    (
        "<|start|>assistant to=user<|message|>",
        DelimiterAction::EnterMuseContent,
    ),
    (
        "<|start|>assistant to=self<|message|>",
        DelimiterAction::EnterMuseThinking,
    ),
    (
        "<|start|>assistant<|message|>",
        DelimiterAction::EnterMuseContent,
    ),
    ("<|eom|>", DelimiterAction::ExitMuseMessage),
    ("<|eot|>", DelimiterAction::ExitMuseMessage),
    // Qwen-style reasoning (Qwen3.x, Exaone4, Hunyuan, GLM4, Nemotron-H, SmolLM3, …)
    // Probe these first to mirror resolve_thinking_token_ids ordering.
    ("</think>", DelimiterAction::ExitThinking),
    ("<think>", DelimiterAction::EnterThinking),
    // Kimi-VL-Thinking (#2464). `◁` (U+25C1) starts no other entry, and both
    // markers stay under the longest delimiter.
    ("◁/think▷", DelimiterAction::ExitThinking),
    ("◁think▷", DelimiterAction::EnterThinking),
    // Tencent Hy4 (#2354): `<think:opensource>...</think:opensource>`. The
    // template primes the open, and the model may emit it again. The tags
    // part from `<think>` / `</think>` at `:` against `>`, so neither is a
    // prefix of the other and the partial-match window resolves both.
    ("</think:opensource>", DelimiterAction::ExitThinking),
    ("<think:opensource>", DelimiterAction::EnterThinking),
    // IFM K2-Horizon (#3299): one pair per `reasoning_effort`, and the
    // template primes the open, so the model emits only the close. `<if` and
    // `</if` start no other entry, and no pair's marker is a prefix of
    // another's (`<ifm|think` continues with `>` or `_fast`, `_fast` with `>`
    // or `er>`), so the partial-match window resolves each; all six stay under
    // the longest delimiter.
    ("</ifm|think>", DelimiterAction::ExitThinking),
    ("<ifm|think>", DelimiterAction::EnterThinking),
    ("</ifm|think_fast>", DelimiterAction::ExitThinking),
    ("<ifm|think_fast>", DelimiterAction::EnterThinking),
    ("</ifm|think_faster>", DelimiterAction::ExitThinking),
    ("<ifm|think_faster>", DelimiterAction::EnterThinking),
    // Inkling reasoning span. The same end-message marker closes the
    // scratchpad before the model opens its answer message.
    (inkling::END_MESSAGE, DelimiterAction::ExitThinking),
    ("<|content_thinking|>", DelimiterAction::EnterThinking),
    ("<|message_model|>", DelimiterAction::Strip),
    ("<|content_text|>", DelimiterAction::Strip),
    // Inkling tool call (#3228). A recipient between `<|message_model|>` and
    // this marker is held and consumed by `scan_inkling_header`, which
    // enables the framed terminator.
    (
        "<|content_invoke_tool_json|>",
        DelimiterAction::EnterToolCall,
    ),
    // Gemma 4 tool-call delimiters — must precede Hermes `<tool_call>` to avoid
    // a spurious Hermes hit on the Gemma 4 open tag.
    ("<|tool_call>", DelimiterAction::EnterToolCall),
    ("<tool_call|>", DelimiterAction::ExitToolCall),
    // Gemma 4 reasoning channel: consume the full `<|channel>thought` opener
    // as one delimiter so the `thought` channel argument never leaks into
    // `delta.reasoning_content`. Keep a bare `<|channel>` fallback for
    // malformed channel output, but `find_earliest_delimiter` defers it when
    // the current buffer ends exactly at that shorter prefix; otherwise a
    // token boundary after `<|channel>` would prematurely enter Thinking and
    // leak `thought` as reasoning.
    ("<|channel>thought", DelimiterAction::EnterThinking),
    ("<|channel>", DelimiterAction::EnterThinking),
    ("<channel|>", DelimiterAction::ExitThinking),
    ("<|think|>", DelimiterAction::Strip),
    ("<|turn>", DelimiterAction::Strip),
    ("<turn|>", DelimiterAction::Strip),
    // Answer wrappers stripped globally like the Gemma turn markers above
    // (#2394): Aya Vision brackets its reply in `<|START_RESPONSE|>` /
    // `<|END_RESPONSE|>`, GLM-4.xV boxes its final answer in
    // `<|begin_of_box|>` / `<|end_of_box|>`. Upper-case `<|S` / `<|E` and
    // `<|b` share no prefix with another entry, and `<|end_of_box|>` diverges
    // from `<|end_message|>` after `<|end_`, so the partial-match window
    // resolves each one; all four stay under the longest delimiter.
    ("<|START_RESPONSE|>", DelimiterAction::Strip),
    ("<|END_RESPONSE|>", DelimiterAction::Strip),
    ("<|begin_of_box|>", DelimiterAction::Strip),
    ("<|end_of_box|>", DelimiterAction::Strip),
    // MiniMax M3 namespaced tool-call block: every tag is prefixed with the
    // literal namespace token `]<]minimax[>[`. These entries must precede the
    // plain Hermes `<tool_call>` / `</tool_call>` rows below because the M3
    // markers contain `<tool_call>` / `</tool_call>` as a substring at byte
    // offset 13. Selection is by earliest byte position (then longest on a tie),
    // so when the full M3 marker is present it starts 13 bytes before the
    // embedded Hermes match and wins; listing it first is a documentation
    // convention (exit before enter, mirroring Hermes). The 25-byte exit marker
    // stays under the existing longest delimiter, so `max_delim_len` (the
    // partial-match window) is unchanged and `safe_emit_length` still holds back
    // any partial `]<]minimax[>[` prefix at a token boundary.
    ("]<]minimax[>[</tool_call>", DelimiterAction::ExitToolCall),
    ("]<]minimax[>[<tool_call>", DelimiterAction::EnterToolCall),
    // Hermes / Qwen / DeepSeek tool call markers.
    // Exit before enter so the closer is matched when both appear in one fragment.
    // GLM-4.7 reuses these same `<tool_call>` / `</tool_call>` block tags, so no
    // separate GLM rows are needed here.
    ("</tool_call>", DelimiterAction::ExitToolCall),
    ("<tool_call>", DelimiterAction::EnterToolCall),
    // MiniMax M2: `<minimax:tool_call>` ... `</minimax:tool_call>` around its
    // `<invoke name=...>` calls (#3973). `<m` and `</m` start no other entry,
    // and both stay under the longest delimiter. The block ends only at its
    // own close, as the final parse ends it.
    ("</minimax:tool_call>", DelimiterAction::ExitToolCall),
    ("<minimax:tool_call>", DelimiterAction::EnterToolCall),
    // LongCat-Flash: `<longcat_tool_call>...</longcat_tool_call>`. Distinct from
    // the Hermes tags (they diverge at byte 1: `<l` vs `<t`), so there is no
    // prefix or substring collision with the plain Hermes rows above; exit before
    // enter mirrors the Hermes convention. Both markers stay under the existing
    // longest delimiter, so the partial-match window is unchanged.
    ("</longcat_tool_call>", DelimiterAction::ExitToolCall),
    ("<longcat_tool_call>", DelimiterAction::EnterToolCall),
    // DeepSeek-V4 DSML (#3205): `<｜DSML｜tool_calls>...</｜DSML｜tool_calls>`,
    // the bars being U+FF5C. Exit before enter, the Hermes convention. The
    // markers part from every other `<`-prefixed entry at byte 1 (`<｜` is
    // `<` then 0xEF, where the others continue `<t`, `<|`, `<a`, `<l`, ...,
    // and `</` rows continue `/t`, `/l`, ... where this one continues
    // `/｜`), so the partial-match window resolves them. They are 22 and 23
    // bytes, under the longest delimiter, so `max_delim_len` is unchanged.
    ("</｜DSML｜tool_calls>", DelimiterAction::ExitToolCall),
    ("<｜DSML｜tool_calls>", DelimiterAction::EnterToolCall),
    // DeepSeek-V3.2 DSML (#4123): the same grammar in a
    // `<｜DSML｜function_calls>` block. It parts from the V4 rows after
    // `<｜DSML｜` (`f` against `t`). Both DSML blocks end only at their own
    // close (`wrappers::block_close`), as `try_deepseek_v4` ends them.
    ("</｜DSML｜function_calls>", DelimiterAction::ExitToolCall),
    ("<｜DSML｜function_calls>", DelimiterAction::EnterToolCall),
    // Kimi K3 XTML. Exit before enter, mirroring the Hermes convention above.
    // The `response` tags bracket the visible answer, so they are stripped
    // rather than suppressing what they contain.
    ("<|close|>think<|sep|>", DelimiterAction::ExitThinking),
    ("<|open|>think<|sep|>", DelimiterAction::EnterThinking),
    ("<|open|>response<|sep|>", DelimiterAction::Strip),
    ("<|close|>response<|sep|>", DelimiterAction::Strip),
    ("<|close|>tools<|sep|>", DelimiterAction::ExitToolCall),
    ("<|open|>tools<|sep|>", DelimiterAction::EnterToolCall),
    // Closes the outer per-turn `message` wrapper. The model always emits
    // this (the wrapper's open is primed by the generation prompt or belongs
    // to a prior turn, never generated), so it is stripped unconditionally
    // like the `response` tags rather than paired with an enter/exit action.
    ("<|close|>message<|sep|>", DelimiterAction::Strip),
    // ATEM (Muse/Onyx): the outer function-call wrapper is fixed. Invoke and
    // parameter open tags carry attributes and are handled by the dynamic
    // matcher below; their close tags are fixed and depth-aware so inner closes
    // do not expose the rest of the outer block.
    ("</atem:function_calls>", DelimiterAction::ExitAtemBlock),
    ("<atem:function_calls>", DelimiterAction::EnterAtemBlock),
    ("</atem:invoke>", DelimiterAction::ExitAtemInvoke),
    ("</atem:parameter>", DelimiterAction::ExitAtemParameter),
    // Mistral Nemo: `[TOOL_CALLS] [...]` — no exit; the rest of output is JSON.
    ("[TOOL_CALLS]", DelimiterAction::EnterToolCall),
    // Mistral reasoning (Magistral, Ministral reasoning; #3209): added tokens
    // `[THINK]` / `[/THINK]`. `[THINK]` shares `[T` with `[TOOL_CALLS]` and
    // diverges at byte 2, and `[/` starts no other entry, so the
    // partial-match window resolves both; both stay under the longest
    // delimiter.
    ("[/THINK]", DelimiterAction::ExitThinking),
    ("[THINK]", DelimiterAction::EnterThinking),
    // Kimi K2: `<|tool_calls_section_begin|>...<|tool_calls_section_end|>`.
    // Exit before enter, mirroring the Hermes convention above.
    ("<|tool_calls_section_end|>", DelimiterAction::ExitToolCall),
    (
        "<|tool_calls_section_begin|>",
        DelimiterAction::EnterToolCall,
    ),
    // Pythonic: `<|tool_call_start|>[func(arg=value)]<|tool_call_end|>`.
    // Enter-only, deliberately with NO matching `<|tool_call_end|>` exit row:
    // that marker is already registered as Kimi K2's PER-CALL terminator
    // inside a `<|tool_calls_section_begin|>...<|tool_calls_section_end|>`
    // section, whose streaming suppression relies on the section begin/end
    // pair and treats `<|tool_call_end|>` as ordinary suppressed content. If
    // `<|tool_call_end|>` were also registered as a global `ExitToolCall`
    // here, it would fire on every Kimi K2 per-call terminator and
    // prematurely exit tool-call suppression mid-section, leaking the
    // second and later Kimi calls into visible `delta.content` (a
    // regression of #766). Pythonic calls are terminal in practice, so
    // enter-only (mirroring Mistral Nemo's one-shot `[TOOL_CALLS]` above)
    // fully suppresses the payload without needing an exit marker.
    ("<|tool_call_start|>", DelimiterAction::EnterToolCall),
    // Function-calling Gemma: `<start_function_call>call:name{...}<end_function_call>`.
    // Exit before enter, mirroring the Hermes convention above.
    ("<end_function_call>", DelimiterAction::ExitToolCall),
    ("<start_function_call>", DelimiterAction::EnterToolCall),
    // Llama 3.x: `<|python_tag|>{"name": ..., "parameters": ...}` (#2470). The
    // call runs to end of stream or to `<|eom_id|>`, the end-of-message token
    // that hands the turn to the tool. Exit before enter, mirroring the
    // Hermes convention above.
    ("<|eom_id|>", DelimiterAction::ExitToolCall),
    ("<|python_tag|>", DelimiterAction::EnterToolCall),
    // Granite 3.x: `<|tool_call|>[{"name": ..., "arguments": ...}]` (#4018).
    // No exit row: the block ends with its JSON value (`granite_list`).
    // Distinct from Gemma 4's `<|tool_call>` at byte 11, inside the
    // partial-match window.
    ("<|tool_call|>", DelimiterAction::EnterToolCall),
];

/// Thinking spellings recognized by the chat stream filter.
pub(crate) fn chat_thinking_delimiters() -> impl Iterator<Item = &'static str> {
    CHAT_DELIMITERS.iter().filter_map(|&(marker, action)| {
        matches!(
            action,
            DelimiterAction::EnterThinking | DelimiterAction::ExitThinking
        )
        .then_some(marker)
    })
}

/// Longest tool-call block, end marker and trailing whitespace included, that
/// the filter holds back while it is undecided whether a block opened inside
/// a reasoning block is the model's call or text it wrote while reasoning
/// (#3209). Past it the block is reasoning text, the same bound
/// `incremental::MAX_HELD_BYTES` puts on held argument text.
const MAX_REASONING_TOOL_HOLD_BYTES: usize = 1 << 20;

/// Tool-call markers of families that route their own channels: Kimi K3's
/// XTML `tools` tags and Inkling's invoke marker keep the plain `ToolCall`
/// transitions inside a reasoning block (#3209 scope).
const OWN_CHANNEL_TOOL_MARKERS: &[&str] = &[
    "<|open|>tools<|sep|>",
    "<|close|>tools<|sep|>",
    "<|content_invoke_tool_json|>",
];

/// The tool-call open and end markers whose blocks are held inside a
/// reasoning block (#3209): every `EnterToolCall` / `ExitToolCall` row of
/// [`CHAT_DELIMITERS`] except [`OWN_CHANNEL_TOOL_MARKERS`]. Read by the
/// non-streamed parser, so both paths agree on what a tail call is.
///
/// Used by: `tool_calls::parser::parse_tool_calls_with_context`.
pub(super) fn reasoning_tool_markers() -> (Vec<&'static str>, Vec<&'static str>) {
    let rows = || {
        CHAT_DELIMITERS
            .iter()
            .filter(|(marker, _)| !OWN_CHANNEL_TOOL_MARKERS.contains(marker))
    };
    let opens = rows()
        .filter(|(_, action)| matches!(action, DelimiterAction::EnterToolCall))
        .map(|(marker, _)| *marker)
        .collect();
    let closes = rows()
        .filter(|(_, action)| matches!(action, DelimiterAction::ExitToolCall))
        .map(|(marker, _)| *marker)
        .collect();
    (opens, closes)
}

/// A tool-call block that opened inside a reasoning block (#3209).
///
/// Its bytes are held rather than suppressed. Text after its end marker, or a
/// reasoning close, shows the block was reasoning (a quoted example, a plan),
/// and it is released as reasoning in stream order. A block that ends the
/// stream with only whitespace after its end marker is the model's call: the
/// filter drops it and the final parse executes it
/// (`parser::parse_tool_calls_with_context`). The non-streamed parser applies
/// the same four rules, which is what keeps the two paths equal.
#[derive(Debug, Default)]
struct ReasoningToolHold {
    /// Held bytes: the block, markers included, then any whitespace after
    /// its end marker.
    text: String,
    /// Token positions the held bytes came from, reported once the hold is
    /// released (emitted) or dropped (suppressed).
    positions: usize,
    /// The block's end marker has been seen.
    closed: bool,
}

/// The state of the streaming filter state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FilterState {
    /// Emitting content to the client.
    Content,
    /// Inside a thinking/channel block — suppress all text.
    Thinking,
    /// Inside a tool call block — suppress all text.
    ToolCall,
    /// Inside an Inkling invoke body, where only the message end can close it.
    InklingInvoke,
    /// Inside a bare Qwen3-Coder `<function=` block, which only
    /// `</function>` closes (#3959).
    BareFunction,
}

/// Streaming content filter that strips model-specific structural tokens from
/// content deltas, routing reasoning-block text to `delta.reasoning_content`
/// and regular response text to `delta.content`.
///
/// Covers Qwen-style (`<think>` / `</think>`), Hermes-style
/// (`<tool_call>` / `</tool_call>`), Mistral Nemo (`[TOOL_CALLS]`), Gemma 4
/// (`<|channel>thought` / `<channel|>`, with a malformed bare `<|channel>`
/// fallback) and Kimi K3 XTML (`<|open|>think<|sep|>` /
/// `<|close|>think<|sep|>`) reasoning families, plus Gemma 4 tool-call and turn
/// markers.
///
/// Feed decoded text fragments via [`feed()`](StreamFilter::feed).  The
/// filter returns only the content that should be emitted to the client.
/// Call [`flush()`](StreamFilter::flush) at the end of generation to emit
/// any remaining buffered content.
pub struct StreamFilter {
    state: FilterState,
    /// A consumed structural delimiter or a prompt-primed reasoning channel
    /// means this is structured output, rather than an untouched raw reply.
    saw_structure: bool,
    buffer: String,
    /// Per-feed byte-length queue used to count how many token positions
    /// (i.e. `feed()` calls) contributed to the bytes currently in `buffer`.
    ///
    /// Each `feed(fragment)` call appends a span for `fragment.len()` bytes.
    /// When `drain_into()` consumes bytes from the front of `buffer` (via
    /// `buffer.drain(..N)`), it pops spans from the front of this queue until
    /// `N` bytes are accounted for. The number of uncounted spans popped is the
    /// number of token positions whose text spanned that byte range — used as
    /// `suppressed_positions` for delimiter matches.
    ///
    /// Invariant: `fragment_lengths.iter().map(|s| s.remaining_bytes).sum::<usize>() == buffer.len()`
    /// before and after every `feed()` / `drain_into()` call.
    fragment_lengths: std::collections::VecDeque<FragmentSpan>,
    /// Length of the longest delimiter (for partial-match buffering).
    max_delim_len: usize,
    /// Nesting depth for ATEM wrapper/invoke/parameter tags while suppressing
    /// Muse tool-call payloads. Other delimiter-looking text inside an ATEM
    /// payload is ignored until this returns to zero.
    atem_depth: usize,
    /// Number of active `<atem:function_calls>` wrappers. While this is
    /// non-zero, only `</atem:function_calls>` may resume visible content; inner
    /// invoke/parameter close tags cannot end suppression early.
    atem_wrapper_depth: usize,
    /// Set when a tool call closes back into `Content` (#2394): the whitespace
    /// held in [`held_ws`](Self::held_ws) then follows a call, and is dropped
    /// rather than emitted when no visible text came before the call (#2464),
    /// because the non-streamed content is trimmed.
    hold_ws_after_call: bool,
    /// Trailing whitespace of the content streamed so far (#2464), already
    /// drained from `buffer`. It is emitted in front of the next visible text,
    /// wherever that comes (after a tool call or a thinking block too), and
    /// dropped at end of stream and at the end of a Harmony message, the places
    /// the non-streamed content trims. Holding it, rather than emitting it,
    /// keeps the whitespace before a final tool call out of the stream without
    /// ever retracting text.
    held_ws: String,
    /// Token positions the bytes in `held_ws` came from; reported once the
    /// whitespace is either emitted (consumed) or dropped (suppressed).
    held_ws_positions: usize,
    /// The part of `held_ws` that directly follows a thinking close marker
    /// with no visible content after it yet: `(start, end)` byte offsets into
    /// `held_ws`, `end` fixed once another delimiter follows. The
    /// non-streamed `--reasoning-format none` form keeps that whole run after
    /// the close marker (`post_close_whitespace`), so when it is dropped
    /// rather than emitted it is reported as `post_thinking_gap` (#2464).
    post_close_ws: Option<(usize, Option<usize>)>,
    /// Whether visible content has been emitted yet.
    content_started: bool,
    /// Whether the reply itself has emitted visible text. Differs from
    /// `content_started` only after an assistant prefill
    /// ([`Self::with_content_started`]): the prefill started the content,
    /// but the reply's first visible text can still open the lead-JSON hold
    /// (#4084).
    reply_started: bool,
    /// Keep the whitespace in front of the reply's first visible text
    /// ([`Self::with_plain_leading_whitespace`]). Off for every chat route.
    keep_leading_whitespace: bool,
    /// A Harmony content message opened after earlier content: `try_harmony`
    /// joins message bodies with `\n`, so one is written before its first
    /// visible character (#2464).
    content_separator: bool,
    /// The same whitespace rules for Harmony `analysis` bodies, which
    /// `try_harmony` trims and joins with `\n` as well (#2464); see
    /// [`HarmonyReasoning`].
    harmony_reasoning: HarmonyReasoning,
    /// Leading characters to drop from the next content after a block closed
    /// (#2394): newlines after a thinking close (the non-streamed answer is
    /// trimmed), any whitespace at the start of a Harmony body (`try_harmony`
    /// trims each body).
    leading_trim: LeadingTrim,
    /// Harmony output has been seen, so its terminators are live delimiters.
    harmony_active: bool,
    /// Muse recipient-channel output has been seen, so `to=self` bodies use
    /// trimmed/joined channel reasoning to match `split_muse_channels`.
    muse_active: bool,
    /// At the start of the turn or immediately after `<|eom|>` / `<|eot|>`,
    /// where a boundary `[ws]to=<recipient><|message|>` header may open a
    /// Muse message without `<|start|>assistant`.
    muse_boundary: bool,
    /// Currently inside a `to=<tool><|message|>` Muse message, keeping the
    /// body suppressed through `<|eom|>` / `<|eot|>` or the next Muse header
    /// even after an inner `</atem:function_calls>` closes.
    muse_in_tool_message: bool,
    /// Strip [`ANSWER_WRAPPER`] from content; see
    /// [`with_answer_wrapper`](Self::with_answer_wrapper).
    answer_wrapper: bool,
    /// A tool-call block opened inside a reasoning block, still undecided
    /// (#3209); see [`ReasoningToolHold`].
    reasoning_tool: Option<ReasoningToolHold>,
    /// Bytes ever appended to `buffer`. The buffer only grows at the back and
    /// drains from the front, so `fed_bytes - buffer.len()` is the absolute
    /// offset of `buffer[0]`, which [`Self::literal_spans`] is keyed by.
    fed_bytes: usize,
    /// Absolute byte ranges fed through [`Self::feed_literal`] (#3796): text
    /// pieces that spell a thinking marker without being the marker's control
    /// token. A thinking delimiter that starts inside one is text, not a
    /// channel switch. Empty for every caller that never feeds literally, so
    /// those keep the plain `find` path.
    literal_spans: std::collections::VecDeque<std::ops::Range<usize>>,
    /// The Qwen `<tool_call>` / `</tool_call>` delimiters starting inside a
    /// literal span are text too (#3933). Set by the Qwen4 controls when the
    /// vocabulary has both as single control tokens.
    literal_tool_calls: bool,
    /// A bare `<function=` block is a call (#3959); see
    /// [`with_bare_function_calls`](Self::with_bare_function_calls).
    bare_function_calls: bool,
    /// Bare openers acted on, named or not, against `QWEN3_CODER_MAX_CALLS`.
    bare_calls: usize,
    /// A bare block just ended at `</function>`: whitespace and a
    /// `</tool_call>` right after it still belong to it.
    bare_close_pending: bool,
    /// Past the bare-call cap or the tagged-block cap: everything left is
    /// suppressed.
    bare_capped: bool,
    /// Tagged call blocks entered from content, against `TAGGED_MAX_CALLS`
    /// (#4147); see `wrappers::opens_tagged_block`.
    tagged_blocks: usize,
    /// The parser the first bare opener committed the reply to.
    bare_family: Option<BareFamily>,
    /// The body read so far (a partial invoke marker at most) of a DSML
    /// block that opened before any call and has shown no DSML invoke yet
    /// (#4040); see `scan_dsml_block`.
    dsml_scan: Option<String>,
    /// The first `<tool_call>` block opened before any bare opener was
    /// decided: its body decides which parser claims the reply.
    wrapper_peek: bool,
    /// The request's declared tools, which decide whether a first bare
    /// opener is a Functionary call or text (#3968).
    tool_names: ToolNames,
    /// Openers inside suppressed tool-call text, counted toward the call
    /// cap in a Qwen3-Coder reply (#3968).
    opener_scan: OpenerScan,
    /// `bare_family` was decided by the body of the reply's first
    /// `<tool_call>` rather than by a bare opener or another family's block.
    bare_by_wrapper: bool,
    /// A Granite wrapper `<response>` was stripped and its `</response>` has
    /// not come yet (#3973).
    granite_open: bool,
    /// The reply's first call was a Granite `<|tool_call|>` list, so Granite
    /// owns it and later `<response>` wrappers count (#4019).
    granite_list_first: bool,
    /// The only marker that ends the current tool-call block, for a block
    /// whose final parser closes it at one marker (`<tool_call>`,
    /// `<minimax:tool_call>`, a bare `<invoke name=`; #3973). `None` keeps
    /// every exit row live.
    tool_call_close: Option<&'static str>,
    /// Inside a Granite `<|tool_call|>` block, which ends with its JSON value
    /// rather than at a marker (#4018).
    granite_list: Option<GraniteScan>,
    /// The bare call blocks entered so far, when recorded
    /// ([`spans::bare_call_spans`], #4044); the last one may still be open
    /// (`end == usize::MAX`).
    bare_spans: Option<Vec<std::ops::Range<usize>>>,
    /// Content held because the reply opened with bare JSON on a request
    /// with tools ([`lead_json`], #4067).
    lead_json: Option<lead_json::LeadJson>,
    /// The filter has entered a tool-call block, or ended the stream on a
    /// reasoning-block call the final parse executes. The final parse then
    /// reads the reply in that block's format, never as one bare JSON value,
    /// so leading JSON is content ([`lead_json`], #4067).
    entered_call: bool,
    /// A thinking close arrived in content and was stripped as a stray
    /// marker. See [`Self::stripped_lone_close`].
    lone_close_stripped: bool,
}

/// A Muse recipient header found by [`StreamFilter::scan_muse_boundary_header`]
/// or [`StreamFilter::scan_muse_assistant_header`].
enum MuseHeader {
    /// `(pos, len, action)` of a header to act on now.
    Delimiter(usize, usize, DelimiterAction),
    /// A header starting at this byte offset that may still reach
    /// `<|message|>` within [`MAX_HEADER_HOLD`] bytes.
    Pending(usize),
}

/// A Harmony channel header found by [`StreamFilter::scan_harmony_header`].
enum HarmonyHeader {
    /// `(pos, len, action)` of a header to act on now.
    Delimiter(usize, usize, DelimiterAction),
    /// A header starting at this byte offset that may still reach
    /// `<|message|>` within [`MAX_HEADER_HOLD`] bytes.
    Pending(usize),
}

/// What to trim from the start of the next content run; see
/// [`StreamFilter::leading_trim`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeadingTrim {
    None,
    Newlines,
    Whitespace,
}

impl LeadingTrim {
    fn trims(self, c: char) -> bool {
        match self {
            Self::None => false,
            Self::Newlines => c == '\n' || c == '\r',
            Self::Whitespace => c.is_whitespace(),
        }
    }
}

/// Whitespace bookkeeping for Harmony `analysis` bodies (#2464): each body is
/// trimmed and the bodies are joined with `\n`, exactly as `try_harmony` builds
/// `reasoning_content`, so the streamed reasoning, the filter replay the routes
/// use, and the parser's reasoning agree.
#[derive(Debug, Default)]
struct HarmonyReasoning {
    /// Trailing whitespace of the current body, emitted only if visible text
    /// follows in the same body.
    held: String,
    held_positions: usize,
    /// No visible text of the current body yet: leading whitespace is dropped.
    at_body_start: bool,
    /// Any reasoning emitted yet, so the next body starts with `\n`.
    started: bool,
    /// A `\n` is owed before the current body's first visible character.
    separator: bool,
}

/// Text and position counts collected by one drain of the buffer.
#[derive(Default)]
struct Drained {
    content: String,
    reasoning: String,
    gap: String,
    suppressed_positions: usize,
    consumed_positions: usize,
    thinking_open: Option<&'static str>,
    thinking_close: Option<&'static str>,
}

impl Drained {
    fn suppress(&mut self, positions: usize) {
        self.suppressed_positions += positions;
        self.consumed_positions += positions;
    }

    fn into_output(self) -> FilterOutput {
        let some = |text: String| (!text.is_empty()).then_some(text);
        FilterOutput {
            content: some(self.content),
            reasoning: some(self.reasoning),
            suppressed_positions: self.suppressed_positions,
            consumed_positions: self.consumed_positions,
            thinking_open: self.thinking_open,
            thinking_close: self.thinking_close,
            post_thinking_gap: some(self.gap),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FragmentSpan {
    remaining_bytes: usize,
    count_on_drain: bool,
}

impl Default for StreamFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamFilter {
    /// Create a new stream filter covering Qwen-style, Hermes-style, Mistral Nemo, and Gemma 4 delimiters.
    pub fn new() -> Self {
        let max_delim_len = CHAT_DELIMITERS
            .iter()
            .map(|(s, _)| s.len())
            .chain(ATEM_DYNAMIC_OPENERS.iter().map(|(s, _)| s.len()))
            .chain([
                MUSE_ASSISTANT_TO.len(),
                MUSE_MESSAGE.len(),
                HARMONY_ASSISTANT_CHANNEL.len(),
            ])
            .chain(HARMONY_TERMINATORS.iter().map(|s| s.len()))
            .max()
            .unwrap_or(0);

        Self {
            state: FilterState::Content,
            saw_structure: false,
            buffer: String::new(),
            fragment_lengths: std::collections::VecDeque::new(),
            max_delim_len,
            atem_depth: 0,
            atem_wrapper_depth: 0,
            hold_ws_after_call: false,
            held_ws: String::new(),
            held_ws_positions: 0,
            post_close_ws: None,
            content_started: false,
            reply_started: false,
            keep_leading_whitespace: false,
            content_separator: false,
            harmony_reasoning: HarmonyReasoning::default(),
            leading_trim: LeadingTrim::None,
            harmony_active: false,
            muse_active: false,
            muse_boundary: true,
            muse_in_tool_message: false,
            answer_wrapper: false,
            reasoning_tool: None,
            fed_bytes: 0,
            literal_spans: std::collections::VecDeque::new(),
            literal_tool_calls: false,
            bare_function_calls: false,
            bare_calls: 0,
            bare_close_pending: false,
            bare_capped: false,
            tagged_blocks: 0,
            bare_family: None,
            dsml_scan: None,
            wrapper_peek: false,
            tool_names: ToolNames::default(),
            opener_scan: OpenerScan::default(),
            bare_by_wrapper: false,
            granite_open: false,
            granite_list_first: false,
            tool_call_close: None,
            granite_list: None,
            bare_spans: None,
            lead_json: None,
            entered_call: false,
            lone_close_stripped: false,
        }
    }

    /// Also strip GLM-4.1V-Thinking's `<answer>` / `</answer>` wrapper from
    /// content (#2394). Callers enable it when the model's tokenizer defines
    /// both as added tokens (`tool_calls::answer_wrapper_enabled`). The
    /// non-streamed content is replayed through a filter built the same way
    /// (`reply_content::ReplyFilterConfig`), so both paths agree. Reasoning
    /// text keeps the tags on both paths.
    #[must_use]
    pub fn with_answer_wrapper(mut self, enabled: bool) -> Self {
        self.answer_wrapper = enabled;
        self
    }

    /// Start the filter after visible content the reply already has: an
    /// assistant prefill the prompt continues (`"Hello"`, echoed to the
    /// client or not, #1470). The continuation's leading whitespace is then
    /// content (`" world"`) on the stream and in the non-streamed replay
    /// alike (`reply_content::ReplyFilterConfig`, #4082). A continuation
    /// that is one bare JSON call is still held and dropped from content, as
    /// the final parse returns it as a call (#4084).
    #[must_use]
    pub fn with_content_started(mut self, started: bool) -> Self {
        self.content_started |= started;
        self
    }

    /// Keep the whitespace in front of the reply's first visible text when
    /// no tool calls are parsed, for a raw-completion display that renders
    /// plain text byte for byte (`reasoning_display::render_full`, paired
    /// with [`Self::flush_preserving_plain_whitespace`]). Chat routes do not
    /// set it: their content starts at the first visible character, streamed
    /// or not (#4082).
    #[must_use]
    pub fn with_plain_leading_whitespace(mut self) -> Self {
        self.keep_leading_whitespace = true;
        self
    }

    /// Create a filter that starts inside a `Thinking` block.
    ///
    /// Use when the chat template's generation prompt primed an open thinking
    /// marker — either `<|channel>thought\n` (Gemma 4 `enable_thinking=true`)
    /// or `<think>\n` (Qwen-style `enable_thinking=true`): the first emitted
    /// token is already reasoning content, not a regular response, so it is
    /// routed to `reasoning` until the model emits the matching close marker
    /// (`<channel|>` or `</think>`) to transition back to `Content`.  If the
    /// model never closes the block, the entire generation is suppressed —
    /// matching the non-streaming post-processor behavior in
    /// `routes::chat::strip_unclosed_primed_thinking`.
    pub fn new_primed_open_thinking() -> Self {
        let mut s = Self::new();
        s.state = FilterState::Thinking;
        s.saw_structure = true;
        s.muse_boundary = false;
        s
    }

    /// Feed a decoded text fragment. Returns split output: `content` holds
    /// text that should be emitted as `delta.content`, `reasoning` holds
    /// text that should be emitted as `delta.reasoning_content`. Either (or
    /// both) may be `None` when the fragment is entirely buffered / suppressed.
    ///
    /// Each call corresponds to exactly one decoded token. The byte length of
    /// `fragment` is recorded in `fragment_lengths` so that `drain_into()`
    /// can count how many token positions (i.e. `feed()` calls) contributed
    /// to a given byte range when a delimiter is matched.
    pub fn feed(&mut self, fragment: &str) -> FilterOutput {
        // Empty decoded fragments do not add bytes to the delimiter buffer,
        // but they still represent one generated token position. Do not push
        // a zero-length entry into `fragment_lengths`: it cannot satisfy the
        // byte-sum invariant and would keep the caller's parallel lp_data
        // queue from draining until some later non-empty fragment arrives.
        if fragment.is_empty() {
            return FilterOutput {
                consumed_positions: 1,
                ..FilterOutput::default()
            };
        }

        self.push_fragment(fragment, 0)
    }

    /// Feed a decoded fragment whose text came from ordinary vocabulary
    /// pieces, not from a thinking-marker control token (#3796).
    ///
    /// Behaves exactly like [`feed`](Self::feed) (one token position, the same
    /// channel routing and tool-call matching), except that a thinking
    /// delimiter this text spells, alone or together with neighbouring
    /// literal fragments, does not switch channel: it is delivered as text in
    /// the current channel. Only a fragment fed through `feed` can open or
    /// close a thinking block. Used for Qwen4, whose reference tokenizer
    /// splits a reply on control-token ids rather than on marker text.
    pub fn feed_literal(&mut self, fragment: &str) -> FilterOutput {
        self.feed_with_literal_prefix(fragment, fragment.len())
    }

    /// [`feed`](Self::feed) for a fragment whose first `literal_len` bytes are
    /// literal text (see [`feed_literal`](Self::feed_literal)) and whose rest
    /// came from a control token. A detokenizer that held back earlier text
    /// releases it together with the next token, so a control token's piece
    /// can carry literal text in front of its marker.
    pub fn feed_with_literal_prefix(&mut self, fragment: &str, literal_len: usize) -> FilterOutput {
        if fragment.is_empty() {
            return FilterOutput {
                consumed_positions: 1,
                ..FilterOutput::default()
            };
        }
        self.push_fragment(fragment, literal_len.min(fragment.len()))
    }

    /// Append one token's fragment, recording its first `literal_len` bytes as
    /// literal, and drain.
    fn push_fragment(&mut self, fragment: &str, literal_len: usize) -> FilterOutput {
        // Record the number of bytes this token contributes to the buffer.
        self.fragment_lengths.push_back(FragmentSpan {
            remaining_bytes: fragment.len(),
            count_on_drain: true,
        });
        let start = self.fed_bytes;
        self.forget_drained_literal_spans();
        if literal_len > 0 {
            let span = start..start + literal_len;
            // Adjacent literal fragments form one span, so a marker spelled
            // across several pieces is recognized as literal as a whole.
            match self.literal_spans.back_mut() {
                Some(last) if last.end == span.start => last.end = span.end,
                _ => self.literal_spans.push_back(span),
            }
        }
        // A long fragment (a whole reply fed at once, as the non-streamed
        // routes do to split reasoning) is appended and drained in bounded
        // slices, so every delimiter search runs over a short buffer and the
        // work stays linear in the reply's length (#4019). The filter's
        // decisions never depend on where its input is cut (the parity tests
        // feed every chunking), so this returns what one drain of the whole
        // fragment returns; the fragment is still one token position.
        let mut acc = Drained::default();
        let mut rest = fragment;
        while !rest.is_empty() {
            let mut cut = rest.len().min(DRAIN_SLICE_BYTES);
            while !rest.is_char_boundary(cut) {
                cut += 1;
            }
            let (slice, tail) = rest.split_at(cut);
            self.fed_bytes += slice.len();
            self.buffer.push_str(slice);
            self.drain_into_acc(false, &mut acc);
            rest = tail;
        }
        acc.into_output()
    }

    /// Treat `<tool_call>` / `</tool_call>` starting inside literal text as
    /// text as well (#3933). Only the Qwen4 controls set it, and only when
    /// both delimiters are control tokens of the vocabulary.
    pub(crate) fn set_literal_tool_calls(&mut self, on: bool) {
        self.literal_tool_calls = on;
    }

    /// Drop literal spans that lie wholly before the buffer.
    fn forget_drained_literal_spans(&mut self) {
        let buffer_start = self.fed_bytes - self.buffer.len();
        while self
            .literal_spans
            .front()
            .is_some_and(|span| span.end <= buffer_start)
        {
            self.literal_spans.pop_front();
        }
    }

    /// Whether the buffered byte at `pos` was fed as literal text.
    fn is_literal_at(&self, pos: usize) -> bool {
        let absolute = self.fed_bytes - self.buffer.len() + pos;
        self.literal_spans
            .iter()
            .any(|span| span.contains(&absolute))
    }

    /// Whether a header opener at `pos` is literal text under Qwen4 tool-call
    /// provenance (#3933). Only ordinary pieces are literal there, and Qwen4
    /// has no path that emits Harmony, Muse, Inkling or ATEM headers, so a
    /// spelled one is text on the stream exactly as in the non-streamed body,
    /// where `LiteralThinkMask` masks the same spellings (#3951). Always
    /// false for every other family.
    fn is_literal_header_at(&self, pos: usize) -> bool {
        self.literal_tool_calls && !self.literal_spans.is_empty() && self.is_literal_at(pos)
    }

    /// The first buffered occurrence of `delim` that can act. A thinking
    /// delimiter starting inside a literal span is text (#3796) and the search
    /// moves past it, as is a Qwen tool-call delimiter when
    /// [`Self::set_literal_tool_calls`] is on (#3933).
    fn find_delimiter(&self, delim: &str, action: DelimiterAction) -> Option<usize> {
        let thinking = matches!(
            action,
            DelimiterAction::EnterThinking | DelimiterAction::ExitThinking
        );
        // With Qwen4 tool-call provenance only the `<tool_call>` control id
        // opens a call, so every family's call delimiter spelled in text
        // (`[TOOL_CALLS]`, `<|python_tag|>`, ...) stays visible too, as do
        // Muse headers, ATEM tags and the Inkling message opener, which the
        // non-streamed parse masks (#3951).
        let tool_call = self.literal_tool_calls
            && (matches!(
                action,
                DelimiterAction::EnterToolCall
                    | DelimiterAction::ExitToolCall
                    | DelimiterAction::EnterInklingInvoke
                    | DelimiterAction::EnterMuseContent
                    | DelimiterAction::EnterMuseThinking
                    | DelimiterAction::EnterMuseToolCall
                    | DelimiterAction::EnterAtemBlock
                    | DelimiterAction::ExitAtemBlock
                    | DelimiterAction::EnterAtemInvoke
                    | DelimiterAction::ExitAtemInvoke
                    | DelimiterAction::EnterAtemParameter
                    | DelimiterAction::ExitAtemParameter
            ) || delim == inkling::MESSAGE);
        if !(thinking || tool_call) || self.literal_spans.is_empty() {
            return self.buffer.find(delim);
        }
        self.buffer
            .match_indices(delim)
            .map(|(pos, _)| pos)
            .find(|&pos| !self.is_literal_at(pos))
    }

    /// Whether a thinking close marker arrived while the filter was in
    /// content, with no block open, and was stripped as a stray marker
    /// (Inkling's `<|end_message|>`, which also ends its answer messages,
    /// counts). The non-streamed routes may read such a reply as one whose
    /// prompt opened the block (`reply_content::final_reply`'s documented
    /// exception).
    pub(crate) fn stripped_lone_close(&self) -> bool {
        self.lone_close_stripped
    }

    /// Flush any remaining buffered content at the end of generation.
    ///
    /// Emits the tail under the channel that matches the filter's current
    /// state: anything still buffered inside `Thinking` surfaces as
    /// `reasoning`, anything inside `Content` surfaces as `content`, and
    /// anything inside `ToolCall` is discarded (tool-call deltas are emitted
    /// via the parser path, not here).
    pub fn flush(&mut self) -> FilterOutput {
        self.flush_inner(false)
    }

    /// Flush for a raw-completion display that must preserve plain text byte
    /// for byte. Retain trailing whitespace only when no structural delimiter
    /// was consumed and the prompt did not prime a reasoning channel. Reasoning,
    /// tool calls, and structured messages keep the usual cleanup policy.
    /// Chat callers should continue using [`Self::flush`].
    pub fn flush_preserving_plain_whitespace(&mut self) -> FilterOutput {
        self.flush_inner(true)
    }

    fn flush_inner(&mut self, preserve_plain_whitespace: bool) -> FilterOutput {
        if self.buffer.is_empty()
            && self.held_ws.is_empty()
            && self.harmony_reasoning.held.is_empty()
            && self.reasoning_tool.is_none()
            && self.lead_json.is_none()
        {
            self.fragment_lengths.clear();
            return FilterOutput::default();
        }

        // At end of stream, a complete delimiter that is also a prefix of a
        // longer delimiter is no longer ambiguous: no future fragment can
        // complete the longer form. Resolve those fallbacks before emitting
        // the remaining tail so a truncated bare `<|channel>` cannot leak as
        // visible content.
        let mut acc = self.drain_into(true);
        if self.reasoning_tool.is_some() && !self.buffer.is_empty() {
            self.emit_prefix(self.buffer.len(), &mut acc);
        }
        self.finish_reasoning_tool(&mut acc);
        let remaining = self.buffer.len();
        if remaining > 0 {
            match self.state {
                FilterState::Content => self.emit_content_prefix(remaining, &mut acc),
                FilterState::Thinking if self.harmony_active || self.muse_active => {
                    self.emit_harmony_reasoning(remaining, &mut acc);
                }
                FilterState::Thinking => {
                    acc.reasoning.push_str(&self.buffer);
                    acc.consumed_positions += self.drain_fragment_lengths(remaining);
                }
                FilterState::ToolCall | FilterState::InklingInvoke | FilterState::BareFunction => {
                    let positions = self.drain_fragment_lengths(remaining);
                    acc.suppress(positions);
                }
            }
            self.buffer.clear();
        }
        self.finish_lead_json(&mut acc);
        // Whitespace still held never reached visible text, so it is trailing
        // whitespace the non-streamed answer (and Harmony body) trims.
        self.take_post_close_gap(&mut acc);
        if preserve_plain_whitespace && !self.saw_structure {
            acc.content.push_str(&self.held_ws);
            acc.consumed_positions += self.held_ws_positions;
            self.held_ws.clear();
            self.held_ws_positions = 0;
        } else {
            self.drop_held_ws(&mut acc);
        }
        self.drop_held_reasoning_ws(&mut acc);
        self.fragment_lengths.clear();
        acc.into_output()
    }

    /// Drain `n` bytes from the front of `fragment_lengths`, returning the
    /// number of `feed()` calls (token positions) that were fully or partially
    /// consumed.
    ///
    /// Each entry in `fragment_lengths` records how many bytes one `feed()`
    /// call contributed to `buffer`. This method walks the queue from the
    /// front, subtracting each entry from `n` until all `n` bytes are
    /// accounted for. The count of entries consumed is returned.
    ///
    /// A fragment entry is considered consumed if its bytes fall entirely
    /// within the `n`-byte window **or** if its bytes straddle the boundary
    /// (the last entry covers bytes on both sides). Straddling means the
    /// delimiter ended in the middle of what was originally one token's text —
    /// that token still counts as a suppressed position because it contributed
    /// bytes to the matched span.
    ///
    /// After this call the sum of remaining entries in `fragment_lengths`
    /// equals `buffer.len() - n` (since the caller drains those bytes from
    /// `buffer` immediately after).
    fn drain_fragment_lengths(&mut self, mut n: usize) -> usize {
        let mut count = 0usize;
        while n > 0 {
            match self.fragment_lengths.pop_front() {
                Some(frag_len) => {
                    if frag_len.remaining_bytes <= n {
                        if frag_len.count_on_drain {
                            count += 1;
                        }
                        n -= frag_len.remaining_bytes;
                    } else {
                        // This fragment straddles the boundary: `n` bytes were
                        // consumed from it but `remaining_bytes - n` bytes
                        // remain. The token position has already been counted
                        // for this drain, so the remainder must not count as a
                        // second token position when it is emitted or
                        // suppressed later.
                        if frag_len.count_on_drain {
                            count += 1;
                        }
                        let remainder = frag_len.remaining_bytes - n;
                        self.fragment_lengths.push_front(FragmentSpan {
                            remaining_bytes: remainder,
                            count_on_drain: false,
                        });
                        n = 0;
                    }
                }
                None => break,
            }
        }
        count
    }

    /// Process the internal buffer: find delimiters, emit content/reasoning,
    /// and transition states.
    ///
    /// When a complete delimiter is consumed (e.g. `<tool_call>`,
    /// `</tool_call>`), the matched bytes are drained without producing text
    /// output. `suppressed_positions` in the returned [`FilterOutput`] is
    /// incremented by the number of `feed()` calls whose text spanned the
    /// matched byte range — **not** merely by one per delimiter hit. This
    /// correctly handles multi-token delimiters (e.g. a delimiter whose bytes
    /// were delivered across two or more consecutive `feed()` calls).
    ///
    /// This mirrors the upstream mlx-lm fix (PR #1170, commit `aa4f880`):
    /// `popped = [buffered_stream.pop() for _ in tok.match]` followed by
    /// `buffered_stream.append(replace(t, text=""))` — each element of
    /// `tok.match` is one token ID (one position); here we count how many
    /// `feed()` positions contributed bytes to the matched span.
    fn drain_into(&mut self, end_of_stream: bool) -> Drained {
        let mut acc = Drained::default();
        self.drain_into_acc(end_of_stream, &mut acc);
        acc
    }

    /// [`Self::drain_into`], adding to `acc`.
    fn drain_into_acc(&mut self, end_of_stream: bool, acc: &mut Drained) {
        loop {
            if self.buffer.is_empty() {
                break;
            }
            if self.wrapper_peek
                && self.state == FilterState::ToolCall
                && self.peek_wrapper_body(end_of_stream, acc)
            {
                break;
            }
            if self.granite_list.is_some()
                && self.state == FilterState::ToolCall
                && self.reasoning_tool.is_none()
            {
                if self.granite_list_step(acc) {
                    break;
                }
                continue;
            }
            if self.bare_close_pending && self.state == FilterState::Content {
                match self.bare_close_step(end_of_stream, acc) {
                    BareClose::Hold => break,
                    BareClose::Consumed => continue,
                    BareClose::Released => {}
                }
            }

            match self.find_earliest_delimiter(end_of_stream) {
                Some((pos, delim_len, action)) => {
                    self.saw_structure = true;
                    // Text before the delimiter is attributed to the current
                    // state so thinking fragments surface as reasoning and
                    // regular fragments surface as content.
                    if pos > 0 {
                        self.emit_prefix(pos, acc);
                    }
                    // Counting the openers in that text reached the call cap:
                    // the delimiter is suppressed with everything after it.
                    if self.bare_capped && self.state == FilterState::ToolCall {
                        continue;
                    }
                    if self.reasoning_tool_delimiter(delim_len, action, acc) {
                        continue;
                    }

                    // Consume the delimiter bytes and count how many token
                    // positions they spanned. Each position that contributed
                    // bytes to the delimiter range is one suppressed position:
                    // callers emit empty-text placeholder events for each.
                    let delim_positions = self.drain_fragment_lengths(delim_len);
                    acc.suppress(delim_positions);
                    // Read the matched bytes before they are drained: the
                    // route needs the family's canonical marker, which the
                    // action alone does not name (#1470).
                    let matched: Option<(&'static str, &'static str)> =
                        canonical_thinking_pair(&self.buffer[..delim_len]);
                    let marker = bare::classify_marker(&self.buffer[..delim_len], action);
                    let close = wrappers::block_close(&self.buffer[..delim_len], action);
                    let tagged = wrappers::opens_tagged_block(&self.buffer[..delim_len], action);
                    let granite = &self.buffer[..delim_len] == granite::TOOL_CALL_LIST;
                    self.buffer.drain(..delim_len);
                    let before = self.state;
                    let applied = self.apply_action(action);
                    if applied
                        && before == FilterState::Content
                        && matches!(action, DelimiterAction::ExitThinking)
                    {
                        self.lone_close_stripped = true;
                    }
                    if applied {
                        self.record_bare_span(before, action, delim_len);
                    }
                    if applied
                        && tagged
                        && before == FilterState::Content
                        && self.state != FilterState::Content
                        && self.counts_tagged_blocks()
                    {
                        self.tagged_blocks += 1;
                    }
                    if before == FilterState::Content
                        && matches!(
                            self.state,
                            FilterState::ToolCall
                                | FilterState::InklingInvoke
                                | FilterState::BareFunction
                        )
                    {
                        self.entered_call = true;
                        self.release_lead_json(acc);
                    }
                    if granite
                        && before != FilterState::ToolCall
                        && self.state == FilterState::ToolCall
                    {
                        self.granite_list = Some(GraniteScan::Lead);
                    }
                    if self.state != FilterState::ToolCall {
                        self.tool_call_close = None;
                    } else if before != FilterState::ToolCall {
                        self.tool_call_close = close;
                    }
                    if applied && before == FilterState::Content {
                        self.note_bare_marker(marker);
                    }
                    if before == FilterState::ToolCall && self.state != FilterState::ToolCall {
                        self.end_opener_scan();
                        // A DSML block that ended without an invoke decides
                        // nothing (#4040).
                        self.dsml_scan = None;
                    }
                    self.after_transition(before, applied, action, acc);
                    if let Some((open, close)) = matched {
                        // Only a real transition counts: a delimiter the ATEM
                        // guard swallowed changed nothing and must not make the
                        // route emit a marker the client never earned.
                        match (before, self.state) {
                            (FilterState::Thinking, FilterState::Thinking) => {}
                            (_, FilterState::Thinking) => acc.thinking_open = Some(open),
                            (FilterState::Thinking, _) => acc.thinking_close = Some(close),
                            _ => {}
                        }
                    }
                }
                None => {
                    // No complete delimiter — check for a partial match
                    // at the tail and hold it back.
                    let safe_len = self.safe_emit_length();
                    if safe_len > 0 {
                        self.emit_prefix(safe_len, acc);
                    }
                    break;
                }
            }
        }
    }

    /// Route the first `n` buffered bytes to the current state's channel and
    /// drain them.
    fn emit_prefix(&mut self, n: usize, acc: &mut Drained) {
        if self.reasoning_tool.is_some() {
            self.emit_into_reasoning_tool(n, acc);
            return;
        }
        match self.state {
            FilterState::Content => self.emit_content_prefix(n, acc),
            FilterState::Thinking if self.harmony_active || self.muse_active => {
                self.emit_harmony_reasoning(n, acc);
            }
            FilterState::Thinking => {
                acc.reasoning.push_str(&self.buffer[..n]);
                acc.consumed_positions += self.drain_fragment_lengths(n);
                self.buffer.drain(..n);
            }
            FilterState::ToolCall | FilterState::InklingInvoke | FilterState::BareFunction => {
                self.count_suppressed_openers(n);
                self.scan_dsml_block(n);
                // Suppressed payload: consumed, but not a delimiter match, so
                // it is counted as emitted the way it always was.
                acc.consumed_positions += self.drain_fragment_lengths(n);
                self.buffer.drain(..n);
            }
        }
    }

    /// Act on a delimiter that bears on an in-reasoning tool-call block
    /// (#3209). Returns `true` when the delimiter was consumed here; `false`
    /// leaves it to the regular state machine (after any held block it
    /// decided was reasoning has been released).
    ///
    /// * Inside a held block that has not ended, the reasoning close releases
    ///   the block as reasoning and is then acted on as usual (rule 2: an
    ///   example missing its end marker cannot swallow what follows the
    ///   close), a tool-call end marker ends the block, and anything else is
    ///   part of the block.
    /// * After a held block ended, any delimiter is a non-whitespace byte, so
    ///   the block was reasoning text and is released first.
    /// * In a reasoning block with nothing held, a tool-call open starts a
    ///   hold, and a stray tool-call end marker is reasoning text.
    fn reasoning_tool_delimiter(
        &mut self,
        len: usize,
        action: DelimiterAction,
        acc: &mut Drained,
    ) -> bool {
        match self.reasoning_tool.as_ref().map(|hold| hold.closed) {
            Some(false) => match action {
                DelimiterAction::ExitThinking => {
                    self.release_reasoning_tool(acc);
                    return false;
                }
                DelimiterAction::ExitToolCall => {
                    self.hold_reasoning_tool_bytes(len, acc);
                    if let Some(hold) = self.reasoning_tool.as_mut() {
                        hold.closed = true;
                    }
                    return true;
                }
                _ => {
                    self.hold_reasoning_tool_bytes(len, acc);
                    return true;
                }
            },
            Some(true) => self.release_reasoning_tool(acc),
            None => {}
        }
        let tool_open = matches!(
            action,
            DelimiterAction::EnterToolCall | DelimiterAction::EnterInklingInvoke
        );
        if !(tool_open || matches!(action, DelimiterAction::ExitToolCall))
            || self.state != FilterState::Thinking
            || self.harmony_active
            || self.muse_active
            || self.atem_depth > 0
            || OWN_CHANNEL_TOOL_MARKERS.contains(&&self.buffer[..len])
        {
            return false;
        }
        if tool_open {
            self.reasoning_tool = Some(ReasoningToolHold::default());
            self.hold_reasoning_tool_bytes(len, acc);
        } else {
            acc.reasoning.push_str(&self.buffer[..len]);
            acc.consumed_positions += self.drain_fragment_lengths(len);
            self.buffer.drain(..len);
        }
        true
    }

    /// Route the first `n` buffered bytes (no delimiter among them) while a
    /// tool-call block opened inside reasoning is held: they join the block,
    /// or, once its end marker was seen, whitespace joins it and the first
    /// other byte releases it as reasoning.
    fn emit_into_reasoning_tool(&mut self, n: usize, acc: &mut Drained) {
        let closed = self.reasoning_tool.as_ref().is_some_and(|hold| hold.closed);
        if !closed {
            self.hold_reasoning_tool_bytes(n, acc);
            return;
        }
        let text = &self.buffer[..n];
        let lead = text.len() - text.trim_start().len();
        self.hold_reasoning_tool_bytes(lead, acc);
        if n > lead {
            self.release_reasoning_tool(acc);
            self.emit_prefix(n - lead, acc);
        }
    }

    /// Move the first `n` buffered bytes into the held block, releasing it as
    /// reasoning once it outgrows [`MAX_REASONING_TOOL_HOLD_BYTES`].
    fn hold_reasoning_tool_bytes(&mut self, n: usize, acc: &mut Drained) {
        if n == 0 {
            return;
        }
        let positions = self.drain_fragment_lengths(n);
        if let Some(hold) = self.reasoning_tool.as_mut() {
            hold.text.push_str(&self.buffer[..n]);
            hold.positions += positions;
        }
        self.buffer.drain(..n);
        if self
            .reasoning_tool
            .as_ref()
            .is_some_and(|hold| hold.text.len() > MAX_REASONING_TOOL_HOLD_BYTES)
        {
            self.release_reasoning_tool(acc);
        }
    }

    /// Emit the held block as reasoning, in stream order, and stop holding.
    fn release_reasoning_tool(&mut self, acc: &mut Drained) {
        if let Some(hold) = self.reasoning_tool.take() {
            acc.reasoning.push_str(&hold.text);
            acc.consumed_positions += hold.positions;
        }
    }

    /// End of stream: a held block whose end marker was seen, followed by
    /// whitespace only, is the model's call (rule 3), so it is dropped here
    /// and executed by the final parse; one still open is a truncated block
    /// and stays reasoning (rule 4).
    fn finish_reasoning_tool(&mut self, acc: &mut Drained) {
        match self.reasoning_tool.as_ref().map(|hold| hold.closed) {
            Some(true) => {
                if let Some(hold) = self.reasoning_tool.take() {
                    acc.suppress(hold.positions);
                }
                // The final parse executes this block, so it reads the reply
                // in the block's format and leading JSON is content (#4067).
                self.entered_call = true;
            }
            Some(false) => self.release_reasoning_tool(acc),
            None => {}
        }
    }

    /// Emit the first `n` buffered bytes as content, applying the leading trim
    /// after a closed block (#2394) and the trailing-whitespace hold (#2464).
    /// Output is independent of how the text was chunked: both rules look only
    /// at the characters, never at fragment boundaries.
    fn emit_content_prefix(&mut self, mut n: usize, acc: &mut Drained) {
        if self.leading_trim != LeadingTrim::None {
            let trim = self.leading_trim;
            let k = self.buffer[..n]
                .char_indices()
                .find(|&(_, c)| !trim.trims(c))
                .map_or(n, |(i, _)| i);
            if k > 0 {
                if trim == LeadingTrim::Newlines {
                    acc.gap.push_str(&self.buffer[..k]);
                }
                let positions = self.drain_fragment_lengths(k);
                acc.suppress(positions);
                self.buffer.drain(..k);
                n -= k;
            }
            if n == 0 {
                return;
            }
            self.leading_trim = LeadingTrim::None;
        }
        // Whitespace joins the held run until visible text decides it.
        let text = &self.buffer[..n];
        let lead = text.len() - text.trim_start().len();
        self.hold_ws(lead);
        n -= lead;
        if n == 0 {
            return;
        }
        // Visible text: the held run belongs in front of it, unless it only
        // follows a tool call with nothing visible before (#2464), where the
        // non-streamed content trims it as leading whitespace.
        // Only the reply's first visible text, or text after a held JSON
        // value's start, can go to the lead-JSON hold (#4067); everything
        // else is written straight into the output.
        // The whitespace in front of the reply's first visible text is
        // dropped, as after a call (#4078), including before a value that
        // opens the lead-JSON hold (#4072): content starts at its first
        // visible character on every chat route, with or without tools
        // (#4082). Only the raw-completion display keeps it, and only on a
        // filter that parses no calls (`with_plain_leading_whitespace`).
        let lead_json = self.lead_json_possible();
        let keep_ws =
            self.keep_leading_whitespace && !self.hold_ws_after_call && !self.bare_function_calls;
        let drop_ws = !keep_ws && !self.content_started;
        if drop_ws {
            self.take_post_close_gap(acc);
            self.drop_held_ws(acc);
        }
        let mut held = String::new();
        let mut positions = 0;
        let out = if lead_json {
            &mut held
        } else {
            &mut acc.content
        };
        if !drop_ws {
            self.post_close_ws = None;
            out.push_str(&self.held_ws);
            positions += self.held_ws_positions;
            self.held_ws.clear();
            self.held_ws_positions = 0;
        }
        self.hold_ws_after_call = false;
        if std::mem::take(&mut self.content_separator) {
            out.push('\n');
        }
        let visible = self.buffer[..n].trim_end().len();
        out.push_str(&self.buffer[..visible]);
        positions += self.drain_fragment_lengths(visible);
        self.buffer.drain(..visible);
        if lead_json {
            self.push_visible(held, positions, acc);
        } else {
            acc.consumed_positions += positions;
        }
        self.content_started = true;
        self.reply_started = true;
        self.muse_boundary = false;
        self.hold_ws(n - visible);
    }

    /// Move the first `n` buffered bytes (whitespace) into the held run.
    fn hold_ws(&mut self, n: usize) {
        if n > 0 {
            self.held_ws.push_str(&self.buffer[..n]);
            self.held_ws_positions += self.drain_fragment_lengths(n);
            self.buffer.drain(..n);
        }
    }

    /// Report the held whitespace that directly followed a thinking close as
    /// `post_thinking_gap`, ahead of dropping it (#2464): the non-streamed
    /// `--reasoning-format none` form keeps it after the close marker.
    fn take_post_close_gap(&mut self, acc: &mut Drained) {
        if let Some((start, end)) = self.post_close_ws.take() {
            let end = end.unwrap_or(self.held_ws.len()).min(self.held_ws.len());
            if start < end {
                acc.gap.push_str(&self.held_ws[start..end]);
            }
        }
    }

    /// Drop the held whitespace, counting its positions as suppressed.
    fn drop_held_ws(&mut self, acc: &mut Drained) {
        acc.suppress(self.held_ws_positions);
        self.held_ws.clear();
        self.held_ws_positions = 0;
    }

    /// Emit the first `n` buffered bytes of a Harmony `analysis` body as
    /// reasoning, trimmed per body and separated by `\n` like `try_harmony`'s
    /// `reasoning_content` (#2464).
    fn emit_harmony_reasoning(&mut self, mut n: usize, acc: &mut Drained) {
        let text = &self.buffer[..n];
        let lead = text.len() - text.trim_start().len();
        if lead > 0 {
            let positions = self.drain_fragment_lengths(lead);
            let held = &mut self.harmony_reasoning;
            if held.at_body_start {
                acc.suppress(positions);
            } else {
                held.held.push_str(&self.buffer[..lead]);
                held.held_positions += positions;
            }
            self.buffer.drain(..lead);
            n -= lead;
        }
        if n == 0 {
            return;
        }
        let held = &mut self.harmony_reasoning;
        if std::mem::take(&mut held.separator) {
            acc.reasoning.push('\n');
        }
        acc.reasoning.push_str(&held.held);
        acc.consumed_positions += held.held_positions;
        held.held.clear();
        held.held_positions = 0;
        held.at_body_start = false;
        held.started = true;
        let visible = self.buffer[..n].trim_end().len();
        acc.reasoning.push_str(&self.buffer[..visible]);
        acc.consumed_positions += self.drain_fragment_lengths(visible);
        self.buffer.drain(..visible);
        let trail = n - visible;
        if trail > 0 {
            let positions = self.drain_fragment_lengths(trail);
            let held = &mut self.harmony_reasoning;
            held.held.push_str(&self.buffer[..trail]);
            held.held_positions += positions;
            self.buffer.drain(..trail);
        }
    }

    /// Drop the trailing whitespace held for a Harmony `analysis` body.
    fn drop_held_reasoning_ws(&mut self, acc: &mut Drained) {
        let held = &mut self.harmony_reasoning;
        acc.suppress(held.held_positions);
        held.held.clear();
        held.held_positions = 0;
    }

    /// Update the #2394 / #2464 whitespace rules for a state change. `applied`
    /// is `false` when the ATEM guard swallowed the action.
    fn after_transition(
        &mut self,
        before: FilterState,
        applied: bool,
        action: DelimiterAction,
        acc: &mut Drained,
    ) {
        if !applied {
            return;
        }
        // Any later delimiter ends the run of whitespace right after a
        // thinking close; only that run is the non-streamed gap.
        if let Some((_, end @ None)) = &mut self.post_close_ws {
            *end = Some(self.held_ws.len());
        }
        if action.is_harmony() || action.is_muse() {
            self.post_close_ws = None;
            // A Harmony or Muse header or terminator ends the previous message,
            // and `try_harmony` / `split_muse_channels` trim every body: its
            // trailing whitespace is gone.
            self.drop_held_ws(acc);
            self.hold_ws_after_call = false;
            self.drop_held_reasoning_ws(acc);
        }
        self.muse_boundary =
            matches!(action, DelimiterAction::ExitMuseMessage) && !self.harmony_active;
        let after = self.state;
        if after != FilterState::Content {
            // The held content whitespace stays held: it is content only if
            // visible text follows the call or reasoning block (#2464).
            self.leading_trim = LeadingTrim::None;
            if matches!(
                action,
                DelimiterAction::EnterHarmonyThinking | DelimiterAction::EnterMuseThinking
            ) {
                let reasoning = &mut self.harmony_reasoning;
                reasoning.at_body_start = true;
                reasoning.separator = reasoning.started;
            }
            return;
        }
        match action {
            DelimiterAction::EnterHarmonyContent
            | DelimiterAction::EnterMuseContent
            | DelimiterAction::ExitMuseMessage => {
                self.leading_trim = LeadingTrim::Whitespace;
                self.content_separator = self.content_started;
            }
            DelimiterAction::ExitThinking if before == FilterState::Thinking => {
                self.leading_trim = LeadingTrim::Newlines;
                self.post_close_ws = Some((self.held_ws.len(), None));
            }
            _ => {}
        }
        if matches!(
            before,
            FilterState::ToolCall | FilterState::InklingInvoke | FilterState::BareFunction
        ) {
            self.hold_ws_after_call = true;
        }
    }

    /// Find the earliest complete delimiter in the buffer.
    ///
    /// Returns `(byte_position, delimiter_len, action)`.
    fn find_earliest_delimiter(
        &self,
        end_of_stream: bool,
    ) -> Option<(usize, usize, DelimiterAction)> {
        if self.state == FilterState::InklingInvoke {
            // Like the structural parser, close at the first end-message
            // marker. The body is opaque and the end needs no control token.
            return self.buffer.find(inkling::END_MESSAGE).map(|pos| {
                (
                    pos,
                    inkling::END_MESSAGE.len(),
                    DelimiterAction::ExitToolCall,
                )
            });
        }
        if self.bare_capped {
            return None;
        }
        if self.state == FilterState::BareFunction {
            return self.bare_function_close();
        }
        // A block its final parser closes at one marker ends only there.
        if self.state == FilterState::ToolCall
            && let Some(close) = self.tool_call_close
        {
            if close == "]]>" {
                return self
                    .buffer
                    .find(close)
                    .map(|pos| (pos, close.len(), DelimiterAction::MiniCpmCdata(false)));
            }
            if close == super::formats::MINICPM5_FN_CLOSE
                && let Some(pos) = self.buffer.find("<![CDATA[")
                && !self.buffer[..pos].contains(close)
            {
                return Some((pos, "<![CDATA[".len(), DelimiterAction::MiniCpmCdata(true)));
            }
            return self
                .find_delimiter(close, DelimiterAction::ExitToolCall)
                .map(|pos| (pos, close.len(), DelimiterAction::ExitToolCall));
        }

        let mut earliest: Option<(usize, usize, DelimiterAction)> = None;

        // Inside Harmony output only Harmony markers (and a Muse-style
        // `<|start|>assistant to=` role recipient, which keeps such a call
        // suppressed) move the filter. `try_harmony` never interprets another
        // family's markers, so a `</tool_call>` in call arguments or a
        // `</think>` in the `analysis` channel is text there; acting on it here
        // would stream the rest of the call or the chain-of-thought as content
        // (#1743).
        let (chat_delimiters, atem_openers): (&[_], &[_]) = if self.harmony_active {
            (&[], &[])
        } else {
            (CHAT_DELIMITERS, ATEM_DYNAMIC_OPENERS)
        };

        // The four DSML rows share `｜DSML｜`; one search for it stands in for
        // four full-buffer searches in the common reply that has none.
        let mut dsml_present: Option<bool> = None;
        for &(delim, action) in chat_delimiters {
            if self.minimax_block_is_text(delim) {
                continue;
            }
            if is_dsml_row(delim)
                && !*dsml_present.get_or_insert_with(|| self.buffer.contains(DSML_MARK))
            {
                continue;
            }
            if let Some(pos) = self.find_delimiter(delim, action) {
                if !end_of_stream && self.complete_prefix_is_still_ambiguous(pos, delim) {
                    continue;
                }
                match earliest {
                    Some((best_pos, best_len, _)) => {
                        // Pick earliest position; on tie, pick longest delimiter
                        if pos < best_pos || (pos == best_pos && delim.len() > best_len) {
                            earliest = Some((pos, delim.len(), action));
                        }
                    }
                    None => {
                        earliest = Some((pos, delim.len(), action));
                    }
                }
            }
        }

        if self.answer_wrapper && !self.harmony_active && self.state == FilterState::Content {
            for &marker in ANSWER_WRAPPER {
                if let Some(pos) = self.buffer.find(marker) {
                    earliest =
                        choose_earlier(earliest, (pos, marker.len(), DelimiterAction::Strip));
                }
            }
        }

        for &(prefix, action) in atem_openers {
            if let Some((pos, len)) = self.find_atem_dynamic_open(prefix, end_of_stream) {
                earliest = choose_earlier(earliest, (pos, len, action));
            }
        }

        if let Some(candidate) = self.find_muse_recipient_header(end_of_stream) {
            earliest = choose_earlier(earliest, candidate);
        }

        if let Some(MuseHeader::Delimiter(pos, len, action)) =
            self.scan_inkling_header(end_of_stream)
        {
            earliest = choose_earlier(earliest, (pos, len, action));
        }

        if let Some(HarmonyHeader::Delimiter(pos, len, action)) =
            self.scan_harmony_header(end_of_stream)
        {
            earliest = choose_earlier(earliest, (pos, len, action));
        }

        // A bare Qwen3-Coder opener (#3959). One whose name is still
        // undecided owns everything after it, like a pending header.
        match self.scan_bare_function(end_of_stream) {
            Some(BareOpener::Delimiter(pos, len, action)) => {
                earliest = choose_earlier(earliest, (pos, len, action));
            }
            Some(BareOpener::Pending(opener))
                if earliest.is_some_and(|(pos, _, _)| pos >= opener) =>
            {
                return None;
            }
            _ => {}
        }

        // Granite's wrapper tags and a MiniMax M2 bare `<invoke name=`
        // (#3973). A `<response>` still undecided owns everything after it.
        match self.scan_wrapper_markup(end_of_stream) {
            Some(WrapperMarkup::Delimiter(pos, len, action)) => {
                earliest = choose_earlier(earliest, (pos, len, action));
            }
            Some(WrapperMarkup::Pending(at)) if earliest.is_some_and(|(pos, _, _)| pos >= at) => {
                return None;
            }
            _ => {}
        }

        if self.harmony_active {
            for &terminator in HARMONY_TERMINATORS {
                if let Some(pos) = self.buffer.find(terminator) {
                    earliest = choose_earlier(
                        earliest,
                        (pos, terminator.len(), DelimiterAction::ExitHarmonyMessage),
                    );
                }
            }
        }

        // A recipient-bearing header (Muse `<|start|>assistant to=...`,
        // Harmony `<|channel|>...`) still waiting for its `<|message|>` owns
        // everything after it: a later delimiter must not be acted on (and the
        // header text emitted) before the header resolves.
        if !end_of_stream
            && let Some(header) = self.unterminated_header_start()
            && earliest.is_some_and(|(pos, _, _)| pos > header)
        {
            return None;
        }
        // A pending Inkling header starts with `<|message_model|>`, which is
        // itself a `Strip` row: consuming it would stream the recipient.
        if !end_of_stream
            && let Some(MuseHeader::Pending(header)) = self.scan_inkling_header(false)
            && earliest.is_some_and(|(pos, _, _)| pos >= header)
        {
            return None;
        }

        earliest.map(|found| self.cap_tagged_block(found))
    }

    /// Find the first Harmony channel header, including the
    /// `<|start|>assistant` role header in front of it, and route it as
    /// `try_harmony` does.
    ///
    /// A header whose `<|message|>` lies within [`MAX_HEADER_HOLD`] bytes is a
    /// [`HarmonyHeader::Delimiter`]; one that may still reach it is
    /// [`HarmonyHeader::Pending`]. A `<|channel|>` that runs past the bound, or
    /// is still open at end of stream, is not a header before any Harmony
    /// output: `try_harmony` declines a reply with no `<|message|>`, so the
    /// non-streamed content keeps a literal `<|channel|>` mention, and the scan
    /// moves on to the next one. After Harmony output it is suppressed with
    /// everything behind it, which is what `try_harmony` does with a header
    /// that never reaches `<|message|>`.
    fn scan_harmony_header(&self, end_of_stream: bool) -> Option<HarmonyHeader> {
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(HARMONY_CHANNEL) {
            let channel = from + rel;
            if self.is_literal_header_at(channel) {
                from = channel + HARMONY_CHANNEL.len();
                continue;
            }
            let (start, role) = self.harmony_role_header(channel);
            let header_from = channel + HARMONY_CHANNEL.len();
            let tail = &self.buffer[header_from..];
            match tail.find(HARMONY_MESSAGE) {
                Some(message_rel) if message_rel <= MAX_HEADER_HOLD => {
                    let action = match formats::harmony_route(role, &tail[..message_rel]) {
                        HarmonyRoute::Reasoning => DelimiterAction::EnterHarmonyThinking,
                        HarmonyRoute::Content => DelimiterAction::EnterHarmonyContent,
                        HarmonyRoute::ToolCall | HarmonyRoute::Drop => {
                            DelimiterAction::EnterHarmonySuppressed
                        }
                    };
                    let len = header_from + message_rel + HARMONY_MESSAGE.len() - start;
                    return Some(HarmonyHeader::Delimiter(start, len, action));
                }
                None if !end_of_stream && tail.len() <= MAX_HEADER_HOLD => {
                    return Some(HarmonyHeader::Pending(start));
                }
                _ => {}
            }
            if self.harmony_active {
                return Some(if end_of_stream {
                    HarmonyHeader::Delimiter(
                        start,
                        self.buffer.len() - start,
                        DelimiterAction::Strip,
                    )
                } else {
                    // Consume the markers; the over-long header text and any
                    // body behind it stream into the suppressed state.
                    HarmonyHeader::Delimiter(
                        start,
                        header_from - start,
                        DelimiterAction::EnterHarmonySuppressed,
                    )
                });
            }
            from = header_from;
        }
        None
    }

    /// Byte offset where the Harmony header whose `<|channel|>` sits at
    /// `channel` begins, and the role-header suffix in front of it: the role
    /// header is part of the header when present, and a `to=` recipient in it
    /// makes the message a tool call, as in `try_harmony` (#2464). Only the
    /// bytes a role header can span before the marker are searched;
    /// `harmony_role_suffix` rejects a longer suffix on both paths.
    fn harmony_role_header(&self, channel: usize) -> (usize, &str) {
        let mut from =
            channel.saturating_sub(HARMONY_ASSISTANT.len() + formats::HARMONY_MAX_ROLE_SUFFIX);
        while !self.buffer.is_char_boundary(from) {
            from -= 1;
        }
        match formats::harmony_role_suffix(&self.buffer[from..channel]) {
            Some(role) => (channel - role.len() - HARMONY_ASSISTANT.len(), role),
            None => (channel, ""),
        }
    }

    /// Start of a Muse or Harmony header that has not reached its
    /// `<|message|>` yet. Such a header can outgrow the `max_delim_len`
    /// partial-match window (`commentary to=functions.NAME <|constrain|>json`
    /// is longer than every fixed delimiter), so it is held explicitly, but
    /// only for [`MAX_HEADER_HOLD`] bytes: a literal `<|channel|>` in prose
    /// must not stall the stream (and grow the buffer every `feed()` scans)
    /// until the end of generation.
    fn unterminated_header_start(&self) -> Option<usize> {
        let harmony = match self.scan_harmony_header(false) {
            Some(HarmonyHeader::Pending(start)) => Some(start),
            _ => None,
        };
        let muse_boundary = match self.scan_muse_boundary_header(false) {
            Some(MuseHeader::Pending(start)) => Some(start),
            _ => None,
        };
        let muse_assistant = match self.scan_muse_assistant_header(false) {
            Some(MuseHeader::Pending(start)) => Some(start),
            _ => None,
        };
        let inkling = match self.scan_inkling_header(false) {
            Some(MuseHeader::Pending(start)) => Some(start),
            _ => None,
        };
        harmony
            .into_iter()
            .chain(inkling)
            .chain(muse_boundary)
            .chain(muse_assistant)
            .chain(self.pending_harmony_role_header())
            .min()
    }

    /// Start of a Harmony role header (`<|start|>assistant` plus a suffix such
    /// as `  to=functions.NAME`) whose `<|channel|>` has not arrived yet. It
    /// must be held, not streamed: once the channel arrives the whole header
    /// may route to a tool call (#2464 security review). Pending while the
    /// suffix has the shape `formats::harmony_role_suffix` accepts (whitespace
    /// first, no `<|`, at most `HARMONY_MAX_ROLE_SUFFIX` bytes), optionally
    /// followed by a partial `<|channel|>`.
    fn pending_harmony_role_header(&self) -> Option<usize> {
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(HARMONY_ASSISTANT) {
            let pos = from + rel;
            if self.is_literal_header_at(pos) {
                from = pos + HARMONY_ASSISTANT.len();
                continue;
            }
            let tail = &self.buffer[pos + HARMONY_ASSISTANT.len()..];
            let (suffix, rest) = tail.split_at(tail.find("<|").unwrap_or(tail.len()));
            if suffix.starts_with(char::is_whitespace)
                && suffix.len() <= formats::HARMONY_MAX_ROLE_SUFFIX
                && rest.len() < HARMONY_CHANNEL.len()
                && HARMONY_CHANNEL.starts_with(rest)
            {
                return Some(pos);
            }
            from = pos + HARMONY_ASSISTANT.len();
        }
        None
    }

    /// Scan for an Inkling recipient header,
    /// `<|message_model|>NAME<|content_invoke_tool_json|>` (#3228). The name
    /// is not content, so a `<|message_model|>` followed by recipient-shaped
    /// text is held until its kind marker arrives: an invoke marker makes the
    /// whole header one `EnterInklingInvoke` delimiter, and any other marker drops
    /// the name with the header. Text that outgrows
    /// [`inkling::MAX_RECIPIENT_BYTES`], or is still open at end of stream, is
    /// not a header and streams as before (the fixed rows strip the marker).
    fn scan_inkling_header(&self, end_of_stream: bool) -> Option<MuseHeader> {
        if self.harmony_active || self.atem_depth > 0 {
            return None;
        }
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(inkling::MESSAGE) {
            let pos = from + rel;
            let after = pos + inkling::MESSAGE.len();
            if self.is_literal_header_at(pos) {
                from = after;
                continue;
            }
            let tail = &self.buffer[after..];
            match inkling::header(tail) {
                inkling::Header::Invoke(len) => {
                    return Some(MuseHeader::Delimiter(
                        pos,
                        inkling::MESSAGE.len() + len,
                        DelimiterAction::EnterInklingInvoke,
                    ));
                }
                inkling::Header::Pending if !end_of_stream => {
                    return Some(MuseHeader::Pending(pos));
                }
                _ => {}
            }
            from = after;
        }
        None
    }

    /// Scan for a boundary `[ws]to=<recipient><|message|>` Muse header at the
    /// start of the assistant turn (when `<|start|>assistant` was primed by the
    /// generation prompt) or immediately after `<|eom|>` / `<|eot|>`.
    fn scan_muse_boundary_header(&self, end_of_stream: bool) -> Option<MuseHeader> {
        if !self.muse_boundary
            || self.harmony_active
            || self.atem_depth > 0
            || self.state != FilterState::Content
        {
            return None;
        }
        let buf = &self.buffer;
        let ws_len = buf.len() - buf.trim_start().len();
        if ws_len > MAX_HEADER_HOLD {
            return None;
        }
        let after_ws = &buf[ws_len..];
        if after_ws.is_empty() {
            return (!end_of_stream).then_some(MuseHeader::Pending(0));
        }
        if self.is_literal_header_at(ws_len) {
            return None;
        }
        if after_ws.len() < 3 && "to=".starts_with(after_ws) {
            return (!end_of_stream).then_some(MuseHeader::Pending(0));
        }
        let tail = after_ws.strip_prefix("to=")?;
        let (recipient, from_lt) = tail.split_at(tail.find('<').unwrap_or(tail.len()));
        if !super::atem::is_valid_muse_recipient(recipient) {
            return None;
        }
        if from_lt.starts_with(MUSE_MESSAGE) {
            let len = ws_len + "to=".len() + recipient.len() + MUSE_MESSAGE.len();
            return Some(MuseHeader::Delimiter(
                0,
                len,
                muse_recipient_action(recipient, false),
            ));
        }
        if !end_of_stream && from_lt.len() < MUSE_MESSAGE.len() && MUSE_MESSAGE.starts_with(from_lt)
        {
            return Some(MuseHeader::Pending(0));
        }
        None
    }

    /// Scan for an explicit `<|start|>assistant to=<recipient><|message|>` Muse
    /// header anywhere in the buffer within [`MAX_HEADER_HOLD`] bytes.
    fn scan_muse_assistant_header(&self, end_of_stream: bool) -> Option<MuseHeader> {
        let mut from = 0;
        while let Some(rel) = self.buffer[from..].find(MUSE_ASSISTANT_TO) {
            let pos = from + rel;
            let recipient_start = pos + MUSE_ASSISTANT_TO.len();
            if self.is_literal_header_at(pos) {
                from = recipient_start;
                continue;
            }
            let tail = &self.buffer[recipient_start..];
            match tail.find(MUSE_MESSAGE) {
                Some(message_rel) if message_rel <= MAX_HEADER_HOLD => {
                    // A Harmony role header (`<|start|>assistant to=functions.NAME<|channel|>
                    // ...`) belongs to `scan_harmony_header`, which routes it the way
                    // `try_harmony` does and keeps Harmony isolation live (#2464).
                    let region = &tail[..message_rel];
                    if region
                        .find(HARMONY_CHANNEL)
                        .is_some_and(|channel| !region[..channel].contains("<|"))
                    {
                        from = recipient_start;
                        continue;
                    }
                    let recipient = region.trim();
                    let action = muse_recipient_action(recipient, self.harmony_active);
                    return Some(MuseHeader::Delimiter(
                        pos,
                        recipient_start + message_rel + MUSE_MESSAGE.len() - pos,
                        action,
                    ));
                }
                None if !end_of_stream && tail.len() <= MAX_HEADER_HOLD => {
                    return Some(MuseHeader::Pending(pos));
                }
                None if end_of_stream && tail.len() <= MAX_HEADER_HOLD => {
                    return Some(MuseHeader::Delimiter(
                        pos,
                        self.buffer.len() - pos,
                        DelimiterAction::Strip,
                    ));
                }
                _ => {}
            }
            from = recipient_start;
        }
        None
    }

    fn find_muse_recipient_header(
        &self,
        end_of_stream: bool,
    ) -> Option<(usize, usize, DelimiterAction)> {
        let mut earliest: Option<(usize, usize, DelimiterAction)> = None;
        if let Some(MuseHeader::Delimiter(pos, len, action)) =
            self.scan_muse_boundary_header(end_of_stream)
        {
            earliest = choose_earlier(earliest, (pos, len, action));
        }
        if let Some(MuseHeader::Delimiter(pos, len, action)) =
            self.scan_muse_assistant_header(end_of_stream)
        {
            earliest = choose_earlier(earliest, (pos, len, action));
        }
        earliest
    }

    fn find_atem_dynamic_open(&self, prefix: &str, end_of_stream: bool) -> Option<(usize, usize)> {
        let mut search_from = 0usize;
        while let Some(rel) = self.buffer[search_from..].find(prefix) {
            let pos = search_from + rel;
            let after = pos + prefix.len();
            if self.is_literal_header_at(pos) {
                search_from = after;
                continue;
            }
            if after == self.buffer.len() {
                if end_of_stream {
                    return Some((pos, prefix.len()));
                }
                return None;
            }
            let next = self.buffer[after..].chars().next()?;
            if next.is_whitespace() || next == '>' {
                return Some((pos, prefix.len()));
            }
            search_from = after;
        }
        None
    }

    fn complete_prefix_is_still_ambiguous(&self, pos: usize, delim: &str) -> bool {
        let suffix_from_match = &self.buffer[pos..];
        CHAT_DELIMITERS.iter().any(|(other, _)| {
            other.len() > delim.len()
                && other.starts_with(delim)
                && suffix_from_match.len() < other.len()
                && other.starts_with(suffix_from_match)
        })
    }

    /// Find how many bytes at the start of the buffer are safe to emit,
    /// i.e. no suffix of the buffer could be the start of a delimiter.
    fn safe_emit_length(&self) -> usize {
        let buf = &self.buffer;
        let buf_len = buf.len();
        if buf_len == 0 {
            return 0;
        }

        if self.state == FilterState::InklingInvoke {
            let end = inkling::END_MESSAGE.as_bytes();
            return (1..end.len())
                .rev()
                .find(|&len| buf.as_bytes().ends_with(&end[..len]))
                .map_or(buf_len, |len| buf_len - len);
        }

        // Each hold keeps the text from its own start, so the earliest one
        // bounds what is safe: a header still waiting for its `<|message|>`
        // must not release an undecided `<function=` opener in front of it,
        // or the output would depend on where the fragments were cut (#4084).
        let holds = [
            self.unterminated_header_start(),
            self.bare_safe_emit_length(),
            self.wrapper_safe_emit_length(),
        ];
        if let Some(safe) = holds.into_iter().flatten().min() {
            return safe;
        }

        // Only check positions near the end (within max_delim_len - 1 bytes)
        let check_from = buf_len.saturating_sub(self.max_delim_len.saturating_sub(1));

        for (i, _) in buf.char_indices() {
            if i < check_from {
                continue;
            }
            let suffix = &buf[i..];
            for &(delim, _) in CHAT_DELIMITERS {
                // A suffix is a partial match if it's a proper prefix of a
                // delimiter (shorter, and the delimiter starts with it).
                if suffix.len() < delim.len() && delim.starts_with(suffix) {
                    return i;
                }
            }
            for &(prefix, _) in ATEM_DYNAMIC_OPENERS {
                if suffix.len() < prefix.len() && prefix.starts_with(suffix) {
                    return i;
                }
                if suffix == prefix {
                    return i;
                }
                if suffix.starts_with(prefix) {
                    let after = prefix.len();
                    if suffix[after..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_whitespace() || c == '>' || suffix.len() == after)
                    {
                        return i;
                    }
                }
            }
            if MUSE_ASSISTANT_TO.starts_with(suffix)
                || HARMONY_ASSISTANT_CHANNEL.starts_with(suffix)
                || HARMONY_CHANNEL.starts_with(suffix)
                || self.is_partial_bare_opener(suffix)
                || self.is_partial_wrapper_marker(suffix)
            {
                return i;
            }
            if self.answer_wrapper
                && self.state == FilterState::Content
                && ANSWER_WRAPPER
                    .iter()
                    .any(|m| suffix.len() < m.len() && m.starts_with(suffix))
            {
                return i;
            }
            if self.harmony_active
                && HARMONY_TERMINATORS
                    .iter()
                    .any(|t| suffix.len() < t.len() && t.starts_with(suffix))
            {
                return i;
            }
            if suffix.starts_with(MUSE_ASSISTANT_TO)
                && !suffix[MUSE_ASSISTANT_TO.len()..].contains(MUSE_MESSAGE)
            {
                return i;
            }
        }

        buf_len
    }

    /// Apply a delimiter action to transition the state machine. Returns
    /// `false` when the ATEM nesting guard swallowed the action.
    fn apply_action(&mut self, action: DelimiterAction) -> bool {
        match action {
            action if self.atem_depth > 0 && !action.is_atem() => return false,
            DelimiterAction::EnterThinking => self.state = FilterState::Thinking,
            DelimiterAction::ExitThinking => self.state = FilterState::Content,
            DelimiterAction::EnterToolCall => self.state = FilterState::ToolCall,
            DelimiterAction::EnterInklingInvoke => self.state = FilterState::InklingInvoke,
            DelimiterAction::ExitToolCall => {
                self.atem_depth = 0;
                self.atem_wrapper_depth = 0;
                self.state = FilterState::Content;
            }
            DelimiterAction::EnterMuseContent => {
                self.muse_active = true;
                self.muse_in_tool_message = false;
                self.state = FilterState::Content;
            }
            DelimiterAction::EnterMuseThinking => {
                self.muse_active = true;
                self.muse_in_tool_message = false;
                self.state = FilterState::Thinking;
            }
            DelimiterAction::EnterMuseToolCall => {
                self.muse_active = true;
                self.muse_in_tool_message = true;
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::ExitMuseMessage => {
                self.muse_in_tool_message = false;
                self.state = FilterState::Content;
            }
            DelimiterAction::Strip => { /* consume delimiter, no state change */ }
            DelimiterAction::EnterAtemBlock => {
                self.atem_wrapper_depth = self.atem_wrapper_depth.saturating_add(1);
                self.atem_depth = self.atem_depth.saturating_add(1);
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::EnterAtemInvoke | DelimiterAction::EnterAtemParameter => {
                self.atem_depth = self.atem_depth.saturating_add(1);
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::ExitAtemBlock => {
                if self.atem_wrapper_depth > 0 {
                    self.atem_wrapper_depth -= 1;
                }
                if self.atem_wrapper_depth == 0 {
                    self.atem_depth = 0;
                    if !self.muse_in_tool_message {
                        self.state = FilterState::Content;
                    }
                } else if self.atem_depth > self.atem_wrapper_depth {
                    self.atem_depth -= 1;
                }
            }
            DelimiterAction::ExitAtemInvoke | DelimiterAction::ExitAtemParameter => {
                if self.atem_wrapper_depth > 0 {
                    if self.atem_depth > self.atem_wrapper_depth {
                        self.atem_depth -= 1;
                    }
                } else if self.atem_depth > 0 {
                    self.atem_depth -= 1;
                    if self.atem_depth == 0 && !self.muse_in_tool_message {
                        self.state = FilterState::Content;
                    }
                }
            }
            DelimiterAction::EnterHarmonyContent => {
                self.harmony_active = true;
                self.muse_in_tool_message = false;
                self.state = FilterState::Content;
            }
            DelimiterAction::EnterHarmonyThinking => {
                self.harmony_active = true;
                self.muse_in_tool_message = false;
                self.state = FilterState::Thinking;
            }
            DelimiterAction::EnterHarmonySuppressed | DelimiterAction::ExitHarmonyMessage => {
                self.harmony_active = true;
                self.muse_in_tool_message = false;
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::EnterBareFunction => {
                self.bare_family = Some(BareFamily::Qwen3Coder);
                self.bare_calls += 1;
                self.state = FilterState::BareFunction;
            }
            DelimiterAction::DropBareOpener => {
                self.bare_family = Some(BareFamily::Qwen3Coder);
                self.bare_calls += 1;
            }
            DelimiterAction::EnterBareFunctionary => {
                self.bare_family = Some(BareFamily::Functionary);
                self.state = FilterState::BareFunction;
            }
            DelimiterAction::ExitBareFunction => {
                self.bare_close_pending = self.bare_family == Some(BareFamily::Qwen3Coder);
                self.state = FilterState::Content;
            }
            DelimiterAction::EnterBareCapped => {
                self.bare_capped = true;
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::EnterGraniteWrapper => self.granite_open = true,
            DelimiterAction::ExitGraniteWrapper => self.granite_open = false,
            DelimiterAction::EnterMinimaxInvoke => {
                self.bare_family = Some(BareFamily::MinimaxM2);
                self.bare_by_wrapper = false;
                self.state = FilterState::ToolCall;
            }
            DelimiterAction::MiniCpmCdata(inside) => {
                self.tool_call_close = Some(if inside {
                    "]]>"
                } else {
                    super::formats::MINICPM5_FN_CLOSE
                });
            }
            DelimiterAction::EnterMiniCPM5Function => {
                self.bare_family = Some(BareFamily::MiniCPM5);
                self.bare_by_wrapper = false;
                self.state = FilterState::ToolCall;
            }
        }
        true
    }
}

impl DelimiterAction {
    /// A Harmony header or terminator.
    fn is_harmony(self) -> bool {
        matches!(
            self,
            DelimiterAction::EnterHarmonyContent
                | DelimiterAction::EnterHarmonyThinking
                | DelimiterAction::EnterHarmonySuppressed
                | DelimiterAction::ExitHarmonyMessage
        )
    }

    /// A Muse channel header or terminator.
    fn is_muse(self) -> bool {
        matches!(
            self,
            DelimiterAction::EnterMuseContent
                | DelimiterAction::EnterMuseThinking
                | DelimiterAction::EnterMuseToolCall
                | DelimiterAction::ExitMuseMessage
        )
    }

    fn is_atem(self) -> bool {
        matches!(
            self,
            DelimiterAction::EnterAtemBlock
                | DelimiterAction::ExitAtemBlock
                | DelimiterAction::EnterAtemInvoke
                | DelimiterAction::ExitAtemInvoke
                | DelimiterAction::EnterAtemParameter
                | DelimiterAction::ExitAtemParameter
        )
    }
}

fn muse_recipient_action(recipient: &str, harmony_active: bool) -> DelimiterAction {
    if harmony_active {
        return match recipient {
            "" => DelimiterAction::Strip,
            _ => DelimiterAction::EnterHarmonySuppressed,
        };
    }
    match recipient {
        "self" => DelimiterAction::EnterMuseThinking,
        "user" | "" => DelimiterAction::EnterMuseContent,
        _ => DelimiterAction::EnterMuseToolCall,
    }
}

fn choose_earlier(
    current: Option<(usize, usize, DelimiterAction)>,
    candidate: (usize, usize, DelimiterAction),
) -> Option<(usize, usize, DelimiterAction)> {
    match current {
        Some((best_pos, best_len, best_action)) => {
            let (pos, len, action) = candidate;
            if pos < best_pos || (pos == best_pos && len > best_len) {
                Some((pos, len, action))
            } else {
                Some((best_pos, best_len, best_action))
            }
        }
        None => Some(candidate),
    }
}

#[path = "stream_filter_bare.rs"]
mod bare;

#[path = "stream_filter_wrappers.rs"]
mod wrappers;

#[path = "stream_filter_granite.rs"]
mod granite;

#[path = "stream_filter_spans.rs"]
mod spans;

#[path = "stream_filter_lead_json.rs"]
mod lead_json;

pub(crate) use self::spans::bare_call_spans;

use self::bare::{BareClose, BareFamily, BareOpener, OpenerScan, ToolNames};
use self::granite::GraniteScan;
use self::wrappers::WrapperMarkup;

#[cfg(test)]
mod tests {
    use super::*;

    // Accepted design constraint: any model (including non-thinking models)
    // that emits literal `<think>…</think>` text in its response will have
    // that text routed to `reasoning_content` rather than `content`.  This is
    // intentional and matches the non-streaming `strip_thinking` behavior in
    // `tool_calls::parser` — both paths treat the markers as structural
    // regardless of context.  A model that wants to discuss the `<think>` tag
    // as prose should escape or paraphrase it.

    // -- Basic passthrough --

    #[test]
    fn no_special_tokens_passthrough() {
        let mut f = StreamFilter::new();
        assert_eq!(
            f.feed("Hello world").content,
            Some("Hello world".to_string())
        );
    }

    #[test]
    fn empty_fragment() {
        let mut f = StreamFilter::new();
        let out = f.feed("");
        assert_eq!(out.content, None);
        assert_eq!(out.reasoning, None);
        assert_eq!(out.suppressed_positions, 0);
        assert_eq!(
            out.consumed_positions, 1,
            "empty decoded text still consumes one generated token position"
        );
        assert_eq!(f.flush(), FilterOutput::default());
    }

    // -- Thinking blocks --

    #[test]
    fn thinking_only() {
        let mut f = StreamFilter::new();
        let result = f.feed("<|channel>thought\nI should search.<channel|><turn|>");
        assert_eq!(result.content, None);
    }

    #[test]
    fn thinking_then_content() {
        let mut f = StreamFilter::new();
        assert_eq!(
            f.feed("<|channel>thought\nPlanning.<channel|>Here is the answer.")
                .content,
            Some("Here is the answer.".to_string())
        );
    }

    #[test]
    fn inkling_thinking_then_answer_wrappers_are_filtered() {
        let mut filter = StreamFilter::new();
        let output = filter.feed(
            "<|content_thinking|>Plan.<|end_message|><|message_model|><|content_text|>Answer.",
        );
        assert_eq!(output.reasoning.as_deref(), Some("Plan."));
        assert_eq!(output.content.as_deref(), Some("Answer."));
        assert_eq!(output.thinking_open, Some("<|content_thinking|>"));
        assert_eq!(output.thinking_close, Some("<|end_message|>"));
    }

    #[test]
    fn literal_inkling_frame_end_preserves_tail_like_nonstreaming_parse() {
        use crate::server::qwen4_output_markers::LiteralThinkMask;
        use crate::server::tool_calls::parse_tool_calls_with_context;

        for argument in ["value", "</tool_call>"] {
            let raw = format!(
                r#"<|message_model|>example<|content_invoke_tool_json|>{{"name":"example","args":{{"text":"{argument}"}}}}<|end_message|>tail <|end_message|>"#
            );
            let (mask, masked) = LiteralThinkMask::mask(&raw, &[]).unwrap();
            let mut parsed = parse_tool_calls_with_context(&masked, None, false);
            mask.unmask_parsed(&mut parsed);
            assert!(parsed.errors.is_empty());
            assert_eq!(parsed.tool_calls.len(), 1);
            assert_eq!(parsed.content, "tail <|end_message|>");

            for chunk_size in [1, 7, raw.len()] {
                let mut filter = StreamFilter::new();
                let mut visible = String::new();
                for chunk in raw.as_bytes().chunks(chunk_size) {
                    let output = filter.feed_literal(std::str::from_utf8(chunk).unwrap());
                    visible.push_str(output.content.as_deref().unwrap_or_default());
                    assert!(output.reasoning.is_none());
                    assert!(output.thinking_close.is_none());
                }
                visible.push_str(filter.flush().content.as_deref().unwrap_or_default());
                assert_eq!(
                    visible, parsed.content,
                    "{argument}, chunk size {chunk_size}"
                );
            }
        }
    }

    #[test]
    fn literal_inkling_end_does_not_close_other_tool_blocks() {
        for (input, expected) in [
            (
                "<|content_invoke_tool_json|>bare<|end_message|>hidden",
                None,
            ),
            (
                "<tool_call>body<|end_message|>hidden</tool_call>tail",
                Some("tail"),
            ),
        ] {
            let mut filter = StreamFilter::new();
            let output = filter.feed_literal(input);
            assert_eq!(output.content.as_deref(), expected);
            assert_eq!(filter.flush().content, None);
        }
    }

    #[test]
    fn thinking_then_content_with_turn() {
        let mut f = StreamFilter::new();
        assert_eq!(
            f.feed("<|channel>thought\nPlanning.<channel|>Here is the answer.<turn|>")
                .content,
            Some("Here is the answer.".to_string())
        );
    }

    #[test]
    fn thinking_then_tool_call() {
        let mut f = StreamFilter::new();
        let input = "<|channel>thought\nI need to search.<channel|>\
                      <|tool_call>call:web_search{query:<|\"|>rust<|\"|>}<tool_call|><turn|>";
        assert_eq!(f.feed(input).content, None);
    }

    // -- Tool call blocks --

    #[test]
    fn content_then_tool_call() {
        let mut f = StreamFilter::new();
        assert_eq!(
            f.feed("Let me search.<|tool_call>call:web_search{query:<|\"|>rust<|\"|>}<tool_call|>")
                .content,
            Some("Let me search.".to_string())
        );
    }

    #[test]
    fn tool_call_only() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|tool_call>call:fn{}<tool_call|>").content, None);
    }

    // -- Turn markers --

    #[test]
    fn strips_trailing_turn() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("Answer").content, Some("Answer".to_string()));
        assert_eq!(f.feed("<turn|>").content, None);
    }

    #[test]
    fn strips_leading_turn() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|turn>Hello").content, Some("Hello".to_string()));
    }

    #[test]
    fn strips_think_marker() {
        let mut f = StreamFilter::new();
        assert_eq!(
            f.feed("Before<|think|>After").content,
            Some("BeforeAfter".to_string())
        );
    }

    // -- Partial delimiter buffering --

    #[test]
    fn partial_delimiter_at_end() {
        let mut f = StreamFilter::new();
        // Fragment ends mid-delimiter "<|to" — could be "<|tool_call>"
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(f.feed("Hello <|to").content, Some("Hello".to_string()));
        // Next fragment completes the delimiter
        assert_eq!(f.feed("ol_call>rest<tool_call|>").content, None);
        // Nothing visible followed the call, so the space is trailing.
        assert_eq!(f.flush().content, None);
    }

    #[test]
    fn partial_delimiter_resolves_to_content() {
        let mut f = StreamFilter::new();
        // "<|" at the end could start a delimiter
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(f.feed("test <|").content, Some("test".to_string()));
        // Next fragment shows it's not a delimiter
        assert_eq!(
            f.feed("not_a_delim").content,
            Some(" <|not_a_delim".to_string())
        );
    }

    #[test]
    fn partial_channel_delimiter() {
        let mut f = StreamFilter::new();
        // The space is held through the thinking block and lands in front of
        // the next visible text, as in the non-streamed `Hello World` (#2464).
        assert_eq!(f.feed("Hello <|cha").content, Some("Hello".to_string()));
        // Completes the channel delimiter
        assert_eq!(
            f.feed("nnel>thought\nthinking<channel|>World").content,
            Some(" World".to_string())
        );
    }

    #[test]
    fn angle_bracket_mid_text_passes_through() {
        let mut f = StreamFilter::new();
        // "< 3" does NOT match any delimiter prefix (none start with "< ")
        // so the entire text passes through immediately.
        assert_eq!(f.feed("2 < 3").content, Some("2 < 3".to_string()));
    }

    #[test]
    fn trailing_angle_bracket_buffered() {
        let mut f = StreamFilter::new();
        // A lone '<' at the very end IS held back (could start any delimiter)
        assert_eq!(f.feed("end<").content, Some("end".to_string()));
        // Next fragment resolves it — not a delimiter
        assert_eq!(f.feed(" more").content, Some("< more".to_string()));
    }

    // -- Multi-fragment streaming --

    #[test]
    fn token_by_token_content() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("Hello").content, Some("Hello".to_string()));
        // A whitespace-only token is held until visible text follows (#2464):
        // it would be trailing whitespace if a tool call or the end came next.
        assert_eq!(f.feed(" ").content, None);
        assert_eq!(f.feed("world").content, Some(" world".to_string()));
        assert_eq!(f.feed("\n").content, None);
        assert_eq!(f.flush().content, None, "trailing whitespace is dropped");
    }

    #[test]
    fn muse_primed_self_header_split_at_real_token_boundaries() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed(" to").content, None);
        assert_eq!(f.feed("=self").content, None);
        assert_eq!(f.feed("<|message|>").content, None);
        assert_eq!(
            f.feed("Need the weather.").reasoning.as_deref(),
            Some("Need the weather.")
        );
        assert_eq!(f.feed("<|eom|>Done.").content.as_deref(), Some("Done."));
    }

    #[test]
    fn token_by_token_thinking_then_content() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|channel>").content, None);
        assert_eq!(f.feed("thought\n").content, None);
        assert_eq!(f.feed("I am thinking.").content, None);
        assert_eq!(f.feed("<channel|>").content, None);
        assert_eq!(
            f.feed("Here is my answer.").content,
            Some("Here is my answer.".to_string())
        );
    }

    #[test]
    fn token_by_token_tool_call() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|tool_call>").content, None);
        assert_eq!(f.feed("call:search{").content, None);
        assert_eq!(f.feed("query:<|\"|>test<|\"|>}").content, None);
        assert_eq!(f.feed("<tool_call|>").content, None);
        // Back in content state
        assert_eq!(f.flush().content, None);
    }

    // -- Flush --

    #[test]
    fn flush_emits_buffered_content() {
        let mut f = StreamFilter::new();
        // '<' is held back as potential delimiter start
        assert_eq!(f.feed("end<").content, Some("end".to_string()));
        // Flush at end of generation: emit the held-back '<'
        assert_eq!(f.flush().content, Some("<".to_string()));
    }

    #[test]
    fn flush_in_thinking_suppresses() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|channel>unclosed thinking").content, None);
        // Still in thinking state at flush — suppress
        assert_eq!(f.flush().content, None);
    }

    // -- No false positives --

    #[test]
    fn angle_brackets_in_normal_text() {
        let mut f = StreamFilter::new();
        // HTML-like content should pass through
        assert_eq!(
            f.feed("<div>hello</div>").content,
            Some("<div>hello</div>".to_string())
        );
    }

    #[test]
    fn pipe_in_normal_text() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("a | b | c").content, Some("a | b | c".to_string()));
    }

    // -- Reasoning split (FilterOutput.content vs .reasoning) --

    #[test]
    fn thinking_block_surfaces_as_reasoning_not_content() {
        // Inside a `<|channel>thought…<channel|>` block, fragments belong to
        // `reasoning` so the server can emit them as `delta.reasoning_content`
        // SSE chunks. Content after the close stays in `content`.
        let mut f = StreamFilter::new();
        let out = f.feed("<|channel>thought\nReasoning text<channel|>Answer text");
        assert_eq!(out.reasoning.as_deref(), Some("\nReasoning text"));
        assert_eq!(out.content.as_deref(), Some("Answer text"));
    }

    #[test]
    fn primed_open_thinking_starts_in_reasoning_state() {
        // When the chat template primed an open `<|channel>thought\n` at the
        // end of the generation prompt, the model's first emitted tokens are
        // already inside the thinking channel. Starting the filter in
        // `Thinking` state routes them to `reasoning`.
        let mut f = StreamFilter::new_primed_open_thinking();
        let out = f.feed("I am thinking<channel|>the answer");
        assert_eq!(out.reasoning.as_deref(), Some("I am thinking"));
        assert_eq!(out.content.as_deref(), Some("the answer"));
    }

    #[test]
    fn primed_open_thinking_unclosed_suppresses_content_entirely() {
        // Model ran out of budget inside the primed channel — never emits
        // `<channel|>`. The filter keeps every token in `reasoning` and
        // leaves `content` empty, including on flush.
        let mut f = StreamFilter::new_primed_open_thinking();
        let out = f.feed("reasoning continues");
        assert_eq!(out.content, None);
        assert_eq!(out.reasoning.as_deref(), Some("reasoning continues"));

        let flushed = f.flush();
        assert_eq!(flushed.content, None);
        // Buffer was already drained inside feed, so flush has nothing left
        // to surface. Either None or empty is acceptable.
        assert!(
            flushed.reasoning.as_deref().unwrap_or("").is_empty(),
            "flush must not leak buffered reasoning as content"
        );
    }

    #[test]
    fn primed_open_thinking_token_by_token() {
        // Fragment-by-fragment streaming: every pre-close token is reasoning,
        // every post-close token is content.
        let mut f = StreamFilter::new_primed_open_thinking();
        assert_eq!(f.feed("Let me").reasoning.as_deref(), Some("Let me"));
        assert_eq!(f.feed(" think.").reasoning.as_deref(), Some(" think."));
        // Close marker transitions state; nothing emitted on the marker itself.
        let closing = f.feed("<channel|>");
        assert!(closing.reasoning.is_none());
        assert!(closing.content.is_none());
        // After the close, fragments are content.
        assert_eq!(f.feed("Done.").content.as_deref(), Some("Done."));
    }

    #[test]
    fn flush_in_content_state_emits_content_only() {
        // Pre-existing behavior: when the filter is in the Content state at
        // flush, any buffered tail surfaces as content (not reasoning).
        let mut f = StreamFilter::new();
        // '<' is held back as a potential delimiter start.
        assert_eq!(f.feed("end<").content.as_deref(), Some("end"));
        let flushed = f.flush();
        assert_eq!(flushed.content.as_deref(), Some("<"));
        assert!(flushed.reasoning.is_none());
    }

    // -- Qwen-style <think> / </think> reasoning --

    #[test]
    fn qwen_think_full_chunk() {
        // Full chunk: reasoning inside <think>…</think> surfaces as `reasoning`,
        // content after the close surfaces as `content`, no raw markers leak.
        let mut f = StreamFilter::new();
        let out = f.feed("<think>reasoning here</think>content");
        assert_eq!(out.reasoning.as_deref(), Some("reasoning here"));
        assert_eq!(out.content.as_deref(), Some("content"));
        // Verify markers themselves don't appear in either field
        assert!(!out.reasoning.as_deref().unwrap_or("").contains("<think>"));
        assert!(!out.reasoning.as_deref().unwrap_or("").contains("</think>"));
        assert!(!out.content.as_deref().unwrap_or("").contains("<think>"));
        assert!(!out.content.as_deref().unwrap_or("").contains("</think>"));
    }

    #[test]
    fn qwen_think_prompt_primed() {
        // Prompt-primed case: generation prompt appended `<think>\n` so the
        // model's first token is already reasoning.  Start the filter in
        // Thinking state; the first `</think>` closes the block.
        let mut f = StreamFilter::new_primed_open_thinking();
        let out = f.feed("reasoning here</think>content");
        assert_eq!(out.reasoning.as_deref(), Some("reasoning here"));
        assert_eq!(out.content.as_deref(), Some("content"));
        assert!(!out.content.as_deref().unwrap_or("").contains("</think>"));
    }

    #[test]
    fn qwen_think_token_by_token_full_chunk() {
        // Token-by-token streaming of the full-chunk case: feed one short
        // fragment at a time and aggregate the deltas.
        let mut f = StreamFilter::new();
        let fragments = [
            "<thi", "nk>", "rea", "son", "ing", " he", "re<", "/th", "ink", ">con", "tent",
        ];
        let mut total_reasoning = String::new();
        let mut total_content = String::new();
        for frag in &fragments {
            let out = f.feed(frag);
            if let Some(r) = out.reasoning {
                total_reasoning.push_str(&r);
            }
            if let Some(c) = out.content {
                total_content.push_str(&c);
            }
        }
        // Flush picks up anything still buffered
        let flushed = f.flush();
        if let Some(r) = flushed.reasoning {
            total_reasoning.push_str(&r);
        }
        if let Some(c) = flushed.content {
            total_content.push_str(&c);
        }
        assert_eq!(total_reasoning, "reasoning here");
        assert_eq!(total_content, "content");
        assert!(!total_reasoning.contains("<think>"));
        assert!(!total_reasoning.contains("</think>"));
        assert!(!total_content.contains("<think>"));
        assert!(!total_content.contains("</think>"));
    }

    #[test]
    fn qwen_think_token_by_token_prompt_primed() {
        // Token-by-token streaming of the prompt-primed case.
        let mut f = StreamFilter::new_primed_open_thinking();
        let fragments = [
            "rea", "son", "ing", " he", "re<", "/th", "ink", ">con", "tent",
        ];
        let mut total_reasoning = String::new();
        let mut total_content = String::new();
        for frag in &fragments {
            let out = f.feed(frag);
            if let Some(r) = out.reasoning {
                total_reasoning.push_str(&r);
            }
            if let Some(c) = out.content {
                total_content.push_str(&c);
            }
        }
        let flushed = f.flush();
        if let Some(r) = flushed.reasoning {
            total_reasoning.push_str(&r);
        }
        if let Some(c) = flushed.content {
            total_content.push_str(&c);
        }
        assert_eq!(total_reasoning, "reasoning here");
        assert_eq!(total_content, "content");
    }

    // -- Gemma 4 regression guard --

    #[test]
    fn gemma4_regression_channel_reasoning_and_content() {
        // Regression guard: Gemma 4 `<|channel>thought\nreasoning<channel|>content`
        // must still route correctly after the Qwen entries were added to
        // CHAT_DELIMITERS. Any change to the filter that silently breaks
        // Gemma 4 will be caught here.
        let mut f = StreamFilter::new();
        let out = f.feed("<|channel>thought\nReasoning text<channel|>Answer text");
        assert_eq!(out.reasoning.as_deref(), Some("\nReasoning text"));
        assert_eq!(out.content.as_deref(), Some("Answer text"));
        assert!(!out.content.as_deref().unwrap_or("").contains("<|channel>"));
        assert!(!out.content.as_deref().unwrap_or("").contains("<channel|>"));
    }

    #[test]
    fn gemma4_streaming_delta_contract_only_drops_thought_residue() {
        // Stream the Gemma 4 opener across token boundaries to prove the
        // visible answer and reasoning delta framing stay identical to the old
        // behavior except for removing the leaked `thought` residue.
        let mut f = StreamFilter::new();
        let fragments = [
            "<|channel>",
            "thought\n",
            "first line",
            "<channel|>",
            "final answer",
        ];
        let mut reasoning = String::new();
        let mut content = String::new();
        for frag in fragments {
            let out = f.feed(frag);
            assert!(
                out.consumed_positions <= 1 || out.suppressed_positions == out.consumed_positions,
                "a token tail emitted after a delimiter must not be counted as a second position: {out:?}"
            );
            if let Some(r) = out.reasoning {
                reasoning.push_str(&r);
            }
            if let Some(c) = out.content {
                content.push_str(&c);
            }
        }

        assert_eq!(reasoning, "\nfirst line");
        assert_eq!(content, "final answer");
    }

    // -- Hermes / Qwen / DeepSeek tool-call markup suppression --

    #[test]
    fn hermes_tool_call_only_suppressed() {
        // A response that is entirely a Hermes-style tool call: the model emits
        // `<tool_call>{...}</tool_call>` without any preceding text.
        // delta.content must remain empty — no markup leaks.
        let mut f = StreamFilter::new();
        let out = f.feed(
            r#"<tool_call>{"name": "get_weather", "arguments": {"location": "Paris"}}</tool_call>"#,
        );
        assert_eq!(
            out.content, None,
            "tool-call markup must not appear in delta.content"
        );
        assert_eq!(out.reasoning, None);
    }

    #[test]
    fn hermes_content_then_tool_call_strips_markup() {
        // Model emits normal text then transitions to a tool call. Only the
        // preamble text must appear in delta.content; the tool-call markup and
        // payload must be suppressed.
        let mut f = StreamFilter::new();
        let out = f.feed(r#"Let me check the weather.<tool_call>{"name": "get_weather", "arguments": {"location": "Tokyo"}}</tool_call>"#);
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check the weather."),
            "only the preamble text must appear in delta.content"
        );
        assert!(!out.content.as_deref().unwrap_or("").contains("<tool_call>"));
        assert!(!out.content.as_deref().unwrap_or("").contains("get_weather"));
        assert!(
            !out.content
                .as_deref()
                .unwrap_or("")
                .contains("</tool_call>")
        );
    }

    #[test]
    fn hermes_tool_call_token_by_token_suppressed() {
        // Feed the Hermes tool-call markers and payload one token at a time.
        // No token that is part of the markup or JSON payload should surface
        // as delta.content.
        let mut f = StreamFilter::new();
        let fragments = [
            "<tool_call>",
            r#"{"name": "search", "arguments": {"q": "rust"}}"#,
            "</tool_call>",
        ];
        let mut total_content = String::new();
        for frag in &fragments {
            if let Some(c) = f.feed(frag).content {
                total_content.push_str(&c);
            }
        }
        assert!(
            total_content.is_empty(),
            "tool-call tokens must not appear in delta.content during streaming; got: {total_content:?}"
        );
        let flushed = f.flush();
        assert_eq!(
            flushed.content, None,
            "flush must not emit buffered tool-call payload"
        );
    }

    #[test]
    fn hermes_partial_marker_at_token_boundary_buffered_and_released() {
        // When a fragment ends with `<tool_` (a prefix of `<tool_call>`), the
        // filter must hold it back until more text arrives to determine whether
        // it is really a delimiter.  If it turns out not to be a tool-call
        // boundary, the held-back bytes must be released into delta.content.
        let mut f = StreamFilter::new();
        // Buffer ends with a 7-byte prefix of `<tool_call>`.
        let out1 = f.feed("preamble <tool_");
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(
            out1.content.as_deref(),
            Some("preamble"),
            "text before partial marker must be emitted immediately"
        );
        // Continue: next fragment resolves the ambiguity as NOT a tool-call tag.
        let out2 = f.feed("notamarker>");
        assert_eq!(
            out2.content.as_deref(),
            Some(" <tool_notamarker>"),
            "held-back partial prefix must be released to delta.content when not a marker"
        );
    }

    #[test]
    fn hermes_partial_marker_at_boundary_then_complete_tool_call() {
        // Fragment ends with partial marker prefix. Next fragment completes it
        // as a real `<tool_call>` open tag. The tag must NOT appear in content.
        let mut f = StreamFilter::new();
        // Buffer ends with partial prefix of `<tool_call>`.
        let out1 = f.feed("preamble <tool_");
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(
            out1.content.as_deref(),
            Some("preamble"),
            "preamble before partial prefix must be emitted"
        );
        // Next fragment completes the open tag and adds JSON payload.
        let out2 = f.feed(r#"call>{"name": "fn", "arguments": {}}</tool_call>"#);
        assert_eq!(
            out2.content, None,
            "tool-call open tag completion must suppress subsequent content"
        );
        // The space before the final call is trailing, as non-streamed trims it.
        assert_eq!(f.flush().content, None);
    }

    #[test]
    fn hermes_multiple_tool_calls_suppressed() {
        // Two consecutive Hermes tool calls — all markup and payloads suppressed.
        let mut f = StreamFilter::new();
        let input = r#"<tool_call>{"name": "a", "arguments": {}}</tool_call><tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>"#;
        let out = f.feed(input);
        assert_eq!(
            out.content, None,
            "multiple tool calls must be fully suppressed"
        );
    }

    #[test]
    fn hermes_flush_in_tool_call_state_suppresses() {
        // If generation ends while still inside `<tool_call>...</tool_call>`,
        // flush must discard the buffered partial payload (not emit it).
        let mut f = StreamFilter::new();
        // Open tag seen, no closing tag yet.
        let out = f.feed(r#"<tool_call>{"name": "fn", "arguments": {}}"#);
        assert_eq!(out.content, None);
        let flushed = f.flush();
        assert_eq!(
            flushed.content, None,
            "flush inside ToolCall state must not emit suppressed payload"
        );
    }

    // -- Regression: Gemma 4 tool-call markers must not be confused with Hermes --

    #[test]
    fn gemma4_tool_call_not_confused_with_hermes() {
        // Gemma 4 uses `<|tool_call>` (with pipe) as the open tag; Hermes uses
        // `<tool_call>` (no pipe). After adding both to CHAT_DELIMITERS, the
        // filter must continue to correctly suppress Gemma 4 markers while not
        // confusing one format for the other.
        let mut f = StreamFilter::new();
        // Gemma 4 tool call (pipe-delimited)
        let out = f.feed("<|tool_call>call:fn{}<tool_call|>");
        assert_eq!(
            out.content, None,
            "Gemma 4 pipe-delimited tool call must still be suppressed"
        );
        // After exit, content resumes normally.
        assert_eq!(
            f.feed("answer").content.as_deref(),
            Some("answer"),
            "content after Gemma 4 tool call must be emitted"
        );
    }

    #[test]
    fn hermes_tool_call_does_not_enter_gemma4_state() {
        // Hermes `<tool_call>` must map to `EnterToolCall` just like Gemma 4's
        // `<|tool_call>`. Both put the filter into ToolCall state, so content
        // before the open tag and after the close tag must be emitted while the
        // inner payload is suppressed.
        let mut f = StreamFilter::new();
        let out = f.feed("before<tool_call>payload</tool_call>after");
        // drain_buffer processes the whole fragment in one pass: emits "before",
        // suppresses "payload", then resumes and emits "after" — all merged into
        // a single content string by the accumulating loop in drain_buffer.
        let content = out.content.as_deref().unwrap_or("");
        assert!(
            content.contains("before"),
            "text before <tool_call> must appear in delta.content; got: {content:?}"
        );
        assert!(
            content.contains("after"),
            "text after </tool_call> must appear in delta.content; got: {content:?}"
        );
        assert!(
            !content.contains("<tool_call>"),
            "open tag must not appear in delta.content; got: {content:?}"
        );
        assert!(
            !content.contains("payload"),
            "tool-call payload must not appear in delta.content; got: {content:?}"
        );
        assert!(
            !content.contains("</tool_call>"),
            "close tag must not appear in delta.content; got: {content:?}"
        );
    }

    #[test]
    fn hermes_content_after_tool_call_emitted_in_same_fragment() {
        // If the model emits content before AND after a tool call in one large
        // fragment, both pre and post text must appear in delta.content while
        // the tool-call block is suppressed.
        let mut f = StreamFilter::new();
        let out = f.feed(r#"Here is the result.<tool_call>{"name": "fn", "arguments": {}}</tool_call>Any follow-up."#);
        let content = out.content.as_deref().unwrap_or("");
        assert!(
            content.contains("Here is the result."),
            "preamble must appear in content; got: {content:?}"
        );
        assert!(
            content.contains("Any follow-up."),
            "text after tool call must appear in content; got: {content:?}"
        );
        assert!(
            !content.contains("<tool_call>"),
            "open tag must not appear in content; got: {content:?}"
        );
        assert!(
            !content.contains("</tool_call>"),
            "close tag must not appear in content; got: {content:?}"
        );
    }

    // -- Mistral Nemo `[TOOL_CALLS]` suppression --

    #[test]
    fn mistral_nemo_tool_calls_marker_suppressed() {
        // Mistral Nemo emits `[TOOL_CALLS] [{"name": ...}]`. Everything from
        // the `[TOOL_CALLS]` marker onwards is tool-call payload and must not
        // appear in delta.content.
        let mut f = StreamFilter::new();
        let out = f.feed(r#"[TOOL_CALLS] [{"name": "search", "arguments": {"query": "rust"}}]"#);
        assert_eq!(
            out.content, None,
            "Mistral Nemo [TOOL_CALLS] payload must not appear in delta.content"
        );
    }

    #[test]
    fn mistral_nemo_partial_marker_at_boundary_held() {
        // Fragment ends with `[TOOL_` — a prefix of `[TOOL_CALLS]`. The filter
        // must hold it back until more text arrives to resolve the ambiguity.
        let mut f = StreamFilter::new();
        let out1 = f.feed("preamble [TOOL_");
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(
            out1.content.as_deref(),
            Some("preamble"),
            "text before partial Mistral marker must be emitted"
        );
        // Complete the marker
        let out2 = f.feed(r#"CALLS] [{"name": "fn", "arguments": {}}]"#);
        assert_eq!(
            out2.content, None,
            "content after Mistral Nemo marker must be suppressed"
        );
    }

    #[test]
    fn mistral_nemo_partial_marker_resolves_to_content() {
        // `[TOOL_` at end of buffer that turns out NOT to be `[TOOL_CALLS]`
        // must be released back to delta.content.
        let mut f = StreamFilter::new();
        let out1 = f.feed("text [TOOL_");
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(
            out1.content.as_deref(),
            Some("text"),
            "prefix before potential Mistral marker must be emitted"
        );
        // Not a Mistral Nemo marker — the held-back partial must be released.
        let out2 = f.feed("something_else");
        assert_eq!(
            out2.content.as_deref(),
            Some(" [TOOL_something_else"),
            "partial [TOOL_ that is not [TOOL_CALLS] must be released to content"
        );
    }

    #[test]
    fn mistral_bracket_tool_calls_marker_suppressed() {
        // Newer Mistral-family models (Ministral 2410+, Mistral Small 3,
        // Magistral, Devstral) emit `[TOOL_CALLS]NAME[ARGS]{json}`. Because
        // `[TOOL_CALLS]` is already a one-shot `EnterToolCall` marker, this
        // shape is suppressed by the same delimiter as Mistral Nemo: no
        // dedicated `[ARGS]` delimiter row is needed.
        let mut f = StreamFilter::new();
        let out = f.feed(r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}"#);
        assert_eq!(
            out.content, None,
            "bracketed Mistral tool-call payload must not appear in delta.content"
        );
    }

    // -- Token-position preservation for parallel tool calls --
    //
    // Upstream mlx-lm PR #1170 (commit aa4f880) fixed `_process_control_tokens`
    // so that matched tokens are re-emitted with `text=""` instead of being
    // silently dropped. Without this, parallel tool calls in streaming mode
    // lose token-position alignment (logprobs indices go out of sync).
    //
    // The equivalent in Rust: `FilterOutput::suppressed_positions` counts how
    // many delimiter matches were consumed in a single `feed()` call. Callers
    // that track per-token positions should emit empty-text placeholder events
    // for each suppressed position.

    #[test]
    fn parallel_tool_calls_delimiter_tokens_have_suppressed_positions() {
        // Two consecutive Hermes tool calls, fed token-by-token. Each delimiter
        // token (`<tool_call>`, `</tool_call>`) must produce exactly one
        // suppressed_positions event while payload tokens produce zero. This
        // verifies the upstream mlx-lm PR #1170 fix: delimiter-matched tokens
        // are re-emitted as empty-text placeholders, not silently dropped.
        //
        // In the Python fix: `popped = [buffered_stream.pop() for _ in tok.match]`
        // followed by `buffered_stream.append(replace(t, text=""))`. Each element
        // of `tok.match` is one matched token ID. Here, each delimiter `feed()`
        // call that matches a complete delimiter contributes one suppressed
        // position, matching the Python per-match-element semantics.
        let tokens: &[(&str, usize)] = &[
            // (fragment, expected_suppressed_positions)
            ("<tool_call>", 1), // EnterToolCall: 1 delimiter match
            (r#"{"name": "a", "arguments": {"x": 1}}"#, 0), // payload: no delimiter
            ("</tool_call>", 1), // ExitToolCall: 1 delimiter match
            ("<tool_call>", 1), // EnterToolCall: 1 delimiter match
            (r#"{"name": "b", "arguments": {"y": 2}}"#, 0), // payload: no delimiter
            ("</tool_call>", 1), // ExitToolCall: 1 delimiter match
        ];
        // Total delimiter matches (suppressed positions from control-token hits)
        let expected_suppressed: usize = tokens.iter().map(|(_, n)| n).sum();

        let mut f = StreamFilter::new();
        let mut actual_suppressed: usize = 0;

        for (tok, expected_sp) in tokens {
            let out = f.feed(tok);
            assert_eq!(
                out.suppressed_positions, *expected_sp,
                "token {tok:?}: expected suppressed_positions == {expected_sp}, \
                 got {}",
                out.suppressed_positions
            );
            actual_suppressed += out.suppressed_positions;
        }

        assert_eq!(
            actual_suppressed, expected_suppressed,
            "total suppressed_positions must match expected delimiter-match count"
        );
    }

    #[test]
    fn parallel_tool_calls_delimiter_matches_have_suppressed_positions() {
        // When a delimiter (`<tool_call>` or `</tool_call>`) is matched, the
        // returned `FilterOutput` must have `suppressed_positions >= 1` to
        // signal the position to callers tracking per-token logprobs.
        let mut f = StreamFilter::new();

        // Open tag: EnterToolCall should suppress 1 position.
        let out_open = f.feed("<tool_call>");
        assert_eq!(
            out_open.suppressed_positions, 1,
            "`<tool_call>` open tag must produce suppressed_positions == 1; \
             got {}",
            out_open.suppressed_positions
        );
        assert_eq!(out_open.content, None, "open tag must not emit content");

        // Payload (inside ToolCall state): no delimiter match, 0 suppressed.
        let out_payload = f.feed(r#"{"name": "fn", "arguments": {}}"#);
        assert_eq!(
            out_payload.suppressed_positions, 0,
            "tool-call payload must not produce suppressed_positions"
        );

        // Close tag: ExitToolCall should suppress 1 position.
        let out_close = f.feed("</tool_call>");
        assert_eq!(
            out_close.suppressed_positions, 1,
            "`</tool_call>` close tag must produce suppressed_positions == 1; \
             got {}",
            out_close.suppressed_positions
        );
        assert_eq!(out_close.content, None, "close tag must not emit content");
    }

    #[test]
    fn parallel_gemma4_tool_calls_delimiter_tokens_have_suppressed_positions() {
        // Same position-preservation test for Gemma 4 pipe-delimited tool calls.
        // Each `<|tool_call>` / `<tool_call|>` delimiter must produce one
        // suppressed_positions event; payload tokens produce zero.
        let tokens: &[(&str, usize)] = &[
            ("<|tool_call>", 1),
            ("call:search{q:<|\"|>rust<|\"|>}", 0),
            ("<tool_call|>", 1),
            ("<|tool_call>", 1),
            ("call:fetch{url:<|\"|>https://example.com<|\"|>}", 0),
            ("<tool_call|>", 1),
        ];
        let expected_suppressed: usize = tokens.iter().map(|(_, n)| n).sum();

        let mut f = StreamFilter::new();
        let mut actual_suppressed: usize = 0;

        for (tok, expected_sp) in tokens {
            let out = f.feed(tok);
            assert_eq!(
                out.suppressed_positions, *expected_sp,
                "token {tok:?}: expected suppressed_positions == {expected_sp}, \
                 got {}",
                out.suppressed_positions
            );
            actual_suppressed += out.suppressed_positions;
        }

        assert_eq!(
            actual_suppressed, expected_suppressed,
            "Gemma 4 parallel tool calls: total suppressed must match delimiter-match count"
        );
    }

    #[test]
    fn content_tokens_have_zero_suppressed_positions() {
        // Regular content tokens must always have suppressed_positions == 0
        // so that callers do not accidentally emit extra empty-text events.
        let mut f = StreamFilter::new();
        let out = f.feed("Hello, world!");
        assert_eq!(
            out.suppressed_positions, 0,
            "plain content must have suppressed_positions == 0"
        );
        assert_eq!(
            out.content.as_deref(),
            Some("Hello, world!"),
            "plain content must pass through unchanged"
        );
    }

    #[test]
    fn thinking_delimiter_also_increments_suppressed_positions() {
        // Thinking delimiters (`<think>`, `</think>`, `<|channel>`, etc.)
        // are also matched-and-drained, so they should also increment
        // suppressed_positions. This ensures position alignment is preserved
        // even when reasoning blocks appear before or between tool calls.
        let mut f = StreamFilter::new();
        let open = f.feed("<think>");
        let body = f.feed("reasoning");
        let close = f.feed("</think>");
        assert_eq!(
            open.suppressed_positions + close.suppressed_positions,
            2,
            "<think>...</think> must produce suppressed_positions == 2 (one per delimiter match)"
        );
        // No content emitted from the markers; reasoning text goes to `reasoning`.
        assert_eq!(open.content, None);
        assert_eq!(close.content, None);
        assert_eq!(body.content, None);
        assert_eq!(body.reasoning.as_deref(), Some("reasoning"));
    }

    #[test]
    fn delimiter_that_straddles_token_tail_counts_position_once() {
        // The Gemma 4 opener commonly arrives as `<|channel>` followed by
        // `thought\n`. The delimiter consumes `thought` but leaves `\n` as
        // reasoning text from the same token; logprob position accounting must
        // not count that token a second time when the newline is emitted.
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|channel>").consumed_positions, 0);

        let out = f.feed("thought\n");
        assert_eq!(out.reasoning.as_deref(), Some("\n"));
        assert_eq!(out.suppressed_positions, 2);
        assert_eq!(
            out.consumed_positions, 2,
            "`thought\\n` must not be counted once for the delimiter and again for the newline"
        );
    }

    #[test]
    fn flush_resolves_bare_channel_fallback_at_end_of_stream() {
        let mut f = StreamFilter::new();
        assert_eq!(f.feed("<|channel>").content, None);

        let out = f.flush();
        assert_eq!(out.content, None);
        assert_eq!(out.reasoning, None);
        assert_eq!(out.suppressed_positions, 1);
        assert_eq!(out.consumed_positions, 1);
    }

    // -- HIGH-1 regression: multi-fragment (multi-token) delimiter counting --
    //
    // When a delimiter straddles multiple `feed()` calls (i.e. the tokenizer
    // emits the delimiter bytes spread across several consecutive tokens),
    // `suppressed_positions` must equal the number of `feed()` calls whose
    // bytes contributed to the matched delimiter — **not** merely 1 per
    // delimiter match.
    //
    // This is the HIGH-1 fix review: the old code did
    // `suppressed_positions += 1` per match, which under-counted for
    // multi-token delimiters. The new code tracks per-fragment byte lengths
    // and counts how many fragments were consumed by each match.

    #[test]
    fn multi_fragment_hermes_close_tag_counts_all_token_positions() {
        // Regression test: `</tool_call>` split across 3 `feed()` calls.
        // Each call corresponds to one token. The close tag consumes 3 token
        // positions, so `suppressed_positions` must be 3 for the call that
        // completes the match (the third feed).
        let mut f = StreamFilter::new();
        // Enter ToolCall state with a single-token open tag.
        let open = f.feed("<tool_call>");
        assert_eq!(
            open.suppressed_positions, 1,
            "single-token open tag == 1 position"
        );
        // Feed payload: no delimiter, 0 suppressed.
        f.feed(r#"{"name":"fn"}"#);
        // Split close tag across 3 tokens: "</", "tool", "_call>"
        let frag1 = f.feed("</");
        assert_eq!(
            frag1.suppressed_positions, 0,
            "partial close tag must not fire yet"
        );
        let frag2 = f.feed("tool");
        assert_eq!(frag2.suppressed_positions, 0, "still partial close tag");
        let frag3 = f.feed("_call>");
        // When the 3rd fragment completes the close tag, 3 feed() calls'
        // bytes were consumed: suppressed_positions must be 3.
        assert_eq!(
            frag3.suppressed_positions, 3,
            "3-fragment `</tool_call>` must produce suppressed_positions == 3; \
             got {}",
            frag3.suppressed_positions
        );
    }

    #[test]
    fn multi_fragment_gemma4_close_tag_two_tokens_counts_two_positions() {
        // Regression test: Gemma 4 `<tool_call|>` (12 bytes) split across 2
        // `feed()` calls — mimicking a tokenizer that emits `<tool_call` and
        // `|>` as two separate token IDs.
        let mut f = StreamFilter::new();
        // Enter ToolCall state.
        f.feed("<|tool_call>");
        // Feed payload.
        f.feed("call:fn{}");
        // Split `<tool_call|>` across two tokens.
        let part1 = f.feed("<tool_call");
        assert_eq!(
            part1.suppressed_positions, 0,
            "partial `<tool_call` must not fire"
        );
        let part2 = f.feed("|>");
        assert_eq!(
            part2.suppressed_positions, 2,
            "2-fragment `<tool_call|>` must produce suppressed_positions == 2; \
             got {}",
            part2.suppressed_positions
        );
    }

    #[test]
    fn single_token_delimiter_still_counts_one_position() {
        // Sanity check: a delimiter delivered in a single `feed()` call must
        // still count as exactly 1 suppressed position (no regression for the
        // common case).
        let mut f = StreamFilter::new();
        let out = f.feed("</tool>");
        // `</tool>` is not a registered delimiter, so no suppression.
        assert_eq!(out.suppressed_positions, 0);

        let mut f2 = StreamFilter::new();
        let out2 = f2.feed("<tool_call>");
        assert_eq!(
            out2.suppressed_positions, 1,
            "single-token `<tool_call>` must produce suppressed_positions == 1"
        );
        let out3 = f2.feed("</tool_call>");
        assert_eq!(
            out3.suppressed_positions, 1,
            "single-token `</tool_call>` must produce suppressed_positions == 1"
        );
    }

    #[test]
    fn multi_fragment_hermes_close_three_feeds_suppressed_equals_three() {
        // Explicit assertion matching the PR review example:
        // feed("</") + feed("tool") + feed("_call>") → suppressed_positions == 3
        // on the final feed that completes the match.
        let mut f = StreamFilter::new();
        f.feed("<tool_call>");
        f.feed("payload");
        let r1 = f.feed("</");
        assert_eq!(r1.suppressed_positions, 0);
        let r2 = f.feed("tool");
        assert_eq!(r2.suppressed_positions, 0);
        let r3 = f.feed("_call>");
        assert_eq!(
            r3.suppressed_positions, 3,
            "feed(`</`) + feed(`tool`) + feed(`_call>`) must give suppressed_positions == 3; \
             got {}",
            r3.suppressed_positions
        );
    }

    // -- Kimi K2 sectioned tool-call markers --

    #[test]
    fn kimi_k2_tool_call_section_suppressed_in_one_fragment() {
        // A full Kimi K2 section fed as a single fragment: the section body
        // (including the per-call wrappers and JSON payload) must not leak
        // into delta.content.
        let mut f = StreamFilter::new();
        let out = f.feed(
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0\
             <|tool_call_argument_begin|>{\"location\": \"Paris\"}<|tool_call_end|>\
             <|tool_calls_section_end|>",
        );
        assert_eq!(
            out.content, None,
            "Kimi K2 tool-call section markup must not appear in delta.content"
        );
        assert_eq!(out.reasoning, None);
    }

    #[test]
    fn kimi_k2_content_before_section_emitted() {
        let mut f = StreamFilter::new();
        let out = f.feed(
            "Let me check the weather.<|tool_calls_section_begin|><|tool_call_begin|>\
             functions.get_weather:0<|tool_call_argument_begin|>{\"location\": \"Tokyo\"}\
             <|tool_call_end|><|tool_calls_section_end|>",
        );
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check the weather."),
            "only the preamble text must appear in delta.content"
        );
        assert!(
            !out.content
                .as_deref()
                .unwrap_or("")
                .contains("<|tool_calls_section_begin|>")
        );
    }

    #[test]
    fn kimi_k2_section_markers_split_across_fragment_boundaries() {
        // The long `<|tool_calls_section_begin|>` / `<|tool_calls_section_end|>`
        // markers arrive split across multiple decode fragments (as a real
        // tokenizer would emit them token-by-token). The filter must buffer
        // partial matches and suppress the whole tool-call body regardless of
        // how the marker bytes are chunked.
        let mut f = StreamFilter::new();
        let fragments = [
            "Sure, let me check.",
            "<|tool_calls",
            "_section_begin|>",
            "<|tool_call_begin|>functions.get_",
            "weather:0<|tool_call_argument_begin|>",
            "{\"location\": \"Se",
            "oul\"}",
            "<|tool_call_end|>",
            "<|tool_calls_section",
            "_end|>",
            "Done.",
        ];

        let mut total_content = String::new();
        for frag in &fragments {
            if let Some(c) = f.feed(frag).content {
                total_content.push_str(&c);
            }
        }
        let flushed = f.flush();
        if let Some(c) = flushed.content {
            total_content.push_str(&c);
        }

        assert_eq!(
            total_content, "Sure, let me check.Done.",
            "only the pre- and post-section text must survive; the tool-call \
             body must be fully suppressed even when the section markers \
             straddle fragment boundaries; got: {total_content:?}"
        );
        assert!(!total_content.contains("tool_calls_section"));
        assert!(!total_content.contains("Seoul"));
    }

    #[test]
    fn kimi_k2_tool_call_not_confused_with_hermes_or_gemma4() {
        // Kimi K2's `<|tool_calls_section_begin|>` must not be mistaken for
        // Gemma 4's `<|tool_call>` open tag (both share the `<|tool_cal` prefix)
        // and must not leave the filter in a state where a subsequent Hermes
        // `<tool_call>` fails to enter ToolCall state.
        let mut f = StreamFilter::new();
        let out = f.feed("<|tool_calls_section_begin|>body<|tool_calls_section_end|>");
        assert_eq!(out.content, None);
        assert_eq!(
            f.feed("after").content.as_deref(),
            Some("after"),
            "content after the Kimi K2 section must resume normally"
        );
    }

    #[test]
    fn kimi_k2_multi_call_section_all_calls_suppressed() {
        // Regression guard for #766. `<|tool_call_end|>` is Kimi K2's
        // PER-CALL terminator, appearing once per call inside the section —
        // it is intentionally NOT registered as a global `ExitToolCall`
        // delimiter (see the pythonic entry's comment on `CHAT_DELIMITERS`
        // for why). Feed a two-call section split right after the first
        // `<|tool_call_end|>` so the second call's body arrives in its own
        // fragment: if `<|tool_call_end|>` incorrectly triggered an
        // `ExitToolCall` transition, this second fragment would leak into
        // `delta.content`.
        let mut f = StreamFilter::new();
        let first = "<|tool_calls_section_begin|>\
                      <|tool_call_begin|>functions.search:0<|tool_call_argument_begin|>\
                      {\"query\": \"rust\"}<|tool_call_end|>";
        let second = "<|tool_call_begin|>functions.calc:1<|tool_call_argument_begin|>\
                       {\"expr\": \"2+2\"}<|tool_call_end|><|tool_calls_section_end|>";

        let out1 = f.feed(first);
        assert_eq!(
            out1.content, None,
            "first Kimi K2 call body must not leak into delta.content"
        );

        let out2 = f.feed(second);
        assert_eq!(
            out2.content, None,
            "second Kimi K2 call body must not leak into delta.content after \
             the first call's <|tool_call_end|> terminator"
        );

        let flushed = f.flush();
        assert_eq!(flushed.content, None);
    }

    // -- Pythonic tool-call markers --

    #[test]
    fn pythonic_tool_call_suppressed() {
        let mut f = StreamFilter::new();
        let out = f.feed(r#"<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>"#);
        assert_eq!(
            out.content, None,
            "pythonic tool-call payload must not leak into delta.content"
        );
        let flushed = f.flush();
        assert_eq!(flushed.content, None);
    }

    #[test]
    fn pythonic_single_quoted_tool_call_suppressed() {
        let mut f = StreamFilter::new();
        let out = f.feed(
            "<|tool_call_start|>[get_weather(location='Warsaw', note='a, b')]<|tool_call_end|>",
        );
        assert_eq!(out.content, None);
        let flushed = f.flush();
        assert_eq!(flushed.content, None);
    }

    #[test]
    fn pythonic_single_quoted_tool_call_suppressed_across_fragments() {
        let mut f = StreamFilter::new();
        let fragments = [
            "<|tool_call_sta",
            "rt|>[get_weather(",
            "location='Warsaw', ",
            "note='a, b')]<|tool_",
            "call_end|>",
            "Done.",
        ];

        let mut total_content = String::new();
        for frag in fragments {
            if let Some(content) = f.feed(frag).content {
                total_content.push_str(&content);
            }
        }
        if let Some(content) = f.flush().content {
            total_content.push_str(&content);
        }

        assert_eq!(
            total_content, "",
            "pythonic tool calls are terminal and intentionally keep the filter in ToolCall state",
        );
    }

    #[test]
    fn pythonic_content_before_call_emitted() {
        let mut f = StreamFilter::new();
        let out = f.feed(
            r#"Let me check.<|tool_call_start|>[get_weather(city="Paris")]<|tool_call_end|>"#,
        );
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check."),
            "only the preamble text must appear in delta.content"
        );
    }

    #[test]
    fn pythonic_start_marker_not_confused_with_gemma4_or_kimi_k2() {
        // `<|tool_call_start|>` shares the `<|tool_call` prefix with both
        // Gemma 4's `<|tool_call>` and Kimi K2's `<|tool_calls_section_begin|>`,
        // but diverges immediately after (`_start` vs `>` vs `s_section...`),
        // so none of the three should partial-match another.
        let mut f = StreamFilter::new();
        let out = f.feed("<|tool_call_start|>[fn(x=1)]<|tool_call_end|>");
        assert_eq!(out.content, None);
    }

    // -- Function-calling Gemma --

    #[test]
    fn function_gemma_tool_call_suppressed() {
        let mut f = StreamFilter::new();
        let out = f.feed(
            "<start_function_call>call:get_weather{location:<escape>Paris<escape>}<end_function_call>",
        );
        assert_eq!(
            out.content, None,
            "function-calling Gemma tool-call payload must not leak into delta.content"
        );
        let flushed = f.flush();
        assert_eq!(flushed.content, None);
    }

    #[test]
    fn function_gemma_content_before_call_emitted() {
        let mut f = StreamFilter::new();
        let out = f.feed(
            "Let me check.<start_function_call>call:get_weather{location:<escape>Paris<escape>}<end_function_call>",
        );
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check."),
            "only the preamble text must appear in delta.content"
        );
    }

    #[test]
    fn function_gemma_content_after_call_emitted_in_same_fragment() {
        let mut f = StreamFilter::new();
        let out = f.feed("<start_function_call>call:get_time{}<end_function_call>Done.");
        assert_eq!(
            out.content.as_deref(),
            Some("Done."),
            "content after the closing marker must resume in the same fragment"
        );
    }

    #[test]
    fn function_gemma_markers_not_confused_with_gemma4() {
        // `<start_function_call>` / `<end_function_call>` share no prefix with
        // Gemma 4's `<|tool_call>` / `<tool_call|>`, so neither family should
        // partial-match the other.
        let mut f = StreamFilter::new();
        let out = f.feed("<start_function_call>call:fn{}<end_function_call>");
        assert_eq!(out.content, None);

        let mut f2 = StreamFilter::new();
        let out2 = f2.feed("<|tool_call>call:fn{}<tool_call|>");
        assert_eq!(out2.content, None);
    }

    // -- MiniMax M3 namespaced tool-call markers --

    const M3_NS: &str = "]<]minimax[>[";

    fn m3_stream_block() -> String {
        format!(
            "{M3_NS}<tool_call>{M3_NS}<invoke name=\"f\">{M3_NS}<x>1{M3_NS}</x>{M3_NS}</invoke>{M3_NS}</tool_call>"
        )
    }

    #[test]
    fn minimax_m3_tool_call_suppressed_single_feed() {
        let mut f = StreamFilter::new();
        let out = f.feed(&m3_stream_block());
        assert_eq!(
            out.content, None,
            "M3 namespaced markup and payload must be suppressed"
        );
        // Content after the block resumes normally.
        assert_eq!(f.feed("done").content.as_deref(), Some("done"));
    }

    #[test]
    fn minimax_m3_content_before_block_emitted() {
        let mut f = StreamFilter::new();
        let out = f.feed(&format!("Let me check.{}", m3_stream_block()));
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check."),
            "prose before the M3 block must be emitted"
        );
        assert!(!out.content.as_deref().unwrap_or("").contains("minimax"));
        assert!(!out.content.as_deref().unwrap_or("").contains("tool_call"));
    }

    #[test]
    fn minimax_m3_streaming_split_at_every_byte_boundary() {
        // Feed one byte at a time across the whole block plus surrounding prose.
        // The namespace token and markup must never leak into visible content,
        // regardless of where the token stream is split.
        let full = format!("A{}B", m3_stream_block());
        let mut f = StreamFilter::new();
        let mut content = String::new();
        for i in 0..full.len() {
            // The block is pure ASCII, so byte boundaries are char boundaries.
            if let Some(c) = f.feed(&full[i..i + 1]).content {
                content.push_str(&c);
            }
        }
        if let Some(c) = f.flush().content {
            content.push_str(&c);
        }
        assert!(
            !content.contains("minimax"),
            "namespace token leaked: {content:?}"
        );
        assert!(
            !content.contains("tool_call"),
            "tool-call markup leaked: {content:?}"
        );
        assert!(
            !content.contains("invoke"),
            "invoke markup leaked: {content:?}"
        );
        assert_eq!(
            content, "AB",
            "only the prose before and after the block is visible"
        );
    }

    #[test]
    fn minimax_m3_partial_prefix_released_when_not_marker() {
        // A content tail that is a partial of the namespace token must be held
        // back, then released once it turns out not to be a real marker.
        let mut f = StreamFilter::new();
        let out1 = f.feed("value ]<]minimax");
        // The trailing space is held until visible text decides it (#2464).
        assert_eq!(
            out1.content.as_deref(),
            Some("value"),
            "text before the partial namespace prefix must be emitted"
        );
        let out2 = f.feed(" data");
        assert_eq!(
            out2.content.as_deref(),
            Some(" ]<]minimax data"),
            "held-back partial namespace prefix must be released when not a marker"
        );
    }

    // -- LongCat tool-call block --

    /// A LongCat key/value tool-call block used by the streaming tests.
    fn longcat_stream_block() -> String {
        "<longcat_tool_call>get_weather\
         <longcat_arg_key>location</longcat_arg_key>\n\
         <longcat_arg_value>Paris</longcat_arg_value></longcat_tool_call>"
            .to_string()
    }

    #[test]
    fn longcat_tool_call_suppressed_single_feed() {
        let mut f = StreamFilter::new();
        let out = f.feed(&longcat_stream_block());
        assert_eq!(
            out.content, None,
            "LongCat markup and payload must be suppressed"
        );
        // Content after the block resumes normally.
        assert_eq!(f.feed("done").content.as_deref(), Some("done"));
    }

    #[test]
    fn longcat_content_before_block_emitted() {
        let mut f = StreamFilter::new();
        let out = f.feed(&format!("Let me check.{}", longcat_stream_block()));
        assert_eq!(
            out.content.as_deref(),
            Some("Let me check."),
            "prose before the LongCat block must be emitted"
        );
        assert!(!out.content.as_deref().unwrap_or("").contains("longcat"));
        assert!(!out.content.as_deref().unwrap_or("").contains("tool_call"));
    }

    #[test]
    fn longcat_streaming_split_at_every_byte_boundary() {
        // Feed one byte at a time; the LongCat markup and payload must never leak
        // into visible content regardless of where the token stream is split.
        let full = format!("A{}B", longcat_stream_block());
        let mut f = StreamFilter::new();
        let mut content = String::new();
        for i in 0..full.len() {
            // The block is pure ASCII, so byte boundaries are char boundaries.
            if let Some(c) = f.feed(&full[i..i + 1]).content {
                content.push_str(&c);
            }
        }
        if let Some(c) = f.flush().content {
            content.push_str(&c);
        }
        assert!(
            !content.contains("longcat"),
            "LongCat markup leaked: {content:?}"
        );
        assert_eq!(
            content, "AB",
            "only the prose before and after the block is visible"
        );
    }

    // -- Kimi K3 XTML --

    /// The full shape a K3 generation takes after a thinking-mode generation
    /// prompt: the prompt already emitted `<|open|>think<|sep|>`, so the model
    /// starts inside the think channel and the first marker it writes is the
    /// close.
    const K3_GENERATION: &str = concat!(
        "let me check the weather<|close|>think<|sep|>",
        "<|open|>response<|sep|>It is 21C in Seoul.<|close|>response<|sep|>",
        "<|open|>tools<|sep|>",
        r#"<|open|>call tool="get_weather" index="1"<|sep|>"#,
        r#"<|open|>argument key="location" type="string"<|sep|>Seoul<|close|>argument<|sep|>"#,
        "<|close|>call<|sep|><|close|>tools<|sep|>",
    );

    /// Feed `text` one character at a time, which is the harshest split: every
    /// marker straddles many `feed()` calls.
    fn drain_char_by_char(filter: &mut StreamFilter, text: &str) -> (String, String) {
        let mut content = String::new();
        let mut reasoning = String::new();
        for ch in text.chars() {
            let out = filter.feed(ch.encode_utf8(&mut [0u8; 4]));
            content.push_str(out.content.as_deref().unwrap_or_default());
            reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
        }
        let out = filter.flush();
        content.push_str(out.content.as_deref().unwrap_or_default());
        reasoning.push_str(out.reasoning.as_deref().unwrap_or_default());
        (content, reasoning)
    }

    #[test]
    fn kimi_k3_primed_open_thinking_splits_reasoning_content_and_tool_calls() {
        let mut filter = StreamFilter::new_primed_open_thinking();
        let (content, reasoning) = drain_char_by_char(&mut filter, K3_GENERATION);
        assert_eq!(reasoning, "let me check the weather");
        assert_eq!(content, "It is 21C in Seoul.");
        // Neither channel may carry XTML markup, and the tool-call block is
        // suppressed entirely (routes/chat materializes it from the raw text).
        for marker in ["<|open|>", "<|close|>", "<|sep|>", "get_weather", "Seoul<"] {
            assert!(
                !content.contains(marker),
                "content leaked {marker:?}: {content:?}"
            );
        }
        assert!(
            !reasoning.contains("<|"),
            "reasoning leaked markup: {reasoning:?}"
        );
    }

    #[test]
    fn kimi_k3_whole_fragment_feed_agrees_with_byte_by_byte() {
        let mut filter = StreamFilter::new_primed_open_thinking();
        let out = filter.feed(K3_GENERATION);
        let flushed = filter.flush();
        let content = format!(
            "{}{}",
            out.content.unwrap_or_default(),
            flushed.content.unwrap_or_default()
        );
        let reasoning = format!(
            "{}{}",
            out.reasoning.unwrap_or_default(),
            flushed.reasoning.unwrap_or_default()
        );
        assert_eq!(reasoning, "let me check the weather");
        assert_eq!(content, "It is 21C in Seoul.");
    }

    #[test]
    fn kimi_k3_open_think_marker_enters_the_reasoning_channel() {
        // A non-primed filter (the model wrote the open tag itself, which the
        // reference format allows when the caller did not add a generation
        // prompt) reaches the same split.
        let mut filter = StreamFilter::new();
        let stream = format!("<|open|>think<|sep|>{K3_GENERATION}");
        let (content, reasoning) = drain_char_by_char(&mut filter, &stream);
        assert_eq!(reasoning, "let me check the weather");
        assert_eq!(content, "It is 21C in Seoul.");
    }

    #[test]
    fn kimi_k3_markers_do_not_disturb_other_families() {
        // The K3 entries share only `<|` with the Gemma 4 markers, so a Gemma 4
        // stream still splits the way it did before K3 was added.
        let mut filter = StreamFilter::new();
        let (content, reasoning) =
            drain_char_by_char(&mut filter, "<|channel>thought\nhidden<channel|>visible");
        assert_eq!(content, "visible");
        assert!(reasoning.contains("hidden"));
    }

    /// #1743 security review: `canonical_thinking_pair` had no K3 arm, so
    /// `FilterOutput::thinking_close` stayed `None` on the delimiter match that
    /// exits the K3 `think` channel, even though `thinking_open` was populated
    /// (the non-primed case matches an `EnterThinking` delimiter here too).
    /// Under `--reasoning-format none` this broke the #1470 byte-for-byte
    /// stream-against-non-stream invariant: the open marker was echoed and the
    /// close never was.
    #[test]
    fn kimi_k3_open_think_marker_reports_both_canonical_delimiters() {
        let mut filter = StreamFilter::new();
        let output = filter.feed("<|open|>think<|sep|>reasoning<|close|>think<|sep|>answer");
        assert_eq!(output.thinking_open, Some("<|open|>think<|sep|>"));
        assert_eq!(output.thinking_close, Some("<|close|>think<|sep|>"));
    }

    /// The primed-open case: the filter starts inside `Thinking`, so the exit
    /// delimiter is the only one matched, and `thinking_close` must still be
    /// populated (the open marker is synthesized separately by
    /// `routes::chat::ThinkingDelimiterEcho` from the primed close marker, not
    /// from this field).
    #[test]
    fn kimi_k3_primed_open_think_marker_reports_the_close_delimiter() {
        let mut filter = StreamFilter::new_primed_open_thinking();
        let output = filter.feed("reasoning<|close|>think<|sep|>answer");
        assert_eq!(output.thinking_open, None);
        assert_eq!(output.thinking_close, Some("<|close|>think<|sep|>"));
    }
}

#[cfg(test)]
#[path = "atem_stream_tests.rs"]
mod atem_stream_tests;

#[cfg(test)]
#[path = "stream_parity_tests.rs"]
mod stream_parity_tests;
