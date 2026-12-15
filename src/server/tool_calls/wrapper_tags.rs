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

//! Granite `<response>` and MiniMax M2 call markup (#3973).
//!
//! The final parse and the stream filter decide both with the functions
//! here, so the streamed `content` drops exactly what the final parse drops:
//!
//! * A Granite `<response>` is the call wrapper only when a `<tool_call>`
//!   with a JSON body follows it, whitespace aside, or, while a Granite
//!   `<|tool_call|>` list can still own the reply, such a list
//!   ([`granite_wrapper`], #4019).
//!   The decision reads a bounded window, so the stream holds at most that
//!   much. The wrapper tag and the next `</response>` outside a call block
//!   are dropped; any other `<response>` is text on both paths.
//! * MiniMax M2 owns a reply whose first `<invoke name=` comes before any
//!   `<tool_call>` ([`invoke_first`]). Its content drops every call region
//!   ([`minimax_content`]): a `<minimax:tool_call>` or `<tool_call>` block
//!   through its own close, and a bare `<invoke name=` through `</invoke>`,
//!   each through the end of the reply when unclosed.
//!
//! Used by: tool_calls::formats, tool_calls::parser, tool_calls::stream_filter

use std::ops::Range;

use super::formats::TOOL_CALLS_MARKER;
use super::function_tags::{LATER_FAMILY_OPENERS, head, later_family_region_end};
use super::granite_native::TOOL_CALL_LIST;

pub(super) const GRANITE_OPEN: &str = "<response>";
pub(super) const GRANITE_CLOSE: &str = "</response>";
pub(super) const INVOKE_OPEN: &str = "<invoke name=";
pub(super) const INVOKE_CLOSE: &str = "</invoke>";
pub(super) const MINIMAX_BLOCK_OPEN: &str = "<minimax:tool_call>";
pub(super) const MINIMAX_BLOCK_CLOSE: &str = "</minimax:tool_call>";
pub(super) const WRAP_OPEN: &str = "<tool_call>";
pub(super) const WRAP_CLOSE: &str = "</tool_call>";

/// Whitespace allowed between `<response>` and `<tool_call>`, and between
/// `<tool_call>` and its JSON body, in a Granite wrapper.
pub(super) const GRANITE_GAP: usize = 256;

/// Bytes after `<response>` that [`granite_wrapper`] reads.
const GRANITE_WINDOW: usize = 2 * GRANITE_GAP + TOOL_CALL_LIST.len() + 16;

/// Whether the `<response>` followed by `rest` opens Granite's call wrapper,
/// or `None` while later text can still change it. Reads at most
/// [`GRANITE_WINDOW`] bytes of `rest`, so the stream, which sees a prefix of
/// the reply, and the final parse decide from the same bytes. With `lists`,
/// a `<|tool_call|>` followed by a list or object qualifies as well as a
/// JSON `<tool_call>` (#4019).
pub(super) fn granite_wrapper(rest: &str, end_of_stream: bool, lists: bool) -> Option<bool> {
    granite_wrapper_of(rest, end_of_stream, true, lists)
}

/// [`granite_wrapper`] where a `<tool_call>` body qualifies only with
/// `blocks`: in a reply a `<|tool_call|>` list owns, only a wrapper around
/// a list is the list's markup (#4019).
pub(super) fn granite_wrapper_of(
    rest: &str,
    end_of_stream: bool,
    blocks: bool,
    lists: bool,
) -> Option<bool> {
    let window = head(rest, GRANITE_WINDOW);
    let complete = end_of_stream || rest.len() > window.len();
    let body = window.trim_start();
    if window.len() - body.len() > GRANITE_GAP {
        return Some(false);
    }
    let block = body.strip_prefix(WRAP_OPEN).filter(|_| blocks);
    let (inner, opens): (&str, &[char]) = if let Some(inner) = block {
        (inner, &['{'])
    } else if let Some(inner) = body.strip_prefix(TOOL_CALL_LIST).filter(|_| lists) {
        (inner, &['[', '{'])
    } else {
        let undecided = !complete
            && ((blocks && WRAP_OPEN.starts_with(body))
                || (lists && TOOL_CALL_LIST.starts_with(body)));
        return (!undecided).then_some(false);
    };
    let json = inner.trim_start();
    if inner.len() - json.len() > GRANITE_GAP {
        return Some(false);
    }
    if json.starts_with(opens) {
        return Some(true);
    }
    (complete || !json.is_empty()).then_some(false)
}

/// The byte ranges of `text` that Granite's wrapper tags occupy: each
/// wrapper `<response>`, and after one the next `</response>` outside a
/// `<tool_call>` block or a `<|tool_call|>` list, as the stream filter strips
/// them in visible text. `lists` is [`granite_wrapper`]'s. One pass over the
/// `<` bytes; each `<response>` is decided on a bounded window, so the scan
/// stays linear.
pub(super) fn granite_tag_ranges(text: &str, lists: bool) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut open = false;
    let mut at = 0;
    while let Some(rel) = text[at..].find('<') {
        let pos = at + rel;
        let rest = &text[pos..];
        if rest.starts_with(TOOL_CALL_LIST) {
            at = super::granite_native::region_end(text, pos);
            continue;
        }
        if rest.starts_with(WRAP_OPEN) {
            let body = pos + WRAP_OPEN.len();
            match text[body..].find(WRAP_CLOSE) {
                Some(end) => at = body + end + WRAP_CLOSE.len(),
                None => break,
            }
            continue;
        }
        if rest.starts_with(GRANITE_OPEN)
            && granite_wrapper(&rest[GRANITE_OPEN.len()..], true, lists) == Some(true)
        {
            ranges.push(pos..pos + GRANITE_OPEN.len());
            open = true;
            at = pos + GRANITE_OPEN.len();
            continue;
        }
        if open && rest.starts_with(GRANITE_CLOSE) {
            ranges.push(pos..pos + GRANITE_CLOSE.len());
            open = false;
            at = pos + GRANITE_CLOSE.len();
            continue;
        }
        at = pos + 1;
    }
    ranges
}

/// Openers of the call regions the stream suppresses through the next
/// tool-call exit marker (`function_tags::TOOL_CALL_EXIT_MARKERS`), or the
/// end of the reply, whichever family owns it: Pythonic, Llama 3.x
/// `<|python_tag|>`, and Mistral's one-shot `[TOOL_CALLS]` (#4019).
const HIDDEN_REGION_OPENERS: [&str; 3] = [
    LATER_FAMILY_OPENERS[0],
    LATER_FAMILY_OPENERS[1],
    TOOL_CALLS_MARKER,
];

/// The opener of a [`HIDDEN_REGION_OPENERS`] region `rest` starts with.
fn hidden_region_opener(rest: &str) -> Option<&'static str> {
    HIDDEN_REGION_OPENERS
        .iter()
        .find(|opener| rest.starts_with(**opener))
        .copied()
}

/// The prose of a reply Granite's `<response>` wrapper owns, fed gap by gap
/// (the text before, between and after its `<tool_call>` blocks, in order),
/// as the stream filter delivers it (#4019): wrapper tags are stripped, a
/// stray `</minimax:tool_call>` before the first call is dropped, and a
/// [`HIDDEN_REGION_OPENERS`] region is dropped through its exit marker. A
/// region with no exit marker in its gap runs into the call block after it,
/// whose `</tool_call>` ends it on the stream.
#[derive(Debug, Default)]
pub(super) struct GraniteProse {
    /// A wrapper `<response>` was stripped; the next `</response>` is too.
    open: bool,
    /// A `[TOOL_CALLS]` region came before the first call: the stream's
    /// reply belongs to another family, so later wrapper tags are text.
    foreign: bool,
    /// A gap was fed already.
    started: bool,
}

impl GraniteProse {
    /// Append the prose of `text[range]` to `content`.
    pub(super) fn push(&mut self, content: &mut String, text: &str, range: Range<usize>) {
        let first = !std::mem::replace(&mut self.started, true);
        let end = range.end;
        let (mut emit, mut at) = (range.start, range.start);
        while let Some(rel) = text[at..end].find(['<', '[']) {
            let pos = at + rel;
            let rest = &text[pos..end];
            let skip = if !self.foreign
                && rest.starts_with(GRANITE_OPEN)
                && granite_wrapper(&text[pos + GRANITE_OPEN.len()..], true, false) == Some(true)
            {
                self.open = true;
                Some(pos + GRANITE_OPEN.len())
            } else if self.open && rest.starts_with(GRANITE_CLOSE) {
                self.open = false;
                Some(pos + GRANITE_CLOSE.len())
            } else if first && rest.starts_with(MINIMAX_BLOCK_CLOSE) {
                Some(pos + MINIMAX_BLOCK_CLOSE.len())
            } else if let Some(opener) = hidden_region_opener(rest) {
                self.foreign |= first && opener == TOOL_CALLS_MARKER;
                let body = pos + opener.len();
                Some(later_family_region_end(&text[body..end]).map_or(end, |n| body + n))
            } else {
                None
            };
            match skip {
                Some(next) => {
                    content.push_str(&text[emit..pos]);
                    (emit, at) = (next, next);
                }
                None => at = pos + 1,
            }
        }
        content.push_str(&text[emit..end]);
    }
}

/// Whether MiniMax M2 owns the reply: its first `<invoke name=` comes before
/// any `<tool_call>`, so the stream has suppressed it as a call by the time
/// a `<tool_call>` arrives.
pub(super) fn invoke_first(text: &str) -> bool {
    text.find(INVOKE_OPEN)
        .is_some_and(|invoke| text.find(WRAP_OPEN).is_none_or(|wrap| invoke < wrap))
}

/// The content of a MiniMax M2 reply: `text` without its call regions, the
/// [`HIDDEN_REGION_OPENERS`] regions of other families' calls (#4019), and a
/// stray `</minimax:tool_call>` or `</tool_call>`, trimmed. One pass over
/// the `<` and `[` bytes.
pub(super) fn minimax_content(text: &str) -> String {
    const REGIONS: [(&str, &str); 3] = [
        (MINIMAX_BLOCK_OPEN, MINIMAX_BLOCK_CLOSE),
        (WRAP_OPEN, WRAP_CLOSE),
        (INVOKE_OPEN, INVOKE_CLOSE),
    ];
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut at = 0;
    while let Some(rel) = text[at..].find(['<', '[']) {
        let pos = at + rel;
        let rest = &text[pos..];
        if let Some(opener) = hidden_region_opener(rest) {
            out.push_str(&text[from..pos]);
            let body = pos + opener.len();
            at = later_family_region_end(&text[body..]).map_or(text.len(), |n| body + n);
            from = at;
            continue;
        }
        if let Some((open, close)) = REGIONS.iter().find(|(open, _)| rest.starts_with(*open)) {
            out.push_str(&text[from..pos]);
            let body = pos + open.len();
            match text[body..].find(close) {
                Some(end) => {
                    at = body + end + close.len();
                    from = at;
                }
                None => {
                    from = text.len();
                    break;
                }
            }
            continue;
        }
        if let Some(close) = [MINIMAX_BLOCK_CLOSE, WRAP_CLOSE]
            .iter()
            .find(|close| rest.starts_with(*close))
        {
            out.push_str(&text[from..pos]);
            at = pos + close.len();
            from = at;
            continue;
        }
        at = pos + 1;
    }
    out.push_str(&text[from..]);
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn granite_wrapper_t(rest: &str, end_of_stream: bool) -> Option<bool> {
        granite_wrapper(rest, end_of_stream, false)
    }

    #[test]
    fn a_granite_wrapper_can_wrap_a_native_list_while_lists_qualify() {
        assert_eq!(granite_wrapper("<|tool_call|>[{", false, true), Some(true));
        assert_eq!(granite_wrapper(" <|tool_call|> {", false, true), Some(true));
        assert_eq!(
            granite_wrapper("<|tool_call|>[{", false, false),
            Some(false)
        );
        assert_eq!(
            granite_wrapper("<|tool_call|> no", false, true),
            Some(false)
        );
        assert_eq!(granite_wrapper("<|tool_", false, true), None);
        assert_eq!(granite_wrapper("<|tool_", false, false), Some(false));
        let text = r#"<response><|tool_call|>[{"x": "</response>"}]</response> B"#;
        let ranges = granite_tag_ranges(text, true);
        let tags: Vec<&str> = ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(tags, ["<response>", "</response>"]);
        assert_eq!(ranges[1].end, text.len() - " B".len());
        assert!(granite_tag_ranges(text, false).is_empty());
    }

    #[test]
    fn a_granite_wrapper_needs_a_json_tool_call_after_it() {
        assert_eq!(granite_wrapper_t("<tool_call>{", false), Some(true));
        assert_eq!(
            granite_wrapper_t(" \n<tool_call> {\"name\"", false),
            Some(true)
        );
        assert_eq!(granite_wrapper_t("Hello", false), Some(false));
        assert_eq!(
            granite_wrapper_t("<tool_call><function=f>", false),
            Some(false)
        );
        assert_eq!(granite_wrapper_t("<tool_", false), None);
        assert_eq!(granite_wrapper_t("<tool_", true), Some(false));
        assert_eq!(granite_wrapper_t("<tool_call>  ", false), None);
        assert_eq!(granite_wrapper_t("", true), Some(false));
        let ws = " ".repeat(GRANITE_GAP + 1);
        assert_eq!(granite_wrapper_t(&ws, false), Some(false));
        assert_eq!(
            granite_wrapper_t(&format!("<tool_call>{ws}{{"), false),
            Some(false)
        );
    }

    #[test]
    fn granite_tags_outside_call_blocks_are_found() {
        let text =
            r#"A<response><tool_call>{"x": "</response>"}</tool_call></response>B</response>"#;
        let ranges = granite_tag_ranges(text, false);
        let tags: Vec<&str> = ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(tags, ["<response>", "</response>"]);
        assert_eq!(ranges[1].end, text.len() - "B</response>".len());
        assert!(granite_tag_ranges("<response>Hi</response>", false).is_empty());
    }

    #[test]
    fn minimax_content_drops_call_regions_and_stray_closes() {
        let inv = r#"<invoke name="f"><parameter name="x">1</parameter></invoke>"#;
        assert_eq!(
            minimax_content(&format!("A <minimax:tool_call>{inv}</minimax:tool_call> B")),
            "A  B"
        );
        assert_eq!(minimax_content(&format!("A {inv} B {inv}")), "A  B");
        assert_eq!(
            minimax_content(&format!("A <tool_call>{inv}</tool_call>")),
            "A"
        );
        assert_eq!(minimax_content("Use <invoke name=x> tags."), "Use");
        assert_eq!(
            minimax_content("A </minimax:tool_call>B</tool_call>"),
            "A B"
        );
    }

    #[test]
    fn invoke_first_compares_the_first_openers() {
        assert!(invoke_first("<invoke name=\"f\"> <tool_call>"));
        assert!(!invoke_first("<tool_call><invoke name=\"f\">"));
        assert!(!invoke_first("plain"));
    }
}
