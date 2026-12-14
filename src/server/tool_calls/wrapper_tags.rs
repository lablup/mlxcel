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
//!   with a JSON body follows it, whitespace aside ([`granite_wrapper`]).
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

use super::function_tags::head;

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
const GRANITE_WINDOW: usize = 2 * GRANITE_GAP + WRAP_OPEN.len() + 16;

/// Whether the `<response>` followed by `rest` opens Granite's call wrapper,
/// or `None` while later text can still change it. Reads at most
/// [`GRANITE_WINDOW`] bytes of `rest`, so the stream, which sees a prefix of
/// the reply, and the final parse decide from the same bytes.
pub(super) fn granite_wrapper(rest: &str, end_of_stream: bool) -> Option<bool> {
    let window = head(rest, GRANITE_WINDOW);
    let complete = end_of_stream || rest.len() > window.len();
    let body = window.trim_start();
    if window.len() - body.len() > GRANITE_GAP {
        return Some(false);
    }
    let Some(inner) = body.strip_prefix(WRAP_OPEN) else {
        let undecided = !complete && WRAP_OPEN.starts_with(body);
        return (!undecided).then_some(false);
    };
    let json = inner.trim_start();
    if inner.len() - json.len() > GRANITE_GAP {
        return Some(false);
    }
    if json.starts_with('{') {
        return Some(true);
    }
    (complete || !json.is_empty()).then_some(false)
}

/// The byte ranges of `text` that Granite's wrapper tags occupy: each
/// wrapper `<response>`, and after one the next `</response>` outside a
/// `<tool_call>` block, as the stream filter strips them in visible text.
/// One pass over the `<` bytes; each `<response>` is decided on a bounded
/// window, so the scan stays linear.
pub(super) fn granite_tag_ranges(text: &str) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    let mut open = false;
    let mut at = 0;
    while let Some(rel) = text[at..].find('<') {
        let pos = at + rel;
        let rest = &text[pos..];
        if rest.starts_with(WRAP_OPEN) {
            let body = pos + WRAP_OPEN.len();
            match text[body..].find(WRAP_CLOSE) {
                Some(end) => at = body + end + WRAP_CLOSE.len(),
                None => break,
            }
            continue;
        }
        if rest.starts_with(GRANITE_OPEN)
            && granite_wrapper(&rest[GRANITE_OPEN.len()..], true) == Some(true)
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

/// Whether MiniMax M2 owns the reply: its first `<invoke name=` comes before
/// any `<tool_call>`, so the stream has suppressed it as a call by the time
/// a `<tool_call>` arrives.
pub(super) fn invoke_first(text: &str) -> bool {
    text.find(INVOKE_OPEN)
        .is_some_and(|invoke| text.find(WRAP_OPEN).is_none_or(|wrap| invoke < wrap))
}

/// The content of a MiniMax M2 reply: `text` without its call regions and
/// without a stray `</minimax:tool_call>` or `</tool_call>`, trimmed. One
/// pass over the `<` bytes.
pub(super) fn minimax_content(text: &str) -> String {
    const REGIONS: [(&str, &str); 3] = [
        (MINIMAX_BLOCK_OPEN, MINIMAX_BLOCK_CLOSE),
        (WRAP_OPEN, WRAP_CLOSE),
        (INVOKE_OPEN, INVOKE_CLOSE),
    ];
    let mut out = String::with_capacity(text.len());
    let mut from = 0;
    let mut at = 0;
    while let Some(rel) = text[at..].find('<') {
        let pos = at + rel;
        let rest = &text[pos..];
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

    #[test]
    fn a_granite_wrapper_needs_a_json_tool_call_after_it() {
        assert_eq!(granite_wrapper("<tool_call>{", false), Some(true));
        assert_eq!(
            granite_wrapper(" \n<tool_call> {\"name\"", false),
            Some(true)
        );
        assert_eq!(granite_wrapper("Hello", false), Some(false));
        assert_eq!(
            granite_wrapper("<tool_call><function=f>", false),
            Some(false)
        );
        assert_eq!(granite_wrapper("<tool_", false), None);
        assert_eq!(granite_wrapper("<tool_", true), Some(false));
        assert_eq!(granite_wrapper("<tool_call>  ", false), None);
        assert_eq!(granite_wrapper("", true), Some(false));
        let ws = " ".repeat(GRANITE_GAP + 1);
        assert_eq!(granite_wrapper(&ws, false), Some(false));
        assert_eq!(
            granite_wrapper(&format!("<tool_call>{ws}{{"), false),
            Some(false)
        );
    }

    #[test]
    fn granite_tags_outside_call_blocks_are_found() {
        let text =
            r#"A<response><tool_call>{"x": "</response>"}</tool_call></response>B</response>"#;
        let ranges = granite_tag_ranges(text);
        let tags: Vec<&str> = ranges.iter().map(|r| &text[r.clone()]).collect();
        assert_eq!(tags, ["<response>", "</response>"]);
        assert_eq!(ranges[1].end, text.len() - "B</response>".len());
        assert!(granite_tag_ranges("<response>Hi</response>").is_empty());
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
