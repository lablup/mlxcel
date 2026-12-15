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

//! A reply that opens with bare JSON on a request with tools (#4067).
//!
//! The final parse reads a reply that is one bare JSON value with call keys
//! as Llama 3 calls (`formats::try_llama3`), and returns no content for it.
//! The value has no delimiter, so the filter cannot suppress it as it goes:
//! it holds the content from the value's first byte instead, and decides at
//! the value's end. A value the final parse does not read as calls, or one
//! followed by more text (the final parse reads bare JSON only as the whole
//! reply), is released as content; a whole-reply call is dropped at end of
//! stream. A value whose first member cannot start a call (`{` not followed
//! by a key, `[` not followed by an object) is prose and released at once,
//! and so is the hold once the reply enters a tool-call block, after which
//! the final parse reads that block's format instead. The hold scans each
//! byte once and parses the value at most twice, so it stays linear. The
//! incremental streamer streams the calls meanwhile.
//!
//! Used by: tool_calls::stream_filter

use super::super::formats;
use super::super::json_scan::{ValuePush, ValueScanner};
use super::{Drained, StreamFilter};

/// Longest leading JSON the filter holds back while it is undecided whether
/// the reply is one bare call, the bound the filter's other holds use
/// (`MAX_REASONING_TOOL_HOLD_BYTES`, `incremental::MAX_HELD_BYTES`). Past it
/// the held text is released as content, so a reply that opens a huge or
/// never-closing value still streams instead of arriving whole at the end.
/// A whole-reply call longer than this streams its JSON as content.
const MAX_LEAD_JSON_HOLD_BYTES: usize = 1 << 20;

/// Content held since the reply's first visible byte opened a JSON value.
pub(super) struct LeadJson {
    text: String,
    positions: usize,
    /// The value's scanner, until the value ends.
    scan: Option<ValueScanner>,
    /// The byte the value's first member must open with to be a call (`"`
    /// for an object's key, `{` for a list's element), until it is seen.
    member: Option<u8>,
}

impl LeadJson {
    /// Append `text` and scan it. Returns `true` once the hold must be
    /// released: the value ended without being calls, text other than
    /// whitespace followed it, or the hold outgrew
    /// [`MAX_LEAD_JSON_HOLD_BYTES`].
    fn push(&mut self, text: &str, positions: usize) -> bool {
        let from = self.text.len();
        self.text.push_str(text);
        self.positions += positions;
        if self.text.len() > MAX_LEAD_JSON_HOLD_BYTES {
            return true;
        }
        let bytes = &self.text.as_bytes()[from..];
        if let Some(member) = self.member
            && let Some(&first) = bytes.iter().find(|b| !b.is_ascii_whitespace())
        {
            if first != member {
                return true;
            }
            self.member = None;
        }
        let Some(scan) = self.scan.as_mut() else {
            return !text.trim().is_empty();
        };
        let Some(end) = bytes
            .iter()
            .position(|&b| scan.push(b) == ValuePush::EndIncl)
        else {
            return false;
        };
        self.scan = None;
        !bytes[end + 1..].iter().all(u8::is_ascii_whitespace) || !self.is_call()
    }

    /// Whether the held text is a reply the final parse reads as calls.
    fn is_call(&self) -> bool {
        formats::try_llama3(self.text.trim())
            .is_some_and(|parsed| parsed.has_tool_calls() || !parsed.errors.is_empty())
    }
}

impl StreamFilter {
    /// Whether visible text emitted now can go to the hold: a value is held
    /// already, or this is the reply's first visible text on a request with
    /// tools whose bare JSON the final parse reads.
    pub(super) fn lead_json_possible(&self) -> bool {
        self.lead_json.is_some()
            || (!self.content_started
                && !self.entered_call
                && self.bare_function_calls
                && !self.literal_tool_calls
                && !self.harmony_active
                && !self.muse_active)
    }

    /// Deliver visible content `text`, which `positions` token positions
    /// produced, when [`Self::lead_json_possible`]: into the hold, or as
    /// content when it opens no JSON value.
    pub(super) fn push_visible(&mut self, text: String, positions: usize, acc: &mut Drained) {
        if self.lead_json.is_none() && text.trim_start().starts_with(['{', '[']) {
            let lead = text.len() - text.trim_start().len();
            let first = text.as_bytes()[lead];
            let mut hold = LeadJson {
                text: text[..=lead].to_string(),
                positions: 0,
                scan: Some(ValueScanner::start(first)),
                member: Some(if first == b'{' { b'"' } else { b'{' }),
            };
            let release = hold.push(&text[lead + 1..], positions);
            self.lead_json = Some(hold);
            if release {
                self.release_lead_json(acc);
            }
            return;
        }
        if let Some(hold) = self.lead_json.as_mut() {
            if hold.push(&text, positions) {
                self.release_lead_json(acc);
            }
            return;
        }
        acc.content.push_str(&text);
        acc.consumed_positions += positions;
    }

    /// Send the held text as content.
    pub(super) fn release_lead_json(&mut self, acc: &mut Drained) {
        if let Some(hold) = self.lead_json.take() {
            acc.content.push_str(&hold.text);
            acc.consumed_positions += hold.positions;
        }
    }

    /// At end of stream: drop a held whole-reply call, release anything else.
    pub(super) fn finish_lead_json(&mut self, acc: &mut Drained) {
        match self.lead_json.as_ref() {
            Some(hold) if !self.entered_call && hold.is_call() => {
                let positions = hold.positions;
                self.lead_json = None;
                acc.suppress(positions);
            }
            Some(_) => self.release_lead_json(acc),
            None => {}
        }
    }
}
