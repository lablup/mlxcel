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

//! Granite 3.x `<|tool_call|>` blocks on the stream (#4018).
//!
//! The block has no end marker: it is the whitespace after the marker and the
//! list or object that starts there, through its closing bracket. The filter
//! suppresses that span byte by byte, ignoring every delimiter inside it, and
//! returns to content after the closing bracket, so prose after the list
//! streams. When no list or object follows the marker, only the marker and
//! its whitespace are dropped. `tool_calls::granite_native::regions` finds the
//! same span on the final parse.
//!
//! Used by: tool_calls::stream_filter

pub(super) use super::super::granite_native::TOOL_CALL_LIST;
use super::super::granite_native::opens_value;
use super::super::json_scan::{ValuePush, ValueScanner};
use super::{DelimiterAction, Drained, FilterState, StreamFilter};

/// Where the filter is inside a Granite block.
pub(super) enum GraniteScan {
    /// After the marker: whitespace until the value's first byte.
    Lead,
    /// Inside the list or object.
    Value(ValueScanner),
}

/// What one step over the buffer found.
enum Step {
    /// Every buffered byte belongs to the block; wait for more.
    Hold,
    /// The block ends after this many buffered bytes.
    End(usize),
}

impl StreamFilter {
    /// Suppress the buffered part of the current Granite block. Returns
    /// `true` when the whole buffer was suppressed and the block goes on,
    /// `false` when the block ended and the filter is back in content.
    pub(super) fn granite_list_step(&mut self, acc: &mut Drained) -> bool {
        let step = self.scan_granite_list();
        match step {
            Step::Hold => {
                let n = self.buffer.len();
                self.emit_prefix(n, acc);
                true
            }
            Step::End(n) => {
                if n > 0 {
                    self.emit_prefix(n, acc);
                }
                self.granite_list = None;
                self.state = FilterState::Content;
                self.tool_call_close = None;
                self.end_opener_scan();
                self.after_transition(
                    FilterState::ToolCall,
                    true,
                    DelimiterAction::ExitToolCall,
                    acc,
                );
                false
            }
        }
    }

    fn scan_granite_list(&mut self) -> Step {
        let Some(scan) = self.granite_list.as_mut() else {
            return Step::End(0);
        };
        let bytes = self.buffer.as_bytes();
        let mut from = 0;
        if matches!(scan, GraniteScan::Lead) {
            let lead = self.buffer.len() - self.buffer.trim_start().len();
            match bytes.get(lead) {
                None => return Step::Hold,
                Some(&b) if opens_value(b) => {
                    *scan = GraniteScan::Value(ValueScanner::start(b));
                    from = lead + 1;
                }
                Some(_) => return Step::End(lead),
            }
        }
        let GraniteScan::Value(scanner) = scan else {
            return Step::Hold;
        };
        bytes[from..]
            .iter()
            .position(|&b| scanner.push(b) == ValuePush::EndIncl)
            .map_or(Step::Hold, |i| Step::End(from + i + 1))
    }
}
