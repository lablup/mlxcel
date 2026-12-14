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

//! Granite 3.x `<|tool_call|>` blocks the streamer does not stream (#4018).
//!
//! A block whose list does not own the reply (another family's call came
//! first) is dropped from the text the final parsers read, so the streamer
//! steps over the same span (`granite_native::regions`) instead of reading
//! openers inside its JSON strings.
//!
//! Used by: tool_calls::incremental

use super::super::granite_native::opens_value;
use super::super::json_scan::{ValuePush, ValueScanner};
use super::{Mode, Progress};

/// Stepping over one block: `None` until the value's first byte.
#[derive(Debug, Default)]
pub(super) struct SkipValue(Option<ValueScanner>);

pub(super) fn step_skip_value(mut state: SkipValue, s: &str) -> (Mode, Progress) {
    let mut from = 0;
    if state.0.is_none() {
        let lead = s.len() - s.trim_start().len();
        match s.as_bytes().get(lead) {
            None => return (Mode::SkipValue(state), Progress::Consumed(lead)),
            Some(&b) if opens_value(b) => {
                state.0 = Some(ValueScanner::start(b));
                from = lead + 1;
            }
            // No value follows the marker: the text after it is prose.
            Some(_) => return (Mode::Outer, Progress::Consumed(lead)),
        }
    }
    let Some(scanner) = state.0.as_mut() else {
        return (Mode::Outer, Progress::Consumed(from));
    };
    match s.as_bytes()[from..]
        .iter()
        .position(|&b| scanner.push(b) == ValuePush::EndIncl)
    {
        Some(i) => (Mode::Outer, Progress::Consumed(from + i + 1)),
        None => (Mode::SkipValue(state), Progress::Consumed(s.len())),
    }
}
