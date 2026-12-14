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

//! Stream / non-stream divergences left after #4019 (#4040), under every
//! chunking.

use super::*;

const HERMES_TIME: &str = r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#;
const BARE_FUNCTION: &str = "<function=get_time><parameter=tz>UTC</parameter></function>";
const INVOKE: &str = r#"<invoke name="get_time"><parameter name="tz">UTC</parameter></invoke>"#;
const EMPTY_DSML: &str = "<｜DSML｜tool_calls>junk</｜DSML｜tool_calls>";

/// The content and calls `raw` gives on both paths.
fn parity(raw: &str) -> (String, Vec<ParsedToolCall>) {
    let tools = [tool("get_weather"), tool("get_time")];
    let (content, _, calls) = assert_parity(raw, Some(&tools));
    (content, calls.unwrap_or_default())
}

fn names(calls: &[ParsedToolCall]) -> Vec<&str> {
    calls.iter().map(|call| call.name.as_str()).collect()
}

/// Item 1: a DSML block with no DSML call does not hand a later MiniMax M2
/// invoke or bare `<function=` call to the DSML family.
#[test]
fn an_empty_dsml_block_leaves_a_later_invoke_or_function_call_a_call() {
    for later in [INVOKE, BARE_FUNCTION] {
        for raw in [
            format!("{EMPTY_DSML} M {later} N"),
            format!("A {EMPTY_DSML}{later}"),
            format!("{EMPTY_DSML}\n{EMPTY_DSML} {later}"),
        ] {
            let (content, calls) = parity(&raw);
            assert_eq!(names(&calls), ["get_time"], "{raw}");
            assert!(
                !content.contains("get_time") && !content.contains("junk"),
                "{raw}: {content:?}"
            );
        }
    }
}

/// Item 1: a DSML block that holds a call still owns the reply, and a later
/// invoke stays its block's business.
#[test]
fn a_dsml_block_with_a_call_still_owns_the_reply() {
    let dsml = concat!(
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"get_weather\">",
        "<｜DSML｜parameter name=\"city\" string=\"true\">P</｜DSML｜parameter>",
        "</｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let (_, calls) = parity(&format!("{dsml} M {INVOKE} N"));
    assert_eq!(names(&calls), ["get_weather"]);
}

/// Item 2: a newline between `</think>` and a call opener.
#[test]
fn a_newline_after_think_before_a_call_matches_the_stream() {
    for raw in [
        format!("Q\n<think>r</think>\n{HERMES_TIME}"),
        format!("Q\n<think>r</think>\n\n{HERMES_TIME} after"),
        format!("Q <think>r</think>\n{HERMES_TIME}"),
        format!("<think>r</think>\n{HERMES_TIME}"),
        format!("Q\n<think>r</think>\n{BARE_FUNCTION}"),
    ] {
        let (_, calls) = parity(&raw);
        assert_eq!(names(&calls), ["get_time"], "{raw:?}");
    }
}

/// Item 3: a `<think>` block written inside an argument string is argument
/// text on both paths.
#[test]
fn a_think_block_inside_an_argument_is_kept_verbatim() {
    for raw in [
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "<think>x</think>UTC"}}</tool_call>"#,
        r#"A <tool_call>{"name": "get_time", "arguments": {"tz": "<think>x</think>UTC"}}</tool_call> B"#,
        "<tool_call><function=get_time><parameter=tz><think>x</think>UTC</parameter></function></tool_call>",
        r#"<|tool_call|>[{"name": "get_time", "arguments": {"tz": "<think>x</think>UTC"}}] after"#,
    ] {
        let (_, calls) = parity(raw);
        assert_eq!(names(&calls), ["get_time"], "{raw}");
        assert!(
            calls[0].arguments.contains("<think>x</think>UTC"),
            "{raw}: {:?}",
            calls[0].arguments
        );
    }
}

/// Item 6: a reply that spells U+FDD0 still gets the thinking seam, so
/// removing a `<think>` block never joins text into a Granite tag, and the
/// characters the model wrote stay on both paths.
#[test]
fn a_reply_containing_the_old_sentinel_keeps_the_thinking_seam() {
    for raw in [
        format!("\u{FDD0} <resp<think>r</think>onse>{HERMES_TIME}</response> Z"),
        format!("<resp<think>r</think>onse>{HERMES_TIME}</response> Z \u{FDD0}"),
        format!("\u{FDD0}\u{FDD1} <response> <think>r</think> {HERMES_TIME}</response> Z"),
    ] {
        let (content, calls) = parity(&raw);
        assert_eq!(names(&calls), ["get_time"], "{raw}");
        for c in ['\u{FDD0}', '\u{FDD1}'] {
            assert_eq!(
                content.matches(c).count(),
                raw.matches(c).count(),
                "{raw:?}: {content:?}"
            );
        }
    }
}
