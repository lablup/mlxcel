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

//! The DeepSeek-V3.2 `<｜DSML｜function_calls>` block through the DSML
//! parser (#4123).

use super::*;
use crate::server::tool_calls::{ToolCallFormat, infer_default_tool_call_format, parse_tool_calls};
use crate::server::types::request::{FunctionDefinition, Tool};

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

/// One invoke as `deepseek_v32_chat` renders it: the block the model is taught.
const ONE_INVOKE: &str = "<｜DSML｜function_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls>";

/// Two invokes with string and non-string parameters.
const V32_TWO_INVOKES: &str = "Let me check.\n\n<｜DSML｜function_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
<｜DSML｜parameter name=\"opts\" string=\"false\">{\"units\": \"metric\", \"alerts\": [true, null]}</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls>";

fn calls(result: &ToolCallParseResult) -> Vec<(&str, &str)> {
    result
        .tool_calls
        .iter()
        .map(|call| (call.name.as_str(), call.arguments.as_str()))
        .collect()
}

#[test]
fn v32_block_parses_a_single_invoke() {
    let result = try_deepseek_v4(ONE_INVOKE).expect("V3.2 block parses");
    assert_eq!(result.format, Some(ToolCallFormat::DeepSeekV4));
    assert_eq!(calls(&result), [("get_weather", r#"{"city":"Paris"}"#)]);
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert_eq!(result.content, "");
}

#[test]
fn v32_block_parses_two_invokes_with_string_and_non_string_values() {
    let result = try_deepseek_v4(V32_TWO_INVOKES).expect("V3.2 block parses");
    assert_eq!(
        calls(&result),
        [
            (
                "get_weather",
                r#"{"city":"Paris","days":3,"opts":{"units":"metric","alerts":[true,null]}}"#
            ),
            ("get_time", r#"{"tz":"Europe/Paris"}"#),
        ]
    );
    assert_eq!(result.content, "Let me check.");
}

#[test]
fn v32_block_without_a_close_keeps_its_complete_invokes() {
    let unclosed = V32_TWO_INVOKES
        .strip_suffix(DSML_V32_BLOCK_CLOSE)
        .expect("fixture ends with the close");
    let result = try_deepseek_v4(unclosed).expect("unclosed block parses");
    assert_eq!(result.tool_calls.len(), 2);
    assert_eq!(result.content, "Let me check.");

    // An invoke cut off with the output still reports its error, and the
    // complete one before it is kept.
    let cut = format!(
        "{}<｜DSML｜invoke name=\"get_time\">",
        &ONE_INVOKE[..ONE_INVOKE.len() - DSML_V32_BLOCK_CLOSE.len()]
    );
    let result = try_deepseek_v4(&cut).expect("cut block parses");
    assert_eq!(calls(&result), [("get_weather", r#"{"city":"Paris"}"#)]);
    assert_eq!(result.errors, ["unterminated invoke for get_time"]);
}

#[test]
fn a_block_ends_only_at_the_close_of_its_own_spelling() {
    // A V4 close inside a V3.2 block is block text, so the invoke after it is
    // still inside the block; the V3.2 close then ends it.
    let text = "A<｜DSML｜function_calls></｜DSML｜tool_calls><｜DSML｜invoke name=\"f\"></｜DSML｜invoke></｜DSML｜function_calls>B";
    let result = try_deepseek_v4(text).expect("parses");
    assert_eq!(calls(&result), [("f", "{}")]);
    assert_eq!(result.content, "AB");

    // Both spellings in one output, each closed by its own close.
    let text = format!(
        "{ONE_INVOKE} and <｜DSML｜tool_calls><｜DSML｜invoke name=\"g\"></｜DSML｜invoke></｜DSML｜tool_calls>"
    );
    let result = try_deepseek_v4(&text).expect("parses");
    assert_eq!(
        calls(&result),
        [("get_weather", r#"{"city":"Paris"}"#), ("g", "{}")]
    );
    assert_eq!(result.content, "and");

    // A stray close of either spelling outside every block is dropped.
    let text = format!("x</｜DSML｜function_calls>{ONE_INVOKE}");
    assert_eq!(try_deepseek_v4(&text).expect("parses").content, "x");
}

#[test]
fn dispatch_and_format_selection_claim_the_v32_block() {
    let tools = [make_tool("get_weather"), make_tool("get_time")];
    let result = parse_tool_calls(V32_TWO_INVOKES, Some(&tools));
    assert_eq!(result.format, Some(ToolCallFormat::DeepSeekV4));
    assert_eq!(result.tool_calls.len(), 2);
    assert!(!result.content.contains("DSML"), "{:?}", result.content);

    assert_eq!(
        infer_default_tool_call_format(None, Some("deepseek_v32"), None),
        Some(ToolCallFormat::DeepSeekV4)
    );
}

#[test]
fn v32_blocks_keep_the_dsml_caps() {
    // The call cap holds across the V3.2 spelling as for V4.
    let invoke = "<｜DSML｜invoke name=\"f\"></｜DSML｜invoke>";
    let text = format!(
        "{DSML_V32_BLOCK_OPEN}{}{DSML_V32_BLOCK_CLOSE}",
        invoke.repeat(DSML_MAX_CALLS + 5)
    );
    let result = try_deepseek_v4(&text).expect("parses");
    assert_eq!(result.tool_calls.len(), DSML_MAX_CALLS);

    // The input cap: an opener past it is not a block.
    let late = format!("{}{ONE_INVOKE}", " ".repeat(DSML_MAX_INPUT_BYTES));
    assert!(try_deepseek_v4(&late).is_none());
}
