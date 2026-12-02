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

//! Tests for the DeepSeek-V4 DSML tool-call parser (#3205).

use std::str::FromStr as _;
use std::time::{Duration, Instant};

use super::*;
use crate::server::tool_calls::{
    ToolCallFormat, clean_structural_tokens, infer_default_tool_call_format, parse_tool_calls,
    parse_tool_calls_with_context,
};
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

fn block(body: &str) -> String {
    format!("{DSML_BLOCK_OPEN}{body}{DSML_BLOCK_CLOSE}")
}

fn invoke(name: &str, params: &[(&str, Option<&str>, &str)]) -> String {
    let mut s = format!("<｜DSML｜invoke name=\"{name}\">\n");
    for (key, string, value) in params {
        match string {
            Some(flag) => s.push_str(&format!(
                "<｜DSML｜parameter name=\"{key}\" string=\"{flag}\">{value}</｜DSML｜parameter>\n"
            )),
            None => s.push_str(&format!(
                "<｜DSML｜parameter name=\"{key}\">{value}</｜DSML｜parameter>\n"
            )),
        }
    }
    s.push_str("</｜DSML｜invoke>\n");
    s
}

/// The issue's two-invoke example, verbatim.
const TWO_INVOKES: &str = "<｜DSML｜tool_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>";

fn calls(result: &ToolCallParseResult) -> Vec<(&str, &str)> {
    result
        .tool_calls
        .iter()
        .map(|c| (c.name.as_str(), c.arguments.as_str()))
        .collect()
}

#[test]
fn parses_two_invokes() {
    let result = try_deepseek_v4(TWO_INVOKES).expect("DSML calls");
    assert_eq!(result.format, Some(ToolCallFormat::DeepSeekV4));
    assert_eq!(
        calls(&result),
        vec![
            ("get_weather", r#"{"city":"Paris","days":3}"#),
            ("get_time", r#"{"tz":"Europe/Paris"}"#)
        ]
    );
    assert_eq!(result.content, "");
    assert!(result.tool_calls.iter().all(|c| c.id.is_none()));
}

#[test]
fn string_true_is_verbatim() {
    let text = block(&invoke(
        "f",
        &[(
            "s",
            Some("true"),
            "  leading and trailing \n\"quoted\" \\n kept  ",
        )],
    ));
    let result = try_deepseek_v4(&text).expect("call");
    let args: serde_json::Value = serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
    assert_eq!(args["s"], "  leading and trailing \n\"quoted\" \\n kept  ");
    // A numeric-looking value stays a string when the model said so.
    let text = block(&invoke("f", &[("n", Some("true"), "3")]));
    assert_eq!(
        try_deepseek_v4(&text).unwrap().tool_calls[0].arguments,
        r#"{"n":"3"}"#
    );
}

#[test]
fn string_false_falls_back_to_raw() {
    let text = block(&invoke(
        "f",
        &[
            ("raw", Some("false"), "not json"),
            ("num", Some("false"), "3"),
            ("obj", Some("false"), " {\"a\": [1, true, null]} "),
            ("empty", Some("false"), ""),
            // Python's `json.loads` reads `NaN`; serde_json does not, so it is
            // kept as text rather than becoming a non-JSON float.
            ("nan", Some("false"), "NaN"),
        ],
    ));
    let result = try_deepseek_v4(&text).expect("call");
    assert_eq!(
        result.tool_calls[0].arguments,
        r#"{"raw":"not json","num":3,"obj":{"a":[1,true,null]},"empty":"","nan":"NaN"}"#
    );
}

#[test]
fn missing_string_attribute_decodes_json() {
    let text = block(&invoke(
        "f",
        &[
            ("n", None, "42"),
            ("b", None, "true"),
            ("w", None, "word"),
            ("a", None, "[1, 2]"),
        ],
    ));
    assert_eq!(
        try_deepseek_v4(&text).unwrap().tool_calls[0].arguments,
        r#"{"n":42,"b":true,"w":"word","a":[1,2]}"#
    );
}

#[test]
fn unclosed_block_keeps_complete_invokes() {
    // No `</｜DSML｜tool_calls>`, and the second invoke never closes.
    let text = format!(
        "{DSML_BLOCK_OPEN}\n{}<｜DSML｜invoke name=\"get_time\">\n<｜DSML｜parameter name=\"tz\" string=\"true\">UTC",
        invoke("get_weather", &[("city", Some("true"), "Paris")])
    );
    let result = try_deepseek_v4(&text).expect("the complete invoke survives");
    assert_eq!(calls(&result), vec![("get_weather", r#"{"city":"Paris"}"#)]);
}

#[test]
fn duplicate_parameter_drops_only_that_invoke() {
    let text = block(&format!(
        "{}{}{}",
        invoke("first", &[("x", Some("true"), "1")]),
        invoke("dup", &[("x", Some("true"), "1"), ("x", Some("true"), "2")]),
        invoke("last", &[("y", Some("false"), "2")]),
    ));
    let result = try_deepseek_v4(&text).expect("siblings survive");
    assert_eq!(result.errors, ["invoke dup repeats parameter x"]);
    assert_eq!(
        calls(&result),
        vec![("first", r#"{"x":"1"}"#), ("last", r#"{"y":2}"#)]
    );
}

#[test]
fn content_outside_block_is_kept() {
    let text = format!("Let me check.\n\n{TWO_INVOKES}\nDone.");
    let result = try_deepseek_v4(&text).expect("calls");
    assert_eq!(result.content, "Let me check.\n\n\nDone.");
    assert_eq!(result.tool_calls.len(), 2);
}

#[test]
fn no_invoke_declines_but_unterminated_invoke_reports_error() {
    assert!(try_deepseek_v4("plain text").is_none());
    assert!(try_deepseek_v4("<｜DSML｜invoke name=\"f\"></｜DSML｜invoke>").is_none());
    assert!(try_deepseek_v4(&block("nothing here")).is_none());
    let text = format!(r#"{DSML_BLOCK_OPEN}<｜DSML｜invoke name="f">"#);
    let result = try_deepseek_v4(&text).expect("unterminated invoke is claimed");
    assert!(!result.has_tool_calls());
    assert_eq!(result.errors, ["unterminated invoke for f"]);
}

#[test]
fn matches_mlx_vlm_parser() {
    for (case, body, expected) in MLX_VLM_PARITY {
        let result = try_deepseek_v4(&block(body));
        let got: Vec<(&str, &str)> = result.as_ref().map(calls).unwrap_or_default();
        assert_eq!(got.as_slice(), *expected, "{case}");
    }
}

#[test]
fn dispatch_claims_only_dsml() {
    let tools = [make_tool("get_weather"), make_tool("get_time")];
    let result = parse_tool_calls(TWO_INVOKES, Some(&tools));
    assert_eq!(result.format, Some(ToolCallFormat::DeepSeekV4));
    assert_eq!(result.tool_calls.len(), 2);

    // Neighbouring formats keep their own parser.
    let hermes = parse_tool_calls(
        r#"<tool_call>{"name": "get_time", "arguments": {"tz": "UTC"}}</tool_call>"#,
        Some(&tools),
    );
    assert_eq!(hermes.format, Some(ToolCallFormat::Hermes));
    let minimax = parse_tool_calls(
        "<invoke name=\"get_time\"><parameter name=\"tz\">UTC</parameter></invoke>",
        Some(&tools),
    );
    assert_eq!(minimax.format, Some(ToolCallFormat::MinimaxM2));
    let atem = parse_tool_calls(
        "<atem:function_calls><atem:invoke name=\"get_time\"><atem:parameter name=\"tz\">UTC</atem:parameter></atem:invoke></atem:function_calls>",
        Some(&tools),
    );
    assert_eq!(atem.format, Some(ToolCallFormat::Atem));
    // And the DSML parser declines their output.
    for other in [
        r#"<tool_call>{"name": "get_time", "arguments": {}}</tool_call>"#,
        "<invoke name=\"get_time\"><parameter name=\"tz\">UTC</parameter></invoke>",
        "<atem:function_calls></atem:function_calls>",
    ] {
        assert!(try_deepseek_v4(other).is_none(), "{other}");
    }
}

#[test]
fn undeclared_tools_are_filtered_and_the_block_never_reaches_content() {
    let tools = [make_tool("get_time")];
    let result = parse_tool_calls(&format!("Checking.\n{TWO_INVOKES}"), Some(&tools));
    assert_eq!(result.format, Some(ToolCallFormat::DeepSeekV4));
    assert_eq!(
        calls(&result),
        vec![("get_time", r#"{"tz":"Europe/Paris"}"#)]
    );
    assert_eq!(result.content, "Checking.");

    // Every call undeclared: the dispatcher falls through, and the cleaner
    // drops the block instead of echoing DSML as content.
    let result = parse_tool_calls(
        &format!("Checking.\n{TWO_INVOKES}"),
        Some(&[make_tool("other")]),
    );
    assert!(!result.has_tool_calls());
    assert_eq!(result.content, "Checking.");
    assert!(!result.content.contains("DSML"));
}

#[test]
fn no_tools_output_drops_the_block_from_content() {
    // `clean_structural_tokens` is what the no-tools request path returns.
    for text in [
        format!("Answer.{TWO_INVOKES}"),
        format!("Answer.{DSML_BLOCK_OPEN}<｜DSML｜invoke name=\"x\">unterminated"),
    ] {
        let cleaned = clean_structural_tokens(&text);
        assert_eq!(cleaned, "Answer.", "{text:?}");
    }
}

#[test]
fn a_call_inside_a_reasoning_block_follows_the_3209_rules() {
    let tools = [make_tool("get_weather"), make_tool("get_time")];
    // Inside a reasoning block that closes later: reasoning, not a call.
    let quoted = format!("<think>I could write {TWO_INVOKES} but no.</think>The answer.");
    let result = parse_tool_calls(&quoted, Some(&tools));
    assert!(!result.has_tool_calls());
    assert_eq!(result.content, "The answer.");
    // After the reasoning closes: a call.
    let after = format!("<think>Need the weather.</think>\n\n{TWO_INVOKES}");
    let result = parse_tool_calls(&after, Some(&tools));
    assert_eq!(result.tool_calls.len(), 2);
    // A primed open block ended by the call (DeepSeek-V4's thinking prompt
    // ends in `<think>`): the tail call executes.
    let tail = format!("Need the weather.\n{TWO_INVOKES}");
    let result = parse_tool_calls_with_context(&tail, Some(&tools), true);
    assert_eq!(result.tool_calls.len(), 2);
}

#[test]
fn non_ascii_and_nested_arguments() {
    let text = block(&invoke(
        "search",
        &[
            ("q", Some("true"), "東京の天気 🌧"),
            (
                "filters",
                Some("false"),
                r#"{"days": [1, 2, 3], "unit": null, "k": {"v": "値"}}"#,
            ),
            ("names", Some("false"), r#"["Zoë", "Ł"]"#),
        ],
    ));
    let result = try_deepseek_v4(&text).unwrap();
    assert_eq!(
        result.tool_calls[0].arguments,
        r#"{"q":"東京の天気 🌧","filters":{"days":[1,2,3],"unit":null,"k":{"v":"値"}},"names":["Zoë","Ł"]}"#
    );
}

#[test]
fn bounds_cap_calls_parameters_and_argument_bytes() {
    // 130 invokes: the first DSML_MAX_CALLS are kept.
    let body: String = (0..130).map(|i| invoke(&format!("f{i}"), &[])).collect();
    let result = try_deepseek_v4(&block(&body)).unwrap();
    assert_eq!(result.tool_calls.len(), DSML_MAX_CALLS);
    assert_eq!(result.tool_calls[0].arguments, "{}");

    // 130 parameters: the first DSML_MAX_PARAMS_PER_CALL are kept.
    let params: Vec<(String, String)> =
        (0..130).map(|i| (format!("p{i}"), i.to_string())).collect();
    let refs: Vec<(&str, Option<&str>, &str)> = params
        .iter()
        .map(|(k, v)| (k.as_str(), Some("false"), v.as_str()))
        .collect();
    let result = try_deepseek_v4(&block(&invoke("f", &refs))).unwrap();
    let args: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&result.tool_calls[0].arguments).unwrap();
    assert_eq!(args.len(), DSML_MAX_PARAMS_PER_CALL);

    // Argument bytes past the cap stop the parameter scan.
    let big = "x".repeat(DSML_MAX_ARGUMENT_BYTES);
    let result = try_deepseek_v4(&block(&invoke(
        "f",
        &[
            ("small", Some("true"), "ok"),
            ("big", Some("true"), big.as_str()),
        ],
    )))
    .unwrap();
    assert_eq!(result.tool_calls[0].arguments, r#"{"small":"ok"}"#);

    // An over-long parameter name is skipped, not truncated.
    let long = "k".repeat(DSML_MAX_PARAM_NAME_BYTES + 1);
    let result = try_deepseek_v4(&block(&invoke(
        "f",
        &[(long.as_str(), Some("true"), "v"), ("k", Some("true"), "v")],
    )))
    .unwrap();
    assert_eq!(result.tool_calls[0].arguments, r#"{"k":"v"}"#);
}

/// Lesson 2 (time on large inputs). A scan that resumed after an opener whose
/// close tag is missing would search the rest of the text once per opener;
/// the parser stops there instead, because no later opener can close either.
/// `try_deepseek_v4` caps its input at `DSML_MAX_INPUT_BYTES`, so the scanners
/// are also driven directly on 8 MiB, where that rescan takes minutes.
#[test]
fn adversarial_output_parses_in_linear_time() {
    let budget = Duration::from_secs(5);
    let big = 8 << 20;
    let timed = |label: &str, run: &dyn Fn()| {
        let start = Instant::now();
        run();
        let elapsed = start.elapsed();
        assert!(elapsed < budget, "{label} took {elapsed:?}");
    };
    // Valid invoke headers, no close tag anywhere.
    let invoke = "<｜DSML｜invoke name=\"x\">";
    let unclosed_invokes = invoke.repeat(big / invoke.len());
    timed("unclosed invokes", &|| {
        let mut calls = Vec::new();
        parse_invokes(&unclosed_invokes, &mut calls, &mut Vec::new());
        assert!(calls.is_empty());
    });
    // Valid parameter headers, no parameter close anywhere.
    let param = "<｜DSML｜parameter name=\"x\" string=\"true\">v";
    let unclosed_params = param.repeat(big / param.len());
    timed("unclosed parameters", &|| {
        assert_eq!(
            parse_parameters(&unclosed_params),
            Ok(serde_json::Map::new())
        );
    });
    // Headers that read a name and then fail, back to back.
    let failing = "<｜DSML｜invoke name=\"x\"y".repeat(big / 25);
    timed("failing headers", &|| {
        let mut calls = Vec::new();
        parse_invokes(&failing, &mut calls, &mut Vec::new());
        assert!(calls.is_empty());
    });
    // Through the public entry points, at the input cap.
    let n = DSML_MAX_INPUT_BYTES / invoke.len();
    for text in [
        format!("{DSML_BLOCK_OPEN}{}", invoke.repeat(n)),
        format!(
            "{DSML_BLOCK_OPEN}<｜DSML｜invoke name=\"f\">{}</｜DSML｜invoke>",
            param.repeat(DSML_MAX_INPUT_BYTES / param.len() - 1)
        ),
        format!("{DSML_BLOCK_OPEN}{}", "<｜DSML｜invoke name=\"x".repeat(n)),
        DSML_BLOCK_OPEN.repeat(DSML_MAX_INPUT_BYTES / DSML_BLOCK_OPEN.len()),
    ] {
        timed("public entry points", &|| {
            let _ = try_deepseek_v4(&text);
            let _ = clean_structural_tokens(&text);
        });
    }
}

#[test]
fn format_names_and_default_inference() {
    for name in ["deepseek_v4", "deepseek-v4", "dsml", " DSML "] {
        assert_eq!(
            ToolCallFormat::from_str(name),
            Ok(ToolCallFormat::DeepSeekV4),
            "{name}"
        );
    }
    assert_eq!(ToolCallFormat::DeepSeekV4.as_str(), "deepseek_v4");
    assert_eq!(
        infer_default_tool_call_format(None, Some("deepseek_v4"), None),
        Some(ToolCallFormat::DeepSeekV4)
    );
    assert_eq!(
        infer_default_tool_call_format(None, Some("deepseek_v3"), None),
        None
    );
}

#[test]
fn header_matcher_reports_incomplete_until_decidable() {
    let check = |tail: &str, string_attr: bool| match_header(tail, 0, string_attr);
    for partial in [
        "",
        " ",
        " na",
        " name=\"",
        " name=\"x",
        " name=\"x\"",
        " name=\"x\" str",
        " name=\"x\" string=\"tr",
        " name=\"x\" string=\"true\" ",
    ] {
        assert_eq!(check(partial, true), Header::Incomplete, "{partial:?}");
    }
    assert_eq!(check("name=\"x\">", true), Header::NoMatch);
    assert_eq!(check(" name=\"\">", true), Header::NoMatch);
    assert_eq!(check(" name=\"x\" string=\"yes\">", true), Header::NoMatch);
    assert_eq!(
        check(" name=\"x\" string=\"true\">", false),
        Header::NoMatch
    );
    assert_eq!(
        check(" name=\"x\" string=\"false\" >v", true),
        Header::Match {
            name: "x".to_string(),
            string: Some(false),
            end: " name=\"x\" string=\"false\" >".len()
        }
    );
    // `\s` is Python's: an information separator counts as whitespace.
    assert!(matches!(
        check("\u{1f}name=\"x\">", true),
        Header::Match { .. }
    ));
}

/// `(case, block body, [(name, arguments)])` from mlx-vlm's
/// `parse_tool_call` (Blaizzy/mlx-vlm 25ead5d2), arguments as
/// `json.dumps(..., separators=(",", ":"), ensure_ascii=False)`.
const MLX_VLM_PARITY: &[(&str, &str, &[(&str, &str)])] = &[
    (
        "two_invokes",
        r####"
<｜DSML｜invoke name="get_weather">
<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>
<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="get_time">
<｜DSML｜parameter name="tz" string="true">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
"####,
        &[
            ("get_weather", r####"{"city":"Paris","days":3}"####),
            ("get_time", r####"{"tz":"Europe/Paris"}"####),
        ],
    ),
    (
        "string_true_verbatim",
        r####"<｜DSML｜invoke name="f"><｜DSML｜parameter name="s" string="true">  a\n"b"
  </｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("f", r####"{"s":"  a\\n\"b\"\n  "}"####)],
    ),
    (
        "string_false_raw_fallback",
        r####"<｜DSML｜invoke name="f"><｜DSML｜parameter name="s" string="false">not json</｜DSML｜parameter><｜DSML｜parameter name="t" string="false"> {"a": [1, 2.5, null]} </｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("f", r####"{"s":"not json","t":{"a":[1,2.5,null]}}"####)],
    ),
    (
        "missing_string_attribute",
        r####"<｜DSML｜invoke name="f"><｜DSML｜parameter name="n">42</｜DSML｜parameter><｜DSML｜parameter name="b">true</｜DSML｜parameter><｜DSML｜parameter name="w">word</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("f", r####"{"n":42,"b":true,"w":"word"}"####)],
    ),
    (
        "whitespace_tolerated",
        r####"<｜DSML｜invoke
	 name="f"  ><｜DSML｜parameter
 name="x"
 string="false"
 >7</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("f", r####"{"x":7}"####)],
    ),
    (
        "invoke_without_close_spans_into_next",
        r####"<｜DSML｜invoke name="a"><｜DSML｜parameter name="x" string="true">1</｜DSML｜parameter><｜DSML｜invoke name="b"><｜DSML｜parameter name="y" string="true">2</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("a", r####"{"x":"1","y":"2"}"####)],
    ),
    (
        "unclosed_parameter_is_skipped",
        r####"<｜DSML｜invoke name="f"><｜DSML｜parameter name="x" string="true">1</｜DSML｜invoke>"####,
        &[("f", r####"{}"####)],
    ),
    (
        "bad_headers_are_skipped",
        r####"<｜DSML｜invokename="nows"></｜DSML｜invoke><｜DSML｜invoke name=f></｜DSML｜invoke><｜DSML｜invoke name=""></｜DSML｜invoke><｜DSML｜invoke name="ok"><｜DSML｜parameter name="s" string="yes">1</｜DSML｜parameter><｜DSML｜parametername="t">2</｜DSML｜parameter><｜DSML｜parameter name="u" string="true">3</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("ok", r####"{"u":"3"}"####)],
    ),
    (
        "string_attribute_needs_whitespace",
        r####"<｜DSML｜invoke name="f"><｜DSML｜parameter name="x"string="true">1</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("f", r####"{}"####)],
    ),
    (
        "invoke_without_parameters",
        r####"<｜DSML｜invoke name="ping">

</｜DSML｜invoke>"####,
        &[("ping", r####"{}"####)],
    ),
    (
        "non_ascii_and_nested",
        r####"<｜DSML｜invoke name="search"><｜DSML｜parameter name="q" string="true">東京 🌧</｜DSML｜parameter><｜DSML｜parameter name="filters" string="false">{"days": [1, 2], "unit": null, "nested": {"k": "値"}}</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[(
            "search",
            r####"{"q":"東京 🌧","filters":{"days":[1,2],"unit":null,"nested":{"k":"値"}}}"####,
        )],
    ),
    (
        "name_with_angle_bracket",
        r####"<｜DSML｜invoke name="a>b"><｜DSML｜parameter name="k>1" string="true">v</｜DSML｜parameter></｜DSML｜invoke>"####,
        &[("a>b", r####"{"k>1":"v"}"####)],
    ),
];
