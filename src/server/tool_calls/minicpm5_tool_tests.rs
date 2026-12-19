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

use super::stream_filter::StreamFilter;
use super::{ToolCallFormat, infer_default_tool_call_format, parse_tool_calls};
use crate::server::types::request::{FunctionDefinition, Tool};
use serde_json::json;

fn tool(name: &str, properties: serde_json::Value) -> Tool {
    Tool {
        tool_type: "function".to_string(),
        function: FunctionDefinition {
            name: name.to_string(),
            description: None,
            parameters: Some(json!({
                "type": "object",
                "properties": properties
            })),
        },
    }
}

fn tools() -> Vec<Tool> {
    vec![
        tool(
            "get_weather",
            json!({
                "city": {"type": "string"},
                "days": {"type": "integer"}
            }),
        ),
        tool("ping", json!({})),
    ]
}

fn args(call: &super::ParsedToolCall) -> serde_json::Value {
    serde_json::from_str(&call.arguments).expect("arguments are JSON")
}

#[test]
fn format_name_round_trips() {
    assert_eq!(ToolCallFormat::MiniCPM5.as_str(), "minicpm5");
    assert_eq!(
        "minicpm5_moe".parse::<ToolCallFormat>(),
        Ok(ToolCallFormat::MiniCPM5)
    );
    assert_eq!(
        "minicpm5".parse::<ToolCallFormat>(),
        Ok(ToolCallFormat::MiniCPM5)
    );
    assert_eq!(
        "minicpm_5".parse::<ToolCallFormat>(),
        Ok(ToolCallFormat::MiniCPM5)
    );
    assert_eq!(
        "minicpm-5".parse::<ToolCallFormat>(),
        Ok(ToolCallFormat::MiniCPM5)
    );
}

#[test]
fn default_format_is_inferred_from_model_type_and_template() {
    assert_eq!(
        infer_default_tool_call_format(
            Some("openbmb/MiniCPM5-15B-A2.5B-MLX"),
            Some("minicpm5_moe"),
            None
        ),
        Some(ToolCallFormat::MiniCPM5)
    );
    let template = "Tool usage guidelines: <function name=\"function-name\"><param name=\"param-name\">param-value</param></function>";
    assert_eq!(
        infer_default_tool_call_format(None, None, Some(template)),
        Some(ToolCallFormat::MiniCPM5)
    );
    assert_eq!(
        infer_default_tool_call_format(None, None, Some("no tool markers here")),
        None
    );
}

#[test]
fn parses_params_with_schema_typing_and_prose() {
    let text = "Checking.\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"days\">3</param></function>\nDone.";
    let parsed = parse_tool_calls(text, Some(&tools()));
    assert_eq!(parsed.format, Some(ToolCallFormat::MiniCPM5));
    assert_eq!(parsed.content.trim(), "Checking.\n\nDone.");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"city": "Paris", "days": 3})
    );
}

#[test]
fn parses_multiple_calls_and_cdata_values() {
    let text = concat!(
        "Intel:\n",
        "<function name=\"get_weather\"><param name=\"city\"><![CDATA[San <Francisco> & co\nsecond line]]></param></function>",
        "<function name=\"ping\"></function>"
    );
    let parsed = parse_tool_calls(text, Some(&tools()));
    assert_eq!(parsed.format, Some(ToolCallFormat::MiniCPM5));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"city": "San <Francisco> & co\nsecond line"})
    );
    assert_eq!(parsed.tool_calls[1].name, "ping");
    assert_eq!(args(&parsed.tool_calls[1]), json!({}));
    assert!(!parsed.content.contains("<function"));
}

#[test]
fn issue_two_call_message_with_cdata_json_payload() {
    let text = concat!(
        "<function name=\"write_file\"><param name=\"path\">/tmp/a.txt</param>",
        "<param name=\"payload\"><![CDATA[{\"note\": \"a & b\"}]]></param></function>",
        "<function name=\"read_file\"><param name=\"path\">/tmp/a.txt</param></function>"
    );
    let parsed = parse_tool_calls(text, None);
    assert_eq!(parsed.format, Some(ToolCallFormat::MiniCPM5));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "write_file");
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"path": "/tmp/a.txt", "payload": {"note": "a & b"}})
    );
    assert_eq!(parsed.tool_calls[1].name, "read_file");
    assert_eq!(args(&parsed.tool_calls[1]), json!({"path": "/tmp/a.txt"}));

    // A stream feed of the same text emits neither MiniCPM5 tag in content.
    let mut filter = StreamFilter::new().with_bare_function_calls(Some(&[]));
    let mut content = String::new();
    for ch in text.chars() {
        let out = filter.feed(&ch.to_string());
        content.push_str(out.content.as_deref().unwrap_or(""));
    }
    let out = filter.flush();
    content.push_str(out.content.as_deref().unwrap_or(""));
    assert!(!content.contains("<function"), "{content:?}");
    assert!(!content.contains("</function>"), "{content:?}");
}

#[test]
fn decodes_xml_entities_and_keeps_cdata_literal() {
    let text = concat!(
        "<function name=\"get_weather\"><param name=\"city\">a &amp; b &lt;c&gt; &quot;d&quot; &apos;e&apos; &#65; &#x42;</param></function>",
        "<function name=\"ping\"></function>"
    );
    let parsed = parse_tool_calls(text, None);
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"city": "a & b <c> \"d\" 'e' A B"})
    );

    let cdata = "<function name=\"get_weather\"><param name=\"city\"><![CDATA[a &amp; b]]></param></function>";
    let parsed = parse_tool_calls(cdata, None);
    assert_eq!(args(&parsed.tool_calls[0]), json!({"city": "a &amp; b"}));
}

#[test]
fn python_literal_and_string_typing_follow_upstream() {
    let tools = vec![tool(
        "get_weather",
        json!({
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "payload": {"type": "object"},
            "choice": {"type": ["string", "null"]}
        }),
    )];
    let text = "<function name=\"get_weather\"><param name=\"city\"> null </param><param name=\"choice\">null</param><param name=\"payload\">{'a': 1}</param></function>";
    let parsed = parse_tool_calls(text, Some(&tools));
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"city": " null ", "choice": "null", "payload": {"a": 1}})
    );
}

#[test]
fn unterminated_call_consumes_the_rest_as_its_body() {
    // The closing tag may be cut off by a length limit; like the other XML
    // grammars, the parser takes the remaining body rather than dropping the
    // call or leaking markup into content.
    let text = "A\n<function name=\"ping\">";
    let parsed = parse_tool_calls(text, Some(&tools()));
    assert_eq!(parsed.content.trim(), "A");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "ping");
    assert_eq!(args(&parsed.tool_calls[0]), json!({}));
}

fn streamed(pieces: &[&str], tools: &[Tool]) -> (String, String) {
    let mut filter = StreamFilter::new().with_bare_function_calls(Some(tools));
    let mut content = String::new();
    let mut raw = String::new();
    for piece in pieces {
        raw.push_str(piece);
        let out = filter.feed(piece);
        content.push_str(out.content.as_deref().unwrap_or(""));
    }
    let out = filter.flush();
    content.push_str(out.content.as_deref().unwrap_or(""));
    let parsed = parse_tool_calls(&raw, Some(tools));
    (content, parsed.content)
}

#[test]
fn streamed_content_drops_call_markup_like_the_final_parse() {
    let text = "Checking.\n<function name=\"get_weather\"><param name=\"city\">Paris</param></function>\nDone.";
    let calls = tools();
    let (whole_stream, final_content) = streamed(&[text], &calls);
    assert_eq!(whole_stream.trim(), final_content.trim());
    assert!(!whole_stream.contains("<function"), "{whole_stream:?}");

    // Every single character as its own fragment must agree.
    let pieces: Vec<String> = text.chars().map(|c| c.to_string()).collect();
    let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let (char_stream, _) = streamed(&pieces, &calls);
    assert_eq!(char_stream.trim(), final_content.trim());
    assert!(!char_stream.contains("<function"), "{char_stream:?}");

    let parsed = parse_tool_calls(text, Some(&calls));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
}

#[test]
fn cdata_closing_tags_are_literal_across_stream_splits() {
    let text = r#"A<function name="get_weather"><param name="city"><![CDATA[x</param></function>private]]></param></function>B"#;
    let calls = tools();
    let parsed = parse_tool_calls(text, Some(&calls));
    assert_eq!(
        args(&parsed.tool_calls[0]),
        json!({"city":"x</param></function>private"})
    );
    assert_eq!(parsed.content, "AB");
    for i in 0..=text.len() {
        assert_eq!(
            streamed(&[&text[..i], &text[i..]], &calls).0,
            "AB",
            "split {i}"
        );
    }
}
