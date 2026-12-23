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

//! The DeepSeek-V3.2 `<｜DSML｜function_calls>` block on the streaming path
//! (#4123): the incremental call streamer and the stream filter's content.

use std::collections::BTreeMap;

use super::{IncrementalToolCallStreamer, ToolCallStreamEvent};
use crate::server::tool_calls::stream_filter::StreamFilter;
use crate::server::tool_calls::{ReplyFilterConfig, parse_tool_calls, parse_tool_reply};
use crate::server::types::request::{FunctionDefinition, Tool};

const V32: &str = "Let me check.\n\n<｜DSML｜function_calls>
<｜DSML｜invoke name=\"get_weather\">
<｜DSML｜parameter name=\"city\" string=\"true\">Pa\"ris\n</｜DSML｜parameter>
<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>
<｜DSML｜parameter name=\"opts\" string=\"false\">{\"units\": [1, 2]}</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name=\"get_time\">
<｜DSML｜parameter name=\"tz\" string=\"true\">Europe/Paris</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls>";

fn tools() -> Vec<Tool> {
    ["get_weather", "get_time"]
        .into_iter()
        .map(|name| Tool {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: name.to_string(),
                description: None,
                parameters: None,
            },
        })
        .collect()
}

/// Whole, per character, a few fixed widths, and every two-piece split at a
/// character boundary, which puts a boundary inside each marker and inside
/// the multi-byte `｜`'s neighbours.
fn chunkings(text: &str) -> Vec<Vec<&str>> {
    let bounds: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain([text.len()])
        .collect();
    let mut out = vec![vec![text]];
    for width in [1usize, 2, 3, 7, 13] {
        let mut pieces = Vec::new();
        let mut i = 0;
        while i + 1 < bounds.len() {
            let j = (i + width).min(bounds.len() - 1);
            pieces.push(&text[bounds[i]..bounds[j]]);
            i = j;
        }
        out.push(pieces);
    }
    for &split in &bounds[1..bounds.len() - 1] {
        out.push(vec![&text[..split], &text[split..]]);
    }
    out
}

/// `(name, arguments)` per streamed call index.
fn streamed_calls(pieces: &[&str], tools: &[Tool]) -> BTreeMap<usize, (String, String)> {
    let mut streamer = IncrementalToolCallStreamer::new(tools, None, false);
    let mut calls: BTreeMap<usize, (String, String)> = BTreeMap::new();
    for piece in pieces {
        for event in streamer.feed(piece) {
            match event {
                ToolCallStreamEvent::Start { index, name, .. } => {
                    assert!(calls.insert(index, (name, String::new())).is_none());
                }
                ToolCallStreamEvent::ArgsDelta { index, delta } => {
                    calls.get_mut(&index).expect("started").1.push_str(&delta);
                }
            }
        }
    }
    calls
}

fn final_calls(text: &str, tools: &[Tool]) -> BTreeMap<usize, (String, String)> {
    parse_tool_calls(text, Some(tools))
        .tool_calls
        .into_iter()
        .enumerate()
        .map(|(index, call)| (index, (call.name, call.arguments)))
        .collect()
}

#[test]
fn v32_calls_stream_like_the_final_parse_under_every_chunking() {
    let tools = tools();
    let expected = final_calls(V32, &tools);
    assert_eq!(
        expected[&0].1,
        r#"{"city":"Pa\"ris\n","days":3,"opts":{"units":[1,2]}}"#
    );
    assert_eq!(expected[&1].1, r#"{"tz":"Europe/Paris"}"#);
    for pieces in chunkings(V32) {
        assert_eq!(streamed_calls(&pieces, &tools), expected, "{pieces:?}");
    }
}

#[test]
fn an_unclosed_v32_block_streams_its_complete_invokes() {
    let tools = tools();
    let unclosed = V32
        .strip_suffix("</｜DSML｜function_calls>")
        .expect("fixture ends with the close");
    let expected = final_calls(unclosed, &tools);
    assert_eq!(expected.len(), 2);
    for pieces in chunkings(unclosed) {
        assert_eq!(streamed_calls(&pieces, &tools), expected, "{pieces:?}");
    }
}

#[test]
fn a_v4_close_does_not_end_a_v32_block_on_either_path() {
    let tools = tools();
    let text = "A<｜DSML｜function_calls></｜DSML｜tool_calls><｜DSML｜invoke name=\"get_time\"><｜DSML｜parameter name=\"tz\" string=\"true\">UTC</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>B";
    let expected = final_calls(text, &tools);
    assert_eq!(expected[&0], ("get_time".into(), r#"{"tz":"UTC"}"#.into()));
    for pieces in chunkings(text) {
        assert_eq!(streamed_calls(&pieces, &tools), expected, "{pieces:?}");
        assert_eq!(filtered_content(&pieces, &tools), "AB", "{pieces:?}");
    }
}

/// The `delta.content` a streaming client receives.
fn filtered_content(pieces: &[&str], tools: &[Tool]) -> String {
    let mut filter = StreamFilter::new().with_bare_function_calls(Some(tools));
    let mut content = String::new();
    for piece in pieces {
        content.push_str(filter.feed(piece).content.as_deref().unwrap_or(""));
    }
    content.push_str(filter.flush().content.as_deref().unwrap_or(""));
    content
}

#[test]
fn the_stream_filter_hides_the_v32_block_like_the_final_reply() {
    let tools = tools();
    let text = format!("{V32}\nDone.");
    let (parsed, _) = parse_tool_reply(&text, &ReplyFilterConfig::new(Some(&tools), false));
    assert_eq!(parsed.tool_calls.len(), 2);
    // The newline after the block stays, as it does after a V4 block.
    assert_eq!(parsed.content, "Let me check.\n\n\nDone.");
    for pieces in chunkings(&text) {
        assert_eq!(
            filtered_content(&pieces, &tools),
            parsed.content,
            "{pieces:?}"
        );
    }
}
