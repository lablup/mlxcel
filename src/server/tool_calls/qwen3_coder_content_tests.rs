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

//! Prose around Qwen3-Coder XML call blocks (#3951).
//!
//! The non-streamed parse keeps the text before, between and after real call
//! blocks, as the stream delivers it, and never leaks the block markup. The
//! stream/non-stream agreement itself is pinned in `stream_parity_tests`.

use super::formats::try_qwen3_coder;

const WRAPPED_F: &str =
    "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
const WRAPPED_G: &str = "<tool_call>\n<function=g>\n</function>\n</tool_call>";
const BARE_F: &str = "<function=f>\n<parameter=x>\n1\n</parameter>\n</function>";
const BARE_G: &str = "<function=g>\n</function>";

fn assert_no_markup(content: &str) {
    for marker in ["<tool_call>", "</tool_call>", "<function=", "</function>"] {
        assert!(!content.contains(marker), "{marker} leaked: {content:?}");
    }
}

#[test]
fn wrapped_blocks_keep_prose_before_between_and_after() {
    let text = format!("Checking.\n{WRAPPED_F}\nThen g.\n{WRAPPED_G}\nDone, see above.");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "Checking.\n\nThen g.\n\nDone, see above.");
    assert_no_markup(&r.content);
    let names: Vec<_> = r.tool_calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["f", "g"]);
    assert_eq!(r.tool_calls[0].arguments, r#"{"x":"1"}"#);
    assert!(r.errors.is_empty());
}

#[test]
fn bare_blocks_keep_prose_before_between_and_after() {
    let text = format!("Checking.\n{BARE_F}\nThen g.\n{BARE_G}\nDone, see above.");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "Checking.\n\nThen g.\n\nDone, see above.");
    assert_no_markup(&r.content);
    assert_eq!(r.tool_calls.len(), 2);
}

#[test]
fn prose_after_the_only_call_is_kept() {
    let text = format!("Checking.\n{WRAPPED_F}\nDone, see above.");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "Checking.\n\nDone, see above.");
    let r = try_qwen3_coder(&format!("{WRAPPED_F}\nDone."), None).unwrap();
    assert_eq!(r.content, "Done.");
}

#[test]
fn whitespace_only_gaps_contribute_nothing() {
    let text = format!("{WRAPPED_F}\n\n{WRAPPED_G}\n");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "");
    assert_eq!(r.tool_calls.len(), 2);
    let text = format!("A\n{BARE_F}\n  \n{BARE_G}\n\n");
    assert_eq!(try_qwen3_coder(&text, None).unwrap().content, "A");
}

#[test]
fn unterminated_last_call_still_consumes_the_rest() {
    let text =
        format!("Before.\n{WRAPPED_F}\nMiddle.\n<tool_call>\n<function=g>\n<parameter=y>\n2");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "Before.\n\nMiddle.");
    assert_eq!(r.tool_calls.len(), 2);
    assert_eq!(r.tool_calls[1].arguments, r#"{"y":"2"}"#);
}

#[test]
fn nameless_opener_between_calls_keeps_surrounding_prose() {
    let text = format!("A\n{BARE_F}\nB\n<function=>\nC\n{BARE_G}\nD");
    let r = try_qwen3_coder(&text, None).unwrap();
    let names: Vec<_> = r.tool_calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["f", "g"]);
    assert_eq!(r.errors, ["missing or incomplete function name"]);
    assert_eq!(r.content, "A\n\nB\n\nC\n\nD");
    // A name truncated at the end of the text is not prose either.
    let r = try_qwen3_coder(&format!("A\n{WRAPPED_F}\nB <function=read_fi"), None).unwrap();
    assert_eq!(r.content, "A\n\nB");
    assert_eq!(r.errors, ["missing or incomplete function name"]);
}

#[test]
fn a_stray_tool_call_close_is_dropped_from_prose() {
    // A `</tool_call>` outside any block is a delimiter the stream filter
    // drops, so it never reaches content, wherever it sits.
    let text = "<function=f>\n</function>\nok </tool_call>";
    let r = try_qwen3_coder(text, None).unwrap();
    assert_eq!(r.content, "ok");
    let text = format!("A </tool_call> B\n{WRAPPED_F}\nC </tool_call></tool_call> D");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "A  B\n\nC  D");
    assert_no_markup(&r.content);
    assert_eq!(r.tool_calls.len(), 1);
}

#[test]
fn a_tool_call_opened_after_the_last_call_stays_out_of_prose() {
    // A wrapper opened after the last call (a reply cut off before the
    // next `<function=`) runs to the end of the text, as on the stream.
    let text = format!("A\n{WRAPPED_F}\nB\n<tool_call>\n");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "A\n\nB");
    let text = format!("A\n{WRAPPED_F}\nB <tool_call> secret");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "A\n\nB");
    assert_no_markup(&r.content);
}

#[test]
fn a_wrapper_without_a_function_between_calls_is_not_prose() {
    // A closed `<tool_call>` holding no `<function=` is suppressed by the
    // stream; prose on both sides of it is kept.
    let text = format!("A\n{WRAPPED_F}\nB <tool_call>junk</tool_call> C\n{WRAPPED_G}\nD");
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "A\n\nB  C\n\nD");
    assert_no_markup(&r.content);
    assert_eq!(r.tool_calls.len(), 2);
}

#[test]
fn many_stray_wrapper_tags_scan_in_linear_time() {
    // Prose full of stray wrapper tags is scanned once.
    let noise = "</tool_call>x".repeat(200_000);
    let text = format!("{WRAPPED_F}\n{noise}");
    let started = std::time::Instant::now();
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content.len(), 200_000);
    assert!(started.elapsed() < std::time::Duration::from_secs(2));
}

#[test]
fn a_wrapped_block_runs_through_its_tool_call_close() {
    // A nameless opener inside a wrapper: its body, `</function>` and the
    // wrapper close are block markup, not prose.
    let text = format!(
        "A\n<tool_call>\n<function=>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>\nB\n{WRAPPED_G}\nC"
    );
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.content, "A\n\nB\n\nC");
    assert_no_markup(&r.content);
    assert_eq!(r.errors, ["missing or incomplete function name"]);
    assert_eq!(r.tool_calls.len(), 1);
    // Two functions in one wrapper, and text left after `</function>`
    // inside the wrapper, stay inside the block.
    let text =
        "A\n<tool_call>\n<function=f>\n</function>\n<function=g>\n</function>\n</tool_call>\nB";
    let r = try_qwen3_coder(text, None).unwrap();
    assert_eq!(r.content, "A\n\nB");
    assert_eq!(r.tool_calls.len(), 2);
    let text = "A\n<tool_call>\n<function=f>\n</function>\nnote\n</tool_call>\nB";
    let r = try_qwen3_coder(text, None).unwrap();
    assert_eq!(r.content, "A\n\nB");
    assert_eq!(r.tool_calls.len(), 1);
    // A wrapper that is never closed runs to the end of the text.
    let r = try_qwen3_coder("A\n<tool_call>\n<function=f>\n</function>\nB", None).unwrap();
    assert_eq!(r.content, "A");
}

#[test]
fn the_call_cap_keeps_the_prefix_and_the_parsed_calls() {
    use super::formats::QWEN3_CODER_MAX_CALLS;
    let text = format!("Intro.\n{}", BARE_G.repeat(QWEN3_CODER_MAX_CALLS + 5));
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.tool_calls.len(), QWEN3_CODER_MAX_CALLS);
    assert!(r.content.starts_with("Intro."), "{:?}", r.content);
    assert_no_markup(&r.content);
}

#[test]
fn prose_between_blocks_before_the_cap_is_kept_and_the_rest_dropped() {
    use super::formats::QWEN3_CODER_MAX_CALLS;
    let text = format!(
        "Intro.\n{}tail {BARE_G} dropped",
        format!("{BARE_G} x ").repeat(QWEN3_CODER_MAX_CALLS)
    );
    let r = try_qwen3_coder(&text, None).unwrap();
    assert_eq!(r.tool_calls.len(), QWEN3_CODER_MAX_CALLS);
    assert!(r.content.starts_with("Intro."), "{:?}", r.content);
    // The prose before the opener past the cap stays; that opener and
    // everything after it do not.
    assert!(
        r.content.ends_with("x tail"),
        "{:?}",
        &r.content[r.content.len() - 20..]
    );
    assert!(!r.content.contains("dropped"));
    assert_no_markup(&r.content);
}
