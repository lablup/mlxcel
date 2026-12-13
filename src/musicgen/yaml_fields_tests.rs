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

//! What the callers' reference vectors do not show: spans, aliases, tags and
//! hostile input.

use super::{Scalar, parse};

fn text(source: &str, key: &str) -> Option<String> {
    let fields = parse(source).expect("a mapping");
    let field = fields.iter().find(|field| field.key == key).expect("key");
    field.value.as_ref().map(|value| value.text.clone())
}

#[test]
fn fields_keep_their_text_and_order() {
    let fields = parse("a: no\nb: 4/4\na: 'x'\nc: [1, {d: 2}]\nd:").expect("a mapping");
    let keys: Vec<&str> = fields.iter().map(|field| field.key.as_str()).collect();
    assert_eq!(keys, ["a", "b", "a", "c", "d"]);
    let values: Vec<Option<&str>> = fields
        .iter()
        .map(|field| field.value.as_ref().map(|value| value.text.as_str()))
        .collect();
    assert_eq!(
        values,
        [Some("no"), Some("4/4"), Some("x"), None, Some("~")]
    );
    assert!(fields[4].value.as_ref().expect("nothing").is_null());
    assert!(fields[0].value.as_ref().expect("plain").plain);
    assert!(!fields[2].value.as_ref().expect("quoted").plain);
}

#[test]
fn spans_are_the_bytes_of_the_value() {
    let source = "노래: \u{1f3b5} 말\nq: \"a\\n\"  # note\nb: &x 12\nc: *x\nd: [1, 2]\n";
    let fields = parse(source).expect("a mapping");
    let spans: Vec<&str> = fields
        .iter()
        .map(|field| &source[field.span.clone()])
        .collect();
    assert_eq!(spans[..2], ["\u{1f3b5} 말", "\"a\\n\""]);
    assert!(spans[2].ends_with("12"));
    assert_eq!(spans[3], "*x");
}

#[test]
fn aliases_give_scalars_and_never_expand() {
    assert_eq!(text("a: &x hi\nb: *x", "b").as_deref(), Some("hi"));
    assert_eq!(text("a: {k: &x deep}\nb: *x", "b").as_deref(), Some("deep"));
    assert_eq!(text("a: &x [1]\nb: *x", "b"), None);
    // Nine levels of nine aliases each: 9^9 nodes to a loader that expands.
    let mut bomb = "l0: &l0 [x, x, x, x, x, x, x, x, x]\n".to_string();
    for level in 1..10 {
        let previous = format!("*l{}", level - 1);
        let items = [previous.as_str(); 9].join(", ");
        bomb.push_str(&format!("l{level}: &l{level} [{items}]\n"));
    }
    assert_eq!(parse(&bomb).expect("a mapping").len(), 10);
}

#[test]
fn what_is_no_plain_mapping_is_refused() {
    let nested = |open: &str, times: usize| format!("a: {}", open.repeat(times));
    for source in [
        "",
        "just text",
        "- a: 1",
        "a: 1\n---\nb: 2",
        "[a, b]: 1",
        "? {a: 1}\n: 1",
        "a: *nowhere",
        "a: !local 1",
        "a: !!python/object:os.system x",
        "a: !!map x",
        "a: !!str [1]",
        "a: <<",
        "<<: {b: 1}",
        "a: 'open",
        "a: {b: 1",
        "a: \u{7}",
        "a: \"\\ud800\"",
        &nested("[", 100_000),
        &nested("{a: ", 100_000),
        &format!("a: {}{}", "[".repeat(200), "]".repeat(200)),
    ] {
        let shown: String = source.chars().take(40).collect();
        assert!(parse(source).is_err(), "{shown:?}");
    }
}

#[test]
fn an_error_does_not_repeat_a_value() {
    for source in [
        "a: secret\twords",
        "a: secret: words",
        "a: 'secret words",
        "a: \"secret \\q words\"",
        "a: {secret words",
        "secret words",
        "a: secret words\n b: x",
        "a: b\nsecret words\n",
        "? secret words\n- a",
    ] {
        let error = parse(source).expect_err(source);
        assert!(!error.contains("secret"), "{source:?}: {error}");
    }
}

#[test]
fn numbers_follow_yaml_when_plain_and_python_when_quoted() {
    let number = |text: &str, plain: bool| {
        Scalar {
            text: text.to_string(),
            plain,
        }
        .number()
    };
    assert_eq!(number("010", true), Some(8.0));
    assert_eq!(number("010", false), Some(10.0));
    assert_eq!(number("2:30", true), Some(150.0));
    assert_eq!(number("2:30", false), None);
    assert_eq!(number("-0x10", true), Some(-16.0));
    for text in [
        "", "-", "0x", "0b2", ":", "1:", "1::2", "1:2:", "9:99", ".inf", "1:2.x",
    ] {
        assert_eq!(number(text, true), None, "{text:?}");
    }
    assert_eq!(number(&"9".repeat(400), true), None);
    assert_eq!(number(&format!("0x{}", "f".repeat(400)), true), None);
}
