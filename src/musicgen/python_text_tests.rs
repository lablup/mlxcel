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

use super::{digit, finite_float, general_15, split_lines, strip};

fn fixture() -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ace_music_stages/text.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}

#[test]
fn lines_break_where_python_breaks_them() {
    assert_eq!(split_lines("a\r\nb\rc\n\nd\n"), ["a", "b", "c", "", "d"]);
    for ch in "\u{b}\u{c}\u{1c}\u{1d}\u{1e}\u{85}\u{2028}\u{2029}".chars() {
        assert_eq!(split_lines(&format!("a{ch}b{ch}")), ["a", "b"], "{ch:?}");
    }
    assert_eq!(split_lines("a\u{1f}b\tc"), ["a\u{1f}b\tc"]);
    assert!(split_lines("").is_empty());
    assert_eq!(split_lines("\n"), [""]);
}

#[test]
fn strip_takes_the_information_separators() {
    assert_eq!(strip("\u{1c}\u{1f} \u{3000}a b\u{85}\n"), "a b");
    assert_eq!(strip("\u{200b}a\u{feff}"), "\u{200b}a\u{feff}");
}

#[test]
fn digits_are_those_of_the_reference_python() {
    let zeros: Vec<u32> =
        serde_json::from_value(fixture()["decimal_zeros"].clone()).expect("zeros");
    let ours: Vec<u32> = (0..=0x0010_ffff)
        .filter_map(char::from_u32)
        .filter(|&ch| digit(ch) == Some(0))
        .map(u32::from)
        .collect();
    assert_eq!(ours, zeros);
    assert_eq!(digit('7'), Some(7));
    assert_eq!(digit(':'), None);
    assert_eq!(digit('/'), None);
    assert_eq!(digit('\0'), None);
}

#[test]
fn numbers_format_like_15g() {
    for case in fixture()["general_15"].as_array().expect("cases") {
        let value = case["value"].as_f64().expect("value");
        assert_eq!(general_15(value), case["text"].as_str().expect("text"));
    }
}

#[test]
fn floats_read_like_python_and_stay_finite() {
    assert_eq!(finite_float(" 1_0.5e1\n"), Some(105.0));
    assert_eq!(finite_float("\u{ff11}\u{0662}"), Some(12.0));
    for text in [
        "", "_1", "1_", "1__0", "1_.5", "inf", "nan", "1e999", "0x10", "1 2", ".", "1e", "--1",
    ] {
        assert_eq!(finite_float(text), None, "{text:?}");
    }
}
