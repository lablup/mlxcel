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

//! The Python text rules that decide prompt bytes: which characters `strip`
//! and `\s` remove, where `splitlines` breaks, which digits `int`, `float` and
//! `\d` read, and how `format(value, ".15g")` writes a number. Rust's `trim`,
//! `lines` and `parse` differ in each.
//!
//! Used by: ACE-Music song stages

pub(crate) use crate::token_classification::spans::is_python_space as is_space;

/// `str.strip()`.
pub(crate) fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// Whether `str.splitlines()` breaks at `ch`.
pub(crate) fn is_line_break(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}'..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// `str.splitlines()`: no empty last line after a trailing break.
pub(crate) fn split_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(is_line_break) {
        lines.push(&rest[..at]);
        let after = &rest[at..];
        let width = if after.starts_with("\r\n") {
            2
        } else {
            after.chars().next().map_or(0, char::len_utf8)
        };
        rest = &after[width..];
    }
    if !rest.is_empty() {
        lines.push(rest);
    }
    lines
}

/// The zeros of Unicode's decimal digit runs; each is followed by 1 to 9.
/// Unicode 15.0, the version of the Python 3.12 the vectors come from.
#[rustfmt::skip]
const DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6,
    0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6, 0xe50, 0xed0,
    0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80,
    0x1a90, 0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900,
    0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10, 0x104a0, 0x10d30, 0x11066,
    0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650, 0x116c0,
    0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60,
    0x16ac0, 0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140,
    0x1e2f0, 0x1e4f0, 0x1e950, 0x1fbf0,
];

/// The value of a decimal digit in any script, as `int` reads it.
pub(crate) fn digit(ch: char) -> Option<u32> {
    let code = u32::from(ch);
    let run = DECIMAL_ZEROS.partition_point(|&zero| zero <= code);
    let value = code - DECIMAL_ZEROS.get(run.checked_sub(1)?)?;
    (value < 10).then_some(value)
}

/// `float(text)` for a finite result; `None` where Python raises or returns
/// an infinity or NaN.
pub(crate) fn finite_float(text: &str) -> Option<f64> {
    let mut number = String::with_capacity(text.len());
    let mut characters = strip(text).chars().peekable();
    while let Some(ch) = characters.next() {
        match ch {
            // Underscores may only stand between two digits.
            '_' => {
                let before = number
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_digit());
                let after = characters.peek().is_some_and(|&c| digit(c).is_some());
                if !(before && after) {
                    return None;
                }
            }
            '+' | '-' | '.' | 'e' | 'E' => number.push(ch),
            // Anything else is no number, "inf" and "nan" included.
            _ => number.push(char::from_digit(digit(ch)?, 10)?),
        }
    }
    number.parse().ok().filter(|value: &f64| value.is_finite())
}

/// `format(value, ".15g")` for a finite value of at least `1e-4` and below
/// `1e15`, which Python writes without an exponent.
pub(crate) fn general_15(value: f64) -> String {
    let scientific = format!("{value:.14e}");
    let exponent: i32 = scientific
        .rsplit_once('e')
        .and_then(|(_, exponent)| exponent.parse().ok())
        .unwrap_or(0);
    let decimals = usize::try_from(14 - exponent).unwrap_or(0);
    let fixed = format!("{value:.decimals$}");
    if decimals == 0 {
        return fixed;
    }
    fixed
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

#[cfg(test)]
#[path = "python_text_tests.rs"]
mod tests;
