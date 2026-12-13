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

//! Reading ABC scores: the complete bars of one, and the plan values it
//! implies.
//!
//! Derived from `completed_abc_prefix` in ACE-Music's `acemusic/lm/stages.py`
//! and `score_metas` in `acemusic/options.py` (Apache License 2.0). See
//! `NOTICE`.

use std::sync::LazyLock;

use fancy_regex::Regex;

use crate::musicgen::python_text::finite_float;

fn pattern(text: &str) -> Regex {
    // Python's `\s` also matches the information separators.
    Regex::new(&text.replace(r"\s", r"[\s\x1c-\x1f]")).expect("a valid pattern")
}

static HEADER_END: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?m)^K:[^\n]*\n"));
/// Comments, information fields and quoted chord names, which may hold bar
/// characters.
static NOT_MUSIC: LazyLock<Regex> =
    LazyLock::new(|| pattern(r#"(?m)^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*"#));
static BAR_LINE: LazyLock<Regex> = LazyLock::new(|| pattern(r"\|(?:\||\]|:)?|:\|"));

static KEY: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?m)^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$"));
static METRE: LazyLock<Regex> = LazyLock::new(|| pattern(r"(?m)^M:\s*(\d+)/(\d+)\s*$"));
static TEMPO: LazyLock<Regex> =
    LazyLock::new(|| pattern(r"(?m)^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$"));

/// `text` through its last complete bar, or `None` without a `K:` header or a
/// bar that holds a note or a rest.
pub(super) fn complete_bars(text: &str) -> Option<&str> {
    let header = HEADER_END.find(text).ok()??;
    let body = &text[header.end()..];
    // Blanked byte for byte, so positions stay those of `body`.
    let mut music = body.to_string();
    for found in NOT_MUSIC.find_iter(body).filter_map(Result::ok) {
        music.replace_range(found.range(), &" ".repeat(found.range().len()));
    }
    let end = BAR_LINE
        .find_iter(&music)
        .filter_map(Result::ok)
        .last()?
        .end();
    music[..end]
        .contains(|c| matches!(c, 'A'..='G' | 'a'..='g' | 'z' | 'Z'))
        .then(|| &text[..header.end() + end])
}

/// The plan values a score's header gives, spelled as the plan spells them. A
/// header the plan has no spelling for is left out.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ScoreValues {
    /// Quarter notes per minute; infinite or NaN for a header without a usable
    /// tempo, such as `Q:1/0=100`.
    pub bpm: Option<f64>,
    pub key_scale: Option<String>,
    pub time_signature: Option<String>,
}

impl ScoreValues {
    pub(super) fn read(score: &str) -> Self {
        let find = |pattern: &Regex| pattern.captures(score).ok().flatten();
        Self {
            bpm: find(&TEMPO).map(|found| {
                let number = |group| finite_float(&found[group]).unwrap_or(f64::INFINITY);
                let bpm = number(3) * 4.0 * number(1) / number(2);
                if bpm.fract() == 0.0 {
                    bpm
                } else {
                    format!("{bpm:.1}").parse().unwrap_or(f64::NAN)
                }
            }),
            key_scale: find(&KEY).map(|found| {
                let minor = matches!(
                    found.get(3).map(|mode| mode.as_str()),
                    Some("m" | "min" | "minor")
                );
                format!(
                    "{}{} {}",
                    &found[1],
                    found[2].replace('b', "\u{266d}"),
                    if minor { "minor" } else { "major" }
                )
            }),
            time_signature: find(&METRE).map(|found| found[1].to_string()),
        }
    }
}
