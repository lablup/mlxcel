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

//! The top-level fields of a YAML mapping as text, with their source spans.
//!
//! For YAML a language model wrote: a field reads as it was written, so a bare
//! `no` stays `no`, and a span lets a caller replace one value and keep the
//! rest. Aliases are followed to scalars only and collections are skipped, so
//! nothing expands. What PyYAML's `safe_load` refuses is refused here, except a
//! tab before or after a plain value and an anchor name used twice. The line
//! breaks only YAML 1.1 has (U+0085, U+2028, U+2029) are refused everywhere,
//! because a YAML 1.2 parser would read them as text.
//!
//! An error may reach a log, so it does not repeat a value.
//!
//! Used by: ACE-Music song stages

use std::collections::HashMap;
use std::ops::Range;

use granit_parser::{Event, Parser, ScalarStyle, Tag};

use super::python_text::{digit, finite_float};

/// Deepest nesting read. Values below the first level are skipped anyway.
const MAX_DEPTH: usize = 100;

/// A scalar after YAML's escapes and line folding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Scalar {
    pub text: String,
    /// Written without quotes, so that `null` and numbers mean themselves.
    pub plain: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Field {
    pub key: String,
    /// `None` for a sequence or a mapping.
    pub value: Option<Scalar>,
    /// The bytes of the value in the source.
    pub span: Range<usize>,
}

/// The fields of `text` in order, duplicates included.
///
/// # Errors
///
/// When `text` is not one YAML document holding a mapping with scalar keys.
pub(crate) fn parse(text: &str) -> Result<Vec<Field>, String> {
    if let Some(ch) = text.chars().find(|&ch| !is_printable(ch)) {
        return Err(format!("the character {ch:?} is not allowed in YAML"));
    }
    let options = granit_parser::options! {
        bom_inside_document_as_content: true,
        block_scalar_eof_without_line_feed: true,
        emit_comments: false,
        flow_nesting_limit: MAX_DEPTH,
        block_nesting_limit: MAX_DEPTH,
    };
    let mut reader = Reader::default();
    for event in Parser::new_from_str_with_options(text, options) {
        let (event, span) = event.map_err(|error| error.to_string())?;
        let span = match (span.start.byte_offset(), span.end.byte_offset()) {
            (Some(start), Some(end)) if start <= end => start..end,
            _ => return Err("the YAML parser lost its position".to_string()),
        };
        reader.read(event, span)?;
    }
    if reader.documents != 1 {
        return Err("not a YAML mapping".to_string());
    }
    Ok(reader.fields)
}

#[derive(Default)]
struct Reader {
    documents: usize,
    /// Open collections, the root mapping included.
    depth: usize,
    /// The root key read last, until its value arrives.
    key: Option<String>,
    /// Anchored scalars by anchor id; an anchor not here names a collection.
    anchors: HashMap<usize, Scalar>,
    fields: Vec<Field>,
}

impl Reader {
    fn read(&mut self, event: Event<'_>, span: Range<usize>) -> Result<(), String> {
        match event {
            Event::DocumentStart { .. } => {
                self.documents += 1;
                if self.documents > 1 {
                    return Err("more than one YAML document".to_string());
                }
            }
            Event::Scalar {
                value,
                style,
                anchor_id,
                tag,
                ..
            } => {
                let scalar = scalar(value.into_owned(), style, tag.as_deref())?;
                if anchor_id != 0 {
                    self.anchors.insert(anchor_id, scalar.clone());
                }
                self.node(Some(scalar), span)?;
            }
            Event::Alias { anchor_id, .. } => {
                let scalar = self.anchors.get(&anchor_id).cloned();
                self.node(scalar, span)?;
            }
            Event::SequenceStart { tag, .. } => {
                check_collection_tag(tag.as_deref(), "seq")?;
                self.node(None, span)?;
                self.depth += 1;
            }
            Event::MappingStart { tag, .. } => {
                check_collection_tag(tag.as_deref(), "map")?;
                if self.depth > 0 {
                    self.node(None, span)?;
                }
                self.depth += 1;
            }
            Event::SequenceEnd { .. } | Event::MappingEnd { .. } => {
                self.depth = self.depth.saturating_sub(1);
            }
            _ => {}
        }
        Ok(())
    }

    /// A node in the order the events come: at the first level keys and
    /// values alternate, deeper ones are skipped.
    fn node(&mut self, value: Option<Scalar>, span: Range<usize>) -> Result<(), String> {
        match self.depth {
            0 => return Err("not a YAML mapping".to_string()),
            1 => {}
            _ => return Ok(()),
        }
        match self.key.take() {
            Some(key) => self.fields.push(Field { key, value, span }),
            None => {
                let key = value.ok_or("a YAML key is not a scalar")?;
                self.key = Some(key.text);
            }
        }
        Ok(())
    }
}

fn scalar(text: String, style: ScalarStyle, tag: Option<&Tag>) -> Result<Scalar, String> {
    let mut plain = matches!(style, ScalarStyle::Plain { .. });
    match tag.map(core_suffix).transpose()? {
        None => {
            // YAML 1.1's merge key and default value, which need a mapping.
            if plain && matches!(text.as_str(), "<<" | "=") {
                return Err(format!("{text:?} has no value here"));
            }
            if plain && text.contains('\t') {
                return Err("a value with a tab needs quotes".to_string());
            }
        }
        Some("str") => plain = false,
        Some("int" | "float" | "bool" | "null") => plain = true,
        Some(other) => return Err(format!("a scalar cannot be a YAML {other:?}")),
    }
    Ok(Scalar { text, plain })
}

fn check_collection_tag(tag: Option<&Tag>, kind: &str) -> Result<(), String> {
    match tag.map(core_suffix).transpose()? {
        Some(suffix) if suffix != kind => Err(format!("a collection cannot be a YAML {suffix:?}")),
        _ => Ok(()),
    }
}

/// What follows `!!` in a tag; `safe_load` constructs no other tag.
fn core_suffix(tag: &Tag) -> Result<&str, String> {
    tag.core_suffix()
        .ok_or_else(|| format!("the YAML tag {tag} is not allowed"))
}

/// The characters PyYAML's reader accepts, without YAML 1.1's extra line
/// breaks.
fn is_printable(ch: char) -> bool {
    matches!(
        ch,
        '\t' | '\n' | '\r' | ' '..='~' | '\u{a0}'..='\u{2027}' | '\u{202a}'..='\u{d7ff}'
            | '\u{e000}'..='\u{fffd}' | '\u{10000}'..
    )
}

impl Scalar {
    /// Whether the value is YAML's null: nothing, `~` or a bare `null`.
    pub(crate) fn is_null(&self) -> bool {
        self.plain && matches!(self.text.as_str(), "" | "~" | "null" | "Null" | "NULL")
    }

    /// The finite number this value is: the YAML 1.1 forms of a plain scalar
    /// (`0x3C`, `010`, `2:30`), else the text as Python's `float` reads it.
    pub(crate) fn number(&self) -> Option<f64> {
        if self.plain
            && let Some(number) = yaml_number(&self.text)
        {
            return number.is_finite().then_some(number);
        }
        finite_float(&self.text)
    }
}

/// The forms `float` does not read, or reads as another number.
fn yaml_number(text: &str) -> Option<f64> {
    let (sign, unsigned) = match text.as_bytes().first()? {
        b'-' => (-1.0, &text[1..]),
        b'+' => (1.0, &text[1..]),
        _ => (1.0, text),
    };
    if !unsigned.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        return None;
    }
    let digits = |text: &str, radix: u32| -> Option<f64> {
        let mut value = 0.0;
        let mut any = false;
        for ch in text.chars().filter(|&ch| ch != '_') {
            value = value * f64::from(radix) + f64::from(ch.to_digit(radix)?);
            any = true;
        }
        any.then_some(value)
    };
    let magnitude = if let Some(hex) = unsigned.strip_prefix("0x") {
        digits(hex, 16)?
    } else if let Some(binary) = unsigned.strip_prefix("0b") {
        digits(binary, 2)?
    } else if unsigned.contains(':') {
        sexagesimal(unsigned)?
    } else if unsigned.len() > 1
        && unsigned.starts_with('0')
        && unsigned.chars().all(|ch| matches!(ch, '0'..='7' | '_'))
    {
        digits(unsigned, 8)?
    } else if unsigned.chars().next().and_then(digit).is_some() {
        // Decimal, where YAML allows more underscores than Python does.
        let plain = unsigned.replace('_', "");
        if plain.len() == unsigned.len() {
            return None;
        }
        finite_float(&plain)?
    } else {
        return None;
    };
    Some(sign * magnitude)
}

/// `h:mm:ss` with an optional fraction: base 60, parts after the first below
/// 60, and no leading zero unless there is a fraction.
fn sexagesimal(text: &str) -> Option<f64> {
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (text, None),
    };
    let number = |text: &str| -> Option<f64> {
        let plain = text.replace('_', "");
        plain
            .bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| plain.parse().ok())
            .flatten()
    };
    let (first, rest) = whole.split_once(':')?;
    if first.starts_with('0') && fraction.is_none() {
        return None;
    }
    let mut value = number(first)?;
    for part in rest.split(':') {
        if part.is_empty() || part.len() > 2 || part.contains('_') {
            return None;
        }
        value = value * 60.0 + number(part).filter(|&part| part < 60.0)?;
    }
    match fraction {
        None | Some("") => Some(value),
        Some(fraction) => Some(value + finite_float(&format!("0.{}", fraction.replace('_', "")))?),
    }
}

#[cfg(test)]
#[path = "yaml_fields_tests.rs"]
mod tests;
