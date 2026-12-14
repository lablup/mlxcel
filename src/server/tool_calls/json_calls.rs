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

//! JSON call values the final parsers read the way the incremental streamer
//! does (#4019): a call object cut off by the end of the reply, the complete
//! elements of a cut-off or malformed list, and whether a reply's leading
//! JSON value is a call attempt.
//!
//! The streamer starts a JSON-bodied call once its name has resolved and
//! its arguments are known to be an object: an object value that has
//! started, or a string value that closed and encodes an object. It sends
//! an object value as the raw bytes that arrive. A call object the reply
//! ends inside is therefore kept by the final parse when it has a complete
//! name and such arguments, with the arguments the streamer sent: the raw
//! text from the object's `{` through the end of the reply.
//!
//! Used by: tool_calls::formats, tool_calls::granite_native, tool_calls::incremental,
//! tool_calls::inkling

use std::borrow::Cow;

use super::json_scan::{
    ObjectStep, ObjectWalker, ValueKind, ValuePush, ValueScanner, object_members,
};
use super::types::ParsedToolCall;

/// Which member holds a call object's arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ArgsKey {
    /// `arguments` (Hermes, Mistral, Granite).
    Arguments,
    /// `parameters` or `arguments`, whichever comes first (Llama 3.x).
    Llama3,
}

impl ArgsKey {
    fn matches(self, key: &str) -> bool {
        match self {
            Self::Arguments => key == "arguments",
            Self::Llama3 => key == "arguments" || key == "parameters",
        }
    }
}

/// A call object's members, read by the rule both paths follow for a
/// repeated key: the first value wins (#4040). The streamer acts on the
/// first `name` and arguments it reads, which it cannot take back, while
/// `serde_json` keeps the last value.
///
/// The source text is walked once, when the object is built, for every key
/// a parser reads (#4044). Without source text, or when the walk does not
/// read it as an object, each member is the value `serde_json` kept.
pub(super) struct CallObject<'v, 'r> {
    value: &'v serde_json::Value,
    /// `(decoded key, raw value)` pairs in source order.
    members: Option<Vec<(Option<String>, &'r str)>>,
}

impl<'v, 'r> CallObject<'v, 'r> {
    /// `value` is the parsed object and `raw` its source text.
    pub(super) fn new(value: &'v serde_json::Value, raw: Option<&'r str>) -> Self {
        Self {
            value,
            members: raw.and_then(object_members),
        }
    }

    /// The raw text of the first member named `key`.
    pub(super) fn raw(&self, key: &str) -> Option<&'r str> {
        self.members
            .as_ref()?
            .iter()
            .find(|(k, _)| k.as_deref() == Some(key))
            .map(|&(_, raw)| raw)
    }

    /// The value of `key`: the first one in the source text.
    pub(super) fn member(&self, key: &str) -> Option<Cow<'v, serde_json::Value>> {
        let last = self.value.get(key)?;
        match self.raw(key) {
            Some(first) => serde_json::from_str(first).ok().map(Cow::Owned),
            None => Some(Cow::Borrowed(last)),
        }
    }

    /// The key that holds a Llama 3 call's arguments: `parameters` or
    /// `arguments`, whichever the source writes first, as the streamer and
    /// [`cut_off_call`] read it (#4040). Without source text, `parameters`
    /// when present.
    pub(super) fn llama3_args_key(&self) -> &'static str {
        let first = self.members.as_ref().and_then(|members| {
            members.iter().find_map(|(key, _)| match key.as_deref() {
                Some("parameters") => Some("parameters"),
                Some("arguments") => Some("arguments"),
                _ => None,
            })
        });
        first.unwrap_or(if self.value.get("parameters").is_some() {
            "parameters"
        } else {
            "arguments"
        })
    }

    /// The arguments string of the member `key` (#2396): a string value is
    /// unwrapped and must encode a JSON object; an object value keeps the
    /// model's raw text, so the streamed argument deltas, which are slices
    /// of that text, concatenate to exactly this string. Arrays, scalars and
    /// invalid JSON are rejected. The first value is read from its raw text
    /// without parsing it again.
    pub(super) fn arguments_text(&self, key: &str) -> Option<String> {
        let last = self.value.get(key)?;
        match self.raw(key) {
            // The source parsed as a whole, so the member's text is valid.
            Some(first) if first.starts_with('{') => Some(first.to_string()),
            Some(first) if first.starts_with('"') => serde_json::from_str::<String>(first)
                .ok()
                .filter(|text| is_argument_object(text)),
            Some(_) => None,
            None => value_arguments_text(last),
        }
    }
}

/// The arguments string of an argument value without source text: a string
/// is unwrapped and must encode an object, an object is serialized.
pub(super) fn value_arguments_text(value: &serde_json::Value) -> Option<String> {
    if let Some(text) = value.as_str() {
        return is_argument_object(text).then(|| text.to_string());
    }
    if !value.is_object() {
        return None;
    }
    serde_json::to_string(value).ok()
}

/// Whether `b` opens a value the list and region readers read.
pub(super) fn opens_value(b: u8) -> bool {
    b == b'[' || b == b'{'
}

/// Where the list or object starting at `bytes[0]` ends (exclusive), or
/// `None` when the bytes run out first.
pub(super) fn value_end(bytes: &[u8]) -> Option<usize> {
    let mut scanner = ValueScanner::start(*bytes.first()?);
    bytes
        .iter()
        .enumerate()
        .skip(1)
        .find(|&(_, &b)| scanner.push(b) == ValuePush::EndIncl)
        .map(|(i, _)| i + 1)
}

/// Whether `text` is a JSON object, the only arguments a call accepts.
pub(super) fn is_argument_object(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).is_ok_and(|v| v.is_object())
}

/// The elements of a list the streamer reads one after another.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ListParts<'a> {
    /// The raw text of every complete element, up to the first element that
    /// is cut off or is not followed by `,` or the closing `]`.
    pub(super) complete: Vec<&'a str>,
    /// The object element the text ends inside, through the end of the text.
    pub(super) cut: Option<&'a str>,
}

/// Split the list `body` (which starts with `[`) the way the streamer reads
/// it: complete elements by bracket matching, then the object element the
/// text ends inside, if any.
pub(super) fn list_parts(body: &str) -> ListParts<'_> {
    let bytes = body.as_bytes();
    let mut parts = ListParts::default();
    let mut i = 1;
    loop {
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        let Some(&b) = bytes.get(i) else {
            return parts;
        };
        if !opens_value(b) {
            return parts;
        }
        let Some(len) = value_end(&bytes[i..]) else {
            if b == b'{' {
                parts.cut = Some(&body[i..]);
            }
            return parts;
        };
        parts.complete.push(&body[i..i + len]);
        i += len;
        while bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        if bytes.get(i) != Some(&b',') {
            return parts;
        }
        i += 1;
    }
}

/// The member of a call object the scan is reading.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Member {
    Other,
    Name,
    Args,
}

/// The arguments of a cut-off call object.
enum Args {
    /// An object value from this byte, closed at the second one if it did.
    Object(usize, Option<usize>),
    /// A string value from this byte, still open.
    OpenString(usize),
    /// A string value that closed: its decoded text, or `None`.
    String(Option<String>),
    /// An array or scalar, which no parser accepts.
    Rejected,
}

/// The call the streamer has started for the call object `raw`, which the
/// reply ends inside (it starts with `{` and runs to the end of the text):
/// a complete, non-empty name, and object arguments as [`json_calls`]
/// describes them. `None` for an object that closes or is malformed, and for
/// one the streamer has not started.
///
/// [`json_calls`]: self
pub(super) fn cut_off_call(raw: &str, key: ArgsKey) -> Option<ParsedToolCall> {
    let bytes = raw.as_bytes();
    let mut walker = ObjectWalker::new();
    let mut member = Member::Other;
    let mut name_at = None;
    let mut name: Option<String> = None;
    let mut name_seen = false;
    let mut args: Option<Args> = None;
    let mut i = 0;
    while i < bytes.len() {
        let step = walker.push(bytes[i]);
        let end = match step {
            ObjectStep::Key => {
                member = match walker.key().as_deref() {
                    // A repeated key keeps its first value ([`CallObject`]).
                    Some("name") if !name_seen => Member::Name,
                    Some(k) if key.matches(k) && args.is_none() => Member::Args,
                    _ => Member::Other,
                };
                i += 1;
                continue;
            }
            ObjectStep::ValueStart(kind) => {
                match (member, kind) {
                    (Member::Name, ValueKind::String) => name_at = Some(i),
                    (Member::Name, _) => return None,
                    (Member::Args, ValueKind::Object) => args = Some(Args::Object(i, None)),
                    (Member::Args, ValueKind::String) => args = Some(Args::OpenString(i)),
                    (Member::Args, _) => args = Some(Args::Rejected),
                    _ => {}
                }
                i += 1;
                continue;
            }
            ObjectStep::ValueEnd => i + 1,
            ObjectStep::ValueEndBefore => i,
            ObjectStep::ObjectEnd | ObjectStep::Invalid => return None,
            ObjectStep::Skip | ObjectStep::ValueByte => {
                i += 1;
                continue;
            }
        };
        match member {
            Member::Name => {
                name_seen = true;
                name = Some(
                    name_at
                        .and_then(|at| serde_json::from_str::<String>(&raw[at..end]).ok())
                        .filter(|n| !n.trim().is_empty())?,
                );
            }
            Member::Args => {
                args = match args.take() {
                    Some(Args::Object(at, None)) => Some(Args::Object(at, Some(end))),
                    Some(Args::OpenString(at)) => Some(Args::String(
                        serde_json::from_str::<String>(&raw[at..end]).ok(),
                    )),
                    other => other,
                };
            }
            Member::Other => {}
        }
        member = Member::Other;
        if step == ObjectStep::ValueEnd {
            i += 1;
        }
    }
    let arguments = match args? {
        Args::Object(at, end) => raw[at..end.unwrap_or(raw.len())].to_string(),
        Args::String(Some(text)) if is_argument_object(&text) => text,
        _ => return None,
    };
    Some(ParsedToolCall {
        name: name?,
        arguments,
        id: None,
    })
}

/// What a scan of one call object's keys found.
struct CallKeys {
    /// A `name` key and an arguments key (`parameters` or `arguments`).
    both: bool,
    /// The object closed, or the text ended inside it, without a byte that
    /// breaks its structure.
    clean: bool,
}

fn call_keys(raw: &str) -> CallKeys {
    let mut walker = ObjectWalker::new();
    let (mut name, mut args) = (false, false);
    for &b in raw.as_bytes() {
        match walker.push(b) {
            ObjectStep::Key => match walker.key().as_deref() {
                Some("name") => name = true,
                Some("parameters" | "arguments") => args = true,
                _ => {}
            },
            ObjectStep::ObjectEnd => break,
            ObjectStep::Invalid => {
                return CallKeys {
                    both: name && args,
                    clean: false,
                };
            }
            _ => {}
        }
        if name && args {
            break;
        }
    }
    CallKeys {
        both: name && args,
        clean: true,
    }
}

/// Whether the reply `text` (trimmed) starts with a bare JSON call attempt:
/// an object, or a list of objects, one of which has a `name` key and an
/// arguments key before anything breaks the value's structure. This is when
/// the streamer reads the value as Llama 3 JSON to its end; any other
/// leading bracket is prose to it (#4019).
pub(super) fn leading_value_is_call(text: &str) -> bool {
    let bytes = text.as_bytes();
    match bytes.first() {
        Some(b'{') => {
            let end = value_end(bytes).unwrap_or(bytes.len());
            call_keys(&text[..end]).both
        }
        Some(b'[') => {
            let end = value_end(bytes).unwrap_or(bytes.len());
            let parts = list_parts(&text[..end]);
            for raw in parts.complete.into_iter().chain(parts.cut) {
                if !raw.starts_with('{') {
                    return false;
                }
                let keys = call_keys(raw);
                if keys.both {
                    return true;
                }
                if !keys.clean {
                    return false;
                }
            }
            false
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_off_object_keeps_the_streamed_arguments() {
        let call = cut_off_call(
            r#"{"name": "f", "arguments": {"city": "Pa"#,
            ArgsKey::Arguments,
        )
        .unwrap();
        assert_eq!(call.name, "f");
        assert_eq!(call.arguments, r#"{"city": "Pa"#);
        // Arguments before the name, then cut inside another member.
        let call = cut_off_call(
            r#"{"arguments": {"a": 1}, "name": "f", "x": "y"#,
            ArgsKey::Arguments,
        )
        .unwrap();
        assert_eq!(call.arguments, r#"{"a": 1}"#);
        // A string that closed and encodes an object.
        let call = cut_off_call(
            r#"{"name": "f", "arguments": "{\"a\": 1}", "#,
            ArgsKey::Arguments,
        )
        .unwrap();
        assert_eq!(call.arguments, r#"{"a": 1}"#);
    }

    #[test]
    fn a_cut_off_object_the_streamer_has_not_started_is_dropped() {
        for raw in [
            r#"{"name": "f"#,
            r#"{"name": "f", "#,
            r#"{"name": "f", "arguments": "{\"a"#,
            r#"{"name": "f", "arguments": "oops", "#,
            r#"{"name": "f", "arguments": 5, "#,
            r#"{"arguments": {"a": 1"#,
            r#"{"name": "", "arguments": {"#,
            r#"{"name": "f", "arguments": {}}"#,
        ] {
            assert_eq!(cut_off_call(raw, ArgsKey::Arguments), None, "{raw}");
        }
    }

    #[test]
    fn list_parts_split_complete_and_cut_elements() {
        let parts = list_parts(r#"[{"a": 1}, {"b": [2"#);
        assert_eq!(parts.complete, [r#"{"a": 1}"#]);
        assert_eq!(parts.cut, Some(r#"{"b": [2"#));
        let parts = list_parts(r#"[{"a": 1} x, {"b": 2}]"#);
        assert_eq!(parts.complete, [r#"{"a": 1}"#]);
        assert_eq!(parts.cut, None);
    }

    #[test]
    fn only_a_leading_value_with_call_keys_is_a_call() {
        assert!(leading_value_is_call(r#"{"name": "f", "parameters": {}}"#));
        assert!(leading_value_is_call(
            r#"[{"x": 1}, {"name": "f", "arguments""#
        ));
        assert!(!leading_value_is_call("[Note] text"));
        assert!(!leading_value_is_call(r#"{"name": "f"} and more"#));
        assert!(!leading_value_is_call("{note}"));
        assert!(!leading_value_is_call("plain"));
    }

    #[test]
    fn a_call_object_reads_the_first_value_of_a_repeated_key() {
        let raw = r#"{"name": "a", "arguments": {"x": 1}, "name": "b", "arguments": "{}"}"#;
        let value: serde_json::Value = serde_json::from_str(raw).unwrap();
        let call = CallObject::new(&value, Some(raw));
        assert_eq!(call.raw("name"), Some(r#""a""#));
        assert_eq!(call.member("name").unwrap().as_str(), Some("a"));
        assert_eq!(
            call.arguments_text("arguments").as_deref(),
            Some(r#"{"x": 1}"#)
        );
        // Without source text the value serde kept is used.
        let call = CallObject::new(&value, None);
        assert_eq!(call.raw("name"), None);
        assert_eq!(call.member("name").unwrap().as_str(), Some("b"));
        assert_eq!(call.arguments_text("arguments").as_deref(), Some("{}"));
        assert!(call.member("missing").is_none());
    }

    #[test]
    fn call_object_arguments_text_accepts_objects_and_object_strings_only() {
        let read = |raw: &str| {
            let value: serde_json::Value = serde_json::from_str(raw).unwrap();
            CallObject::new(&value, Some(raw)).arguments_text("arguments")
        };
        assert_eq!(
            read(r#"{"arguments": {"a":  1}}"#).as_deref(),
            Some(r#"{"a":  1}"#)
        );
        assert_eq!(
            read(r#"{"arguments": "{\"a\": 1}"}"#).as_deref(),
            Some(r#"{"a": 1}"#)
        );
        assert_eq!(read(r#"{"arguments": "text"}"#), None);
        assert_eq!(read(r#"{"arguments": [1]}"#), None);
        assert_eq!(read(r#"{"arguments": 3}"#), None);
        assert_eq!(read(r#"{"name": "f"}"#), None);
    }

    #[test]
    fn call_object_llama3_key_is_the_first_written() {
        let key = |raw: &str, source: bool| {
            let value: serde_json::Value = serde_json::from_str(raw).unwrap();
            CallObject::new(&value, source.then_some(raw)).llama3_args_key()
        };
        let both = r#"{"arguments": {}, "parameters": {}}"#;
        assert_eq!(key(both, true), "arguments");
        assert_eq!(key(both, false), "parameters");
        assert_eq!(key(r#"{"parameters": {}}"#, true), "parameters");
        assert_eq!(key(r#"{"name": "f"}"#, true), "arguments");
    }
}
