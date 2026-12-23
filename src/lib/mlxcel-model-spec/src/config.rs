// Copyright 2025-2026 Lablup Inc. and Jeongkyu Shin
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

//! Tolerant readers for Hugging Face `config.json` text.
//!
//! Python's `json` module writes the bare tokens `Infinity`, `-Infinity` and
//! `NaN`, which strict JSON (and `serde_json`) rejects; HF Mamba2 configs carry
//! `"time_step_limit": [0.0, Infinity]`. Two readers handle them, and they are
//! deliberately kept apart because they hand the caller different values:
//!
//! - [`parse_hf_config_json`] (the OpenXLA path, issue #3339) parses the text
//!   unchanged when it is strict JSON, and only on failure quotes the bare
//!   tokens into the strings `"Infinity"`, `"-Infinity"` and `"NaN"`. A reader
//!   that needs the value then sees a string, not a number, and
//!   [`parse_hf_config_json_tracked`] reports that quoting happened so such a
//!   reader can refuse the document instead of silently defaulting the field.
//! - [`sanitize_config_json`] (the MLX path) rewrites the text before any parse,
//!   replacing every occurrence (inside string literals too) with a finite
//!   number: `Infinity` becomes `1e38` and `NaN` becomes `0.0`. MLX model
//!   configs read such a field as an ordinary float.
//!
//! Merging them would change what one path reads for the same config (a string
//! versus `1e38`), so both stay, with their own tests.

/// Replace the bare `Infinity`, `-Infinity` and `NaN` tokens Python's `json`
/// writes (HF Mamba2 configs carry `"time_step_limit": [0.0, Infinity]`) with
/// strings, so `serde_json` accepts the document. Text inside string literals
/// is left alone. Returns `None` when there is nothing to replace.
pub(crate) fn quote_non_finite_json(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len() + 16);
    let mut in_string = false;
    let mut escaped = false;
    let mut changed = false;
    let mut rest = text;
    while let Some(ch) = rest.chars().next() {
        if in_string {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            rest = &rest[ch.len_utf8()..];
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            rest = &rest[1..];
            continue;
        }
        let token = ["-Infinity", "Infinity", "NaN"]
            .into_iter()
            .find(|token| rest.starts_with(token));
        if let Some(token) = token {
            out.push('"');
            out.push_str(token);
            out.push('"');
            rest = &rest[token.len()..];
            changed = true;
            continue;
        }
        out.push(ch);
        rest = &rest[ch.len_utf8()..];
    }
    changed.then_some(out)
}

/// Parse an HF `config.json` text. HF writes Python's bare `Infinity` into
/// some configs (Mamba2's `time_step_limit`), which strict JSON rejects; the
/// tokens are quoted only when the strict parse fails, so every other config is
/// parsed from its unchanged text.
///
/// # Errors
///
/// Returns the `serde_json` error text when the document is not JSON even
/// after quoting the non-finite tokens.
///
/// ```
/// use mlxcel_model_spec::config::parse_hf_config_json;
///
/// let value = parse_hf_config_json(r#"{"time_step_limit": [0.0, Infinity]}"#).unwrap();
/// assert_eq!(value["time_step_limit"][1], "Infinity");
/// ```
pub fn parse_hf_config_json(text: &str) -> Result<serde_json::Value, String> {
    parse_hf_config_json_tracked(text).map(|(value, _)| value)
}

/// [`parse_hf_config_json`], also reporting whether non-finite tokens had to
/// be quoted. A quoted token parses as a string, which an ordinary numeric
/// field reader treats as absent and replaces with its default, so a reader
/// that does not understand the quoted spelling must refuse such a document
/// instead of silently changing the value.
///
/// # Errors
///
/// As [`parse_hf_config_json`].
pub fn parse_hf_config_json_tracked(text: &str) -> Result<(serde_json::Value, bool), String> {
    match serde_json::from_str(text) {
        Ok(value) => Ok((value, false)),
        Err(error) => match quote_non_finite_json(text) {
            Some(quoted) => serde_json::from_str(&quoted)
                .map(|value| (value, true))
                .map_err(|error| error.to_string()),
            None => Err(error.to_string()),
        },
    }
}

/// Rewrite an HF `config.json` text so strict JSON accepts it, replacing the
/// non-standard tokens with finite numbers: `Infinity` (and therefore
/// `-Infinity`) becomes `1e38`/`-1e38`, `NaN` becomes `0.0`. The replacement is
/// textual and also applies inside string literals. This is the MLX loaders'
/// reader; see the module docs for how it differs from [`parse_hf_config_json`].
///
/// ```
/// use mlxcel_model_spec::config::sanitize_config_json;
///
/// assert_eq!(sanitize_config_json(r#"{"a": Infinity}"#), r#"{"a": 1e38}"#);
/// ```
#[must_use]
pub fn sanitize_config_json(config_str: &str) -> String {
    config_str
        .replace("Infinity", "1e38")
        .replace("-Infinity", "-1e38")
        .replace("NaN", "0.0")
}

/// [`sanitize_config_json`] for a caller that read the file as bytes. Bytes
/// that are not UTF-8 come back unchanged, so the parse that follows reports
/// them.
///
/// ```
/// use mlxcel_model_spec::config::sanitize_config_json_bytes;
///
/// assert_eq!(sanitize_config_json_bytes(br#"{"a": NaN}"#), br#"{"a": 0.0}"#);
/// ```
#[must_use]
pub fn sanitize_config_json_bytes(config: &[u8]) -> Vec<u8> {
    match std::str::from_utf8(config) {
        Ok(text) => sanitize_config_json(text).into_bytes(),
        Err(_) => config.to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_config_parser_accepts_bare_infinity() {
        let value = parse_hf_config_json(r#"{"time_step_limit": [0.0, Infinity], "n": 24}"#)
            .expect("bare Infinity parses");
        assert_eq!(value["n"], 24);
        assert_eq!(value["time_step_limit"][1], "Infinity");
        assert!(parse_hf_config_json("{not json").is_err());
    }

    #[test]
    fn tracked_parser_reports_whether_tokens_were_quoted() {
        let (plain, quoted) = parse_hf_config_json_tracked(r#"{"n": 1}"#).unwrap();
        assert_eq!(plain["n"], 1);
        assert!(!quoted);
        let (value, quoted) = parse_hf_config_json_tracked(r#"{"x": NaN}"#).unwrap();
        assert_eq!(value["x"], "NaN");
        assert!(quoted);
        assert!(parse_hf_config_json_tracked("{not json").is_err());
        assert!(parse_hf_config_json_tracked(r#"{"x": Infinity,"#).is_err());
    }

    #[test]
    fn quote_non_finite_json_leaves_strings_and_finite_text_alone() {
        assert_eq!(quote_non_finite_json(r#"{"a": [1, 2]}"#), None);
        assert_eq!(
            quote_non_finite_json(r#"{"a": "Infinity", "b": [-Infinity, NaN]}"#).as_deref(),
            Some(r#"{"a": "Infinity", "b": ["-Infinity", "NaN"]}"#)
        );
        assert_eq!(
            quote_non_finite_json(r#"{"k\"Infinity": Infinity}"#).as_deref(),
            Some(r#"{"k\"Infinity": "Infinity"}"#)
        );
    }

    #[test]
    fn sanitize_config_json_bytes_matches_the_text_form_and_keeps_invalid_utf8() {
        let text = r#"{"time_step_limit": [0.0, Infinity], "x": -Infinity}"#;
        assert_eq!(
            sanitize_config_json_bytes(text.as_bytes()),
            sanitize_config_json(text).into_bytes()
        );
        let invalid = [b'{', 0xff, b'}'];
        assert_eq!(sanitize_config_json_bytes(&invalid), invalid);
    }

    #[test]
    fn sanitize_config_json_replaces_non_standard_values() {
        let sanitized = sanitize_config_json("{\"a\": Infinity, \"b\": -Infinity, \"c\": NaN}");
        assert_eq!(sanitized, "{\"a\": 1e38, \"b\": -1e38, \"c\": 0.0}");
    }
}
