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

//! d1-omni prompts, ported from mlx-vlm's `mlx_vlm/models/d1_omni/prompt.py`:
//!
//! ```text
//! <bos> <state> state <q> instructions <opt> <mask> option_0 </opt> ... <decide>
//! ```
//!
//! The head scores the hidden state at every `<|mask|>`. Any `<|name|>` in
//! caller text is rewritten to `<¦name¦>` before encoding, so a state can
//! never forge a delimiter.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde_json::{Map, Value};

use crate::decision::laya_sequence::{python_dumps, render_criterion, type_token};
use crate::decision::validate::python_repr;
use crate::decision::{DecisionError, Question, QuestionKind};

/// Tokens each option gets before the budget caps it (`per_option`).
const PER_OPTION: usize = 24;

/// The bool option texts when no description is given.
const BOOL_FALSE: &str = "no, the statement does not hold";
const BOOL_TRUE: &str = "yes, the statement holds";

/// The message upstream raises when a marker falls past `max_len`.
pub(crate) const OPTIONS_DO_NOT_FIT: &str = "the options do not fit in the context";

fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

/// What the rows of a request follow, which decides how options render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Prefix {
    /// No media: the trained text prompt.
    Text,
    /// Images: a bool without criteria reads `false: no` / `true: yes`.
    Images,
    /// Audio: choices are `option_000: ...` and a bool is always
    /// `false: no` / `true: yes`.
    Audio,
}

/// `escape`: `<|name|>` (ASCII letters, digits, `_`) becomes `<¦name¦>`.
pub(crate) fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<|") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let name_len = after
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if name_len > 0 && after[name_len..].starts_with("|>") {
            out.push_str("<¦");
            out.push_str(&after[..name_len]);
            out.push_str("¦>");
            rest = &after[name_len + 2..];
        } else {
            out.push_str("<|");
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

/// `serialize`: a string state as is, anything else as
/// `json.dumps(state, ensure_ascii=False)`.
pub(crate) fn serialize_state(state: &Value) -> String {
    match state {
        Value::String(text) => text.clone(),
        other => python_dumps(other, false),
    }
}

/// `str(spec["instructions"])`: a string as is, anything else in Python's
/// `repr` form (JSON text for arrays and objects).
pub(crate) fn instruction_text(question: &Question) -> Result<String, DecisionError> {
    match question.raw.get("instructions") {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(other) => Ok(python_repr(other)),
        None => Err(invalid("a question needs `instructions`")),
    }
}

/// `value is None or value == ""`.
fn is_blank(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        Some(_) => false,
    }
}

/// The checks `as_question` adds to the shared validation: `instructions`
/// present, a score of 2 to 10 levels, bool criteria keyed `true` / `false`
/// (or `yes` / `no`) at most once each.
pub(crate) fn check_question(question: &Question) -> Result<(), DecisionError> {
    instruction_text(question)?;
    match question.kind {
        QuestionKind::Score if !(2..=10).contains(&question.levels().len()) => Err(invalid(
            "a score needs criteria: a list of 2 to 10 level descriptions, lowest first",
        )),
        QuestionKind::Bool => match question.raw.get("criteria") {
            Some(Value::Object(map)) if !map.is_empty() => check_bool_keys(map),
            _ => Ok(()),
        },
        _ => Ok(()),
    }
}

fn check_bool_keys(map: &Map<String, Value>) -> Result<(), DecisionError> {
    let named: Vec<&str> = map
        .keys()
        .map(|key| match key.as_str() {
            "yes" => "true",
            "no" => "false",
            other => other,
        })
        .collect();
    let mut unique = named.clone();
    unique.sort_unstable();
    unique.dedup();
    let known = named.iter().all(|key| matches!(*key, "true" | "false"));
    if known && unique.len() == named.len() {
        return Ok(());
    }
    let mut keys: Vec<String> = map
        .keys()
        .map(|key| python_repr(&Value::String(key.clone())))
        .collect();
    keys.sort();
    Err(invalid(format!(
        "bool criteria describe \"true\" and \"false\" (or \"yes\" and \"no\"), got keys {}",
        keys.join(", ")
    )))
}

/// `crit.get(name, crit.get(alias))`.
fn bool_text<'a>(criteria: &'a Map<String, Value>, name: &str, alias: &str) -> Option<&'a Value> {
    criteria.get(name).or_else(|| criteria.get(alias))
}

/// `render_options`: the option texts in the model's order (a bool is
/// `[false, true]`).
pub(crate) fn render_options(question: &Question, prefix: Prefix) -> Vec<String> {
    let criteria = question
        .raw
        .get("criteria")
        .filter(|value| !value.is_null());
    match question.kind {
        QuestionKind::Score => question
            .raw
            .get("criteria")
            .and_then(Value::as_array)
            .map(|levels| {
                levels
                    .iter()
                    .enumerate()
                    .map(|(index, level)| format!("level {index}: {}", render_criterion(level)))
                    .collect()
            })
            .unwrap_or_default(),
        QuestionKind::Bool => {
            if prefix == Prefix::Audio {
                return vec!["false: no".to_string(), "true: yes".to_string()];
            }
            // `criteria or noul_default or {}`: an empty map is falsy.
            let given = criteria
                .and_then(Value::as_object)
                .filter(|map| !map.is_empty());
            let yes_no: Map<String, Value> = [("false", "no"), ("true", "yes")]
                .into_iter()
                .map(|(key, text)| (key.to_string(), Value::String(text.to_string())))
                .collect();
            let empty = Map::new();
            let crit = match (given, prefix) {
                (Some(map), _) => map,
                (None, Prefix::Images) => &yes_no,
                (None, _) => &empty,
            };
            [("false", "no", BOOL_FALSE), ("true", "yes", BOOL_TRUE)]
                .into_iter()
                .map(
                    |(name, alias, default)| match bool_text(crit, name, alias) {
                        value if !is_blank(value) => {
                            format!(
                                "{name}: {}",
                                render_criterion(value.unwrap_or(&Value::Null))
                            )
                        }
                        _ => format!("{name}: {default}"),
                    },
                )
                .collect()
        }
        _ => {
            let pairs: Vec<(String, Option<&Value>)> = match criteria {
                Some(Value::Object(map)) => map.iter().map(|(k, v)| (k.clone(), Some(v))).collect(),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|item| (item.as_str().unwrap_or_default().to_string(), None))
                    .collect(),
                _ => Vec::new(),
            };
            pairs
                .into_iter()
                .enumerate()
                .map(|(index, (label, value))| {
                    let described = (!is_blank(value)).then(|| value).flatten();
                    match (prefix, described) {
                        (Prefix::Audio, Some(value)) => {
                            format!("option_{index:03}: {}", render_criterion(value))
                        }
                        (Prefix::Audio, None) => format!("option_{index:03}: {label}"),
                        (_, Some(value)) => format!("{label}: {}", render_criterion(value)),
                        (_, None) => label,
                    }
                })
                .collect()
        }
    }
}

/// The option count of a question (2 for a bool).
pub(crate) fn option_count(question: &Question) -> usize {
    match question.kind {
        QuestionKind::Bool => 2,
        QuestionKind::Score => question.levels().len(),
        _ => question.labels().len(),
    }
}

/// `temperature_key`: `"{type}:{bucket}"`, the type as upstream names it
/// (`noul` for a bool).
pub(crate) fn temperature_key(question: &Question) -> String {
    format!(
        "{}:{}",
        type_token(question.kind),
        crate::decision::marker_head::option_bucket(option_count(question))
    )
}

/// The tokenizer and the reserved delimiters a row is framed with.
pub(crate) struct D1OmniTokenizer {
    tokenizer: tokenizers::Tokenizer,
    pub(crate) bos: u32,
    pub(crate) state: u32,
    pub(crate) question: u32,
    pub(crate) option: u32,
    pub(crate) option_end: u32,
    pub(crate) decide: u32,
    pub(crate) marker: u32,
}

impl D1OmniTokenizer {
    /// Load `tokenizer.json`; the BOS token's text comes from
    /// `tokenizer_config.json` (`<|startoftext|>` when it names none).
    pub(crate) fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let mut tokenizer = tokenizers::Tokenizer::from_file(&path)
            .map_err(|error| anyhow!("{error}"))
            .with_context(|| format!("loading {}", path.display()))?;
        tokenizer
            .with_truncation(None)
            .map_err(|error| anyhow!("{error}"))?;
        tokenizer.with_padding(None);
        let config_path = model_dir.join("tokenizer_config.json");
        let bos_text = std::fs::read_to_string(&config_path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|config| {
                let bos = config.get("bos_token")?;
                bos.as_str()
                    .or_else(|| bos.get("content")?.as_str())
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "<|startoftext|>".to_string());
        let id = |text: &str| {
            tokenizer
                .token_to_id(text)
                .with_context(|| format!("the d1-omni tokenizer has no `{text}` token"))
        };
        Ok(Self {
            bos: id(&bos_text)?,
            state: id("<|reserved_7|>")?,
            question: id("<|reserved_8|>")?,
            option: id("<|reserved_9|>")?,
            option_end: id("<|reserved_10|>")?,
            decide: id("<|reserved_11|>")?,
            marker: id("<|mask|>")?,
            tokenizer,
        })
    }

    /// `tok(escape(text), add_special_tokens=False)["input_ids"]`.
    pub(crate) fn encode(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        self.tokenizer
            .encode(escape(text), false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| DecisionError::Internal(format!("d1-omni tokenizer: {error}")))
    }
}

/// `encode`: one question's ids over an encoded state, and the position of
/// each option marker. `state` is `enc(serialize(state))`, encoded once per
/// request; each row keeps the `room` it has left.
pub(crate) fn encode_row(
    tok: &D1OmniTokenizer,
    state: &[u32],
    question: &Question,
    max_len: usize,
    prefix: Prefix,
) -> Result<(Vec<u32>, Vec<usize>), DecisionError> {
    let options = render_options(question, prefix);
    let count = options.len().max(1);
    let budget = (count * PER_OPTION + 32).min(max_len / 2).max(96);
    // Python's floor division: `budget - 3 * count` may be negative.
    let per = (budget as i64 - 3 * count as i64)
        .div_euclid(count as i64)
        .max(2) as usize;
    let mut ids = vec![tok.question];
    ids.extend(tok.encode(&instruction_text(question)?)?);
    ids.truncate(budget.max(16));
    let mut markers = Vec::with_capacity(options.len());
    for text in &options {
        markers.push(ids.len() + 1);
        ids.push(tok.option);
        ids.push(tok.marker);
        let encoded = tok.encode(&format!(" {text}"))?;
        ids.extend(encoded.iter().take(per));
        ids.push(tok.option_end);
    }
    ids.push(tok.decide);
    let room = max_len.saturating_sub(ids.len() + 2);
    let kept = state.len().min(room);
    let mut row = Vec::with_capacity(ids.len() + kept + 2);
    row.push(tok.bos);
    row.push(tok.state);
    row.extend_from_slice(&state[..kept]);
    row.extend(ids);
    row.truncate(max_len);
    let shift = 2 + kept;
    let markers: Vec<usize> = markers.into_iter().map(|m| m + shift).collect();
    if markers.last().is_some_and(|&last| last >= max_len) {
        return Err(invalid(OPTIONS_DO_NOT_FIT));
    }
    Ok((row, markers))
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
