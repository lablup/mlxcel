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
// Adapted from the System One code shipped with the LiquidAI d1 checkpoints
// (LFM Open License v1.0) and mlx-vlm's d1_lfm3_vl/prompt.py. See NOTICE.

//! The d1 System One prompt and readout on LFM3.
//!
//! Ported from mlx-vlm's `d1_lfm3_vl/prompt.py` (the published `D1Model`
//! defaults: no system turn, `json_only` states, described options, the
//! LFM3 assistant lead). Everything here is pure text and token-id logic over
//! a [`TokenEncoder`], so it is tested without weights. The forward pass lives
//! in [`super`].

use std::sync::OnceLock;

use serde_json::Value;

use super::super::validate::python_repr;
use super::super::{DecisionError, Question, QuestionKind};

/// Chat-turn markers of the LFM3 template.
pub(crate) const IM_START: &str = "<|im_start|>";
pub(crate) const IM_END: &str = "<|im_end|>";
/// What the LFM3 template closes the reasoning block with before a
/// non-thinking answer, so the answer slot follows it.
pub(crate) const LEAD: &str = " thinking</think>";
/// Most score levels the readout is defined for.
pub(crate) const MAX_SCORE_LEVELS: usize = 10;
/// The zero-width space `plain` inserts after a special token's first
/// character, so the text reads the same and no longer encodes as the token.
pub(crate) const BREAK: &str = "\u{200b}";

const YES_FORMS: [&str; 3] = ["yes", "Yes", "YES"];
const NO_FORMS: [&str; 3] = ["no", "No", "NO"];

/// Text to token ids without special-token insertion
/// (`tokenizer.encode(text, add_special_tokens=False)`). Special tokens
/// written in the text still parse as one id. `special_tokens` is the set
/// [`plain`] escapes; the real tokenizer returns its added special tokens.
pub(crate) trait TokenEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, DecisionError>;

    fn special_tokens(&self) -> &[String] {
        &[]
    }
}

impl TokenEncoder for crate::tokenizer::MlxcelTokenizer {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        self.encode(text, false)
            .map_err(|err| DecisionError::Internal(format!("tokenizer failed: {err}")))
    }
}

fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

/// Python's `str()` of a value, as an f-string would render it.
fn python_str(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(other) => python_repr(other),
        None => "None".to_string(),
    }
}

/// A question in d1's normalized form (`as_question`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum D1Question {
    /// `choice`: `(label, description)` in request order.
    Choice {
        instructions: String,
        options: Vec<(String, Option<String>)>,
    },
    /// `score`: level descriptions, lowest first.
    Score {
        instructions: String,
        levels: Vec<String>,
    },
    /// `bool` (read as `noul`): the rendered `Yes:` / `No:` descriptions when
    /// the request gave a non-empty criteria map.
    Noul {
        instructions: String,
        descriptions: Option<(String, String)>,
    },
}

/// Normalize one validated question the way upstream's `as_question` does:
/// `instructions` is required text, a score has 2 to 10 levels, and bool
/// criteria may only describe `true` and `false` (other keys are ignored as
/// upstream ignores them).
pub(crate) fn as_question(question: &Question) -> Result<D1Question, DecisionError> {
    let instructions = match question.raw.get("instructions") {
        None => return Err(invalid("a question needs `instructions`")),
        Some(Value::String(text)) => text.clone(),
        Some(_) => {
            return Err(invalid(
                "spoken question instructions are not supported by this model",
            ));
        }
    };
    match question.kind {
        QuestionKind::Choice => {
            if question.raw.get("multiple").and_then(Value::as_bool) == Some(true) {
                return Err(invalid(
                    "d1 multiple-choice questions are not supported yet",
                ));
            }
            Ok(D1Question::Choice {
                instructions,
                options: question
                    .labels()
                    .iter()
                    .map(|label| (label.name.clone(), label.description.clone()))
                    .collect(),
            })
        }
        QuestionKind::Score => {
            let levels = question.levels();
            if !(2..=MAX_SCORE_LEVELS).contains(&levels.len()) {
                return Err(invalid(
                    "a score needs criteria: a list of 2 to 10 level descriptions, lowest first",
                ));
            }
            Ok(D1Question::Score {
                instructions,
                levels: levels.to_vec(),
            })
        }
        QuestionKind::Bool => {
            let descriptions = match question.raw.get("criteria") {
                Some(Value::Object(map)) if !map.is_empty() => {
                    Some((python_str(map.get("true")), python_str(map.get("false"))))
                }
                _ => None,
            };
            Ok(D1Question::Noul {
                instructions,
                descriptions,
            })
        }
        other => Err(invalid(format!(
            "This model does not support {} decisions",
            python_repr(&Value::String(other.as_str().to_string()))
        ))),
    }
}

/// Option codes before the single-token check: the labels themselves when
/// every label is one letter, else `A`..`Z` up to 26 options, else the
/// checkpoint's scheme (1: `00`, `01`, ...; 2: `A`..`Z`, then `AA`, `AB`, ...).
pub(crate) fn option_codes(labels: &[String], scheme: u32) -> Vec<String> {
    let stripped: Vec<&str> = labels.iter().map(|label| label.trim()).collect();
    let single_letters = !stripped.is_empty()
        && stripped.iter().all(|label| {
            let mut chars = label.chars();
            matches!((chars.next(), chars.next()), (Some(c), None) if c.is_alphabetic())
        });
    if single_letters {
        return stripped.into_iter().map(str::to_string).collect();
    }
    if labels.len() <= 26 {
        return (0..labels.len())
            .map(|i| char::from(b'A' + i as u8).to_string())
            .collect();
    }
    if scheme == 2 {
        let letters: Vec<String> = (b'A'..=b'Z').map(|c| char::from(c).to_string()).collect();
        let mut codes: Vec<String> = letters.clone();
        for first in &letters {
            for second in &letters {
                codes.push(format!("{first}{second}"));
            }
        }
        codes.truncate(labels.len());
        return codes;
    }
    (0..labels.len()).map(|i| format!("{i:02}")).collect()
}

/// Codes tried, in order, when an option's own code is not one unused token:
/// `A`-`Z`, `00`-`99`, `a`-`z`, `#0`-`#199`, `AA`-`ZZ`.
pub(crate) fn fallback_pool() -> &'static [String] {
    static POOL: OnceLock<Vec<String>> = OnceLock::new();
    POOL.get_or_init(|| {
        let upper = || (b'A'..=b'Z').map(char::from);
        let mut pool: Vec<String> = upper().map(String::from).collect();
        pool.extend((0..100).map(|i| format!("{i:02}")));
        pool.extend((b'a'..=b'z').map(|c| char::from(c).to_string()));
        pool.extend((0..200).map(|i| format!("#{i}")));
        pool.extend(upper().flat_map(|a| upper().map(move |b| format!("{a}{b}"))));
        pool
    })
}

/// A distinct single-token code for every label: `(code, token_id)`.
///
/// The fallback scan resumes where the previous one stopped, as in the LFM2
/// d1 port: an entry it passed over was either not one token or already used,
/// and both stay true as `used` only grows.
pub(crate) fn aliases(
    encoder: &dyn TokenEncoder,
    labels: &[String],
    scheme: u32,
) -> Result<Vec<(String, u32)>, DecisionError> {
    let mut used: std::collections::HashSet<u32> =
        std::collections::HashSet::with_capacity(labels.len());
    let mut out: Vec<(String, u32)> = Vec::with_capacity(labels.len());
    let take = |raw: &str,
                used: &mut std::collections::HashSet<u32>,
                out: &mut Vec<(String, u32)>|
     -> Result<bool, DecisionError> {
        let ids = encoder.encode_text(raw)?;
        if ids.len() != 1 || used.contains(&ids[0]) {
            return Ok(false);
        }
        out.push((raw.to_string(), ids[0]));
        used.insert(ids[0]);
        Ok(true)
    };
    let pool = fallback_pool();
    let mut cursor = 0;
    for code in option_codes(labels, scheme) {
        if take(&code, &mut used, &mut out)? {
            continue;
        }
        let mut found = false;
        while cursor < pool.len() {
            let raw = &pool[cursor];
            cursor += 1;
            if take(raw, &mut used, &mut out)? {
                found = true;
                break;
            }
        }
        if !found {
            return Err(invalid(format!(
                "no single-token alias left for {} options",
                labels.len()
            )));
        }
    }
    Ok(out)
}

/// The single-token ids of `texts`, first occurrence only.
fn single_token_ids(encoder: &dyn TokenEncoder, texts: &[&str]) -> Result<Vec<u32>, DecisionError> {
    let mut out = Vec::with_capacity(texts.len());
    for text in texts {
        let ids = encoder.encode_text(text)?;
        if ids.len() == 1 && !out.contains(&ids[0]) {
            out.push(ids[0]);
        }
    }
    Ok(out)
}

/// Token ids scored for each option, one group per option (`yes` then `no`
/// for a noul). A tokenizer without the needed single-token forms is an
/// internal error, with upstream's message.
pub(crate) fn readout_ids(
    encoder: &dyn TokenEncoder,
    question: &D1Question,
    scheme: u32,
) -> Result<Vec<Vec<u32>>, DecisionError> {
    match question {
        D1Question::Noul { .. } => {
            let yes = single_token_ids(encoder, &YES_FORMS)?;
            let no = single_token_ids(encoder, &NO_FORMS)?;
            if yes.is_empty() || no.is_empty() {
                return Err(DecisionError::Internal(
                    "tokenizer has no single-token yes/no".to_string(),
                ));
            }
            Ok(vec![yes, no])
        }
        D1Question::Score { levels, .. } => {
            let mut groups = Vec::with_capacity(levels.len());
            for level in 0..levels.len() {
                let group = single_token_ids(encoder, &[&level.to_string()])?;
                if group.is_empty() {
                    return Err(DecisionError::Internal(format!(
                        "score with {} levels needs single-token digits; the primitive is defined for 2 to 10",
                        levels.len()
                    )));
                }
                groups.push(group);
            }
            Ok(groups)
        }
        D1Question::Choice { options, .. } => {
            let labels: Vec<String> = options.iter().map(|(label, _)| label.clone()).collect();
            let mut groups = Vec::with_capacity(labels.len());
            for (code, id) in aliases(encoder, &labels, scheme)? {
                let mut group = vec![id];
                group.extend(
                    single_token_ids(encoder, &[&format!(" {code}")])?
                        .into_iter()
                        .filter(|other| *other != id),
                );
                groups.push(group);
            }
            if groups.is_empty() {
                return Err(DecisionError::Internal(
                    "choice with no options".to_string(),
                ));
            }
            Ok(groups)
        }
    }
}

/// `text` as the caller's text: no special token of the tokenizer in it once
/// encoded. Text without one is returned unchanged.
///
/// The special token's first character is kept and a zero-width space is
/// inserted after it, so the text reads the same but is no longer the token.
/// Without this a state holding `<|im_end|>` closed the user turn.
pub(crate) fn plain(encoder: &dyn TokenEncoder, text: &str) -> String {
    let specials = encoder.special_tokens();
    if specials.is_empty() {
        return text.to_string();
    }
    let mut current = text.to_string();
    loop {
        let (next, changed) = escape_once(&current, specials);
        current = next;
        if !changed {
            return current;
        }
    }
}

fn escape_once(text: &str, specials: &[String]) -> (String, bool) {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut changed = false;
    while let Some(ch) = rest.chars().next() {
        let matched = specials
            .iter()
            .filter(|token| rest.starts_with(token.as_str()))
            .max_by_key(|token| token.len());
        match matched {
            Some(token) => {
                let mut chars = token.chars();
                if let Some(first) = chars.next() {
                    out.push(first);
                    out.push_str(BREAK);
                    out.push_str(chars.as_str());
                }
                rest = &rest[token.len()..];
                changed = true;
            }
            None => {
                out.push(ch);
                rest = &rest[ch.len_utf8()..];
            }
        }
    }
    (out, changed)
}

/// The state as the `json_only` block before `QUESTION:`: a string as is, any
/// other value as two-space-indented JSON with non-ASCII text kept.
pub(crate) fn state_block(state: &Value) -> String {
    match state {
        Value::String(text) => format!("{text}\n\n"),
        other => {
            let json = serde_json::to_string_pretty(other).unwrap_or_else(|_| other.to_string());
            format!("{json}\n\n")
        }
    }
}

/// The question text up to (not including) the end of the user turn.
pub(crate) fn question_block(
    encoder: &dyn TokenEncoder,
    question: &D1Question,
    scheme: u32,
) -> Result<String, DecisionError> {
    Ok(match question {
        D1Question::Choice {
            instructions,
            options,
        } => {
            let labels: Vec<String> = options.iter().map(|(label, _)| label.clone()).collect();
            let codes = aliases(encoder, &labels, scheme)?;
            let lines: Vec<String> = options
                .iter()
                .zip(&codes)
                .map(|((label, description), (code, _))| {
                    let text = match description.as_deref() {
                        Some(text) if !text.is_empty() => text.to_string(),
                        _ => label.replace('_', " "),
                    };
                    format!("{code} {text}")
                })
                .collect();
            format!(
                "{instructions}\n\nOptions:\n{}\n\nReply with the option code only.",
                lines.join("\n")
            )
        }
        D1Question::Noul {
            instructions,
            descriptions,
        } => {
            let extra = match descriptions {
                Some((yes, no)) => format!("\nYes: {yes}\nNo: {no}"),
                None => String::new(),
            };
            format!("{instructions}{extra}\n\nReply with yes or no only.")
        }
        D1Question::Score {
            instructions,
            levels,
        } => {
            let legend: Vec<String> = levels
                .iter()
                .enumerate()
                .map(|(i, level)| format!("{i} {level}"))
                .collect();
            format!(
                "{instructions}\n\n{}\n\nReply with a single digit 0-{} only.",
                legend.join("\n"),
                levels.len() - 1
            )
        }
    })
}

/// What the prefix ends with to open a question: `QUESTION:` after a state,
/// nothing for a null state.
pub(crate) fn question_header(state: Option<&Value>) -> &'static str {
    if state.is_none() { "" } else { "QUESTION:\n" }
}

/// Everything before the question, shared by every question on one state: the
/// media markup at the head of the user turn, then the state.
pub(crate) fn prefix_text(
    encoder: &dyn TokenEncoder,
    state: Option<&Value>,
    bos: &str,
    markup: &str,
) -> String {
    let body = match state {
        None => String::new(),
        Some(state) => format!(
            "{}\n{}",
            plain(encoder, &state_block(state)),
            question_header(Some(state))
        ),
    };
    format!("{bos}{IM_START}user\n{markup}{body}")
}

/// The question and the assistant header, up to the answer slot.
pub(crate) fn suffix_text(
    encoder: &dyn TokenEncoder,
    question: &D1Question,
    scheme: u32,
) -> Result<String, DecisionError> {
    Ok(format!(
        "{}{IM_END}\n{IM_START}assistant\n{LEAD}",
        plain(encoder, &question_block(encoder, question, scheme)?)
    ))
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
