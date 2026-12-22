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

//! The per-question fields of a Nemotron 3.5 Decision read: the
//! `{"question", "options"}` content, its option code ids and its
//! temperature.

use serde_json::{Map, Value, json};

use super::nemotron_decision_prompt::{NemotronPrompter, invalid};
use super::{DecisionError, Question, QuestionKind};

/// The type name `decision.json` keys a question kind by.
fn type_key(kind: QuestionKind) -> &'static str {
    match kind {
        QuestionKind::Bool => "noul",
        other => other.as_str(),
    }
}

impl NemotronPrompter {
    /// `{"question": ..., "options": [{"code", "label", "meaning"}, ...]}`
    /// of one question, its code ids and its temperature.
    pub(super) fn question_fields(
        &self,
        name: &str,
        question: &Question,
    ) -> Result<(Value, &[u32], f64), DecisionError> {
        let instructions = question
            .raw
            .get("instructions")
            .ok_or_else(|| invalid(format!("{name}: instructions is required by this model")))?;
        let criteria = question
            .raw
            .get("criteria")
            .filter(|value| !value.is_null());
        let options: Vec<(String, Value)> = match question.kind {
            QuestionKind::Choice => match criteria {
                Some(Value::Object(map)) => map
                    .iter()
                    .map(|(label, meaning)| (label.clone(), meaning.clone()))
                    .collect(),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|label| (label.as_str().unwrap_or_default().to_string(), Value::Null))
                    .collect(),
                _ => Vec::new(),
            },
            QuestionKind::Score => match criteria {
                Some(Value::Array(levels)) => levels
                    .iter()
                    .enumerate()
                    .map(|(index, level)| (index.to_string(), level.clone()))
                    .collect(),
                _ => Vec::new(),
            },
            QuestionKind::Bool => {
                let empty = Map::new();
                let map = criteria.and_then(Value::as_object).unwrap_or(&empty);
                // The shared validation reads `false` and `true` and ignores
                // other keys; the reference refuses them.
                if map.keys().any(|key| key != "false" && key != "true") {
                    return Err(invalid(format!(
                        "{name}: boolean criteria may only contain false and true"
                    )));
                }
                let meaning = |key: &str, default: &str| {
                    map.get(key)
                        .cloned()
                        .unwrap_or_else(|| Value::String(default.to_string()))
                };
                vec![
                    (
                        "false".to_string(),
                        meaning("false", "No, the condition does not hold."),
                    ),
                    (
                        "true".to_string(),
                        meaning("true", "Yes, the condition holds."),
                    ),
                ]
            }
            other => {
                return Err(invalid(format!(
                    "This model does not support '{}' decisions",
                    other.as_str()
                )));
            }
        };
        let key = type_key(question.kind);
        let labels = self.settings.labels.get(key).map_or(&[][..], Vec::as_slice);
        if options.len() > labels.len() {
            return Err(invalid(format!(
                "{name}: at most {} options are supported",
                labels.len()
            )));
        }
        let options: Vec<Value> = options
            .into_iter()
            .zip(labels)
            .map(|((label, meaning), code)| json!({ "code": code, "label": label, "meaning": meaning }))
            .collect();
        let temperature = self.settings.temperature.get(key).copied().unwrap_or(1.0);
        let codes = &self.code_ids(key)[..options.len()];
        Ok((
            json!({ "question": instructions, "options": options }),
            codes,
            temperature,
        ))
    }
}
