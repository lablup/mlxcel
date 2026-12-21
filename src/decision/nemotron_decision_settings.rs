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

//! `decision.json` and the control-token set of a Nemotron 3.5 Decision
//! checkpoint, read once at load by
//! [`super::nemotron_decision_prompt::NemotronPrompter`].

use std::collections::HashMap;

use anyhow::{Result, bail};
use serde::Deserialize;
use serde_json::Value;

/// The fields of `decision.json` this port reads.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct DecisionSettings {
    /// Option codes per question type (`choice`, `score`, `noul`).
    pub(crate) labels: HashMap<String, Vec<String>>,
    /// Logit temperature per question type.
    #[serde(default)]
    pub(crate) temperature: HashMap<String, f64>,
    #[serde(default = "default_max_questions")]
    pub(crate) max_questions: usize,
    #[serde(default = "default_max_input_tokens")]
    pub(crate) max_input_tokens: usize,
    pub(crate) readout_token_id: u32,
    pub(crate) state_end_token_id: u32,
    #[serde(default)]
    pub(crate) noul_options: Option<Vec<String>>,
    #[serde(default)]
    pub(crate) decision_attention_layout: Option<String>,
}

fn default_max_questions() -> usize {
    512
}

fn default_max_input_tokens() -> usize {
    131_072
}

/// The checks of the checkpoint's `DecisionConfig.validate` this port
/// relies on.
pub(crate) fn validate_settings(settings: &DecisionSettings) -> Result<()> {
    if settings.state_end_token_id == settings.readout_token_id {
        bail!("decision.json: state_end_token_id must differ from readout_token_id");
    }
    if let Some(options) = &settings.noul_options
        && options != &["false", "true"]
    {
        bail!("decision.json: noul_options must be [\"false\", \"true\"]");
    }
    if let Some(layout) = &settings.decision_attention_layout
        && layout != "state_sees_own_question"
    {
        bail!(
            "decision.json: decision_attention_layout {layout:?} is not supported (only state_sees_own_question)"
        );
    }
    if settings.max_questions == 0 || settings.max_input_tokens == 0 {
        bail!("decision.json: max_questions and max_input_tokens must be positive");
    }
    for kind in ["choice", "score", "noul"] {
        let labels = settings.labels.get(kind).map_or(&[][..], Vec::as_slice);
        let mut seen = std::collections::HashSet::new();
        if labels.is_empty() || !labels.iter().all(|label| seen.insert(label)) {
            bail!("decision.json: missing or duplicate labels for {kind}");
        }
        let temperature = settings.temperature.get(kind).copied().unwrap_or(1.0);
        if !temperature.is_finite() || temperature <= 0.0 {
            bail!("decision.json: temperature of {kind} must be finite and positive");
        }
    }
    if settings.labels["noul"].len() != 2 {
        bail!("decision.json: noul needs exactly two labels");
    }
    Ok(())
}

/// The control tokens by first character (longest first) and the ids of
/// every added token. The control tokens are the special added tokens plus,
/// with `chat_control_tokens` listed, those tokens, or, without the list, the
/// non-whitespace added tokens the template text contains, as transformers'
/// `_get_control_tokens` falls back to.
pub(crate) fn control_tokens(
    added_tokens: &Value,
    listed: Option<&[String]>,
    template: &str,
) -> (HashMap<char, Vec<String>>, HashMap<String, u32>) {
    let mut control: HashMap<char, Vec<String>> = HashMap::new();
    let mut added = HashMap::new();
    for token in added_tokens.as_array().map_or(&[][..], Vec::as_slice) {
        let (Some(content), Some(id)) = (
            token.get("content").and_then(Value::as_str),
            token.get("id").and_then(Value::as_u64),
        ) else {
            continue;
        };
        let Ok(id) = u32::try_from(id) else { continue };
        added.insert(content.to_string(), id);
        let special = token.get("special").and_then(Value::as_bool) == Some(true);
        let is_control = match listed {
            Some(listed) => special || listed.iter().any(|item| item == content),
            None => special || (!content.trim().is_empty() && template.contains(content)),
        };
        if let (true, Some(first)) = (is_control, content.chars().next()) {
            control.entry(first).or_default().push(content.to_string());
        }
    }
    for tokens in control.values_mut() {
        tokens.sort_by_key(|token| std::cmp::Reverse(token.len()));
    }
    (control, added)
}
