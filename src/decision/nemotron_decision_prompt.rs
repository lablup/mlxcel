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

//! Nemotron 3.5 Decision reads: the checkpoint's template, its control-token
//! sanitizing tokenization and its limits.
//!
//! A port of the checkpoint's `decision_utils.prepare_decisions` in its
//! default `state_sees_own_question` layout, and of transformers 5.23.0
//! `mark_control_tokens` / `encode_marked_chat` / `_encode_chat_piece`
//! (`apply_chat_template(..., sanitize_control_tokens=True)`). Everything
//! here runs on the tokenizer alone, so the prompt tests need no weights.
//!
//! One read per question: the template rendered with `decision_part =
//! "state"` over `{"state": <state>` (the closing brace dropped), then the
//! `state_end_token_id`, then the template rendered with `decision_part =
//! "question"` over `, "question": ..., "options": [...]}`. Both contents are
//! Python `json.dumps(..., ensure_ascii=False)` text ([`python_json`]).
//!
//! Control tokens the caller's content contains (every special added token,
//! plus `tokenizer_config.json`'s `chat_control_tokens`) are encoded as plain
//! text: the content is marked, rendered, split at the marks, and each marked
//! piece is encoded by a second tokenizer whose `added_tokens` are emptied.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tokenizers::Tokenizer;

use super::decider2_prompt::python_json;
use super::nemotron_decision_settings::{
    ControlTokens, DecisionSettings, control_tokens, validate_settings,
};
use super::validate::python_repr;
use super::{DecisionError, Question, QuestionKind};

/// Private-use marks transformers wraps caller control tokens in.
const MARK_START: char = '\u{F0000}';
const MARK_END: char = '\u{F0001}';

/// Most prompt tokens one request may read, summed over its reads.
///
/// Every question repeats the state, so 512 questions over a full
/// 131072-token state would queue 67M prefill tokens on the one decision
/// worker. 2^22 still reads 32 questions over a full state. Not a reference
/// limit; see `docs/decisions.md`.
pub(crate) const MAX_REQUEST_TOKENS: usize = 1 << 22;
const _: () = assert!(MAX_REQUEST_TOKENS >= 32 * 131_072);

pub(super) fn invalid(message: impl Into<String>) -> DecisionError {
    DecisionError::InvalidInput(message.into())
}

fn internal(message: impl Into<String>) -> DecisionError {
    DecisionError::Internal(message.into())
}

/// One prepared read: its token ids, the option code ids it is read at and
/// the temperature its logits are divided by.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Read {
    pub(crate) ids: Vec<u32>,
    pub(crate) codes: Vec<u32>,
    pub(crate) temperature: f64,
}

/// Tokenizer, template and settings of one checkpoint.
pub(crate) struct NemotronPrompter {
    tokenizer: Tokenizer,
    /// `tokenizer.json` with `added_tokens` emptied: plain-text encoding.
    plain: Tokenizer,
    template: minijinja::Environment<'static>,
    control: ControlTokens,
    /// Ids of every added token, for the sanitize refusal.
    added: HashMap<String, u32>,
    newline_ids: Vec<u32>,
    /// Code token ids per type key, in `labels` order.
    pub(super) code_ids: HashMap<String, Vec<u32>>,
    pub(crate) settings: DecisionSettings,
    /// `min(max_input_tokens, max_position_embeddings)`.
    pub(crate) read_limit: usize,
    /// Content bytes (state plus one question) that cannot fit `read_limit`
    /// tokens, so a read over it is refused before it is rendered or
    /// tokenized. The template writes the content verbatim and one token
    /// covers at most as many input bytes as its vocabulary entry has UTF-8
    /// bytes, so `read_limit` times the longest entry is a safe bound.
    /// `usize::MAX` (no pre-check) when the tokenizer normalizes its input,
    /// since a normalizer can shrink text.
    pub(crate) byte_limit: usize,
}

impl NemotronPrompter {
    /// Load the tokenizer, `decision_template.jinja` and `decision.json` of
    /// the checkpoint at `dir`; `max_positions` is the backbone's
    /// `max_position_embeddings` and `vocab_size` its embedding rows.
    pub(crate) fn load(dir: &Path, max_positions: usize, vocab_size: usize) -> Result<Self> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .with_context(|| format!("{}: cannot read {name}", dir.display()))
        };
        let settings: DecisionSettings = serde_json::from_str(&read("decision.json")?)
            .with_context(|| format!("{}: invalid decision.json", dir.display()))?;
        validate_settings(&settings).with_context(|| format!("{}", dir.display()))?;
        let template_source = read("decision_template.jinja")?;
        let tokenizer_json = read("tokenizer.json")?;
        let tokenizer: Tokenizer = tokenizer_json
            .parse()
            .map_err(|e| anyhow::anyhow!("{}: tokenizer.json: {e}", dir.display()))?;
        let mut stripped: Value = serde_json::from_str(&tokenizer_json)
            .with_context(|| format!("{}: tokenizer.json is not JSON", dir.display()))?;
        let added_tokens = stripped
            .get_mut("added_tokens")
            .map(Value::take)
            .unwrap_or(Value::Array(Vec::new()));
        stripped["added_tokens"] = Value::Array(Vec::new());
        let plain: Tokenizer = stripped
            .to_string()
            .parse()
            .map_err(|e| anyhow::anyhow!("{}: plain tokenizer: {e}", dir.display()))?;

        // An absent file or key falls back to the template's tokens; a damaged
        // one is a load error, because the fallback would stop sanitizing the
        // listed tokens the template does not write (`<tool_call>`, ...).
        let config_path = dir.join("tokenizer_config.json");
        let listed: Option<Vec<String>> = if config_path.is_file() {
            let config: Value = serde_json::from_str(&read("tokenizer_config.json")?)
                .with_context(|| format!("{}: invalid tokenizer_config.json", dir.display()))?;
            match config.get("chat_control_tokens") {
                None | Some(Value::Null) => None,
                Some(value) => Some(serde_json::from_value(value.clone()).with_context(|| {
                    format!(
                        "{}: tokenizer_config.json chat_control_tokens must be a list of strings",
                        dir.display()
                    )
                })?),
            }
        } else {
            None
        };
        let (control, added) = control_tokens(&added_tokens, listed.as_deref(), &template_source);
        // Every id the prompt can contain indexes the backbone's embedding
        // and head; an out-of-range one would reach an unchecked `take`.
        let tokenizer_size = tokenizer.get_vocab_size(true);
        if tokenizer_size > vocab_size {
            bail!(
                "{}: the tokenizer has {tokenizer_size} tokens but the backbone vocab_size is {vocab_size}",
                dir.display()
            );
        }
        for (name, id) in [
            ("readout_token_id", settings.readout_token_id),
            ("state_end_token_id", settings.state_end_token_id),
        ] {
            if usize::try_from(id).map_or(true, |id| id >= vocab_size) {
                bail!(
                    "{}: decision.json {name} {id} is outside the backbone vocab_size {vocab_size}",
                    dir.display()
                );
            }
        }
        // As the reference's `prepare_decisions`: the separator is inserted by
        // id, so it must be one of the tokenizer's added tokens.
        if !added.values().any(|&id| id == settings.state_end_token_id) {
            bail!(
                "{}: decision.json state_end_token_id {} is not an added tokenizer token",
                dir.display(),
                settings.state_end_token_id
            );
        }

        // transformers compiles templates with `trim_blocks` and
        // `lstrip_blocks` and drops the trailing newline (jinja2's default).
        let mut template = minijinja::Environment::new();
        let syntax = template
            .syntax()
            .to_builder()
            .keep_trailing_newline(false)
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .with_context(|| format!("{}: template syntax", dir.display()))?;
        template.set_syntax(syntax);
        template.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        // The template is the checkpoint's; bound a pathological one.
        template.set_fuel(Some(1_000_000));
        template
            .add_template_owned("decision", template_source)
            .with_context(|| format!("{}: decision_template.jinja", dir.display()))?;

        let read_limit = settings.max_input_tokens.min(max_positions);
        let byte_limit = if tokenizer.get_normalizer().is_some() {
            usize::MAX
        } else {
            let longest = tokenizer
                .get_vocab(true)
                .keys()
                .map(String::len)
                .max()
                .unwrap_or(1)
                .max(1);
            read_limit.saturating_mul(longest)
        };
        let mut prompter = Self {
            tokenizer,
            plain,
            template,
            control,
            added,
            newline_ids: Vec::new(),
            code_ids: HashMap::new(),
            read_limit,
            byte_limit,
            settings,
        };
        prompter.newline_ids = prompter
            .encode_normal("\n")
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        for (kind, codes) in &prompter.settings.labels {
            let mut ids = Vec::with_capacity(codes.len());
            for code in codes {
                let encoded = prompter
                    .encode_normal(code)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                match encoded.as_slice() {
                    [id] => ids.push(*id),
                    _ => bail!(
                        "{}: option code {code:?} of {kind} is {} tokens, not one",
                        dir.display(),
                        encoded.len()
                    ),
                }
            }
            // As the reference's `label_token_ids`: the codes of a type must
            // be distinct tokens, or two options would read the same logit.
            let mut seen = std::collections::HashSet::with_capacity(ids.len());
            if let Some(index) = ids.iter().position(|id| !seen.insert(*id)) {
                bail!(
                    "{}: option code {:?} of {kind} encodes to the same token as an earlier code",
                    dir.display(),
                    codes[index]
                );
            }
            if let Some(index) = ids.iter().position(|&id| id as usize >= vocab_size) {
                bail!(
                    "{}: option code {:?} of {kind} is token {}, outside the backbone vocab_size {vocab_size}",
                    dir.display(),
                    codes[index],
                    ids[index]
                );
            }
            prompter.code_ids.insert(kind.clone(), ids);
        }
        prompter
            .probe()
            .map_err(|e| anyhow::anyhow!("{}: decision template: {e}", dir.display()))?;
        Ok(prompter)
    }

    fn encode_with(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, DecisionError> {
        tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|e| internal(format!("tokenizer failed: {e}")))
    }

    /// `tokenizer.encode(text, add_special_tokens=False)`.
    pub(crate) fn encode_normal(&self, text: &str) -> Result<Vec<u32>, DecisionError> {
        self.encode_with(&self.tokenizer, text)
    }

    /// Code token ids of `kind`, in `labels` order.
    pub(crate) fn code_ids(&self, kind: &str) -> &[u32] {
        self.code_ids.get(kind).map_or(&[], Vec::as_slice)
    }

    /// `mark_control_tokens` on one string: drop caller marks, then wrap
    /// every control token (longest match first) in the marks.
    pub(crate) fn mark(&self, text: &str) -> String {
        let text: String = text
            .chars()
            .filter(|&c| c != MARK_START && c != MARK_END)
            .collect();
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(first) = rest.chars().next() {
            let hit = self.control.longest_prefix(rest);
            match hit {
                Some(token) => {
                    out.push(MARK_START);
                    out.push_str(token);
                    out.push(MARK_END);
                    rest = &rest[token.len()..];
                }
                None => {
                    out.push(first);
                    rest = &rest[first.len_utf8()..];
                }
            }
        }
        out
    }

    /// Render the template for `part` over `content`, then encode it.
    pub(crate) fn render_ids(&self, part: &str, content: &str) -> Result<Vec<u32>, DecisionError> {
        let rendered = self
            .template
            .get_template("decision")
            .and_then(|template| {
                template.render(minijinja::context! {
                    decision_part => part,
                    decision_content => self.mark(content),
                })
            })
            .map_err(|e| internal(format!("decision template failed: {e}")))?;
        self.encode_marked(&rendered)
    }

    /// `encode_marked_chat`: the text before the first mark is encoded as
    /// is; every later piece after a newline that is removed again, a marked
    /// piece with the plain tokenizer.
    pub(crate) fn encode_marked(&self, rendered: &str) -> Result<Vec<u32>, DecisionError> {
        let (head, mut rest) = match rendered.find(MARK_START) {
            Some(index) => (&rendered[..index], &rendered[index..]),
            None => (rendered, ""),
        };
        let mut ids = self.encode_normal(head)?;
        while let Some(after) = rest.strip_prefix(MARK_START) {
            let end = after
                .find(MARK_END)
                .ok_or_else(|| internal("unterminated control-token mark"))?;
            let token = &after[..end];
            let piece = self.encode_piece(token, true)?;
            if let Some(&id) = self.added.get(token)
                && piece.contains(&id)
            {
                return Err(invalid(format!(
                    "Can't sanitize {}: the tokenizer produces it from plain text",
                    python_repr(&Value::String(token.to_string()))
                )));
            }
            ids.extend(piece);
            let after = &after[end + MARK_END.len_utf8()..];
            let next = after.find(MARK_START).unwrap_or(after.len());
            if next > 0 {
                ids.extend(self.encode_piece(&after[..next], false)?);
            }
            rest = &after[next..];
        }
        Ok(ids)
    }

    /// `_encode_chat_piece`: encode after a newline, then drop the newline.
    fn encode_piece(&self, piece: &str, as_text: bool) -> Result<Vec<u32>, DecisionError> {
        let tokenizer = if as_text {
            &self.plain
        } else {
            &self.tokenizer
        };
        let ids = self.encode_with(tokenizer, &format!("\n{piece}"))?;
        if ids.starts_with(&self.newline_ids) {
            return Ok(ids[self.newline_ids.len()..].to_vec());
        }
        self.encode_with(tokenizer, piece)
    }

    /// `{"state": <state>` of the state part: the JSON object without its
    /// closing brace.
    fn state_content(state: &Value) -> String {
        let mut content = python_json(&json!({ "state": state }));
        content.pop();
        content
    }

    /// The state part: the template over `content`, then the state end id.
    fn state_ids(&self, content: &str) -> Result<Vec<u32>, DecisionError> {
        let mut ids = self.render_ids("state", content)?;
        let reserved = [
            self.settings.state_end_token_id,
            self.settings.readout_token_id,
        ];
        if ids.iter().any(|id| reserved.contains(id)) {
            return Err(invalid(
                "The rendered state already contains a reserved mask or state_end_token_id",
            ));
        }
        ids.push(self.settings.state_end_token_id);
        Ok(ids)
    }

    /// Refuse content that cannot fit `read_limit` tokens by its byte length
    /// alone, before it is rendered or tokenized.
    fn check_bytes(&self, what: &str, bytes: usize) -> Result<(), DecisionError> {
        if bytes > self.byte_limit {
            return Err(invalid(format!(
                "{what}: {bytes} bytes cannot fit max_input_tokens={}; input is not truncated",
                self.read_limit
            )));
        }
        Ok(())
    }

    /// Render one read of a minimal question so a template that does not end
    /// its question part with exactly one readout fails at load.
    fn probe(&self) -> Result<(), DecisionError> {
        let probe = json!({"probe": {"type": "noul", "instructions": "probe"}});
        let questions = super::validate_questions(
            &[QuestionKind::Bool],
            &[],
            Some(&json!("probe")),
            &probe,
            super::MediaPresence::default(),
        )?;
        let (content, _, _) = self.question_fields("probe", &questions[0].1)?;
        // Length limits do not apply: a limit below the template's own fixed
        // text is the checkpoint's choice, not a template bug.
        self.state_ids(&Self::state_content(&Value::Null))?;
        self.question_ids(&content).map(|_| ())
    }

    /// The question part's ids, checked for the one trailing readout and no
    /// state separator.
    fn question_ids(&self, content: &Value) -> Result<Vec<u32>, DecisionError> {
        let suffix = python_json(content);
        let ids = self.render_ids("question", &format!(", {}", &suffix[1..]))?;
        self.check_question_ids(&ids)?;
        Ok(ids)
    }

    fn check_question_ids(&self, ids: &[u32]) -> Result<(), DecisionError> {
        let readout = self.settings.readout_token_id;
        if ids.contains(&self.settings.state_end_token_id) {
            return Err(invalid(
                "The state separator must occur exactly once in the rendered prompt",
            ));
        }
        if ids.last() != Some(&readout) || ids.iter().filter(|&&id| id == readout).count() != 1 {
            return Err(invalid(
                "The decision template must produce exactly one trailing trained mask",
            ));
        }
        Ok(())
    }

    /// Every read of a request, in question order, after every limit check.
    pub(crate) fn reads(
        &self,
        state: Option<&Value>,
        questions: &[(String, Question)],
    ) -> Result<Vec<Read>, DecisionError> {
        let max = self.settings.max_questions;
        if questions.len() > max {
            return Err(invalid(format!(
                "questions must contain 1\u{2013}{max} named questions"
            )));
        }
        let fields: Vec<(Value, &[u32], f64)> = questions
            .iter()
            .map(|(name, question)| self.question_fields(name, question))
            .collect::<Result<_, _>>()?;
        let state_content = Self::state_content(state.unwrap_or(&Value::Null));
        self.check_bytes("state", state_content.len())?;
        let state_ids = self.state_ids(&state_content)?;
        let mut reads = Vec::with_capacity(questions.len());
        let mut total = 0usize;
        for ((name, _), (content, codes, temperature)) in questions.iter().zip(fields) {
            let suffix = python_json(&content);
            self.check_bytes(name, state_content.len() + suffix.len() + 1)?;
            let ids = self.render_ids("question", &format!(", {}", &suffix[1..]))?;
            self.check_question_ids(&ids)?;
            let length = state_ids.len() + ids.len();
            if length > self.read_limit {
                return Err(invalid(format!(
                    "{name}: {length} tokens exceed max_input_tokens={}; input is not truncated",
                    self.read_limit
                )));
            }
            total += length;
            if total > MAX_REQUEST_TOKENS {
                return Err(invalid(format!(
                    "the request reads more than {MAX_REQUEST_TOKENS} tokens in total (one state copy per question); send fewer questions or a shorter state"
                )));
            }
            let mut read_ids = state_ids.clone();
            read_ids.extend(ids);
            reads.push(Read {
                ids: read_ids,
                codes: codes.to_vec(),
                temperature,
            });
        }
        Ok(reads)
    }
}
