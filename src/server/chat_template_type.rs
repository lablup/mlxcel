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

//! `tokenizer_config.json` `chat_template_type` (issue #4123).
//!
//! Some checkpoints ship no Jinja template and name a code-defined renderer
//! instead: mlx-community's DeepSeek-V3.2 conversions set
//! `"chat_template_type": "deepseek_v32"`, which mlx-lm resolves to
//! `mlx_lm/chat_templates/deepseek_v32.py`. Without this, the prompt reached
//! the model as raw text with no BOS and no role markers.
//!
//! Precedence follows mlx-lm `tokenizer_utils.py` (`load`): the type comes
//! from the tokenizer config, else from the model's defaults, and the type's
//! renderer replaces a template the checkpoint ships only when the type is set
//! in the tokenizer config itself (a model default never shadows a shipped
//! template). An operator's `--chat-template` / `--chat-template-file` never
//! reaches this resolution. An unknown type logs a warning and falls back to
//! the checkpoint's template or the generic default.
//!
//! Used by: `server::chat_template::ChatTemplateProcessor::from_model_path`,
//! which both `mlxcel generate` (`chat_front::load_model_chat_template`) and
//! the server (`startup::resolve_chat_template`) load through.

use anyhow::Result;
use serde_json::Value;

use super::chat_template_kwargs::ChatTemplateKwargs;
use super::types::request::Tool;

/// A code-defined chat template selected by `chat_template_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NativeChatTemplate {
    /// `deepseek_v32`: [`super::deepseek_v32_chat`].
    DeepSeekV32,
}

/// The processor's template source for a native template.
///
/// Nothing compiles it: the processor renders through
/// [`NativeChatTemplate::render`]. It is a Jinja comment so a compile would
/// still succeed, it names the thinking markers so the tokenizer's thinking
/// marker inference finds them from the template as for a Jinja template, and
/// it gives the prompt-cache key a stable identity for the renderer.
const DEEPSEEK_V32_SOURCE: &str =
    "{#- mlxcel native chat_template_type deepseek_v32: <think> </think> -#}";

impl NativeChatTemplate {
    /// The renderer for a `chat_template_type` value, or `None` when mlxcel
    /// has no port of it.
    pub fn from_type_name(name: &str) -> Option<Self> {
        match name {
            "deepseek_v32" => Some(Self::DeepSeekV32),
            _ => None,
        }
    }

    /// The `chat_template_type` value this renderer implements.
    pub fn type_name(self) -> &'static str {
        match self {
            Self::DeepSeekV32 => "deepseek_v32",
        }
    }

    pub(crate) fn template_source(self) -> &'static str {
        match self {
            Self::DeepSeekV32 => DEEPSEEK_V32_SOURCE,
        }
    }

    /// Whether the renderer reads the template kwarg `name`. Request fields
    /// are forwarded as kwargs only when the template reads them.
    pub(crate) fn reads_kwarg(self, name: &str) -> bool {
        match self {
            Self::DeepSeekV32 => matches!(name, "enable_thinking" | "thinking"),
        }
    }

    /// Render a raw JSON message list.
    ///
    /// The thinking switch is the request's `enable_thinking` (or its bare
    /// `thinking` alias) kwarg, else `default_thinking`: mlx-lm's
    /// `TokenizerWrapper.apply_chat_template` passes
    /// `enable_thinking=has_thinking` when the caller sets none, which is the
    /// processor's `default_enable_thinking`.
    pub(crate) fn render(
        self,
        messages: &Value,
        tools: Option<&[Tool]>,
        kwargs: &ChatTemplateKwargs,
        default_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let messages = messages.as_array().map_or(&[][..], Vec::as_slice);
        let tools: Option<Vec<Value>> = tools
            .map(|tools| tools.iter().map(serde_json::to_value).collect())
            .transpose()?;
        let thinking = ["enable_thinking", "thinking"]
            .iter()
            .find_map(|key| kwargs.get(key).and_then(Value::as_bool))
            .unwrap_or(default_thinking);
        match self {
            Self::DeepSeekV32 => super::deepseek_v32_chat::apply_chat_template(
                messages,
                tools.as_deref(),
                Some(thinking),
                add_generation_prompt,
            ),
        }
    }
}

/// Resolve the native renderer for a checkpoint, per mlx-lm's precedence.
///
/// `tokenizer_config` is the parsed `tokenizer_config.json`, `default_type`
/// the model's own default (mlx-lm's `models/<arch>/config.py`; no mlxcel
/// family has one yet), and `has_checkpoint_template` whether the checkpoint
/// ships a Jinja template in any of the places the processor reads.
pub(crate) fn resolve(
    tokenizer_config: Option<&Value>,
    default_type: Option<&str>,
    has_checkpoint_template: bool,
) -> Option<NativeChatTemplate> {
    let configured = tokenizer_config
        .and_then(|config| config.get("chat_template_type"))
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty());
    let name = configured.or(default_type.filter(|name| !name.is_empty()))?;
    if configured.is_none() && has_checkpoint_template {
        return None;
    }
    let native = NativeChatTemplate::from_type_name(name);
    if native.is_none() {
        tracing::warn!(
            chat_template_type = name,
            "Unsupported chat_template_type {name:?}; falling back to the checkpoint's chat \
             template or the generic default"
        );
    }
    native
}

#[cfg(test)]
#[path = "chat_template_type_tests.rs"]
mod tests;
