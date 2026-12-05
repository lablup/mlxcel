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

// The bundled template is `tokenizer-compat/chat_template.jinja` from
// Qwen/Qwen4-35B-A3B (https://huggingface.co/Qwen/Qwen4-35B-A3B), Copyright
// 2026 Alibaba Cloud, licensed under the Apache License, Version 2.0. See
// the top-level NOTICE file for the attribution.

//! The Qwen4 chat template for tiktoken-only checkpoints (issue #3770).
//!
//! Builds such as `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` ship `tiktoken.model`
//! and the remote-code tokenizer, whose chat rendering is Python, but no
//! Jinja template anywhere. The official repository's
//! `tokenizer-compat/chat_template.jinja` is the template the conventional
//! path renders with, and it is byte-identical to the one the mlx-community
//! `-4bit` conversions ship, so it is compiled in here.
//!
//! Selection rule: the bundled template is used only when every template
//! source the directory could carry (`tokenizer_config.json`'s
//! `chat_template`, `chat_template.jinja`, `chat_template.json`, at the root
//! or under `tokenizer-compat/`) is empty, the root `config.json` declares
//! `qwen4_moe` / `qwen4_moe_text`, and the directory loads its tokenizer
//! from `tiktoken.model` (no root or compat `tokenizer.json`). A directory
//! that ships a `tokenizer.json` but lost its template is a different
//! conversion and keeps the generic fallback.

use std::path::Path;

/// `tokenizer-compat/chat_template.jinja` of `Qwen/Qwen4-35B-A3B`.
pub(crate) const QWEN4_CHAT_TEMPLATE: &str =
    include_str!("../../tests/fixtures/qwen4_moe/chat_template.jinja");

/// The bundled Qwen4 template when `model_path` is a tiktoken-only Qwen4
/// directory, per the selection rule in the module docs. The caller consults
/// this only after every shipped template source came up empty.
pub(crate) fn bundled_qwen4_template(model_path: &Path) -> Option<&'static str> {
    let tiktoken_only = model_path.join("tiktoken.model").is_file()
        && !model_path.join("tokenizer.json").exists()
        && crate::tokenizer::tokenizer_compat_dir(model_path).is_none();
    if !tiktoken_only || !super::qwen4_chat_segments::model_uses_data_segments(model_path) {
        return None;
    }
    // The CLI resolves the template from this directory twice (chat template
    // and thinking markers), so the notice is logged once per directory per
    // process. The server resolves it once and still logs it.
    static LOGGED: std::sync::Mutex<Vec<std::path::PathBuf>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut logged) = LOGGED.lock()
        && !logged.iter().any(|seen| seen == model_path)
    {
        logged.push(model_path.to_path_buf());
        tracing::info!(
            "{}: no chat template shipped; using the bundled Qwen4 template \
             (Qwen/Qwen4-35B-A3B tokenizer-compat/chat_template.jinja)",
            model_path.display()
        );
    }
    Some(QWEN4_CHAT_TEMPLATE)
}

#[cfg(test)]
#[path = "qwen4_bundled_template_tests.rs"]
mod tests;
