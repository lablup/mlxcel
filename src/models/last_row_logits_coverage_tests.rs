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

//! Source roster for the last-row prefill projection (#3070).
//!
//! The engine prefill samples one position. A `LanguageModel` that neither
//! implements `last_row_logits` nor overrides `forward_last_logits` projects
//! every prompt row through its LM head, which at a 262K vocabulary is about
//! 1 GB per 2048-token piece. This test lists every implementation that still
//! does, with the reason, so a new model has to either take the hook or be
//! added here on purpose.

use std::fs;
use std::path::Path;

use super::batched_decode_coverage_tests::{matching_brace, relative_source_path, visit_rs_files};

/// Implementations that keep the full-logits default, `Type@path`, sorted.
const EXPECTED_FULL_LOGITS: &[&str] = &[
    // Masked-diffusion decoder: generation runs its own denoising loop over
    // the whole canvas, which reads every position's logits.
    "DiffusionGemmaModel@src/models/diffusion_gemma/mod.rs",
    // Encoder-decoder runtime: the trait forward exists for warmup and
    // tooling, generation goes through `Florence2VlmModel::run_task`.
    "Florence2VlmModel@src/models/florence2/runtime.rs",
    // Masked-diffusion decoder, as DiffusionGemma.
    "Llada2MoeModel@src/models/llada2_moe/mod.rs",
    // Encoder-decoder runtime: generation goes through
    // `NemotronParseVlmModel::run`.
    "NemotronParseVlmModel@src/models/nemotron_parse/runtime.rs",
];

/// Every `LanguageModel` implementation in the Rust files under `sources`
/// (directories or files, relative to `root`), as `Type@path` and its body.
/// A generic implementation (`impl<M: ..> LanguageModel for ..`) counts, also
/// with its header over several lines; a test double inside a production file
/// does not.
pub(super) fn language_model_impls(root: &Path, sources: &[&str]) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut scan = |path: &Path| {
        let source =
            fs::read_to_string(path).unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        let relative = relative_source_path(root, path);
        for (at, name) in source.match_indices("LanguageModel") {
            let Some(start) = source[..at].rfind("\nimpl") else {
                continue;
            };
            let head = &source[start..at];
            let tail = &source[at + name.len()..];
            let mut words = tail.split_whitespace();
            if !tail.starts_with(char::is_whitespace)
                || words.next() != Some("for")
                || head.contains(['{', ';'])
                || !head.ends_with([' ', '\n', ':'])
            {
                continue;
            }
            let type_name = words.next().expect("impl type");
            let open = source[at..]
                .find('{')
                .map(|offset| at + offset)
                .expect("impl body");
            // `mod name;` in a test configuration is another file, and an
            // inline module ends at the first brace in column 0.
            let in_test_module = source[..start]
                .split("#[cfg(test)]\nmod ")
                .skip(1)
                .any(|rest| {
                    rest.lines().next().is_some_and(|line| line.ends_with('{'))
                        && !rest.contains("\n}")
                });
            if !in_test_module {
                let close = matching_brace(&source, open);
                found.push((
                    format!("{type_name}@{relative}"),
                    source[open + 1..close].to_string(),
                ));
            }
        }
    };
    for source in sources {
        let path = root.join(source);
        if path.is_dir() {
            visit_rs_files(&path, &mut scan);
        } else {
            scan(&path);
        }
    }
    found.sort();
    found
}

fn full_logits_impls(root: &Path) -> Vec<String> {
    language_model_impls(root, &["src/models", "src/vision", "src/distributed"])
        .into_iter()
        .filter(|(_, block)| {
            !block.contains("fn last_row_logits(") && !block.contains("fn forward_last_logits")
        })
        .map(|(key, _)| key)
        .collect()
}

#[test]
fn the_scan_finds_every_impl_header_and_skips_test_doubles() {
    let dir = tempfile::tempdir().expect("temporary source tree");
    let source = r#"// `impl LanguageModel for Comment {` is prose.
use mlxcel_core::generate::LanguageModel;

impl LanguageModel for Plain {
    fn plain() {}
}

#[cfg(test)]
mod early_tests {
    impl LanguageModel for Indented {}
}

impl<M: LanguageModel + Send> mlxcel_core::generate::LanguageModel
    for AfterTests<M>
{
    fn after() {}
}

impl NotALanguageModel for Other {}

#[cfg(test)]
mod tests {
impl LanguageModel for Double {}
}
"#;
    fs::write(dir.path().join("model.rs"), source).expect("write the source");
    fs::write(dir.path().join("model_tests.rs"), source).expect("write the test file");
    let found = language_model_impls(dir.path(), &["."]);
    let keys: Vec<&str> = found.iter().map(|(key, _)| key.as_str()).collect();
    assert_eq!(keys, ["AfterTests<M>@model.rs", "Plain@model.rs"]);
    assert!(found[0].1.contains("fn after()") && found[1].1.contains("fn plain()"));
}

#[test]
fn every_language_model_projects_only_the_sampled_prefill_row_or_is_listed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert_eq!(
        full_logits_impls(root),
        EXPECTED_FULL_LOGITS,
        "a LanguageModel without last_row_logits projects every prefill row \
         through its LM head; implement the hook or list it with a reason"
    );
}
