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

//! Token-exact greedy parity against the pinned mlx-vlm Unlimited-OCR-2 checkpoint.
//! Run with `cargo test --test unlimited_ocr2_real_model -- --ignored`.

mod common;

use std::process::Command;

#[derive(serde::Deserialize)]
struct Reference {
    prompt: String,
    prompt_length: usize,
    token_ids: Vec<i32>,
}

#[test]
#[ignore = "requires the Unlimited-OCR-2-4bit checkpoint"]
fn unlimited_ocr2_cli_matches_first_128_reference_tokens() {
    // The GB10 model store keeps lowercase names; the Hub id is mixed case.
    let model = common::repo_model_dir_any(&["unlimited-ocr-2-4bit", "Unlimited-OCR-2-4bit"]);
    if !model.exists() {
        eprintln!("Skipping: {} not found", model.display());
        return;
    }
    let reference: Reference =
        serde_json::from_str(include_str!("fixtures/unlimited_ocr2/greedy.json")).unwrap();
    assert_eq!(reference.token_ids.len(), 128);
    let run = Command::new(env!("CARGO_BIN_EXE_mlxcel"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args(["generate", "-m"])
        .arg(model)
        .args([
            "--image",
            "tests/fixtures/unlimited_ocr2/manifest.png",
            "-p",
        ])
        .arg(reference.prompt)
        .args(["-n", "128", "--temp", "0"])
        .env("MLXCEL_PRINT_TOKEN_IDS", "1")
        .output()
        .expect("run mlxcel generate");
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stderr}");
    let prompt_prefix = format!("[prompt ids ({}): ", reference.prompt_length);
    assert!(
        stderr.lines().any(|l| l.starts_with(&prompt_prefix)),
        "{stderr}"
    );
    let ids = stderr
        .lines()
        .find_map(|line| {
            line.strip_prefix("[token ids (128): ")
                .and_then(|list| list.strip_suffix(']'))
        })
        .expect("generate must emit exactly 128 ids");
    let actual: Vec<i32> = ids.split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert_eq!(actual, reference.token_ids);
}
