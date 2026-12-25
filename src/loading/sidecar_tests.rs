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

//! Each stop-token reader continues without a file it refuses, and says so
//! once (issue #4451).

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use mlxcel_core::weights::MAX_CONFIG_JSON_BYTES;

use super::MAX_TOKENIZER_JSON_BYTES;
use crate::distributed::test_log::Log;
use crate::loading::{read_eos_token_ids, read_generation_config_defaults};

/// A Gemma 3 config, whose family stop token is looked up in the tokenizer.
const GEMMA3: &str = r#"{"model_type": "gemma3_text"}"#;
const END_OF_TURN: &str = r#"{"added_tokens_decoder": {"106": {"content": "<end_of_turn>"}}}"#;

/// Valid JSON that a reader without a limit would parse: `json`, then spaces
/// up to `len` bytes. Not a sparse file, because its NUL bytes would fail to
/// parse and hide a missing limit.
fn write_padded(path: &Path, json: &str, len: u64) {
    let mut file = File::create(path).expect("create");
    file.write_all(json.as_bytes()).expect("json");
    let padding = usize::try_from(len).expect("fits") - json.len();
    file.write_all(&vec![b' '; padding]).expect("padding");
}

fn warnings(log: &Log, file: &str) -> usize {
    log.text()
        .lines()
        .filter(|line| line.contains("WARN") && line.contains(file))
        .count()
}

/// `json` in `file` resolves `ids` at the limit, and nothing one byte above it.
#[track_caller]
fn assert_bounded(file: &str, json: &str, others: &[(&str, &str)], ids: &[i32]) {
    for (len, expected, warned) in [
        (MAX_CONFIG_JSON_BYTES, ids, 0),
        (MAX_CONFIG_JSON_BYTES + 1, &[][..], 1),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        for (name, contents) in others {
            fs::write(dir.path().join(name), contents).expect("write sidecar");
        }
        write_padded(&dir.path().join(file), json, len);
        let (log, _guard) = Log::collect();
        assert_eq!(read_eos_token_ids(dir.path()), expected, "{len} bytes");
        // A second load of the same directory does not repeat the warning.
        assert_eq!(read_eos_token_ids(dir.path()), expected, "{len} bytes");
        assert_eq!(warnings(&log, file), warned, "{}", log.text());
    }
}

#[test]
fn generation_config_is_bounded() {
    assert_bounded(
        "generation_config.json",
        r#"{"eos_token_id": 7}"#,
        &[],
        &[7],
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("generation_config.json");
    write_padded(&path, r#"{"top_k": 3}"#, MAX_CONFIG_JSON_BYTES + 1);
    assert_eq!(read_generation_config_defaults(dir.path()).top_k, None);
}

#[test]
fn config_is_bounded() {
    assert_bounded("config.json", r#"{"eos_token_id": 7}"#, &[], &[7]);
}

#[test]
fn tokenizer_config_is_bounded() {
    assert_bounded("tokenizer_config.json", r#"{"eos_token_id": 7}"#, &[], &[7]);
}

/// The two readers of the family lookup: the `model_type` in `config.json`,
/// and `added_tokens_decoder` in `tokenizer_config.json`.
#[test]
fn the_family_lookup_is_bounded() {
    assert_bounded(
        "config.json",
        GEMMA3,
        &[("tokenizer_config.json", END_OF_TURN)],
        &[106],
    );
    assert_bounded(
        "tokenizer_config.json",
        END_OF_TURN,
        &[("config.json", GEMMA3)],
        &[106],
    );
}

const TOKENIZER_JSON: &str = r#"{"added_tokens": [{"id": 106, "content": "<end_of_turn>"}]}"#;

/// Gemma 3n ships 33 MB, twice the limit of the config files.
#[test]
fn a_large_tokenizer_json_still_resolves_its_stop_tokens() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("config.json"), GEMMA3).expect("config");
    write_padded(
        &dir.path().join("tokenizer.json"),
        TOKENIZER_JSON,
        33 * 1024 * 1024,
    );
    let (log, _guard) = Log::collect();
    assert_eq!(read_eos_token_ids(dir.path()), vec![106]);
    assert_eq!(warnings(&log, dir.path().to_str().unwrap()), 0);
}

/// A sparse file, so the test writes next to nothing.
#[test]
fn an_oversized_tokenizer_json_is_refused_with_one_warning() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::write(dir.path().join("config.json"), GEMMA3).expect("config");
    let mut file = File::create(dir.path().join("tokenizer.json")).expect("create");
    file.write_all(TOKENIZER_JSON.as_bytes()).expect("json");
    file.set_len(MAX_TOKENIZER_JSON_BYTES + 1).expect("sparse");
    let (log, _guard) = Log::collect();
    assert!(read_eos_token_ids(dir.path()).is_empty());
    assert!(read_eos_token_ids(dir.path()).is_empty());
    assert_eq!(warnings(&log, "tokenizer.json"), 1, "{}", log.text());
}

#[test]
fn a_directory_in_place_of_a_file_is_refused_with_a_warning() {
    let dir = tempfile::tempdir().expect("tempdir");
    fs::create_dir(dir.path().join("generation_config.json")).expect("directory");
    let (log, _guard) = Log::collect();
    read_generation_config_defaults(dir.path());
    assert_eq!(
        warnings(&log, "generation_config.json"),
        1,
        "{}",
        log.text()
    );
}

#[cfg(unix)]
#[test]
fn a_newline_in_the_path_cannot_forge_a_log_line() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model = dir.path().join("model\nERROR forged");
    fs::create_dir_all(model.join("generation_config.json")).expect("directory");
    let (log, _guard) = Log::collect();
    read_generation_config_defaults(&model);
    assert_eq!(log.text().lines().count(), 1, "{}", log.text());
}

#[test]
fn missing_files_give_no_warning() {
    let dir = tempfile::tempdir().expect("tempdir");
    // With a family that has stop tokens, every reader looks for its file.
    fs::write(dir.path().join("config.json"), GEMMA3).expect("config");
    let (log, _guard) = Log::collect();
    assert!(read_eos_token_ids(dir.path()).is_empty());
    assert_eq!(warnings(&log, "json"), 0, "{}", log.text());
}
