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

use super::*;
use crate::musicgen::testing::{STUB, stub_checkpoint};

fn with_config(text: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a directory");
    std::fs::write(dir.path().join("config.json"), text).expect("write");
    dir
}

#[test]
fn the_table_decides_what_is_a_music_checkpoint() {
    let dir = stub_checkpoint();
    let found = detect_music_family_in(dir.path(), &[STUB]).map(|family| family.name);
    assert_eq!(found, Some("stub"));
    assert_eq!(detect_music_family(dir.path()), None);
}

#[test]
fn other_directories_are_not_music_checkpoints() {
    for text in [r#"{"model_type": "llama"}"#, r#"{"model": 3}"#, "[]", "{"] {
        assert_eq!(
            detect_music_family(with_config(text).path()),
            None,
            "{text}"
        );
    }
    assert_eq!(detect_music_family(Path::new("/nonexistent")), None);
}

#[test]
fn text_paths_name_the_music_command() {
    let dir = with_config(r#"{"model": "ace-music-v1-flash"}"#);
    assert_eq!(detect_music_family(dir.path()), Some("ace_music"));
    let direct = music_checkpoint_redirect_error(dir.path()).expect("a redirect");
    let detected = crate::models::get_model_type(dir.path()).expect_err("not a text model");
    for error in [direct, detected] {
        let text = error.to_string();
        assert!(text.contains("(ace_music)"), "{text}");
        assert!(text.contains("mlxcel generate-music"), "{text}");
    }
}
