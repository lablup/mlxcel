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

const FILES: [&str; 10] = [
    "lm/config.json",
    "lm/tokenizer.json",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "lm/model.safetensors",
    "dit/config.json",
    "dit/weights.safetensors",
    "dit/tokenizer/tokenizer.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
];

fn write(root: &Path, file: &str, text: &str) {
    let path = root.join(file);
    std::fs::create_dir_all(path.parent().expect("a parent")).expect("create");
    std::fs::write(path, text).expect("write");
}

fn complete() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a directory");
    for file in FILES {
        write(dir.path(), file, "{}");
    }
    dir
}

fn lm(name: &str) -> MusicLoadOptions {
    MusicLoadOptions {
        lm_variant: Some(name.to_string()),
        loop_depth: None,
    }
}

fn error(root: &Path, options: &MusicLoadOptions) -> String {
    Checkpoint::open(root, options)
        .expect_err("must be refused")
        .to_string()
}

#[test]
fn a_complete_checkpoint_opens_without_a_drafter() {
    let dir = complete();
    let found = Checkpoint::open(dir.path(), &MusicLoadOptions::default()).expect("complete");
    assert_eq!(found.lm, dir.path().join("lm"));
    assert_eq!(found.decoder, dir.path().join("decoder"));
}

#[test]
fn each_missing_file_is_named() {
    for file in FILES {
        let dir = complete();
        std::fs::remove_file(dir.path().join(file)).expect("remove");
        let text = error(dir.path(), &MusicLoadOptions::default());
        assert!(text.ends_with(&format!("missing: {file}")), "{text}");
    }
}

#[test]
fn all_missing_files_are_named_at_once() {
    let dir = tempfile::tempdir().expect("a directory");
    let text = error(dir.path(), &MusicLoadOptions::default());
    for file in FILES {
        assert!(text.contains(file), "{file} is not in {text}");
    }
    assert!(!text.contains("drafter"), "{text}");
}

#[test]
fn sharded_weights_need_every_shard() {
    let dir = complete();
    std::fs::remove_file(dir.path().join("lm/model.safetensors")).expect("remove");
    write(
        dir.path(),
        "lm/model.safetensors.index.json",
        r#"{"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}"#,
    );
    write(dir.path(), "lm/one.safetensors", "");
    let text = error(dir.path(), &MusicLoadOptions::default());
    assert!(text.ends_with("missing: lm/two.safetensors"), "{text}");
    write(dir.path(), "lm/two.safetensors", "");
    Checkpoint::open(dir.path(), &MusicLoadOptions::default()).expect("complete");
}

#[test]
fn the_other_language_models_can_be_picked_when_present() {
    let dir = complete();
    for name in ["lm-mlx-8bit", "lm-mlx-4bit"] {
        let text = error(dir.path(), &lm(name));
        assert!(
            text.contains("has no") && text.contains("usable here: lm"),
            "{text}"
        );
        for file in &FILES[..5] {
            write(dir.path(), &file.replacen("lm", name, 1), "{}");
        }
        let found = Checkpoint::open(dir.path(), &lm(name)).expect("picked");
        assert_eq!(found.lm, dir.path().join(name));
    }
    // A picked model is checked like the default one.
    std::fs::remove_file(dir.path().join("lm-mlx-4bit/tokenizer.json")).expect("remove");
    let text = error(dir.path(), &lm("lm-mlx-4bit"));
    assert!(
        text.ends_with("missing: lm-mlx-4bit/tokenizer.json"),
        "{text}"
    );
}

#[test]
fn vllm_formats_are_refused_even_when_present() {
    let dir = complete();
    for name in VLLM_LMS {
        write(dir.path(), &format!("{name}/config.json"), "{}");
        let text = error(dir.path(), &lm(name));
        assert!(
            text.contains(name) && text.contains("vLLM format"),
            "{text}"
        );
        assert!(text.ends_with("usable here: lm"), "{text}");
    }
}

#[test]
fn unknown_names_list_what_is_there() {
    let dir = complete();
    for name in ["lm-mlx-2bit", "", "../lm", "dit"] {
        let text = error(dir.path(), &lm(name));
        assert!(text.contains("unknown language model"), "{text}");
        assert!(text.ends_with("usable here: lm"), "{text}");
    }
}

#[test]
fn the_loop_depth_is_one_to_three() {
    let dir = complete();
    let open = |depth| {
        let options = MusicLoadOptions {
            lm_variant: None,
            loop_depth: Some(depth),
        };
        Checkpoint::open(dir.path(), &options)
    };
    for depth in 1..=3 {
        open(depth).expect("supported");
    }
    for depth in [0, 4] {
        let text = open(depth).expect_err("refused").to_string();
        assert_eq!(text, format!("the loop depth must be 1 to 3, got {depth}"));
    }
}

#[test]
fn the_precision_is_the_language_models_own() {
    let dir = complete();
    let found = Checkpoint::open(dir.path(), &MusicLoadOptions::default()).expect("complete");
    // What the root config of the 8-bit conversion still says.
    write(
        dir.path(),
        "config.json",
        r#"{"components": {"lm": {"precision": "bf16"}}}"#,
    );
    for (text, precision) in [
        ("{}", TextEncoderPrecision::Bf16),
        (
            r#"{"quantization": {"bits": 8}}"#,
            TextEncoderPrecision::Bits8,
        ),
        (
            r#"{"quantization": {"bits": 4}}"#,
            TextEncoderPrecision::Bits4,
        ),
    ] {
        write(dir.path(), "lm/config.json", text);
        assert_eq!(found.precision().expect("a precision"), precision);
    }
    write(
        dir.path(),
        "lm/config.json",
        r#"{"quantization": {"bits": 6}}"#,
    );
    found.precision().expect_err("no such text encoder");
}
