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

//! Every `#[test]` that drives `batched_decode_harness` must take
//! `mlx_test_guard()` (issue #3567).
//!
//! The harness runs model-owned multistep paths that abort the lib test binary
//! in `cudaStreamEndCapture` when two such tests run in parallel. The guard is
//! a non-reentrant `Mutex` and is deliberately not taken inside the harness, so
//! every caller takes it as the first statement of the test. This scan lists
//! each `#[test]` function under `src/` whose body drives the harness, directly
//! or through a same-file helper, without `mlx_test_guard()`. Macro-generated
//! tests (`fn $name`) are checked at the macro definition.
//!
//! It is a plain text scan with no crate dependencies. Braces inside string,
//! char and comment text are skipped while matching the function body.

use std::fs;
use std::path::{Path, PathBuf};

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("failed to read directory {}: {e}", dir.display()));
    for entry in entries {
        let entry =
            entry.unwrap_or_else(|e| panic!("directory entry under {}: {e}", dir.display()));
        let file_type = entry
            .file_type()
            .unwrap_or_else(|e| panic!("failed to stat {}: {e}", entry.path().display()));
        let path = entry.path();
        if file_type.is_dir() {
            collect_rs_files(&path, out);
        } else if file_type.is_file() && path.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(path);
        }
    }
}

/// Returns the byte index one past the `}` closing the first `{` at or after
/// `start`, or `None` when the braces do not balance.
fn body_end(src: &str, start: usize) -> Option<usize> {
    let b = src.as_bytes();
    let mut i = start;
    let mut depth = 0usize;
    let mut seen_open = false;
    while i < b.len() {
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b'\'' => {
                // Char literal such as '{' or '\n'; lifetimes have no closing quote
                // within three bytes.
                if b.get(i + 2) == Some(&b'\'') {
                    i += 2;
                } else if b.get(i + 1) == Some(&b'\\') && b.get(i + 3) == Some(&b'\'') {
                    i += 3;
                }
            }
            b'{' => {
                depth += 1;
                seen_open = true;
            }
            b'}' => {
                depth = depth.checked_sub(1)?;
                if seen_open && depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// True when `body` calls one of `names` as a function (`name(` or `name::<`),
/// not preceded by an identifier character.
fn calls_any(body: &str, names: &[String]) -> bool {
    names.iter().any(|f| {
        body.match_indices(f.as_str()).any(|(i, _)| {
            let before_ok = body[..i]
                .chars()
                .next_back()
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
            let rest = &body[i + f.len()..];
            before_ok && (rest.starts_with('(') || rest.starts_with("::<"))
        })
    })
}

/// One parsed `fn`: name, byte range of its body, and whether `#[test]`
/// directly precedes it.
struct FnItem {
    name: String,
    start: usize,
    end: usize,
    is_test: bool,
}

fn parse_fns(src: &str) -> Vec<FnItem> {
    let mut out = Vec::new();
    for (pos, _) in src.match_indices("fn ") {
        if src[..pos]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            continue;
        }
        let name: String = src[pos + 3..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
            .collect();
        if name.is_empty() {
            continue;
        }
        let rest = &src[pos..];
        let (Some(open), semi) = (rest.find('{'), rest.find(';')) else {
            continue;
        };
        if semi.is_some_and(|s| s < open) {
            continue;
        }
        let Some(end) = body_end(src, pos + open) else {
            continue;
        };
        let line_start = src[..pos].rfind('\n').map_or(0, |i| i + 1);
        let mut head = src[..line_start].trim_end();
        let mut is_test = false;
        // Walk up the attribute and comment lines directly above the fn.
        while let Some(line) = head.lines().next_back().map(str::trim) {
            if line == "#[test]" {
                is_test = true;
            } else if !(line.starts_with("#[") || line.starts_with("//")) {
                break;
            }
            head = head[..head.len() - line.len()].trim_end();
        }
        out.push(FnItem {
            name,
            start: pos + open,
            end,
            is_test,
        });
    }
    out
}

/// `(function name, 1-based line)` for each unguarded test.
///
/// A test counts as driving the harness when it calls a harness function
/// directly, or calls a non-test helper in the same file that does and does not
/// take the guard itself (found by iterating to a fixed point). A helper that
/// takes the guard is the one place that holds it, so its callers are fine.
fn unguarded_tests(src: &str, harness_fns: &[String]) -> Vec<(String, usize)> {
    let fns = parse_fns(src);
    let mut names: Vec<String> = harness_fns.to_vec();
    loop {
        let before = names.len();
        for f in fns
            .iter()
            .filter(|f| !f.is_test && !f.name.starts_with('$'))
        {
            let body = &src[f.start..f.end];
            if !names.contains(&f.name)
                && (body.contains("batched_decode_harness::") || calls_any(body, &names))
                && !body.contains("mlx_test_guard()")
            {
                names.push(f.name.clone());
            }
        }
        if names.len() == before {
            break;
        }
    }
    fns.iter()
        .filter(|f| f.is_test)
        .filter(|f| {
            let body = &src[f.start..f.end];
            (body.contains("batched_decode_harness::") || calls_any(body, &names))
                && !body.contains("mlx_test_guard()")
        })
        .map(|f| {
            let line = src[..f.start].bytes().filter(|&c| c == b'\n').count() + 1;
            (f.name.clone(), line)
        })
        .collect()
}

#[test]
fn batched_decode_harness_tests_take_mlx_test_guard() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    collect_rs_files(&root.join("src"), &mut files);
    files.sort();

    let harness_src = fs::read_to_string(root.join("src/models/batched_decode_harness.rs"))
        .expect("failed to read the batched decode harness");
    let harness_fns: Vec<String> = harness_src
        .split("pub(crate) fn ")
        .skip(1)
        .map(|rest| {
            rest.chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect()
        })
        .collect();
    assert!(!harness_fns.is_empty(), "no harness functions found");

    let mut missing = Vec::new();
    for file in &files {
        let src = fs::read_to_string(file)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
        let rel = file
            .strip_prefix(root)
            .unwrap_or(file)
            .display()
            .to_string();
        for (name, line) in unguarded_tests(&src, &harness_fns) {
            missing.push(format!("{rel}:{line} {name}"));
        }
    }

    assert!(
        missing.is_empty(),
        "{} test(s) call batched_decode_harness without \
         `let _guard = crate::models::embedding_test_support::mlx_test_guard();` \
         as their first statement (issue #3567):\n{}",
        missing.len(),
        missing.join("\n")
    );
}

#[test]
fn scanner_flags_unguarded_and_accepts_guarded() {
    let src = r#"
#[test]
fn bad() {
    let s = "}";
    crate::models::batched_decode_harness::run();
}

#[test]
fn good() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    crate::models::batched_decode_harness::run();
}

#[test]
fn unrelated() {
    other();
}
"#;
    let hits = unguarded_tests(src, &["run_it".to_string()]);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0, "bad");

    let helper = "fn helper() {\n    run_it();\n}\n#[test]\nfn via() {\n    helper();\n}\n";
    assert_eq!(unguarded_tests(helper, &["run_it".to_string()]).len(), 1);

    let unqualified = "#[test]\nfn bare() {\n    run_it(&m);\n}\n";
    assert_eq!(
        unguarded_tests(unqualified, &["run_it".to_string()]).len(),
        1
    );
}

// Review CPU-only audio modules explicitly. New files default to guarded even
// when a helper hides all the MLX calls from the test body.
const CPU_ONLY_AUDIO: &[&str] = &[
    "audio/config.rs",
    "audio/feature_extractor.rs",
    "audio/fft.rs",
    "audio/gemma3n/feature_extractor.rs",
    "audio/gemma3n/xla.rs",
    "audio/inkling_dmel_tests.rs",
    "audio/inkling_processor_tests.rs",
    "audio/lfm3_audio/config_tests.rs",
    "audio/lfm3_audio/features_tests.rs",
    "audio/nemotron_h_nano_omni/feature_extractor.rs",
    "audio/phi4mm/config.rs",
    "audio/preprocessing_container.rs",
    "audio/preprocessing_resample.rs",
    "audio/preprocessing_tests.rs",
    "audio/qwen3_omni_moe/code2wav.rs",
    "audio/qwen3_omni_moe/mod.rs",
    "audio/qwen3_omni_moe/speech.rs",
    "audio/qwen3_omni_moe/speech_config_tests.rs",
    "audio/stage_probe.rs",
    "audio/wav_writer.rs",
    "audio/whisper_mel.rs",
];

fn missing_audio_guards(module: &Path, src: &str) -> Vec<String> {
    if CPU_ONLY_AUDIO.iter().any(|path| module == Path::new(path)) {
        return Vec::new();
    }
    parse_fns(src)
        .into_iter()
        .filter(|f| f.is_test)
        .filter(|f| {
            !src[f.start + 1..f.end].trim_start().starts_with(
                "let _guard = crate::models::embedding_test_support::mlx_test_guard();",
            )
        })
        .map(|f| format!("{}: {}", module.display(), f.name))
        .collect()
}

#[test]
fn audio_gpu_modules_take_mlx_test_guard_before_touching_arrays() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&root.join("audio"), &mut files);
    files.push(root.join("decision/d1_omni/audio_tests.rs"));
    files.push(root.join("loading/vlm_falcon_ocr_tests.rs"));
    files.sort();
    let mut missing = Vec::new();
    for file in files {
        let src = fs::read_to_string(&file)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
        missing.extend(missing_audio_guards(
            file.strip_prefix(&root).unwrap(),
            &src,
        ));
    }
    assert!(missing.is_empty(), "unguarded audio tests: {missing:#?}");
}

#[test]
fn new_audio_module_cannot_dispatch_before_taking_the_guard() {
    let src = r#"
#[test]
fn allocates_without_guard() {
    MlxArray::zeros(&[1], Dtype::Float32);
}

#[test]
fn takes_guard_too_late() {
    run_audio_model();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
}

#[test]
fn guards_before_dispatch() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    run_audio_model();
}
"#;
    let module = Path::new("audio/future/encoder.rs");
    assert_eq!(
        missing_audio_guards(module, src),
        [
            format!("{}: allocates_without_guard", module.display()),
            format!("{}: takes_guard_too_late", module.display()),
        ]
    );
}
