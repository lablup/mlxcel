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

use std::collections::HashSet;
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

/// The identifiers `body` calls as functions (`name(` or `name::<`), not
/// counting a match that is the tail of a longer identifier or one inside a
/// line comment or string literal. A method call
/// keeps its dot (`.eval`) and an associated function keeps its type
/// (`Tokenizer::from_bytes`), so a free function name never matches a method
/// or constructor of the same name on an unrelated type. Module paths
/// (`mlxcel_core::zeros`, `mx::eval`) reduce to the bare name.
fn called_names(body: &str) -> Vec<(usize, &str)> {
    let is_ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = body.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let char_literal = i > 0 && b[i - 1] == b'\'' && b.get(i + 1) == Some(&b'\'');
        if b[i] == b'"' && !char_literal {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += 1 + usize::from(b[i] == b'\\');
            }
            i += 1;
            continue;
        }
        if !is_ident(b[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && is_ident(b[i]) {
            i += 1;
        }
        let rest = &body[i..];
        if rest.starts_with('(') || rest.starts_with("::<") {
            let method = start > 0 && b[start - 1] == b'.';
            let mut from = start - usize::from(method);
            if start >= 2 && &b[start - 2..start] == b"::" {
                let mut seg = start - 2;
                while seg > 0 && is_ident(b[seg - 1]) {
                    seg -= 1;
                }
                if b[seg].is_ascii_uppercase() {
                    from = seg;
                }
            }
            out.push((start, &body[from..i]));
        }
    }
    out
}

/// True when `body` calls one of `names` as a function.
fn calls_any(body: &str, names: &[String]) -> bool {
    called_names(body)
        .into_iter()
        .any(|(_, c)| names.iter().any(|f| f == c))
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
        // `fn name` quoted in a comment is not a definition.
        let line_start = src[..pos].rfind('\n').map_or(0, |i| i + 1);
        if src[line_start..pos].contains("//") {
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
    unguarded_tests_by(
        src,
        harness_fns,
        Some("batched_decode_harness::"),
        &[],
        None,
    )
}

/// The scan behind [`unguarded_tests`] and [`unguarded_eval_tests`].
///
/// `triggers` are the calls that make a test need the guard, `marker` is an
/// optional path prefix that does the same, and a test that calls one of
/// `guard_helpers` (non-test functions anywhere under `src/` that take the
/// guard for their caller) counts as guarded. With `helper_scope`, only
/// helpers defined inside those byte ranges are followed.
fn unguarded_tests_by(
    src: &str,
    triggers: &[String],
    marker: Option<&str>,
    guard_helpers: &[String],
    helper_scope: Option<&[std::ops::Range<usize>]>,
) -> Vec<(String, usize)> {
    let fns = parse_fns(src);
    let calls: Vec<Vec<(usize, &str)>> = fns
        .iter()
        .map(|f| called_names(&src[f.start..f.end]))
        .collect();
    let mut guards: HashSet<&str> = guard_helpers.iter().map(String::as_str).collect();
    guards.insert("mlx_test_guard");
    // This file's own guard-taking helpers, such as a `guard()` wrapper.
    loop {
        let before = guards.len();
        for (i, f) in fns.iter().enumerate() {
            if !f.is_test && calls[i].iter().any(|(_, c)| guards.contains(c)) {
                guards.insert(f.name.as_str());
            }
        }
        if guards.len() == before {
            break;
        }
    }
    let mut names: HashSet<&str> = triggers.iter().map(String::as_str).collect();
    // Offset of the first guard acquisition in the body; a guard helper itself
    // holds the guard from its first byte.
    let first_guard = |i: usize| {
        if guards.contains(fns[i].name.as_str()) {
            return Some(0);
        }
        calls[i]
            .iter()
            .find(|(_, c)| guards.contains(c))
            .map(|&(at, _)| at)
    };
    let first_trigger = |i: usize, names: &HashSet<&str>| {
        let body = &src[fns[i].start..fns[i].end];
        let call = calls[i]
            .iter()
            .find(|(_, c)| names.contains(c))
            .map(|&(at, _)| at);
        let mark = marker.and_then(|m| body.find(m));
        call.into_iter().chain(mark).min()
    };
    // Needs the guard and reaches a trigger before acquiring it: a test that
    // builds its weights first and calls a guard-taking helper afterwards
    // still runs MLX work unguarded.
    let unguarded = |i: usize, names: &HashSet<&str>| {
        first_trigger(i, names).is_some_and(|t| first_guard(i).is_none_or(|g| g > t))
    };
    loop {
        let before = names.len();
        for (i, f) in fns.iter().enumerate() {
            if !f.is_test
                && !f.name.starts_with('$')
                && helper_scope.is_none_or(|scope| scope.iter().any(|r| r.contains(&f.start)))
                && !names.contains(f.name.as_str())
                && unguarded(i, &names)
            {
                names.insert(f.name.as_str());
            }
        }
        if names.len() == before {
            break;
        }
    }
    fns.iter()
        .enumerate()
        .filter(|&(i, f)| f.is_test && unguarded(i, &names))
        .map(|(_, f)| {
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
    "audio/crossfade_timeline_tests.rs",
    "audio/feature_extractor.rs",
    "audio/fft.rs",
    "audio/gemma3n/feature_extractor.rs",
    "audio/gemma3n/xla.rs",
    "audio/inkling_dmel_tests.rs",
    "audio/inkling_processor_tests.rs",
    "audio/lfm3_audio/config_tests.rs",
    "audio/lfm3_audio/features_tests.rs",
    "audio/loudness_tests.rs",
    "audio/nemotron_h_nano_omni/feature_extractor.rs",
    "audio/overlap_chunks_tests.rs",
    "audio/phi4mm/config.rs",
    "audio/preprocessing_container.rs",
    "audio/preprocessing_resample.rs",
    "audio/preprocessing_tests.rs",
    "audio/qwen3_omni_moe/code2wav.rs",
    "audio/qwen3_omni_moe/mod.rs",
    "audio/qwen3_omni_moe/speech.rs",
    "audio/qwen3_omni_moe/speech_config_tests.rs",
    "audio/soft_clip_tests.rs",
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

// Every lib test that evaluates an MLX graph or reads an array back must hold
// `mlx_test_guard()` (issue #3660). MLX's CUDA command encoder is per stream
// and not thread safe, so two tests evaluating on the default GPU stream at
// once abort the lib test binary with "invalid memory registered when calling
// Gather::eval_gpu" under `cargo test --lib -- --test-threads=4`.

/// Calls that run an MLX graph or copy an array to the host. Building a graph
/// is lazy and does not need the guard; these are where the GPU work happens.
const EVAL_CALLS: &[&str] = &[
    "eval",
    ".eval",
    "try_eval",
    "eval_all",
    "async_eval",
    "item_f32",
    "item_i32",
    "item_i64",
    "item_bool",
    "array_to_raw_bytes",
    "try_array_to_raw_bytes",
    "array_evaluated_bytes",
    "array_to_vec_f32",
];

/// Paths under `src/` that belong to the binary crate or to another workspace
/// crate, where `crate::models::embedding_test_support` does not exist.
const OUTSIDE_LIB_CRATE: &[&str] = &["lib/", "bin/", "commands/", "main.rs", "main_tests.rs"];

/// `path:test` entries that evaluate without the guard on purpose. Keep it
/// empty unless a test provably never reaches a GPU stream.
const EVAL_GUARD_ALLOWLIST: &[&str] = &[];

/// Function names defined exactly once under `src/`, the only ones safe to
/// resolve across files by name.
fn defined_once(sources: &[(String, String)]) -> HashSet<String> {
    let mut count: std::collections::HashMap<String, usize> = Default::default();
    for (_, src) in sources {
        for f in parse_fns(src) {
            *count.entry(f.name).or_default() += 1;
        }
    }
    count
        .into_iter()
        .filter(|&(_, n)| n == 1)
        .map(|(name, _)| name)
        .collect()
}

/// Non-test functions that take the guard for their caller, such as a gate
/// helper shared by several files, found by iterating to a fixed point. Only
/// names defined once in the crate count here; a module's own `guard()`
/// wrapper is found per file by [`unguarded_tests_by`]. A test calling one of
/// them must not take the non-reentrant guard again.
fn guard_helpers(sources: &[(String, String)]) -> Vec<String> {
    let once = defined_once(sources);
    let mut helpers = vec!["mlx_test_guard".to_string()];
    let sources: Vec<_> = sources
        .iter()
        .filter(|(_, src)| src.contains("mlx_test_guard()"))
        .collect();
    let parsed: Vec<_> = sources.iter().map(|(_, src)| parse_fns(src)).collect();
    loop {
        let before = helpers.len();
        for ((_, src), fns) in sources.iter().copied().zip(&parsed) {
            for f in fns.iter().filter(|f| !f.is_test && once.contains(&f.name)) {
                if !helpers.contains(&f.name) && calls_any(&src[f.start..f.end], &helpers) {
                    helpers.push(f.name.clone());
                }
            }
        }
        if helpers.len() == before {
            return helpers;
        }
    }
}

/// [`EVAL_CALLS`] plus the non-test helpers in shared test-support modules (a
/// path with `test_support` in it, or a `testing.rs`) that reach one of them without taking the
/// guard, found by iterating to a fixed point. Tests call readback helpers
/// from those modules, which a same-file scan cannot see. Only names defined
/// once in the crate are followed, and other files not at all: names such as
/// `new`, `run` or `values` are too generic to resolve by name, and following
/// them flags CPU-only tests.
fn eval_triggers(sources: &[(String, String)], guard_helpers: &[String]) -> Vec<String> {
    let mut triggers: Vec<String> = EVAL_CALLS.iter().map(|s| s.to_string()).collect();
    let guards: HashSet<&str> = guard_helpers.iter().map(String::as_str).collect();
    let once = defined_once(sources);
    let mut helpers: Vec<(String, Vec<(usize, &str)>)> = Vec::new();
    for (_, src) in sources
        .iter()
        .filter(|(rel, _)| rel.contains("test_support") || rel.ends_with("testing.rs"))
    {
        for f in parse_fns(src)
            .into_iter()
            .filter(|f| once.contains(&f.name))
        {
            let body = &src[f.start..f.end];
            let calls = called_names(body);
            if !(f.is_test
                || f.name.starts_with('$')
                || guards.contains(f.name.as_str())
                || body.contains("mlx_test_guard()")
                || calls.iter().any(|(_, c)| guards.contains(c)))
            {
                helpers.push((f.name, calls));
            }
        }
    }
    let mut known: HashSet<String> = triggers.iter().cloned().collect();
    loop {
        let before = known.len();
        for (name, calls) in &helpers {
            if !known.contains(name) && calls.iter().any(|(_, c)| known.contains(*c)) {
                known.insert(name.clone());
                triggers.push(name.clone());
            }
        }
        if known.len() == before {
            return triggers;
        }
    }
}

/// Byte ranges of `src` that hold test-only code: the whole file for a test or
/// test-support module, otherwise each `#[cfg(test)] mod` block. Helpers are
/// followed only there; a production function in the same file (a config
/// estimator, a loader) is not a test helper, and following it by name flags
/// CPU-only tests.
fn test_only_ranges(rel: &str, src: &str) -> Vec<std::ops::Range<usize>> {
    let stem = rel.rsplit('/').next().unwrap_or(rel);
    if stem.ends_with("tests.rs") || rel.contains("test_support") || stem == "testing.rs" {
        return std::iter::once(0..src.len()).collect();
    }
    src.match_indices("#[cfg(test)]")
        .filter_map(|(at, _)| {
            let rest = src[at..].trim_start_matches("#[cfg(test)]").trim_start();
            let is_mod = rest.starts_with("mod ") || rest.starts_with("pub(crate) mod ");
            let open = at + src[at..].find('{')?;
            let semi = src[at..].find(';').map(|n| at + n);
            (is_mod && semi.is_none_or(|semi| semi > open))
                .then(|| body_end(src, open).map(|end| open..end))
                .flatten()
        })
        .collect()
}

/// `(function name, 1-based line)` for each test that touches MLX arrays,
/// directly, through a test helper in the same file, or through one of
/// `triggers`, before holding the guard.
fn unguarded_eval_tests(
    rel: &str,
    src: &str,
    triggers: &[String],
    guard_helpers: &[String],
) -> Vec<(String, usize)> {
    let scope = test_only_ranges(rel, src);
    unguarded_tests_by(src, triggers, None, guard_helpers, Some(&scope))
}

#[test]
fn mlx_evaluating_lib_tests_take_mlx_test_guard() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&root, &mut files);
    files.sort();
    let sources: Vec<(String, String)> = files
        .iter()
        .filter_map(|file| {
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            if OUTSIDE_LIB_CRATE.iter().any(|p| rel.starts_with(p)) {
                return None;
            }
            let src = fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
            Some((rel, src))
        })
        .collect();
    let helpers = guard_helpers(&sources);
    let triggers = eval_triggers(&sources, &helpers);

    let mut missing = Vec::new();
    for (rel, src) in sources.iter().filter(|(_, src)| src.contains("#[test]")) {
        for (name, line) in unguarded_eval_tests(rel, src, &triggers, &helpers) {
            if !EVAL_GUARD_ALLOWLIST.contains(&format!("{rel}:{name}").as_str()) {
                missing.push(format!("src/{rel}:{line} {name}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "{} test(s) evaluate MLX arrays without \
         `let _guard = crate::models::embedding_test_support::mlx_test_guard();` \
         as their first statement (issue #3660):\n{}",
        missing.len(),
        missing.join("\n")
    );
}

#[test]
fn eval_scanner_flags_readbacks_and_accepts_guard_helpers() {
    let src = r#"
fn readback(x: &MlxArray) -> f32 {
    mlxcel_core::item_f32(x)
}

fn guard() -> MlxTestGuard {
    crate::models::embedding_test_support::mlx_test_guard()
}

#[test]
fn evaluates() {
    let x = mlxcel_core::from_slice_f32(&[1.0], &[1]);
    mlxcel_core::eval(&x);
}

#[test]
fn reads_back_through_a_helper() {
    readback(&mlxcel_core::ones(&[1], F32));
}

#[test]
fn evaluates_with_a_method_call() {
    cache.eval();
}

#[test]
fn guarded() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    mlxcel_core::eval(&x);
}

#[test]
fn guarded_by_a_module_wrapper() {
    let _guard = guard();
    mlxcel_core::eval(&x);
}

#[test]
fn cpu_only() {
    let _ = mlxcel_core::add(&a, &b);
    let _ = re_eval(&a) + model.evaluate(&a) + Tokenizer::from_bytes(&b);
    // eval(&a) in a comment, and "eval(" in a string, are not calls.
    let label = "eval(";
}
"#;
    // A readback helper in a shared test-support file counts as a trigger in
    // every other file, while a production function of the same shape does not.
    let support = "pub(crate) fn to_vec_f32(x: &MlxArray) -> Vec<f32> {\n    \
                   bytes(mlxcel_core::array_to_raw_bytes(x))\n}\n";
    let production = "pub(crate) fn forward_logits(x: &MlxArray) {\n    eval(x);\n}\n";
    let sources = vec![
        ("models/x_tests.rs".to_string(), src.to_string()),
        ("models/x_test_support.rs".to_string(), support.to_string()),
        ("models/x.rs".to_string(), production.to_string()),
    ];
    let helpers = guard_helpers(&sources);
    assert!(helpers.contains(&"guard".to_string()));
    let triggers = eval_triggers(&sources, &helpers);
    assert!(triggers.contains(&"to_vec_f32".to_string()));
    assert!(!triggers.contains(&"forward_logits".to_string()));
    let other = "#[test]\nfn a() {\n    to_vec_f32(&x);\n}\n#[test]\nfn b() {\n    forward_logits(&x);\n}\n";
    let hits: Vec<String> = unguarded_eval_tests("models/y_tests.rs", other, &triggers, &helpers)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(hits, ["a"]);
    let hits: Vec<String> = unguarded_eval_tests("models/x_tests.rs", src, &triggers, &helpers)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(
        hits,
        [
            "evaluates",
            "reads_back_through_a_helper",
            "evaluates_with_a_method_call"
        ]
    );

    // In a production file only the `#[cfg(test)]` module is test code: a
    // production function that touches MLX is not followed by name.
    let production = "pub fn estimate(cfg: &Config) -> u64 {\n    mlxcel_core::eval(&w);\n    0\n}\n\
                      #[cfg(test)]\nmod tests {\n    fn tiny() {\n        mlxcel_core::eval(&w);\n    }\n\
                      #[test]\n    fn cpu() {\n        estimate(&cfg);\n    }\n\
                      #[test]\n    fn gpu() {\n        tiny();\n    }\n}\n";
    let hits: Vec<String> = unguarded_eval_tests("models/x.rs", production, &triggers, &helpers)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(hits, ["gpu"]);
}

// A test may hold both process-wide test locks: `mlx_test_guard()` and
// `env_lock()`. They are non-reentrant mutexes, so taking them in opposite
// orders in two tests deadlocks a multithreaded lib test run (issue #4670).
// The order is `mlx_test_guard()` first everywhere, with `ScopedEnv` after
// `env_lock()` so the environment is restored while the lock is held.

/// Names by which a source acquires the crate-wide env lock: `env_lock`
/// itself plus any `use ... env_lock as ALIAS` alias in the same file.
fn env_lock_names(src: &str) -> Vec<String> {
    let mut names = vec!["env_lock".to_string()];
    for (pos, _) in src.match_indices("env_lock as ") {
        let rest = &src[pos + "env_lock as ".len()..];
        let alias: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !alias.is_empty() && !names.contains(&alias) {
            names.push(alias);
        }
    }
    names
}

/// [`env_lock_names`] plus the non-test helpers defined once in the crate that
/// acquire the env lock for their caller, found by iterating to a fixed point.
/// A helper hidden behind a qualified call (`Type::helper()`) is not resolved
/// by name and must be checked at its own definition instead.
fn env_lock_helpers(sources: &[(String, String)]) -> Vec<String> {
    let once = defined_once(sources);
    let mut names: Vec<String> = Vec::new();
    for (_, src) in sources {
        for name in env_lock_names(src) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    let parsed: Vec<_> = sources.iter().map(|(_, src)| parse_fns(src)).collect();
    loop {
        let before = names.len();
        for ((_, src), fns) in sources.iter().zip(&parsed) {
            for f in fns.iter().filter(|f| !f.is_test && once.contains(&f.name)) {
                if !names.contains(&f.name) && calls_any(&src[f.start..f.end], &names) {
                    names.push(f.name.clone());
                }
            }
        }
        if names.len() == before {
            return names;
        }
    }
}

/// `(function name, 1-based line)` for each function that calls an env-lock
/// name before calling a `mlx_test_guard` name. Both lists include the
/// helpers that acquire the lock for their caller, so a lock taken through a
/// helper counts too.
fn reversed_lock_order(
    src: &str,
    guard_names: &[String],
    env_names: &[String],
) -> Vec<(String, usize)> {
    let mut envs: Vec<String> = env_names.to_vec();
    for name in env_lock_names(src) {
        if !envs.contains(&name) {
            envs.push(name);
        }
    }
    let mut hits = Vec::new();
    for f in parse_fns(src) {
        let calls = called_names(&src[f.start..f.end]);
        let first_guard = calls
            .iter()
            .find(|(_, c)| guard_names.iter().any(|g| g == c))
            .map(|&(at, _)| at);
        let first_env = calls
            .iter()
            .find(|(_, c)| envs.iter().any(|e| e == c))
            .map(|&(at, _)| at);
        if let (Some(guard), Some(env)) = (first_guard, first_env)
            && env < guard
        {
            let line = src[..f.start].bytes().filter(|&c| c == b'\n').count() + 1;
            hits.push((f.name.clone(), line));
        }
    }
    hits
}

#[test]
fn env_lock_is_taken_after_mlx_test_guard() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    collect_rs_files(&root, &mut files);
    files.sort();
    let sources: Vec<(String, String)> = files
        .iter()
        .filter_map(|file| {
            let rel = file
                .strip_prefix(&root)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            if OUTSIDE_LIB_CRATE.iter().any(|p| rel.starts_with(p)) {
                return None;
            }
            let src = fs::read_to_string(file)
                .unwrap_or_else(|e| panic!("failed to read {}: {e}", file.display()));
            Some((rel, src))
        })
        .collect();
    let guards = guard_helpers(&sources);
    let envs = env_lock_helpers(&sources);

    let mut missing = Vec::new();
    for (rel, src) in &sources {
        if !src.contains("env_lock") {
            continue;
        }
        for (name, line) in reversed_lock_order(src, &guards, &envs) {
            missing.push(format!("src/{rel}:{line} {name}"));
        }
    }
    assert!(
        missing.is_empty(),
        "{} function(s) take `env_lock()` before `mlx_test_guard()`; \
         take `let _guard = crate::models::embedding_test_support::mlx_test_guard();` \
         first, then `env_lock()`, then `ScopedEnv` (issue #4670):\n{}",
        missing.len(),
        missing.join("\n")
    );
}

#[test]
fn lock_order_scanner_flags_a_reversed_pair_and_accepts_the_documented_order() {
    let src = r#"
#[test]
fn reversed() {
    let _env = crate::test_support::env_lock::env_lock();
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
}

#[test]
fn ordered() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _env = crate::test_support::env_lock::env_lock();
}

#[test]
fn reversed_through_a_helper() {
    let _env = env_lock();
    let _guard = guard();
}

fn guard() -> MlxTestGuard {
    crate::models::embedding_test_support::mlx_test_guard()
}

#[test]
fn only_one_lock() {
    let _env = env_lock();
}
"#;
    let sources = vec![("models/x_tests.rs".to_string(), src.to_string())];
    let guards = guard_helpers(&sources);
    let envs = env_lock_helpers(&sources);
    assert!(guards.contains(&"guard".to_string()));
    let hits: Vec<String> = reversed_lock_order(src, &guards, &envs)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(hits, ["reversed", "reversed_through_a_helper"]);

    // A `use ... env_lock as ALIAS` alias is followed too.
    let aliased = "use crate::test_support::env_lock::env_lock as lock_env;\n#[test]\nfn alias_reversed() {\n    let _env = lock_env();\n    let _guard = mlx_test_guard();\n}\n";
    let hits: Vec<String> = reversed_lock_order(aliased, &guards, &envs)
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    assert_eq!(hits, ["alias_reversed"]);
}
