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

//! CLI handler for `mlxcel inspect`.
//!
//! Read-only entry point that surfaces the unified memory estimator
//! (issue #56, epic #52 capstone). Prints the byte breakdown for
//! weights / KV cache / runtime activation headroom / total vs
//! available unified memory, then exits without loading the model.
//!
//! Used by: operators sizing a model for a given host before
//! launching `mlxcel generate` or `mlxcel serve`.

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result, anyhow};

use mlxcel::cli::style;
use mlxcel::cli::turbo_args::resolve_kv_cache_mode;
use mlxcel::downloader::{
    ModelSourceOptions, resolve_model_source_quietly_with_options,
    resolve_model_source_with_options,
};
use mlxcel::memory_estimate::{
    InspectReport, QuantHint, estimate_total_memory, format_estimate, inspect_family_slug,
    inspect_per_slot_overhead_bytes, raw_model_type_from_config,
};

use crate::InspectArgs;

/// Run the `mlxcel inspect` subcommand.
pub(crate) fn run_inspect(mut args: InspectArgs) -> Result<()> {
    // Resolve `-m` into a concrete model directory (epic #92, issue #94): an
    // existing path is used as-is (byte-identical to the pre-#94 behavior),
    // while an `owner/name` HuggingFace repo-id is reused from the legacy CWD /
    // HF cache / mlxcel store or, for the human-readable banner path, auto-
    // downloaded into the mlxcel store. JSON mode is offline and quiet so stdout
    // remains a single JSON object; a cache miss is reported through the normal
    // error path instead of interleaving downloader progress with the report. On
    // success `args.model` is guaranteed to name an existing snapshot, so the
    // downstream estimator path is unchanged.
    //
    // `--json` and `--tokenize` both own stdout completely, so both resolve
    // offline and quietly: downloader progress interleaved with the payload
    // would make the output unparseable.
    let stdout_is_data = args.json || args.tokenize.is_some();
    let source_options = ModelSourceOptions {
        models_dir: args.models_dir.as_deref(),
        revision: args.revision.as_deref(),
        offline: stdout_is_data,
        ..ModelSourceOptions::default()
    };
    args.model = if stdout_is_data {
        resolve_model_source_quietly_with_options(&args.model, source_options)?
    } else {
        resolve_model_source_with_options(&args.model, source_options)?
    };

    // `--tokenize` loads the tokenizer and nothing else, so it works on a
    // directory that ships only tokenizer files (no weights, no safetensors
    // index) and never pays for the memory estimate.
    if let Some(corpus) = args.tokenize.as_deref() {
        return run_tokenize(&args.model, corpus, args.tokenize_whole);
    }

    // Translate the user-facing `--quant` label into the typed hint.
    let quant = parse_quant_hint(&args.quant)?;

    let requested = resolve_kv_cache_mode(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    )
    .map_err(|e| anyhow!("{}", e))?;
    mlxcel::cli::turbo_args::log_kv_cache_mode_precedence_notice(
        args.turbo.cache_type_k.as_deref(),
        args.turbo.cache_type_v.as_deref(),
        args.turbo.kv_cache_mode.as_deref(),
    );
    // Report the mode `generate` / `serve` would really build (issue #1350).
    // `inspect` exists to predict their preflight, so estimating an int8 cache
    // for a model whose caches resolve back to fp16 would make it disagree with
    // the command it is predicting. `-m` is already a concrete directory here.
    let (kv_cache_mode, _) =
        mlxcel::cli::turbo_args::resolve_effective_kv_cache_mode(requested, &args.model);
    // An explicit `--mla-latent-quant` changes what is sized below, so say so
    // (stderr; `--json` output stays clean).
    mlxcel::cli::mla_latent_option::announce_mla_latent_option(requested, &args.model);
    // The mode itself, not an int8 flag: it also decides whether DeepSeek V2
    // caches the absorbed latent (FP16 only) or decompressed K/V (#3153).
    let estimate = estimate_total_memory(
        &args.model,
        args.max_tokens,
        args.batch,
        quant,
        kv_cache_mode,
    );

    if args.json {
        let report = InspectReport::from_estimate(
            &args.model,
            &estimate,
            kv_cache_mode.to_string(),
            raw_model_type_from_config(&args.model),
            inspect_family_slug(&args.model),
            inspect_per_slot_overhead_bytes(&args.model, args.batch),
        );
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let banner = format_estimate(&args.model, &estimate);
    println!("{}", style::labels(&banner, style::stdout_color()));
    if let Some(external) =
        mlxcel::models::qwen4_exp::ple_footprint::external_ple_footprint(&args.model)
    {
        println!(
            "External PLE table ({}): counted {:.2} GiB of row memory (included in Weights), table stays on disk",
            external.io_mode.label(),
            external.row_memory_bytes as f64 / (1u64 << 30) as f64
        );
    }

    if !estimate.fits {
        // Exit successfully: `inspect` is read-only and informational.
        // The caller can pipe this to a script that checks for the
        // "DOES NOT FIT" marker. Returning Err here would conflate
        // "inspect ran successfully and reported over-capacity" with
        // "inspect itself failed".
        println!(
            "{}",
            style::label(
                "Note: this configuration is expected to fail the `--estimate-memory` \
                 preflight on `mlxcel generate` / `mlxcel serve` unless `--force` is set.",
                style::stdout_color()
            )
        );
    }

    Ok(())
}

/// Tokenize a corpus file with the model's own tokenizer.
///
/// Prints one compact JSON id array per input line (or a single array for the
/// whole file with `whole`), in exactly the shape
/// `json.dumps(ids, separators=(",", ":"))` produces, so the output can be
/// diffed directly against a fixture generated by a reference tokenizer.
///
/// Encoding uses `parse_special: false`: a `<|open|>` written into the corpus
/// is ordinary text, not a control token. That is the convention every chat
/// renderer encodes message bodies with, and it is what makes this a check of
/// the BPE and the pre-tokenization pattern rather than of special-token
/// splitting.
fn run_tokenize(model_path: &Path, corpus: &Path, whole: bool) -> Result<()> {
    let tokenizer = mlxcel::tokenizer::load_tokenizer(model_path)
        .with_context(|| format!("Failed to load a tokenizer from {model_path:?}"))?;
    let content =
        std::fs::read_to_string(corpus).with_context(|| format!("Failed to read {corpus:?}"))?;

    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    if whole {
        let ids = tokenizer.encode_with_special(&content, false, false)?;
        writeln!(out, "{}", serde_json::to_string(&ids)?)?;
        out.flush()?;
        return Ok(());
    }

    for line in corpus_lines(&content) {
        let ids = tokenizer.encode_with_special(line, false, false)?;
        writeln!(out, "{}", serde_json::to_string(&ids)?)?;
    }
    out.flush()?;
    Ok(())
}

/// Split file content into the lines `run_tokenize` encodes one at a time.
///
/// Splits on `\n` and drops the empty tail a newline-terminated file leaves,
/// so a 1000-line file yields exactly 1000 arrays. A `\r` before the newline
/// stays part of the line, matching a reference tokenizer reading the file in
/// text mode without universal-newline translation. Content with no trailing
/// `\n` (including empty content) is not adjusted, so `""` yields one empty
/// line the way `"".split('\n')` does, and a file missing its final newline
/// still gets that last partial line encoded rather than silently dropped.
fn corpus_lines(content: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = content.split('\n').collect();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

/// Parse the user-facing `--quant` label into a typed [`QuantHint`].
///
/// Accepts: `default`, `fp16`, `int8`, `int4`. Returns a clear
/// `anyhow::Error` for unknown labels so the CLI fails fast with a
/// usable error rather than silently coercing to the default.
fn parse_quant_hint(label: &str) -> Result<QuantHint> {
    match label.to_ascii_lowercase().as_str() {
        "default" | "" => Ok(QuantHint::Default),
        "fp16" | "float16" => Ok(QuantHint::Fp16),
        "int8" | "i8" => Ok(QuantHint::Int8),
        "int4" | "i4" => Ok(QuantHint::Int4),
        other => Err(anyhow!(
            "--quant: unknown value '{other}'; expected one of \
             default, fp16, int8, int4"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_quant_hint_accepts_known_labels() {
        assert_eq!(parse_quant_hint("default").unwrap(), QuantHint::Default);
        assert_eq!(parse_quant_hint("").unwrap(), QuantHint::Default);
        assert_eq!(parse_quant_hint("fp16").unwrap(), QuantHint::Fp16);
        assert_eq!(parse_quant_hint("float16").unwrap(), QuantHint::Fp16);
        assert_eq!(parse_quant_hint("int8").unwrap(), QuantHint::Int8);
        assert_eq!(parse_quant_hint("i8").unwrap(), QuantHint::Int8);
        assert_eq!(parse_quant_hint("int4").unwrap(), QuantHint::Int4);
        assert_eq!(parse_quant_hint("i4").unwrap(), QuantHint::Int4);
        assert_eq!(parse_quant_hint("INT8").unwrap(), QuantHint::Int8);
    }

    #[test]
    fn parse_quant_hint_rejects_unknown() {
        let err = parse_quant_hint("turbo3").unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("unknown"), "expected 'unknown' in: {msg}");
        assert!(
            msg.contains("turbo3"),
            "expected label echoed back in: {msg}"
        );
    }

    #[test]
    fn corpus_lines_drops_the_trailing_empty_tail() {
        // A trailing newline must not produce a spurious 4th (empty) line.
        assert_eq!(corpus_lines("a\nb\nc\n"), vec!["a", "b", "c"]);
    }

    #[test]
    fn corpus_lines_keeps_a_final_line_with_no_trailing_newline() {
        // No trailing `\n`: the last partial line is still encoded, not
        // dropped as if it were the newline-terminated empty tail.
        assert_eq!(corpus_lines("a\nb\nc"), vec!["a", "b", "c"]);
    }

    #[test]
    fn corpus_lines_keeps_a_trailing_cr_as_part_of_the_line() {
        assert_eq!(corpus_lines("a\r\nb\r\n"), vec!["a\r", "b\r"]);
    }

    #[test]
    fn corpus_lines_on_empty_content_yields_one_empty_line() {
        // Matches `"".split('\n')`, which yields `[""]`, not `[]`: empty
        // content is not "ends with \n" so the empty-tail pop never fires.
        assert_eq!(corpus_lines(""), vec![""]);
    }

    #[test]
    fn corpus_lines_on_a_lone_newline_yields_one_empty_line() {
        assert_eq!(corpus_lines("\n"), vec![""]);
    }

    #[test]
    fn corpus_lines_preserves_blank_lines_in_the_middle() {
        assert_eq!(corpus_lines("a\n\nb\n"), vec!["a", "", "b"]);
    }
}
