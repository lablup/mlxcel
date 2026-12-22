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

//! Token-exactness gate for the OpenXLA/IREE engine against an EXTERNAL greedy
//! oracle (issue #449 M3 Stage 2d, Stage B). Where `xla_batch_bench` proves the
//! batched engine matches its own single-sequence path (internal consistency),
//! this proves the single-sequence path matches a reference captured from a
//! trusted implementation (HF transformers), so the emitted StableHLO graph
//! computes the architecture itself correctly. This is the gate that catches a
//! wrong-but-self-consistent graph, e.g. a misplaced Qwen2 QKV bias or a wrong
//! RoPE table.
//!
//! The oracle JSON (see `spike/openxla/oracle_continuation.py`) holds
//! `prompt_ids` and `ref_token_ids`, the pure next-token-argmax trajectory for
//! N steps with NO EOS stop. This driver runs the engine's greedy generation
//! for exactly N tokens (empty EOS set, so it never stops early) and compares
//! the streams.
//!
//! The reference is a reference, not ground truth: a token mismatch alone says
//! nothing about which side is wrong (issue #4248). At a mismatch the engine
//! restarts behind the reference's own token, so all N steps are compared. A
//! restart checks the next step by prefill, so the longest unbroken decode run
//! is printed too. The
//! driver then replays the reference stream through the logits-returning
//! graphs and prints the margins and top candidates of both sides at every
//! divergence. `mlxcel_xla::judge_divergence` holds the rule: a near-tie needs
//! the same two candidates on both sides and both margins below
//! `--near-tie-margin` (default 0.05). An oracle without `ref_top5_logits`
//! cannot be judged.
//!
//! The replay runs on the engine the server uses, whose f16 logits can differ
//! from the compared engine's in the last bits.
//!
//! Exit status: 0 token-exact, 3 diverged at near-ties only (the code
//! `spike/openxla/near_tie_check.py` uses), 1 a divergence that needs analysis
//! or was not judged, 4 nothing failed but the reference repeats itself.
//!
//! Build needs the `xla-iree` feature (real IREE execution).
//!
//! ```bash
//! # 1) capture the oracle (HF transformers, fp32):
//! python spike/openxla/qwen_oracle.py /models/qwen2.5-0.5b-bf16 /tmp/qwen.json \
//!   "The capital of France is" 40
//! # 2) check the OpenXLA engine against it on CUDA (GB10):
//! IREE_CUDA_HOME=... IREE_CUDA_COMPILE=... cargo run --release --features xla-iree \
//!   --example xla_oracle_check -- --model /models/qwen2.5-0.5b-bf16 \
//!   --oracle /tmp/qwen.json --device cuda
//! ```

use std::path::PathBuf;

use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_xla::{
    DEFAULT_NEAR_TIE_MARGIN, EXIT_NEEDS_ANALYSIS, NearTieRule, ReferenceStream, Verdict,
    XlaReferenceEngine, XlaTeacherForcedLogits, follow_reference, gate_exit_code, judge_stream,
    longest_decode_run, same_top_two, uninformative_reference,
};

fn arg(flag: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn token(tokenizer: Option<&MlxcelTokenizer>, id: i32) -> String {
    let text = tokenizer.and_then(|t| t.decode(&[u32::try_from(id).ok()?], false).ok());
    match text {
        Some(text) => format!("{id} {text:?}"),
        None => id.to_string(),
    }
}

fn list(tokenizer: Option<&MlxcelTokenizer>, candidates: &[(i32, f32)]) -> String {
    candidates
        .iter()
        .map(|&(id, logit)| format!("{} {logit:.4}", token(tokenizer, id)))
        .collect::<Vec<_>>()
        .join(" | ")
}

fn main() {
    let model = PathBuf::from(arg("--model", "models/qwen2.5-0.5b-instruct-bf16"));
    let oracle_path = PathBuf::from(arg("--oracle", "/tmp/qwen_oracle.json"));
    let device = {
        let a = arg("--device", "");
        if !a.is_empty() {
            a
        } else {
            std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string())
        }
    };
    let near_tie_margin: f32 = arg("--near-tie-margin", &DEFAULT_NEAR_TIE_MARGIN.to_string())
        .parse()
        .expect("--near-tie-margin is a number");

    let reference = std::fs::read_to_string(&oracle_path)
        .map_err(|error| error.to_string())
        .and_then(|text| ReferenceStream::from_json(&text))
        .unwrap_or_else(|error| panic!("oracle {}: {error}", oracle_path.display()));
    let total = reference.tokens.len();
    let source = &reference.source;
    println!(
        "model = {}\ndevice = {device}, prompt = {} tokens, reference = {total} tokens ({source})",
        model.display(),
        reference.prompt.len(),
    );
    let weak = uninformative_reference(&reference.tokens);
    if let Some(reason) = &weak {
        println!("WARNING: weak reference: {reason}");
    }

    let mut engine = XlaReferenceEngine::load(&model, &device).expect("load reference engine");
    // Empty EOS set: no early stop, so the comparison is a pure argmax
    // trajectory match against the oracle.
    let divergences = match follow_reference(&reference, |input, count| {
        engine.generate(input, count, &[])
    }) {
        Ok(divergences) => divergences,
        Err(error) => {
            println!("RESULT: NOT COMPARED: {error}");
            std::process::exit(EXIT_NEEDS_ANALYSIS);
        }
    };
    // Free the device weights before the replay engine uploads its own.
    drop(engine);
    println!(
        "single-sequence engine: {total} of {total} steps compared, longest unbroken decode run {}",
        longest_decode_run(total, &divergences)
    );
    if divergences.is_empty() {
        println!("RESULT: TOKEN-EXACT PASS (OpenXLA greedy == {source} oracle)");
        std::process::exit(gate_exit_code(&[], weak.is_some()));
    }

    let tokenizer = mlxcel::tokenizer::load_tokenizer(&model).ok();
    let tokenizer = tokenizer.as_ref();
    let judged = XlaTeacherForcedLogits::load(&model, &device).and_then(|mut logits| {
        let rule = NearTieRule {
            margin: near_tie_margin,
            softcap: logits.final_logit_softcap(),
        };
        if let Some(cap) = rule.softcap {
            println!("final logit cap {cap}: margins are computed with it undone");
        }
        judge_stream(&reference, &divergences, &rule, |visit| {
            logits.replay(&reference.prompt, &reference.tokens, visit)
        })
    });
    let judged = match judged {
        Ok(judged) => judged,
        Err(error) => {
            println!(
                "RESULT: DIVERGED at {} steps, not judged: no XLA logits ({error})",
                divergences.len()
            );
            std::process::exit(EXIT_NEEDS_ANALYSIS);
        }
    };
    for (&(step, got), one) in divergences.iter().zip(&judged) {
        println!("step {step}: {}: {}", one.verdict, one.reason);
        println!("  XLA picks       {}", token(tokenizer, got));
        println!(
            "  reference picks {}",
            token(tokenizer, reference.tokens[step])
        );
        println!("  XLA top       : {}", list(tokenizer, &one.candidates));
        let candidates = reference.candidates[step].as_deref();
        println!(
            "  reference top : {}",
            candidates.map_or("not recorded".to_string(), |side| list(tokenizer, side))
        );
        println!(
            "  margins       : XLA {:.4}, reference {}, near-tie below {near_tie_margin}; \
             same top-2 candidates: {}",
            one.margin,
            one.reference_margin
                .map_or("unknown".to_string(), |margin| format!("{margin:.4}")),
            match candidates {
                Some(side) if same_top_two(&one.candidates, side) => "yes",
                Some(_) => "no",
                None => "unknown",
            }
        );
    }
    let count = |verdict| judged.iter().filter(|one| one.verdict == verdict).count();
    println!(
        "RESULT: DIVERGED at {} of {total} steps: {} near-tie, {} need analysis, {} not judged",
        judged.len(),
        count(Verdict::NearTie),
        count(Verdict::NeedsAnalysis),
        count(Verdict::NotJudged),
    );
    let code = gate_exit_code(&judged, weak.is_some());
    if code == EXIT_NEEDS_ANALYSIS {
        println!(
            "This does not say which side is wrong: check the candidates above, the \
             checkpoint's own modeling code and the MLX path."
        );
    }
    std::process::exit(code);
}
