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
//! The oracle JSON (see `spike/openxla/qwen_oracle.py`) holds `prompt_ids` and
//! `ref_token_ids`, the pure next-token-argmax trajectory for N steps with NO
//! EOS stop. This driver runs the engine's greedy generation for exactly N
//! tokens (empty EOS set, so it never stops early) and compares the streams.
//!
//! The reference is a reference, not ground truth: a token mismatch alone says
//! nothing about which side is wrong (issue #4248). On a mismatch the driver
//! replays the reference stream through the logits-returning graphs and prints,
//! for every step where the two sides pick different tokens, the logit margin
//! and the top candidates of both sides. The first divergence is a near-tie
//! when both tokens are this engine's top two within `--near-tie-margin`
//! (default 0.05, see `mlxcel_xla::DEFAULT_NEAR_TIE_MARGIN`), else a gap.
//!
//! Exit status: 0 token-exact, 3 diverged at near-ties only (the code
//! `spike/openxla/near_tie_check.py` uses), 1 a gap or an unjudged mismatch.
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

use std::path::{Path, PathBuf};

use mlxcel::tokenizer::MlxcelTokenizer;
use mlxcel_xla::{
    DEFAULT_NEAR_TIE_MARGIN, Divergence, DivergenceKind, XlaReferenceEngine,
    XlaTeacherForcedLogits, judge_divergence, top_candidates, uninformative_reference,
};
use serde_json::Value;

const EXIT_GAP: i32 = 1;
const EXIT_NEAR_TIE: i32 = 3;

fn arg(flag: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

/// The `[int, ...]` array under `key`.
fn int_array(value: &Value, key: &str) -> Vec<i32> {
    value[key]
        .as_array()
        .unwrap_or_else(|| panic!("oracle {key} is not an array"))
        .iter()
        .map(|x| x.as_i64().expect("int element") as i32)
        .collect()
}

/// The reference's candidates at `step`, best first: `ref_top5_ids` with
/// `ref_top5_logits`, or the two ids of an oracle written before #4248, whose
/// logits are relative to its top one.
fn reference_candidates(oracle: &Value, step: usize) -> Option<Vec<(i32, f32)>> {
    let at = |key: &str| oracle.get(key)?.get(step);
    if let (Some(ids), Some(logits)) = (at("ref_top5_ids"), at("ref_top5_logits")) {
        return ids
            .as_array()?
            .iter()
            .zip(logits.as_array()?)
            .map(|(id, logit)| Some((id.as_i64()? as i32, logit.as_f64()? as f32)))
            .collect();
    }
    let top = at("ref_token_ids")?.as_i64()? as i32;
    let runner_up = at("ref_top2_ids")?.as_i64()? as i32;
    let gap = at("ref_top2_gaps")?.as_f64()? as f32;
    Some(vec![(top, 0.0), (runner_up, -gap)])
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

/// Whether both sides hold the same two best tokens, in either order.
fn same_top_two(ours: &[(i32, f32)], reference: &[(i32, f32)]) -> bool {
    let pair = |side: &[(i32, f32)]| {
        let mut ids: Vec<i32> = side.iter().take(2).map(|&(id, _)| id).collect();
        ids.sort_unstable();
        ids
    };
    pair(ours) == pair(reference)
}

/// One step where the two sides pick different tokens.
struct Step {
    index: usize,
    got: i32,
    judged: Divergence,
}

/// Replay `reference` from its first divergence `first`, where the engine
/// chose `got`, and judge every step where this engine ranks another token
/// first. Later steps follow the reference's own prefix, so they are
/// comparable even though the free-running streams are not. NaN logits end the
/// list: nothing after them can be judged.
fn judge_steps(
    (model, device): (&Path, &str),
    prompt: &[i32],
    reference: &[i32],
    (first, got): (usize, i32),
    near_tie_margin: f32,
) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut failure = None;
    XlaTeacherForcedLogits::load(model, device)?.replay(prompt, reference, |index, logits| {
        let broken = steps
            .last()
            .is_some_and(|step: &Step| step.judged.margin.is_nan());
        if index < first || failure.is_some() || broken {
            return;
        }
        let got = if index == first {
            got
        } else {
            top_candidates(logits, 1)[0].0
        };
        if got == reference[index] {
            return;
        }
        match judge_divergence(logits, got, reference[index], near_tie_margin) {
            Ok(judged) => steps.push(Step { index, got, judged }),
            Err(error) => failure = Some(format!("step {index}: {error}")),
        }
    })?;
    failure.map_or(Ok(steps), Err)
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

    let text = std::fs::read_to_string(&oracle_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", oracle_path.display()));
    let oracle: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("parse {}: {e}", oracle_path.display()));
    let prompt_ids = int_array(&oracle, "prompt_ids");
    let reference = int_array(&oracle, "ref_token_ids");
    assert!(!prompt_ids.is_empty(), "oracle prompt_ids is empty");
    assert!(!reference.is_empty(), "oracle ref_token_ids is empty");
    let source = oracle["oracle_kind"].as_str().unwrap_or("unrecorded");

    println!(
        "model = {}\ndevice = {device}, prompt = {} tokens, reference = {} tokens ({source})",
        model.display(),
        prompt_ids.len(),
        reference.len(),
    );
    if let Some(reason) = uninformative_reference(&reference) {
        println!("WARNING: weak gate: {reason}");
    }

    let mut eng = XlaReferenceEngine::load(&model, &device).expect("load reference engine");
    // Empty EOS set: generate exactly reference.len() tokens with no early stop,
    // matching the oracle's no-EOS-stop argmax trajectory so the streams are
    // directly comparable position for position.
    let got = eng
        .generate(&prompt_ids, reference.len(), &[])
        .expect("greedy generate");
    // Free the device weights before the replay engine uploads its own.
    drop(eng);

    let Some(first) = (0..reference.len()).find(|&j| got.get(j) != Some(&reference[j])) else {
        println!("RESULT: TOKEN-EXACT PASS (OpenXLA greedy == {source} oracle)");
        return;
    };
    let Some(&first_got) = got.get(first) else {
        println!(
            "RESULT: MISMATCH: the engine stopped after {} of {} tokens",
            got.len(),
            reference.len()
        );
        std::process::exit(EXIT_GAP);
    };

    let tokenizer = mlxcel::tokenizer::load_tokenizer(&model).ok();
    let tokenizer = tokenizer.as_ref();
    println!(
        "first divergence at step {first} of {}: XLA {}, reference {}",
        reference.len(),
        token(tokenizer, first_got),
        token(tokenizer, reference[first]),
    );
    let steps = match judge_steps(
        (&model, &device),
        &prompt_ids,
        &reference,
        (first, first_got),
        near_tie_margin,
    ) {
        Ok(steps) => steps,
        Err(error) => {
            println!("RESULT: DIVERGED at step {first}, not judged: no XLA logits ({error})");
            std::process::exit(EXIT_GAP);
        }
    };
    for Step { index, got, judged } in &steps {
        println!(
            "step {index}: {}, XLA margin {:.4} (near-tie below {near_tie_margin})",
            judged.kind, judged.margin
        );
        if judged.margin.is_nan() {
            println!("  XLA logits are NaN here; later steps are not judged");
        }
        println!("  XLA picks       {}", token(tokenizer, *got));
        println!("  reference picks {}", token(tokenizer, reference[*index]));
        println!("  XLA top       : {}", list(tokenizer, &judged.candidates));
        match reference_candidates(&oracle, *index) {
            Some(candidates) => {
                println!("  reference top : {}", list(tokenizer, &candidates));
                if let [best, second, ..] = candidates[..] {
                    println!(
                        "  reference margin {:.4}, same top-2 candidates: {}",
                        best.1 - second.1,
                        if same_top_two(&judged.candidates, &candidates) {
                            "yes"
                        } else {
                            "no"
                        }
                    );
                }
            }
            None => println!("  reference top : not recorded in the oracle"),
        }
    }
    let later_gaps = steps[1..]
        .iter()
        .filter(|step| step.judged.kind == DivergenceKind::Gap)
        .count();
    let first_step = &steps[0];
    println!(
        "RESULT: DIVERGED, {} at step {first} (XLA margin {:.4}); {} later on the reference \
         stream, {later_gaps} of them gaps",
        first_step.judged.kind,
        first_step.judged.margin,
        steps.len() - 1,
    );
    if first_step.judged.kind == DivergenceKind::NearTie && later_gaps == 0 {
        std::process::exit(EXIT_NEAR_TIE);
    }
    println!(
        "A gap is not yet a defect: check the candidates above, the checkpoint's own modeling \
         code and the MLX path before deciding which side is wrong."
    );
    std::process::exit(EXIT_GAP);
}
