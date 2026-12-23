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

//! Dump the OpenXLA/IREE engine's greedy argmax trajectory (no EOS stop) as an
//! oracle JSON in the format of `spike/openxla/oracle_continuation.py`, with
//! `"oracle_kind": "xla"`, at the ambient `MLXCEL_XLA_PRECISION`.
//!
//! The logits behind the tokens come from a second pass through the server's
//! logits-returning engine. A model that engine cannot run gets an oracle
//! without them, which can show a token-exact stream but not judge a
//! divergence.
//!
//! This lets the #515 token-exactness gate (`xla_oracle_check`) use the XLA
//! **f32** path itself as the reference, instead of the HF fp32 oracle from
//! `spike/openxla/oracle_continuation.py` (which needs a torch / transformers
//! venv). It is how issue #575 checks that the f16 path on Metal is token-exact
//! "versus the f32 path" on a host without the Python oracle:
//!
//! ```bash
//! eval "$(scripts/iree/setup-macos.sh --env)"
//! # 1) f32 reference trajectory (explicit f32 overrides the metal f16 default):
//! MLXCEL_XLA_PRECISION=f32 MLXCEL_BACKEND=xla MLXCEL_XLA_DEVICE=metal \
//!   cargo run --release --features xla-iree --example xla_traj_dump -- \
//!   --model models/llama-3.2-1b-4bit --max-new 40 --out /tmp/f32_oracle.json
//! # 2) check the f16 path against it (token-exact gate reports first divergence):
//! MLXCEL_XLA_PRECISION=f16 MLXCEL_XLA_DEVICE=metal \
//!   cargo run --release --features xla-iree --example xla_oracle_check -- \
//!   --model models/llama-3.2-1b-4bit --oracle /tmp/f32_oracle.json --device metal
//! ```

use std::path::PathBuf;

use mlxcel::server::chat_front::load_model_chat_template;
use mlxcel::server::chat_template::ChatMessage;
use mlxcel_xla::{REPORTED_CANDIDATES, XlaReferenceEngine, XlaTeacherForcedLogits, top_candidates};

fn arg(flag: &str, default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let model = PathBuf::from(arg("--model", "models/llama-3.2-1b-instruct-4bit"));
    let device = {
        let a = arg("--device", "");
        if a.is_empty() {
            std::env::var("MLXCEL_XLA_DEVICE").unwrap_or_else(|_| "local-task".to_string())
        } else {
            a
        }
    };
    let mut prompt = arg("--prompt", "The capital of France is");
    let chat_prompt = arg("--chat-prompt", "");
    let n: usize = arg("--max-new", "40")
        .parse()
        .expect("--max-new is an integer");
    let out = PathBuf::from(arg("--out", "/tmp/xla_oracle.json"));

    // BOS as `mlxcel generate` adds it, and `--chat-prompt` in place of
    // `--prompt` when the checkpoint has a chat template, as in
    // `oracle_continuation.py` (issue #4248). The template is rendered with
    // mlxcel's defaults, which can differ from transformers' (thinking mode),
    // so give both tools one `--prompt` to compare their streams.
    let tokenizer = mlxcel::tokenizer::load_tokenizer(&model).expect("load the tokenizer");
    if !chat_prompt.is_empty()
        && let Some(processor) = load_model_chat_template(&model, &tokenizer)
        && !processor.is_generic_default()
    {
        let message = ChatMessage {
            role: "user".to_string(),
            content: chat_prompt,
        };
        prompt = processor
            .apply(&[message], None)
            .expect("render the chat template");
    }
    let prompt_ids: Vec<i32> = tokenizer
        .encode_prompt(&prompt)
        .expect("encode prompt")
        .into_iter()
        .map(|id| id as i32)
        .collect();
    assert!(!prompt_ids.is_empty(), "prompt tokenized to zero tokens");

    let mut eng = XlaReferenceEngine::load(&model, &device).expect("load reference engine");
    // Empty EOS set: exactly `n` argmax steps, no early stop, so the trajectory is
    // directly comparable position-for-position with another precision's run.
    let traj = eng.generate(&prompt_ids, n, &[]).expect("greedy generate");

    drop(eng);
    let mut top: Vec<Vec<(i32, f32)>> = Vec::with_capacity(traj.len());
    let softcap = XlaTeacherForcedLogits::load(&model, &device).and_then(|mut logits| {
        logits.replay(&prompt_ids, &traj, |_, step| {
            top.push(top_candidates(step, REPORTED_CANDIDATES));
        })?;
        Ok(logits.final_logit_softcap())
    });
    let model_name = std::fs::canonicalize(&model)
        .ok()
        .and_then(|path| Some(path.file_name()?.to_string_lossy().into_owned()));

    let mut json = serde_json::json!({
        // Not an independent reference; `validate_arch.sh` reports it as such.
        "oracle_kind": "xla",
        "prompt_text": prompt,
        "prompt_ids": prompt_ids,
        "ref_token_ids": traj,
        "token_count": traj.len(),
        "model_name": model_name,
    });
    match softcap {
        Ok(softcap) => {
            let column = |pick: fn(&(i32, f32)) -> serde_json::Value| -> serde_json::Value {
                top.iter()
                    .map(|step| step.iter().map(pick).collect::<serde_json::Value>())
                    .collect()
            };
            json["ref_top5_ids"] = column(|&(id, _)| id.into());
            json["ref_top5_logits"] = column(|&(_, logit)| logit.into());
            json["final_logit_softcap"] = softcap.into();
        }
        Err(error) => println!("WARNING: no logits recorded: {error}"),
    }
    std::fs::write(&out, serde_json::to_string_pretty(&json).unwrap()).expect("write oracle json");
    println!(
        "wrote {}: {} prompt tokens, {} ref tokens (device={device})",
        out.display(),
        prompt_ids.len(),
        traj.len(),
    );
}
