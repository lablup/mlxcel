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

//! NVIDIA Nemotron-Labs-Cascade-3-30B-A3B real-checkpoint gate (#4161).
//!
//! Cascade-3 is post-trained from the Nano 3 30B-A3B base and loads on the
//! existing `nemotron_h` path. These gates load the 4-bit pack
//! (`dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`, plain affine 4-bit,
//! group size 64; no mlxcel conversion tool exists), check the EOS set and the
//! SSM state dtype the absent `mamba_ssm_cache_dtype` leaves, and greedy-decode
//! a chat-rendered prompt in thinking and instruct modes.
//!
//! ```bash
//! MLXCEL_REQUIRE_MODELS=1 MLX_ENABLE_TF32=0 \
//!   cargo test --release --features cuda --test cascade3_real -- --test-threads=1 --nocapture
//! ```
//!
//! `--test-threads=1` is required: each gate loads its own ~17 GB copy.
//! The gates skip when the checkpoint is absent and fail instead under
//! `MLXCEL_REQUIRE_MODELS=1`.

mod common;

use common::{apply_server_mlx_cache_defaults, repo_model_dir};

use mlxcel::models::nemotron_h::{NemotronHModel, NemotronLayerCache};
use mlxcel::reasoning_display::prompt_primed_open_thinking;
use mlxcel::{
    LanguageModel, MlxInferenceSession, SamplingConfig, initialize_runtime, load_model,
    read_eos_token_ids,
};

const MODEL_DIR: &str = "nemotron-labs-cascade-3-30b-a3b-4bit";

/// `<|im_end|>`, the tokenizer's `eos_token` and `config.json`'s EOS.
const IM_END: i32 = 11;
/// `</s>`, the second id `generation_config.json` lists.
const EOS: i32 = 2;

fn model_dir() -> Option<std::path::PathBuf> {
    let dir = repo_model_dir(MODEL_DIR);
    if dir.join("config.json").exists() {
        Some(dir)
    } else {
        assert!(
            !std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0"),
            "MLXCEL_REQUIRE_MODELS is set but {} has no config.json",
            dir.display()
        );
        eprintln!(
            "Skipping: Cascade-3 checkpoint not found at {}",
            dir.display()
        );
        None
    }
}

/// The prompt the checkpoint's chat template renders for one user turn
/// (an empty system block, then the user turn, then the generation prompt);
/// `cascade3_single_turn_render_is_exact` in
/// `src/server/nemotron_cascade3_template_tests.rs` pins it against the
/// template.
fn chat_prompt(user: &str, enable_thinking: bool) -> String {
    let think = if enable_thinking {
        "<think>"
    } else {
        "<think></think>"
    };
    format!(
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n\
         <|im_start|>assistant\n{think}"
    )
}

#[test]
fn cascade3_eos_set_contains_im_end_and_eos() {
    let Some(dir) = model_dir() else { return };
    let ids = read_eos_token_ids(&dir);
    assert!(
        ids.contains(&IM_END) && ids.contains(&EOS),
        "CLI and server stop on read_eos_token_ids; got {ids:?}"
    );
}

/// Cascade-3 drops Nano's `mamba_ssm_cache_dtype: "float32"`, and the 4-bit
/// pack ships `A_log` in bf16 where Nano's ships f32. The recurrent state must
/// still be carried in float32 after a prefill that spans several 128-token
/// SSD chunks (300 tokens) and after a decode step.
#[test]
fn cascade3_ssm_state_is_float32_after_prefill_and_decode() {
    let Some(dir) = model_dir() else { return };
    apply_server_mlx_cache_defaults();
    let _runtime = initialize_runtime();
    let (model, config) =
        NemotronHModel::load(dir.to_str().unwrap()).expect("load Cascade-3 as nemotron_h");
    assert_eq!(config.effective_time_step_limit(), (0.0, f32::INFINITY));
    assert_eq!(config.max_position_embeddings, Some(1_048_576));

    // Three 128-token SSD chunks, the last one partial.
    let prompt: Vec<i32> = (0..300).map(|i| 1000 + (i * 37) % 20000).collect();
    let mut caches = model.make_caches();
    let input = mlxcel_core::from_slice_i32(&prompt, &[1, prompt.len() as i32]);
    let logits = model.forward_with_caches(&input, &mut caches);
    mlxcel_core::eval(&logits);
    assert_ssm_state_dtype(&caches, "prefill");

    let next = mlxcel_core::from_slice_i32(&[1234], &[1, 1]);
    let logits = model.forward_with_caches(&next, &mut caches);
    mlxcel_core::eval(&logits);
    assert_ssm_state_dtype(&caches, "decode");
}

fn assert_ssm_state_dtype(caches: &[NemotronLayerCache], phase: &str) {
    let mut mamba_layers = 0;
    for (i, cache) in caches.iter().enumerate() {
        if let NemotronLayerCache::Mamba(mamba) = cache {
            let state = mamba
                .ssm_state
                .as_ref()
                .unwrap_or_else(|| panic!("layer {i} has no SSM state after {phase}"));
            let dtype = mlxcel_core::array_dtype(state);
            assert_eq!(
                dtype,
                mlxcel_core::dtype::FLOAT32,
                "layer {i} SSM state dtype after {phase}"
            );
            mamba_layers += 1;
        }
    }
    assert_eq!(mamba_layers, 23, "Mamba layers with state after {phase}");
}

fn greedy(
    model: &impl LanguageModel,
    tokenizer: &mlxcel::tokenizer::MlxcelTokenizer,
    stop: &[i32],
    prompt: &str,
    max_tokens: usize,
) -> (Vec<i32>, String) {
    let ids: Vec<i32> = tokenizer
        .encode(prompt, false)
        .expect("tokenize")
        .iter()
        .map(|&id| id as i32)
        .collect();
    let mut sampling = SamplingConfig::greedy();
    sampling.stop_token_ids = stop.to_vec();
    let mut session = MlxInferenceSession::new(model.num_layers());
    let tokens = session.generate(model, &ids, max_tokens, &sampling);
    let text = tokenizer
        .decode(&tokens.iter().map(|&t| t as u32).collect::<Vec<_>>(), false)
        .expect("decode");
    (tokens, text)
}

/// Greedy decode through the generic loader the CLI uses, stopping on the
/// checkpoint's EOS set: instruct mode answers directly and stops before the
/// cap; thinking mode reasons, closes `</think>`, answers and stops.
#[test]
fn cascade3_greedy_chat_is_coherent_in_both_modes() {
    let Some(dir) = model_dir() else { return };
    apply_server_mlx_cache_defaults();
    let _runtime = initialize_runtime();
    let (model, tokenizer) = load_model(&dir).expect("load Cascade-3");
    let stop = read_eos_token_ids(&dir);

    // The server and CLI find the primed block through the tokenizer's own
    // markers; Cascade-3 primes a bare `<think>` with no trailing newline.
    let markers = tokenizer.infer_thinking_markers();
    assert_eq!(markers.think_start.as_deref(), Some("<think>"));
    assert_eq!(markers.think_end.as_deref(), Some("</think>"));
    assert!(prompt_primed_open_thinking(
        &markers,
        &chat_prompt("Hi", true)
    ));
    assert!(!prompt_primed_open_thinking(
        &markers,
        &chat_prompt("Hi", false)
    ));

    let (tokens, text) = greedy(
        &model,
        &tokenizer,
        &stop,
        &chat_prompt("What is the capital of France? Answer in one word.", false),
        32,
    );
    eprintln!("[cascade3] instruct: {text:?} ({} tokens)", tokens.len());
    assert!(text.contains("Paris"), "instruct answer: {text:?}");
    assert!(!text.contains("</think>"), "instruct answer: {text:?}");
    assert!(
        tokens.len() < 32,
        "instruct decode must stop on EOS before the cap: {text:?}"
    );

    let (tokens, text) = greedy(
        &model,
        &tokenizer,
        &stop,
        &chat_prompt("What is 17*23?", true),
        1024,
    );
    eprintln!("[cascade3] thinking: {text:?} ({} tokens)", tokens.len());
    let (reasoning, answer) = text
        .split_once("</think>")
        .unwrap_or_else(|| panic!("thinking reply must close </think>: {text:?}"));
    assert!(!reasoning.trim().is_empty(), "{text:?}");
    assert!(answer.contains("391"), "thinking answer: {answer:?}");
    assert!(
        tokens.len() < 1024,
        "thinking decode must stop on EOS: {text:?}"
    );
}
