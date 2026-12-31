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

//! MIR-11B's decode modes against its own greedy decoding, on the real
//! checkpoint.
//!
//! ```bash
//! cargo test --profile test-fast --features metal,accelerate --lib \
//!   models::mir::real_checkpoint -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Skips when `models/mir-11b-preview` is absent, unless
//! `MLXCEL_REQUIRE_MODELS=1`.

use std::path::Path;

use mlxcel_core::utils::array_to_vec_f32;

use super::{MASK_TOKEN_ID, MirGenerateOptions, MirStepTrace};
use crate::models::DeepSeekV4Model;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::nemotron_labs_diffusion::NldGenerationMode;

/// The two paths score the same tokens in differently shaped batches, so
/// their half-precision hidden states differ by rounding. A choice may only
/// differ where the best two logits are this close.
const NEAR_TIE: f32 = 0.05;

fn load() -> Option<(DeepSeekV4Model, crate::tokenizer::MlxcelTokenizer)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("models/mir-11b-preview");
    if !dir.join("config.json").exists() {
        assert!(
            std::env::var("MLXCEL_REQUIRE_MODELS").map_or(true, |v| v == "0"),
            "MLXCEL_REQUIRE_MODELS is set and {} is missing",
            dir.display()
        );
        eprintln!("skipping: {} is missing", dir.display());
        return None;
    }
    let (model, _) = DeepSeekV4Model::load(&dir).expect("MIR loads");
    assert!(model.is_mir());
    let tokenizer = crate::tokenizer::load_tokenizer(&dir).expect("the tokenizer loads");
    Some((model, tokenizer))
}

fn chat_ids(tokenizer: &crate::tokenizer::MlxcelTokenizer, prompt: &str) -> Vec<i32> {
    let text = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
    let ids = tokenizer.encode(text.as_str(), false).unwrap();
    ids.iter().map(|&id| id as i32).collect()
}

/// The most likely token of every row of `[1, L, vocab]` logits.
fn argmax_rows(logits: &mlxcel_core::MlxArray) -> Vec<i32> {
    let best = mlxcel_core::argmax(logits, -1, false);
    array_to_vec_f32(&best)
        .iter()
        .map(|&id| id as i32)
        .collect()
}

#[test]
#[ignore = "needs models/mir-11b-preview (22 GB) and several minutes"]
fn self_speculation_equals_greedy_decoding_up_to_near_ties() {
    let _guard = mlx_test_guard();
    let Some((model, tokenizer)) = load() else {
        return;
    };
    let document =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/architecture.md"))
            .unwrap();
    let document: String = document.chars().take(22_000).collect();
    let long = format!(
        "Read the document below, then list its main points.\n\n{document}\n\nNow list the main \
         points of the document."
    );
    for (name, prompt) in [
        ("english", "Explain how a hash table works."),
        ("korean", "대한민국의 수도와 그 도시의 역사를 설명해 줘."),
        ("code", "Write a binary search in Python with tests."),
        ("long", &long),
    ] {
        let ids = chat_ids(&tokenizer, prompt);
        if name == "long" {
            assert!(ids.len() > 4096, "only {} tokens", ids.len());
        }
        let options = MirGenerateOptions {
            max_new_tokens: 400,
            ..MirGenerateOptions::default()
        };
        let mut speculated = Vec::new();
        let mut rounds = 0;
        let stats = model
            .generate_mir_traced(
                &ids,
                NldGenerationMode::LinearSpeculative,
                &options,
                &mut |id| {
                    speculated.push(id);
                    true
                },
                None,
                &mut |step| rounds += usize::from(matches!(step, MirStepTrace::Verify { .. })),
            )
            .unwrap();
        assert!(speculated.iter().all(|&id| id < MASK_TOKEN_ID));

        // Greedy decoding one token at a time, up to the first difference.
        let mut sequence = model.new_canvas_sequence();
        let mut logits = None;
        for chunk in ids.chunks(mlxcel_core::generate::prefill_chunk_len().max(1)) {
            logits = Some(model.append(chunk, &mut sequence));
        }
        let mut logits = logits.unwrap();
        let mut difference = None;
        for (at, &token) in speculated.iter().enumerate() {
            let row = array_to_vec_f32(&logits);
            let best = (0..row.len())
                .reduce(|a, b| if row[b] > row[a] { b } else { a })
                .unwrap();
            if best as i32 != token {
                let above = row.iter().filter(|&&v| v > row[token as usize]).count();
                difference = Some((at, above, row[best] - row[token as usize]));
                break;
            }
            logits = model.append(&[token], &mut sequence);
        }
        println!(
            "{name}: prompt {}, {} tokens in {rounds} rounds, {:.2} per pass, first difference \
             (position, rank, top-two gap): {difference:?}",
            ids.len(),
            speculated.len(),
            stats.tokens_per_pass()
        );
        if let Some((at, above, gap)) = difference {
            assert!(
                above == 1 && gap <= NEAR_TIE,
                "{name}: token {at} differs at rank {above} with a gap of {gap}"
            );
        }
    }
}

/// What block diffusion rests on: a masked slot is predicted at its own
/// position, from the text on both sides of it. The model's own greedy answer
/// is cut into blocks and partly masked, inside the sliding window and past
/// it. Wrong mask ids, shifted positions or a causal block lower the scores.
#[test]
#[ignore = "needs models/mir-11b-preview (22 GB) and several minutes"]
fn block_reads_predict_masked_slots_from_both_sides() {
    const BLOCK: usize = 16;
    /// MIR's `sliding_window`.
    const WINDOW: usize = 256;
    let _guard = mlx_test_guard();
    let Some((model, tokenizer)) = load() else {
        return;
    };
    for (name, prompt) in [
        ("english", "Explain how a hash table works."),
        ("korean", "대한민국의 수도와 그 도시의 역사를 설명해 줘."),
        ("code", "Write a binary search in Python with tests."),
    ] {
        let ids = chat_ids(&tokenizer, prompt);
        let options = MirGenerateOptions {
            max_new_tokens: 400,
            ..MirGenerateOptions::default()
        };
        let mut answer = Vec::new();
        model
            .generate_mir_streaming(&ids, NldGenerationMode::LinearSpeculative, &options, |id| {
                answer.push(id);
                true
            })
            .unwrap();

        // Correct predictions of the masked slots, before and past the window.
        let mut slots = [0; 2];
        let mut nothing_after = [0; 2];
        let mut text_after = [0; 2];
        let mut alternate = [0; 2];
        let mut sequence = model.new_canvas_sequence();
        let _ = model.append(&ids, &mut sequence);
        let mut offset = ids.len();
        for truth in answer.chunks_exact(BLOCK) {
            let past = usize::from(offset > WINDOW);
            let right = |filled: &dyn Fn(usize) -> bool, measured: usize| {
                let block: Vec<i32> = (0..BLOCK)
                    .map(|k| match filled(k) {
                        true => truth[k],
                        false => MASK_TOKEN_ID + 1 + k as i32,
                    })
                    .collect();
                let best = argmax_rows(&model.read_block(&block, &sequence));
                (0..measured)
                    .filter(|&k| !filled(k) && best[k] == truth[k])
                    .count()
            };
            slots[past] += BLOCK / 2;
            nothing_after[past] += right(&|_| false, BLOCK / 2);
            text_after[past] += right(&|k| k >= BLOCK / 2, BLOCK / 2);
            alternate[past] += right(&|k| k % 2 == 0, BLOCK);
            let _ = model.append(truth, &mut sequence);
            offset += BLOCK;
        }
        println!(
            "{name}, inside and past the window: of {slots:?} masked slots, right are \
             {nothing_after:?} (first half, rest masked), {text_after:?} (first half, rest \
             filled), {alternate:?} (every other slot)"
        );
        for past in 0..2 {
            assert!(slots[past] >= 40, "{name}: too few slots measured");
            assert!(
                alternate[past] * 10 >= slots[past] * 8,
                "{name} {past}: masked slots between filled ones are mostly wrong"
            );
            assert!(
                text_after[past] > nothing_after[past] || text_after[past] == slots[past],
                "{name} {past}: the text after a masked slot does not help it"
            );
        }
    }
}
