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

//! A decode that reaches the LongRoPE threshold is encoded again with the
//! long table (issue #4381). Every step past the threshold is compared with a
//! fresh prefill of the same tokens, on Phi-3 (composed and fused Q/K/V) and
//! PhiMoE, through each decode loop of `DirectEngine`.

use std::cell::RefCell;

use mlxcel_core::cache::KVCacheMode;
use mlxcel_core::engine::{DirectEngine, DirectRequest};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::layers::KVCache;
use mlxcel_core::speculative::prompt_lookup::PromptLookupConfig;
use mlxcel_core::speculative::prompt_lookup_drafter::PromptLookupDrafter;
use mlxcel_core::{MlxArray, UniquePtr};

use super::longrope_verify_block_tests::{L, floats, gap, input, models};

const STEPS: usize = 6;

/// Logits of `tokens`' last position in one fresh prefill.
fn fresh_logits(model: &dyn LanguageModel, tokens: &[i32]) -> Vec<f32> {
    let _span = mlxcel_core::prefill_span::announce(tokens.len() as i32);
    let mut caches = model.make_caches();
    let all = floats(&model.forward(&input(tokens), &mut caches, None));
    all[all.len() - all.len() / tokens.len()..].to_vec()
}

/// Logits of `tokens`' last position when the rest was decoded one token at a
/// time after `prompt`, each new token taking the table of its own length and
/// the cached keys keeping theirs: the behavior before #4381.
fn in_place_logits(model: &dyn LanguageModel, tokens: &[i32], prompt: usize) -> Vec<f32> {
    let mut caches = model.make_caches();
    let mut last = floats(&model.forward(&input(&tokens[..prompt]), &mut caches, None));
    for &token in &tokens[prompt..] {
        last = floats(&model.forward(&input(&[token]), &mut caches, None));
    }
    last
}

fn argmax(logits: &[f32]) -> i32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .expect("a vocabulary") as i32
}

/// Greedy continuation of `prompt` where every step is a fresh prefill.
pub(crate) fn fresh_greedy(model: &dyn LanguageModel, prompt: &[i32], steps: usize) -> Vec<i32> {
    let mut tokens = prompt.to_vec();
    for _ in 0..steps {
        tokens.push(argmax(&fresh_logits(model, &tokens)));
    }
    tokens.split_off(prompt.len())
}

/// Greedy continuation where the crossing only switches the table in place.
pub(crate) fn in_place_greedy(model: &dyn LanguageModel, prompt: &[i32], steps: usize) -> Vec<i32> {
    let mut tokens = prompt.to_vec();
    for _ in 0..steps {
        tokens.push(argmax(&in_place_logits(model, &tokens, prompt.len())));
    }
    tokens.split_off(prompt.len())
}

/// Forwards to a model and keeps each forward's fed tokens and last logits.
struct Recorded<'m> {
    model: &'m dyn LanguageModel,
    threshold: Option<usize>,
    forwards: RefCell<Vec<(usize, Vec<f32>)>>,
}

impl LanguageModel for Recorded<'_> {
    fn forward(
        &self,
        input_ids: &MlxArray,
        caches: &mut [KVCache],
        mask: Option<&MlxArray>,
    ) -> UniquePtr<MlxArray> {
        let logits = self.model.forward(input_ids, caches, mask);
        let width = mlxcel_core::array_shape(input_ids)[1] as usize;
        let values = floats(&logits);
        let last = values[values.len() - values.len() / width..].to_vec();
        self.forwards.borrow_mut().push((width, last));
        logits
    }

    fn make_caches(&self) -> Vec<KVCache> {
        self.model.make_caches()
    }

    fn num_layers(&self) -> usize {
        self.model.num_layers()
    }

    fn eos_token_ids(&self) -> Vec<i32> {
        Vec::new()
    }

    fn rope_table_threshold(&self) -> Option<usize> {
        self.threshold
    }
}

/// Decode `prompt` synchronously and return the largest gap between a step's
/// logits and a fresh prefill's, over the steps past the threshold.
fn largest_gap(model: &dyn LanguageModel, prompt: &[i32], threshold: Option<usize>) -> f32 {
    let recorded = Recorded {
        model,
        threshold,
        forwards: RefCell::new(Vec::new()),
    };
    let mut engine = DirectEngine::new(&recorded, 0).with_force_sync(true);
    let mut tokens = prompt.to_vec();
    tokens.extend(
        engine
            .run(prompt, STEPS, &SamplingConfig::greedy())
            .expect("tiny model decodes"),
    );
    // The last token is never fed, so the last forward ends one before it.
    let fed = tokens.len() - 1;
    let forwards = recorded.forwards.borrow();
    let past = fed - L;
    forwards[forwards.len() - past..]
        .iter()
        .enumerate()
        .map(|(i, (width, logits))| {
            assert_eq!(*width, 1, "a decode step");
            gap(logits, &fresh_logits(model, &tokens[..L + 1 + i]))
        })
        .fold(0.0, f32::max)
}

#[test]
fn steps_past_the_threshold_match_a_fresh_long_table_prefill() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    for (name, model) in models() {
        let model = model.as_ref();
        assert_eq!(model.rope_table_threshold(), Some(L), "{name}");
        // One prompt below the threshold and one that fills it.
        for prompt in [&[1, 2][..], &[1, 2, 3]] {
            let fixed = largest_gap(model, prompt, model.rope_table_threshold());
            assert!(fixed < 1e-4, "{name}, {prompt:?}: off by {fixed}");
            // Without a re-encode the same steps are far from it.
            let in_place = largest_gap(model, prompt, None);
            assert!(in_place > 1e-2, "{name}, {prompt:?}: only {in_place}");
        }
    }
}

/// A prompt whose greedy reply tells the re-encode from the in-place switch.
pub(crate) fn telling_prompt(model: &dyn LanguageModel, len: usize, steps: usize) -> Vec<i32> {
    (0..32)
        .map(|first| (0..len as i32).map(|i| (first + 3 * i) % 32).collect())
        .find(|prompt: &Vec<i32>| {
            fresh_greedy(model, prompt, steps) != in_place_greedy(model, prompt, steps)
        })
        .expect("some prompt separates the two")
}

#[test]
fn every_decode_loop_re_encodes_at_the_threshold() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let greedy = SamplingConfig::greedy();
    // A penalty of a neutral strength still keeps the row off the fused draw.
    let per_row = SamplingConfig {
        frequency_penalty: 1e-7,
        ..SamplingConfig::greedy()
    };
    for (name, model) in models() {
        let model = model.as_ref();
        let prompt = telling_prompt(model, L - 1, STEPS);
        let expected = fresh_greedy(model, &prompt, STEPS);
        for (chunk, force_sync, sampling, path) in [
            (0, true, &greedy, "synchronous"),
            (0, false, &greedy, "fused pipeline"),
            (2, false, &greedy, "fused pipeline, chunked"),
            (0, false, &per_row, "per-row pipeline"),
        ] {
            let mut engine = DirectEngine::new(model, chunk).with_force_sync(force_sync);
            let mut seen = Vec::new();
            let run = engine
                .generate(&DirectRequest::text(&prompt, STEPS, sampling), |token| {
                    seen.push(token);
                    true
                })
                .expect("tiny model decodes");
            assert_eq!(run.tokens, expected, "{name}, {path}");
            assert_eq!(seen, expected, "{name}, {path}: callback");
        }
        for block in [1, 2, 4] {
            let mut drafter = PromptLookupDrafter::new(PromptLookupConfig::default());
            let run = DirectEngine::new(model, 0)
                .generate_with_drafter(
                    &DirectRequest::text(&prompt, STEPS, &greedy),
                    &mut drafter,
                    block,
                    |_| true,
                )
                .expect("tiny model speculates");
            assert_eq!(run.run.tokens, expected, "{name}, draft block {block}");
        }
    }
}

/// The multimodal run re-encodes its merged embeddings plus the generated
/// tokens' own.
#[test]
fn an_embedding_prompt_re_encodes_its_embeddings() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = super::phi3::tests::tiny_longrope_model_with(false);
    let prompt = telling_prompt(&model, L - 1, STEPS);
    let expected = fresh_greedy(&model, &prompt, STEPS);
    let embeddings = model.embed_tokens(&input(&prompt)).expect("embeddings");
    // Wrong ids prove that the embeddings, not the ids, are encoded.
    let ids = vec![0; prompt.len()];
    let greedy = SamplingConfig::greedy();
    let request = DirectRequest {
        embeddings: Some(&embeddings),
        ..DirectRequest::text(&ids, STEPS, &greedy)
    };
    let run = DirectEngine::new(&model, 0)
        .generate(&request, |_| true)
        .expect("tiny model decodes");
    assert_eq!(run.tokens, expected);
}

#[test]
fn a_quantized_kv_mode_keeps_its_mode_across_the_re_encode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = super::phi3::tests::tiny_longrope_model_with(false);
    let prompt = telling_prompt(&model, L - 1, STEPS);
    let mut engine = DirectEngine::new(&model, 0).with_kv_cache_mode(KVCacheMode::Int8);
    let crossing = engine
        .run(&prompt, STEPS, &SamplingConfig::greedy())
        .expect("tiny model decodes");
    // The same tokens as a prompt already over the threshold, same mode.
    let mut longer = prompt.clone();
    longer.extend_from_slice(&crossing[..2]);
    let mut engine = DirectEngine::new(&model, 0).with_kv_cache_mode(KVCacheMode::Int8);
    let from_start = engine
        .run(&longer, STEPS - 2, &SamplingConfig::greedy())
        .expect("tiny model decodes");
    assert_eq!(crossing[2..], from_start);
}
