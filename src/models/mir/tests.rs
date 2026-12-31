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

//! Tests for MIR recognition, the read-only V4 passes, and the block-diffusion
//! and self-speculative loops, on a tiny random DeepSeek-V4 model whose mask
//! ids start at [`TINY_MASK`].

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mlxcel_core::cache::LayerStateForward;
use mlxcel_core::generate::LanguageModel;
use mlxcel_core::utils::array_to_vec_f32;
use mlxcel_core::{MlxArray, UniquePtr};

use super::generate::{Best, Canvas, FillRule};
use super::{
    MASK_TOKEN_ID, MirGenerateOptions, MirStepTrace, VOCAB_SIZE, default_block_length,
    is_mir_checkpoint,
};
use crate::models::DeepSeekV4Model;
use crate::models::deepseek_v4::canvas::CanvasSequence;
use crate::models::deepseek_v4::deepseek_v4_tests::{
    TINY_MASK, tiny_deepseek_v4_model, tiny_mir_base, tiny_mir_model,
};
use crate::models::diffusion_gemma::generate::SnapshotCallback;
use crate::models::embedding_test_support::mlx_test_guard;
use crate::models::nemotron_labs_diffusion::{NldFinishReason, NldGenerationMode};
use mlxcel_core::{LoopDetectionConfig, detect_repetition_loop};

/// All three attention kinds, in a window shorter than the test prompts.
const RATIOS: &[i64] = &[0, 128, 4];

fn prompt(len: i32) -> Vec<i32> {
    (0..len).map(|v| (v * 7 + 3) % (TINY_MASK - 1)).collect()
}

fn filled(model: &DeepSeekV4Model, tokens: &[i32]) -> CanvasSequence {
    let mut sequence = model.new_canvas_sequence();
    let _ = model.append(tokens, &mut sequence);
    sequence
}

fn largest_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.is_finite() || b.is_finite())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The logits of slot `row` of a `[1, L, vocab]` read.
fn row(logits: &mlxcel_core::MlxArray, row: i32) -> Vec<f32> {
    array_to_vec_f32(&mlxcel_core::utils::slice_axis(logits, 1, row, row + 1))
}

// Recognition.

fn write_checkpoint(dir: &Path, model_type: &str, vocab: usize, mask_id: i32) {
    let config = serde_json::json!({ "model_type": model_type, "vocab_size": vocab });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let tokenizer = serde_json::json!({
        "added_tokens": [
            { "id": 151_645, "content": "<|im_end|>", "special": true },
            { "id": mask_id, "content": "[MASK]", "special": true },
        ],
        "model": { "type": "BPE", "vocab": {}, "merges": [] },
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

/// `ids` as the `[1, L]` input of a causal read.
fn row_ids(ids: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(ids, &[1, ids.len() as i32])
}

#[test]
fn mir_is_recognized_by_vocabulary_and_mask_token() {
    let recognized = |model_type, vocab, mask| {
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(dir.path(), model_type, vocab, mask);
        is_mir_checkpoint(dir.path())
    };
    assert!(recognized("deepseek_v4", VOCAB_SIZE, MASK_TOKEN_ID));
    assert!(!recognized("deepseek_v4", 129_280, MASK_TOKEN_ID));
    assert!(!recognized("deepseek_v4", VOCAB_SIZE, MASK_TOKEN_ID + 1));
    assert!(!recognized("qwen3", VOCAB_SIZE, MASK_TOKEN_ID));

    let dir = tempfile::tempdir().unwrap();
    assert!(!is_mir_checkpoint(dir.path()));
    write_checkpoint(dir.path(), "deepseek_v4", VOCAB_SIZE, MASK_TOKEN_ID);
    std::fs::remove_file(dir.path().join("tokenizer.json")).unwrap();
    assert!(!is_mir_checkpoint(dir.path()));
}

/// The short self-speculation block belongs to the Apple GPU, not to every Mac:
/// `MLXCEL_DEVICE=cpu` keeps the length the checkpoint is served with.
#[test]
fn only_self_speculation_on_an_apple_gpu_defaults_to_the_short_block() {
    let _guard = mlx_test_guard();
    let gpu = mlxcel_core::default_device_is_gpu();
    let speculative =
        |quantized| default_block_length(NldGenerationMode::LinearSpeculative, quantized);
    let short = gpu && mlxcel_core::metal_is_available();
    assert_eq!(speculative(false), if short { 8 } else { 16 });
    assert_eq!(speculative(true), if short { 6 } else { 16 });
    for quantized in [false, true] {
        let diffusion = default_block_length(NldGenerationMode::Diffusion, quantized);
        assert_eq!(diffusion, 16);
    }
    mlxcel_core::set_default_device(false);
    let on_cpu = [speculative(false), speculative(true)];
    mlxcel_core::set_default_device(gpu);
    assert_eq!(on_cpu, [16, 16]);
}

/// Block diffusion keeps the lengths MIR was trained with. Self-speculation
/// also takes 6, and nothing else in between.
#[test]
fn a_block_of_six_is_for_self_speculation_only() {
    use super::{check_block_length, parse_block_length};
    let (diffusion, speculative) = (
        NldGenerationMode::Diffusion,
        NldGenerationMode::LinearSpeculative,
    );
    for length in [8, 16, 32] {
        assert!(check_block_length(diffusion, length).is_ok());
        assert!(check_block_length(speculative, length).is_ok());
    }
    assert!(check_block_length(speculative, 6).is_ok());
    let err = check_block_length(diffusion, 6).unwrap_err();
    assert!(err.contains("diffusion must be 8, 16 or 32"), "{err}");
    for length in [0, 1, 4, 7, 12, 64] {
        assert!(check_block_length(diffusion, length).is_err());
        assert!(check_block_length(speculative, length).is_err());
        assert!(parse_block_length(&length.to_string()).is_err());
    }
    assert_eq!(parse_block_length("6"), Ok(6));
    assert!(parse_block_length("-8").is_err());
}

// The canvas rule.

fn rule(edit_threshold: Option<f32>, max_passes: usize) -> FillRule {
    FillRule {
        threshold: 0.9,
        edit_threshold,
        max_passes,
    }
}

#[test]
fn a_pass_fills_confident_slots_and_always_the_surest() {
    let rule = rule(None, 4);
    let mut canvas = Canvas::masked(100, 4);
    assert_eq!(canvas.tokens, [100, 101, 102, 103]);

    assert!(!canvas.step(&[1, 2, 3, 4], &[0.95, 0.5, 0.9, 0.1], &rule));
    assert_eq!(canvas.tokens, [1, 101, 3, 103]);
    assert_eq!(canvas.preview(&[9, 8, 7, 6]), [1, 8, 3, 6]);

    // Nothing reaches the threshold: only the surest slot is filled, and a
    // filled slot is left alone without editing.
    assert!(!canvas.step(&[9, 5, 9, 6], &[0.99, 0.2, 0.99, 0.3], &rule));
    assert_eq!(canvas.tokens, [1, 101, 3, 6]);
    assert!(canvas.step(&[9, 5, 9, 9], &[0.99, 0.2, 0.99, 0.99], &rule));
    assert_eq!(canvas.tokens, [1, 5, 3, 6]);
}

#[test]
fn the_last_allowed_pass_fills_every_slot() {
    let mut canvas = Canvas::masked(100, 3);
    assert!(canvas.step(&[1, 2, 3], &[0.1, 0.2, 0.3], &rule(None, 1)));
    assert_eq!(canvas.tokens, [1, 2, 3]);
}

#[test]
fn editing_rewrites_filled_slots_for_at_most_two_more_passes() {
    let rule = rule(Some(0.9), 100);
    let sure = [0.95, 0.95];

    // Two extra passes while each one still changes something.
    let mut canvas = Canvas::masked(100, 2);
    assert!(!canvas.step(&[1, 2], &sure, &rule));
    assert!(!canvas.step(&[1, 3], &sure, &rule));
    assert_eq!(canvas.tokens, [1, 3]);
    assert!(canvas.step(&[4, 3], &sure, &rule));
    assert_eq!(canvas.tokens, [4, 3]);

    // One is enough when it changes nothing, and an unsure disagreement is
    // not an edit.
    let mut canvas = Canvas::masked(100, 2);
    assert!(!canvas.step(&[1, 2], &sure, &rule));
    assert!(canvas.step(&[1, 9], &[0.95, 0.89], &rule));
    assert_eq!(canvas.tokens, [1, 2]);

    // Filled slots are edited while others are still masked, but a slot is
    // not edited in the pass that fills it.
    let mut canvas = Canvas::masked(100, 2);
    assert!(!canvas.step(&[1, 2], &[0.95, 0.1], &rule));
    assert!(!canvas.step(&[7, 2], &sure, &rule));
    assert_eq!(canvas.tokens, [7, 2]);
}

/// The reference reads an editing threshold of 0 as no editing, not as
/// "replace on any disagreement".
#[test]
fn an_editing_threshold_of_zero_turns_editing_off() {
    let rule = |edit_threshold| {
        FillRule::new(&MirGenerateOptions {
            block_length: 8,
            edit_threshold,
            ..MirGenerateOptions::default()
        })
    };
    for off in [None, Some(0.0)] {
        let rule = rule(off);
        assert_eq!((rule.edit_threshold, rule.max_passes), (None, 8));
    }
    let on = rule(Some(0.9));
    assert_eq!((on.edit_threshold, on.max_passes), (Some(0.9), 10));

    let mut canvas = Canvas::masked(100, 2);
    assert!(!canvas.step(&[1, 2], &[0.95, 0.1], &rule(Some(0.0))));
    assert!(canvas.step(&[7, 2], &[0.99, 0.95], &rule(Some(0.0))));
    assert_eq!(canvas.tokens, [1, 2]);
}

// Read-only passes.

/// Neither kind of read changes any cache component, and the canvas contents
/// leave no trace in a later causal forward.
#[test]
fn reads_leave_the_sequence_unchanged() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    // 130 tokens close a ratio-128 row; 131 leaves remainders in both pools.
    for len in [3, 130, 131] {
        let tokens = prompt(len);
        let mut untouched = filled(&model, &tokens);
        let expected = array_to_vec_f32(&model.append(&[5, 9], &mut untouched));

        for canvas in [vec![1; 16], (20..36).collect::<Vec<i32>>()] {
            let mut sequence = filled(&model, &tokens);
            let before = sequence.tensors();
            mlxcel_core::eval(&model.read_block(&canvas, &sequence));
            let (logits, rows) = model.read_causal(&row_ids(&canvas), &sequence);
            mlxcel_core::eval(&logits);
            drop(rows);
            assert_eq!(sequence.tensors(), before, "{len} tokens");
            let after = array_to_vec_f32(&model.append(&[5, 9], &mut sequence));
            assert_eq!(after, expected, "{len} tokens");
        }
    }
}

/// A causal read predicts what the ordinary forward does, and committing any
/// prefix of it leaves the state the ordinary forward would. Blocks of 6 start
/// at every phase of a ratio-4 window and before, across and after the end of
/// a ratio-128 one.
#[test]
fn a_committed_prefix_equals_an_ordinary_forward() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let sixteen = [1, 45, 125].map(|len| (len, 16, &[1usize, 2, 7, 16][..]));
    let six = [1, 45, 122, 123, 124, 125, 128].map(|len| (len, 6, &[1usize, 3, 6][..]));
    for (len, block, commits) in sixteen.into_iter().chain(six) {
        let tokens = prompt(len);
        let block: Vec<i32> = (0..block).map(|v| (v * 5 + 2) % 30).collect();
        for &n in commits {
            let mut read = filled(&model, &tokens);
            let (logits, rows) = model.read_causal(&row_ids(&block), &read);
            let mut ordinary = filled(&model, &tokens);
            let last = array_to_vec_f32(&model.append(&block[..n], &mut ordinary));
            let gap = largest_gap(&row(&logits, n as i32 - 1), &last);
            assert!(gap < 1e-3, "{len}+{n}: read differs by {gap}");

            model.commit(rows, n, &mut read);
            let a = array_to_vec_f32(&model.append(&[4, 8, 15], &mut read));
            let b = array_to_vec_f32(&model.append(&[4, 8, 15], &mut ordinary));
            let gap = largest_gap(&a, &b);
            assert!(gap < 1e-3, "{len}+{n}: continuation differs by {gap}");
        }
    }
}

#[test]
fn block_slots_see_later_slots_and_causal_rows_do_not() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let sequence = filled(&model, &prompt(20));
    let block: Vec<i32> = (0..8).collect();
    let mut changed = block.clone();
    changed[7] = 31;

    let first = |ids: &[i32]| row(&model.read_block(ids, &sequence), 0);
    assert!(largest_gap(&first(&block), &first(&changed)) > 1e-6);
    let first = |ids: &[i32]| row(&model.read_causal(&row_ids(ids), &sequence).0, 0);
    assert_eq!(first(&block), first(&changed));
}

/// A block of `B` sees exactly the last `W - B` committed tokens. One local
/// layer has no other path to the past.
#[test]
fn a_block_sees_the_window_less_its_own_length() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(&[0]);
    let (window, len) = (48usize, 60usize);
    let tokens = prompt(len as i32);
    for block_len in [6usize, 8, 16, 32] {
        let block = vec![TINY_MASK; block_len];
        let read = |tokens: &[i32]| {
            let sequence = filled(&model, tokens);
            array_to_vec_f32(&model.read_block(&block, &sequence))
        };
        let base = read(&tokens);
        let oldest_seen = len - (window - block_len);
        for (position, seen) in [(oldest_seen - 1, false), (oldest_seen, true)] {
            let mut other = tokens.clone();
            other[position] = (other[position] + 11) % 30;
            let gap = largest_gap(&read(&other), &base);
            assert_eq!(
                gap > 0.0,
                seen,
                "block {block_len}, position {position}: {gap}"
            );
        }
    }
}

// The decode loops.

fn options(max_new_tokens: usize) -> MirGenerateOptions {
    MirGenerateOptions {
        max_new_tokens,
        ignore_eos: true,
        ..MirGenerateOptions::default()
    }
}

fn greedy(model: &DeepSeekV4Model, prompt: &[i32], n: usize, banned: Option<usize>) -> Vec<i32> {
    let mut sequence = model.new_canvas_sequence();
    let mut logits = model.append(prompt, &mut sequence);
    let mut out = Vec::new();
    while out.len() < n {
        let row = array_to_vec_f32(&logits);
        let best = (0..row.len())
            .filter(|&id| Some(id) != banned)
            .reduce(|a, b| if row[b] > row[a] { b } else { a })
            .unwrap() as i32;
        out.push(best);
        logits = model.append(&[best], &mut sequence);
    }
    out
}

fn run(
    model: &DeepSeekV4Model,
    mode: NldGenerationMode,
    options: &MirGenerateOptions,
) -> (Vec<i32>, super::MirGenerationStats) {
    let mut out = Vec::new();
    let stats = model
        .generate_mir_streaming(&prompt(23), mode, options, |id| {
            out.push(id);
            true
        })
        .expect("generation runs");
    (out, stats)
}

/// Long enough to wrap the window, to complete ratio-128 rows and to pass
/// `index_topk`, so every cache path takes part.
#[test]
fn self_speculation_equals_greedy_decoding() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let expected = greedy(&model, &prompt(23), 140, Some(1));
    for block_length in [6, 8, 16, 32] {
        let options = MirGenerateOptions {
            block_length,
            ..options(140)
        };
        let (out, stats) = run(&model, NldGenerationMode::LinearSpeculative, &options);
        assert_eq!(out, expected, "block {block_length}");
        assert_eq!(stats.finish_reason, NldFinishReason::Length);
        assert_eq!(stats.canvas_passes, stats.blocks);
        assert_eq!(stats.causal_passes, stats.blocks);
    }
    // A budget that ends anywhere in a block cuts it there.
    for budget in 1..=13 {
        let options = MirGenerateOptions {
            block_length: 6,
            ..options(budget)
        };
        let (out, _) = run(&model, NldGenerationMode::LinearSpeculative, &options);
        assert_eq!(out, expected[..budget]);
    }
}

/// Neither tokens nor previews contain a mask or stop id, previews extend the
/// committed text, and the last one is the final text of a round.
#[test]
fn tokens_and_previews_never_contain_reserved_ids() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    for mode in [
        NldGenerationMode::Diffusion,
        NldGenerationMode::LinearSpeculative,
    ] {
        for edit_threshold in [None, Some(0.02)] {
            let options = MirGenerateOptions {
                edit_threshold,
                threshold: 0.05,
                ..options(37)
            };
            let committed = std::cell::RefCell::new(Vec::new());
            let mut previews = 0;
            let mut on_token = |id| {
                committed.borrow_mut().push(id);
                true
            };
            let mut on_preview = |ids: &[i32]| {
                previews += 1;
                assert!(ids.starts_with(&committed.borrow()));
                assert!(ids.len() <= 37);
                assert!(
                    ids.iter()
                        .all(|&id| (0..TINY_MASK).contains(&id) && id != 1)
                );
                true
            };
            let stats = model
                .generate_mir(
                    &prompt(23),
                    mode,
                    &options,
                    &mut on_token,
                    Some((NonZeroUsize::MIN, &mut on_preview)),
                )
                .expect("generation runs");
            assert_eq!(committed.borrow().len(), 37, "the budget cuts a block");
            assert_eq!(stats.generated_tokens, 37);
            assert_eq!(stats.finish_reason, NldFinishReason::Length);
            assert!(
                committed
                    .borrow()
                    .iter()
                    .all(|id| (0..TINY_MASK).contains(id))
            );
            assert!(previews >= stats.canvas_passes);
        }
    }
}

/// The diffusion loop scores each pass on the block it traced, against the
/// causally committed text before it.
#[test]
fn diffusion_denoises_against_the_committed_prefix() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let mut steps = Vec::new();
    let mut out = Vec::new();
    let options = MirGenerateOptions {
        block_length: 8,
        ..options(16)
    };
    let stats = model
        .generate_mir_traced(
            &prompt(23),
            NldGenerationMode::Diffusion,
            &options,
            &mut |id| {
                out.push(id);
                true
            },
            None,
            &mut |step| steps.push(step),
        )
        .expect("generation runs");
    assert_eq!((stats.blocks, stats.causal_passes), (2, 1));
    let second: Vec<&Vec<i32>> = steps
        .iter()
        .filter_map(|step| match step {
            MirStepTrace::Denoise { block: 1, canvas } => Some(canvas),
            _ => None,
        })
        .collect();
    assert_eq!(second.last().unwrap().as_slice(), &out[8..]);

    let text: Vec<i32> = prompt(23)
        .into_iter()
        .chain(out[..8].iter().copied())
        .collect();
    let sequence = filled(&model, &text);
    let masks: Vec<i32> = (TINY_MASK + 1..TINY_MASK + 9).collect();
    let first = model.read_block(&masks, &sequence);
    for (slot, &token) in second[0].iter().enumerate() {
        if token < TINY_MASK {
            let scores = row(&first, slot as i32);
            let top = (0..scores.len())
                .filter(|&id| id != 1)
                .map(|id| scores[id])
                .fold(f32::MIN, f32::max);
            assert!(top - scores[token as usize] < 1e-3, "slot {slot}");
        }
    }
}

#[test]
fn stop_ids_receivers_and_cancellation_end_a_generation() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    for mode in [
        NldGenerationMode::Diffusion,
        NldGenerationMode::LinearSpeculative,
    ] {
        let (all, _) = run(&model, mode, &options(40));
        // A stop id in the middle of a block truncates there.
        let stop = all[20];
        let cut = all.iter().position(|&id| id == stop).unwrap();
        let options_with_stop = MirGenerateOptions {
            ignore_eos: false,
            extra_eos_token_ids: vec![stop],
            ..options(40)
        };
        let (out, stats) = run(&model, mode, &options_with_stop);
        let natural = all.iter().position(|&id| id == 1).unwrap_or(all.len());
        if natural > cut {
            assert_eq!(out, all[..cut], "{mode:?}");
        }
        assert_eq!(stats.finish_reason, NldFinishReason::Stop);

        // A receiver that has enough stops the run on that token.
        let mut taken = 0;
        let stats = model
            .generate_mir_streaming(&prompt(23), mode, &options(40), |_| {
                taken += 1;
                taken < 5
            })
            .unwrap();
        assert_eq!((taken, stats.finish_reason), (5, NldFinishReason::Aborted));

        // The flag is seen before the next forward pass.
        let cancel = Arc::new(AtomicBool::new(false));
        let options = MirGenerateOptions {
            cancel: Some(cancel.clone()),
            ..options(40)
        };
        let mut previews = 0;
        let stats = model
            .generate_mir(
                &prompt(23),
                mode,
                &options,
                &mut |_| true,
                Some((NonZeroUsize::MIN, &mut |_| {
                    previews += 1;
                    cancel.store(true, Ordering::Relaxed);
                    true
                })),
            )
            .unwrap();
        assert_eq!(stats.finish_reason, NldFinishReason::Aborted);
        assert_eq!((stats.canvas_passes, stats.causal_passes), (1, 0));
        assert_eq!(previews, 1);
    }
}

/// Self-speculation queues the verification before it reads the draft, so a
/// round that ends on its draft leaves that pass on the GPU. The server releases
/// the buffers of a request as soon as it ends, which frees none still in use.
#[test]
fn a_round_that_ends_early_leaves_no_work_on_the_gpu() {
    let _guard = mlx_test_guard();
    // Only a draft reads the mask ids, so only a draft scores as NaN.
    let mut model = tiny_mir_base(RATIOS, |weights| {
        let table = &weights["model.embed_tokens.weight"];
        let words = mlxcel_core::utils::slice_axis(table, 0, 0, TINY_MASK);
        let masks = mlxcel_core::utils::slice_axis(table, 0, TINY_MASK, 80);
        let masks = mlxcel_core::multiply_scalar(&masks, f32::NAN);
        let table = mlxcel_core::concatenate(&words, &masks, 0);
        weights.insert("model.embed_tokens.weight".to_string(), table);
    });
    model.enable_mir_with(TINY_MASK, 80).unwrap();
    let options = MirGenerateOptions {
        block_length: 32,
        ..options(40)
    };
    for _ in 0..8 {
        let mode = NldGenerationMode::LinearSpeculative;
        let mut taken = 0;
        let end = model.generate_mir_streaming(&prompt(200), mode, &options, |_| {
            taken += 1;
            true
        });
        let held = mlxcel_core::memory::active_memory();
        assert!(end.unwrap_err().contains("not finite"));
        assert_eq!(taken, 1, "the prefill's token");
        mlxcel_core::synchronize_default();
        assert_eq!(held, mlxcel_core::memory::active_memory());
    }
}

/// The draft is read while the verification queued behind it runs. A read that
/// queues a copy of its own would come back only when both are done.
#[test]
fn reading_a_draft_does_not_wait_for_later_work() {
    let _guard = mlx_test_guard();
    let scores = mlxcel_core::from_slice_f32(&[0.5, 2.0, 1.0, 4.0, 3.0, -1.0], &[1, 2, 3]);
    let draft = Best::new(&scores);
    mlxcel_core::async_eval_all_or_defer(&[&draft.tokens, &draft.scores]);
    let unit = mlxcel_core::full_f32(&[1024, 1024], 1.0 / 1024.0, mlxcel_core::dtype::FLOAT32);
    let mut later = mlxcel_core::copy(&unit);
    for _ in 0..200 {
        later = mlxcel_core::matmul(&later, &unit);
    }
    mlxcel_core::async_eval_all_or_defer(&[&later]);

    let start = std::time::Instant::now();
    let read = draft.read().unwrap();
    let waited = start.elapsed();
    mlxcel_core::eval(&later);
    let all = start.elapsed();
    assert_eq!(read, (vec![1, 0], vec![2.0, 4.0]));
    assert!(waited < all / 2, "read after {waited:?} of {all:?}");
}

/// With a preview due, the draft is read before its verification is built, so
/// that it is on show meanwhile. The tokens do not depend on that order.
#[test]
fn previews_do_not_change_the_tokens_of_self_speculation() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let mode = NldGenerationMode::LinearSpeculative;
    let (expected, quiet) = run(&model, mode, &options(90));
    for interval in [1, 2, 3] {
        let interval = NonZeroUsize::new(interval).unwrap();
        let mut out = Vec::new();
        let mut drafts = 0;
        let mut on_token = |id| {
            out.push(id);
            true
        };
        let mut on_preview = |_: &[i32]| {
            drafts += 1;
            true
        };
        let stats = model
            .generate_mir(
                &prompt(23),
                mode,
                &options(90),
                &mut on_token,
                Some((interval, &mut on_preview)),
            )
            .unwrap();
        assert_eq!(out, expected, "interval {interval}");
        assert_eq!(stats.blocks, quiet.blocks);
        assert_eq!(stats.canvas_passes, quiet.canvas_passes);
        // The draft and the verified text, except after the last round.
        assert!(drafts >= 2 * (stats.blocks / interval) - 1, "{drafts}");
    }
}

#[test]
fn unusable_requests_are_refused() {
    let _guard = mlx_test_guard();
    let refuse = |model: &DeepSeekV4Model, prompt: &[i32], options: &MirGenerateOptions| {
        model
            .generate_mir_streaming(prompt, NldGenerationMode::Diffusion, options, |_| true)
            .expect_err("must be refused")
    };
    let ordinary = tiny_deepseek_v4_model();
    assert!(refuse(&ordinary, &[1, 2], &options(4)).contains("MIR checkpoint"));

    let model = tiny_mir_model(RATIOS);
    assert!(refuse(&model, &[], &options(4)).contains("empty"));
    assert!(refuse(&model, &[80], &options(4)).contains("outside the vocabulary"));
    let block = MirGenerateOptions {
        block_length: 12,
        ..options(4)
    };
    assert!(refuse(&model, &[1], &block).contains("must be 8, 16 or 32"));
    let six = MirGenerateOptions {
        block_length: 6,
        ..options(4)
    };
    assert!(refuse(&model, &[1], &six).contains("must be 8, 16 or 32"));
    let threshold = MirGenerateOptions {
        edit_threshold: Some(1.5),
        ..options(4)
    };
    assert!(refuse(&model, &[1], &threshold).contains("edit threshold"));
}

/// A mask id past the embedding table would be an out-of-range gather, and a
/// head of another width could not take the ban on the mask ids.
#[test]
fn a_vocabulary_the_weights_do_not_have_is_refused() {
    let _guard = mlx_test_guard();
    for declared in [64, 96] {
        let mut model = tiny_mir_base(RATIOS, |_| {});
        let err = model.enable_mir_with(TINY_MASK, declared).unwrap_err();
        assert!(
            err.contains(&format!("declares {declared} tokens")),
            "{err}"
        );
    }
    let mut model = tiny_mir_base(RATIOS, |weights| {
        let short = mlxcel_core::zeros(&[60, 8], mlxcel_core::dtype::FLOAT32);
        weights.insert("model.embed_tokens.weight".to_string(), short);
    });
    let err = model.enable_mir_with(TINY_MASK, 80).unwrap_err();
    assert!(err.contains("embeds 60 and scores 80"), "{err}");
}

/// Scores that are not numbers end the request; the loops used to go on with
/// token 0 up to the budget.
#[test]
fn scores_that_are_not_numbers_end_the_generation() {
    let _guard = mlx_test_guard();
    let mut model = tiny_mir_base(RATIOS, |weights| {
        let nan = mlxcel_core::full_f32(&[8], f32::NAN, mlxcel_core::dtype::FLOAT32);
        weights.insert("model.norm.weight".to_string(), nan);
    });
    model.enable_mir_with(TINY_MASK, 80).unwrap();
    for mode in [
        NldGenerationMode::Diffusion,
        NldGenerationMode::LinearSpeculative,
    ] {
        let mut taken = 0;
        let err = model
            .generate_mir_streaming(&prompt(23), mode, &options(40), |_| {
                taken += 1;
                true
            })
            .unwrap_err();
        assert!(err.contains("not finite"), "{err}");
        assert_eq!(taken, 0);
    }
}

/// The caches are written after the last read of a generation, so a failure
/// there is found by whatever evaluates next on this thread.
#[test]
fn a_failure_left_by_an_earlier_generation_is_not_reported_again() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let one = mlxcel_core::full_f32(&[2], 1.0, mlxcel_core::dtype::FLOAT32);
    let huge = mlxcel_core::broadcast_to(&one, &[1 << 20, 1 << 21, 2]);
    mlxcel_core::eval_all_or_defer(&[&mlxcel_core::contiguous(&huge, false)]);
    let (out, _) = run(&model, NldGenerationMode::Diffusion, &options(4));
    assert_eq!(out.len(), 4);
}

/// The scheduler's `ar` path on a MIR checkpoint scores in f32 and cannot
/// sample a mask id either; an ordinary checkpoint keeps its own logits.
#[test]
fn scheduler_logits_exclude_mask_ids_for_mir_only() {
    let _guard = mlx_test_guard();
    let ids = mlxcel_core::from_slice_i32(&[3, 4, 5, 6], &[2, 2]);
    let step = mlxcel_core::from_slice_i32(&[7, 8], &[2, 1]);
    let logits = |model: &DeepSeekV4Model| {
        let mut a = model.make_layer_state().unwrap();
        let mut b = model.make_layer_state().unwrap();
        let rows: &mut [&mut [_]] = &mut [&mut a, &mut b];
        model
            .forward_layer_state(&LayerStateForward::tokens(&ids), rows)
            .unwrap();
        let logits = model
            .forward_layer_state(&LayerStateForward::tokens(&step), rows)
            .unwrap();
        array_to_vec_f32(&logits)
    };
    let mir = logits(&tiny_mir_model(RATIOS));
    for row in mir.chunks(80) {
        let (words, masks) = row.split_at(TINY_MASK as usize);
        assert!(words.iter().all(|v| v.is_finite()));
        assert!(masks.iter().all(|v| *v == f32::NEG_INFINITY));
    }
    assert!(
        logits(&tiny_deepseek_v4_model())
            .iter()
            .all(|v| v.is_finite())
    );
}

/// A repetition ends a generation on the token that completes it, wherever in
/// a block that is, and only when the caller asks for it.
#[test]
fn a_repetition_of_final_tokens_ends_a_generation_on_request() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    for (mode, block_length, repeated) in [
        (NldGenerationMode::Diffusion, 32, (1, 3)),
        // Twelve tokens, so the repetition spans blocks.
        (NldGenerationMode::LinearSpeculative, 8, (4, 3)),
    ] {
        let plain = MirGenerateOptions {
            block_length,
            ..options(140)
        };
        let (all, stats) = run(&model, mode, &plain);
        assert_eq!(
            (all.len(), stats.finish_reason),
            (140, NldFinishReason::Length)
        );

        let (size, count) = repeated;
        let end = (size * count..=all.len())
            .find(|&end| {
                let tail = &all[end - size * count..end];
                tail.iter().zip(&tail[size..]).all(|(a, b)| a == b)
            })
            .expect("the answer repeats itself");
        let stopping = MirGenerateOptions {
            loop_detection: LoopDetectionConfig::new(size, size, count),
            ..plain
        };
        let (out, stats) = run(&model, mode, &stopping);
        assert_eq!(out, all[..end], "{mode:?}");
        assert_eq!(stats.finish_reason, NldFinishReason::RepetitionLoop);
        assert_eq!(stats.generated_tokens, end);

        // The token limit wins on the same token, as in the batched scheduler.
        let limited = MirGenerateOptions {
            max_new_tokens: end,
            ..stopping
        };
        let (out, stats) = run(&model, mode, &limited);
        assert_eq!(
            (out.len(), stats.finish_reason),
            (end, NldFinishReason::Length)
        );
    }
}

/// Early passes predict one pattern for many slots. That is not an answer yet.
#[test]
fn a_repetition_in_an_open_block_does_not_end_a_generation() {
    let _guard = mlx_test_guard();
    let model = tiny_mir_model(RATIOS);
    let generate = |length, options: &MirGenerateOptions| {
        let (mut out, mut previews) = (Vec::new(), Vec::new());
        let mut on_token = |id| {
            out.push(id);
            true
        };
        let mut on_preview = |snapshot: &[i32]| {
            previews.push(snapshot.to_vec());
            true
        };
        let snapshots: Option<(NonZeroUsize, SnapshotCallback<'_>)> =
            Some((NonZeroUsize::MIN, &mut on_preview));
        let mode = NldGenerationMode::Diffusion;
        let stats = model
            .generate_mir(&prompt(length), mode, options, &mut on_token, snapshots)
            .unwrap();
        (out, previews, stats.finish_reason)
    };
    // Two equal tokens are the repetition. A preview reaches to the end of its
    // block, so one that ends in a repetition would stop the generation where
    // the block starts. That has to be before the answer itself stops.
    let loop_detection = LoopDetectionConfig::new(1, 1, 2);
    let repeats = |tokens: &[i32]| detect_repetition_loop(tokens, &loop_detection);
    let plain = options(48);
    let mut checked = 0;
    for length in 8..40 {
        let (all, previews, _) = generate(length, &plain);
        let end = (1..=all.len()).find(|&end| repeats(&all[..end]));
        let start = |preview: &[i32]| (preview.len() - 1) / plain.block_length * plain.block_length;
        if !previews
            .iter()
            .any(|p| repeats(p) && end.is_none_or(|end| start(p) < end))
        {
            continue;
        }
        checked += 1;
        let detecting = MirGenerateOptions {
            loop_detection,
            ..plain.clone()
        };
        let (out, _, finish_reason) = generate(length, &detecting);
        assert_eq!(out, all[..end.unwrap_or(all.len())], "prompt of {length}");
        // On the last token, the token limit wins.
        let stopped = end.is_some_and(|end| end < all.len());
        assert_eq!(finish_reason == NldFinishReason::RepetitionLoop, stopped);
    }
    assert!(checked > 0, "no preview repeats before the answer does");
}
