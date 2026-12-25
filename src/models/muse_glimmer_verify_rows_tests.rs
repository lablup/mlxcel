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

//! Row-wise verify attention on Muse Glimmer (issue #4172): a decoder with
//! the 30B attention geometry (32 query heads over 2 KV heads, head_dim 128,
//! so a 4-row block is 64 GQA rows and leaves Metal's `sdpa_vector`) must
//! verify a block byte for byte like the single-token decode chain, before
//! and after its sliding ring wraps.

use super::batched_speculative::tests::{as_rows, prefill_rows};
use super::speculative_tests::spec_weights;
use super::*;
use crate::models::embedding_test_support::mlx_test_guard;
use mlxcel_core::weights::WeightMap;

pub(super) const VOCAB: usize = 16;
pub(super) const WINDOW: usize = 24;

fn gqa16_model() -> MuseGlimmerTextModel {
    gqa16_model_in(mlxcel_core::dtype::BFLOAT16)
}

/// The decoder with its floating-point weights in `dtype`.
pub(super) fn gqa16_model_in(dtype: i32) -> MuseGlimmerTextModel {
    gqa16_model_with(dtype, true)
}

/// [`gqa16_model_in`], with the projections and the head 4-bit affine
/// (`quantized`, as the 4-bit checkpoints) or left dense (as the bf16 one).
fn gqa16_model_with(dtype: i32, quantized: bool) -> MuseGlimmerTextModel {
    let config: MuseGlimmerTextConfig = serde_json::from_value(serde_json::json!({
        "model_type": "muse_glimmer_text",
        "hidden_size": 64,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "vocab_size": VOCAB,
        "tie_word_embeddings": false,
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": WINDOW,
        "qk_scale_factor": 1.0,
        "output_multiplier": 0.2,
        "final_logit_softcapping": 20.0,
        "layer_rope_theta": [500000.0, null],
        "quantization": {"group_size": 64, "bits": 4}
    }))
    .unwrap();
    // Every projection and the head 4-bit affine, as in the checkpoint: the
    // quantized vector kernels keep each row's product independent of the
    // block width, which isolates the attention step under test.
    let mut weights: WeightMap = spec_weights(&config)
        .into_iter()
        .map(|(name, w)| (name, mlxcel_core::astype(&w, dtype)))
        .collect();
    let names: Vec<String> = weights
        .keys()
        .filter(|name| name.ends_with("proj.weight") || name.as_str() == "lm_head.weight")
        .filter(|_| quantized)
        .cloned()
        .collect();
    for name in names {
        let dense = weights.remove(&name).expect("listed weight");
        let packed = mlxcel_core::quantize_weights(&dense, 64, 4);
        let prefix = name.trim_end_matches(".weight");
        weights.insert(name.clone(), mlxcel_core::quantized_weights_w(&packed));
        weights.insert(
            format!("{prefix}.scales"),
            mlxcel_core::quantized_weights_scales(&packed),
        );
        weights.insert(
            format!("{prefix}.biases"),
            mlxcel_core::quantized_weights_biases(&packed),
        );
    }
    MuseGlimmerTextModel::from_weights(
        &weights,
        &config,
        "model.language_model",
        "lm_head",
        vec![200_001],
        vec![],
    )
    .unwrap()
}

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn row_bytes(logits: &MlxArray, row: i32) -> Vec<u8> {
    let shape = mlxcel_core::array_shape(logits);
    let cell = mlxcel_core::slice(logits, &[0, row, 0], &[1, row + 1, shape[2]]);
    mlxcel_core::array_to_raw_bytes(&cell)
}

/// Three verify rounds of width 4 (two partially accepted and rewound), from
/// a short prompt and from one longer than the window, each against the
/// decode chain the committed tokens imply. The long prompt's ring has
/// wrapped before the first round, so the buffered block keys sit in a
/// different physical order than the chain's ring.
#[test]
fn width_four_verify_matches_the_decode_chain_past_the_window() {
    let _guard = mlx_test_guard();
    let model = gqa16_model();
    const WIDTH: usize = 4;
    for prompt_len in [6usize, WINDOW + 13, 3 * WINDOW + 5] {
        let prompt: Vec<i32> = (0..prompt_len)
            .map(|i| ((i * 7 + 3) % VOCAB) as i32)
            .collect();
        let mut block_caches = model.make_speculative_caches();
        model.enable_speculative_buffers(&mut block_caches, speculative_buffer_size(WIDTH));
        let _ = model.forward_speculative(&ids(&prompt), &mut block_caches, &[], false);
        let mut chain_caches = model.make_speculative_caches();
        let _ = model.forward_speculative(&ids(&prompt), &mut chain_caches, &[], false);

        for (round, accepted) in [1, 3, 0].into_iter().enumerate() {
            let block: Vec<i32> = (0..WIDTH)
                .map(|i| ((i * 5 + round * 11 + 1) % VOCAB) as i32)
                .collect();
            let out = model.forward_speculative(&ids(&block), &mut block_caches, &[], true);
            // The chain decodes only the committed rows, so later rounds
            // start from the rewound state classic decode would hold.
            for (row, token) in block.iter().take(accepted as usize + 1).enumerate() {
                let step =
                    model.forward_speculative(&ids(&[*token]), &mut chain_caches, &[], false);
                assert_eq!(
                    row_bytes(&out.logits, row as i32),
                    row_bytes(&step.logits, 0),
                    "prompt {prompt_len}, round {round}, row {row}: the verify block left \
                     the decode chain"
                );
            }
            model.rollback_speculative_cache(&mut block_caches, accepted, WIDTH as i32);
        }
    }
}

/// Whether the CUDA verify products were measured on this device: compute
/// capability 12.1 (GB10, issue #4419). On other CUDA devices the tests print
/// what they see, since the exactness probe decides there.
fn cuda_verify_rows_measured() -> bool {
    mlxcel_core::cuda_arch::cuda_compute_capability() == Some((12, 1))
}

/// Every verify row of `model` at each of `widths`, from a short prompt and
/// from one past the window, against the decode chain: the `(width, prompt,
/// row)` triples that differ.
fn rows_off_the_decode_chain(
    model: &MuseGlimmerTextModel,
    widths: &[usize],
) -> Vec<(usize, usize, usize)> {
    let mut off = Vec::new();
    for &width in widths {
        for prompt_len in [6usize, WINDOW + 13] {
            let prompt: Vec<i32> = (0..prompt_len)
                .map(|i| ((i * 7 + 3) % VOCAB) as i32)
                .collect();
            let block: Vec<i32> = (0..width).map(|i| ((i * 5 + 1) % VOCAB) as i32).collect();
            let mut block_caches = model.make_speculative_caches();
            model.enable_speculative_buffers(&mut block_caches, speculative_buffer_size(width));
            let _ = model.forward_speculative(&ids(&prompt), &mut block_caches, &[], false);
            let mut chain_caches = model.make_speculative_caches();
            let _ = model.forward_speculative(&ids(&prompt), &mut chain_caches, &[], false);
            let out = model.forward_speculative(&ids(&block), &mut block_caches, &[], true);
            for (row, token) in block.iter().enumerate() {
                let step =
                    model.forward_speculative(&ids(&[*token]), &mut chain_caches, &[], false);
                if row_bytes(&out.logits, row as i32) != row_bytes(&step.logits, 0) {
                    off.push((width, prompt_len, row));
                }
            }
        }
    }
    off
}

/// Issue #4419: on CUDA a verify block of the 4-bit decoder at the widths the
/// Glimmer drafters use past 7 rows (DFlash2's 8, the assistant's ceiling of
/// 16) equals the decode chain byte for byte. Before, its projections ran in
/// groups of 8 rows, which CUDA's `QuantizedMatmul` sends to `qmm_sm80` while
/// a decode step runs `qmv`.
#[test]
fn wide_quantized_verify_matches_the_decode_chain_on_cuda() {
    let _guard = mlx_test_guard();
    if !mlxcel_core::row_invariant::on_cuda() {
        eprintln!("skipping: the decode-step verify products are the CUDA route");
        return;
    }
    let off = rows_off_the_decode_chain(&gqa16_model(), &[8, 12, 16]);
    if cuda_verify_rows_measured() {
        assert!(
            off.is_empty(),
            "(width, prompt, row) off the chain: {off:?}"
        );
    } else {
        eprintln!("(width, prompt, row) off the chain on this device: {off:?}");
    }
}

/// Issue #4419: the same for the dense decoder (the bf16 checkpoint), from
/// the assistant's 4 rows up. A dense `matmul` of several rows leaves the
/// one-row `gemv` on CUDA; the verify block runs `gemv_rows` instead.
///
/// This holds the `gemv_rows` route to the chain; it does not fail without
/// it, because at this model's 64-wide products the kernels happen to round
/// alike. The difference needs wider products: the real bf16 checkpoint
/// (`real_checkpoint_probe_passes_at_the_drafter_widths`, 140626 of 404096
/// logit bytes at width 4 without the route) and, without a checkpoint,
/// `decode_step_linear_rows_match_one_row_forwards_on_cuda` in `mlxcel-core`.
#[test]
fn dense_verify_matches_the_decode_chain_on_cuda() {
    let _guard = mlx_test_guard();
    if !mlxcel_core::row_invariant::on_cuda() {
        eprintln!("skipping: the decode-step verify products are the CUDA route");
        return;
    }
    let model = gqa16_model_with(mlxcel_core::dtype::BFLOAT16, false);
    let off = rows_off_the_decode_chain(&model, &[2, 4, 8, 16]);
    if cuda_verify_rows_measured() {
        assert!(
            off.is_empty(),
            "(width, prompt, row) off the chain: {off:?}"
        );
    } else {
        eprintln!("(width, prompt, row) off the chain on this device: {off:?}");
    }
}

/// Issue #4419: the gate's past-window draw runs wherever a one-row decode
/// attention is reproducible at that length, and is left out on CUDA without
/// `MLXCEL_SDPA_DETERMINISTIC=1`, where the kernel choice differs between the
/// two arms whatever the verify does.
#[test]
fn the_long_draw_follows_the_reproducible_decode_attention() {
    let _guard = mlx_test_guard();
    let model = gqa16_model();
    let long = model.probe_long_context();
    if mlxcel_core::row_invariant::long_context_decode_reproducible() {
        assert_eq!(
            long,
            Some(crate::models::speculative_exactness_draws::past_window(
                model.sliding_cache_window as usize
            ))
        );
    } else {
        assert!(mlxcel_core::row_invariant::on_cuda());
        assert_eq!(long, None);
    }
}

/// One-row forwards on armed caches (the classic steps the B = 1 round loop
/// finishes with when the emission budget narrows the block to a width the
/// gate never probed, issue #4172 item 5) must equal the decode chain too,
/// past the window as well: the buffered sliding cache returns its keys in
/// chronological order, which a single fused query reduces in a different
/// order than the decode ring.
#[test]
fn one_row_steps_on_armed_caches_match_the_decode_chain_past_the_window() {
    let _guard = mlx_test_guard();
    let model = gqa16_model();
    for prompt_len in [6usize, WINDOW + 13, 3 * WINDOW + 5] {
        let prompt: Vec<i32> = (0..prompt_len)
            .map(|i| ((i * 7 + 3) % VOCAB) as i32)
            .collect();
        let mut armed = model.make_speculative_caches();
        model.enable_speculative_buffers(&mut armed, speculative_buffer_size(4));
        let _ = model.forward_speculative(&ids(&prompt), &mut armed, &[], false);
        let mut chain = model.make_speculative_caches();
        let _ = model.forward_speculative(&ids(&prompt), &mut chain, &[], false);
        for step in 0..(WINDOW + 6) {
            let token = ((step * 5 + 1) % VOCAB) as i32;
            let out = model.forward_speculative(&ids(&[token]), &mut armed, &[], true);
            let expected = model.forward_speculative(&ids(&[token]), &mut chain, &[], false);
            assert_eq!(
                row_bytes(&out.logits, 0),
                row_bytes(&expected.logits, 0),
                "prompt {prompt_len}, step {step}: a one-row step on the armed caches left \
                 the decode chain"
            );
        }
    }
}

/// Issue #4172 item 2: the request-time lookup reads memoized verdicts only.
/// With nothing recorded for a (rows, width) key it answers `None` (and the
/// window declines) rather than running the probe; seeded verdicts answer.
#[test]
fn cached_batched_verdict_never_probes() {
    use crate::models::speculative_exactness::seed_decision_for_test;
    let _guard = mlx_test_guard();
    // Width 9 is used by no other test on this geometry, so the
    // process-wide verdict cache starts empty for it.
    let model = gqa16_model();
    assert_eq!(model.dflash_batched_exactness_cached(3, 9), None);
    seed_decision_for_test(model.single_probe_key(9), true);
    assert_eq!(model.dflash_batched_exactness_cached(1, 9), Some(true));
    assert_eq!(
        model.dflash_batched_exactness_cached(3, 9),
        None,
        "the batched key is still unmeasured"
    );
    seed_decision_for_test(model.batched_probe_key(3, 9), true);
    assert_eq!(model.dflash_batched_exactness_cached(3, 9), Some(true));
    seed_decision_for_test(model.batched_probe_key(2, 9), false);
    assert_eq!(model.dflash_batched_exactness_cached(2, 9), Some(false));
}

/// A sliding cache armed before its prompt prefill (as the burst and the
/// probe arm it) and re-anchored after it reproduces the decode ring's key
/// order for every verify row, whether the prompt fits the window, fills it
/// exactly, overruns it into the speculative buffer or past it. Without the
/// re-anchor the cursor assumes the prompt was decoded row by row, which an
/// oversized prefill is not (issue #4172).
#[test]
fn ring_cursor_reanchored_after_prefill_matches_decode_order() {
    use mlxcel_core::utils::slice_axis;
    let _guard = mlx_test_guard();
    const W: i32 = 64;
    const WIDTH: i32 = 4;
    let make = |heads: i32, count: i32, salt: i32| {
        let data: Vec<f32> = (0..heads * count * 128)
            .map(|i| (((i * 31 + salt * 17) % 127) as f32 - 63.0) / 128.0)
            .collect();
        mlxcel_core::astype(
            &mlxcel_core::from_slice_f32(&data, &[1, heads, count, 128]),
            mlxcel_core::dtype::BFLOAT16,
        )
    };
    for buffer in [32, 64] {
        for prefill in [5, W - 2, W, W + 9, W + buffer, W + buffer + 1, 3 * W + 7] {
            let mut chain = mlxcel_core::cache::RotatingKVCache::new(W);
            let mut block = mlxcel_core::cache::RotatingKVCache::new(W);
            chain.update_and_fetch(make(2, prefill, 1), make(2, prefill, 2));
            block.enable_speculative_buffer(buffer).unwrap();
            block.update_and_fetch(make(2, prefill, 1), make(2, prefill, 2));
            block.reanchor_speculative_ring_after_prefill();
            let cursor = block.speculative_ring_cursor();
            let q = make(32, WIDTH, 3);
            let k = make(2, WIDTH, 7);
            let v = make(2, WIDTH, 11);
            let (keys, values) =
                block.update_and_fetch(mlxcel_core::copy(&k), mlxcel_core::copy(&v));
            let rows = crate::models::speculative_verify_attention::attend_verify_rows(
                &q, &keys, &values, 0.088, W, cursor,
            )
            .expect("an armed ring takes the row-wise path");
            for row in 0..WIDTH {
                let (ck, cv) = chain.update_and_fetch(
                    slice_axis(&k, 2, row, row + 1),
                    slice_axis(&v, 2, row, row + 1),
                );
                let expected = mlxcel_core::causal_attention(
                    &slice_axis(&q, 2, row, row + 1),
                    &ck,
                    &cv,
                    0.088,
                    0.0,
                    W,
                );
                assert_eq!(
                    mlxcel_core::array_to_raw_bytes(&slice_axis(&rows, 2, row, row + 1)),
                    mlxcel_core::array_to_raw_bytes(&expected),
                    "buffer {buffer}, prefill {prefill}, row {row}"
                );
            }
        }
    }
}

/// Real-checkpoint survey of the B = 1 verify at every width the Glimmer
/// drafters run (the v1 assistant's 2 to 4, DFlash2's default 8, operator
/// widths to 16): short draws and the past-window draw, with `qmv_wide` as
/// serving leaves it ([`serving_qmv_wide`]). `MLXCEL_GLIMMER_Q4_KV=1` stores
/// the global layers in Q4, as Glimmer 1.5 serves.
///
/// `MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-1.5-30b-int4 MLXCEL_GLIMMER_Q4_KV=1 cargo test ... -- --ignored --nocapture`
#[test]
#[ignore = "needs a Muse Glimmer checkpoint and the GPU lock"]
fn real_checkpoint_survey_of_wide_verify_exactness() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MLXCEL_GLIMMER_CHECKPOINT")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    // A 1.5 checkpoint carries its vision tower and loads as the VLM.
    let (loaded, _) = crate::loading::load_model(std::path::Path::new(&path))
        .expect("load the Glimmer checkpoint");
    let model = glimmer_text(&loaded, &path);
    if std::env::var("MLXCEL_GLIMMER_Q4_KV").is_ok_and(|v| v == "1") {
        model.kv_modes.set(vec![
            mlxcel_core::cache::KVCacheMode::Q4;
            model.layers.len()
        ]);
    }
    let qmv_wide = mlxcel_core::qmv_wide_enabled();
    mlxcel_core::set_qmv_wide(serving_qmv_wide(model));
    let long = crate::models::speculative_exactness_draws::past_window(
        model.sliding_cache_window as usize,
    );
    let mut inexact = Vec::new();
    for width in [2usize, 3, 4, 5, 6, 7, 8, 12, 16] {
        let verdict = model.probe_block_chain_exactness_at(width, &[8, 8, long]);
        eprintln!("width {width}: {}", verdict.reason());
        if !verdict.is_equal() {
            inexact.push(width);
        }
    }
    mlxcel_core::set_qmv_wide(qmv_wide);
    assert!(
        inexact.is_empty(),
        "inexact widths on this host: {inexact:?}"
    );
}

/// The B = 1 gate's own probe at the widths the Glimmer drafters verify at
/// (the assistant's 4 and 16, DFlash2's 8), one target per run (issue #4419):
///
/// `MLXCEL_GLIMMER_CHECKPOINT=models/muse-glimmer-30b-4bit cargo test ... -- --ignored --nocapture`
///
/// and the same for `muse-glimmer-30b-optiq-4bit` and `muse-glimmer-30b`.
/// On CUDA the gate leaves out its past-window draw unless
/// `MLXCEL_SDPA_DETERMINISTIC=1` (see `probe_long_context`); with the switch
/// this covers that draw too.
#[test]
#[ignore = "needs a Muse Glimmer checkpoint and the GPU lock"]
fn real_checkpoint_probe_passes_at_the_drafter_widths() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MLXCEL_GLIMMER_CHECKPOINT")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    if !std::path::Path::new(&path).join("config.json").exists() {
        assert!(
            !std::env::var("MLXCEL_REQUIRE_MODELS").is_ok_and(|v| v != "0"),
            "MLXCEL_REQUIRE_MODELS is set: {path} is not present"
        );
        eprintln!("skipping: {path} is not present");
        return;
    }
    let (loaded, _) = crate::loading::load_model(std::path::Path::new(&path))
        .expect("load the Glimmer checkpoint");
    let model = glimmer_text(&loaded, &path);
    eprintln!(
        "{path}: long draw {:?}",
        model
            .probe_long_context()
            .map(|len| format!("{len} tokens"))
    );
    let mut inexact = Vec::new();
    for width in [4usize, 16, 8] {
        let verdict = model.probe_block_chain_exactness(width);
        eprintln!("width {width}: {}", verdict.reason());
        if !verdict.is_equal() {
            inexact.push(width);
        }
    }
    assert!(inexact.is_empty(), "{path}: inexact widths {inexact:?}");
}

/// The `qmv_wide` setting serving runs `model` under: on once the target is
/// armed with the row-invariant products and its projections qualify (BF16
/// or F16 scales, issue #4185); off otherwise, as the exactness gate's retry
/// leaves it (Glimmer 1.5's FP32-scale projections, or a host without the
/// kernel).
pub(super) fn serving_qmv_wide(model: &MuseGlimmerTextModel) -> bool {
    model.arm_row_invariant_products();
    let x = mlxcel_core::zeros(&[1, model.hidden_size as i32], mlxcel_core::dtype::BFLOAT16);
    model.row_invariant_products()
        && mlxcel_core::row_invariant::quantized(model.lm_head.inner(), &x).is_some()
}

fn glimmer_text<'a>(loaded: &'a crate::LoadedModel, path: &str) -> &'a MuseGlimmerTextModel {
    match loaded {
        crate::LoadedModel::MuseGlimmerVLM(vlm) => &vlm.text.model,
        crate::LoadedModel::MuseGlimmer(text) => &text.model,
        _ => panic!("{path} did not load as Muse Glimmer"),
    }
}

/// Cost of the exact verify against the fused one it replaces, on a real
/// checkpoint: the median wall time of a `rows x width` verify forward with
/// `verify = true` (row-wise attention, chunked projections) and with
/// `verify = false` (the fused kernels the verify ran before issue #4172),
/// from a 512-token prefill.
#[test]
#[ignore = "needs a Muse Glimmer checkpoint and the GPU lock"]
fn real_checkpoint_cost_of_the_exact_verify() {
    let _guard = mlx_test_guard();
    let path = std::env::var("MLXCEL_GLIMMER_CHECKPOINT")
        .unwrap_or_else(|_| "models/muse-glimmer-30b-4bit".to_string());
    let (loaded, _) = crate::loading::load_model(std::path::Path::new(&path))
        .expect("load the Glimmer checkpoint");
    let model = glimmer_text(&loaded, &path);
    mlxcel_core::set_qmv_wide(false);
    let vocab = model.vocab_size;
    for (rows, width) in [(1usize, 2usize), (1, 4), (1, 8), (1, 16), (2, 4), (4, 4)] {
        let mut medians = Vec::new();
        for verify in [false, true] {
            let prompts: Vec<Vec<i32>> = (0..rows)
                .map(|r| {
                    (0..512)
                        .map(|i| ((i * 7 + r * 31 + 1) % vocab) as i32)
                        .collect()
                })
                .collect();
            let mut caches = prefill_rows(model, &prompts, width);
            let flat: Vec<i32> = (0..rows * width)
                .map(|i| ((i * 13 + 3) % vocab) as i32)
                .collect();
            let input = mlxcel_core::from_slice_i32(&flat, &[rows as i32, width as i32]);
            let mut times = Vec::new();
            for _ in 0..12 {
                let started = std::time::Instant::now();
                // The fused kernels have no window form: rows run in turn.
                if verify {
                    let out =
                        model.forward_speculative_rows(&input, &mut as_rows(&mut caches), &[]);
                    mlxcel_core::eval(&out.logits);
                } else {
                    for (r, row) in caches.iter_mut().enumerate() {
                        let r = r as i32;
                        let block = mlxcel_core::utils::slice_axis(&input, 0, r, r + 1);
                        let out = model.forward_speculative(&block, row, &[], false);
                        mlxcel_core::eval(&out.logits);
                    }
                }
                times.push(started.elapsed().as_secs_f64() * 1000.0);
                for row in &mut caches {
                    model.rollback_speculative_cache(row, -1, width as i32);
                }
            }
            times.sort_by(f64::total_cmp);
            medians.push(times[times.len() / 2]);
        }
        eprintln!(
            "rows {rows} width {width}: fused {:.2} ms, exact {:.2} ms ({:+.1}%)",
            medians[0],
            medians[1],
            (medians[1] / medians[0] - 1.0) * 100.0
        );
    }
}
