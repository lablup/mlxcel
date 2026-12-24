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

//! The DFlash target captures on the tiny `qwen4_exp` fixture (issue #3771).
//!
//! The expected tensor is built independently of the code under test: the
//! layer stack is walked by hand and the final mixer is applied to the
//! output of the tap layer, which is what upstream `Qwen4ExpModel.__call__`
//! appends for `capture_layer_ids`. Every path the burst runs (a one-pass
//! prefill, a chunked prefill, a single-row step, a verify block) must hand
//! the drafter that tensor, `[1, L, hidden]`, and not the tensor of a
//! neighbouring layer or the pre-mixer streams.

use std::sync::atomic::AtomicBool;

use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::super::parity_tests::{fixture, quantized_tiny_model, tiny_model};
use super::super::{Qwen4ExpCache, Qwen4ExpModel, RopeContext};
use mlxcel_core::prefill_plan::PrefillSplits;

/// Float32 fixture; the arms differ only in kernel shape (chunk widths,
/// per-row decode-equivalent forms), so roundings differ by ulps at most.
const RTOL: f32 = 2e-5;
const TAPS: [usize; 2] = [1, 2];

fn ids(tokens: &[i32]) -> UniquePtr<MlxArray> {
    mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32])
}

fn values(array: &MlxArray) -> Vec<f32> {
    let array = mlxcel_core::astype(array, dtype::FLOAT32);
    mlxcel_core::eval(&array);
    mlxcel_core::array_to_raw_bytes(&array)
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("4-byte chunk")))
        .collect()
}

/// `max |a - b| / max |b|`. Both sides must be finite: `f32::max` drops a
/// NaN, so a NaN tensor would otherwise compare with zero error.
fn rel_diff(actual: &MlxArray, expected: &MlxArray) -> f32 {
    let (actual, expected) = (values(actual), values(expected));
    assert_eq!(actual.len(), expected.len(), "shape mismatch");
    assert!(
        actual.iter().chain(&expected).all(|v| v.is_finite()),
        "non-finite value in a compared tensor"
    );
    let scale = expected
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(f32::MIN_POSITIVE);
    actual
        .iter()
        .zip(&expected)
        .map(|(a, e)| (a - e).abs())
        .fold(0.0, f32::max)
        / scale
}

fn prompt(len: usize) -> Vec<i32> {
    fixture("model")["prompt"]
        .as_array()
        .expect("prompt")
        .iter()
        .take(len)
        .map(|t| t.as_i64().expect("token") as i32)
        .collect()
}

fn rows(array: &MlxArray, start: i32, end: i32) -> UniquePtr<MlxArray> {
    let s = mlxcel_core::array_shape(array);
    mlxcel_core::slice(array, &[0, start, 0], &[s[0], end, s[2]])
}

/// The mixed hidden after EVERY layer for `tokens`, walked by hand from a
/// fresh state.
fn reference(model: &Qwen4ExpModel, tokens: &[i32]) -> Vec<UniquePtr<MlxArray>> {
    let input = ids(tokens);
    let mut caches: Vec<Qwen4ExpCache> = model.make_internal_caches();
    let embeddings = model.embed_tokens.forward(&input);
    let mut hidden = mlxcel_core::tile(&embeddings, &[1, 1, model.config.raw.hc_count as i32]);
    let positions = Qwen4ExpModel::text_positions(1, tokens.len() as i32, 0);
    let rope = RopeContext::new(&model.mrope, positions);
    let host = Qwen4ExpModel::host_tokens(&input);
    let mut mixed = Vec::new();
    for (layer, cache) in model.layers.iter().zip(caches.iter_mut()) {
        hidden = layer.forward(hidden, Some(host.as_slice()), cache, &rope);
        mixed.push(model.hyper_connection_mixer.collapse(&hidden, false));
    }
    mixed
}

fn assert_taps_match(label: &str, got: &[UniquePtr<MlxArray>], all: &[UniquePtr<MlxArray>]) {
    assert_eq!(got.len(), TAPS.len(), "{label}: one capture per tap");
    for (capture, &layer) in got.iter().zip(&TAPS) {
        let shape = mlxcel_core::array_shape(capture);
        let hidden = model_hidden(all);
        assert_eq!(shape[2], hidden, "{label}: a tap is [1, L, hidden]");
        let diff = rel_diff(capture, &all[layer]);
        assert!(diff <= RTOL, "{label}: tap {layer} differs by {diff}");
        // Not a neighbouring layer: the reference distinguishes them.
        for other in [layer - 1, layer + 1] {
            let diff = rel_diff(capture, &all[other]);
            assert!(diff > 1e-3, "{label}: tap {layer} reads layer {other}");
        }
    }
}

fn model_hidden(all: &[UniquePtr<MlxArray>]) -> i32 {
    mlxcel_core::array_shape(&all[0])[2]
}

fn slice_all(all: &[UniquePtr<MlxArray>], start: i32, end: i32) -> Vec<UniquePtr<MlxArray>> {
    all.iter().map(|a| rows(a, start, end)).collect()
}

#[test]
fn every_burst_path_captures_the_mixer_over_the_tap_layer_output() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let tokens = prompt(28);
    let (head, block) = (23, 4);
    let all = reference(&model, &tokens);
    let hidden = model.config.raw.hidden_size as i32;
    assert_eq!(model_hidden(&all), hidden);

    // One-pass prefill of the head.
    let mut caches = model.make_dflash_caches();
    let out = model
        .dflash_prefill(
            &ids(&tokens[..head]),
            &mut caches,
            &TAPS,
            0,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    assert_eq!(
        mlxcel_core::array_shape(&out.hidden_states[0]),
        vec![1, head as i32, hidden]
    );
    assert_taps_match(
        "one-pass prefill",
        &out.hidden_states,
        &slice_all(&all, 0, head as i32),
    );

    // Chunked prefill: the pieces concatenate to the same rows.
    let mut chunked = model.make_dflash_caches();
    let out = model
        .dflash_prefill(
            &ids(&tokens[..head]),
            &mut chunked,
            &TAPS,
            8,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    assert_taps_match(
        "chunked prefill",
        &out.hidden_states,
        &slice_all(&all, 0, head as i32),
    );

    // A single-row step after the prefill.
    let step = model
        .dflash_prefill(
            &ids(&tokens[head..head + 1]),
            &mut chunked,
            &TAPS,
            0,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    let at = head as i32;
    assert_taps_match(
        "single-row step",
        &step.hidden_states,
        &slice_all(&all, at, at + 1),
    );

    // A verify block after the prefill: decode-equivalent rows, same tensor.
    let verify = model.dflash_verify(&ids(&tokens[head..head + block]), &mut caches, &TAPS);
    let end = (head + block) as i32;
    assert_eq!(
        mlxcel_core::array_shape(&verify.hidden_states[0]),
        vec![1, block as i32, hidden]
    );
    assert_taps_match(
        "verify block",
        &verify.hidden_states,
        &slice_all(&all, at, end),
    );

    // The verify logits are the model's output, not a tap's.
    let mut plain = model.make_internal_caches();
    let _ = model.forward_hidden(&ids(&tokens[..head]), None, &mut plain, None);
    let expected = model.logits(&model.forward_hidden(
        &ids(&tokens[head..head + block]),
        None,
        &mut plain,
        None,
    ));
    let diff = rel_diff(&verify.logits, &expected);
    assert!(
        diff <= RTOL,
        "verify logits differ from the model output by {diff}"
    );
}

/// A capture window keeps the newest rows of the prompt only, across pieces.
#[test]
fn a_limited_prefill_captures_only_the_newest_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let tokens = prompt(23);
    let all = reference(&model, &tokens);
    let mut caches = model.make_dflash_caches();
    model.limit_dflash_prefill_capture(&mut caches, 10);
    let out = model
        .dflash_prefill(
            &ids(&tokens),
            &mut caches,
            &TAPS,
            8,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    assert_eq!(mlxcel_core::array_shape(&out.hidden_states[0])[1], 10);
    assert_taps_match(
        "windowed prefill",
        &out.hidden_states,
        &slice_all(&all, 13, 23),
    );
}

/// A rejected tail is rolled back through the verify output's own capture:
/// the next step matches a run that never saw the rejected rows.
#[test]
fn rollback_through_the_verify_output_matches_a_run_without_the_rejected_rows() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let tokens = prompt(30);
    let head = 21;
    let mut caches = model.make_dflash_caches();
    let _ = model
        .dflash_prefill(
            &ids(&tokens[..head]),
            &mut caches,
            &TAPS,
            0,
            PrefillSplits::NONE,
            &AtomicBool::new(false),
        )
        .expect("not cancelled");
    let rejected = [5, 9, 11];
    let block = [
        tokens[head],
        tokens[head + 1],
        rejected[0],
        rejected[1],
        rejected[2],
    ];
    let out = model.dflash_verify(&ids(&block), &mut caches, &TAPS);
    // The bonus and one draft are kept.
    model.dflash_rollback(&mut caches, &out, 1);
    let next = model.dflash_verify(&ids(&tokens[head + 2..head + 3]), &mut caches, &TAPS);

    let mut plain = model.make_internal_caches();
    let _ = model.forward_hidden(&ids(&tokens[..head + 2]), None, &mut plain, None);
    let expected = model.logits(&model.forward_hidden(
        &ids(&tokens[head + 2..head + 3]),
        None,
        &mut plain,
        None,
    ));
    let diff = rel_diff(&next.logits, &expected);
    assert!(diff <= RTOL, "post-rollback logits differ by {diff}");
}

/// A cancelled request's prefill forwards no further piece (issue #4354), for
/// a prompt of several pieces and for one of a single piece.
#[test]
fn a_cancelled_prefill_stops_at_the_next_piece() {
    use crate::models::prefill_test_support::{
        assert_prefill_stops_between_pieces, take_prefill_forwards,
    };
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let tokens = prompt(23);
    let run = |tokens: &[i32], cancel: &AtomicBool| {
        let mut caches = model.make_dflash_caches();
        model
            .dflash_prefill(
                &ids(tokens),
                &mut caches,
                &TAPS,
                8,
                PrefillSplits::NONE,
                cancel,
            )
            .is_some()
    };
    assert_prefill_stops_between_pieces(&[8, 8, 7], |cancel| run(&tokens, cancel));
    assert!(!run(&tokens[..4], &AtomicBool::new(true)), "one piece");
    assert!(take_prefill_forwards().is_empty(), "one piece");
}

/// The raw bytes of row `row` of a `[1, L, hidden]` capture.
fn row_bytes(array: &MlxArray, row: i32) -> Vec<u8> {
    let row = mlxcel_core::contiguous(&rows(array, row, row + 1), false);
    mlxcel_core::eval(&row);
    mlxcel_core::array_to_raw_bytes(&row)
}

/// The taps a verify block hands the drafter are, row for row, the bytes of
/// the taps the same tokens produce as chained single-row steps (issue
/// #4291). The block-versus-chain probe compares logits only, and a wrong
/// feature would only lower acceptance, so the taps are held to the chain
/// separately: wherever the probe admits a width, its captures must match bit
/// for bit. Measured on a dense and a packed fixture at widths 2, 3, 4 and 8
/// (one group past CUDA's 7-row `qmv` window), under `QmvWideOff` as the
/// gate's retry runs it. The probe must also admit every width where that
/// was measured, so the comparison is never vacuous there: the packed
/// fixture wherever the verify row groups were measured (Metal, compute
/// capability 12.1), and the dense one only on compute capability 12.1, where
/// `gemv_rows` keeps the bytes of a single row (on Metal a float32 matmul
/// takes another kernel for three or more rows than for one). Elsewhere a
/// width the probe declines is printed and skipped, as production declines it
/// too.
#[test]
fn dflash_verify_taps_match_chained_steps() {
    use crate::models::speculative_exactness::BlockChainExactness;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = super::super::rollback_tests::QmvWideOff::enter();
    let measured = super::super::linear::verify_row_groups_measured_exact();
    let dense_measured = super::super::linear::verify_dense_rows_measured_exact();
    let tokens = prompt(28);
    let head = 20;
    for (label, model, must_admit) in [
        ("dense", tiny_model(&fixture("model")), dense_measured),
        ("packed", quantized_tiny_model(&fixture("model")), measured),
    ] {
        for width in [2usize, 3, 4, 8] {
            let verdict: BlockChainExactness = model.probe_block_chain_exactness(width);
            if !verdict.is_equal() {
                assert!(
                    !must_admit,
                    "{label} width {width}: the probe declines where it was measured: {}",
                    verdict.reason()
                );
                eprintln!(
                    "{label} width {width}: probe declines ({}), taps not compared",
                    verdict.reason()
                );
                continue;
            }
            let block = &tokens[head..head + width];
            let prefill = |caches: &mut Vec<super::Qwen4ExpDFlashCache>| {
                model
                    .dflash_prefill(
                        &ids(&tokens[..head]),
                        caches,
                        &TAPS,
                        0,
                        PrefillSplits::NONE,
                        &AtomicBool::new(false),
                    )
                    .expect("not cancelled")
            };

            let mut verify_caches = model.make_dflash_caches();
            let _ = prefill(&mut verify_caches);
            let verify = model.dflash_verify(&ids(block), &mut verify_caches, &TAPS);
            assert_eq!(verify.hidden_states.len(), TAPS.len());

            let mut chain_caches = model.make_dflash_caches();
            let _ = prefill(&mut chain_caches);
            let steps: Vec<_> = block
                .iter()
                .map(|&token| {
                    model
                        .dflash_prefill(
                            &ids(&[token]),
                            &mut chain_caches,
                            &TAPS,
                            0,
                            PrefillSplits::NONE,
                            &AtomicBool::new(false),
                        )
                        .expect("not cancelled")
                })
                .collect();

            for (tap, &layer) in TAPS.iter().enumerate() {
                let differing: Vec<usize> = (0..width)
                    .filter(|&row| {
                        row_bytes(&verify.hidden_states[tap], row as i32)
                            != row_bytes(&steps[row].hidden_states[tap], 0)
                    })
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{label} width {width}: tap layer {layer} rows {differing:?} of the verify \
                     block differ from the chained single-row captures"
                );
            }
        }
    }
}

/// The verify block the burst runs is the forward the exactness probe
/// measures, with tap captures on the side and, off Metal, each layer
/// submitted for evaluation as it is built (issue #4400): its logits equal
/// `forward_speculative`'s bit for bit, row by row, from the same prefill.
/// Dense and packed fixtures, widths 2, 3 and 8.
#[test]
fn dflash_verify_logits_match_the_probed_verify_forward() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = super::super::rollback_tests::QmvWideOff::enter();
    let tokens = prompt(28);
    let head = 20;
    for (label, model) in [
        ("dense", tiny_model(&fixture("model"))),
        ("packed", quantized_tiny_model(&fixture("model"))),
    ] {
        for width in [2usize, 3, 8] {
            let block = &tokens[head..head + width];
            let mut burst_caches = model.make_dflash_caches();
            let _ = model
                .dflash_prefill(
                    &ids(&tokens[..head]),
                    &mut burst_caches,
                    &TAPS,
                    0,
                    PrefillSplits::NONE,
                    &AtomicBool::new(false),
                )
                .expect("not cancelled");
            let burst = model.dflash_verify(&ids(block), &mut burst_caches, &TAPS);

            let mut probe_caches = model.make_internal_caches();
            let _ = model.forward_hidden(&ids(&tokens[..head]), None, &mut probe_caches, None);
            let probed = model.forward_speculative(&ids(block), &mut probe_caches, None);

            let differing: Vec<usize> = (0..width)
                .filter(|&row| {
                    row_bytes(&burst.logits, row as i32) != row_bytes(&probed.logits, row as i32)
                })
                .collect();
            assert!(
                differing.is_empty(),
                "{label} width {width}: verify logits rows {differing:?} differ from the \
                 probed forward"
            );
        }
    }
}

/// A fixture backbone in the VLM wrapper the server burst drives.
fn wrapped(text_model: Qwen4ExpModel) -> crate::vision::Qwen4ExpVLModel {
    crate::vision::Qwen4ExpVLModel {
        text_model,
        vision_encoder: None,
        text_only_path: None,
        processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
            16, 2, 2, [0.5; 3], [0.5; 3],
        ),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        spatial_merge_size: 2,
    }
}

/// The acceptance-aware width policy runs over the probed widths only where
/// the server hands the round loop a list: off Metal, the requested width
/// and width 2 below it, each only when its own probe passed, so a round
/// there verifies an exact width or takes a one-row classic step (issue
/// #4400). On Metal no list is handed, the policy stays off, and every round
/// keeps the requested width, as before (issue #4291).
#[test]
fn the_width_policy_adapts_only_over_the_widths_probed_off_metal() {
    use crate::server::batch::dflash_target::DFlashTargetModel;
    use mlxcel_core::drafter::dflash::SpeculativeTarget;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = super::super::rollback_tests::QmvWideOff::enter();
    let vlm = wrapped(tiny_model(&fixture("model")));
    assert!(vlm.adapts_over_probed_widths());
    assert!(
        !vlm.exact_at_every_verify_width(),
        "the probe measures listed widths, not every width up to the requested one"
    );
    for block_size in [2, 3, 8] {
        let widths = vlm.b1_exact_widths(block_size, true);
        if mlxcel_core::metal_is_available() {
            assert_eq!(widths, None, "block {block_size}: Metal is unchanged");
            continue;
        }
        let widths = widths.expect("off Metal the loop gets a list");
        assert_eq!(widths.last(), Some(&block_size), "block {block_size}");
        assert!(
            widths.iter().all(|&w| w == block_size || w == 2),
            "block {block_size}: {widths:?}"
        );
        for &width in &widths[..widths.len() - 1] {
            assert!(
                vlm.text_model.mtp_exactness_allows(width),
                "block {block_size}: width {width} is listed only when its probe passed"
            );
        }
        if block_size > 2 {
            assert_eq!(
                widths.contains(&2),
                vlm.text_model.mtp_exactness_allows(2),
                "block {block_size}: width 2 follows its own probe"
            );
        }
    }
}

/// A narrower width whose own probe fails is left out of the list the round
/// loop gets, while the requested width, which the burst's gate passed, stays
/// (issue #4400): the loop then verifies only the requested width and runs a
/// budget-narrowed last round as classic steps. A narrower width that passes
/// stays, and the requested width is never re-asked.
#[test]
fn a_narrower_width_whose_probe_fails_is_never_listed() {
    use crate::server::batch::dflash_target::exact_listed_widths;
    for (requested, listed) in [(3, vec![2, 3]), (8, vec![2, 8])] {
        let mut asked = Vec::new();
        let widths = exact_listed_widths(listed.clone(), requested, |width| {
            asked.push(width);
            width != 2
        });
        assert_eq!(widths, vec![requested], "requested {requested}");
        assert_eq!(
            asked,
            vec![2],
            "requested {requested}: only width 2 is probed"
        );
        let widths = exact_listed_widths(listed.clone(), requested, |_| true);
        assert_eq!(
            widths, listed,
            "requested {requested}: a passing width 2 stays"
        );
    }
    let widths = exact_listed_widths(vec![2], 2, |_| {
        panic!("the requested width is not re-asked")
    });
    assert_eq!(widths, vec![2]);
}

/// Only a verify block's taps submit each layer for evaluation as it is
/// built, and only off Metal (issue #4400): a prefill keeps its submission per
/// piece, and Metal the single submission per block it was measured with.
#[test]
fn only_a_verify_block_off_metal_submits_each_layer() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let verify = super::LayerTaps::new(&TAPS, true, None);
    let prefill = super::LayerTaps::new(&TAPS, false, Some(4));
    assert_eq!(
        verify.submits_each_layer(),
        !mlxcel_core::metal_is_available(),
        "a verify block submits each layer off Metal only"
    );
    assert!(!prefill.submits_each_layer(), "a prefill is unchanged");
}

/// Off Metal the round loop runs one-row classic steps for this target: when
/// the width policy finds that no draft pays for its verify round, and when
/// the token budget narrows the last round below the probed width. Such a
/// step must emit classic decode's bytes and hand the drafter the taps a
/// decode step captures, so its logits and taps equal those of a plain
/// one-row forward (the chain the probe compares a verify block against)
/// bit for bit, step after step (issue #4291). On Metal the loop never takes
/// a classic step for this target.
#[test]
fn the_classic_step_of_the_round_loop_matches_a_decode_step() {
    use mlxcel_core::drafter::dflash::SpeculativeTarget;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::metal_is_available() {
        return;
    }
    let tokens = prompt(28);
    let head = 20;
    for (label, backbone) in [
        ("dense", tiny_model(&fixture("model"))),
        ("packed", quantized_tiny_model(&fixture("model"))),
    ] {
        let vlm = wrapped(backbone);
        let model = &vlm.text_model;
        let step = |caches: &mut Vec<super::Qwen4ExpDFlashCache>, tokens: &[i32]| {
            model
                .dflash_prefill(
                    &ids(tokens),
                    caches,
                    &TAPS,
                    0,
                    PrefillSplits::NONE,
                    &AtomicBool::new(false),
                )
                .expect("not cancelled")
        };
        let mut classic_caches = model.make_dflash_caches();
        let _ = step(&mut classic_caches, &tokens[..head]);
        let mut chain_caches = model.make_dflash_caches();
        let _ = step(&mut chain_caches, &tokens[..head]);
        for (index, &token) in tokens[head..].iter().enumerate() {
            let classic =
                vlm.classic_step_forward(&ids(&[token]), &mut classic_caches, &TAPS, true);
            let chain = step(&mut chain_caches, &[token]);
            assert_eq!(classic.hidden_states.len(), TAPS.len());
            assert!(
                row_bytes(&classic.logits, 0) == row_bytes(&chain.logits, 0),
                "{label} step {index}: the classic step's logits differ from a decode step's"
            );
            for (tap, &layer) in TAPS.iter().enumerate() {
                assert!(
                    row_bytes(&classic.hidden_states[tap], 0)
                        == row_bytes(&chain.hidden_states[tap], 0),
                    "{label} step {index}: tap layer {layer} of the classic step differs from \
                     a decode step's"
                );
            }
        }
    }
}
