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

//! Speculative rollback on the tiny `qwen4_exp` fixture (issue #2880).
//!
//! Every test verifies a block of `K` tokens, rolls `R` of them back, decodes
//! a few probe tokens and compares the probe logits with a run that never saw
//! the rejected tokens. The fixture (`tests/fixtures/qwen4_exp/model.json`)
//! has one PLE layer, one QSA layer and MoE on four layers, with
//! `indexer_budget 16` and `compress_ratio 4`: attention is dense while a
//! query sees at most four complete blocks (through its 19th token) and sparse
//! from the 20th, the analogue of the released config's 2051/2052 switch.
//!
//! A rollback that forgets a component produces a plausible wrong state
//! rather than a crash, so each component also has a check that fails when
//! that component's rollback is switched off ([`RollbackParts`]).

use mlxcel_core::cache::{DecodeLookaheadAppendScope, SequenceId};
use mlxcel_core::engine::{Engine, SequenceSpec};
use mlxcel_core::generate::{LanguageModel, SamplingConfig};
use mlxcel_core::sampling::LogprobsConfig;
use mlxcel_core::speculative::mtp::target::MtpTarget;
use mlxcel_core::speculative::prompt_lookup::{
    PromptLookupConfig, prompt_lookup_unsupported_reason,
};
use mlxcel_core::speculative::prompt_lookup_drafter::PromptLookupDrafter;
use mlxcel_core::{MlxArray, UniquePtr, dtype};

use super::parity_tests::{fixture, quantized_tiny_model, tiny_model};
use super::rollback::RollbackParts;
use super::{Qwen4ExpCache, Qwen4ExpModel};
use crate::models::qwen4_exp_mtp_target::Qwen4ExpMtpTargetAdapter;

/// The fixture's `eos_token_id`, where the PLE n-gram context resets.
const EOS: i32 = 1;
/// `indexer_compress_ratio` of the fixture.
const RATIO: i32 = 4;
/// Both arms are float32 and differ only in kernel shape: the reference
/// forwards the kept tokens as a chunk of their own, the candidate as the
/// head of a wider block, so the roundings differ by ulps at most.
const RTOL: f32 = 2e-5;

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

/// `max |a - b| / max |b|`.
fn rel_diff(actual: &MlxArray, expected: &MlxArray) -> f32 {
    let (actual, expected) = (values(actual), values(expected));
    assert_eq!(actual.len(), expected.len(), "shape mismatch");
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

#[track_caller]
fn assert_close(label: &str, actual: &MlxArray, expected: &MlxArray) {
    let diff = rel_diff(actual, expected);
    assert!(
        diff <= RTOL,
        "{label}: relative difference {diff:e} exceeds {RTOL:e}"
    );
}

#[track_caller]
fn assert_differs(label: &str, actual: &MlxArray, expected: &MlxArray) {
    let diff = rel_diff(actual, expected);
    assert!(
        diff > RTOL,
        "{label}: relative difference {diff:e} is within {RTOL:e}, so this check would not \
         catch a rollback that skipped the component"
    );
}

/// The MTP exactness gate retries a failing probe with `qmv_wide` switched
/// off: on GPU generation 15 and later MLX sends `M >= 2` affine quantized
/// matmuls down `qmv_wide`, which reduces in another order than the `qmv` a
/// single row takes, so no multi-row block can match the chain under it.
/// The block-versus-chain tests run under the same switch and restore it.
///
/// Used by: this module's block-versus-chain tests and the DFlash tests
/// (`dflash::tests::dflash_verify_taps_match_chained_steps`,
/// `dflash_verify_logits_match_the_probed_verify_forward` and
/// `the_width_policy_adapts_only_over_the_widths_probed_off_metal`).
pub(super) struct QmvWideOff {
    previous: bool,
}

impl QmvWideOff {
    pub(super) fn enter() -> Self {
        let previous = mlxcel_core::qmv_wide_enabled();
        mlxcel_core::set_qmv_wide(false);
        Self { previous }
    }
}

impl Drop for QmvWideOff {
    fn drop(&mut self) {
        mlxcel_core::set_qmv_wide(self.previous);
    }
}

fn prompt_tokens(len: usize) -> Vec<i32> {
    let fixture = fixture("model");
    fixture["prompt"]
        .as_array()
        .expect("prompt")
        .iter()
        .take(len)
        .map(|t| t.as_i64().expect("token") as i32)
        .collect()
}

fn prefill(model: &Qwen4ExpModel, prompt: &[i32]) -> Vec<Qwen4ExpCache> {
    let mut caches = model.make_internal_caches();
    let _ = model.forward_hidden(&ids(prompt), None, &mut caches, None);
    caches
}

fn step(
    model: &Qwen4ExpModel,
    caches: &mut [Qwen4ExpCache],
    tokens: &[i32],
) -> UniquePtr<MlxArray> {
    model.logits(&model.forward_hidden(&ids(tokens), None, caches, None))
}

/// Probe logits after `prompt` and `kept`, decoded one token at a time, with
/// the caches they leave behind.
fn reference(
    model: &Qwen4ExpModel,
    prompt: &[i32],
    kept: &[i32],
    probes: &[i32],
) -> (Vec<UniquePtr<MlxArray>>, Vec<Qwen4ExpCache>) {
    let mut caches = prefill(model, prompt);
    if !kept.is_empty() {
        let _ = step(model, &mut caches, kept);
    }
    let logits = probes
        .iter()
        .map(|&token| step(model, &mut caches, &[token]))
        .collect();
    (logits, caches)
}

/// Verify `block` after `prompt`, keep its first `keep` positions through a
/// rollback restoring `parts`, and return the caches.
fn rolled_back(
    model: &Qwen4ExpModel,
    prompt: &[i32],
    block: &[i32],
    keep: i32,
    parts: RollbackParts,
) -> Vec<Qwen4ExpCache> {
    let mut caches = prefill(model, prompt);
    let out = model.forward_speculative(&ids(block), &mut caches, None);
    model
        .rollback_speculative_parts(&mut caches, &out.capture, keep, parts)
        .expect("rollback");
    caches
}

/// [`rolled_back`] followed by the probe decodes.
fn candidate(
    model: &Qwen4ExpModel,
    prompt: &[i32],
    block: &[i32],
    keep: i32,
    probes: &[i32],
    parts: RollbackParts,
) -> (Vec<UniquePtr<MlxArray>>, Vec<Qwen4ExpCache>) {
    let mut caches = rolled_back(model, prompt, block, keep, parts);
    let logits = probes
        .iter()
        .map(|&token| step(model, &mut caches, &[token]))
        .collect();
    (logits, caches)
}

fn attention(
    caches: &[Qwen4ExpCache],
) -> (&mlxcel_core::layers::KVCache, &super::qsa::QsaIndexCache) {
    caches
        .iter()
        .find_map(|cache| match cache {
            Qwen4ExpCache::Attention { kv, index } => Some((kv, index)),
            Qwen4ExpCache::Linear { .. } => None,
        })
        .expect("the fixture has an attention layer")
}

fn ple_contexts(caches: &[Qwen4ExpCache]) -> &Vec<Vec<i64>> {
    caches
        .iter()
        .find_map(|cache| match cache {
            Qwen4ExpCache::Linear { ple: Some(ple), .. } => Some(&ple.contexts),
            _ => None,
        })
        .expect("the fixture has a PLE layer")
}

fn assert_optional_close(
    label: &str,
    actual: &Option<UniquePtr<MlxArray>>,
    expected: &Option<UniquePtr<MlxArray>>,
) {
    match (actual, expected) {
        (Some(actual), Some(expected)) => assert_close(label, actual, expected),
        (None, None) => {}
        _ => panic!("{label}: one side holds a tensor and the other does not"),
    }
}

/// Every piece of per-sequence state of `candidate` agrees with `reference`
/// (the block keys are a lazy cache, so they are compared only when both
/// sides materialized them, and the candidate's never exceed the complete
/// blocks of its length).
fn assert_states_match(reference: &[Qwen4ExpCache], candidate: &[Qwen4ExpCache]) {
    assert_eq!(reference.len(), candidate.len());
    for (layer, (r, c)) in reference.iter().zip(candidate).enumerate() {
        match (r, c) {
            (
                Qwen4ExpCache::Attention { kv: rk, index: ri },
                Qwen4ExpCache::Attention { kv: ck, index: ci },
            ) => {
                assert_eq!(rk.offset, ck.offset, "layer {layer}: kv offset");
                assert_eq!(ri.len(), ci.len(), "layer {layer}: index length");
                assert_optional_close(
                    &format!("layer {layer}: raw keys"),
                    &ci.raw_keys,
                    &ri.raw_keys,
                );
                assert_optional_close(
                    &format!("layer {layer}: positions"),
                    &ci.positions,
                    &ri.positions,
                );
                assert!(
                    ci.cached_blocks() <= ci.len() / RATIO,
                    "layer {layer}: {} block keys for {} positions",
                    ci.cached_blocks(),
                    ci.len()
                );
                if let (Some(rb), Some(cb)) = (&ri.block_keys, &ci.block_keys) {
                    assert_eq!(
                        ri.cached_blocks(),
                        ci.cached_blocks(),
                        "layer {layer}: block count"
                    );
                    assert_close(&format!("layer {layer}: block keys"), cb, rb);
                }
            }
            (
                Qwen4ExpCache::Linear { delta: rd, ple: rp },
                Qwen4ExpCache::Linear { delta: cd, ple: cp },
            ) => {
                assert_eq!(rd.offset, cd.offset, "layer {layer}: delta offset");
                assert_optional_close(
                    &format!("layer {layer}: conv state"),
                    &cd.conv_state,
                    &rd.conv_state,
                );
                assert_optional_close(
                    &format!("layer {layer}: recurrent state"),
                    &cd.state_cache,
                    &rd.state_cache,
                );
                match (rp, cp) {
                    (Some(rp), Some(cp)) => {
                        assert_eq!(rp.contexts, cp.contexts, "layer {layer}: n-gram contexts");
                        assert_optional_close(
                            &format!("layer {layer}: PLE conv state"),
                            &cp.conv_state,
                            &rp.conv_state,
                        );
                    }
                    (None, None) => {}
                    _ => panic!("layer {layer}: PLE cache present on one side only"),
                }
            }
            _ => panic!("layer {layer}: cache kinds differ"),
        }
    }
}

#[track_caller]
fn assert_probes_close(reference: &[UniquePtr<MlxArray>], candidate: &[UniquePtr<MlxArray>]) {
    assert_eq!(reference.len(), candidate.len());
    for (i, (r, c)) in reference.iter().zip(candidate).enumerate() {
        assert_close(&format!("probe {i} logits"), c, r);
    }
}

/// Reject part of a block that completed a QSA block in the sparse regime:
/// 39 prompt tokens, a 5-token block (positions 39..43 complete the 11th
/// block), keep 2 (41 positions, 10 complete blocks). The 11th block summary
/// has to go, and everything else has to agree with a run of the two kept
/// tokens alone.
#[test]
fn rollback_across_a_qsa_block_boundary_matches_a_run_without_the_rejected_tokens() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(39);
    let block = [5, 9, 21, 33, 40];
    let probes = [12, 7, 3];
    let (ref_logits, ref_caches) = reference(&model, &prompt, &block[..2], &probes);
    let (cand_logits, cand_caches) =
        candidate(&model, &prompt, &block, 2, &probes, RollbackParts::ALL);
    assert_states_match(&ref_caches, &cand_caches);
    assert_probes_close(&ref_logits, &cand_logits);

    // Without trimming the block keys the 11th summary (over positions 40..43,
    // three of them rejected) survives the rollback.
    let trimmed = rolled_back(&model, &prompt, &block, 2, RollbackParts::ALL);
    assert_eq!(attention(&trimmed).1.cached_blocks(), 10);
    assert_eq!(attention(&trimmed).1.len(), 41);
    let stale = rolled_back(
        &model,
        &prompt,
        &block,
        2,
        RollbackParts {
            qsa_blocks: false,
            ..RollbackParts::ALL
        },
    );
    assert_eq!(attention(&stale).1.cached_blocks(), 11);
}

/// Reject across the dense/sparse switch: 17 prompt tokens (dense), a
/// 5-token block to 22 positions (the indexer selects for the first time and
/// caches five block summaries), keep 2 back to 19 (dense again), then probe
/// into the sparse regime, where the retained summaries must equal the ones a
/// fresh run computes.
#[test]
fn rollback_across_the_dense_sparse_switch_matches_a_run_without_the_rejected_tokens() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(17);
    let block = [5, 9, 21, 33, 40];
    let probes = [12, 7, 3];
    let (ref_logits, ref_caches) = reference(&model, &prompt, &block[..2], &probes);
    let rolled = rolled_back(&model, &prompt, &block, 2, RollbackParts::ALL);
    let (kv, index) = attention(&rolled);
    assert_eq!(kv.offset, 19);
    assert_eq!(index.len(), 19);
    assert_eq!(
        index.cached_blocks(),
        4,
        "the fifth block is no longer complete"
    );
    let (cand_logits, cand_caches) =
        candidate(&model, &prompt, &block, 2, &probes, RollbackParts::ALL);
    assert_eq!(attention(&cand_caches).1.cached_blocks(), 5);
    assert_states_match(&ref_caches, &cand_caches);
    assert_probes_close(&ref_logits, &cand_logits);
}

/// A drafted EOS that the target rejects must not reset the n-gram context:
/// after keeping one of `[5, EOS, 9, 21]` the context is the kept token and
/// its predecessor, and the probe logits match a run that never saw the EOS.
#[test]
fn rejected_eos_does_not_reset_the_ngram_context() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(12);
    let block = [5, EOS, 9, 21];
    let probes = [12, 7, 3];
    let (ref_logits, ref_caches) = reference(&model, &prompt, &block[..1], &probes);
    let (cand_logits, cand_caches) =
        candidate(&model, &prompt, &block, 1, &probes, RollbackParts::ALL);
    assert_eq!(
        ple_contexts(&rolled_back(&model, &prompt, &block, 1, RollbackParts::ALL)),
        &vec![vec![i64::from(prompt[11]), 5]]
    );
    assert_states_match(&ref_caches, &cand_caches);
    assert_probes_close(&ref_logits, &cand_logits);

    // Without the context rollback the block's last two tokens, which came
    // after the rejected EOS, stay as the context the next probe hashes
    // against.
    let parts = RollbackParts {
        ple_context: false,
        ..RollbackParts::ALL
    };
    let stale = rolled_back(&model, &prompt, &block, 1, parts);
    assert_eq!(ple_contexts(&stale)[0], vec![9, 21]);
    let (stale_logits, _) = candidate(&model, &prompt, &block, 1, &probes, parts);
    assert_differs(
        "probe 0 logits with a stale n-gram context",
        &stale_logits[0],
        &ref_logits[0],
    );

    // Keeping the EOS is the other half of the contract: the context then
    // holds it and the n-gram hash restarts its segment there, exactly as
    // the reference run that decoded the EOS does.
    let (ref_logits, ref_caches) = reference(&model, &prompt, &block[..2], &probes);
    let (cand_logits, cand_caches) =
        candidate(&model, &prompt, &block, 2, &probes, RollbackParts::ALL);
    assert_eq!(ple_contexts(&cand_caches), ple_contexts(&ref_caches));
    assert_states_match(&ref_caches, &cand_caches);
    assert_probes_close(&ref_logits, &cand_logits);
}

/// The GatedDeltaNet replay and the PLE convolution window each change the
/// probe logits when skipped, and the all-rejected and one-rejected cases
/// match the reference like the mixed one.
#[test]
fn gated_delta_replay_and_ple_window_each_matter_and_every_keep_count_matches() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(12);
    let block = [5, 9, 21, 33];
    let probes = [12, 7];
    for keep in [0, 1, 3] {
        let (ref_logits, ref_caches) = reference(&model, &prompt, &block[..keep as usize], &probes);
        let (cand_logits, cand_caches) =
            candidate(&model, &prompt, &block, keep, &probes, RollbackParts::ALL);
        assert_states_match(&ref_caches, &cand_caches);
        assert_probes_close(&ref_logits, &cand_logits);
    }
    let (ref_logits, _) = reference(&model, &prompt, &block[..1], &probes);
    for (label, parts) in [
        (
            "GatedDeltaNet replay",
            RollbackParts {
                gdn: false,
                ..RollbackParts::ALL
            },
        ),
        (
            "PLE convolution window",
            RollbackParts {
                ple_conv: false,
                ..RollbackParts::ALL
            },
        ),
    ] {
        let (stale_logits, _) = candidate(&model, &prompt, &block, 1, &probes, parts);
        assert_differs(
            &format!("probe 0 logits without the {label}"),
            &stale_logits[0],
            &ref_logits[0],
        );
    }
}

/// The verify block is byte-identical to the single-token chain on the
/// quantized fixture: every component of the captured forward runs in its
/// decode-equivalent form, so the exactness probe the MTP gate runs on the
/// real checkpoint passes here at every width a drafter uses. Quantized
/// rather than float32 weights because a dense float32 matmul takes a
/// different kernel for one row than for several, while the quantized
/// matmul takes `qmv` per row below the batch limit, as the real checkpoint
/// does; the probe's prompt also crosses into the sparse QSA regime. Runs
/// on every backend: off Metal the verify block's GatedDeltaNet takes the
/// chain-parity route (#4228); `QmvWideOff` is a no-op there. The verdict
/// is asserted where the verify row groups were measured
/// (`verify_row_groups_measured_exact`) and printed elsewhere, where the
/// probe is what keeps production exact.
#[test]
fn block_chain_probe_passes_on_the_quantized_fixture() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    let model = quantized_tiny_model(&fixture("model"));
    for block_size in [2, 4, 8] {
        let verdict = model.probe_block_chain_exactness(block_size);
        if !super::linear::verify_row_groups_measured_exact() {
            eprintln!("block {block_size}: {}", verdict.reason());
            continue;
        }
        assert!(
            verdict.is_equal(),
            "block {block_size}: {}",
            verdict.reason()
        );
    }
}

/// Bisect a block-versus-chain difference: every traced stage of a 2-, 4-
/// and 8-row verify block, row by row, against the single-row steps. Lists
/// the stages that differ; passes only when none does. Runs on every
/// backend and asserts where the probe above does.
#[test]
fn block_vs_chain_stages_agree_byte_for_byte_on_the_quantized_fixture() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    let model = quantized_tiny_model(&fixture("model"));
    let prompt: Vec<i32> = (0..48).map(|i| (i * 7 + 2) % 64).collect();
    let mut differing = Vec::new();
    for width in [2usize, 4, 8] {
        let block: Vec<i32> = [5, 9, 21, 33, 40, 50, 12, 7][..width].to_vec();
        differing.extend(
            block_vs_chain_stage_differences(&model, &prompt, &block)
                .into_iter()
                .map(|stage| format!("width {width}: {stage}")),
        );
    }
    if !super::linear::verify_row_groups_measured_exact() {
        eprintln!(
            "stages that differ from the single-token chain:\n  {}",
            differing.join("\n  ")
        );
        return;
    }
    assert!(
        differing.is_empty(),
        "stages that differ from the single-token chain:\n  {}",
        differing.join("\n  ")
    );
}

/// Issue #4336: the verify block is byte-identical to the single-token chain
/// on the dense (float32) fixture at every width from 2 to 8, the layout of
/// the ModelOpt NVFP4 pack, whose projections other than the routed experts
/// are dense. Off Metal those projections take one weight read for the block
/// on CUDA (`gemv_rows`) and one row at a time elsewhere; both keep decode's
/// bytes, which this asserts where dense rows were measured
/// (`verify_dense_rows_measured_exact`) and prints elsewhere. On Metal the block
/// is one call, which keeps them only for two rows on M1 and M2, so that width is
/// asserted there. Where a width differs the exactness probe declines MTP
/// (`a_diverging_probe_declines_unless_the_override_is_set`). Also runs the
/// stage bisect at width 8, so a failure names the first stage that differs.
#[test]
fn block_chain_probe_passes_on_the_dense_fixture_at_every_drafter_width() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    let model = tiny_model(&fixture("model"));
    let mut failures = Vec::new();
    for block_size in 2..=8 {
        let verdict = model.probe_block_chain_exactness(block_size);
        if !verdict.is_equal() {
            failures.push(format!("block {block_size}: {}", verdict.reason()));
        }
    }
    let prompt: Vec<i32> = (0..48).map(|i| (i * 7 + 2) % 64).collect();
    failures.extend(
        block_vs_chain_stage_differences(&model, &prompt, &[5, 9, 21, 33, 40, 50, 12, 7])
            .into_iter()
            .map(|stage| format!("width 8 stage: {stage}")),
    );
    if !super::linear::verify_dense_rows_measured_exact() {
        eprintln!("dense fixture: {failures:?}");
        if mlxcel_core::hardware::get_hardware().few_row_dense_gemv() {
            assert!(
                !failures.iter().any(|f| f.starts_with("block 2:")),
                "dense fixture: {failures:?}"
            );
        }
        return;
    }
    assert!(
        failures.is_empty(),
        "dense fixture:\n  {}",
        failures.join("\n  ")
    );
}

/// Issue #4336: the MoE block of a verify block (router, routed experts,
/// shared expert and its gate) gives every row the bytes the single-row
/// decode call gives it, on the dense and the quantized fixture. Off Metal
/// the shared expert now runs its projections over the whole block (one
/// weight read for a dense projection on CUDA, row groups for a quantized
/// one) instead of one MLP call per row. Asserted where the verify row
/// groups were measured, printed elsewhere; on Metal the shared expert keeps
/// its per-row loop.
#[test]
fn moe_verify_rows_match_single_row_decode() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    for (label, model) in [
        ("dense", tiny_model(&fixture("model"))),
        ("quantized", quantized_tiny_model(&fixture("model"))),
    ] {
        let hidden = model.config.raw.hidden_size as i32;
        let mlp = &model.layers[0].mlp;
        let mut differing = Vec::new();
        for rows in [2, 4, 8] {
            let data: Vec<f32> = (0..rows * hidden)
                .map(|i| 0.5 * (0.29 * i as f32 + rows as f32).sin())
                .collect();
            let x = mlxcel_core::from_slice_f32(&data, &[1, rows, hidden]);
            let block = mlp.forward(&x, true);
            for row in 0..rows {
                let x_row = mlxcel_core::contiguous(
                    &mlxcel_core::slice(&x, &[0, row, 0], &[1, row + 1, hidden]),
                    false,
                );
                let bytes = |a: &MlxArray, r: i32| {
                    let r = mlxcel_core::contiguous(
                        &mlxcel_core::slice(a, &[0, r, 0], &[1, r + 1, hidden]),
                        false,
                    );
                    mlxcel_core::eval(&r);
                    mlxcel_core::array_to_raw_bytes(&r)
                };
                if bytes(&block, row) != bytes(&mlp.forward(&x_row, false), 0) {
                    differing.push((rows, row));
                }
            }
        }
        if !super::linear::verify_row_groups_measured_exact() {
            eprintln!("{label} MoE: (rows, row) differing {differing:?}");
            continue;
        }
        assert!(
            differing.is_empty(),
            "{label} MoE: (rows, row) differing from single-row decode {differing:?}"
        );
    }
}

/// The traced stages of a `block`-wide verify forward after `prompt` whose
/// rows differ in bytes from the single-token chain.
fn block_vs_chain_stage_differences(
    model: &Qwen4ExpModel,
    prompt: &[i32],
    block: &[i32],
) -> Vec<String> {
    let bytes = |array: &MlxArray| -> Vec<u8> {
        mlxcel_core::eval(array);
        mlxcel_core::array_to_raw_bytes(array)
    };
    let row = |array: &MlxArray, pos: i32| -> UniquePtr<MlxArray> {
        let shape = mlxcel_core::array_shape(array);
        let mut start = vec![0; shape.len()];
        let mut stop = shape.clone();
        start[1] = pos;
        stop[1] = pos + 1;
        mlxcel_core::contiguous(&mlxcel_core::slice(array, &start, &stop), false)
    };

    let mut chain: Vec<Vec<(String, UniquePtr<MlxArray>)>> = Vec::new();
    let mut caches = prefill(model, prompt);
    for &token in block {
        super::trace::start();
        let _ = model.forward_speculative(&ids(&[token]), &mut caches, None);
        chain.push(super::trace::take());
    }
    let mut caches = prefill(model, prompt);
    super::trace::start();
    let _ = model.forward_speculative(&ids(block), &mut caches, None);
    let traced = super::trace::take();
    assert_eq!(traced.len(), chain[0].len(), "stage counts");

    let mut differing = Vec::new();
    for (index, (label, tensor)) in traced.iter().enumerate() {
        let shape = mlxcel_core::array_shape(tensor);
        if shape.len() < 2 || shape[1] != block.len() as i32 {
            continue;
        }
        for (pos, step) in chain.iter().enumerate() {
            let (step_label, step_tensor) = &step[index];
            assert_eq!(step_label, label);
            if bytes(&row(tensor, pos as i32)) != bytes(step_tensor) {
                differing.push(format!("stage {index} {label} at position {pos}"));
            }
        }
    }
    differing
}

/// The GatedDeltaNet state a rollback replays is the state of the classic
/// chain byte for byte: `keep = 0` restores the captured initial state, and
/// `keep = k` equals `k` single-token decodes, on every backend (off Metal
/// the replay takes the chain-parity route, #4228). The replayed `q`, `k`
/// and `v` come from the verify block's projections, so `keep > 0` is
/// asserted where the probe tests assert and printed elsewhere.
#[test]
fn rollback_replays_the_chain_gated_delta_state_byte_for_byte() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    let model = quantized_tiny_model(&fixture("model"));
    let prompt: Vec<i32> = (0..48).map(|i| (i * 7 + 2) % 64).collect();
    let block = [5, 9, 21, 33];
    let states = |caches: &[Qwen4ExpCache]| -> Vec<Vec<u8>> {
        caches
            .iter()
            .filter_map(|cache| match cache {
                Qwen4ExpCache::Linear { delta, .. } => Some(delta),
                Qwen4ExpCache::Attention { .. } => None,
            })
            .map(|delta| {
                let state = delta.state_cache.as_ref().expect("recurrent state");
                assert_eq!(mlxcel_core::array_dtype(state), dtype::FLOAT32);
                mlxcel_core::eval(state);
                mlxcel_core::array_to_raw_bytes(state)
            })
            .collect()
    };
    for keep in [0, 1, 3] {
        let mut chain = prefill(&model, &prompt);
        for &token in &block[..keep as usize] {
            let _ = step(&model, &mut chain, &[token]);
        }
        let rolled = rolled_back(&model, &prompt, &block, keep, RollbackParts::ALL);
        let (expected, actual) = (states(&chain), states(&rolled));
        assert!(!expected.is_empty(), "the fixture has GatedDeltaNet layers");
        if keep > 0 && !super::linear::verify_row_groups_measured_exact() {
            eprintln!(
                "keep {keep}: replayed GatedDeltaNet state equals the chain: {}",
                expected == actual
            );
            continue;
        }
        assert!(
            expected == actual,
            "keep {keep}: replayed GatedDeltaNet state differs from the chain"
        );
    }
}

/// Off Metal a verify block wider than `CHAIN_PARITY_SEQUENTIAL_MAX_T` runs
/// the GatedDeltaNet chunked scan, which is not bit-identical to the chain
/// (`precise_chain_parity_edges_on_ops_path` pins that), so the exactness
/// probe declines that width by dispatch and MTP never engages unexact
/// there (#4228). The precise Metal kernel has no such limit. The measured
/// verdict at that width is printed for the record, not asserted: the
/// synthetic draws need not expose a float32-ulp state difference through
/// the bf16 logits.
#[test]
fn block_chain_probe_declines_past_the_chain_parity_limit_off_metal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::gated_delta_kernel_available() {
        return;
    }
    let model = quantized_tiny_model(&fixture("model"));
    let limit = crate::models::gated_delta::CHAIN_PARITY_SEQUENTIAL_MAX_T;
    let verdict = model.probe_block_chain_exactness(limit + 1);
    assert!(
        matches!(
            verdict,
            crate::models::speculative_exactness::BlockChainExactness::NotRun(_)
        ),
        "block {}: expected a decline by dispatch, got: {}",
        limit + 1,
        verdict.reason()
    );
    let measured = model.probe_one_draw(limit + 1, 64, 0, 48);
    eprintln!(
        "block {}: measured verdict {}",
        limit + 1,
        measured.reason()
    );
    let at_limit = model.probe_block_chain_exactness(limit);
    if super::linear::verify_row_groups_measured_exact() {
        assert!(at_limit.is_equal(), "block {limit}: {}", at_limit.reason());
    } else {
        eprintln!("block {limit}: {}", at_limit.reason());
    }
}

/// A tied LM head runs a verify block, off Metal, in the calls a verify
/// projection takes (#4228): a packed table in groups of at most seven rows
/// and a dense table one row at a time, so every row's logits are the bytes
/// of the single-row head decode applies. Measured at eight rows, one group
/// past CUDA's `qmv` window. The dense rows hold on every backend; the packed
/// ones are asserted where the row groups were measured and printed
/// elsewhere. On Metal the head keeps its single call, which the probe
/// covers there.
#[test]
fn tied_lm_head_rows_match_single_row_logits_off_metal() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    if mlxcel_core::metal_is_available() {
        return;
    }
    let mut tied = fixture("model");
    tied["config"]["tie_word_embeddings"] = serde_json::Value::Bool(true);
    let rows = 8;
    for (label, model, portable) in [
        ("packed", quantized_tiny_model(&tied), false),
        ("dense", tiny_model(&tied), true),
    ] {
        assert!(model.lm_head.is_none(), "{label}: the head is tied");
        let hidden_size = model.config.raw.hidden_size as i32;
        let data: Vec<f32> = (0..rows * hidden_size)
            .map(|i| (0.31 * i as f32 + 0.7).sin())
            .collect();
        let hidden = mlxcel_core::from_slice_f32(&data, &[1, rows, hidden_size]);
        let block = model.logits_decode_equivalent(&hidden);
        let vocab = mlxcel_core::array_shape(&block)[2];
        let row_bytes = |logits: &MlxArray, row: i32| {
            let row = mlxcel_core::slice(logits, &[0, row, 0], &[1, row + 1, vocab]);
            let row = mlxcel_core::contiguous(&row, false);
            mlxcel_core::eval(&row);
            mlxcel_core::array_to_raw_bytes(&row)
        };
        let differing: Vec<i32> = (0..rows)
            .filter(|&row| {
                let x_row = mlxcel_core::slice(&hidden, &[0, row, 0], &[1, row + 1, hidden_size]);
                row_bytes(&block, row) != row_bytes(&model.logits(&x_row), 0)
            })
            .collect();
        if portable || super::linear::verify_row_groups_measured_exact() {
            assert!(
                differing.is_empty(),
                "{label} tied head: rows {differing:?} differ from their single-row logits"
            );
        } else {
            eprintln!("{label} tied head: rows {differing:?} differ from their single-row logits");
        }
    }
}

/// DFlash on a Qwen4-Exp target is gated by the same block-versus-chain
/// probe as MTP on every backend (#4291): its verify block is the MTP verify
/// forward plus tap captures, which `dflash_verify_taps_match_chained_steps`
/// holds to the chain. Where the verify row groups were measured both gates
/// admit the width. The gate runs under `QmvWideOff`, as the block-versus-
/// chain tests do: in a test build the gate's own `qmv_wide` retry flips a
/// test switch, not the kernel, so on Apple GPU generation 15 and later the
/// probe would otherwise measure `qmv_wide` and decline.
#[test]
fn qwen4_dflash_target_follows_the_mtp_probe_on_every_backend() {
    use crate::server::batch::dflash_target::DFlashTargetModel;
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let _qmv_wide_off = QmvWideOff::enter();
    let vlm = crate::vision::Qwen4ExpVLModel {
        text_model: quantized_tiny_model(&fixture("model")),
        vision_encoder: None,
        text_only_path: None,
        processor: crate::vision::processors::qwen2_vl::Qwen2VLProcessor::new_with_norm(
            16, 2, 2, [0.5; 3], [0.5; 3],
        ),
        image_token_id: 0,
        video_token_id: 0,
        vision_start_token_id: 0,
        spatial_merge_size: 2,
    };
    for block_size in [2, 4] {
        let dflash = DFlashTargetModel::exactness_allows(&vlm, block_size);
        assert_eq!(
            dflash,
            vlm.text_model.mtp_exactness_allows(block_size),
            "block {block_size}: the DFlash gate must be the MTP probe"
        );
        if super::linear::verify_row_groups_measured_exact() {
            assert!(
                dflash,
                "block {block_size}: the DFlash gate admits this width"
            );
        }
    }
}

/// Off Metal the Qwen4-Exp round loop must not verify a width the gate never
/// measured: the widths the family lists are the requested one and, below
/// it, width 2 for the width policy to step down to (issue #4400), and a
/// last round the token budget narrows to an unlisted width runs classic
/// steps (issue #4291, the #4172 contract). Metal keeps every width the loop
/// picks.
#[test]
fn qwen4_dflash_target_verifies_only_the_probed_widths_off_metal() {
    use crate::server::batch::dflash_target::DFlashTargetModel;
    type Target = crate::vision::Qwen4ExpVLModel;
    for (block_size, expected) in [(2, vec![2]), (3, vec![2, 3]), (8, vec![2, 8])] {
        let widths = <Target as DFlashTargetModel>::b1_probed_widths(block_size, true);
        if mlxcel_core::metal_is_available() {
            assert_eq!(widths, None, "block {block_size}: Metal is unchanged");
        } else {
            assert_eq!(widths, Some(expected), "block {block_size}");
        }
    }
}

/// The engine path: a speculative forward inside the lookahead scope is
/// captured on the sequence's log and `rewind_decode_appends` unwinds into it,
/// repeatedly; only the newest forward is kept, a rewind past it is refused
/// and leaves the state alone, and a plain forward commits and clears the log.
#[test]
fn rewind_decode_appends_unwinds_the_newest_forward_and_refuses_beyond_it() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    // Nothing unwinds across forwards as long as lookahead stays off; turning
    // it on needs `ROLLBACK_LOG_DEPTH` to cover its speculative appends.
    assert!(!model.supports_decode_lookahead_rewind());
    let prompt = prompt_tokens(12);
    let (block_a, block_b) = ([5, 9, 21], [33, 40, 50]);
    let probes = [12, 7];
    let kept = [5, 9, 21, 33];
    let (ref_logits, _) = reference(&model, &prompt, &kept, &probes);

    let model = crate::models::pooled_model::Pooled::new(model);
    let seq = SequenceId::from_raw(7);
    model.prepare_sequence_state(seq);
    let mut none: [mlxcel_core::layers::KVCache; 0] = [];
    let _ = model.forward_with_sequence_id(&ids(&prompt), Some(seq), &mut none, None);
    {
        let _scope = DecodeLookaheadAppendScope::enter();
        let _ = model.forward_with_sequence_id(&ids(&block_a), Some(seq), &mut none, None);
        let _ = model.forward_with_sequence_id(&ids(&block_b), Some(seq), &mut none, None);
    }
    // Block A was evicted: only block B's three positions can be unwound.
    let err = model
        .rewind_decode_appends(seq, 4)
        .expect_err("beyond the newest forward");
    assert!(err.contains("appended 3"), "{err}");
    // Two separate rewinds: the second reaches into the truncated capture.
    model.rewind_decode_appends(seq, 1).expect("first rewind");
    model.rewind_decode_appends(seq, 1).expect("second rewind");
    for (i, probe) in probes.iter().enumerate() {
        let logits = model.forward_with_sequence_id(&ids(&[*probe]), Some(seq), &mut none, None);
        assert_close(&format!("probe {i} logits"), &logits, &ref_logits[i]);
    }
    // The plain probe forwards committed everything before them.
    let err = model
        .rewind_decode_appends(seq, 1)
        .expect_err("nothing speculative left");
    assert!(err.contains("appended 0"), "{err}");
    model.release_sequence_state_by_id(seq);
}

/// The whole prompt-lookup eligibility and verify-round path on the engine:
/// the family is admitted, `Engine::verify` captures, `unwind_appends`
/// rewinds through the model, and the next verify matches the reference.
#[test]
fn engine_verify_rounds_admit_the_family_and_rewind_through_the_model() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(12);
    let block = [5, 9, 21, 33];
    let probes = [12, 7];
    let (ref_logits, _) = reference(&model, &prompt, &block[..1], &probes);
    assert_eq!(prompt_lookup_unsupported_reason(&model), None);

    let mut engine = Engine::with_capacity(model, 1);
    let id = engine.open(SequenceSpec::default()).expect("open");
    let drafter = PromptLookupDrafter::new(PromptLookupConfig::default());
    assert_eq!(
        engine.verify_rounds_unsupported(id, &SamplingConfig::greedy(), &drafter),
        None
    );
    let logits = engine.verify(id, &ids(&prompt)).expect("prefill");
    mlxcel_core::eval(&logits);
    engine.commit_appends(id, prompt.len() as i32);

    let logits = engine.verify(id, &ids(&block)).expect("verify block");
    mlxcel_core::eval(&logits);
    engine
        .unwind_appends(id, 3)
        .expect("unwind the rejected tail");
    engine.commit_appends(id, 1);
    for (i, probe) in probes.iter().enumerate() {
        let logits = engine.verify(id, &ids(&[*probe])).expect("probe");
        engine.commit_appends(id, 1);
        assert_close(&format!("probe {i} logits"), &logits, &ref_logits[i]);
    }
}

/// An MTP prefill longer than the prefill chunk runs the same pieces classic
/// prefill runs: the last logits match a chunked forward byte for byte and
/// the streams still cover every prompt position for the drafter.
#[test]
fn mtp_prefill_follows_the_classic_chunk_plan() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(39);
    let seq = SequenceId::from_raw(11);
    let mut state = model.make_layer_state().expect("layer state");
    let (logits, streams) = model.forward_prefill_with_streams_for_sequence(
        &ids(&prompt),
        Some(seq),
        Some(&mut state),
        16,
    );
    assert_eq!(mlxcel_core::array_shape(&streams)[1], prompt.len() as i32);

    let mut caches = model.make_internal_caches();
    let mut hidden = None;
    for piece in prompt.chunks(16) {
        hidden = Some(model.forward_hidden(&ids(piece), None, &mut caches, None));
    }
    let hidden = hidden.expect("a prompt");
    let shape = mlxcel_core::array_shape(&hidden);
    let last = shape[1] - 1;
    let chunked_last = model.logits(&mlxcel_core::slice(
        &hidden,
        &[0, last, 0],
        &[1, last + 1, shape[2]],
    ));
    let bytes = |array: &MlxArray| {
        mlxcel_core::eval(array);
        mlxcel_core::array_to_raw_bytes(array)
    };
    assert_eq!(bytes(&logits), bytes(&chunked_last));
    model.release_sequence_state_by_id(seq);
}

/// An MTP prefill is also cut at the classic scheduler's snapshot boundaries
/// (#4228): after an adopted prefix, a suffix split at a boundary runs as the
/// pieces classic serving runs, and the last logits match those classic
/// forwards byte for byte. Off Metal each piece is its own GatedDeltaNet
/// chunked scan, so on GB10 a server MTP prefill that ignored the boundary
/// changed a temperature-0 reply; the one-piece difference on this fixture is
/// printed, not asserted.
#[test]
fn mtp_prefill_splits_at_the_classic_snapshot_boundaries() {
    let _guard = crate::models::embedding_test_support::mlx_test_guard();
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(39);
    let (adopted, boundary) = (10usize, 23usize);
    let bytes = |array: &MlxArray| {
        mlxcel_core::eval(array);
        mlxcel_core::array_to_raw_bytes(array)
    };
    let split_prefill = |seq: u64, splits: &[usize]| {
        let seq = SequenceId::from_raw(seq);
        let mut state = model.make_layer_state().expect("layer state");
        let _ = model.forward_prefill_with_streams_for_sequence(
            &ids(&prompt[..adopted]),
            Some(seq),
            Some(&mut state),
            0,
        );
        super::trace::start();
        let (logits, streams) = model
            .forward_prefill_split_with_streams_for_sequence(
                &ids(&prompt[adopted..]),
                Some(seq),
                Some(&mut state),
                adopted,
                splits,
                0,
                None,
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("the prefill is not cancelled");
        let pieces = super::trace::take()
            .iter()
            .filter(|(label, _)| label == "prefill piece")
            .count();
        assert_eq!(
            mlxcel_core::array_shape(&streams)[1],
            (prompt.len() - adopted) as i32
        );
        model.release_sequence_state_by_id(seq);
        (bytes(&logits), pieces)
    };

    // A boundary inside the adopted prefix does not cut the suffix.
    let (whole, pieces) = split_prefill(41, &[5]);
    assert_eq!(pieces, 1, "a boundary before the adopted prefix");
    let (split, pieces) = split_prefill(42, &[boundary]);
    assert_eq!(pieces, 2, "a boundary inside the suffix");

    let mut caches = model.make_internal_caches();
    let mut hidden = None;
    for range in [0..adopted, adopted..boundary, boundary..prompt.len()] {
        hidden = Some(model.forward_hidden(&ids(&prompt[range]), None, &mut caches, None));
    }
    let hidden = hidden.expect("a prompt");
    let shape = mlxcel_core::array_shape(&hidden);
    let last = shape[1] - 1;
    let classic_last = model.logits(&mlxcel_core::slice(
        &hidden,
        &[0, last, 0],
        &[1, last + 1, shape[2]],
    ));
    assert_eq!(
        split,
        bytes(&classic_last),
        "split prefill vs classic pieces"
    );
    eprintln!(
        "one-piece suffix prefill leaves the split prefill's logits: {}",
        whole == split
    );

    // Two boundaries give three pieces, whose residual streams are joined by
    // one concat: each must be the stream its own call returns, in order.
    let second = 31usize;
    let prefill_streams = |seq: u64, ranges: &[std::ops::Range<usize>], splits: &[usize]| {
        let seq = SequenceId::from_raw(seq);
        let mut state = model.make_layer_state().expect("layer state");
        let _ = model.forward_prefill_with_streams_for_sequence(
            &ids(&prompt[..adopted]),
            Some(seq),
            Some(&mut state),
            0,
        );
        let mut joined = Vec::new();
        for range in ranges {
            let (_, streams) = model
                .forward_prefill_split_with_streams_for_sequence(
                    &ids(&prompt[range.clone()]),
                    Some(seq),
                    Some(&mut state),
                    range.start,
                    splits,
                    0,
                    None,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .expect("the prefill is not cancelled");
            // Batch 1, so joining along the positions is joining the bytes.
            joined.extend(bytes(&streams));
        }
        model.release_sequence_state_by_id(seq);
        joined
    };
    let len = prompt.len();
    let in_one_call = prefill_streams(
        43,
        std::slice::from_ref(&(adopted..len)),
        &[boundary, second],
    );
    let per_piece = prefill_streams(44, &[adopted..boundary, boundary..second, second..len], &[]);
    assert!(
        in_one_call == per_piece,
        "the joined streams differ from the pieces' own streams"
    );
}

/// The adapter prefills in the chunk the server configures, not the process
/// default: the classic decode it must match byte for byte follows the
/// server's `prefill_chunk_size`, and `0` is a single call.
#[test]
fn mtp_adapter_prefill_runs_in_the_configured_chunk_size() {
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(39);
    for (seq, chunk, expected_pieces) in [(21, 16, 3), (22, 39, 1), (23, 0, 1)] {
        let seq = SequenceId::from_raw(seq);
        let mut state = model.make_layer_state().expect("layer state");
        let adapter = Qwen4ExpMtpTargetAdapter::for_sequence(&model, seq, Some(&mut state))
            .with_prefill_chunk_size(chunk);
        super::trace::start();
        let (_, output, _) = adapter
            .prefill_and_seed(
                &prompt,
                &SamplingConfig::greedy(),
                &[],
                &LogprobsConfig::default(),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("the prefill is not cancelled");
        let pieces = super::trace::take()
            .iter()
            .filter(|(label, _)| label == "prefill piece")
            .count();
        assert_eq!(pieces, expected_pieces, "chunk {chunk}");
        assert_eq!(output.kv_offset, prompt.len(), "chunk {chunk}");
        model.release_sequence_state_by_id(seq);
    }
}

/// The adapter hands the scheduler's snapshot boundaries to the prefill
/// (#4228): with one boundary inside a single-chunk prompt it runs two
/// pieces, as classic serving does.
#[test]
fn mtp_adapter_prefill_cuts_at_the_scheduler_boundary() {
    let model = tiny_model(&fixture("model"));
    let prompt = prompt_tokens(39);
    for (seq, boundary, expected_pieces) in [(24, None, 1), (25, Some(23), 2)] {
        let seq = SequenceId::from_raw(seq);
        let mut state = model.make_layer_state().expect("layer state");
        let adapter = Qwen4ExpMtpTargetAdapter::for_sequence(&model, seq, Some(&mut state))
            .with_prefill_chunk_size(0)
            .with_prefill_boundary(boundary);
        super::trace::start();
        let (_, output, _) = adapter
            .prefill_and_seed(
                &prompt,
                &SamplingConfig::greedy(),
                &[],
                &LogprobsConfig::default(),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .expect("the prefill is not cancelled");
        let pieces = super::trace::take()
            .iter()
            .filter(|(label, _)| label == "prefill piece")
            .count();
        assert_eq!(pieces, expected_pieces, "boundary {boundary:?}");
        assert_eq!(output.kv_offset, prompt.len(), "boundary {boundary:?}");
        model.release_sequence_state_by_id(seq);
    }
}
