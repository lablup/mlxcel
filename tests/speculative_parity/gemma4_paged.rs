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

//! Issue #4331: batched Gemma 4 MTP against classic greedy decode on a
//! `CachePool` sequence, the paged storage the server decodes from.
//!
//! The fused paged read and the dense SDPA round differently. In a bf16 model
//! that moves the logits by more than the near-tie limit, and one bf16 step at
//! 16 to 32 is 0.125 on its own, so a bf16 divergence cannot be judged by
//! [`super::divergence`]'s rule. The test therefore compares twice:
//!
//! - with every weight widened to f32, where the rule resolves a tie, MTP and
//!   paged classic decode may differ only at a near-tie;
//! - in the checkpoint's bf16, the paged logits must be about as close to the
//!   f32 run as the dense ones. The bf16 divergences from MTP are printed.
use super::divergence::{NearTieRule, Verdict, judge_divergence, top_candidates};
use mlxcel::models::Gemma4Wrapper;
use mlxcel_core::cache::{
    CachePool, KVCacheMode, LayerState, LayerStateForward, PagedKvLayout, SequenceId,
    SequenceStateLayout,
};
use mlxcel_core::generate::LanguageModel;

/// The server's paged block size (`DEFAULT_PAGED_BLOCK_SIZE`).
const BLOCK_SIZE: usize = 32;

/// Reference candidates per step the bf16 error is averaged over.
const ERROR_CANDIDATES: usize = 20;

/// Most the paged bf16 error may exceed the dense one, as a ratio of means
/// over all prompts of a pair. Measured on GB10: 1.00 on both pairs.
const MAX_ERROR_RATIO: f32 = 1.25;

#[derive(Clone, Copy, PartialEq)]
enum Storage {
    Dense,
    Paged,
}

/// Classic greedy decode of one prompt, with the f32 copy of every step's
/// logits.
struct Decode {
    tokens: Vec<i32>,
    logits: Vec<Vec<f32>>,
}

/// The scheduler's prefill and one-token steps on `storage`. With `forced`,
/// each step is fed that stream instead of its own pick, so two runs stay
/// comparable past a divergence.
fn decode(
    wrapper: &Gemma4Wrapper,
    storage: Storage,
    prompt: &[i32],
    forced: Option<&[i32]>,
    eos: &[i32],
    max_tokens: usize,
) -> Decode {
    let mut pool = CachePool::new(1);
    let mut dense = Vec::new();
    let seq = match storage {
        Storage::Dense => {
            dense = wrapper.make_layer_state().expect("Gemma 4 layer state");
            SequenceId::from_raw(7900)
        }
        Storage::Paged => {
            let layout = PagedKvLayout::uniform_with_mode(
                wrapper.num_layers(),
                BLOCK_SIZE,
                BLOCK_SIZE,
                KVCacheMode::Fp16,
                0,
            )
            .expect("paged layout");
            pool.allocate_with_layout(wrapper, Some(SequenceStateLayout::paged_kv_cache(layout)))
                .expect("paged sequence")
        }
    };
    wrapper.prepare_sequence_state(seq);
    let before = mlxcel_core::cache::paged_batch_decode_stats();
    let mut forward = |tokens: &[i32], last_pos: Option<usize>| {
        let state: &mut [LayerState] = match storage {
            Storage::Dense => &mut dense,
            Storage::Paged => pool.layer_state_mut(seq).expect("paged layer state"),
        };
        let input = mlxcel_core::from_slice_i32(tokens, &[1, tokens.len() as i32]);
        let ids = [seq];
        let request = LayerStateForward::tokens(&input)
            .with_last_pos(last_pos)
            .with_seq_ids(Some(&ids));
        let logits = wrapper
            .forward_layer_state(&request, &mut [state])
            .expect("Gemma 4 forward");
        mlxcel_core::utils::array_to_vec_f32(&logits)
    };
    let caps = mlxcel_core::prefill_plan::PrefillCaps::for_model(wrapper, false);
    let ranges = mlxcel_core::prefill_plan::PrefillPlan::new(
        prompt.len(),
        mlxcel_core::prefill_plan::PrefillChunk::process_default(),
        caps,
    )
    .ranges();
    let mut last = Vec::new();
    for part in ranges.into_iter().map(|range| &prompt[range]) {
        last = forward(part, Some(part.len() - 1));
    }
    let limit = forced.map_or(max_tokens, <[i32]>::len);
    let mut out = Decode {
        tokens: Vec::with_capacity(limit),
        logits: Vec::with_capacity(limit),
    };
    loop {
        let step = out.tokens.len();
        let next = forced.map_or_else(|| top_candidates(&last, 1)[0].0, |tokens| tokens[step]);
        out.tokens.push(next);
        out.logits.push(last);
        if out.tokens.len() >= limit || (forced.is_none() && eos.contains(&next)) {
            break;
        }
        last = forward(&[next], None);
    }
    if storage == Storage::Paged {
        let state = pool.layer_state(seq).expect("paged layer state");
        let kinds = wrapper.layer_state_kinds().expect("Gemma 4 layer kinds");
        let mut sliding = 0;
        for (layer, kind) in state.iter().zip(&kinds) {
            if matches!(kind, mlxcel_core::cache::LayerStateKind::Sliding { .. }) {
                assert!(
                    matches!(layer, LayerState::PagedSliding(_)),
                    "a sliding layer is {}, not paged",
                    layer.storage_name()
                );
                sliding += 1;
            }
        }
        assert!(sliding > 0, "the checkpoint has sliding layers");
        let after = mlxcel_core::cache::paged_batch_decode_stats();
        assert!(
            out.tokens.len() == 1 || after.v2_launches > before.v2_launches,
            "the paged decode steps did not take the fused read"
        );
    }
    wrapper.release_sequence_state_by_id(seq);
    out
}

fn first_mismatch(a: &[i32], b: &[i32]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .or_else(|| (a.len() != b.len()).then(|| a.len().min(b.len())))
}

/// Judge where `mtp` leaves paged classic decode. `dense` is the dense classic
/// run MTP reproduces, so its logits stand for MTP's side. Returns the report
/// line and whether the streams are equal or part at a near-tie.
fn judge(mtp: &[i32], paged: &Decode, dense: &Decode, softcap: Option<f32>) -> (String, bool) {
    let Some(at) = first_mismatch(mtp, &paged.tokens) else {
        return (format!("{} tokens equal", mtp.len()), true);
    };
    let (Some(&want), Some(&got)) = (mtp.get(at), paged.tokens.get(at)) else {
        return (format!("one stream ends at token {at}"), false);
    };
    if dense.tokens.get(..=at) != mtp.get(..=at) {
        return (
            format!("token {at}: MTP also differs from dense classic decode"),
            false,
        );
    }
    let rule = NearTieRule {
        margin: super::divergence::DEFAULT_NEAR_TIE_MARGIN,
        softcap,
    };
    let reference = top_candidates(&dense.logits[at], 5);
    let judged = judge_divergence(&paged.logits[at], got, want, Some(&reference), &rule)
        .expect("tokens are in the vocabulary");
    (
        format!(
            "token {at}: MTP {want}, paged {got}, {} ({}); margins paged {:.4} dense {:.4}; \
             paged top 5 {:?}; dense top 5 {reference:?}",
            judged.verdict,
            judged.reason,
            judged.margin,
            judged.reference_margin.unwrap_or(f32::NAN),
            judged.candidates,
        ),
        judged.verdict == Verdict::NearTie,
    )
}

/// Root mean square logit error of `run` against `reference` at each step, over
/// the reference's best [`ERROR_CANDIDATES`] tokens.
fn errors(run: &Decode, reference: &Decode) -> Vec<f32> {
    run.logits
        .iter()
        .zip(&reference.logits)
        .map(|(ours, exact)| {
            let top = top_candidates(exact, ERROR_CANDIDATES);
            let sum: f32 = top
                .iter()
                .map(|&(token, value)| (ours[token as usize] - value).powi(2))
                .sum();
            (sum / top.len() as f32).sqrt()
        })
        .collect()
}

/// Batched MTP and paged classic decode, twice per pair (see the module docs).
/// Both the f32 and the bf16 streams are judged; only f32 verdicts and the
/// bf16 error ratio can fail, because the rule cannot resolve bf16 logits.
#[test]
#[ignore = "real-model heavy (Gemma-4-31B and 12B targets in bf16 and f32, with drafters); CI hardware lane only"]
fn greedy_parity_mtp_gemma4_batched_matches_paged_classic() {
    use super::gemma4_batched::{MAX_TOKENS, prompt_sets};
    use super::{
        REACHABLE_PAIRINGS, UNIFIED_12B_MTP_PAIRING, gemma4_text_wrapper, pairing_present,
    };
    use mlxcel::models::Gemma4Model;
    use mlxcel::models::gemma4_mtp_target::Gemma4MtpBatchedTargetAdapter;
    use mlxcel_core::drafter::{DrafterKind, load_drafter};
    use mlxcel_core::generate::SamplingConfig;
    use mlxcel_core::speculative::mtp::MtpBatchedGenerator;

    super::common::apply_server_mlx_cache_defaults();
    let _runtime = mlxcel::initialize_runtime();
    let mut failures = Vec::new();
    for pairing in [
        &REACHABLE_PAIRINGS[1],
        &REACHABLE_PAIRINGS[UNIFIED_12B_MTP_PAIRING],
    ] {
        let (target_path, draft_path, present) = pairing_present(pairing);
        if !present {
            eprintln!("Skipping {} (batched vs paged classic)", pairing.name);
            continue;
        }
        mlxcel_core::synchronize_default();
        mlxcel_core::clear_memory_cache();
        let (loaded, tokenizer) = mlxcel::load_model(&target_path).expect("target must load");
        let bf16 = gemma4_text_wrapper(&loaded);
        if !bf16.mtp_requires_linear_singleton() || !bf16.supports_paged_sliding_state() {
            eprintln!(
                "Skipping {}: no row-wise MTP or no paged sliding state on this backend",
                pairing.name
            );
            continue;
        }
        let (model, args) =
            Gemma4Model::load_widened_to_f32(&target_path).expect("f32 target must load");
        let softcap = args.text_args().final_logit_softcapping;
        let f32_wrapper = Gemma4Wrapper::new(model);
        let eos = bf16.eos_token_ids();
        let mtp = |wrapper: &Gemma4Wrapper, prompts: &[Vec<i32>]| {
            let block = pairing.block_size as usize;
            let adapter =
                Gemma4MtpBatchedTargetAdapter::new_with_block_size(wrapper, prompts.len(), block);
            let (mut drafter, _) =
                load_drafter(&draft_path, Some(DrafterKind::Mtp)).expect("drafter must load");
            drafter
                .bind(wrapper as &dyn LanguageModel)
                .expect("drafter bind");
            MtpBatchedGenerator::new(adapter, drafter, block)
                .run_batched(prompts, &SamplingConfig::greedy(), MAX_TOKENS)
                .expect("batched MTP run")
                .expect("no row is cancelled")
                .tokens
        };

        let (mut dense_errors, mut paged_errors) = (Vec::new(), Vec::new());
        for (set, prompts) in prompt_sets(&tokenizer) {
            let bf16_mtp = mtp(bf16, &prompts);
            let f32_mtp = mtp(&f32_wrapper, &prompts);
            for (row, prompt) in prompts.iter().enumerate() {
                let label = format!("{} {set} row {row}", pairing.name);
                let run = |wrapper, storage, forced: Option<&[i32]>| {
                    decode(wrapper, storage, prompt, forced, &eos, MAX_TOKENS)
                };

                let dense = run(&f32_wrapper, Storage::Dense, None);
                let paged = run(&f32_wrapper, Storage::Paged, None);
                let (line, ok) = judge(&f32_mtp[row], &paged, &dense, softcap);
                eprintln!("[{label}] f32: {line}");
                if !ok {
                    failures.push(format!("[{label}] f32: {line}"));
                }
                drop((dense, paged));

                let dense = run(bf16, Storage::Dense, None);
                let paged = run(bf16, Storage::Paged, None);
                let (line, _) = judge(&bf16_mtp[row], &paged, &dense, softcap);
                eprintln!("[{label}] bf16 (reported only): {line}");
                drop(paged);

                // Both bf16 storages and the f32 run on the same tokens.
                let forced = Some(dense.tokens.as_slice());
                let exact = run(&f32_wrapper, Storage::Dense, forced);
                let paged = run(bf16, Storage::Paged, forced);
                dense_errors.extend(errors(&dense, &exact));
                paged_errors.extend(errors(&paged, &exact));
            }
        }
        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len() as f32;
        let (dense, paged) = (mean(&dense_errors), mean(&paged_errors));
        let line = format!(
            "[{}] bf16 logit error against f32 over {} steps: paged {paged:.4}, dense {dense:.4}",
            pairing.name,
            dense_errors.len()
        );
        eprintln!("{line}");
        let ratio = paged / dense;
        if ratio.is_nan() || ratio > MAX_ERROR_RATIO {
            failures.push(line);
        }
    }
    assert!(
        failures.is_empty(),
        "paged classic decode is wrong beyond rounding:\n{}",
        failures.join("\n")
    );
}
